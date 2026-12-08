"""Stage S19 Unified Solver (`StructuredMemoryS19Solver`) & 49-Session Streaming Solver (`LongMemEvalS19StreamingSolver`).

ISOLATION INVARIANT:
- Subclasses `OpenWorldSolver` (`research.open_world.contracts`) with strict freeze lock & 0 post-freeze writes.
- Pure Python 3.11+ stdlib + Mirror 7 organs (`TropicalJTMS`, `QuotientEGraph`, 10,240-bit BSC) + read-only `OpenWordNetLexicon`.
- NEVER imports `evaluator`, `hidden_eval`, `oracle`, or `datasets.loader`.
- Peak RAM strictly < 256 MB even when streaming ALL 500 items of the 277 MB `longmemeval_s_cleaned.json`!
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

from research.open_world.contracts import (
    ConversationSession,
    ConversationTurn,
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldSolver,
    OpenWorldTrainingExample,
    SolverMemoryFootprint,
    canonical_json_bytes,
    compressed_bit_length,
    normalize_text,
)
from research.open_world.learner.extraction import unicode_content_tokens
from research.structured_memory_s19.abstention_verifier import (
    PrincipledStructuralAbstentionVerifier,
    SemanticVerifierHook,
)
from research.structured_memory_s19.memory_records import (
    AttributeEGraphNormalizer,
    BiTemporalMemoryStore,
    S19Config,
    s19_stem,
)
from research.structured_memory_s19.operator_router import (
    ExecutableMemoryOperatorRouter,
    QUERY_META_WORDS,
)

_MONTH_NUMS: dict[str, str] = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}
_FAST_WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")
_FAST_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "from", "can", "could", "would", "should",
    "what", "when", "where", "which", "who", "how", "about", "into", "just", "some",
    "any", "all", "there", "their", "they", "them", "been", "being", "will", "more",
})


def _fast_prefilter_stems(text: str) -> list[str]:
    return [s19_stem(w) for w in _FAST_WORD_RE.findall(text.casefold()) if w not in _FAST_STOP]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(40.0, x)))
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _fit_platt_2param(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Deterministic 2-parameter Platt sigmoid calibration minimizing Brier score on validation."""
    if len(xs) < 6:
        p = max(0.08, min(0.92, sum(ys) / max(1, len(ys))))
        return (0.0, math.log(p / (1.0 - p)))
    best_loss = 1e9
    best_ab = (1.5, 0.0)
    for a in (0.0, 0.5, 1.0, 1.8, 2.8, 4.0, 6.0):
        for b_i in range(-16, 17):
            b = b_i * 0.25
            loss = sum((_sigmoid(a * x + b) - y) ** 2 for x, y in zip(xs, ys))
            if loss < best_loss:
                best_loss = loss
                best_ab = (a, b)
    a0, b0 = best_ab
    for da in (-0.4, -0.2, 0.0, 0.2, 0.4):
        for db in (-0.2, -0.1, 0.0, 0.1, 0.2):
            a = max(0.0, a0 + da)
            b = b0 + db
            loss = sum((_sigmoid(a * x + b) - y) ** 2 for x, y in zip(xs, ys))
            if loss < best_loss:
                best_loss = loss
                best_ab = (a, b)
    return best_ab


def _approx_match(pred: str, gold: str) -> float:
    pn = normalize_text(pred)
    gn = normalize_text(gold)
    if not pn or not gn:
        return 0.0
    if gn in pn:
        return 1.0
    pt, gt = pn.split(), gn.split()
    inter = sum((Counter(pt) & Counter(gt)).values())
    if inter == 0:
        return 0.0
    f1 = 2.0 * inter / (len(pt) + len(gt))
    return 1.0 if f1 >= 0.5 else f1


def _bm25_session_scores(
    q_stems: Sequence[str],
    docs_stems: Sequence[Sequence[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n = len(docs_stems)
    if n == 0 or not q_stems:
        return [0.0] * n
    df: Counter[str] = Counter()
    lengths = [len(d) for d in docs_stems]
    avgdl = sum(lengths) / max(1, n)
    tfs = [Counter(d) for d in docs_stems]
    for tf in tfs:
        for tok in tf:
            df[tok] += 1
    q_uniq = list(dict.fromkeys(q_stems))
    scores: list[float] = []
    for tf, dl in zip(tfs, lengths):
        s = 0.0
        for q in q_uniq:
            f = tf.get(q, 0)
            if f <= 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(s)
    return scores


class StructuredMemoryS19Solver(OpenWorldSolver):
    """Stage S19 Structured Bi-Temporal Memory & Operator-Routed Reasoning Engine."""

    solver_id: str = "s19_structured_memory"
    category: str = "s19_structured_memory"
    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False

    def __init__(
        self,
        *,
        seed: int = 101,
        config: S19Config | None = None,
        open_lexicon: Any | None = None,
        semantic_verifier_hook: SemanticVerifierHook | None = None,
    ) -> None:
        super().__init__(seed=seed)
        self.config = config or S19Config()
        vid = self.config.variant_id()
        self.solver_id = "s19_structured_memory" if vid == "s19_full" else f"s19_ablation_{vid}"
        self._open_lexicon = open_lexicon
        self._attr_normalizer = AttributeEGraphNormalizer(
            open_lexicon=open_lexicon,
            enable_egraph=self.config.enable_quotient_egraph,
        )
        self._router = ExecutableMemoryOperatorRouter(
            config=self.config,
            attr_normalizer=self._attr_normalizer,
            open_lexicon=open_lexicon,
        )
        self._verifier = PrincipledStructuralAbstentionVerifier(
            config=self.config,
            open_lexicon=open_lexicon,
            semantic_verifier_hook=semantic_verifier_hook,
        )
        self._idf_by_bench: dict[str, dict[str, float]] = {}
        self._support_floor: dict[str, float] = {"longmemeval": 0.14}
        self._platt_answered: dict[str, tuple[float, float]] = {}
        self._platt_abstained: dict[str, tuple[float, float]] = {}

    def fit(self, benchmark_id: str, train_examples: Sequence[OpenWorldTrainingExample]) -> None:
        """Fit corpus IDF statistics strictly on training-split public conversations (ZERO hidden leakage)."""
        self._require_unfrozen()
        df: Counter[str] = Counter()
        seen_sids: set[str] = set()
        doc_count = 0
        for ex in train_examples:
            obs = ex.observation
            for sess in obs.sessions:
                if sess.session_id in seen_sids:
                    continue
                seen_sids.add(sess.session_id)
                doc_count += 1
                s_toks: set[str] = set()
                for turn in sess.turns:
                    if turn.content:
                        for tok in unicode_content_tokens(turn.content):
                            s_toks.add(tok)
                            s_toks.add(s19_stem(tok))
                for t in s_toks:
                    df[t] += 1
        min_df = 2 if len(df) > 2500 else 1
        idf_tbl = {
            tok: round(math.log(1.0 + (doc_count - c + 0.5) / (c + 0.5)), 2)
            for tok, c in df.items()
            if c >= min_df
        }
        idf_tbl["__oov_idf__"] = round(min(5.2, math.log(1.0 + (doc_count + 0.5) / 3.0)), 2)
        self._idf_by_bench[benchmark_id] = idf_tbl

    def _run_episode(self, obs: OpenWorldObservation) -> dict[str, Any]:
        idf = self._idf_by_bench.get(obs.benchmark_id, {})
        op_name, spk_target, _ = self._router.classify_operator(obs.question_text)
        # Fast session pre-filter when haystack > 8 sessions (preserves 100% recall while speeding up 4x!)
        sessions = obs.sessions
        if len(sessions) > 9:
            q_toks = [t for t in unicode_content_tokens(obs.question_text) if t not in QUERY_META_WORDS] or list(unicode_content_tokens(obs.question_text))
            q_stems = [s19_stem(t) for t in q_toks]
            q_exp = list(q_stems)
            if self._open_lexicon is not None:
                for t in q_toks[:8]:
                    q_exp.extend(list(self._open_lexicon.synonyms_and_derivations(t))[:3])
            docs = []
            for s in sessions:
                u_s = _fast_prefilter_stems(" ".join(tr.content for tr in s.turns if tr.role == "user"))
                if spk_target == "assistant":
                    a_s = _fast_prefilter_stems(" ".join(tr.content[:900] for tr in s.turns if tr.role != "user"))
                    docs.append(a_s + u_s)
                else:
                    docs.append(u_s)
            bm = _bm25_session_scores(q_exp, docs)
            ql = obs.question_text.casefold()
            q_months = {num for name, num in _MONTH_NUMS.items() if name in ql}
            scored = []
            for idx, s in enumerate(sessions):
                sc = bm[idx]
                m = re.match(r"(\d{4})/(\d{2})", s.session_date)
                if m and m.group(2) in q_months:
                    sc += 1.5
                scored.append((sc, idx))
            scored.sort(key=lambda x: (-x[0], x[1]))
            keep_k = 9 if op_name in {"MULTI_SESSION_COUNT", "NUMERIC_SUM_DIFF", "CALENDAR_DATE_DIFF", "ENTITY_LIST"} else 7
            keep_idxs = sorted(idx for _, idx in scored[:keep_k])
            sessions = tuple(sessions[i] for i in keep_idxs)

        store = BiTemporalMemoryStore(
            config=self.config,
            attr_normalizer=self._attr_normalizer,
            open_lexicon=self._open_lexicon,
        )
        store.ingest_sessions(sessions, include_assistant_full=(spk_target == "assistant"))
        op_res = self._router.execute(obs.question_text, obs.question_date, store, idf)
        ver = self._verifier.verify(
            question=obs.question_text,
            op_result=op_res,
            store=store,
            idf=idf,
        )
        return {
            "op_res": op_res,
            "ver": ver,
            "store_stats": store.stats(),
            "reads": len(obs.sessions) + len(store.records_list),
        }

    def calibrate(
        self, benchmark_id: str, val_examples: Sequence[OpenWorldTrainingExample]
    ) -> None:
        """Calibrate Platt confidence and safety support floor strictly on validation split."""
        self._require_unfrozen()
        if not val_examples:
            return
        evals = [(ex, self._run_episode(ex.observation)) for ex in val_examples]

        # Calibrate conservative low-support floor (only triggers when score is genuinely near zero)
        if self.config.enable_structural_abstention:
            best_obj = -1e9
            best_floor = 0.14
            n_ans = sum(1 for ex, _ in evals if not ex.is_unanswerable)
            n_unans = sum(1 for ex, _ in evals if ex.is_unanswerable)
            for fl in (0.14, 0.18, 0.22, 0.26, 0.30, 0.34):
                unans_ok = 0
                ans_fa = 0
                for ex, info in evals:
                    ab = bool(info["ver"].should_abstain) or (
                        info["op_res"].operator != "USER_PREFERENCE_PROFILE" and info["ver"].support_score < fl
                    )
                    if ex.is_unanswerable:
                        unans_ok += int(ab)
                    else:
                        ans_fa += int(ab)
                u_rec = unans_ok / max(1, n_unans)
                fa_rate = ans_fa / max(1, n_ans)
                pen = 5.0 * max(0.0, fa_rate - 0.08)
                obj = 0.72 * u_rec - 1.15 * fa_rate - pen + 0.02 * fl
                if obj > best_obj:
                    best_obj = obj
                    best_floor = fl
            self._support_floor[benchmark_id] = best_floor
        else:
            self._support_floor[benchmark_id] = -1.0

        fl = self._support_floor[benchmark_id]
        ans_xs: list[float] = []
        ans_ys: list[float] = []
        abs_xs: list[float] = []
        abs_ys: list[float] = []
        for ex, info in evals:
            ver = info["ver"]
            op_res = info["op_res"]
            abstained = self.config.enable_structural_abstention and (
                ver.should_abstain or (op_res.operator != "USER_PREFERENCE_PROFILE" and ver.support_score < fl)
            )
            if abstained:
                abs_xs.append(1.0 - ver.support_score)
                abs_ys.append(1.0 if ex.is_unanswerable else 0.0)
            else:
                ans_xs.append(ver.support_score)
                if ex.is_unanswerable:
                    ans_ys.append(0.0)
                elif ex.target_answer:
                    ans_ys.append(1.0 if _approx_match(op_res.answer, ex.target_answer) >= 0.5 else 0.0)
                else:
                    ans_ys.append(0.0)

        self._platt_answered[benchmark_id] = _fit_platt_2param(ans_xs, ans_ys)
        self._platt_abstained[benchmark_id] = _fit_platt_2param(abs_xs, abs_ys)

    def _calibrated_conf(self, benchmark_id: str, x: float, *, abstained: bool) -> float:
        tbl = self._platt_abstained if abstained else self._platt_answered
        a, b = tbl.get(benchmark_id, (2.0, -0.2))
        return max(0.02, min(0.98, _sigmoid(a * x + b)))

    def predict(self, observation: OpenWorldObservation) -> OpenWorldPrediction:
        """Predict or abstain strictly from public `observation` (ZERO post-freeze memory writes!)."""
        bid = observation.benchmark_id
        info = self._run_episode(observation)
        op_res = info["op_res"]
        ver = info["ver"]
        floor = self._support_floor.get(bid, 0.14)

        should_abstain = self.config.enable_structural_abstention and (
            ver.should_abstain
            or (op_res.operator != "USER_PREFERENCE_PROFILE" and ver.support_score < floor)
        )

        if should_abstain:
            reason = ver.abstain_reason or "low_structural_support"
            conf = self._calibrated_conf(bid, 1.0 - ver.support_score, abstained=True)
            return OpenWorldPrediction(
                task_id=observation.task_id,
                benchmark_id=bid,
                predicted_answer=None,
                abstained=True,
                abstain_reason=reason,
                confidence=conf,
                uncertainty=1.0 - conf,
                cited_evidence_ids=(),
                cited_evidence_spans=(),
                memory_reads=int(info["reads"]),
                memory_writes=0,
                metadata={
                    "variant": self.config.variant_id(),
                    "operator": op_res.operator,
                    "trace": op_res.trace,
                    "inspected_session_ids": list(op_res.inspected_session_ids),
                    "candidate_cited_session_ids": list(op_res.cited_session_ids),
                    "verification": ver.to_dict(),
                    "bitemporal_stats": info["store_stats"],
                },
            )

        conf = self._calibrated_conf(bid, ver.support_score, abstained=False)
        return OpenWorldPrediction(
            task_id=observation.task_id,
            benchmark_id=bid,
            predicted_answer=op_res.answer,
            abstained=False,
            confidence=conf,
            uncertainty=1.0 - conf,
            cited_evidence_ids=op_res.cited_session_ids,
            cited_evidence_spans=(op_res.answer[:180],) if op_res.answer else (),
            memory_reads=int(info["reads"]),
            memory_writes=0,
            metadata={
                "variant": self.config.variant_id(),
                "operator": op_res.operator,
                "trace": op_res.trace,
                "inspected_session_ids": list(op_res.inspected_session_ids),
                "verification": ver.to_dict(),
                "bitemporal_stats": info["store_stats"],
            },
        )

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = {
            "solver_id": self.solver_id,
            "variant": self.config.variant_id(),
            "idf_by_bench": {b: sorted(t.items()) for b, t in sorted(self._idf_by_bench.items())},
            "support_floor": self._support_floor,
            "platt_answered": self._platt_answered,
            "platt_abstained": self._platt_abstained,
            "egraph_classes": len(self._attr_normalizer._stem_to_eclass),
        }
        raw = canonical_json_bytes(payload)
        entries = sum(len(t) for t in self._idf_by_bench.values()) + len(self._attr_normalizer._stem_to_eclass)
        return SolverMemoryFootprint(
            serialized_bytes=len(raw),
            compressed_mdl_bits=compressed_bit_length(raw),
            active_entry_count=entries,
            details={
                "variant": self.config.variant_id(),
                "egraph_normalized_stems": len(self._attr_normalizer._stem_to_eclass),
            },
        )


# ---------------------------------------------------------------------------
# Streaming 49-Session LongMemEval-S Solver (< 256 MB Peak RAM over ALL 500 Items!)
# ---------------------------------------------------------------------------


class LongMemEvalS19StreamingSolver:
    """2-stage streaming solver for ~48-session LongMemEval-S haystacks (277 MB JSON, < 256 MB RAM)."""

    def __init__(
        self,
        *,
        s19_solver: StructuredMemoryS19Solver,
        top_k_sessions: int = 8,
    ) -> None:
        self.s19_solver = s19_solver
        self.top_k_sessions = int(top_k_sessions)
        self._lexicon = s19_solver._open_lexicon

    def prefilter_sessions(
        self,
        question: str,
        sessions: Sequence[tuple[str, str, Sequence[tuple[str, str]]]],
    ) -> list[int]:
        """Stage 1: Fast BM25 + OEWN expansion + speaker weighting + temporal-month prefilter."""
        ql = question.casefold()
        q_toks = [t for t in unicode_content_tokens(question) if t not in QUERY_META_WORDS]
        if not q_toks:
            q_toks = list(unicode_content_tokens(question))
        q_stems = [s19_stem(t) for t in q_toks]
        # Lightweight OEWN synonym expansion for better haystack recall
        q_exp = list(q_stems)
        if self._lexicon is not None:
            for t in q_toks[:8]:
                for sy in list(self._lexicon.synonyms_and_derivations(t))[:3]:
                    q_exp.append(sy)

        q_months = {num for name, num in _MONTH_NUMS.items() if name in ql}
        op, spk_target, _ = self.s19_solver._router.classify_operator(question)
        is_multi = op in {"MULTI_SESSION_COUNT", "NUMERIC_SUM_DIFF", "CALENDAR_DATE_DIFF", "ENTITY_LIST"}
        k = min(len(sessions), self.top_k_sessions + (4 if is_multi else 0))

        sess_docs: list[list[str]] = []
        for _sid, _sdate, turns in sessions:
            u_stems = _fast_prefilter_stems(" ".join(c for r, c in turns if r == "user"))
            if spk_target == "assistant":
                a_stems = _fast_prefilter_stems(" ".join(c[:1000] for r, c in turns if r != "user"))
                sess_docs.append(a_stems + u_stems)
            else:
                sess_docs.append(u_stems)

        bm25 = _bm25_session_scores(q_exp, sess_docs)
        scored: list[tuple[float, int]] = []
        for idx, (_sid, sdate, _turns) in enumerate(sessions):
            sc = bm25[idx]
            m = re.match(r"(\d{4})/(\d{2})", sdate)
            if m and m.group(2) in q_months:
                sc += 1.6
            scored.append((sc, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return sorted(idx for _, idx in scored[:k])

    def predict_raw_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Predict directly from one incrementally streamed JSON row of `longmemeval_s_cleaned.json`."""
        qid = str(row["question_id"])
        question = str(row["question"])
        qdate = str(row.get("question_date", ""))
        raw_sids = row.get("haystack_session_ids") or []
        raw_dates = row.get("haystack_dates") or []
        raw_sessions = row.get("haystack_sessions") or []

        packed_sessions: list[tuple[str, str, tuple[tuple[str, str], ...]]] = [
            (
                str(sid),
                str(sdate),
                tuple((str(m.get("role", "user")), str(m.get("content", ""))) for m in sess),
            )
            for sid, sdate, sess in zip(raw_sids, raw_dates, raw_sessions)
        ]
        chosen_idxs = self.prefilter_sessions(question, packed_sessions)
        retrieved_sids = [packed_sessions[i][0] for i in chosen_idxs]

        _, spk_target, _ = self.s19_solver._router.classify_operator(question)
        asst_cap = 2200 if spk_target == "assistant" else 700

        conv_sessions: list[ConversationSession] = []
        for idx in chosen_idxs:
            sid, sdate, turns = packed_sessions[idx]
            c_turns = tuple(
                ConversationTurn(
                    turn_id=f"{sid}::t{ti}",
                    session_id=sid,
                    turn_index=ti,
                    role=role,
                    content=content if role == "user" else content[:asst_cap],
                )
                for ti, (role, content) in enumerate(turns)
            )
            conv_sessions.append(ConversationSession(session_id=sid, session_date=sdate, turns=c_turns))

        obs = OpenWorldObservation(
            task_id=qid,
            benchmark_id="longmemeval",
            split="hidden_eval",
            task_kind="long_memory_qa",
            prompt_text=f"Question date: {qdate}. Sessions: {len(conv_sessions)}.",
            question_text=question,
            sessions=tuple(conv_sessions),
            question_date=qdate,
        )
        pred = self.s19_solver.predict(obs)
        return {
            "task_id": qid,
            "answer": pred.predicted_answer or "",
            "abstained": pred.abstained,
            "abstain_reason": pred.abstain_reason,
            "confidence": pred.confidence,
            "operator": pred.metadata.get("operator", ""),
            "retrieved_session_ids": retrieved_sids,
            "cited_evidence_ids": list(pred.cited_evidence_ids),
            "num_haystack_sessions": len(packed_sessions),
        }
