"""Stage S21: Mirror 7 Unified Multi-Organ CPU Agent Router.

Routes multi-modal queries across the six verified Stage S15-S20 CPU-native organs
with lazy organ loading, calibrated per-organ confidence, and global epistemic
abstention:
  - extractive_qa      -> S15 (SemanticNaturalLogicEngine)
  - causal_choice      -> S16 (EventCommonsenseCOPASolver)
  - coref              -> S16 (EventCommonsenseWinoSolver)
  - lm_score           -> S17 (SuffixArrayInfiniGramLM)
  - program_synthesis  -> S18 (ProgramSynthesizerV2)
  - long_memory_qa     -> S19 (StructuredMemoryS19Solver)
  - arc_grid           -> S20 (QuotientResonantArcSolver)

Pure Python 3.11+ stdlib + Mirror 7 organs only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

S21_STAGE_ID: str = "S21"
S21_PROTOCOL_VERSION: str = "s21-unified-multi-organ-cpu-agent-v1"

VALID_MODALITIES: tuple[str, ...] = (
    "extractive_qa",
    "causal_choice",
    "coref",
    "lm_score",
    "program_synthesis",
    "long_memory_qa",
    "arc_grid",
)

DEFAULT_ORGAN_THRESHOLDS: dict[str, float] = {
    "extractive_qa": 0.50,
    "causal_choice": 0.505,
    "coref": 0.505,
    "lm_score": 0.01,
    "program_synthesis": 0.50,
    "long_memory_qa": 0.25,
    "arc_grid": 0.50,
}


@dataclass(frozen=True)
class UnifiedQuery:
    """Multi-modal query envelope for Mirror7UnifiedCPUAgent."""

    query_id: str
    modality: str = "auto"
    question: str = ""
    sentences: tuple[str, ...] = ()
    premise: str = ""
    choices: tuple[str, ...] = ()
    relation_direction: str = "effect"
    coref_sentence: str = ""
    continuation: str = ""
    lm_text: str = ""
    synthesis_task: Any | None = None
    sessions: tuple[Any, ...] = ()
    question_date: str = ""
    arc_task: Any | None = None
    abstain_threshold: float | None = None


@dataclass(frozen=True)
class UnifiedResponse:
    """Unified calibrated response with provenance and global abstention state."""

    query_id: str
    routed_modality: str
    organ_id: str
    answer: Any
    abstained: bool
    abstention_reason: str
    confidence: float
    evidence_ids: tuple[str, ...] = ()
    latency_ms: float = 0.0
    organ_metadata: dict[str, Any] = field(default_factory=dict)


def detect_modality(query: UnifiedQuery) -> str:
    """Deterministically route a query to its target modality."""
    if query.modality and query.modality != "auto":
        if query.modality in VALID_MODALITIES:
            return query.modality
        return "unknown"
    if query.arc_task is not None:
        return "arc_grid"
    if query.synthesis_task is not None:
        return "program_synthesis"
    if query.sessions:
        return "long_memory_qa"
    if query.coref_sentence and "_" in query.coref_sentence and len(query.choices) == 2:
        return "coref"
    if query.premise and len(query.choices) >= 2:
        return "causal_choice"
    if query.lm_text or (query.premise and query.continuation):
        return "lm_score"
    if query.question and query.sentences:
        return "extractive_qa"
    return "unknown"


def _clamp01(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


class _OfflineFallbackByteLM:
    """Tiny pure-Python fallback scorer used only when S17 mmap index is absent."""

    def bits_per_byte(self, text: str | bytes, *, mode: str = "full") -> float:
        raw = text.encode("utf-8", errors="replace") if isinstance(text, str) else bytes(text)
        if not raw:
            return 8.0
        counts: dict[int, int] = {}
        for b in raw:
            counts[b] = counts.get(b, 0) + 1
        n = float(len(raw))
        entropy = 0.0
        for c in counts.values():
            p = c / n
            entropy -= p * math.log2(p)
        return max(0.5, min(8.0, entropy + 0.5))

    def score_conditional_logp(
        self,
        premise: str,
        continuation: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        p_toks = set(premise.lower().split())
        c_toks = continuation.lower().split()
        if not c_toks:
            return 0.0
        overlap = sum(1 for t in c_toks if t in p_toks)
        score = -4.5 * len(c_toks) + 1.5 * overlap
        return score / len(c_toks) if normalize_by_length else score

    def close(self) -> None:
        return None


class Mirror7UnifiedCPUAgent:
    """Unified multi-organ CPU agent coordinating Stages S15-S20 lazily.

    All organs are loaded strictly on first use to keep peak process RSS well
    below 256 MB. Supports read-only freeze enforcement and explicit resource
    teardown via ``close()``.
    """

    def __init__(
        self,
        *,
        offline_mode: bool = False,
        organ_thresholds: Mapping[str, float] | None = None,
        global_min_confidence: float = 0.0,
        s17_index_dir: str | Path | None = None,
        s16_kb_path: str | Path | None = None,
        s20_max_evals: int = 320,
    ) -> None:
        self._offline_mode = bool(offline_mode)
        self._thresholds = dict(DEFAULT_ORGAN_THRESHOLDS)
        if organ_thresholds:
            for k, v in organ_thresholds.items():
                self._thresholds[str(k)] = float(v)
        self._global_min_confidence = float(global_min_confidence)
        self._s17_index_dir = Path(s17_index_dir) if s17_index_dir is not None else None
        self._s16_kb_path = Path(s16_kb_path) if s16_kb_path is not None else None
        self._s20_max_evals = int(s20_max_evals)
        self._organs: dict[str, Any] = {}
        self._loaded_order: list[str] = []
        self._frozen: bool = False
        self._query_count: int = 0

    @property
    def loaded_organs(self) -> tuple[str, ...]:
        """Return organ keys that have been lazily initialized so far."""
        return tuple(self._loaded_order)

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Freeze already-loaded organs and prevent post-freeze mutable fits."""
        self._frozen = True
        for organ in self._organs.values():
            freeze_fn = getattr(organ, "freeze", None)
            if callable(freeze_fn):
                freeze_fn()

    def close(self) -> None:
        """Release any open SQLite or mmap handles held by loaded organs."""
        for key in list(self._organs.keys()):
            obj = self._organs.pop(key)
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self._loaded_order.clear()

    def _register_organ(self, key: str, instance: Any) -> Any:
        self._organs[key] = instance
        if key not in self._loaded_order:
            self._loaded_order.append(key)
        return instance

    # ------------------------------------------------------------------
    # Lazy Organ Loaders
    # ------------------------------------------------------------------

    def _get_s15(self) -> Any:
        if "S15" in self._organs:
            return self._organs["S15"]
        from research.semantic_logic_s15.engine import SemanticNaturalLogicEngine

        engine = SemanticNaturalLogicEngine(
            offline_mode=self._offline_mode,
            allow_download=False,
            abstain_threshold=self._thresholds["extractive_qa"],
        )
        return self._register_organ("S15", engine)

    def _get_s16_kb(self) -> Any | None:
        if "S16_KB" in self._organs:
            return self._organs["S16_KB"]
        if self._offline_mode:
            return self._register_organ("S16_KB", None)
        from research.event_commonsense_s16.contracts import DEFAULT_KB_SQLITE_PATH
        from research.event_commonsense_s16.event_kb import EventualityKB

        kb_path = self._s16_kb_path or DEFAULT_KB_SQLITE_PATH
        if Path(kb_path).exists():
            kb = EventualityKB(kb_path)
            return self._register_organ("S16_KB", kb)
        return self._register_organ("S16_KB", None)

    def _get_s16_copa(self) -> Any:
        if "S16_COPA" in self._organs:
            return self._organs["S16_COPA"]
        from research.event_commonsense_s16.copa_solver import (
            EventCommonsenseCOPASolver,
            S16COPAAblationConfig,
        )

        kb = self._get_s16_kb()
        cfg = S16COPAAblationConfig(
            enable_event_kb=kb is not None,
            enable_latent_fluents=False,
            enable_infinigram=False,
            enable_prior_debiasing=True,
            enable_quotient_bsc=kb is not None,
            enable_disk_pmi=False,
        )
        solver = EventCommonsenseCOPASolver(event_kb=kb, config=cfg)
        solver.freeze()
        return self._register_organ("S16_COPA", solver)

    def _get_s16_wino(self) -> Any:
        if "S16_WINO" in self._organs:
            return self._organs["S16_WINO"]
        from research.event_commonsense_s16.winogrande_solver import (
            EventCommonsenseWinoSolver,
            S16WinoAblationConfig,
        )

        kb = self._get_s16_kb()
        cfg = S16WinoAblationConfig(
            enable_event_kb=kb is not None,
            enable_latent_fluents=False,
            enable_infinigram=False,
            enable_prior_debiasing=True,
            enable_role_binding=True,
            enable_train_role_stats=False,
            enable_disk_pmi=False,
        )
        solver = EventCommonsenseWinoSolver(event_kb=kb, config=cfg)
        solver.freeze()
        return self._register_organ("S16_WINO", solver)

    def _get_s17(self) -> Any:
        if "S17" in self._organs:
            return self._organs["S17"]
        if self._offline_mode:
            return self._register_organ("S17", _OfflineFallbackByteLM())
        from research.suffix_lm_s17 import DEFAULT_INDEX_DIR, SuffixArrayInfiniGramLM

        idx_dir = self._s17_index_dir or DEFAULT_INDEX_DIR
        if Path(idx_dir).exists() and (Path(idx_dir) / "meta.json").exists():
            lm = SuffixArrayInfiniGramLM.load(idx_dir)
            return self._register_organ("S17", lm)
        return self._register_organ("S17", _OfflineFallbackByteLM())

    def _get_s18(self) -> Any:
        if "S18" in self._organs:
            return self._organs["S18"]
        from research.synthesis_v2_s18.synthesizer import ProgramSynthesizerV2

        synth = ProgramSynthesizerV2(
            enable_stitch_holes=True,
            enable_oe_bottom_up=True,
            enable_property_signatures=True,
            enable_cegis=True,
            skill_eval_budget=120,
            stitch_eval_budget=140,
            oe_max_evals=1200,
        )
        synth.freeze()
        return self._register_organ("S18", synth)

    def _get_s19(self) -> Any:
        if "S19" in self._organs:
            return self._organs["S19"]
        from research.structured_memory_s19.solver import StructuredMemoryS19Solver

        solver = StructuredMemoryS19Solver(seed=101)
        solver.freeze()
        return self._register_organ("S19", solver)

    def _get_s20(self) -> Any:
        if "S20" in self._organs:
            return self._organs["S20"]
        from research.arc_agi_s20.search_egraph import QuotientResonantArcSolver, SolverConfig

        cfg = SolverConfig(
            name="s21_unified_full",
            use_oe_egraph=True,
            use_wake_sleep_library=False,
            use_resonator_ranking=True,
            use_itl_inducers=True,
            use_binary_combinators=True,
            max_depth=3,
            max_evals=self._s20_max_evals,
        )
        solver = QuotientResonantArcSolver(config=cfg)
        return self._register_organ("S20", solver)

    # ------------------------------------------------------------------
    # Unified Dispatch & Global Epistemic Abstention
    # ------------------------------------------------------------------

    def route_and_answer(self, query: UnifiedQuery) -> UnifiedResponse:
        """Route a multi-modal query, execute the target organ, and apply global abstention."""
        t0 = time.perf_counter()
        self._query_count += 1
        modality = detect_modality(query)
        threshold = max(
            self._global_min_confidence,
            float(
                query.abstain_threshold
                if query.abstain_threshold is not None
                else self._thresholds.get(modality, 0.5)
            ),
        )

        if modality == "extractive_qa":
            resp = self._handle_extractive_qa(query, threshold, t0)
        elif modality == "causal_choice":
            resp = self._handle_causal_choice(query, threshold, t0)
        elif modality == "coref":
            resp = self._handle_coref(query, threshold, t0)
        elif modality == "lm_score":
            resp = self._handle_lm_score(query, threshold, t0)
        elif modality == "program_synthesis":
            resp = self._handle_program_synthesis(query, threshold, t0)
        elif modality == "long_memory_qa":
            resp = self._handle_long_memory_qa(query, threshold, t0)
        elif modality == "arc_grid":
            resp = self._handle_arc_grid(query, threshold, t0)
        else:
            resp = UnifiedResponse(
                query_id=query.query_id,
                routed_modality="unknown",
                organ_id="NONE",
                answer=None,
                abstained=True,
                abstention_reason="unroutable_or_empty_query",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        return resp

    def _handle_extractive_qa(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        engine = self._get_s15()
        if not query.question.strip() or not query.sentences:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="extractive_qa",
                organ_id="S15",
                answer=None,
                abstained=True,
                abstention_reason="empty_question_or_context",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        sent_ids = tuple(f"s{i}" for i in range(len(query.sentences)))
        res = engine.answer_extractive_qa(
            query.question,
            list(query.sentences),
            sentence_ids=sent_ids,
        )
        conf = _clamp01(res.confidence)
        ans_text = str(res.answer or "")
        abstained = bool(res.abstained or conf < threshold or not ans_text.strip())
        reason = ""
        if abstained:
            if res.abstained:
                reason = str(res.abstain_reason or "s15_natural_logic_defeat")
            elif conf < threshold:
                reason = "global_confidence_below_threshold"
            else:
                reason = "empty_answer_span"
        cited_ids = (str(res.cited_sentence_id),) if res.cited_sentence_id else ()
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="extractive_qa",
            organ_id="S15",
            answer=None if abstained else ans_text,
            abstained=abstained,
            abstention_reason=reason,
            confidence=conf,
            evidence_ids=cited_ids,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "s15_abstained": bool(res.abstained),
                "s15_threshold": threshold,
            },
        )

    def _handle_causal_choice(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        from research.open_world.contracts import OpenWorldObservation

        if not query.premise.strip() or len(query.choices) < 2:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="causal_choice",
                organ_id="S16",
                answer=None,
                abstained=True,
                abstention_reason="insufficient_causal_choices",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        if query.choices[0].strip().lower() == query.choices[1].strip().lower():
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="causal_choice",
                organ_id="S16",
                answer=None,
                abstained=True,
                abstention_reason="indistinguishable_choices",
                confidence=0.5,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        solver = self._get_s16_copa()
        direction = query.relation_direction if query.relation_direction in ("cause", "effect") else "effect"
        obs = OpenWorldObservation(
            task_id=query.query_id,
            benchmark_id="s21_fresh_copa",
            split="fresh_holdout",
            task_kind="causal_choice",
            prompt_text=query.premise,
            question_text=f"What was the {direction} of this?",
            candidate_choices=tuple(query.choices),
            relation_direction=direction,
        )
        pred = solver.predict(obs)
        conf = _clamp01(pred.confidence)
        abstained = bool(pred.abstained or conf < threshold)
        reason = "s16_low_causal_margin" if abstained else ""
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="causal_choice",
            organ_id="S16",
            answer=None if abstained else pred.predicted_answer,
            abstained=abstained,
            abstention_reason=reason,
            confidence=conf,
            evidence_ids=tuple(pred.cited_evidence_ids),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "direction": direction,
                "kb_loaded": self._organs.get("S16_KB") is not None,
            },
        )

    def _handle_coref(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        from research.event_commonsense_s16.winogrande_solver import WinoItem

        if not query.coref_sentence.strip() or "_" not in query.coref_sentence or len(query.choices) != 2:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="coref",
                organ_id="S16",
                answer=None,
                abstained=True,
                abstention_reason="malformed_coref_query",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        solver = self._get_s16_wino()
        item = WinoItem(
            item_id=query.query_id,
            twin_group_id=query.query_id,
            sentence=query.coref_sentence,
            option1=query.choices[0],
            option2=query.choices[1],
        )
        feats = solver.extract_diff_features(item)
        if isinstance(feats, Mapping):
            raw_margin = sum(float(v) for v in feats.values())
        else:
            raw_margin = sum(float(v) for v in feats)
        conf = _clamp01(1.0 / (1.0 + math.exp(-abs(raw_margin))))
        choice_idx = solver.predict(item)
        chosen = query.choices[0] if str(choice_idx) == "1" else query.choices[1]
        abstained = bool(abs(raw_margin) < 1e-6 or conf < threshold)
        reason = "s16_zero_coref_signal" if abstained else ""
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="coref",
            organ_id="S16",
            answer=None if abstained else chosen,
            abstained=abstained,
            abstention_reason=reason,
            confidence=conf,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "choice_id": str(choice_idx),
                "raw_margin": round(raw_margin, 6),
                "kb_loaded": self._organs.get("S16_KB") is not None,
            },
        )

    def _handle_lm_score(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        lm = self._get_s17()
        if query.premise and query.continuation:
            logp = float(lm.score_conditional_logp(query.premise, query.continuation, mode="token"))
            norm_logp = float(
                lm.score_conditional_logp(
                    query.premise, query.continuation, mode="token", normalize_by_length=True
                )
            )
            conf = _clamp01(math.exp(max(-12.0, min(0.0, norm_logp / 4.0))))
            abstained = conf < threshold
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="lm_score",
                organ_id="S17",
                answer=None
                if abstained
                else {"conditional_logp": round(logp, 4), "mean_token_logp": round(norm_logp, 4)},
                abstained=abstained,
                abstention_reason="s17_below_confidence" if abstained else "",
                confidence=conf,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                organ_metadata={"mode": "conditional_logp", "offline_fallback": isinstance(lm, _OfflineFallbackByteLM)},
            )
        if not query.lm_text.strip():
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="lm_score",
                organ_id="S17",
                answer=None,
                abstained=True,
                abstention_reason="empty_lm_text",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        bpb = float(lm.bits_per_byte(query.lm_text))
        conf = _clamp01(1.0 - min(8.0, max(0.0, bpb)) / 8.0)
        abstained = conf < threshold
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="lm_score",
            organ_id="S17",
            answer=None if abstained else {"bits_per_byte": round(bpb, 4)},
            abstained=abstained,
            abstention_reason="s17_below_confidence" if abstained else "",
            confidence=conf,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={"mode": "bits_per_byte", "offline_fallback": isinstance(lm, _OfflineFallbackByteLM)},
        )

    def _handle_program_synthesis(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        from research.synthesis_v2_s18.contracts import PublicIOExample, PublicSynthesisTask

        task = query.synthesis_task
        if isinstance(task, Mapping):
            examples = tuple(
                ex if isinstance(ex, PublicIOExample) else PublicIOExample(args=tuple(ex["args"]), expected=ex["expected"])
                for ex in task.get("public_examples", ())
            )
            task = PublicSynthesisTask(
                task_id=str(task.get("task_id", query.query_id)),
                benchmark_id=str(task.get("benchmark_id", "s21_fresh")),
                prompt_text=str(task.get("prompt_text", "")),
                entry_point=str(task.get("entry_point", "solve")),
                arg_names=tuple(task.get("arg_names", ("x",))),
                public_examples=examples,
            )
        if task is None or not task.public_examples:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="program_synthesis",
                organ_id="S18",
                answer=None,
                abstained=True,
                abstention_reason="missing_synthesis_spec",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        synth = self._get_s18()
        result = synth.synthesize(task)
        solved = bool(result.get("solved_public", False) and result.get("code"))
        conf = 0.95 if solved else 0.0
        abstained = (not solved) or (conf < threshold)
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="program_synthesis",
            organ_id="S18",
            answer=None if abstained else result.get("code"),
            abstained=abstained,
            abstention_reason="" if not abstained else "s18_no_verified_program",
            confidence=conf,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "origin": str(result.get("origin", "")),
                "evals": int(result.get("evals", 0)),
                "solved": solved,
            },
        )

    def _handle_long_memory_qa(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        from research.open_world.contracts import (
            ConversationSession,
            ConversationTurn,
            OpenWorldObservation,
        )

        sessions_list: list[ConversationSession] = []
        for s in query.sessions:
            if isinstance(s, ConversationSession):
                sessions_list.append(s)
            elif isinstance(s, Mapping):
                sid = str(s["session_id"])
                turns = tuple(
                    t
                    if isinstance(t, ConversationTurn)
                    else ConversationTurn(
                        turn_id=str(t.get("turn_id", f"{sid}_t{i}")),
                        session_id=sid,
                        turn_index=int(t.get("turn_index", i)),
                        role=str(t.get("role", "user")),
                        content=str(t.get("content", "")),
                    )
                    for i, t in enumerate(s.get("turns", ()))
                )
                sessions_list.append(
                    ConversationSession(
                        session_id=sid,
                        session_date=str(s.get("session_date", "")),
                        turns=turns,
                    )
                )
        if not query.question.strip() or not sessions_list:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="long_memory_qa",
                organ_id="S19",
                answer=None,
                abstained=True,
                abstention_reason="missing_sessions_or_question",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        solver = self._get_s19()
        obs = OpenWorldObservation(
            task_id=query.query_id,
            benchmark_id="s21_fresh_longmem",
            split="fresh_holdout",
            task_kind="long_memory_qa",
            prompt_text="",
            question_text=query.question,
            sessions=tuple(sessions_list),
            question_date=query.question_date,
        )
        pred = solver.predict(obs)
        conf = _clamp01(pred.confidence)
        ans_text = str(pred.predicted_answer or "")
        abstained = bool(pred.abstained or conf < threshold or not ans_text.strip())
        reason = ""
        if abstained:
            reason = str(pred.abstain_reason or "s19_structural_abstention")
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="long_memory_qa",
            organ_id="S19",
            answer=None if abstained else ans_text,
            abstained=abstained,
            abstention_reason=reason,
            confidence=conf,
            evidence_ids=tuple(pred.cited_evidence_ids),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "s19_abstained": bool(pred.abstained),
                "cited_sessions": list(pred.cited_evidence_ids),
            },
        )

    def _handle_arc_grid(
        self, query: UnifiedQuery, threshold: float, t0: float
    ) -> UnifiedResponse:
        from research.arc_agi_s20.contracts import ArcPair, ArcTask

        task = query.arc_task
        if isinstance(task, Mapping):
            train_pairs = tuple(
                p
                if isinstance(p, ArcPair)
                else ArcPair(
                    input=tuple(tuple(int(c) for c in row) for row in p["input"]),
                    output=tuple(tuple(int(c) for c in row) for row in p["output"]),
                )
                for p in task.get("train", ())
            )
            test_pairs = tuple(
                p
                if isinstance(p, ArcPair)
                else ArcPair(
                    input=tuple(tuple(int(c) for c in row) for row in p["input"]),
                    output=(
                        tuple(tuple(int(c) for c in row) for row in p["output"])
                        if p.get("output") is not None
                        else None
                    ),
                )
                for p in task.get("test", ())
            )
            task = ArcTask(
                task_id=str(task.get("task_id", query.query_id)),
                split=str(task.get("split", "fresh_holdout")),
                train=train_pairs,
                test=test_pairs,
            )
        if task is None or not task.train or not task.test:
            return UnifiedResponse(
                query_id=query.query_id,
                routed_modality="arc_grid",
                organ_id="S20",
                answer=None,
                abstained=True,
                abstention_reason="invalid_arc_task",
                confidence=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        solver = self._get_s20()
        pred = solver.solve_task(task, record_for_wake_sleep=False)
        solved_train = bool(pred.train_exact_1 and pred.attempt_1)
        conf = 0.95 if solved_train else 0.0
        abstained = (not solved_train) or (conf < threshold)
        top_grid = pred.attempt_1[0] if (solved_train and pred.attempt_1) else None
        return UnifiedResponse(
            query_id=query.query_id,
            routed_modality="arc_grid",
            organ_id="S20",
            answer=None if abstained else top_grid,
            abstained=abstained,
            abstention_reason="" if not abstained else "s20_no_train_exact_program",
            confidence=conf,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            organ_metadata={
                "program_repr": str(pred.program_1_repr),
                "train_exact": bool(pred.train_exact_1),
                "evals": int(pred.evals_used),
                "eclasses_merged": int(pred.eclasses_merged),
            },
        )
