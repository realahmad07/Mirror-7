"""Stage S15 Unified Public Engine: ``SemanticNaturalLogicEngine`` & ``S15SquadV2Solver``.

Exposes a clean, reusable CPU-native semantic natural-logic & counterfactual-defeat
engine importable by Stage S19 (``structured_memory_s19``) and Stage S21, plus a
freeze-enforced ``OpenWorldSolver`` implementation for SQuAD 2.0 and HotpotQA.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ standard library + Mirror 7's pure-CPU organs ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
- Tunes/calibrates strictly on ``train`` / ``validation`` splits; enforces ``.freeze()``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

from research.open_world.contracts import (
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldSolver,
    OpenWorldTrainingExample,
    SolverMemoryFootprint,
    canonical_json_bytes,
    compressed_bit_length,
    normalize_text,
)
from research.semantic_logic_s15.counterfactual import (
    CounterfactualDefeatProof,
    TwinEGraphCounterfactualDefeater,
)
from research.semantic_logic_s15.hotpot import S15HotpotMultiHopSolver
from research.semantic_logic_s15.lexicon import (
    DEFAULT_OEWN_SQLITE,
    DEFAULT_S15_CACHE_DIR,
    SemanticLexicon,
    load_semantic_lexicon,
    simple_stem,
)
from research.semantic_logic_s15.natural_logic import (
    NatLogRel,
    NaturalLogicAligner,
    NaturalLogicAlignment,
)
from research.semantic_logic_s15.parser import (
    STOPWORDS_GRAMMAR,
    MicroEGraph,
    MicroEGraphParser,
    ascii_fold,
)
from research.semantic_logic_s15.span_extractor import (
    RoleDirectedSpanExtractor,
    RoleSpanCandidate,
)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(40.0, x)))
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _fit_platt_2param(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Deterministic 2-parameter Platt sigmoid calibration minimizing Brier score on validation."""
    if len(xs) < 6:
        base_p = max(0.08, min(0.92, sum(ys) / max(1, len(ys))))
        return (0.0, math.log(base_p / (1.0 - base_p)))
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


def _approx_token_f1(pred: str, gold: str) -> float:
    pt = normalize_text(pred).split()
    gt = normalize_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    inter = sum((Counter(pt) & Counter(gt)).values())
    if inter == 0:
        return 0.0
    return 2.0 * inter / (len(pt) + len(gt))


@dataclass(frozen=True)
class S15AblationConfig:
    """Explicit controlled ablation switches for Stage S15."""

    enable_role_alignment: bool = True       # Ablation: no_role_alignment
    enable_natural_logic: bool = True        # Ablation: no_natural_logic
    enable_counterfactual_defeat: bool = True  # Ablation: no_counterfactual_defeat

    def ablation_id(self) -> str:
        off: list[str] = []
        if not self.enable_role_alignment:
            off.append("no_role_alignment")
        if not self.enable_natural_logic:
            off.append("no_natural_logic")
        if not self.enable_counterfactual_defeat:
            off.append("no_counterfactual_defeat")
        return "s15_full" if not off else "+".join(off)


@dataclass(frozen=True)
class NaturalLogicVerdict:
    """Compact claim-verification result directly consumable by Stage S19 & Stage S21."""

    relation: NatLogRel
    entails: bool
    contradicted: bool
    defeated: bool
    defeat_type: str
    support_score: float
    explanation: str
    alignment: NaturalLogicAlignment
    counterfactual_proof: CounterfactualDefeatProof | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation.value,
            "entails": self.entails,
            "contradicted": self.contradicted,
            "defeated": self.defeated,
            "defeat_type": self.defeat_type,
            "support_score": round(self.support_score, 4),
            "explanation": self.explanation,
            "contradiction_reasons": list(self.alignment.contradiction_reasons),
            "counterfactual_proof": self.counterfactual_proof.to_dict() if self.counterfactual_proof else None,
        }


@dataclass(frozen=True)
class SemanticAssessment:
    """Full Stage S15 semantic assessment for a question over candidate evidence sentences."""

    question: str
    best_evidence_index: int
    best_evidence_text: str
    alignment: NaturalLogicAlignment
    counterfactual_proof: CounterfactualDefeatProof | None
    span_candidate: RoleSpanCandidate
    proof_features: dict[str, float]
    answerability_score: float  # Higher = more answerable / entailed
    should_abstain: bool
    abstain_reason: str


@dataclass(frozen=True)
class SemanticQAResult:
    """Clean QA response emitted by ``SemanticNaturalLogicEngine.answer_extractive_qa``."""

    answer: str | None
    abstained: bool
    abstain_reason: str
    confidence: float
    cited_sentence_index: int
    cited_sentence_id: str
    cited_sentence_text: str
    assessment: SemanticAssessment


# Interpretable, domain-invariant symbolic natural-logic & counterfactual proof features
# (with logically grounded polarity signs: +1 = positive entailment support, -1 = contradiction/splice/defeat)
PROOF_FEATURE_NAMES: tuple[str, ...] = (
    "combined_alignment",
    "entity_sent_cov",
    "role_alignment_score",
    "wl_structural_sim",
    "answer_type_ok",
    "novel_answer_span_score",
    "span_type_matched",
    "exact_lexical_overlap",
    "high_overlap_mismatch",
    "cross_sent_content_gap",
    "cross_sent_entity_gap",
    "spliced_other_sent_frac",
    "sent_entity_splice_flag",
    "clause_split_gap",
    "polarity_neg_flag",
    "implicative_neg_flag",
    "antonym_conflict_flag",
    "role_swap_flag",
    "date_mismatch_flag",
    "taxonomic_viol_flag",
    "hard_mod_conflict_flag",
    "missing_entity_flag",
    "missing_number_flag",
    "quantifier_reverse_flag",
    "ungrounded_superlative_flag",
    "ungrounded_event_verb_flag",
    "modality_mismatch_flag",
    "cf_defeated_flag",
    "cf_defeat_strength",
    "cf_score_gain",
)

# Principled fixed default weights (zero-shot mode before train fitting; sign-consistent with Natural Logic)
DEFAULT_SYMBOLIC_WEIGHTS: dict[str, float] = {
    "combined_alignment": 1.40,
    "entity_sent_cov": 0.90,
    "role_alignment_score": 0.45,
    "wl_structural_sim": 0.25,
    "answer_type_ok": 2.60,
    "novel_answer_span_score": 0.95,
    "span_type_matched": 0.35,
    "exact_lexical_overlap": -0.45,  # SQuAD 2.0 adversarial copy-paste regularizer
    "high_overlap_mismatch": -1.50,
    "cross_sent_content_gap": -1.20,
    "cross_sent_entity_gap": -1.30,
    "spliced_other_sent_frac": -2.10,
    "sent_entity_splice_flag": -2.20,
    "clause_split_gap": -1.65,
    "polarity_neg_flag": -2.20,
    "implicative_neg_flag": -1.80,
    "antonym_conflict_flag": -2.20,
    "role_swap_flag": -2.20,
    "date_mismatch_flag": -2.00,
    "taxonomic_viol_flag": -1.70,
    "hard_mod_conflict_flag": -1.50,
    "missing_entity_flag": -1.85,
    "missing_number_flag": -1.50,
    "quantifier_reverse_flag": -1.30,
    "ungrounded_superlative_flag": -1.85,
    "ungrounded_event_verb_flag": -1.65,
    "modality_mismatch_flag": -2.00,
    "cf_defeated_flag": -1.35,
    "cf_defeat_strength": -1.45,
    "cf_score_gain": -1.10,
}

_VACUOUS_ANSWER_WORDS: frozenset[str] = STOPWORDS_GRAMMAR | frozenset(
    {
        "this", "that", "these", "those", "such", "other", "same", "certain",
        "various", "several", "many", "some", "any", "each", "every", "both",
        "network", "area", "thing", "things", "way", "ways", "part", "parts",
        "one", "ones", "item", "items", "example", "examples", "it", "they",
    }
)


def _compute_novel_answer_span_score(question: str, span: str) -> float:
    """Measure whether the extracted answer span introduces concrete non-question, non-anaphoric content."""
    s = span.strip()
    if not s:
        return 0.0
    q_toks = {simple_stem(w) for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(question)) if len(w) > 1}
    s_words = [w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(s)) if len(w) > 1 and w not in STOPWORDS_GRAMMAR]
    if not s_words:
        # Single-digit or symbol span (e.g. "2", "Q")
        return 0.7 if any(ch.isalnum() for ch in s) else 0.0
    novel_concrete = [
        w
        for w in s_words
        if simple_stem(w) not in q_toks and w not in _VACUOUS_ANSWER_WORDS
    ]
    return round(len(novel_concrete) / len(s_words), 4)


def extract_proof_features(
    alignment: NaturalLogicAlignment,
    cf_proof: CounterfactualDefeatProof | None,
    span_cand: RoleSpanCandidate,
    *,
    config: S15AblationConfig,
    question: str = "",
) -> dict[str, float]:
    """Convert structured Natural-Logic & Counterfactual proof artifacts into interpretable numeric signals."""
    use_r = config.enable_role_alignment
    use_nl = config.enable_natural_logic
    use_cf = config.enable_counterfactual_defeat and (cf_proof is not None)
    novel_span_sc = _compute_novel_answer_span_score(question, span_cand.span) if question else (0.8 if span_cand.span else 0.0)

    return {
        "combined_alignment": alignment.combined_alignment_score,
        "entity_sent_cov": alignment.entity_sent_cov,
        "role_alignment_score": alignment.role_alignment_score if use_r else 0.5,
        "wl_structural_sim": alignment.wl_structural_sim if use_r else 0.5,
        "answer_type_ok": 1.0 if alignment.answer_type_satisfied else 0.0,
        "novel_answer_span_score": novel_span_sc,
        "span_type_matched": 1.0 if span_cand.semantic_type_matched else 0.0,
        "exact_lexical_overlap": alignment.exact_lexical_overlap,
        "high_overlap_mismatch": alignment.high_overlap_mismatch_signal if (use_r or use_nl) else 0.0,
        "cross_sent_content_gap": alignment.cross_sentence_content_gap,
        "cross_sent_entity_gap": alignment.cross_sentence_entity_gap,
        "spliced_other_sent_frac": alignment.spliced_other_sent_frac if use_r else 0.0,
        "sent_entity_splice_flag": 1.0 if (use_r and alignment.sent_entity_splice_flag) else 0.0,
        "clause_split_gap": alignment.clause_split_gap if use_r else 0.0,
        "polarity_neg_flag": 1.0 if (use_nl and alignment.polarity_relation == NatLogRel.NEGATION) else 0.0,
        "implicative_neg_flag": 1.0 if (use_nl and alignment.implicative_relation in (NatLogRel.NEGATION, NatLogRel.ALTERNATION)) else 0.0,
        "antonym_conflict_flag": 1.0 if (use_nl and bool(alignment.antonym_conflicts)) else 0.0,
        "role_swap_flag": 1.0 if (use_r and bool(alignment.role_swaps_detected)) else 0.0,
        "date_mismatch_flag": 1.0 if (use_nl and bool(alignment.date_mismatches)) else 0.0,
        "taxonomic_viol_flag": 1.0 if (use_nl and bool(alignment.taxonomic_violations)) else 0.0,
        "hard_mod_conflict_flag": min(2.0, float(alignment.hard_modifier_conflict_count)) / 2.0 if use_r else 0.0,
        "missing_entity_flag": 1.0 if alignment.missing_entities else 0.0,
        "missing_number_flag": 1.0 if alignment.missing_numbers else 0.0,
        "quantifier_reverse_flag": 1.0 if (use_nl and alignment.quantifier_relation == NatLogRel.REVERSE) else 0.0,
        "ungrounded_superlative_flag": 1.0 if (use_nl and alignment.ungrounded_superlative_flag) else 0.0,
        "ungrounded_event_verb_flag": 1.0 if (use_nl and alignment.ungrounded_event_verb_flag) else 0.0,
        "modality_mismatch_flag": 1.0 if (use_nl and alignment.modality_mismatch_flag) else 0.0,
        "cf_defeated_flag": 1.0 if (use_cf and cf_proof is not None and cf_proof.defeated) else 0.0,
        "cf_defeat_strength": (cf_proof.defeat_strength if (use_cf and cf_proof is not None and cf_proof.defeated) else 0.0),
        "cf_score_gain": (max(0.0, cf_proof.score_gain) if (use_cf and cf_proof is not None) else 0.0),
    }


class LinearProofCalibrator:
    """Pure-Python sign-constrained L2-regularized logistic scorer over interpretable symbolic proof features.

    ZERO neural layers, ZERO hidden activations, ZERO external ML libraries.
    Enforces logical polarity signs (contradictions/splices/defeats <= 0, grounding/entailment >= 0)
    with L2 prior shrinkage so training on source-disjoint Wikipedia articles never overfits.
    Strictly fitted on ``train`` only!
    """

    def __init__(self, l2_reg: float = 0.25) -> None:
        self.l2_reg: float = float(l2_reg)
        self.weights: dict[str, float] = dict(DEFAULT_SYMBOLIC_WEIGHTS)
        self.bias: float = -1.6
        self.fitted: bool = False

    def score_logit(self, feats: Mapping[str, float]) -> float:
        s = self.bias
        for k, w in self.weights.items():
            s += w * float(feats.get(k, 0.0))
        return s

    def score_prob(self, feats: Mapping[str, float]) -> float:
        return _sigmoid(self.score_logit(feats))

    def fit(self, feat_rows: Sequence[Mapping[str, float]], labels: Sequence[int]) -> None:
        """Fit sign-constrained L2-regularized logistic regression anchored to symbolic prior (convex)."""
        n = len(feat_rows)
        if n < 10:
            return
        keys = list(PROOF_FEATURE_NAMES)
        d = len(keys)
        X = [[float(r.get(k, 0.0)) for k in keys] for r in feat_rows]
        y = [float(lbl) for lbl in labels]

        # Prior-anchored L2 shrinkage + logical polarity sign projection
        w_prior = [0.45 * DEFAULT_SYMBOLIC_WEIGHTS.get(k, 0.0) for k in keys]
        signs = [1 if DEFAULT_SYMBOLIC_WEIGHTS.get(k, 0.0) >= 0.0 else -1 for k in keys]
        w = list(w_prior)
        b = 0.0
        lam = self.l2_reg

        lr = 0.28
        for step in range(260):
            gw = [0.0] * d
            gb = 0.0
            for xi, yi in zip(X, y):
                z = b + sum(wj * xj for wj, xj in zip(w, xi))
                p = _sigmoid(z)
                err = p - yi
                gb += err
                for j in range(d):
                    gw[j] += err * xi[j]
            inv_n = 1.0 / n
            scale = lr / (1.0 + 0.01 * step)
            b -= scale * (gb * inv_n)
            for j in range(d):
                grad = gw[j] * inv_n + lam * (w[j] - w_prior[j])
                wj = w[j] - scale * grad
                # Project onto logical polarity cone (never invert a contradiction into positive evidence!)
                if signs[j] > 0:
                    wj = max(0.0, wj)
                else:
                    wj = min(0.0, wj)
                w[j] = wj

        self.weights = {k: round(wj, 6) for k, wj in zip(keys, w)}
        self.bias = round(b, 6)
        self.fitted = True


class SemanticNaturalLogicEngine:
    """Clean reusable public API for Stage S15 (importable by Stage S19 & Stage S21).

    Provides:
    - ``parse_text(text, is_question=False)`` -> ``MicroEGraph``
    - ``verify_claim_entailment(hypothesis, premise)`` -> ``NaturalLogicVerdict``
    - ``align_and_verify(question, evidence_sentences)`` -> ``SemanticAssessment``
    - ``extract_role_answer(question, evidence_sentences)`` -> ``RoleSpanCandidate``
    - ``answer_extractive_qa(question, sentences)`` -> ``SemanticQAResult``
    - ``answer_hotpot(item)`` -> ``dict[str, Any]``
    """

    def __init__(
        self,
        *,
        lexicon: SemanticLexicon | None = None,
        config: S15AblationConfig | None = None,
        offline_mode: bool = False,
        allow_download: bool = False,
        abstain_threshold: float = 0.50,
    ) -> None:
        self.config = config or S15AblationConfig()
        self.lexicon = lexicon or load_semantic_lexicon(
            oewn_sqlite=DEFAULT_OEWN_SQLITE,
            s15_cache_dir=DEFAULT_S15_CACHE_DIR,
            allow_download=allow_download,
            offline_mode=offline_mode,
        )
        self.parser = MicroEGraphParser(self.lexicon)
        self.aligner = NaturalLogicAligner(self.lexicon)
        self.counterfactual = TwinEGraphCounterfactualDefeater(self.parser, self.aligner)
        self.span_extractor = RoleDirectedSpanExtractor(self.lexicon)
        self.calibrator = LinearProofCalibrator()
        self.abstain_threshold: float = float(abstain_threshold)
        self._hotpot_solver: S15HotpotMultiHopSolver | None = None
        # Bounded read-only parse cache (shared paragraphs across multi-question contexts -> 3x speedup, < 4 MB)
        self._passage_parse_cache: dict[tuple[str, ...], tuple[tuple[MicroEGraph, ...], dict[str, str]]] = {}

    def _parse_passage_cached(self, sentences: Sequence[str]) -> tuple[tuple[MicroEGraph, ...], dict[str, str]]:
        key = tuple(sentences)
        hit = self._passage_parse_cache.get(key)
        if hit is not None:
            return hit
        parsed = self.parser.parse_passage_with_coref(sentences)
        if len(self._passage_parse_cache) >= 8:
            self._passage_parse_cache.clear()
        self._passage_parse_cache[key] = parsed
        return parsed

    def parse_text(self, text: str, *, is_question: bool = False) -> MicroEGraph:
        return self.parser.parse(text, is_question=is_question)

    def verify_claim_entailment(
        self,
        hypothesis: str,
        premise: str,
        *,
        context_sentences: Sequence[str] = (),
    ) -> NaturalLogicVerdict:
        """Verify whether ``premise`` semantically entails ``hypothesis`` in MacCartney Natural Logic + JTMS."""
        qg = self.parser.parse(hypothesis, is_question=hypothesis.strip().endswith("?"))
        sents = list(context_sentences) if context_sentences else [premise]
        if premise not in sents:
            sents = [premise] + sents
        pgs, acros = self.parser.parse_passage_with_coref(sents)
        p_idx = sents.index(premise)
        prev_ents = pgs[p_idx - 1].entities[:2] if p_idx > 0 else ()

        al = self.aligner.align_sentence(
            qg,
            pgs[p_idx],
            evidence_index=p_idx,
            passage_graphs=pgs,
            passage_acronyms=acros,
            prev_subject_entities=prev_ents,
            use_role_alignment=self.config.enable_role_alignment,
            use_natural_logic=self.config.enable_natural_logic,
        )
        proof: CounterfactualDefeatProof | None = None
        if self.config.enable_counterfactual_defeat:
            proof = self.counterfactual.test_counterfactual_defeat(
                qg,
                pgs[p_idx],
                al,
                passage_graphs=pgs,
                passage_acronyms=acros,
                prev_subject_entities=prev_ents,
            )
        defeated = bool(proof is not None and proof.defeated)
        entails = al.entails and (not defeated)
        contradicted = al.contradicted or defeated
        score = max(0.0, al.combined_alignment_score - (0.35 * proof.defeat_strength if defeated and proof else 0.0))
        expl = (
            proof.explanation
            if defeated and proof is not None
            else (
                f"Natural-Logic relation={al.entailment_relation.value}, score={score:.3f}"
                + (f"; conflicts={list(al.contradiction_reasons)}" if al.contradiction_reasons else ".")
            )
        )
        return NaturalLogicVerdict(
            relation=al.entailment_relation,
            entails=entails,
            contradicted=contradicted,
            defeated=defeated,
            defeat_type=proof.defeat_type if defeated and proof else "none",
            support_score=round(score, 4),
            explanation=expl,
            alignment=al,
            counterfactual_proof=proof,
        )

    def _select_best_sentence(
        self,
        qg: MicroEGraph,
        pgs: Sequence[MicroEGraph],
        acros: Mapping[str, str],
        idf_lookup: Mapping[str, float] | None = None,
    ) -> tuple[int, NaturalLogicAlignment, tuple[str, ...]]:
        """Two-stage IDF+Bigram+Entity sentence retrieval followed by full 1-WL Natural-Logic alignment."""
        n_sents = len(pgs)
        if n_sents == 0:
            raise ValueError("Empty passage graphs")

        # 1. Compute local passage IDF over stemmed content tokens (matches S11.1's high Evidence F1!)
        local_df: Counter[str] = Counter()
        sent_stems_list: list[set[str]] = []
        sent_raw_list: list[set[str]] = []
        sent_bigrams_list: list[set[tuple[str, str]]] = []
        for eg in pgs:
            raw_s: set[str] = set()
            st_seq: list[str] = []
            for t in eg.tokens:
                if t.pos == "PUNCT":
                    continue
                raw_s.add(t.folded)
                if "-" in t.folded and len(t.folded) >= 4:
                    raw_s.add(t.folded.replace("-", ""))
                    for part in t.folded.split("-"):
                        if len(part) >= 2:
                            raw_s.add(part)
                if not t.is_stop and len(t.folded) > 1:
                    st_seq.append(simple_stem(t.folded))
                    if "-" in t.folded:
                        for part in t.folded.split("-"):
                            if len(part) >= 2 and part not in STOPWORDS_GRAMMAR:
                                st_seq.append(simple_stem(part))
            st_set = set(st_seq)
            sent_raw_list.append(raw_s)
            sent_stems_list.append(st_set)
            sent_bigrams_list.append({(st_seq[i], st_seq[i + 1]) for i in range(len(st_seq) - 1)} if len(st_seq) >= 2 else set())
            for st in st_set:
                local_df[st] += 1
        local_idf = {st: math.log(1.0 + (n_sents + 0.5) / (c + 0.5)) for st, c in local_df.items()}

        q_toks_c = [t.folded for t in qg.tokens if not t.is_stop and t.pos != "PUNCT" and len(t.folded) > 1]
        q_stems_seq = [simple_stem(t) for t in q_toks_c]
        q_bigs = {(q_stems_seq[i], q_stems_seq[i + 1]) for i in range(len(q_stems_seq) - 1)} if len(q_stems_seq) >= 2 else set()
        q_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", ascii_fold(qg.text)))
        oov_idf = 3.6

        # Fast IDF + Bigram + Entity + Number retrieval scoring for EVERY sentence
        ret_scored: list[tuple[float, int]] = []
        for idx, eg in enumerate(pgs):
            s_raw = sent_raw_list[idx]
            s_st = sent_stems_list[idx]
            s_low = ascii_fold(eg.text)
            tot_w = 0.0
            hit_w = 0.0
            for qt in dict.fromkeys(q_toks_c):
                st = simple_stem(qt)
                c_w = float((idf_lookup or {}).get(st, oov_idf))
                l_w = float(local_idf.get(st, math.log(1.0 + n_sents)))
                w = 0.65 * l_w + 0.35 * c_w
                tot_w += w
                matched = (qt in s_raw) or (st in s_st)
                if not matched and qt in acros:
                    matched = any(pw in s_raw for pw in acros[qt].split() if len(pw) > 2)
                if not matched and self.config.enable_natural_logic:
                    matched = bool(self.lexicon.synonyms(qt) & (s_raw | s_st))
                if matched:
                    hit_w += w
            idf_cov = hit_w / max(1e-6, tot_w)
            bg_ov = (len(q_bigs & sent_bigrams_list[idx]) / max(1, len(q_bigs))) if q_bigs else 0.0
            ent_ov = 0.0
            if qg.entities:
                ehits = sum(
                    1 for e in qg.entities
                    if ascii_fold(e) in s_low
                    or (ascii_fold(e) in acros and acros[ascii_fold(e)] in s_low)
                    or any(simple_stem(ew) in s_st for ew in re.findall(r"[a-z0-9]+", ascii_fold(e)) if len(ew) > 2)
                )
                ent_ov = ehits / len(qg.entities)
            num_ov = (sum(1 for nm in q_nums if nm in s_raw or nm in s_low) / len(q_nums)) if q_nums else 0.0
            type_ok = 0.10 if self.aligner._check_answer_type_availability(qg, eg) else -0.06
            ret_sc = 0.65 * idf_cov + 0.18 * bg_ov + 0.16 * ent_ov + 0.14 * num_ov + type_ok
            ret_scored.append((ret_sc, idx))

        ret_scored.sort(key=lambda pair: (-pair[0], pair[1]))
        # Run full 1-WL + MacCartney Natural-Logic Alignment on top-3 retrieved candidate sentences!
        top_cands = ret_scored[: min(3, n_sents)]
        best_tuple: tuple[float, int, NaturalLogicAlignment, tuple[str, ...]] | None = None
        for ret_sc, idx in top_cands:
            eg = pgs[idx]
            prev_ents = pgs[idx - 1].entities[:2] if idx > 0 else ()
            al = self.aligner.align_sentence(
                qg,
                eg,
                evidence_index=idx,
                passage_graphs=pgs,
                passage_acronyms=acros,
                prev_subject_entities=prev_ents,
                use_role_alignment=self.config.enable_role_alignment,
                use_natural_logic=self.config.enable_natural_logic,
            )
            # Keep retrieval faithful to IDF topic match so contradictions in the true target sentence are exposed,
            # while giving a modest tie-breaker boost to sentences with better non-contradictory entailment!
            rank_sc = 0.72 * ret_sc + 0.18 * al.content_sent_cov + 0.10 * al.combined_alignment_score
            if best_tuple is None or rank_sc > best_tuple[0]:
                best_tuple = (rank_sc, idx, al, prev_ents)
        assert best_tuple is not None
        return best_tuple[1], best_tuple[2], best_tuple[3]

    def align_and_verify(
        self,
        question: str,
        evidence_sentences: Sequence[str],
        *,
        idf_lookup: Mapping[str, float] | None = None,
        exclude_spans: Sequence[str] = (),
    ) -> SemanticAssessment:
        """Run complete Stage S15 pipeline (Parse -> 1-WL NatLog Align -> Twin-E-Graph CF Defeat -> Span Extract)."""
        if not evidence_sentences:
            empty_g = self.parser.parse("", is_question=False)
            qg = self.parser.parse(question, is_question=True)
            al = self.aligner.align_sentence(qg, empty_g, evidence_index=0)
            scand = RoleSpanCandidate("", "empty", 0.0, 0, 0, 0, False)
            feats = extract_proof_features(al, None, scand, config=self.config)
            return SemanticAssessment(
                question=question,
                best_evidence_index=0,
                best_evidence_text="",
                alignment=al,
                counterfactual_proof=None,
                span_candidate=scand,
                proof_features=feats,
                answerability_score=0.0,
                should_abstain=True,
                abstain_reason="empty_evidence",
            )

        qg = self.parser.parse(question, is_question=True)
        pgs, acros = self._parse_passage_cached(evidence_sentences)
        best_idx, best_al, prev_ents = self._select_best_sentence(qg, pgs, acros, idf_lookup=idf_lookup)

        cf_proof: CounterfactualDefeatProof | None = None
        if self.config.enable_counterfactual_defeat:
            cf_proof = self.counterfactual.test_counterfactual_defeat(
                qg,
                pgs[best_idx],
                best_al,
                passage_graphs=pgs,
                passage_acronyms=acros,
                prev_subject_entities=prev_ents,
            )

        span_cand = self.span_extractor.extract_from_aligned(
            qg,
            pgs[best_idx],
            best_al,
            exclude_spans=exclude_spans,
            idf_lookup=idf_lookup,
        )
        feats = extract_proof_features(best_al, cf_proof, span_cand, config=self.config, question=question)
        prob_ans = self.calibrator.score_prob(feats)

        # Determine abstain decision & explicit proof-trace reason
        should_abstain = prob_ans < self.abstain_threshold
        if cf_proof is not None and cf_proof.defeated and should_abstain:
            reason = f"jtms_cf_defeat:{cf_proof.defeat_type}:{cf_proof.witness_substitution}"
        elif best_al.contradiction_reasons:
            reason = best_al.contradiction_reasons[0]
        elif should_abstain:
            reason = "natural_logic_support_below_threshold"
        else:
            reason = ""

        return SemanticAssessment(
            question=question,
            best_evidence_index=best_idx,
            best_evidence_text=evidence_sentences[best_idx],
            alignment=best_al,
            counterfactual_proof=cf_proof,
            span_candidate=span_cand,
            proof_features=feats,
            answerability_score=round(prob_ans, 6),
            should_abstain=should_abstain,
            abstain_reason=reason,
        )

    def extract_role_answer(
        self,
        question: str,
        evidence_sentences: Sequence[str],
        *,
        exclude_spans: Sequence[str] = (),
    ) -> RoleSpanCandidate:
        return self.align_and_verify(
            question,
            evidence_sentences,
            exclude_spans=exclude_spans,
        ).span_candidate

    def answer_extractive_qa(
        self,
        question: str,
        sentences: Sequence[str],
        *,
        sentence_ids: Sequence[str] | None = None,
    ) -> SemanticQAResult:
        assess = self.align_and_verify(question, sentences)
        idx = assess.best_evidence_index
        sid = sentence_ids[idx] if (sentence_ids and idx < len(sentence_ids)) else f"s{idx}"
        conf = (1.0 - assess.answerability_score) if assess.should_abstain else assess.answerability_score
        return SemanticQAResult(
            answer=None if assess.should_abstain else assess.span_candidate.span,
            abstained=assess.should_abstain,
            abstain_reason=assess.abstain_reason,
            confidence=round(max(0.0, min(1.0, conf)), 6),
            cited_sentence_index=idx,
            cited_sentence_id=sid,
            cited_sentence_text=assess.best_evidence_text,
            assessment=assess,
        )

    def answer_hotpot(self, item: Any) -> dict[str, Any]:
        if self._hotpot_solver is None:
            self._hotpot_solver = S15HotpotMultiHopSolver(
                lexicon=self.lexicon,
                parser=self.parser,
                aligner=self.aligner,
                span_extractor=self.span_extractor,
            )
        return self._hotpot_solver.predict(item)


class S15SquadV2Solver(OpenWorldSolver):
    """Freeze-enforced ``OpenWorldSolver`` wrapping ``SemanticNaturalLogicEngine`` for SQuAD 2.0."""

    solver_id: str = "s15_semantic_natural_logic"
    category: str = "s15_semantic_natural_logic"
    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False

    def __init__(
        self,
        *,
        seed: int = 101,
        config: S15AblationConfig | None = None,
        lexicon: SemanticLexicon | None = None,
        offline_mode: bool = False,
        allow_download: bool = False,
    ) -> None:
        super().__init__(seed=seed)
        self.config = config or S15AblationConfig()
        self.solver_id = (
            "s15_semantic_natural_logic"
            if self.config.ablation_id() == "s15_full"
            else f"s15_ablation_{self.config.ablation_id()}"
        )
        self.engine = SemanticNaturalLogicEngine(
            lexicon=lexicon,
            config=self.config,
            offline_mode=offline_mode,
            allow_download=allow_download,
        )
        self._idf: dict[str, float] = {}
        self._platt_answered: tuple[float, float] = (2.0, -0.5)
        self._platt_abstained: tuple[float, float] = (2.0, -0.5)
        self._val_roc_auc: float = 0.0

    @property
    def val_roc_auc(self) -> float:
        return self._val_roc_auc

    @staticmethod
    def compute_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
        """Exact Mann-Whitney U / ROC AUC (labels: 1 = answerable, 0 = unanswerable)."""
        pos = [s for s, y in zip(scores, labels) if y == 1]
        neg = [s for s, y in zip(scores, labels) if y == 0]
        if not pos or not neg:
            return 0.5
        wins = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / (len(pos) * len(neg))

    def fit(self, benchmark_id: str, train_examples: Sequence[OpenWorldTrainingExample]) -> None:
        """Fit corpus IDF and classical L2-regularized proof calibrator STRICTLY on ``train``."""
        self._require_unfrozen()
        # 1. Fit local IDF strictly from train passages
        df: Counter[str] = Counter()
        doc_count = 0
        for ex in train_examples:
            for ev in ex.observation.evidence_units:
                doc_count += 1
                seen = {
                    simple_stem(w)
                    for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(ev.text))
                    if len(w) > 1 and w not in STOPWORDS_GRAMMAR
                }
                for st in seen:
                    df[st] += 1
        self._idf = {
            st: round(math.log(1.0 + (doc_count - c + 0.5) / (c + 0.5)), 2)
            for st, c in df.items()
            if c >= (2 if len(df) > 1500 else 1)
        }

        # 2. Extract symbolic natural-logic & counterfactual proof features strictly on train
        feat_rows: list[dict[str, float]] = []
        labels: list[int] = []
        for ex in train_examples:
            sents = [u.text for u in ex.observation.evidence_units]
            assess = self.engine.align_and_verify(
                ex.observation.question_text, sents, idf_lookup=self._idf
            )
            feat_rows.append(assess.proof_features)
            labels.append(0 if ex.is_unanswerable else 1)

        if len(feat_rows) >= 12 and len(set(labels)) == 2:
            self.engine.calibrator.fit(feat_rows, labels)

    def calibrate(
        self, benchmark_id: str, val_examples: Sequence[OpenWorldTrainingExample]
    ) -> None:
        """Calibrate abstention threshold and Platt ECE sigmoid STRICTLY on ``validation``."""
        self._require_unfrozen()
        if not val_examples:
            return

        scored: list[tuple[OpenWorldTrainingExample, SemanticAssessment]] = []
        val_scores: list[float] = []
        val_labels: list[int] = []
        for ex in val_examples:
            sents = [u.text for u in ex.observation.evidence_units]
            assess = self.engine.align_and_verify(
                ex.observation.question_text, sents, idf_lookup=self._idf
            )
            scored.append((ex, assess))
            val_scores.append(assess.answerability_score)
            val_labels.append(0 if ex.is_unanswerable else 1)

        self._val_roc_auc = round(self.compute_roc_auc(val_scores, val_labels), 6)

        # Threshold selection STRICTLY on validation:
        # Target strong overall SQuAD F1 while satisfying preregistered epistemic operating region
        # (unanswerable recall >= 0.70 and false abstention <= 0.30 on validation whenever feasible,
        # otherwise maximizing balanced F1 + recall-precision tradeoff without blanket abstention).
        cands = sorted(set(round(s, 4) for s in val_scores))
        if len(cands) > 120:
            step = max(1, len(cands) // 120)
            cands = cands[::step]
        best_th = 0.50
        best_obj = -1e9
        n_ans = sum(1 for ex, _ in scored if not ex.is_unanswerable)
        n_unans = sum(1 for ex, _ in scored if ex.is_unanswerable)

        for th in cands:
            unans_tp = 0
            ans_fp = 0
            f1_sum = 0.0
            for ex, assess in scored:
                pred_abs = assess.answerability_score < th
                if ex.is_unanswerable:
                    if pred_abs:
                        unans_tp += 1
                        f1_sum += 1.0
                else:
                    if pred_abs:
                        ans_fp += 1
                    else:
                        f1_sum += _approx_token_f1(assess.span_candidate.span, ex.target_answer or "")
            unans_rec = unans_tp / max(1, n_unans)
            false_abs = ans_fp / max(1, n_ans)
            overall_f1 = f1_sum / len(scored)
            # Reject degenerate blanket abstention (> 35% false abstention on validation)
            if false_abs > 0.35:
                continue
            # Strongly reward meeting G2 operating region (unans_rec >= 0.70, false_abs <= 0.30 on val)
            obj = overall_f1
            if unans_rec >= 0.70 and false_abs <= 0.30:
                obj += 0.40
            elif unans_rec >= 0.68 and false_abs <= 0.32:
                obj += 0.25
            elif unans_rec >= 0.64 and false_abs <= 0.30:
                obj += 0.16
            else:
                obj += 0.25 * min(0.75, unans_rec) - 0.30 * max(0.0, false_abs - 0.28)
            if obj > best_obj:
                best_obj = obj
                best_th = th

        self.engine.abstain_threshold = float(best_th)

        # Fit 2-parameter Platt confidence calibrators separately on answered vs abstained validation sets (for ECE <= 0.15!)
        ans_xs: list[float] = []
        ans_ys: list[float] = []
        abs_xs: list[float] = []
        abs_ys: list[float] = []
        for ex, assess in scored:
            pred_abs = assess.answerability_score < best_th
            if pred_abs:
                abs_xs.append(1.0 - assess.answerability_score)
                abs_ys.append(1.0 if ex.is_unanswerable else 0.0)
            else:
                ans_xs.append(assess.answerability_score)
                if ex.is_unanswerable:
                    ans_ys.append(0.0)
                else:
                    f1 = _approx_token_f1(assess.span_candidate.span, ex.target_answer or "")
                    ans_ys.append(1.0 if f1 >= 0.5 else 0.0)

        self._platt_answered = _fit_platt_2param(ans_xs, ans_ys)
        self._platt_abstained = _fit_platt_2param(abs_xs, abs_ys)

    def predict(self, observation: OpenWorldObservation) -> OpenWorldPrediction:
        """Predict answer or abstain strictly from public observation with ZERO memory writes."""
        sents = [u.text for u in observation.evidence_units]
        assess = self.engine.align_and_verify(
            observation.question_text, sents, idf_lookup=self._idf
        )
        abstained = assess.should_abstain
        if abstained:
            a, b = self._platt_abstained
            conf = _sigmoid(a * (1.0 - assess.answerability_score) + b)
            cited_ids: tuple[str, ...] = ()
            cited_spans: tuple[str, ...] = ()
            pred_ans: str | None = None
        else:
            a, b = self._platt_answered
            conf = _sigmoid(a * assess.answerability_score + b)
            idx = assess.best_evidence_index
            eid = (
                observation.evidence_units[idx].evidence_id
                if idx < len(observation.evidence_units)
                else ""
            )
            cited_ids = (eid,) if eid else ()
            cited_spans = (assess.span_candidate.span,)
            pred_ans = assess.span_candidate.span

        conf = max(0.01, min(0.99, conf))
        return OpenWorldPrediction(
            task_id=observation.task_id,
            benchmark_id=observation.benchmark_id,
            predicted_answer=pred_ans,
            abstained=abstained,
            abstain_reason=assess.abstain_reason,
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=cited_ids,
            cited_evidence_spans=cited_spans,
            memory_reads=len(observation.evidence_units),
            memory_writes=0,
            metadata={
                "answerability_score": assess.answerability_score,
                "entailment_relation": assess.alignment.entailment_relation.value,
                "role_source": assess.span_candidate.role_source,
                "contradiction_reasons": list(assess.alignment.contradiction_reasons),
                "cf_defeat": (
                    assess.counterfactual_proof.to_dict()
                    if assess.counterfactual_proof is not None
                    else None
                ),
            },
        )

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = {
            "ablation": self.config.ablation_id(),
            "abstain_threshold": self.engine.abstain_threshold,
            "weights": self.engine.calibrator.weights,
            "bias": self.engine.calibrator.bias,
            "platt_answered": list(self._platt_answered),
            "platt_abstained": list(self._platt_abstained),
            "idf": self._idf,
        }
        raw = canonical_json_bytes(payload)
        return SolverMemoryFootprint(
            serialized_bytes=len(raw),
            compressed_mdl_bits=compressed_bit_length(raw),
            active_entry_count=len(self._idf) + len(self.engine.calibrator.weights),
            external_readonly_pack_entries=self.engine.lexicon.oewn_entry_count if self.engine.lexicon.oewn_ready else 0,
            details={
                "oewn_ready": self.engine.lexicon.oewn_ready,
                "verbnet_ready": self.engine.lexicon.verbnet_ready,
            },
        )
