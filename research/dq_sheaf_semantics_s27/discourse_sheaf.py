"""Stage S27 Organ 2: Cellular Discourse Sheaf 1-Cocycle Solver & Benchmark Solvers (`discourse_sheaf.py`).

Implements Mirror 7 v2 Pillar I §1.5 (100% CPU-native, non-neural, zero-backprop, zero leakage):
1. **Cellular Discourse Sheaf (`CellularDiscourseSheaf`)**:
   - Models multi-clause discourse graphs `G_D = (V_D, E_D)` with typed morphisms (`CAUSE`,
     `EFFECT`, `CONTRAST`, `TEMPORAL`, `ELABORATION`).
   - Evaluates antisymmetric 1-cocycle obstruction energy `E_sheaf(omega)` via `TropicalJTMS` +
     `DQQuotientIndex` (Quotient Causal CSR 1-hop/2-hop + Dual-Fiber `H_pol` + Polarity
     Involution `J_neg` + Contrastive Antonym Repulsion `E_rep`) + S26 `InfinigramCTWv2LM`.
2. **`S27DQSheafCOPASolver`**:
   - Strictly single-item stateless inference (`0` cross-item pairing!).
   - Antisymmetric choice-delta scoring over Quotient E-Classes with frozen-train `sym_bal`
     centering (`E_P[Margin] = 0`).
3. **`S27DQSheafWinoSolver`**:
   - Composes S22 `DynamicDiscourseBinder` entity-state frames with `CellularDiscourseSheaf`,
     Quotient E-Class predicate compatibility, `E_rep` antonym repulsion, Dual-Fiber `H_pol`
     polarity involution, and proper-name-neutralized S26 `InfinigramCTWv2LM` contrastive PMI.
4. **`S27DQSheafSquadV2Solver`**:
   - Feeds `DQQuotientIndex` equivalence, `WeightedMinHash64` directional inclusion, `E_rep`
     antonym repulsion, Dual-Fiber polarity mismatch, and Cellular Discourse Sheaf clause
     alignment directly into S15/S22 MacCartney Natural Logic & `TropicalJTMS` counterfactual defeat.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import TropicalJTMS
from research.cross_organ_fusion_s22.contracts import S22AblationConfig
from research.cross_organ_fusion_s22.discourse_binder import (
    DynamicDiscourseBinder,
    S22DiscourseWinoSolver,
)
from research.cross_organ_fusion_s22.mirrored_copa import (
    ContrastiveChoiceDeltaCOPASolver,
    _PHRASAL_EXPANSIONS,
    _POLAR_PARTICLES,
)
from research.cross_organ_fusion_s22.squad_fusion import (
    ALL_S22_SQUAD_FEATURES,
    CrossOrganSquadV2Solver,
    S22_EXTRA_PRIOR_WEIGHTS,
)
from research.cvm_succinct_os_s26.contracts import D_POL, D_SYN, POL_BLOCKS, SYN_BLOCKS
from research.cvm_succinct_os_s26.hmih_index import (
    BitSlicedFiberBundle,
    angular_cosine_estimate,
    hamming_dual10240,
    invert_polarity_fiber,
    pack_dual_fiber_10240,
    permute_fiber_hv,
    unpack_dual_fiber_10240,
)
from research.dq_sheaf_semantics_s27.contracts import (
    S27AblationConfig,
    TAU_POL,
    TAU_SYN,
    THETA_EQ_INC,
    THETA_SUB_INC,
)
from research.dq_sheaf_semantics_s27.dq_compiler import (
    DQQuotientIndex,
    REL_CAUSE_FWD,
    REL_CONTRAST,
    REL_HINDER,
    REL_PROP,
    REL_ROLE_O,
    REL_ROLE_X,
    _extract_clause_stems,
    _norm_stem,
)
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.quotient_bsc import NEGATION_WORDS, STOPWORDS, canonical_stem
from research.event_commonsense_s16.winogrande_solver import WinoItem
from research.open_world.contracts import (
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldTrainingExample,
    SolverFrozenError,
    SolverMemoryFootprint,
    canonical_json_bytes,
    compressed_bit_length,
)
from research.semantic_logic_s15.engine import (
    DEFAULT_SYMBOLIC_WEIGHTS,
    _fit_platt_2param,
    _sigmoid,
)


# ---------------------------------------------------------------------------
# Cellular Discourse Sheaf 1-Cocycle Engine (Pillar I §1.5)
# ---------------------------------------------------------------------------

_CAUSE_CONNS = frozenset({"because", "since", "as", "for", "considering"})
_EFFECT_CONNS = frozenset({"so", "therefore", "thus", "hence", "consequently"})
_CONTRAST_CONNS = frozenset(
    {"but", "although", "though", "however", "yet", "whereas", "while", "despite", "instead", "unlike"}
)
_TEMPORAL_CONNS = frozenset({"after", "before", "then", "later", "afterward", "afterwards", "until", "when"})

_GENERIC_ACTORS = frozenset(
    {"man", "woman", "boy", "girl", "person", "people", "guy", "lady", "someone", "somebody", "he", "she", "they"}
)


def classify_connective(conn: str) -> str:
    """Map raw connective string to canonical Sheaf discourse morphism type."""
    c = conn.casefold().strip()
    if not c:
        return "ELABORATION"
    toks = set(c.split())
    if toks & _CONTRAST_CONNS:
        return "CONTRAST"
    if toks & _CAUSE_CONNS:
        return "CAUSE"
    if toks & _EFFECT_CONNS:
        return "EFFECT"
    if toks & _TEMPORAL_CONNS:
        return "TEMPORAL"
    return "ELABORATION"


@dataclass(frozen=True)
class ClauseStalk:
    """Stalk `S(C_u)` over a discourse clause `C_u`: Quotient E-Classes + Dual-Fiber HV."""

    text: str
    stems: tuple[str, ...]
    eclasses: tuple[int, ...]
    state_hv: int
    negated: bool


@dataclass(frozen=True)
class SheafCocycleResult:
    """Auditable Cellular Discourse Sheaf 1-cocycle obstruction result."""

    obstruction_energy: float  # Lower = more coherent (tropical minimization)
    coherence_score: float     # -obstruction_energy (higher = more coherent)
    quotient_1hop: float
    quotient_2hop: float
    dual_fiber_pol: float
    repulsion_signal: float
    jtms_contradiction: bool


class CellularDiscourseSheaf:
    """Cellular Discourse Sheaf 1-Cocycle Solver backed by `DQQuotientIndex` & `TropicalJTMS`."""

    def __init__(
        self,
        dq_index: DQQuotientIndex,
        *,
        ablation: S27AblationConfig | None = None,
    ) -> None:
        self.dq = dq_index
        self.ablation = ablation or S27AblationConfig()

    def build_stalk(self, text: str, *, extra_stems: Sequence[str] = (), negated_override: bool | None = None) -> ClauseStalk:
        stems_raw, has_neg = _extract_clause_stems(text, include_phrasal=True)
        # Expand phrasal verbs into canonical semantic stems
        expanded: list[str] = []
        for s in stems_raw:
            if s in _GENERIC_ACTORS:
                continue
            expanded.append(s)
            if "_" in s:
                parts = s.split("_", 1)
                exp = _PHRASAL_EXPANSIONS.get((parts[0], parts[1]))
                if exp is not None:
                    for est in exp[0][:2]:
                        nst = _norm_stem(est)
                        if nst:
                            expanded.append(nst)
        for es in extra_stems:
            nst = es if "_" in es else _norm_stem(es)
            if nst and nst not in _GENERIC_ACTORS:
                expanded.append(nst)

        # Deduplicate preserving order
        seen: set[str] = set()
        uniq_stems: list[str] = []
        for s in expanded:
            if s not in seen:
                seen.add(s)
                uniq_stems.append(s)

        neg = has_neg if negated_override is None else bool(negated_override)

        ecs: list[int] = []
        syn_b = BitSlicedFiberBundle(D_SYN, planes_k=10)
        pol_b = BitSlicedFiberBundle(D_POL, planes_k=10)
        for idx, s in enumerate(uniq_stems[:10]):
            ec = self.dq.eclass_of(s)
            if ec >= 0 and ec not in ecs:
                ecs.append(ec)
            hv = self.dq.centroid_hv_of(s) if self.ablation.enable_dual_fiber_quotient else self.dq.hv_of(s)
            sh, ph = unpack_dual_fiber_10240(hv)
            w = 3 if idx < 3 else 2
            syn_b.add(sh, w)
            pol_b.add(ph, w)

        if syn_b.total_weight == 0:
            state_hv = self.dq.hv_of(text)
        else:
            state_hv = pack_dual_fiber_10240(syn_b.binary(), pol_b.binary())
        if neg:
            state_hv = invert_polarity_fiber(state_hv)

        return ClauseStalk(
            text=text,
            stems=tuple(uniq_stems),
            eclasses=tuple(ecs),
            state_hv=state_hv,
            negated=neg,
        )

    def evaluate_edge_cocycle(
        self,
        stalk_u: ClauseStalk,
        stalk_v: ClauseStalk,
        morphism: str,
    ) -> SheafCocycleResult:
        """Compute tropical 1-cocycle obstruction energy across `u --morphism--> v`.

        Morphism semantics:
        - `EFFECT` / `TEMPORAL`: `u` causes/precedes `v` (`u ->_CAUSE_FWD v`).
        - `CAUSE`: `v` causes `u` (`v ->_CAUSE_FWD u`).
        - `CONTRAST`: applies Polarity Involution `J_neg` on `v`'s `H_pol`, rewarding `E_rep`
          and `REL_HINDER` / `REL_CONTRAST`.
        - `ELABORATION`: symmetric Quotient coherence + Dual-Fiber `H_pol` agreement.
        """
        use_q = self.ablation.enable_dual_fiber_quotient
        use_rep = self.ablation.enable_antonym_repulsion

        src_s, dst_s = (stalk_v, stalk_u) if morphism == "CAUSE" else (stalk_u, stalk_v)

        # 1. Quotient Causal CSR 1-hop & 2-hop log-odds
        q1_fwd = 0.0
        q1_hin = 0.0
        q2_fwd = 0.0
        q1_cnt = 0
        if use_q and src_s.eclasses and dst_s.eclasses:
            best_1 = 0.0
            best_h = 0.0
            best_2 = 0.0
            sum_1 = 0.0
            for c1 in src_s.eclasses[:6]:
                for c2 in dst_s.eclasses[:6]:
                    if c1 == c2:
                        continue
                    p_fwd = self.dq.quotient_transition_pmi(c1, c2, REL_CAUSE_FWD)
                    p_rx = 0.45 * self.dq.quotient_transition_pmi(c1, c2, REL_ROLE_X)
                    p_pr = 0.35 * self.dq.quotient_transition_pmi(c1, c2, REL_PROP)
                    p_eff = max(p_fwd, p_rx, p_pr)
                    if p_eff > 0.0:
                        sum_1 += p_eff
                        q1_cnt += 1
                        if p_eff > best_1:
                            best_1 = p_eff
                    p_h = self.dq.quotient_transition_pmi(c1, c2, REL_HINDER)
                    p_ct = 0.65 * self.dq.quotient_transition_pmi(c1, c2, REL_CONTRAST)
                    ph_eff = max(p_h, p_ct)
                    if ph_eff > best_h:
                        best_h = ph_eff
                    p2 = self.dq.quotient_2hop_pmi(c1, c2, REL_CAUSE_FWD)
                    if p2 > best_2:
                        best_2 = p2
            q1_fwd = 0.65 * best_1 + 0.35 * (sum_1 / float(max(1, q1_cnt)))
            q1_hin = best_h
            q2_fwd = best_2

        # 2. Dual-Fiber Polarity Congruence with Polarity Involution J_neg on CONTRAST
        hv_u = stalk_u.state_hv
        hv_v = invert_polarity_fiber(stalk_v.state_hv) if morphism == "CONTRAST" else stalk_v.state_hv
        _, d_syn, d_pol = hamming_dual10240(hv_u, hv_v)
        cos_pol = angular_cosine_estimate(d_pol, D_POL) if use_q else 0.0

        # 3. Contrastive Antonym Repulsion E_rep across clause predicates
        rep_hits = 0
        if use_rep and stalk_u.stems and stalk_v.stems:
            for su in stalk_u.stems[:8]:
                for sv in stalk_v.stems[:8]:
                    if self.dq.is_repulsed(su, sv):
                        rep_hits += 1

        # Polarity sign under negation / contrast
        polarity_flip = (stalk_u.negated != stalk_v.negated) ^ (morphism == "CONTRAST")
        if polarity_flip:
            # Under contrast or single-side negation, repulsion & hinder are COHERENT!
            rep_signal = min(2.0, float(rep_hits)) * 0.85
            causal_signal = 0.55 * q1_hin - 0.35 * q1_fwd
        else:
            # Under affirmed causal/effect, repulsion & hinder are CONTRADICTIONS!
            rep_signal = -min(2.0, float(rep_hits)) * 0.85
            causal_signal = q1_fwd + 0.45 * q2_fwd - 0.70 * q1_hin

        # 4. TropicalJTMS consistency audit
        jtms = TropicalJTMS()
        if causal_signal > 0.25:
            jtms.assert_fact("sheaf_coherent", True)
        if rep_signal < -0.50:
            jtms.assert_fact("sheaf_conflict", True)
        elif rep_signal > 0.50:
            jtms.assert_fact("sheaf_contrast_match", True)
        jtms_contra = jtms.query("sheaf_conflict") is not None

        coherence = 0.48 * causal_signal + 0.30 * cos_pol + 0.22 * rep_signal
        return SheafCocycleResult(
            obstruction_energy=-coherence,
            coherence_score=coherence,
            quotient_1hop=q1_fwd - 0.65 * q1_hin,
            quotient_2hop=q2_fwd,
            dual_fiber_pol=cos_pol,
            repulsion_signal=rep_signal,
            jtms_contradiction=jtms_contra,
        )


# ---------------------------------------------------------------------------
# L2-Regularized Logistic Weight Fitter (Pure Stdlib, Train-Only)
# ---------------------------------------------------------------------------


def _fit_antisymmetric_weights(
    feature_deltas: Sequence[Sequence[float]],
    labels_pos: Sequence[int],  # 1 if option 0/1 is gold, 0 otherwise
    *,
    prior_weights: Sequence[float],
    l2_reg: float = 0.35,
    lr: float = 0.08,
    epochs: int = 80,
) -> list[float]:
    """Fit zero-intercept antisymmetric weights strictly on train split (0 val/test peeking)."""
    d = len(prior_weights)
    if not feature_deltas or d == 0:
        return list(prior_weights)
    w = [float(x) for x in prior_weights]
    n = float(len(feature_deltas))
    for ep in range(epochs):
        step = lr / (1.0 + 0.025 * ep)
        grad = [0.0] * d
        for x, y in zip(feature_deltas, labels_pos):
            z = sum(w[j] * x[j] for j in range(d))
            p = _sigmoid(z)
            err = float(y) - p
            for j in range(d):
                grad[j] += err * x[j]
        for j in range(d):
            # L2 shrink toward prior_weights (prevents overfitting on 480-698 train items!)
            w[j] += step * ((grad[j] / n) - l2_reg * (w[j] - prior_weights[j]))
    return w


# ---------------------------------------------------------------------------
# 1. S27 Balanced COPA Solver (Strictly Single-Item Stateless!)
# ---------------------------------------------------------------------------

S27_COPA_FEATURE_NAMES: tuple[str, ...] = (
    "dq_quotient_1hop_z",
    "dq_quotient_2hop_z",
    "dq_dual_fiber_pol_z",
    "dq_antonym_repulsion_z",
    "sheaf_cocycle_delta_z",
    "s26_infinigram_pmi_z",
    "s22_margin_z",
)

_S27_COPA_PRIOR: tuple[float, ...] = (0.55, 0.35, 0.30, 0.45, 0.50, 0.45, 1.35)


class S27DQSheafCOPASolver:
    """Strictly Single-Item Stateless Balanced COPA Solver (`DQ-RSB` + `CellularDiscourseSheaf`).

    NEVER inspects or pairs multiple evaluation items: every `predict(obs)` call operates purely
    on `(obs.query, obs.choices, obs.metadata)` using frozen `train`-fitted weights and a frozen
    `train` premise anchor pool for `sym_bal` choice-prior cancellation.
    """

    def __init__(
        self,
        dq_index: DQQuotientIndex,
        *,
        ablation: S27AblationConfig | None = None,
        kb: EventualityKB | None = None,
        oewn: Any = None,
        disk_pmi: Any = None,
        s26_lm: Any = None,
        shared_s22_solver: ContrastiveChoiceDeltaCOPASolver | None = None,
        shared_s22_cache: dict[str, OpenWorldPrediction] | None = None,
    ) -> None:
        self.dq = dq_index
        self.ablation = ablation or S27AblationConfig()
        self.sheaf = CellularDiscourseSheaf(dq_index, ablation=self.ablation)
        self.s26_lm = s26_lm
        self._shared_s22 = shared_s22_solver is not None
        self._s22_cache: dict[str, OpenWorldPrediction] = shared_s22_cache if shared_s22_cache is not None else {}
        self.s22_solver = shared_s22_solver if shared_s22_solver is not None else ContrastiveChoiceDeltaCOPASolver(
            ablation=S22AblationConfig(),
            event_kb=kb,
            open_lexicon=oewn,
            disk_pmi_store=disk_pmi,
            infinigram_lm=None,  # Fast S26 InfinigramCTWv2LM (<0.5ms) replaces slow S22 disk-seek!
        )
        self.weights: list[float] = list(_S27_COPA_PRIOR)
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self._train_anchor_stalks: list[ClauseStalk] = []
        self._frozen: bool = False
        self._post_freeze_writes: int = 0
        self._pmi_cache: dict[tuple[str, str], float] = {}

    def freeze(self) -> None:
        self._frozen = True
        self.s22_solver.freeze()

    @property
    def post_freeze_writes(self) -> int:
        return self._post_freeze_writes + self.s22_solver.post_freeze_writes

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = canonical_json_bytes(
            {
                "weights": [round(x, 6) for x in self.weights],
                "platt_a": round(self.platt_a, 6),
                "platt_b": round(self.platt_b, 6),
                "anchors": len(self._train_anchor_stalks),
                "variant": self.ablation.variant_id(),
            }
        )
        return SolverMemoryFootprint(
            serialized_bytes=len(payload),
            compressed_mdl_bits=compressed_bit_length(payload),
            active_entry_count=len(self.weights) + len(self._train_anchor_stalks),
        )

    def _s26_pmi(self, span_a: str, span_b: str) -> float:
        if self.s26_lm is None:
            return 0.0
        key = (span_a, span_b)
        v = self._pmi_cache.get(key)
        if v is not None:
            return v
        try:
            val = float(self.s26_lm.score_contrastive_pmi(span_a, span_b, mode="token"))
        except Exception:
            val = 0.0
        if len(self._pmi_cache) < 16384:
            self._pmi_cache[key] = val
        return val

    def _extract_choice_deltas(self, premise: str, c0: str, c1: str) -> tuple[ClauseStalk, ClauseStalk, ClauseStalk]:
        st_p = self.sheaf.build_stalk(premise)
        s0_raw, neg0 = _extract_clause_stems(c0, include_phrasal=True)
        s1_raw, neg1 = _extract_clause_stems(c1, include_phrasal=True)
        set0 = set(s0_raw)
        set1 = set(s1_raw)
        d0 = [s for s in s0_raw if s not in set1] or s0_raw
        d1 = [s for s in s1_raw if s not in set0] or s1_raw
        st_0 = self.sheaf.build_stalk(" ".join(d0), negated_override=neg0)
        st_1 = self.sheaf.build_stalk(" ".join(d1), negated_override=neg1)
        return (st_p, st_0, st_1)

    def _raw_pair_channels(
        self,
        st_p: ClauseStalk,
        st_c: ClauseStalk,
        premise_text: str,
        choice_text: str,
        ask_for: str,
    ) -> tuple[float, float, float, float, float, float]:
        morphism = "CAUSE" if ask_for == "cause" else "EFFECT"
        if self.ablation.enable_discourse_sheaf:
            res = self.sheaf.evaluate_edge_cocycle(st_p, st_c, morphism)
            q1, q2, pol, rep, sheaf_coh = (
                res.quotient_1hop,
                res.quotient_2hop,
                res.dual_fiber_pol,
                res.repulsion_signal,
                res.coherence_score,
            )
        else:
            # Ablated sheaf: raw Quotient 1-hop/2-hop & polarity without morphism/JTMS cocycle
            res = self.sheaf.evaluate_edge_cocycle(st_p, st_c, "ELABORATION")
            q1, q2, pol, rep, sheaf_coh = (
                res.quotient_1hop,
                res.quotient_2hop,
                res.dual_fiber_pol,
                res.repulsion_signal,
                0.0,
            )

        if ask_for == "cause":
            pmi = self._s26_pmi(choice_text, premise_text)
        else:
            pmi = self._s26_pmi(premise_text, choice_text)

        return (q1, q2, pol, rep, sheaf_coh, pmi)

    def _extract_item_features(self, obs: OpenWorldObservation) -> list[float]:
        premise = str(obs.prompt_text or obs.question_text)
        ask_for = str(obs.relation_direction or obs.public_metadata.get("ask_for") or "effect").casefold()
        c0 = str(obs.candidate_choices[0]) if len(obs.candidate_choices) > 0 else ""
        c1 = str(obs.candidate_choices[1]) if len(obs.candidate_choices) > 1 else ""

        # S22 baseline margin (cached across S27 ablations since frozen S22 is identical)
        s22_pred = self._s22_cache.get(obs.task_id)
        if s22_pred is None:
            s22_pred = self.s22_solver.predict(obs)
            self._s22_cache[obs.task_id] = s22_pred
        s22_conf = float(s22_pred.confidence)
        s22_idx = int(s22_pred.predicted_choice_index or 0)
        s22_margin = (s22_conf - 0.5) * (2.0 if s22_idx == 0 else -2.0)

        if self.ablation.s22_baseline_only:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s22_margin]

        st_p, st_0, st_1 = self._extract_choice_deltas(premise, c0, c1)
        ch0 = self._raw_pair_channels(st_p, st_0, premise, c0, ask_for)
        ch1 = self._raw_pair_channels(st_p, st_1, premise, c1, ask_for)

        # Single-item sym_bal choice-prior centering over frozen train anchor premises (independent of P!)
        if self._train_anchor_stalks:
            n_anc = len(self._train_anchor_stalks)
            mu0 = [0.0] * 5
            mu1 = [0.0] * 5
            morphism = "CAUSE" if ask_for == "cause" else "EFFECT"
            for anc in self._train_anchor_stalks:
                r0 = self.sheaf.evaluate_edge_cocycle(anc, st_0, morphism)
                r1 = self.sheaf.evaluate_edge_cocycle(anc, st_1, morphism)
                mu0[0] += r0.quotient_1hop
                mu0[1] += r0.quotient_2hop
                mu0[2] += r0.dual_fiber_pol
                mu0[3] += r0.repulsion_signal
                mu0[4] += r0.coherence_score if self.ablation.enable_discourse_sheaf else 0.0
                mu1[0] += r1.quotient_1hop
                mu1[1] += r1.quotient_2hop
                mu1[2] += r1.dual_fiber_pol
                mu1[3] += r1.repulsion_signal
                mu1[4] += r1.coherence_score if self.ablation.enable_discourse_sheaf else 0.0
            inv_a = 1.0 / float(n_anc)
            deltas = [(ch0[k] - mu0[k] * inv_a) - (ch1[k] - mu1[k] * inv_a) for k in range(5)]
        else:
            deltas = [ch0[k] - ch1[k] for k in range(5)]

        deltas.append((ch0[5] - ch1[5]) * 0.15)  # S26 InfiniGram PMI delta
        deltas.append(s22_margin)
        return deltas

    def fit(
        self,
        train_examples: Sequence[OpenWorldTrainingExample],
        val_examples: Sequence[OpenWorldTrainingExample] | None = None,
    ) -> dict[str, Any]:
        if self._frozen:
            raise SolverFrozenError("S27DQSheafCOPASolver is frozen")

        # 1. Fit underlying S22 solver strictly on train (skip if already fitted & frozen)
        if not self._shared_s22:
            self.s22_solver.fit("balanced_copa", train_examples)
            if val_examples:
                self.s22_solver.calibrate("balanced_copa", val_examples)
            self.s22_solver.freeze()

        # 2. Sample 24 evenly spaced frozen train premise anchors for single-item sym_bal centering
        step = max(1, len(train_examples) // 24)
        self._train_anchor_stalks = [
            self.sheaf.build_stalk(str(ex.observation.prompt_text or ex.observation.question_text))
            for ex in train_examples[::step][:24]
        ]

        if not self.ablation.s22_baseline_only:
            feats: list[list[float]] = []
            labels: list[int] = []
            for ex in train_examples:
                feats.append(self._extract_item_features(ex.observation))
                labels.append(1 if int(ex.target_choice_index or 0) == 0 else 0)
            self.weights = _fit_antisymmetric_weights(
                feats,
                labels,
                prior_weights=_S27_COPA_PRIOR,
                l2_reg=0.40,
                lr=0.08,
                epochs=80,
            )

        # 3. Monotonic Platt ECE calibration strictly on val (0 decision boundary tuning!)
        if val_examples:
            scores: list[float] = []
            correct: list[int] = []
            for ex in val_examples:
                fv = self._extract_item_features(ex.observation)
                margin = sum(w * x for w, x in zip(self.weights, fv))
                pred_idx = 0 if margin >= 0.0 else 1
                scores.append(abs(margin))
                correct.append(1 if pred_idx == int(ex.target_choice_index or 0) else 0)
            self.platt_a, self.platt_b = _fit_platt_2param(scores, correct)

        return {
            "weights": {k: round(v, 4) for k, v in zip(S27_COPA_FEATURE_NAMES, self.weights)},
            "platt_a": round(self.platt_a, 4),
            "platt_b": round(self.platt_b, 4),
            "train_anchors": len(self._train_anchor_stalks),
        }

    def predict(self, obs: OpenWorldObservation) -> OpenWorldPrediction:
        if self.ablation.s22_baseline_only:
            return self.s22_solver.predict(obs)
        fv = self._extract_item_features(obs)
        margin = sum(w * x for w, x in zip(self.weights, fv))
        pred_idx = 0 if margin >= 0.0 else 1
        pred_text = str(obs.candidate_choices[pred_idx]) if pred_idx < len(obs.candidate_choices) else str(pred_idx)
        conf = max(0.501, min(0.995, _sigmoid(self.platt_a * abs(margin) + self.platt_b)))
        cited = (obs.evidence_units[0].evidence_id,) if obs.evidence_units else ()
        return OpenWorldPrediction(
            task_id=obs.task_id,
            benchmark_id=obs.benchmark_id,
            predicted_answer=pred_text,
            predicted_choice_index=pred_idx,
            abstained=False,
            abstain_reason="",
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=cited,
            metadata={"margin": round(margin, 5), "variant": self.ablation.variant_id()},
        )


# ---------------------------------------------------------------------------
# 2. S27 WinoGrande-1267 Cellular Discourse Sheaf Solver
# ---------------------------------------------------------------------------

S27_WINO_FEATURE_NAMES: tuple[str, ...] = (
    "sheaf_quotient_1hop_delta",
    "sheaf_quotient_2hop_delta",
    "sheaf_dual_fiber_pol_delta",
    "sheaf_antonym_repulsion_delta",
    "sheaf_cocycle_energy_delta",
    "s26_neutralized_pmi_delta",
    "s22_wino_margin",
)

_S27_WINO_PRIOR: tuple[float, ...] = (0.50, 0.30, 0.35, 0.65, 0.55, 0.50, 1.15)


class S27DQSheafWinoSolver:
    """Cellular Discourse Sheaf + DQ-RSB Entity-State Coreference Solver for WinoGrande-1267.

    Strictly antisymmetric (`Delta(e1, e2) = -Delta(e2, e1)`), proper-name neutralized (zero
    name-frequency bias), and fitted strictly on `train_s \\ train_xs` + `train_xs` (`0` dev peeking).
    """

    def __init__(
        self,
        dq_index: DQQuotientIndex,
        *,
        ablation: S27AblationConfig | None = None,
        kb: EventualityKB | None = None,
        oewn: Any = None,
        disk_pmi: Any = None,
        s26_lm: Any = None,
        shared_s22_solver: S22DiscourseWinoSolver | None = None,
        shared_s22_cache: dict[str, float] | None = None,
    ) -> None:
        self.dq = dq_index
        self.ablation = ablation or S27AblationConfig()
        self.sheaf = CellularDiscourseSheaf(dq_index, ablation=self.ablation)
        self.s26_lm = s26_lm
        self.binder = DynamicDiscourseBinder(event_kb=kb, open_lexicon=oewn)
        self._shared_s22 = shared_s22_solver is not None
        self._s22_cache: dict[str, float] = shared_s22_cache if shared_s22_cache is not None else {}
        self.s22_solver = shared_s22_solver if shared_s22_solver is not None else S22DiscourseWinoSolver(
            ablation=S22AblationConfig(),
            event_kb=kb,
            open_lexicon=oewn,
            disk_pmi_store=disk_pmi,
            infinigram_lm=None,  # Fast S26 InfinigramCTWv2LM replaces slow S22 disk-seek SA!
        )
        self.weights_pn: list[float] = list(_S27_WINO_PRIOR)
        self.weights_cn: list[float] = list(_S27_WINO_PRIOR)
        self._pmi_cache: dict[tuple[str, str], float] = {}

    def _s26_pmi(self, span_a: str, span_b: str) -> float:
        if self.s26_lm is None or not span_a or not span_b:
            return 0.0
        key = (span_a, span_b)
        v = self._pmi_cache.get(key)
        if v is not None:
            return v
        try:
            val = float(self.s26_lm.score_contrastive_pmi(span_a, span_b, mode="token"))
        except Exception:
            val = 0.0
        if len(self._pmi_cache) < 16384:
            self._pmi_cache[key] = val
        return val

    def _is_proper_name_item(self, item: WinoItem) -> bool:
        o1 = item.option1.strip()
        o2 = item.option2.strip()
        return bool(o1 and o2 and o1[0].isupper() and o2[0].isupper())

    def _extract_item_features(self, item: WinoItem) -> tuple[list[float], bool]:
        is_pn = self._is_proper_name_item(item)
        signed_s22 = self._s22_cache.get(item.item_id)
        if signed_s22 is None:
            signed_s22 = float(self.s22_solver.score_margin(item))
            self._s22_cache[item.item_id] = signed_s22

        if self.ablation.s22_baseline_only:
            return ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, signed_s22], is_pn)

        ctx = self.binder.decompose_wino_item(item)
        f1 = ctx.frame1
        f2 = ctx.frame2
        morphism = classify_connective(ctx.connective) if self.ablation.enable_discourse_sheaf else "ELABORATION"

        # Build Cellular Discourse Sheaf stalks for Entity 1, Entity 2, and Blank Clause
        f1_stems = [s for s, w in f1.signed_stems if w > 0] + [s for s, w in f1.inferred_fluents if w > 0]
        f2_stems = [s for s, w in f2.signed_stems if w > 0] + [s for s, w in f2.inferred_fluents if w > 0]
        st_1 = self.sheaf.build_stalk(
            f1.neutralized_clause or f1.subclause_text,
            extra_stems=f1_stems,
            negated_override=(f1.clause_polarity < 0.0),
        )
        st_2 = self.sheaf.build_stalk(
            f2.neutralized_clause or f2.subclause_text,
            extra_stems=f2_stems,
            negated_override=(f2.clause_polarity < 0.0),
        )
        blank_clean = ctx.neutral_blank_clause or ctx.blank_clause.replace("_", "they" if is_pn else "it")
        st_blank = self.sheaf.build_stalk(blank_clean)

        r1 = self.sheaf.evaluate_edge_cocycle(st_1, st_blank, morphism)
        r2 = self.sheaf.evaluate_edge_cocycle(st_2, st_blank, morphism)

        # Proper-name neutralized S26 InfinigramCTWv2LM contrastive PMI
        c1_neut = f1.neutralized_clause or f1.subclause_text
        c2_neut = f2.neutralized_clause or f2.subclause_text
        if not is_pn:
            # For common nouns, substitute the actual noun into the blank for physical affordance PMI
            b1 = ctx.blank_clause.replace("_", item.option1)
            b2 = ctx.blank_clause.replace("_", item.option2)
            pmi_delta = (self._s26_pmi(c1_neut, b1) - self._s26_pmi(c2_neut, b2)) * 0.15
        else:
            pmi_delta = (self._s26_pmi(c1_neut, blank_clean) - self._s26_pmi(c2_neut, blank_clean)) * 0.15

        # Strictly antisymmetric delta: > 0 favors option1, < 0 favors option2
        feats = [
            r1.quotient_1hop - r2.quotient_1hop,
            r1.quotient_2hop - r2.quotient_2hop,
            r1.dual_fiber_pol - r2.dual_fiber_pol,
            r1.repulsion_signal - r2.repulsion_signal,
            (r2.obstruction_energy - r1.obstruction_energy) if self.ablation.enable_discourse_sheaf else 0.0,
            pmi_delta,
            signed_s22,
        ]
        return (feats, is_pn)

    def fit(
        self,
        train_rows: Sequence[tuple[WinoItem, str]],
        cal_rows: Sequence[tuple[WinoItem, str]] | None = None,
    ) -> dict[str, Any]:
        if not self._shared_s22:
            self.s22_solver.fit_and_calibrate(train_rows, cal_rows or train_rows[: max(1, len(train_rows) // 4)])
            self.s22_solver.freeze()
        if self.ablation.s22_baseline_only:
            return {"mode": "s22_baseline"}

        all_fit = list(train_rows) + (list(cal_rows) if cal_rows else [])
        pn_x: list[list[float]] = []
        pn_y: list[int] = []
        cn_x: list[list[float]] = []
        cn_y: list[int] = []
        for item, gold in all_fit:
            fv, is_pn = self._extract_item_features(item)
            y = 1 if str(gold).strip() == "1" else 0
            if is_pn:
                pn_x.append(fv)
                pn_y.append(y)
            else:
                cn_x.append(fv)
                cn_y.append(y)

        if pn_x:
            self.weights_pn = _fit_antisymmetric_weights(
                pn_x, pn_y, prior_weights=_S27_WINO_PRIOR, l2_reg=0.45, lr=0.08, epochs=80
            )
        if cn_x:
            self.weights_cn = _fit_antisymmetric_weights(
                cn_x, cn_y, prior_weights=_S27_WINO_PRIOR, l2_reg=0.45, lr=0.08, epochs=80
            )
        return {
            "weights_pn": {k: round(v, 4) for k, v in zip(S27_WINO_FEATURE_NAMES, self.weights_pn)},
            "weights_cn": {k: round(v, 4) for k, v in zip(S27_WINO_FEATURE_NAMES, self.weights_cn)},
            "fit_pn_count": len(pn_x),
            "fit_cn_count": len(cn_x),
        }

    def predict(self, item: WinoItem) -> tuple[str, float]:
        fv, is_pn = self._extract_item_features(item)
        if self.ablation.s22_baseline_only:
            m = fv[-1]
            return ("1" if m >= 0.0 else "2", m)
        w = self.weights_pn if is_pn else self.weights_cn
        margin = sum(wj * xj for wj, xj in zip(w, fv))
        return ("1" if margin >= 0.0 else "2", margin)


# ---------------------------------------------------------------------------
# 3. S27 SQuAD 2.0 DQ-RSB + Natural Logic + TropicalJTMS Solver
# ---------------------------------------------------------------------------

S27_SQUAD_EXTRA_FEATURES: tuple[str, ...] = (
    "dq_quotient_equiv_rescue",
    "dq_minhash_entail_score",
    "dq_antonym_repulsion_conflict",
    "dq_dual_fiber_pol_mismatch",
    "sheaf_clause_cocycle_conflict",
    "s26_qa_pmi_support",
)

_S27_SQUAD_PRIOR: tuple[float, ...] = (1.10, 0.75, -1.65, -0.85, -1.20, 0.35, 1.35)


class S27DQSheafSquadV2Solver:
    """SQuAD 2.0 Solver feeding `DQQuotientIndex` & `CellularDiscourseSheaf` into S15/S22 NatLog.

    - Quotient Equivalence (`are_quotient_equivalent`) + Directional `WeightedMinHash64` Inclusion
      rescue paraphrased answerable questions (reducing false abstention).
    - Contrastive Antonym Repulsion (`E_rep`) + Dual-Fiber Polarity Divergence + Cellular Discourse
      Sheaf connective inversion trigger `TropicalJTMS` presupposition defeat on unanswerables.
    - Strictly calibrated on Frozen S11.0 SQuAD `train` (`420`) and `val` (`210`).
    """

    def __init__(
        self,
        dq_index: DQQuotientIndex,
        *,
        ablation: S27AblationConfig | None = None,
        kb: EventualityKB | None = None,
        lexicon: Any = None,
        s26_lm: Any = None,
        offline_mode: bool = False,
        shared_s22_solver: CrossOrganSquadV2Solver | None = None,
        shared_s22_cache: dict[str, OpenWorldPrediction] | None = None,
    ) -> None:
        self.dq = dq_index
        self.ablation = ablation or S27AblationConfig()
        self.sheaf = CellularDiscourseSheaf(dq_index, ablation=self.ablation)
        self.s26_lm = s26_lm
        self._shared_s22 = shared_s22_solver is not None
        self._s22_cache: dict[str, OpenWorldPrediction] = shared_s22_cache if shared_s22_cache is not None else {}
        self.s22_solver = shared_s22_solver if shared_s22_solver is not None else CrossOrganSquadV2Solver(
            ablation=S22AblationConfig(),
            event_kb=kb,
            lexicon=lexicon,
            offline_mode=offline_mode,
        )
        self.weights: list[float] = list(_S27_SQUAD_PRIOR)
        self.threshold: float = 0.0
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self._frozen: bool = False
        self._post_freeze_writes: int = 0

    def freeze(self) -> None:
        self._frozen = True
        self.s22_solver.freeze()

    @property
    def post_freeze_writes(self) -> int:
        return self._post_freeze_writes + self.s22_solver.post_freeze_writes

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = canonical_json_bytes(
            {
                "weights": [round(x, 6) for x in self.weights],
                "threshold": round(self.threshold, 6),
                "variant": self.ablation.variant_id(),
            }
        )
        return SolverMemoryFootprint(
            serialized_bytes=len(payload),
            compressed_mdl_bits=compressed_bit_length(payload),
            active_entry_count=len(self.weights) + 1,
        )

    def _extract_dq_squad_features(
        self,
        obs: OpenWorldObservation,
        s22_pred: OpenWorldPrediction,
    ) -> list[float]:
        # Reconstruct S22 answerability logit cleanly from S22 confidence & abstention
        c = max(0.01, min(0.99, float(s22_pred.confidence)))
        p_ans = (1.0 - c) if s22_pred.abstained else c
        s22_logit = math.log(p_ans / (1.0 - p_ans))

        if self.ablation.s22_baseline_only:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s22_logit]

        # Locate cited evidence sentence (or best overlapping sentence)
        ev_text = ""
        if obs.evidence_units:
            cited_set = set(s22_pred.cited_evidence_ids)
            for ev in obs.evidence_units:
                if ev.evidence_id in cited_set:
                    ev_text = ev.text
                    break
            if not ev_text:
                ev_text = obs.evidence_units[0].text

        q_text = str(obs.question_text or obs.prompt_text)
        q_stems, q_neg = _extract_clause_stems(q_text, include_phrasal=True)
        e_stems, e_neg = _extract_clause_stems(ev_text, include_phrasal=True)
        e_set = set(e_stems)

        unmatched_q = [s for s in q_stems if s not in e_set]
        use_q = self.ablation.enable_dual_fiber_quotient
        use_rep = self.ablation.enable_antonym_repulsion

        equiv_rescues = 0
        entail_sum = 0.0
        rep_conflicts = 0
        pol_mismatch_sum = 0.0
        pol_pairs = 0

        for qs in unmatched_q[:10]:
            best_inc = 0.0
            got_equiv = False
            got_rep = False
            for es in e_stems[:18]:
                rel = self.dq.natural_logic_relation(
                    qs, es, use_quotient=use_q, use_repulsion=use_rep
                )
                if rel == "alternation":
                    got_rep = True
                elif rel == "equiv":
                    got_equiv = True
                    best_inc = 1.0
                elif rel in ("forward", "reverse"):
                    inc_qe, inc_eq = self.dq.directional_inclusion(qs, es)
                    best_inc = max(best_inc, max(inc_qe, inc_eq))
                if use_q:
                    cos_syn, cos_pol, d_syn, _ = self.dq.dual_fiber_similarity(qs, es)
                    if d_syn <= TAU_SYN + 250:
                        pol_mismatch_sum += max(0.0, 0.5 - cos_pol)
                        pol_pairs += 1
            if got_rep and not got_equiv:
                rep_conflicts += 1
            elif got_equiv:
                equiv_rescues += 1
            entail_sum += best_inc

        denom = float(max(1, len(unmatched_q)))
        equiv_rescue_rate = float(equiv_rescues) / denom if use_q else 0.0
        entail_score = (entail_sum / denom) if use_q else 0.0
        rep_flag = min(2.0, float(rep_conflicts)) if use_rep else 0.0
        pol_mismatch = (pol_mismatch_sum / float(max(1, pol_pairs))) if (use_q and pol_pairs > 0) else 0.0

        # Cellular Discourse Sheaf connective / negation polarity check
        sheaf_conflict = 0.0
        if self.ablation.enable_discourse_sheaf and ev_text:
            st_q = self.sheaf.build_stalk(q_text, negated_override=q_neg)
            st_e = self.sheaf.build_stalk(ev_text, negated_override=e_neg)
            res = self.sheaf.evaluate_edge_cocycle(st_q, st_e, "ELABORATION")
            if res.jtms_contradiction or (q_neg != e_neg and res.dual_fiber_pol < -0.15):
                sheaf_conflict = 1.0
            elif res.obstruction_energy > 0.35:
                sheaf_conflict = min(1.0, res.obstruction_energy)

        # S26 InfinigramCTWv2LM support for extracted span
        pmi_sup = 0.0
        if self.s26_lm is not None and s22_pred.predicted_answer:
            try:
                pmi_sup = max(-3.0, min(3.0, float(self.s26_lm.score_contrastive_pmi(q_text, s22_pred.predicted_answer, mode="token")) * 0.15))
            except Exception:
                pmi_sup = 0.0

        return [
            equiv_rescue_rate,
            entail_score,
            rep_flag,
            pol_mismatch,
            sheaf_conflict,
            pmi_sup,
            s22_logit,
        ]

    def fit(
        self,
        train_examples: Sequence[OpenWorldTrainingExample],
        val_examples: Sequence[OpenWorldTrainingExample] | None = None,
    ) -> dict[str, Any]:
        if self._frozen:
            raise SolverFrozenError("S27DQSheafSquadV2Solver is frozen")

        if not self._shared_s22:
            self.s22_solver.fit("squad_v2", train_examples)
            if val_examples:
                self.s22_solver.calibrate("squad_v2", val_examples)
            self.s22_solver.freeze()

        if self.ablation.s22_baseline_only:
            return {"mode": "s22_baseline"}

        # Fit weights strictly on train
        tr_x: list[list[float]] = []
        tr_y: list[int] = []
        for ex in train_examples:
            s22_p = self._s22_cache.get(ex.observation.task_id)
            if s22_p is None:
                s22_p = self.s22_solver.predict(ex.observation)
                self._s22_cache[ex.observation.task_id] = s22_p
            fv = self._extract_dq_squad_features(ex.observation, s22_p)
            tr_x.append(fv)
            tr_y.append(0 if ex.is_unanswerable else 1)

        self.weights = _fit_antisymmetric_weights(
            tr_x, tr_y, prior_weights=_S27_SQUAD_PRIOR, l2_reg=0.35, lr=0.07, epochs=80
        )

        # Calibrate abstention threshold & Platt ECE strictly on val (0 hidden_eval peeking!)
        cal_set = list(val_examples) if val_examples else list(train_examples)
        cal_scores: list[float] = []
        cal_labels: list[int] = []
        for ex in cal_set:
            s22_p = self._s22_cache.get(ex.observation.task_id)
            if s22_p is None:
                s22_p = self.s22_solver.predict(ex.observation)
                self._s22_cache[ex.observation.task_id] = s22_p
            fv = self._extract_dq_squad_features(ex.observation, s22_p)
            sc = sum(w * x for w, x in zip(self.weights, fv))
            cal_scores.append(sc)
            cal_labels.append(0 if ex.is_unanswerable else 1)

        # Pick threshold on val maximizing answerable/unanswerable balanced F1 proxy with FA <= 28%
        best_thr = 0.0
        best_obj = -1e9
        for cand in sorted(set(round(s, 3) for s in cal_scores)):
            tp_ans = sum(1 for s, y in zip(cal_scores, cal_labels) if y == 1 and s >= cand)
            fn_ans = sum(1 for s, y in zip(cal_scores, cal_labels) if y == 1 and s < cand)
            tn_un = sum(1 for s, y in zip(cal_scores, cal_labels) if y == 0 and s < cand)
            fp_un = sum(1 for s, y in zip(cal_scores, cal_labels) if y == 0 and s >= cand)
            ans_rec = tp_ans / float(max(1, tp_ans + fn_ans))
            un_rec = tn_un / float(max(1, tn_un + fp_un))
            fa = 1.0 - ans_rec
            obj = 0.55 * ans_rec + 0.45 * un_rec - (0.50 * max(0.0, fa - 0.28))
            if obj > best_obj:
                best_obj = obj
                best_thr = cand
        self.threshold = best_thr

        # Platt ECE calibration on val
        val_correct = [
            1 if ((s >= self.threshold) == (y == 1)) else 0
            for s, y in zip(cal_scores, cal_labels)
        ]
        val_margins = [abs(s - self.threshold) for s in cal_scores]
        self.platt_a, self.platt_b = _fit_platt_2param(val_margins, val_correct)

        return {
            "weights": {k: round(v, 4) for k, v in zip(S27_SQUAD_EXTRA_FEATURES + ("s22_logit",), self.weights)},
            "threshold": round(self.threshold, 4),
            "platt_a": round(self.platt_a, 4),
            "platt_b": round(self.platt_b, 4),
        }

    def predict(self, obs: OpenWorldObservation) -> OpenWorldPrediction:
        s22_p = self._s22_cache.get(obs.task_id)
        if s22_p is None:
            s22_p = self.s22_solver.predict(obs)
            self._s22_cache[obs.task_id] = s22_p
        if self.ablation.s22_baseline_only:
            return s22_p
        fv = self._extract_dq_squad_features(obs, s22_p)
        score = sum(w * x for w, x in zip(self.weights, fv))
        abstain = score < self.threshold
        conf = max(0.501, min(0.995, _sigmoid(self.platt_a * abs(score - self.threshold) + self.platt_b)))

        # If S27 rescues an item S22 abstained on, recover best candidate span from S22's S15 engine
        ans = "" if abstain else str(s22_p.predicted_answer or "")
        if not abstain and not ans:
            try:
                assess = self.s22_solver._assess_item(obs)
                ans = assess.span_text or ""
            except Exception:
                ans = ""
        if not ans:
            abstain = True

        return OpenWorldPrediction(
            task_id=obs.task_id,
            benchmark_id=obs.benchmark_id,
            predicted_answer="" if abstain else ans,
            predicted_choice_index=None,
            abstained=abstain,
            abstain_reason="s27_dq_sheaf_defeat" if abstain else "",
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=() if abstain else s22_p.cited_evidence_ids,
            metadata={"s27_score": round(score, 5), "variant": self.ablation.variant_id()},
        )
