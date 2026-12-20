"""Epistemic Active-Inference Gate: Static Thin-Slice Quotient, Bayes VoI & Continuations.

Implements Mirror 7 v2 Law 5 / Pillar III §2.3 & AUD-08:
1. Static Thin-Slice Quotient (`~_dep^#`): Collapses execution-irrelevant
   ambiguities in O(|Omega_Z|) before VoI computation so Mirror 7 never pesters
   the user when ambiguity cannot affect the verified output.
2. Calibrated Posterior & Expected Action Risk R_act(E_t).
3. Bayes Value-of-Information:
       U_ask(q) = VoI(q) - c_ask(q | Pi_meta) + eta * DeltaH(q)
4. Tri-State Optimal Policy (Theorem 2.1): ACT | ASK(q*, kappa) | ABSTAIN(G_missing).
5. Deterministic Continuation Serialization & Resume (`kappa`).

ZERO neural networks, ZERO external APIs.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from research.semantic_logic_s15.engine import _fit_platt_2param, _sigmoid
from research.truth_locked_dialogue_s31.contracts import (
    ClarifyingQuestion,
    ContinuationState,
    DELTA_H_MIN_DEFAULT,
    EpistemicDecision,
    EpistemicHypothesis,
    LinearHTNDAG,
    MAX_BATCHED_QUESTIONS,
    TAU_SAFE_DEFAULT,
)


def _shannon_entropy_bits(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return max(0.0, h)


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    n = min(len(confidences), len(correctness))
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = float(b) / float(n_bins)
        hi = float(b + 1) / float(n_bins)
        idxs = [
            i
            for i in range(n)
            if (confidences[i] >= lo and (confidences[i] < hi or (b == n_bins - 1 and confidences[i] <= hi)))
        ]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / float(len(idxs))
        avg_acc = sum(correctness[i] for i in idxs) / float(len(idxs))
        ece += (float(len(idxs)) / float(n)) * abs(avg_conf - avg_acc)
    return round(ece, 6)


class EpistemicGate:
    """Bayes-optimal tri-state (`ACT` / `ASK` / `ABSTAIN`) epistemic active-inference gate."""

    def __init__(
        self,
        *,
        tau_safe: float = TAU_SAFE_DEFAULT,
        delta_h_min: float = DELTA_H_MIN_DEFAULT,
        eta_explore: float = 0.20,
        beta_cal: float = 1.8,
        enable_voi_gate: bool = True,
    ) -> None:
        self.tau_safe = float(tau_safe)
        self.delta_h_min = float(delta_h_min)
        self.eta_explore = float(eta_explore)
        self.beta_cal = float(beta_cal)
        self.enable_voi_gate = bool(enable_voi_gate)
        self._platt_a: float = 1.0
        self._platt_b: float = 0.0

    def fit_calibration(
        self,
        raw_margins: Sequence[float],
        labels: Sequence[int],
    ) -> tuple[float, float]:
        """Fit deterministic 2-parameter Platt/Brier calibration using S15 engine."""
        a, b = _fit_platt_2param(list(raw_margins), list(labels))
        self._platt_a = float(a)
        self._platt_b = float(b)
        return (self._platt_a, self._platt_b)

    def calibrate_confidence(self, raw_margin: float) -> float:
        p = _sigmoid(self._platt_a * float(raw_margin) + self._platt_b)
        return max(0.01, min(0.995, float(p)))

    @staticmethod
    def collapse_observational_equivalence(
        hypotheses: Sequence[EpistemicHypothesis],
        relevant_slice_vars: frozenset[str] | None = None,
    ) -> list[EpistemicHypothesis]:
        """AUD-08 Static Thin-Slice Quotient `~_dep^#` in O(|Omega_Z|)."""
        if not hypotheses:
            return []
        if not relevant_slice_vars:
            return list(hypotheses)

        buckets: dict[tuple[str, ...], list[EpistemicHypothesis]] = {}
        for h in hypotheses:
            rel_hits = tuple(
                sorted(
                    v
                    for v in h.diff_vars
                    if v.split("=", 1)[0] in relevant_slice_vars
                )
            )
            if rel_hits:
                # Hypotheses that differ on relevant slice variables remain distinct
                # if their optimal actions differ or their var=val assignments differ.
                opt_act = (
                    min(h.action_losses.items(), key=lambda kv: (kv[1], kv[0]))[0]
                    if h.action_losses
                    else h.hyp_id
                )
                sig = rel_hits + (f"__act:{opt_act}",)
            else:
                sig = ()
            buckets.setdefault(sig, []).append(h)

        collapsed: list[EpistemicHypothesis] = []
        for sig, group in buckets.items():
            if len(group) == 1:
                collapsed.append(group[0])
                continue
            # Merge execution-equivalent hypotheses: take min tropical weight and min-worst loss
            best = min(group, key=lambda x: x.jtms_weight)
            merged_losses: dict[str, float] = {}
            all_actions: set[str] = set()
            for g in group:
                all_actions.update(g.action_losses.keys())
            for act in sorted(all_actions):
                merged_losses[act] = min(
                    float(g.action_losses.get(act, 0.0)) for g in group
                )
            collapsed.append(
                EpistemicHypothesis(
                    hyp_id=best.hyp_id,
                    label=best.label,
                    jtms_weight=best.jtms_weight,
                    diff_vars=frozenset(sig),
                    action_losses=merged_losses,
                    evidence_ids=best.evidence_ids,
                )
            )
        return collapsed

    def _posterior(self, hypotheses: Sequence[EpistemicHypothesis]) -> list[float]:
        if not hypotheses:
            return []
        min_w = min(h.jtms_weight for h in hypotheses)
        raw = [math.exp(-self.beta_cal * (h.jtms_weight - min_w)) for h in hypotheses]
        z = sum(raw)
        if z <= 0.0:
            return [1.0 / float(len(hypotheses))] * len(hypotheses)
        return [r / z for r in raw]

    @staticmethod
    def _expected_risk(
        hypotheses: Sequence[EpistemicHypothesis],
        probs: Sequence[float],
    ) -> tuple[str, float]:
        if not hypotheses:
            return ("abstain", float("inf"))
        actions: set[str] = set()
        for h in hypotheses:
            actions.update(h.action_losses.keys())
        if not actions:
            return ("act_default", 0.0)
        best_act = ""
        best_risk = float("inf")
        for act in sorted(actions):
            r = sum(
                probs[i] * float(hypotheses[i].action_losses.get(act, 5.0))
                for i in range(len(hypotheses))
            )
            if r < best_risk:
                best_risk = r
                best_act = act
        return (best_act, best_risk)

    def _evaluate_question(
        self,
        q: ClarifyingQuestion,
        hypotheses: Sequence[EpistemicHypothesis],
        probs: Sequence[float],
        r_act: float,
        h_prior: float,
        policy_overrides: Mapping[str, float],
    ) -> tuple[float, float, float]:
        """Return `(u_ask, voi, delta_h)` for a candidate clarifying question."""
        exp_h_post = 0.0
        exp_r_post = 0.0
        hyp_idx = {h.hyp_id: i for i, h in enumerate(hypotheses)}

        for _ans, likelihoods in q.answer_distribution.items():
            unnorm = [
                probs[i] * float(likelihoods.get(hypotheses[i].hyp_id, 0.05))
                for i in range(len(hypotheses))
            ]
            p_ans = sum(unnorm)
            if p_ans <= 1e-12:
                continue
            post = [u / p_ans for u in unnorm]
            exp_h_post += p_ans * _shannon_entropy_bits(post)
            _, r_post = self._expected_risk(hypotheses, post)
            exp_r_post += p_ans * r_post

        delta_h = max(0.0, h_prior - exp_h_post)
        voi = max(0.0, r_act - exp_r_post)

        mult = float(policy_overrides.get(f"topic:{q.topic}", policy_overrides.get("ask_cost_multiplier", 1.0)))
        c_ask = q.base_cost * mult
        u_ask = voi - c_ask + self.eta_explore * delta_h
        return (u_ask, voi, delta_h)

    def evaluate(
        self,
        hypotheses: Sequence[EpistemicHypothesis],
        questions: Sequence[ClarifyingQuestion] = (),
        *,
        dag: LinearHTNDAG | None = None,
        relevant_slice_vars: frozenset[str] | None = None,
        missing_evidence: Sequence[str] = (),
        contested_or_vacuous: bool = False,
        gate_node_id: str = "epistemic_gate",
    ) -> EpistemicDecision:
        """Select Bayes-optimal `ACT`, `ASK`, or `ABSTAIN`."""
        policy_overrides: Mapping[str, float] = (
            dag.sdrs.policy_overrides if dag is not None else {}
        )

        if contested_or_vacuous or not hypotheses:
            miss = tuple(missing_evidence) if missing_evidence else ("missing_verified_evidence",)
            return EpistemicDecision(
                decision="ABSTAIN",
                best_action="abstain",
                risk_act=float("inf"),
                confidence=0.95,
                entropy_bits=0.0,
                quotient_size=0,
                missing_evidence=miss,
                reason="Contested or vacuous proof state; abstaining with missing-evidence citations.",
            )

        quotient = self.collapse_observational_equivalence(hypotheses, relevant_slice_vars)
        probs = self._posterior(quotient)
        h_bits = _shannon_entropy_bits(probs)
        best_act, r_act = self._expected_risk(quotient, probs)

        # Ablation: no_voi_gate always acts on MAP hypothesis
        if not self.enable_voi_gate:
            top_p = max(probs) if probs else 0.5
            return EpistemicDecision(
                decision="ACT",
                best_action=best_act,
                risk_act=round(r_act, 6),
                confidence=round(top_p, 6),
                entropy_bits=round(h_bits, 6),
                quotient_size=len(quotient),
                reason="VoI gate disabled (ablation): acting directly on MAP hypothesis.",
            )

        # Case 1: ACT (proven safe or observationally invariant)
        if r_act <= self.tau_safe or len(quotient) <= 1:
            margin = max(0.0, self.tau_safe - r_act)
            top_p = max(probs) if probs else 0.95
            conf = max(0.55, min(0.985, 0.5 * top_p + 0.5 * _sigmoid(margin + 2.8)))
            return EpistemicDecision(
                decision="ACT",
                best_action=best_act,
                risk_act=round(r_act, 6),
                confidence=round(conf, 6),
                entropy_bits=round(h_bits, 6),
                quotient_size=len(quotient),
                reason="Expected risk within safety threshold or observationally invariant.",
            )

        # Case 2: Evaluate candidate clarifying questions for ASK
        scored_qs: list[tuple[float, float, float, ClarifyingQuestion]] = []
        for q in questions:
            u_ask, voi, dh = self._evaluate_question(
                q, quotient, probs, r_act, h_bits, policy_overrides
            )
            scored_qs.append((u_ask, voi, dh, q))
        scored_qs.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

        if scored_qs and scored_qs[0][0] > 0.0 and scored_qs[0][2] >= self.delta_h_min:
            selected: list[ClarifyingQuestion] = []
            seen_topics: set[str] = set()
            for u_ask, voi, dh, q in scored_qs:
                if len(selected) >= MAX_BATCHED_QUESTIONS:
                    break
                if u_ask > 0.0 and dh >= self.delta_h_min and q.topic not in seen_topics:
                    selected.append(q)
                    seen_topics.add(q.topic)

            top_u, top_voi, top_dh, _ = scored_qs[0]
            kappa = self.serialize_continuation(
                dag=dag,
                gate_node_id=gate_node_id,
                pending_questions=tuple(q.question_id for q in selected),
                bound_params={"best_action_prior": best_act, "quotient_size": len(quotient)},
            )
            conf = max(0.55, min(0.985, _sigmoid(top_u + 2.6)))
            return EpistemicDecision(
                decision="ASK",
                best_action="ask_clarification",
                risk_act=round(r_act, 6),
                confidence=round(conf, 6),
                entropy_bits=round(h_bits, 6),
                quotient_size=len(quotient),
                delta_h=round(top_dh, 6),
                voi=round(top_voi, 6),
                u_ask=round(top_u, 6),
                selected_questions=tuple(selected),
                continuation=kappa,
                reason="Expected risk exceeds tau_safe and clarifying question has positive VoI.",
            )

        # Case 3: ABSTAIN (unresolvable epistemic vacuum)
        miss = tuple(missing_evidence) if missing_evidence else tuple(
            e for h in quotient for e in h.evidence_ids
        ) or ("unresolvable_epistemic_vacuum",)
        conf = max(0.55, min(0.985, _sigmoid((r_act - self.tau_safe) * 0.5 + 2.4)))
        return EpistemicDecision(
            decision="ABSTAIN",
            best_action="abstain",
            risk_act=round(r_act, 6),
            confidence=round(conf, 6),
            entropy_bits=round(h_bits, 6),
            quotient_size=len(quotient),
            delta_h=round(scored_qs[0][2], 6) if scored_qs else 0.0,
            voi=round(scored_qs[0][1], 6) if scored_qs else 0.0,
            u_ask=round(scored_qs[0][0], 6) if scored_qs else 0.0,
            missing_evidence=miss,
            reason="Expected risk exceeds tau_safe and no user question yields positive VoI.",
        )

    @staticmethod
    def serialize_continuation(
        *,
        dag: LinearHTNDAG | None,
        gate_node_id: str,
        pending_questions: tuple[str, ...],
        bound_params: Mapping[str, Any],
    ) -> ContinuationState:
        remaining: tuple[str, ...] = ()
        if dag is not None:
            order = list(dag.topo_order)
            if gate_node_id in order:
                idx = order.index(gate_node_id)
                remaining = tuple(order[idx + 1 :])
            else:
                # Keep everything from SynthesizePatch / VerifySandbox / RealizeDiscourse onward
                gate_idx = next(
                    (i for i, n in enumerate(dag.nodes) if n.requires_epistemic_gate),
                    -1,
                )
                remaining = tuple(n.node_id for n in dag.nodes[gate_idx + 1 :])

        payload = {
            "remaining_node_ids": list(remaining),
            "bound_params": dict(bound_params),
            "pending_questions": list(pending_questions),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        return ContinuationState(
            continuation_id=f"kappa_{digest[:12]}",
            remaining_node_ids=remaining,
            bound_params=dict(bound_params),
            pending_questions=pending_questions,
            state_sha256=digest,
        )

    @staticmethod
    def resume_continuation(
        kappa: ContinuationState,
        user_answers: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Bind user reply into serialized continuation `kappa` and return resume plan."""
        merged_params = dict(kappa.bound_params)
        merged_params.update(user_answers)
        return {
            "continuation_id": kappa.continuation_id,
            "state_sha256": kappa.state_sha256,
            "remaining_node_ids": list(kappa.remaining_node_ids),
            "resolved_params": merged_params,
            "resumed": True,
        }
