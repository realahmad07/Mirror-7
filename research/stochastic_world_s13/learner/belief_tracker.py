"""Bayesian belief filtering, noise-robust SPRT RDC refutation, and info-gain tool planning (Stage S13).

STRICT ISOLATION:
- Pure Python 3.11 stdlib ONLY.
- ZERO hardcoded domain names, action names, or predicate literals.
- NEVER imports ``simulator`` or ``oracle``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from research.stochastic_world_s13.contracts import ActionCall, FactTuple, PublicObservation
from research.stochastic_world_s13.learner.stochastic_card import (
    StochasticOperatorCard,
    instantiate_template,
)


@dataclass(frozen=True)
class SPRTDecision:
    """Result of Wald Sequential Probability Ratio Test separating noise from true model bugs."""

    action_name: str
    trials_seen: int
    observed_successes: int
    log_likelihood_ratio: float
    verdict: str  # "CONTINUE" | "ACCEPT_MODEL_H0" | "REFUTE_BUG_H1"


class NoiseRobustSPRTRefuter:
    """Wald Sequential Probability Ratio Test (SPRT) for Stage S13 RDC Refutation.

    Why deterministic S3/S5 RDC fails in stochastic worlds:
      A single failed transition on a p=0.84 action happens 16% of the time purely by chance!
      Deterministic RDC immediately flags a bug / rolls back a healthy skill!

    SPRT solves this mathematically:
      H0 (healthy card): P(success | preconditions_met) = p0  (induced card posterior)
      H1 (broken/poisoned card): P(success | preconditions_met) = p1 = max(0.08, p0 - delta)
      After each valid-precondition outcome y in {0, 1}:
          LLR += log(p1 / p0)  if y == 1 else log((1 - p1) / (1 - p0))
      Reject H0 (trigger RDC quarantine/rollback) ONLY when LLR >= log((1 - beta) / alpha),
      guaranteeing false-alarm rate <= alpha (default 0.01) on healthy stochastic actions while
      catching genuine poisoned/drifted cards within ~5-8 observations!
    """

    def __init__(self, *, alpha: float = 0.01, beta: float = 0.01, delta: float = 0.45) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.delta = float(delta)
        self._upper = math.log((1.0 - self.beta) / self.alpha)
        self._lower = math.log(self.beta / (1.0 - self.alpha))
        self._llr: dict[str, float] = {}
        self._trials: dict[str, int] = {}
        self._succs: dict[str, int] = {}

    def observe_outcome(self, card: StochasticOperatorCard, *, succeeded: bool) -> SPRTDecision:
        name = card.action_name
        p0 = max(0.20, min(0.97, card.success_prob_when_valid))
        p1 = max(0.05, min(p0 - 0.15, p0 - self.delta))
        step_llr = math.log(p1 / p0) if succeeded else math.log((1.0 - p1) / (1.0 - p0))
        self._llr[name] = self._llr.get(name, 0.0) + step_llr
        self._trials[name] = self._trials.get(name, 0) + 1
        self._succs[name] = self._succs.get(name, 0) + (1 if succeeded else 0)
        llr = self._llr[name]
        if llr >= self._upper:
            verdict = "REFUTE_BUG_H1"
        elif llr <= self._lower:
            verdict = "ACCEPT_MODEL_H0"
        else:
            verdict = "CONTINUE"
        return SPRTDecision(
            action_name=name,
            trials_seen=self._trials[name],
            observed_successes=self._succs[name],
            log_likelihood_ratio=round(llr, 4),
            verdict=verdict,
        )


class BayesianBeliefState:
    """Factorized Bayesian belief state over noisy & partially-occluded world predicates.

    For every ``(subject, predicate)`` key with finite observed value domain ``V``:
      maintains a normalized posterior distribution ``P(val | o_{1:t}, a_{1:t})``.
    - Occluded keys start with maximum-entropy uniform prior ``1/|V|`` (high entropy!).
    - Noisy observations update via Bayes rule with sensor error ``eps`` (so one noisy flip
      never overrides a strongly established belief or a clean ``telemetry_probe`` reading!).
    - Clean ``telemetry_probe`` readings collapse entropy to 0 (`P = 0.999` on revealed value!).
    """

    def __init__(
        self,
        value_domains: Mapping[str, Sequence[str]],
        *,
        sensor_noise: float = 0.08,
    ) -> None:
        self.value_domains: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in value_domains.items()}
        self.sensor_noise = float(sensor_noise)
        self.beliefs: dict[tuple[str, str], dict[str, float]] = {}
        self.location_belief: dict[tuple[str, str], str] = {}
        self.probed_entities: set[str] = set()

    def update_from_observation(self, obs: PublicObservation, *, is_clean_probe: bool = False) -> None:
        # 1. Initialize uniform prior for occluded keys we haven't seen yet
        for key in obs.occluded_keys:
            if key not in self.beliefs and key[1] in self.value_domains:
                dom = self.value_domains[key[1]]
                u = 1.0 / len(dom)
                self.beliefs[key] = {v: u for v in dom}

        # 2. Parse clean telemetry_probe result if present (exact sensor read -> eps ~ 0.001)
        clean_pairs: set[tuple[str, str]] = set()
        if is_clean_probe and obs.tool_result and "=" in obs.tool_result:
            for item in obs.tool_result.split(";"):
                item = item.strip()
                if "." in item and "=" in item:
                    sp, val = item.split("=", 1)
                    subj, pred = sp.split(".", 1)
                    key = (subj.strip(), pred.strip())
                    val = val.strip()
                    clean_pairs.add(key)
                    if pred in self.value_domains:
                        dom = self.value_domains[pred]
                        rem = 0.001 / max(1, len(dom) - 1)
                        self.beliefs[key] = {v: (0.999 if v == val else rem) for v in dom}
                    else:
                        self.location_belief[key] = val

        # 3. Bayesian update on all observed public facts
        for s, p, v in obs.observed_facts:
            key = (s, p)
            if key in clean_pairs:
                continue
            if p not in self.value_domains:
                self.location_belief[key] = v
                continue
            dom = self.value_domains[p]
            if v not in dom:
                continue
            prior = self.beliefs.get(key)
            if prior is None:
                # First observation: Bayesian update from uniform prior
                eps = self.sensor_noise
                p_match = 1.0 - eps
                p_other = eps / max(1, len(dom) - 1)
                self.beliefs[key] = {val: (p_match if val == v else p_other) for val in dom}
            else:
                eps = self.sensor_noise
                p_match = 1.0 - eps
                p_other = eps / max(1, len(dom) - 1)
                post = {val: prior.get(val, 1e-6) * (p_match if val == v else p_other) for val in dom}
                z = sum(post.values()) or 1.0
                self.beliefs[key] = {val: prob / z for val, prob in post.items()}

    def predict_action_effect(self, card: StochasticOperatorCard, args: Sequence[str], *, succeeded: bool) -> None:
        """Propagate belief distribution through induced ``StochasticOperatorCard`` outcome."""
        if not succeeded:
            return
        for br in card.outcomes:
            if br.adds:
                for tpl in br.adds:
                    s, p, v = instantiate_template(tpl, args)
                    key = (s, p)
                    if p in self.value_domains:
                        dom = self.value_domains[p]
                        rem = 0.02 / max(1, len(dom) - 1)
                        self.beliefs[key] = {val: (0.98 if val == v else rem) for val in dom}
                    else:
                        self.location_belief[key] = v
                break

    def prob_fact(self, fact: FactTuple) -> float:
        s, p, v = fact
        key = (s, p)
        if p in self.value_domains:
            dist = self.beliefs.get(key)
            if not dist:
                return 1.0 / len(self.value_domains[p])
            return dist.get(v, 0.0)
        return 1.0 if self.location_belief.get(key) == v else 0.0

    def entity_entropy(self, entity: str) -> float:
        """Total Shannon entropy (in bits) over uncertain attribute predicates of ``entity``."""
        h = 0.0
        for (s, _p), dist in self.beliefs.items():
            if s != entity:
                continue
            for prob in dist.values():
                if prob > 1e-9:
                    h -= prob * math.log2(prob)
        return h

    def map_fact_value(self, subj: str, pred: str) -> str | None:
        key = (subj, pred)
        if pred in self.value_domains:
            dist = self.beliefs.get(key)
            if not dist:
                return None
            return max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return self.location_belief.get(key)


class InfoGainStochasticPlanner:
    """Backward-chaining probabilistic subgoal planner with active information-gain tool use.

    Domain-agnostic: inspects ONLY induced ``StochasticOperatorCard``s and ``BayesianBeliefState``.
    1. Finds a card whose primary effect achieves ``goal_fact``.
    2. Checks every induced precondition against ``BayesianBeliefState``:
       - If an entity's guard entropy exceeds ``entropy_probe_threshold`` (occluded/uncertain)
         and ``enable_tool_use`` is True, invokes ``telemetry_probe(entity)`` first to collapse
         uncertainty before risking failed world actions!
       - If a guard precondition is believed FALSE (`P(pre) < 0.5`), recursively chains a repair/
         enabling card whose primary effect establishes that guard!
       - Otherwise executes the target action (retrying cleanly on rare stochastic slips!).
    """

    def __init__(
        self,
        cards: Mapping[str, StochasticOperatorCard],
        value_domains: Mapping[str, Sequence[str]],
        *,
        enable_belief_filter: bool = True,
        enable_tool_use: bool = True,
        entropy_probe_threshold: float = 0.55,
    ) -> None:
        self.cards = dict(cards)
        self.value_domains = {k: tuple(v) for k, v in value_domains.items()}
        self.enable_belief_filter = bool(enable_belief_filter)
        self.enable_tool_use = bool(enable_tool_use)
        self.entropy_probe_threshold = float(entropy_probe_threshold)

    def _find_card_for_goal(
        self,
        goal: FactTuple,
        entity_types: Mapping[str, str],
        belief: BayesianBeliefState,
    ) -> tuple[StochasticOperatorCard, tuple[str, ...]] | None:
        g_s, g_p, g_v = goal
        for card in sorted(self.cards.values(), key=lambda c: (-c.success_prob_when_valid, c.action_name)):
            adds = card.primary_adds()
            for a_s, a_p, a_v in adds:
                if a_p != g_p:
                    continue
                # Match literal value or variable role value
                bindings: dict[int, str] = {}
                if a_s.startswith("?") and a_s[1:].isdigit():
                    bindings[int(a_s[1:])] = g_s
                elif a_s != g_s:
                    continue
                if a_v.startswith("?") and a_v[1:].isdigit():
                    bindings[int(a_v[1:])] = g_v
                elif a_v != g_v:
                    continue

                # Bind remaining unbound role(s) (e.g. current source location ?1 from (?0, pred, ?1))
                for pre_s, pre_p, pre_v in card.preconditions:
                    if pre_s.startswith("?") and pre_v.startswith("?"):
                        si, vi = int(pre_s[1:]), int(pre_v[1:])
                        if si in bindings and vi not in bindings:
                            cur_val = belief.map_fact_value(bindings[si], pre_p)
                            if cur_val is not None:
                                bindings[vi] = cur_val

                if len(bindings) == len(card.arg_types):
                    args = tuple(bindings[i] for i in range(len(card.arg_types)))
                    if all(entity_types.get(a) == t for a, t in zip(args, card.arg_types)):
                        return (card, args)
        return None

    def choose_next_action(
        self,
        obs: PublicObservation,
        goal: FactTuple,
        belief: BayesianBeliefState,
    ) -> ActionCall | None:
        entity_types = dict(obs.entity_types)
        if not self.enable_belief_filter:
            # Stateless greedy fallback: reset belief every turn to current raw noisy observation
            belief = BayesianBeliefState(self.value_domains, sensor_noise=0.01)
            belief.update_from_observation(obs, is_clean_probe=False)

        if belief.prob_fact(goal) >= 0.90:
            return None

        match = self._find_card_for_goal(goal, entity_types, belief)
        if match is None:
            return None
        card, args = match

        # Inspect preconditions: probe uncertain occluded entities first, then repair false guards!
        for pre_tpl in card.preconditions:
            pre_fact = instantiate_template(pre_tpl, args)
            subj, pred, _ = pre_fact
            if pred in self.value_domains:
                if (
                    self.enable_tool_use
                    and subj not in belief.probed_entities
                    and (
                        (subj, pred) in obs.occluded_keys
                        or belief.entity_entropy(subj) >= self.entropy_probe_threshold
                    )
                ):
                    belief.probed_entities.add(subj)
                    return ActionCall(name="telemetry_probe", args=(subj,), is_tool=True)
                p_ok = belief.prob_fact(pre_fact)
                if p_ok < 0.55:
                    sub_match = self._find_card_for_goal(pre_fact, entity_types, belief)
                    if sub_match is not None:
                        sub_card, sub_args = sub_match
                        return ActionCall(name=sub_card.action_name, args=sub_args, is_tool=False)
        return ActionCall(name=card.action_name, args=args, is_tool=False)
