"""Probabilistic Dirichlet-Multinomial & Beta-Bernoulli StochasticOperatorCard induction (Stage S13).

STRICT ISOLATION:
- Pure Python 3.11 stdlib + Mirror 7's 10,240-bit BSC hypervectors.
- ZERO hardcoded domain names, action names, or predicate literals.
- NEVER imports ``simulator`` or ``oracle``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import bind10240, hv10240_of, permute10240
from research.stochastic_world_s13.contracts import (
    FactTuple,
    PublicObservation,
    StochasticEpisode,
    compressed_bits,
)


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    z = 1.96
    p = max(0.0, min(1.0, successes / total))
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _abstract_fact(fact: FactTuple, arg_to_role: Mapping[str, str]) -> tuple[str, str, str] | None:
    s, p, v = fact
    if s not in arg_to_role:
        return None
    s_abs = arg_to_role[s]
    v_abs = arg_to_role.get(v, v)
    return (s_abs, p, v_abs)


def instantiate_template(tpl: tuple[str, str, str], args: Sequence[str]) -> FactTuple:
    s, p, v = tpl
    s_out = args[int(s[1:])] if (s.startswith("?") and s[1:].isdigit()) else s
    v_out = args[int(v[1:])] if (v.startswith("?") and v[1:].isdigit()) else v
    return (s_out, p, v_out)


@dataclass(frozen=True)
class StochasticOutcomeTemplate:
    """One induced probabilistic effect delta branch with Dirichlet posterior probability."""

    adds: tuple[tuple[str, str, str], ...]
    removes: tuple[tuple[str, str, str], ...]
    count: int
    posterior_prob: float
    ci_low: float
    ci_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "adds": [list(x) for x in self.adds],
            "removes": [list(x) for x in self.removes],
            "count": self.count,
            "prob": round(self.posterior_prob, 4),
            "ci95": [self.ci_low, self.ci_high],
        }


@dataclass(frozen=True)
class StochasticOperatorCard:
    """Noise-tolerant probabilistic state-transition card induced via SHARD + ITL + RDC."""

    action_name: str
    arg_types: tuple[str, ...]
    preconditions: tuple[tuple[str, str, str], ...]  # induced noisy-guard preconditions
    outcomes: tuple[StochasticOutcomeTemplate, ...]  # sorted descending by posterior_prob
    success_prob_when_valid: float
    success_ci_low: float
    success_ci_high: float
    valid_trials: int
    invalid_trials: int
    shard_effect_hv: int
    version: int = 1
    status: str = "verified"  # verified | shadow | quarantined

    def primary_adds(self) -> tuple[tuple[str, str, str], ...]:
        for br in self.outcomes:
            if br.adds:
                return br.adds
        return ()

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "action": self.action_name,
            "arg_types": list(self.arg_types),
            "preconditions": [list(p) for p in self.preconditions],
            "outcomes": [o.to_dict() for o in self.outcomes],
            "p_success": round(self.success_prob_when_valid, 4),
            "ci95": [self.success_ci_low, self.success_ci_high],
            "valid_trials": self.valid_trials,
            "invalid_trials": self.invalid_trials,
            "version": self.version,
            "status": self.status,
        }


class StochasticITLInducer:
    """Induces noise-tolerant ``StochasticOperatorCard``s strictly from public noisy episodes.

    Key difference vs deterministic S2/S3 ITL:
    - Sensor noise flips ~7-10% of single observations, so deterministic intersection across
      all positive episodes collapses to empty! Instead, we compute per-clause empirical
      presence rates in positive transitions vs negative transitions and retain clauses
      whose presence rate in changed episodes exceeds ``min_pos_rate`` (e.g. >= 0.72) AND
      whose presence drop in failed episodes is statistically positive (contrastive guard).
    - Similarly, stochastic effect deltas are clustered by structural template; sensor-flip
      noise deltas appear at ~1-2% singletons and are pruned by Dirichlet-Multinomial minimum
      posterior support, retaining true multi-branch probabilistic outcomes!
    """

    def __init__(self, *, min_pos_presence: float = 0.72, min_branch_prob: float = 0.04) -> None:
        self.min_pos_presence = float(min_pos_presence)
        self.min_branch_prob = float(min_branch_prob)
        self._frozen = False
        self.cards: dict[str, StochasticOperatorCard] = {}
        self.value_domains: dict[str, tuple[str, ...]] = {}

    def freeze(self) -> None:
        self._frozen = True

    def fit(self, episodes: Sequence[StochasticEpisode]) -> dict[str, StochasticOperatorCard]:
        if self._frozen:
            raise RuntimeError("StochasticITLInducer is frozen")

        by_action: dict[str, list[StochasticEpisode]] = defaultdict(list)
        val_obs: dict[str, Counter[str]] = defaultdict(Counter)
        for ep in episodes:
            by_action[ep.action.name].append(ep)
            for _, pred, val in ep.before.observed_facts:
                val_obs[pred][val] += 1
            for _, pred, val in ep.after.observed_facts:
                val_obs[pred][val] += 1

        # Infer finite attribute domains purely from observed values (exclude entity-valued relations)
        all_entities: set[str] = set()
        for ep in episodes:
            all_entities.update(ep.before.entities)
        self.value_domains = {}
        for pred, cnt in val_obs.items():
            non_ent_vals = sorted(v for v, c in cnt.items() if v not in all_entities and c >= 2)
            if len(non_ent_vals) >= 2:
                self.value_domains[pred] = tuple(non_ent_vals)

        induced: dict[str, StochasticOperatorCard] = {}
        for act_name, eps in sorted(by_action.items()):
            card = self._induce_single_action(act_name, eps)
            if card is not None:
                induced[act_name] = card
        self.cards = induced
        return dict(induced)

    def _induce_single_action(
        self, act_name: str, eps: Sequence[StochasticEpisode]
    ) -> StochasticOperatorCard | None:
        if not eps:
            return None
        # Infer canonical argument types from first episode
        et_map0 = dict(eps[0].before.entity_types)
        arg_types = tuple(et_map0.get(a, "entity") for a in eps[0].action.args)

        pos_pre_counts: Counter[tuple[str, str, str]] = Counter()
        neg_pre_counts: Counter[tuple[str, str, str]] = Counter()
        n_pos = 0
        n_neg = 0

        # Track per-argument predicate delta templates across changed episodes
        delta_counts: Counter[tuple[tuple[tuple[str, str, str], ...], tuple[tuple[str, str, str], ...]]] = Counter()
        # First pass: collect single-fact abstract additions/removals to filter random sensor flips!
        add_atom_counts: Counter[tuple[str, str, str]] = Counter()
        rem_atom_counts: Counter[tuple[str, str, str]] = Counter()
        pos_eps: list[tuple[StochasticEpisode, dict[str, str]]] = []
        neg_eps: list[tuple[StochasticEpisode, dict[str, str]]] = []

        for ep in eps:
            arg_to_role = {arg: f"?{i}" for i, arg in enumerate(ep.action.args)}
            bef_abs = {
                af for f in ep.before.observed_facts
                for af in (_abstract_fact(f, arg_to_role),) if af is not None
            }
            aft_abs = {
                af for f in ep.after.observed_facts
                for af in (_abstract_fact(f, arg_to_role),) if af is not None
            }
            if ep.action_succeeded_signal:
                n_pos += 1
                pos_eps.append((ep, arg_to_role))
                for clause in bef_abs:
                    pos_pre_counts[clause] += 1
                for a in aft_abs - bef_abs:
                    add_atom_counts[a] += 1
                for r in bef_abs - aft_abs:
                    rem_atom_counts[r] += 1
            else:
                n_neg += 1
                neg_eps.append((ep, arg_to_role))
                for clause in bef_abs:
                    neg_pre_counts[clause] += 1

        if n_pos == 0:
            return None

        # Noise-tolerant precondition induction:
        # True guards appear in ~ (1 - sensor_noise) >= 0.72 of positive episodes AND drop in negative episodes!
        # Also keep functional location preconditions (whose value is another ?role, e.g. (?0, loc, ?1))!
        preconds: list[tuple[str, str, str]] = []
        for clause, pc in sorted(pos_pre_counts.items()):
            pos_rate = pc / n_pos
            if pos_rate < self.min_pos_presence:
                continue
            neg_rate = (neg_pre_counts.get(clause, 0) / n_neg) if n_neg > 0 else 0.0
            # Contrastive signal: either strictly higher in positive than negative, OR role-binding relation
            is_role_binding = clause[2].startswith("?")
            if is_role_binding or (n_neg == 0) or (pos_rate - neg_rate >= 0.14):
                preconds.append(clause)
        preconds_tup = tuple(sorted(preconds))

        # Denoise effect atoms: genuine effects occur in >= max(2, 0.08 * n_pos) positive episodes;
        # random sensor flips on unrelated predicates occur sporadically at ~sensor_noise/2.
        min_atom_cnt = max(2, int(round(0.08 * n_pos)))
        valid_adds = {a for a, c in add_atom_counts.items() if c >= min_atom_cnt}
        valid_rems = {r for r, c in rem_atom_counts.items() if c >= min_atom_cnt}

        # Re-estimate branch probabilities strictly on VALID-PRECONDITION trials (including stochastic no-ops!)
        valid_trials = 0
        invalid_trials = 0
        for ep in eps:
            arg_to_role = {arg: f"?{i}" for i, arg in enumerate(ep.action.args)}
            bef_abs = {
                af for f in ep.before.observed_facts
                for af in (_abstract_fact(f, arg_to_role),) if af is not None
            }
            # Allow up to 0 violations for strict valid-precondition bucket
            pre_ok = all(cl in bef_abs for cl in preconds_tup)
            if not pre_ok:
                invalid_trials += 1
                continue
            valid_trials += 1
            if not ep.action_succeeded_signal:
                delta_counts[((), ())] += 1
            else:
                aft_abs = {
                    af for f in ep.after.observed_facts
                    for af in (_abstract_fact(f, arg_to_role),) if af is not None
                }
                adds = tuple(sorted((aft_abs - bef_abs) & valid_adds))
                rems = tuple(sorted((bef_abs - aft_abs) & valid_rems))
                delta_counts[(adds, rems)] += 1

        denom = max(1, valid_trials)
        # Dirichlet smoothing (alpha_0 = 0.5 per observed branch)
        kept_raw = [
            (adds, rems, cnt)
            for (adds, rems), cnt in delta_counts.items()
            if (cnt / denom) >= self.min_branch_prob or (adds == () and rems == () and cnt >= 1)
        ]
        if not kept_raw:
            kept_raw = [((), (), denom)]
        k_br = len(kept_raw)
        alpha0 = 0.5
        tot_smooth = sum(cnt for _, _, cnt in kept_raw) + alpha0 * k_br
        outcomes: list[StochasticOutcomeTemplate] = []
        for adds, rems, cnt in sorted(kept_raw, key=lambda x: (-x[2], x[0], x[1])):
            p_post = (cnt + alpha0) / tot_smooth
            lo, hi = wilson_ci95(cnt, denom)
            outcomes.append(
                StochasticOutcomeTemplate(
                    adds=adds,
                    removes=rems,
                    count=cnt,
                    posterior_prob=p_post,
                    ci_low=lo,
                    ci_high=hi,
                )
            )
        succ_cnt = sum(cnt for adds, rems, cnt in kept_raw if adds or rems)
        p_succ = (succ_cnt + 0.5) / (denom + 1.0)
        s_lo, s_hi = wilson_ci95(succ_cnt, denom)

        # SHARD 10,240-bit BSC effect fingerprint (for O(1) subgoal proposal!)
        eff_hv = hv10240_of(f"s13:act:{act_name}")
        for br in outcomes:
            if br.adds:
                for s, p, v in br.adds:
                    eff_hv = bind10240(eff_hv, permute10240(hv10240_of(f"s13:add:{p}:{v}"), 5))
                break

        return StochasticOperatorCard(
            action_name=act_name,
            arg_types=arg_types,
            preconditions=preconds_tup,
            outcomes=tuple(outcomes),
            success_prob_when_valid=p_succ,
            success_ci_low=s_lo,
            success_ci_high=s_hi,
            valid_trials=valid_trials,
            invalid_trials=invalid_trials,
            shard_effect_hv=eff_hv,
        )

    def mdl_bits(self) -> int:
        return compressed_bits({k: c.to_compact_dict() for k, c in sorted(self.cards.items())})
