"""Evaluator-only stochastic, noisy, partially-observable interactive world simulator (Stage S13).

ISOLATION:
- STRICTLY EVALUATOR-ONLY: learner modules MUST NEVER import this file.
- Supports BOTH primary benchmark domain (networked logistics/relay ops) and a 100% lexically
  disjoint alien domain (bioreactor/hydroponics) to verify zero hardcoded domain assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Mapping, Sequence

from research.stochastic_world_s13.contracts import ActionCall, FactTuple, PublicObservation, StochasticEpisode


@dataclass(frozen=True)
class HiddenOutcomeBranch:
    """One probabilistic outcome branch of a hidden stochastic action."""

    prob: float
    adds: tuple[tuple[str, str, str], ...]  # template using ?0, ?1, ... or literal
    removes: tuple[tuple[str, str, str], ...]
    label: str


@dataclass(frozen=True)
class HiddenStochasticRule:
    """Hidden ground-truth stochastic transition rule (evaluator-only!)."""

    action_name: str
    arg_types: tuple[str, ...]
    preconditions: tuple[tuple[str, str, str], ...]  # must hold in true latent state
    branches: tuple[HiddenOutcomeBranch, ...]  # probabilities sum to 1.0


@dataclass(frozen=True)
class DomainSpec:
    """Complete hidden domain specification with disjoint train/heldout entity pools."""

    domain_id: str
    entity_types_map: Mapping[str, str]
    train_entities: Mapping[str, tuple[str, ...]]
    heldout_entities: Mapping[str, tuple[str, ...]]
    predicates_values: Mapping[str, tuple[str, ...]]
    rules: Mapping[str, HiddenStochasticRule]
    sensor_noise_prob: float = 0.08
    occlusion_prob: float = 0.25


def build_primary_relay_domain() -> DomainSpec:
    """Primary S13 stochastic interactive domain (4 probabilistic actions + latent guards + noise)."""
    rules = {
        "route_packet": HiddenStochasticRule(
            action_name="route_packet",
            arg_types=("packet", "node", "node"),
            preconditions=(("?0", "at", "?1"), ("?2", "link_state", "up"), ("?2", "sealed", "false")),
            branches=(
                HiddenOutcomeBranch(0.84, (("?0", "at", "?2"),), (("?0", "at", "?1"),), "delivered"),
                HiddenOutcomeBranch(0.10, (("?0", "at", "?2"), ("?2", "link_state", "degraded")), (("?0", "at", "?1"), ("?2", "link_state", "up")), "delivered_with_wear"),
                HiddenOutcomeBranch(0.06, (), (), "packet_dropped"),
            ),
        ),
        "unseal_node": HiddenStochasticRule(
            action_name="unseal_node",
            arg_types=("node",),
            preconditions=(("?0", "sealed", "true"),),
            branches=(
                HiddenOutcomeBranch(0.88, (("?0", "sealed", "false"),), (("?0", "sealed", "true"),), "unsealed"),
                HiddenOutcomeBranch(0.12, (), (), "latch_jammed"),
            ),
        ),
        "repair_link": HiddenStochasticRule(
            action_name="repair_link",
            arg_types=("node",),
            preconditions=(("?0", "link_state", "down"),),
            branches=(
                HiddenOutcomeBranch(0.85, (("?0", "link_state", "up"),), (("?0", "link_state", "down"),), "repaired"),
                HiddenOutcomeBranch(0.15, (), (), "repair_retry"),
            ),
        ),
        "seal_node": HiddenStochasticRule(
            action_name="seal_node",
            arg_types=("node",),
            preconditions=(("?0", "sealed", "false"),),
            branches=(
                HiddenOutcomeBranch(0.92, (("?0", "sealed", "true"),), (("?0", "sealed", "false"),), "sealed"),
                HiddenOutcomeBranch(0.08, (), (), "seal_slip"),
            ),
        ),
    }
    return DomainSpec(
        domain_id="s13_relay_ops",
        entity_types_map={"packet": "packet", "node": "node"},
        train_entities={
            "packet": ("pkt_alpha", "pkt_beta", "pkt_gamma", "pkt_delta"),
            "node": ("hub_north", "hub_south", "hub_east", "hub_west", "hub_core"),
        },
        heldout_entities={
            "packet": ("msg_zephyr", "msg_orion", "msg_nova", "msg_quasar"),
            "node": ("relay_cobalt", "relay_amber", "relay_onyx", "relay_jade", "relay_quartz"),
        },
        predicates_values={
            "link_state": ("up", "down", "degraded"),
            "sealed": ("true", "false"),
        },
        rules=rules,
        sensor_noise_prob=0.07,
        occlusion_prob=0.30,
    )


def build_alien_hydro_domain() -> DomainSpec:
    """100% lexically disjoint alien stochastic domain proving zero hardcoded domain literals."""
    rules = {
        "pump_nutrient": HiddenStochasticRule(
            action_name="pump_nutrient",
            arg_types=("solute", "vat", "vat"),
            preconditions=(("?0", "inside", "?1"), ("?2", "valve_mode", "open"), ("?2", "pressurized", "false")),
            branches=(
                HiddenOutcomeBranch(0.85, (("?0", "inside", "?2"),), (("?0", "inside", "?1"),), "pumped"),
                HiddenOutcomeBranch(0.15, (), (), "airlock_stall"),
            ),
        ),
        "depressurize_vat": HiddenStochasticRule(
            action_name="depressurize_vat",
            arg_types=("vat",),
            preconditions=(("?0", "pressurized", "true"),),
            branches=(
                HiddenOutcomeBranch(0.90, (("?0", "pressurized", "false"),), (("?0", "pressurized", "true"),), "vented"),
                HiddenOutcomeBranch(0.10, (), (), "vent_stick"),
            ),
        ),
        "open_valve": HiddenStochasticRule(
            action_name="open_valve",
            arg_types=("vat",),
            preconditions=(("?0", "valve_mode", "closed"),),
            branches=(
                HiddenOutcomeBranch(0.86, (("?0", "valve_mode", "open"),), (("?0", "valve_mode", "closed"),), "opened"),
                HiddenOutcomeBranch(0.14, (), (), "valve_slip"),
            ),
        ),
    }
    return DomainSpec(
        domain_id="s13_alien_hydro",
        entity_types_map={"solute": "solute", "vat": "vat"},
        train_entities={
            "solute": ("k_mix", "n_mix", "p_mix"),
            "vat": ("tank_1", "tank_2", "tank_3", "tank_4"),
        },
        heldout_entities={
            "solute": ("xeno_gel", "bion_sap", "pyro_sol"),
            "vat": ("pod_vega", "pod_lyra", "pod_draco", "pod_cetus"),
        },
        predicates_values={
            "valve_mode": ("open", "closed"),
            "pressurized": ("true", "false"),
        },
        rules=rules,
        sensor_noise_prob=0.07,
        occlusion_prob=0.30,
    )


def _subst(tpl: tuple[str, str, str], args: Sequence[str]) -> FactTuple:
    out: list[str] = []
    for part in tpl:
        if part.startswith("?") and part[1:].isdigit():
            out.append(args[int(part[1:])])
        else:
            out.append(part)
    return (out[0], out[1], out[2])


class InteractiveStochasticWorld:
    """Interactive black-box stochastic world with noisy observations & grounded diagnostic tools."""

    def __init__(
        self,
        domain: DomainSpec,
        initial_facts: frozenset[FactTuple],
        entity_types: Mapping[str, str],
        *,
        seed: int = 101,
        occlusion_override: frozenset[tuple[str, str]] | None = None,
    ) -> None:
        self._domain = domain
        self._latent_facts: set[FactTuple] = set(initial_facts)
        self._entity_types: dict[str, str] = dict(entity_types)
        self._entities: tuple[str, ...] = tuple(sorted(entity_types.keys()))
        self._rng = random.Random(seed)
        self._step_index = 0
        self._tool_calls = 0
        self._world_actions = 0
        self._fixed_occluded: set[tuple[str, str]] = (
            set(occlusion_override) if occlusion_override is not None else self._sample_initial_occlusions()
        )

    def _sample_initial_occlusions(self) -> set[tuple[str, str]]:
        occ: set[tuple[str, str]] = set()
        for s, p, _ in sorted(self._latent_facts):
            if p in self._domain.predicates_values and self._rng.random() < self._domain.occlusion_prob:
                occ.add((s, p))
        return occ

    @property
    def latent_facts_evaluator_only(self) -> frozenset[FactTuple]:
        """Strictly evaluator-only access to ground-truth latent state."""
        return frozenset(self._latent_facts)

    @property
    def tool_calls(self) -> int:
        return self._tool_calls

    @property
    def world_actions(self) -> int:
        return self._world_actions

    def observe(self, *, tool_result: str = "", force_clean_keys: frozenset[tuple[str, str]] = frozenset()) -> PublicObservation:
        """Emit noisy, partially-occluded public observation."""
        obs: set[FactTuple] = set()
        occ_out: set[tuple[str, str]] = set()
        for s, p, v in sorted(self._latent_facts):
            key = (s, p)
            if key in self._fixed_occluded and key not in force_clean_keys:
                occ_out.add(key)
                continue
            if key not in force_clean_keys and p in self._domain.predicates_values and self._rng.random() < self._domain.sensor_noise_prob:
                alts = [val for val in self._domain.predicates_values[p] if val != v]
                v_noisy = self._rng.choice(alts) if alts else v
                obs.add((s, p, v_noisy))
            else:
                obs.add((s, p, v))
        return PublicObservation(
            observed_facts=frozenset(obs),
            occluded_keys=frozenset(occ_out),
            entities=self._entities,
            entity_types=tuple(sorted(self._entity_types.items())),
            step_index=self._step_index,
            tool_result=tool_result,
        )

    def step(self, action: ActionCall) -> tuple[PublicObservation, bool]:
        """Execute either a grounded diagnostic tool call or a stochastic world action."""
        self._step_index += 1
        if action.is_tool:
            self._tool_calls += 1
            return self._exec_tool(action)

        self._world_actions += 1
        rule = self._domain.rules.get(action.name)
        if rule is None or len(action.args) != len(rule.arg_types):
            return (self.observe(), False)
        for arg, expected_t in zip(action.args, rule.arg_types):
            if self._entity_types.get(arg) != expected_t:
                return (self.observe(), False)

        # Check hidden preconditions against true latent state
        for pre in rule.preconditions:
            if _subst(pre, action.args) not in self._latent_facts:
                return (self.observe(), False)

        # Sample stochastic outcome branch
        r = self._rng.random()
        cum = 0.0
        chosen = rule.branches[-1]
        for br in rule.branches:
            cum += br.prob
            if r <= cum:
                chosen = br
                break

        changed = bool(chosen.adds or chosen.removes)
        for rem in chosen.removes:
            self._latent_facts.discard(_subst(rem, action.args))
        for add in chosen.adds:
            self._latent_facts.add(_subst(add, action.args))
        return (self.observe(), changed)

    def _exec_tool(self, action: ActionCall) -> tuple[PublicObservation, bool]:
        """Grounded read-only diagnostic tools: reveal occluded/noisy latent facts or compute exact counts."""
        if action.name == "telemetry_probe" and len(action.args) == 1:
            target = action.args[0]
            clean_keys = frozenset((s, p) for s, p, _ in self._latent_facts if s == target)
            for k in clean_keys:
                self._fixed_occluded.discard(k)
            revealed = sorted(f"{s}.{p}={v}" for s, p, v in self._latent_facts if s == target)
            return (self.observe(tool_result="; ".join(revealed), force_clean_keys=clean_keys), True)
        if action.name == "calc_tool" and len(action.args) == 3:
            try:
                a, op, b = int(action.args[0]), action.args[1], int(action.args[2])
                res = a + b if op == "+" else (a - b if op == "-" else (a * b if op == "*" else 0))
                return (self.observe(tool_result=str(res)), True)
            except ValueError:
                return (self.observe(tool_result="error"), False)
        return (self.observe(tool_result="unknown_tool"), False)


def generate_training_episodes(
    domain: DomainSpec,
    *,
    seed: int,
    episodes_per_action: int = 24,
) -> tuple[StochasticEpisode, ...]:
    """Generate strictly public noisy/occluded training transitions using TRAIN entity pool ONLY."""
    rng = random.Random(seed)
    episodes: list[StochasticEpisode] = []
    etypes: dict[str, str] = {}
    for tname, ents in domain.train_entities.items():
        for e in ents:
            etypes[e] = tname

    rule_names = sorted(domain.rules.keys())
    loc_pred = "at" if domain.domain_id == "s13_relay_ops" else "inside"
    # Infer container/item entity types purely from domain.train_entities keys
    type_keys = list(domain.train_entities.keys())
    item_type, loc_type = type_keys[0], type_keys[1]
    items = domain.train_entities[item_type]
    locs = domain.train_entities[loc_type]

    for idx in range(episodes_per_action * len(rule_names)):
        act_name = rule_names[idx % len(rule_names)]
        rule = domain.rules[act_name]
        # Build random latent state with balanced positive & negative precondition contrasts
        latent: set[FactTuple] = set()
        for it in items[:2]:
            latent.add((it, loc_pred, rng.choice(locs)))
        for lc in locs:
            for pred, vals in domain.predicates_values.items():
                latent.add((lc, pred, rng.choice(vals)))

        args: list[str] = []
        for at in rule.arg_types:
            pool = domain.train_entities[at]
            cand = rng.choice(pool)
            if cand in args and len(pool) > 1:
                cand = next(x for x in pool if x not in args)
            args.append(cand)

        # Ensure ~65% positive precondition satisfaction and ~35% single-precondition contrast failures per action
        if (idx // len(rule_names)) % 3 != 0:
            for pre in rule.preconditions:
                s, p, v = _subst(pre, args)
                # Remove conflicting values for (s, p)
                latent = {f for f in latent if not (f[0] == s and f[1] == p)}
                latent.add((s, p, v))

        world = InteractiveStochasticWorld(
            domain,
            frozenset(latent),
            etypes,
            seed=seed * 1009 + idx,
            occlusion_override=frozenset(),  # training bench exposes noisy (not totally blind) sensors
        )
        before = world.observe()
        act = ActionCall(name=act_name, args=tuple(args), is_tool=False)
        after, ok = world.step(act)
        episodes.append(
            StochasticEpisode(
                episode_id=f"{domain.domain_id}:s{seed}:ep{idx}",
                before=before,
                action=act,
                after=after,
                action_succeeded_signal=ok,
                seed_tag=f"seed_{seed}",
            )
        )
    return tuple(episodes)


@dataclass(frozen=True)
class InteractiveGoalTask:
    """Held-out interactive planning task on 100% unseen HELDOUT entities with occlusion & noise."""

    task_id: str
    domain_id: str
    world_seed: int
    initial_latent_facts: frozenset[FactTuple]
    entity_types: tuple[tuple[str, str], ...]
    occluded_keys: frozenset[tuple[str, str]]
    goal_fact: FactTuple
    min_optimal_steps: int
    max_budget: int


def generate_heldout_interactive_tasks(
    domain: DomainSpec,
    *,
    seed: int,
    num_tasks: int = 36,
) -> tuple[InteractiveGoalTask, ...]:
    """Generate held-out interactive tasks on unseen HELDOUT entities requiring belief filtering + tools."""
    rng = random.Random(seed + 7777)
    type_keys = list(domain.heldout_entities.keys())
    item_type, loc_type = type_keys[0], type_keys[1]
    items = domain.heldout_entities[item_type]
    locs = domain.heldout_entities[loc_type]
    loc_pred = "at" if domain.domain_id == "s13_relay_ops" else "inside"
    etypes = tuple(sorted([(e, item_type) for e in items[:2]] + [(l, loc_type) for l in locs]))

    tasks: list[InteractiveGoalTask] = []
    for idx in range(num_tasks):
        src_loc = locs[idx % len(locs)]
        dst_loc = locs[(idx + 1 + (idx // len(locs)) % (len(locs) - 1)) % len(locs)]
        item = items[idx % 2]
        latent: set[FactTuple] = {(item, loc_pred, src_loc)}
        occ: set[tuple[str, str]] = set()
        req_steps = 1

        # Set destination guards to a mix of ready (1 step), 1 blocker (2 steps), or 2 blockers (3 steps)
        # AND occlude destination guard facts so the agent MUST reason about uncertainty / use telemetry_probe!
        pred_items = list(domain.predicates_values.items())
        for lc in locs:
            for p_idx, (pred, vals) in enumerate(pred_items):
                if lc == dst_loc:
                    # Control exact difficulty stratum (1, 2, or 3 blockers)
                    tier = idx % 3
                    if tier == 0:
                        val = vals[0] if pred in ("link_state", "valve_mode") else "false"
                    elif tier == 1:
                        if p_idx == 0:
                            val = vals[1] if pred in ("link_state", "valve_mode") else "true"
                            req_steps += 1
                        else:
                            val = "false"
                    else:
                        val = vals[1] if pred in ("link_state", "valve_mode") else "true"
                        req_steps += 1
                    latent.add((lc, pred, val))
                    # Occlude destination status on 2/3 of tasks to test active tool-use information gain!
                    if idx % 3 != 0:
                        occ.add((lc, pred))
                else:
                    latent.add((lc, pred, rng.choice(vals)))

        tasks.append(
            InteractiveGoalTask(
                task_id=f"{domain.domain_id}:s{seed}:task{idx}",
                domain_id=domain.domain_id,
                world_seed=seed * 4099 + idx,
                initial_latent_facts=frozenset(latent),
                entity_types=etypes,
                occluded_keys=frozenset(occ),
                goal_fact=(item, loc_pred, dst_loc),
                min_optimal_steps=req_steps,
                max_budget=req_steps + 6,
            )
        )
    return tuple(tasks)
