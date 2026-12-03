"""Stage S13 5-Seed Evaluation Harness — Noisy, Stochastic & Partially-Observable Interactive Worlds.

Usage:
    PYTHONHASHSEED=0 python -m research.stochastic_world_s13.evaluation.run_s13_stochastic_eval
"""
from __future__ import annotations

import ast
from collections import Counter
import json
import math
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from research.stochastic_world_s13.contracts import ActionCall, FactTuple, StochasticEpisode
from research.stochastic_world_s13.learner.belief_tracker import (
    BayesianBeliefState,
    InfoGainStochasticPlanner,
    NoiseRobustSPRTRefuter,
)
from research.stochastic_world_s13.learner.stochastic_card import (
    StochasticITLInducer,
    StochasticOperatorCard,
)
from research.stochastic_world_s13.simulator.stochastic_env import (
    DomainSpec,
    InteractiveGoalTask,
    InteractiveStochasticWorld,
    build_alien_hydro_domain,
    build_primary_relay_domain,
    generate_heldout_interactive_tasks,
    generate_training_episodes,
)

SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"

_FORBIDDEN_LEARNER_IMPORTS = frozenset(
    {"simulator", "stochastic_env", "torch", "transformers", "openai", "anthropic", "google.genai"}
)
_FORBIDDEN_DOMAIN_LITERALS = (
    "route_packet", "unseal_node", "repair_link", "seal_node",
    "pump_nutrient", "depressurize_vat", "open_valve",
    "relay_cobalt", "hub_north", "pod_vega", "xeno_gel",
)


def audit_s13_isolation() -> dict[str, Any]:
    """AST-verify zero simulator imports and zero hardcoded domain literals inside learner/."""
    learner_dir = PKG_ROOT / "learner"
    violations: list[str] = []
    scanned = 0
    for py in sorted(learner_dir.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        low = src.casefold()
        for lit in _FORBIDDEN_DOMAIN_LITERALS:
            if lit in low:
                violations.append(f"{py.name}: hardcoded domain literal {lit!r}")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if set(a.name.split(".")) & _FORBIDDEN_LEARNER_IMPORTS:
                        violations.append(f"{py.name}: forbidden import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if set(node.module.split(".")) & _FORBIDDEN_LEARNER_IMPORTS:
                    violations.append(f"{py.name}: forbidden import {node.module}")
    return {"passed": len(violations) == 0, "scanned_learner_files": scanned, "violations": violations}


def _evaluate_schema_recovery(
    cards: Mapping[str, StochasticOperatorCard], domain: DomainSpec
) -> dict[str, float]:
    """Compare induced probabilistic preconditions & probability calibration against hidden ground truth."""
    tp = fp = fn = 0
    prob_abs_errs: list[float] = []
    for name, rule in domain.rules.items():
        gold_pre = set(rule.preconditions)
        card = cards.get(name)
        pred_pre = set(card.preconditions) if card is not None else set()
        tp += len(gold_pre & pred_pre)
        fp += len(pred_pre - gold_pre)
        fn += len(gold_pre - pred_pre)
        true_succ = sum(br.prob for br in rule.branches if br.adds or br.removes)
        est_succ = card.success_prob_when_valid if card is not None else 0.0
        prob_abs_errs.append(abs(true_succ - est_succ))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precond_precision": round(prec, 4),
        "precond_recall": round(rec, 4),
        "precond_f1": round(f1, 4),
        "mean_prob_mae": round(sum(prob_abs_errs) / max(1, len(prob_abs_errs)), 4),
    }


def _fit_deterministic_s3_baseline(episodes: Sequence[StochasticEpisode]) -> dict[str, StochasticOperatorCard]:
    """Fair S2/S3 deterministic intersection baseline: requires 100% presence across all positive episodes."""
    by_act: dict[str, list[StochasticEpisode]] = {}
    for ep in episodes:
        by_act.setdefault(ep.action.name, []).append(ep)
    cards: dict[str, StochasticOperatorCard] = {}
    for act, eps in by_act.items():
        pos_sets = []
        adds_sets = []
        et0 = dict(eps[0].before.entity_types)
        arg_types = tuple(et0.get(a, "entity") for a in eps[0].action.args)
        for ep in eps:
            if not ep.action_succeeded_signal:
                continue
            r_map = {a: f"?{i}" for i, a in enumerate(ep.action.args)}
            bef = {(r_map[f[0]], f[1], r_map.get(f[2], f[2])) for f in ep.before.observed_facts if f[0] in r_map}
            aft = {(r_map[f[0]], f[1], r_map.get(f[2], f[2])) for f in ep.after.observed_facts if f[0] in r_map}
            pos_sets.append(bef)
            adds_sets.append(aft - bef)
        if not pos_sets:
            continue
        # Strict deterministic intersection (fragile under 7% sensor noise!)
        inter_pre = set.intersection(*pos_sets)
        inter_add = set.intersection(*adds_sets)
        from research.stochastic_world_s13.learner.stochastic_card import StochasticOutcomeTemplate
        cards[act] = StochasticOperatorCard(
            action_name=act,
            arg_types=arg_types,
            preconditions=tuple(sorted(inter_pre)),
            outcomes=(StochasticOutcomeTemplate(tuple(sorted(inter_add)), (), len(pos_sets), 1.0, 0.9, 1.0),),
            success_prob_when_valid=1.0,
            success_ci_low=0.9,
            success_ci_high=1.0,
            valid_trials=len(pos_sets),
            invalid_trials=len(eps) - len(pos_sets),
            shard_effect_hv=0,
        )
    return cards


def _run_interactive_policy(
    domain: DomainSpec,
    tasks: Sequence[InteractiveGoalTask],
    *,
    policy_kind: str,
    cards: Mapping[str, StochasticOperatorCard],
    value_domains: Mapping[str, Sequence[str]],
    seed: int,
) -> dict[str, Any]:
    solved = 0
    total_actions = 0
    total_tools = 0
    failed_world_actions = 0
    rng = random.Random(seed + 999)

    planner = InfoGainStochasticPlanner(
        cards=cards,
        value_domains=value_domains,
        enable_belief_filter=(policy_kind in ("s13_full", "s13_no_tools", "oracle")),
        enable_tool_use=(policy_kind in ("s13_full", "oracle")),
    )

    for task in tasks:
        world = InteractiveStochasticWorld(
            domain,
            task.initial_latent_facts,
            dict(task.entity_types),
            seed=task.world_seed,
            occlusion_override=task.occluded_keys,
        )
        obs = world.observe()
        belief = BayesianBeliefState(value_domains, sensor_noise=domain.sensor_noise_prob)
        if policy_kind == "oracle":
            # Evaluator-only oracle starts with exact ground-truth latent state
            for s, p, v in world.latent_facts_evaluator_only:
                if p in value_domains:
                    belief.beliefs[(s, p)] = {val: (1.0 if val == v else 0.0) for val in value_domains[p]}
                else:
                    belief.location_belief[(s, p)] = v
        else:
            belief.update_from_observation(obs, is_clean_probe=False)

        for _ in range(task.max_budget):
            if task.goal_fact in world.latent_facts_evaluator_only:
                break
            if policy_kind == "random":
                et = dict(obs.entity_types)
                act_name = rng.choice(sorted(domain.rules.keys()))
                rule = domain.rules[act_name]
                args = tuple(rng.choice([e for e, t in et.items() if t == at]) for at in rule.arg_types)
                action: ActionCall | None = ActionCall(act_name, args, is_tool=False)
            else:
                action = planner.choose_next_action(obs, task.goal_fact, belief)
            if action is None:
                break
            obs, ok = world.step(action)
            if action.is_tool:
                total_tools += 1
                belief.update_from_observation(obs, is_clean_probe=True)
            else:
                total_actions += 1
                if not ok:
                    failed_world_actions += 1
                if policy_kind == "oracle":
                    for s, p, v in world.latent_facts_evaluator_only:
                        if p in value_domains:
                            belief.beliefs[(s, p)] = {val: (1.0 if val == v else 0.0) for val in value_domains[p]}
                        else:
                            belief.location_belief[(s, p)] = v
                else:
                    c = cards.get(action.name)
                    if c is not None:
                        belief.predict_action_effect(c, action.args, succeeded=ok)
                    belief.update_from_observation(obs, is_clean_probe=False)

        if task.goal_fact in world.latent_facts_evaluator_only:
            solved += 1

    n = max(1, len(tasks))
    return {
        "goal_success_rate": round(solved / n, 4),
        "solved": solved,
        "total_tasks": len(tasks),
        "mean_world_actions": round(total_actions / n, 3),
        "mean_tool_calls": round(total_tools / n, 3),
        "mean_failed_actions": round(failed_world_actions / n, 3),
    }


def _run_sprt_noise_vs_poison_benchmark(
    cards: Mapping[str, StochasticOperatorCard], seed: int
) -> dict[str, Any]:
    """Verify SPRT distinguishes healthy stochastic noise from poisoned/broken operators."""
    rng = random.Random(seed + 5555)
    # 1. Healthy stochastic stream (50 trials at true p=0.84 -> should NOT false-alarm!)
    healthy_false_alarms = 0
    poison_detected = 0
    poison_detect_steps: list[int] = []
    n_runs = 20
    sample_card = next(iter(cards.values()))
    p_true = max(0.75, min(0.90, sample_card.success_prob_when_valid))
    for _ in range(n_runs):
        ref_h = NoiseRobustSPRTRefuter(alpha=0.01, beta=0.01, delta=0.45)
        for _t in range(40):
            dec = ref_h.observe_outcome(sample_card, succeeded=(rng.random() < p_true))
            if dec.verdict == "REFUTE_BUG_H1":
                healthy_false_alarms += 1
                break
        # 2. Poisoned/drifted operator stream (p dropped to 0.15 -> MUST detect quickly!)
        ref_p = NoiseRobustSPRTRefuter(alpha=0.01, beta=0.01, delta=0.45)
        for step in range(1, 41):
            dec = ref_p.observe_outcome(sample_card, succeeded=(rng.random() < 0.15))
            if dec.verdict == "REFUTE_BUG_H1":
                poison_detected += 1
                poison_detect_steps.append(step)
                break
    return {
        "healthy_false_alarm_rate": round(healthy_false_alarms / n_runs, 4),
        "poison_detection_rate": round(poison_detected / n_runs, 4),
        "mean_steps_to_detect_poison": round(sum(poison_detect_steps) / max(1, len(poison_detect_steps)), 2),
    }


def _mean_ci95(vals: Sequence[float]) -> dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    if n < 2:
        return {"mean": round(m, 4), "std": 0.0, "ci95_low": round(m, 4), "ci95_high": round(m, 4)}
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    t_crit = 2.776 if n == 5 else 1.96
    half = t_crit * sd / math.sqrt(n)
    return {"mean": round(m, 4), "std": round(sd, 4), "ci95_low": round(m - half, 4), "ci95_high": round(m + half, 4)}


def run_s13_evaluation(*, reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    isolation = audit_s13_isolation()
    tracemalloc.start()

    domains = (build_primary_relay_domain(), build_alien_hydro_domain())
    per_domain_out: dict[str, Any] = {}

    for dom in domains:
        seed_runs: list[dict[str, Any]] = []
        for seed in SEEDS:
            train_eps = generate_training_episodes(dom, seed=seed, episodes_per_action=30)
            heldout_tasks = generate_heldout_interactive_tasks(dom, seed=seed, num_tasks=36)

            inducer = StochasticITLInducer()
            s13_cards = inducer.fit(train_eps)
            inducer.freeze()

            det_cards = _fit_deterministic_s3_baseline(train_eps)

            # Evaluator-only oracle cards built strictly from hidden domain rules
            from research.stochastic_world_s13.learner.stochastic_card import StochasticOutcomeTemplate
            oracle_cards = {
                rn: StochasticOperatorCard(
                    action_name=rn,
                    arg_types=r.arg_types,
                    preconditions=r.preconditions,
                    outcomes=tuple(StochasticOutcomeTemplate(b.adds, b.removes, 100, b.prob, b.prob, b.prob) for b in r.branches),
                    success_prob_when_valid=sum(b.prob for b in r.branches if b.adds or b.removes),
                    success_ci_low=0.8,
                    success_ci_high=1.0,
                    valid_trials=100,
                    invalid_trials=0,
                    shard_effect_hv=0,
                )
                for rn, r in dom.rules.items()
            }

            seed_runs.append(
                {
                    "seed": seed,
                    "s13_schema": _evaluate_schema_recovery(s13_cards, dom),
                    "det_s3_schema": _evaluate_schema_recovery(det_cards, dom),
                    "mdl_bits": inducer.mdl_bits(),
                    "sprt": _run_sprt_noise_vs_poison_benchmark(s13_cards, seed),
                    "policies": {
                        "s13_stochastic_shard_itl_rdc": _run_interactive_policy(dom, heldout_tasks, policy_kind="s13_full", cards=s13_cards, value_domains=inducer.value_domains, seed=seed),
                        "ablation_no_tool_use": _run_interactive_policy(dom, heldout_tasks, policy_kind="s13_no_tools", cards=s13_cards, value_domains=inducer.value_domains, seed=seed),
                        "ablation_no_belief_no_tools": _run_interactive_policy(dom, heldout_tasks, policy_kind="greedy", cards=s13_cards, value_domains=inducer.value_domains, seed=seed),
                        "deterministic_itl_s3_baseline": _run_interactive_policy(dom, heldout_tasks, policy_kind="greedy", cards=det_cards, value_domains=inducer.value_domains, seed=seed),
                        "random_interactive_policy": _run_interactive_policy(dom, heldout_tasks, policy_kind="random", cards=s13_cards, value_domains=inducer.value_domains, seed=seed),
                        "isolated_bayesian_oracle": _run_interactive_policy(dom, heldout_tasks, policy_kind="oracle", cards=oracle_cards, value_domains=dom.predicates_values, seed=seed),
                    },
                }
            )

        agg_policies: dict[str, Any] = {}
        for pname in seed_runs[0]["policies"]:
            agg_policies[pname] = {
                "goal_success_rate": _mean_ci95([r["policies"][pname]["goal_success_rate"] for r in seed_runs]),
                "mean_failed_actions": _mean_ci95([r["policies"][pname]["mean_failed_actions"] for r in seed_runs]),
                "mean_tool_calls": _mean_ci95([r["policies"][pname]["mean_tool_calls"] for r in seed_runs]),
            }
        per_domain_out[dom.domain_id] = {
            "s13_schema_f1": _mean_ci95([r["s13_schema"]["precond_f1"] for r in seed_runs]),
            "det_s3_schema_f1": _mean_ci95([r["det_s3_schema"]["precond_f1"] for r in seed_runs]),
            "s13_prob_mae": _mean_ci95([r["s13_schema"]["mean_prob_mae"] for r in seed_runs]),
            "sprt_false_alarm_rate": _mean_ci95([r["sprt"]["healthy_false_alarm_rate"] for r in seed_runs]),
            "sprt_poison_detection_rate": _mean_ci95([r["sprt"]["poison_detection_rate"] for r in seed_runs]),
            "sprt_mean_steps_to_detect": _mean_ci95([r["sprt"]["mean_steps_to_detect_poison"] for r in seed_runs]),
            "mdl_bits_mean": round(sum(r["mdl_bits"] for r in seed_runs) / len(seed_runs), 1),
            "policies": agg_policies,
            "per_seed": seed_runs,
        }

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    p_dom = per_domain_out["s13_relay_ops"]
    a_dom = per_domain_out["s13_alien_hydro"]
    gates = {
        "isolation_zero_domain_literals": isolation["passed"],
        "primary_schema_f1_ge_90pct": p_dom["s13_schema_f1"]["mean"] >= 0.90,
        "alien_schema_f1_ge_90pct": a_dom["s13_schema_f1"]["mean"] >= 0.90,
        "prob_mae_le_0_12": p_dom["s13_prob_mae"]["mean"] <= 0.12 and a_dom["s13_prob_mae"]["mean"] <= 0.12,
        "primary_goal_success_ge_90pct": p_dom["policies"]["s13_stochastic_shard_itl_rdc"]["goal_success_rate"]["mean"] >= 0.90,
        "alien_goal_success_ge_90pct": a_dom["policies"]["s13_stochastic_shard_itl_rdc"]["goal_success_rate"]["mean"] >= 0.90,
        "beats_deterministic_s3_by_30pp": (
            p_dom["policies"]["s13_stochastic_shard_itl_rdc"]["goal_success_rate"]["mean"]
            - p_dom["policies"]["deterministic_itl_s3_baseline"]["goal_success_rate"]["mean"]
        ) >= 0.30,
        "tool_use_beats_no_tools": (
            p_dom["policies"]["s13_stochastic_shard_itl_rdc"]["goal_success_rate"]["mean"]
            > p_dom["policies"]["ablation_no_tool_use"]["goal_success_rate"]["mean"]
        ),
        "sprt_false_alarm_le_5pct": p_dom["sprt_false_alarm_rate"]["mean"] <= 0.05,
        "sprt_poison_detection_ge_95pct": p_dom["sprt_poison_detection_rate"]["mean"] >= 0.95,
        "peak_ram_under_64mb": (peak_bytes / (1024 * 1024)) < 64.0,
    }
    all_pass = all(gates.values())
    summary = {
        "stage": "S13",
        "protocol_version": "s13-stochastic-interactive-worlds-v1",
        "seeds": list(SEEDS),
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "peak_tracemalloc_mb": round(peak_bytes / (1024 * 1024), 3),
        "isolation_audit": isolation,
        "domains": per_domain_out,
        "gates": gates,
        "all_gates_passed": all_pass,
        "verdict": (
            "S13_STOCHASTIC_INTERACTIVE_LEARNING_AND_TOOL_USE_PASSED"
            if all_pass
            else "S13_STOCHASTIC_WORLD_GATES_FAILED"
        ),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s13_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md = [
        "# Stage S13 — Noisy, Stochastic & Partially-Observable Interactive Worlds (5-Seed Report)",
        "",
        f"- **Verdict:** `{summary['verdict']}` (`{sum(gates.values())}/{len(gates)}` gates passed)",
        f"- **Wall Time:** `{summary['elapsed_wall_s']}s` | **Peak RAM:** `{summary['peak_tracemalloc_mb']} MB`",
        "",
        "| Domain | Policy | Goal Success (95% CI) | Failed Actions | Tool Calls |",
        "|---|---|---:|---:|---:|",
    ]
    for did, ddata in per_domain_out.items():
        for pname, pstat in ddata["policies"].items():
            g = pstat["goal_success_rate"]
            md.append(
                f"| `{did}` | `{pname}` | `{g['mean']*100:.2f}% [{g['ci95_low']*100:.1f},{g['ci95_high']*100:.1f}]` | "
                f"`{pstat['mean_failed_actions']['mean']:.2f}` | `{pstat['mean_tool_calls']['mean']:.2f}` |"
            )
    (reports_dir / "s13_research_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_s13_evaluation()
    print(f"[S13] Verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])} gates) in {res['elapsed_wall_s']}s, peak={res['peak_tracemalloc_mb']} MB")
    for did, dd in res["domains"].items():
        print(f"  Domain {did}: schema_F1={dd['s13_schema_f1']['mean']:.2%} (vs det_s3 {dd['det_s3_schema_f1']['mean']:.2%}), prob_MAE={dd['s13_prob_mae']['mean']:.4f}, SPRT FA={dd['sprt_false_alarm_rate']['mean']:.2%} / PoisonDet={dd['sprt_poison_detection_rate']['mean']:.2%}")
        for pn, ps in dd["policies"].items():
            print(f"    {pn:32s}: goal={ps['goal_success_rate']['mean']:.2%} failed={ps['mean_failed_actions']['mean']:.2f} tools={ps['mean_tool_calls']['mean']:.2f}")
