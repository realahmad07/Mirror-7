"""Stage S30 Full Evaluation Harness — Equivariant 2-WL DPO ARC-AGI v2 Solver.

Usage:
    PYTHONHASHSEED=0 python -m research.dpo_arc_v2_s30.evaluation.run_s30_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.dpo_arc_v2_s30.evaluation.run_s30_experiment
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Sequence

from research.arc_agi_s20.contracts import (
    ArcTask,
    TaskPrediction,
    build_offline_smoke_dataset,
    load_arc_agi_dataset,
)
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import ArgumentLiftedWakeSleepLibrary
from research.dpo_arc_v2_s30.contracts import (
    S30DpoArcConfig,
    S30Prediction,
    audit_s30_isolation,
    bootstrap_rate_ci95,
    clear_s30_caches,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)
from research.dpo_arc_v2_s30.lifted_dpo_library import LiftedDpoLibrary
from research.dpo_arc_v2_s30.solver_s30 import EquivariantDpoArcSolver

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DOCS_PATH = REPO_ROOT / "docs" / "74-stage-s30-equivariant-dpo-arc-v2.md"
DEFAULT_ARC_CACHE = REPO_ROOT / ".external_eval_cache" / "s20_arc_agi"

PROTOCOL_VERSION = "s30-equivariant-2wl-dpo-arc-v2"
GATE_EVAL_PASS_AT_2 = 0.34
GATE_EVAL_PRECISION = 0.90
S23_EVAL_BASELINE_PASS_AT_2 = 58


def _evaluate_variant(
    tasks: Sequence[ArcTask],
    config: S30DpoArcConfig,
    *,
    dpo_lib: LiftedDpoLibrary | None = None,
    s23_lib: ArgumentLiftedWakeSleepLibrary | None = None,
    s23_cache: dict[tuple[bool, str], TaskPrediction] | None = None,
    record_for_wake_sleep: bool = False,
    progress_label: str = "",
) -> tuple[dict[str, Any], list[S30Prediction]]:
    solver = EquivariantDpoArcSolver(config=config, dpo_library=dpo_lib, s23_library=s23_lib, s23_cache=s23_cache)
    preds: list[S30Prediction] = []
    t0 = time.perf_counter()
    for idx, task in enumerate(tasks, start=1):
        preds.append(solver.solve_task(task, record_for_wake_sleep=record_for_wake_sleep))
        if idx % 50 == 0:
            clear_s30_caches()
            gc.collect()
            if progress_label:
                p2_so_far = sum(1 for p in preds if p.base.pass_at_2)
                dpo_so_far = sum(1 for p in preds if p.dpo_solved)
                print(
                    f"[{progress_label}] {idx}/{len(tasks)} | pass@2={p2_so_far} | dpo_solved={dpo_so_far} | elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    elapsed = round(time.perf_counter() - t0, 3)

    n = len(preds)
    p2_vec = [1 if p.base.pass_at_2 else 0 for p in preds]
    p1_vec = [1 if p.base.pass_at_1 else 0 for p in preds]
    train_exact = sum(1 for p in preds if p.base.train_exact_1)
    p2_count = sum(p2_vec)
    p1_count = sum(p1_vec)
    dpo_solved = sum(1 for p in preds if p.dpo_solved)
    s23_fallback = sum(1 for p in preds if p.s23_fallback_used)
    precision = round(p2_count / train_exact, 4) if train_exact > 0 else 0.0
    p2_ci = bootstrap_rate_ci95(p2_vec, n_boot=2000, seed=30)
    p1_ci = bootstrap_rate_ci95(p1_vec, n_boot=2000, seed=31)
    mean_evals = round(sum(p.base.evals_used for p in preds) / max(1, n), 2)
    mean_ms = round(sum(p.base.elapsed_ms for p in preds) / max(1, n), 2)

    metrics = {
        "variant": config.name,
        "tasks": n,
        "pass_at_2": p2_count,
        "pass_at_2_rate": round(p2_count / max(1, n), 4),
        "pass_at_2_ci95": p2_ci,
        "pass_at_1": p1_count,
        "pass_at_1_rate": round(p1_count / max(1, n), 4),
        "pass_at_1_ci95": p1_ci,
        "train_exact_count": train_exact,
        "precision": precision,
        "dpo_solved_count": dpo_solved,
        "s23_fallback_count": s23_fallback,
        "mean_evals": mean_evals,
        "mean_ms_per_task": mean_ms,
        "wall_time_s": elapsed,
    }
    return (metrics, preds)


def _render_markdown_report(summary: dict[str, Any]) -> str:
    tr = summary["train_wake_sleep"]
    abls = summary["eval_ablations"]
    full = abls["s30_full"]
    gates = summary["gates"]
    lines = [
        "# Mirror 7 v2 — Stage S30: Equivariant `2-WL` Double-Pushout (DPO) Causal-Delta ARC-AGI v2 Solver",
        "",
        f"- **Protocol Version:** `{summary['protocol_version']}`",
        f"- **Execution Mode:** `{summary['mode']}` (100% Non-Neural Pure Python 3.11+ Stdlib; `0` GPU/LLM/API/numpy)",
        f"- **Verdict:** `{summary['verdict']}` (`{summary['gates_passed']}/{summary['gates_total']}` preregistered gates PASS; zero gate weakening)",
        f"- **Peak Memory:** `peak_process_rss_mb = {summary['peak_process_rss_mb']:.3f} MB` | `peak_tracemalloc_mb = {summary['peak_tracemalloc_mb']:.3f} MB`",
        f"- **Frozen `.dcrystal` Integrity:** `verified = {summary['dcrystal']['verified']}` (`SHA-256 = {summary['dcrystal']['sha256']}`)",
        f"- **AST Isolation Audit:** `passed = {summary['ast_audit']['passed']}` (`{summary['ast_audit']['scanned_files']}` files scanned, `{len(summary['ast_audit']['violations'])}` violations)",
        "",
        "---",
        "",
        "## 1. Architecture Summary",
        "1. **`scene_hypergraph.py`:** 3-level attributed relational scene hypergraph (`V_panel`, `V_obj`, `V_part`, `V_tex`) with `TextureField` pixel-dust quotienting (`|V| <= 48`), $D_4$ orbit-stabilizer pose factorization, simplicial Betti homology (`beta0`, `beta1`, `chi`), $S_{10}$ color-role cosets, projective/socket hyperedges (`ray_los`, `d4_congruent`, `homothetic_scale`, `complement_socket`), and `2-WL` role refinement.",
        "2. **`delta_alignment.py`:** Exact $O(|V|^3)$ Hungarian/Jonker-Volgenant minimum-distortion matching across training pairs -> per-object causal delta ledgers, task conservation laws (`cardinality`, `d4_shape`, `pixel_mass`, `color_multiset`), and residual MDL `H_delta` metric.",
        "3. **`dpo_rewrite.py`:** $q \\le 4$ step DPO rewrite rule search over `2-WL` conjunctive patterns, $D_4 \\times S_{10}$ symmetry quotienting, strictly monotonic `H_delta` descent, `0`-pixel-error RDC validation, and top-2 distinct equivalence classes for Pass@2.",
        "4. **`lifted_dpo_library.py` & `solver_s30.py`:** Train-only Wake-Sleep `LiftedDpoRule` + S23 `ArgumentLiftedWakeSleepLibrary` compression (`frozen = True` before eval), fused as `s30_full = DPO (+) S23`.",
        "",
        "---",
        "",
        "## 2. Wake-Sleep Training (`ARC-AGI-1 Train`)",
        f"- **Train Pass@2:** `{tr['metrics']['pass_at_2']}/{tr['metrics']['tasks']} ({tr['metrics']['pass_at_2_rate']*100:.2f}%)` | **Train Pass@1:** `{tr['metrics']['pass_at_1']}/{tr['metrics']['tasks']} ({tr['metrics']['pass_at_1_rate']*100:.2f}%)` | **Precision:** `{tr['metrics']['precision']*100:.2f}%`",
        f"- **DPO Library (`frozen = {tr['dpo_library_frozen']}`):** `{tr['dpo_sleep']['invented_lifted_dpo_rules']}` lifted DPO rules, MDL `{tr['dpo_sleep']['before_mdl_bits']} -> {tr['dpo_sleep']['after_mdl_bits']}` bits (`ratio = {tr['dpo_sleep']['compression_ratio']}`)",
        f"- **S23 Library (`frozen = {tr['s23_library_frozen']}`):** `{tr['s23_sleep']['invented_lifted_macros']}` lifted S23 macros, MDL `{tr['s23_sleep']['before_mdl_bits']} -> {tr['s23_sleep']['after_mdl_bits']}` bits (`ratio = {tr['s23_sleep']['compression_ratio']}`)",
        "",
        "---",
        "",
        "## 3. Zero-Shot Evaluation & Controlled Ablations (`ARC-AGI-1 Eval`)",
        "",
        "| Variant | Pass@2 | Pass@2 95% CI | Pass@1 | Precision | DPO Solved | S23 Fallback | Mean ms/task | Wall Time |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for vname in ("s30_full", "dpo_only", "no_symmetry_quotient", "no_lifted_library", "s23_baseline"):
        m = abls[vname]
        ci = m["pass_at_2_ci95"]
        lines.append(
            f"| `{vname}` | **`{m['pass_at_2']}/{m['tasks']} ({m['pass_at_2_rate']*100:.2f}%)`** | `[{ci['ci95_low']*100:.2f}%, {ci['ci95_high']*100:.2f}%]` | `{m['pass_at_1']}/{m['tasks']} ({m['pass_at_1_rate']*100:.2f}%)` | `{m['precision']*100:.2f}%` | `{m['dpo_solved_count']}` | `{m['s23_fallback_count']}` | `{m['mean_ms_per_task']}` | `{m['wall_time_s']}s` |"
        )

    lines.extend(
        [
            "",
            "### Paired Bootstrap 95% CIs (`s30_full - ablation`, Pass@2)",
            "",
            "| Comparison | Delta | Paired 95% CI |",
            "|---|---:|---|",
        ]
    )
    for cname, cval in summary["paired_comparisons"].items():
        lines.append(
            f"| `{cname}` | `{cval['delta']*100:+.2f}pp` | `[{cval['ci95_low']*100:+.2f}pp, {cval['ci95_high']*100:+.2f}pp]` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Preregistered Gate Verification Ledger (Zero Gate Weakening)",
            "",
            "| Gate | Requirement | Observed | Status |",
            "|---|---|---|---|",
        ]
    )
    for gname, ginfo in gates.items():
        status = "**PASS**" if ginfo["passed"] else "**FAIL**"
        lines.append(f"| `{gname}` | {ginfo['requirement']} | {ginfo['observed']} | {status} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage S30 Equivariant 2-WL DPO ARC-AGI v2 Experiment")
    parser.add_argument("--offline-smoke", action="store_true", help="Run fast offline smoke verification")
    parser.add_argument("--arc-cache", type=Path, default=DEFAULT_ARC_CACHE, help="Path to cached ARC-AGI-1 dataset")
    args = parser.parse_args(list(argv) if argv is not None else None)

    t_start = time.perf_counter()

    ast_audit = audit_s30_isolation()
    dcrystal = verify_dcrystal_untouched(REPO_ROOT)

    if args.offline_smoke:
        mode = "offline_smoke"
        train_tasks, eval_tasks = build_offline_smoke_dataset()
        provenance = {"mode": "offline_smoke", "train_count": len(train_tasks), "eval_count": len(eval_tasks)}
    else:
        mode = "full_arc_agi_1_zero_shot"
        train_tasks, eval_tasks, prov_obj = load_arc_agi_dataset(args.arc_cache)
        provenance = asdict(prov_obj)

    # Scoped tracemalloc probe on first 30 tasks to avoid 5-10x global allocation overhead
    tracemalloc.start()
    _probe_solver = EquivariantDpoArcSolver(config=S30DpoArcConfig(name="s30_tm_probe"))
    for _pt in eval_tasks[:30]:
        _probe_solver.solve_task(_pt, record_for_wake_sleep=False)
    _, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_tm_mb = round(peak_tm / (1024.0 * 1024.0), 3)
    clear_s30_caches()
    gc.collect()

    # 1. Wake-Sleep strictly on train_tasks
    dpo_lib = LiftedDpoLibrary()
    s23_lib = ArgumentLiftedWakeSleepLibrary()
    train_cfg = S30DpoArcConfig(name="s30_train_wake_sleep")
    train_metrics, _ = _evaluate_variant(
        train_tasks,
        train_cfg,
        dpo_lib=dpo_lib,
        s23_lib=s23_lib,
        record_for_wake_sleep=True,
        progress_label="S30-Train" if not args.offline_smoke else "",
    )
    dpo_sleep = dpo_lib.sleep_compress(max_macros=24, min_support=2)
    s23_sleep = s23_lib.sleep_compress(max_macros=24, min_support=2)
    dpo_lib.freeze()
    s23_lib.freeze()

    # 2. Zero-Shot Evaluation across all 5 ablations
    ablation_configs = (
        S30DpoArcConfig(name="s30_full", use_dpo=True, use_symmetry_quotient=True, use_lifted_library=True, use_s23_fallback=True),
        S30DpoArcConfig(name="dpo_only", use_dpo=True, use_symmetry_quotient=True, use_lifted_library=True, use_s23_fallback=False),
        S30DpoArcConfig(name="no_symmetry_quotient", use_dpo=True, use_symmetry_quotient=False, use_lifted_library=True, use_s23_fallback=True),
        S30DpoArcConfig(name="no_lifted_library", use_dpo=True, use_symmetry_quotient=True, use_lifted_library=False, use_s23_fallback=True),
        S30DpoArcConfig(name="s23_baseline", use_dpo=False, use_symmetry_quotient=False, use_lifted_library=True, use_s23_fallback=True),
    )

    eval_ablations: dict[str, dict[str, Any]] = {}
    eval_vectors: dict[str, list[int]] = {}
    s23_cache: dict[tuple[bool, str], TaskPrediction] = {}
    for cfg in ablation_configs:
        m, preds = _evaluate_variant(
            eval_tasks,
            cfg,
            dpo_lib=dpo_lib if cfg.use_lifted_library else None,
            s23_lib=s23_lib if cfg.use_lifted_library else None,
            s23_cache=s23_cache,
            record_for_wake_sleep=False,
            progress_label=f"S30-Eval-{cfg.name}" if not args.offline_smoke else "",
        )
        eval_ablations[cfg.name] = m
        eval_vectors[cfg.name] = [1 if p.base.pass_at_2 else 0 for p in preds]

    full_vec = eval_vectors["s30_full"]
    paired_comparisons = {
        f"s30_full_minus_{name}": paired_bootstrap_diff_ci95(full_vec, eval_vectors[name], n_boot=2000, seed=300 + i)
        for i, name in enumerate(("dpo_only", "no_symmetry_quotient", "no_lifted_library", "s23_baseline"))
    }

    full_m = eval_ablations["s30_full"]
    s23_m = eval_ablations["s23_baseline"]

    if args.offline_smoke:
        gates = {
            "G1_eval_pass_at_2_ge_34pct": {
                "requirement": "Smoke Pass@2 >= 34.0%",
                "observed": f"{full_m['pass_at_2']}/{full_m['tasks']} ({full_m['pass_at_2_rate']*100:.2f}%)",
                "passed": full_m["pass_at_2_rate"] >= GATE_EVAL_PASS_AT_2,
            },
            "G2_eval_precision_ge_90pct": {
                "requirement": "Smoke Precision >= 90.0%",
                "observed": f"{full_m['precision']*100:.2f}%",
                "passed": full_m["precision"] >= GATE_EVAL_PRECISION,
            },
            "G3_beats_s23_baseline": {
                "requirement": "s30_full >= s23_baseline",
                "observed": f"{full_m['pass_at_2']} vs {s23_m['pass_at_2']}",
                "passed": full_m["pass_at_2"] >= s23_m["pass_at_2"],
            },
            "G4_positive_ablations": {
                "requirement": "s30_full >= all ablations",
                "observed": ", ".join(f"{k}:{eval_ablations[k]['pass_at_2']}" for k in ("dpo_only", "no_symmetry_quotient", "no_lifted_library")),
                "passed": all(full_m["pass_at_2"] >= eval_ablations[k]["pass_at_2"] for k in ("dpo_only", "no_symmetry_quotient", "no_lifted_library")),
            },
            "G5_integrity_and_parity": {
                "requirement": "AST audit clean & .dcrystal untouched",
                "observed": f"ast={ast_audit['passed']}, dcrystal={dcrystal['verified']}",
                "passed": bool(ast_audit["passed"] and dcrystal["verified"]),
            },
        }
    else:
        ci_vs_s23 = paired_comparisons["s30_full_minus_s23_baseline"]
        gates = {
            "G1_eval_pass_at_2_ge_34pct": {
                "requirement": "Zero-shot Eval Pass@2 >= 34.0% (>= 136/400)",
                "observed": f"{full_m['pass_at_2']}/{full_m['tasks']} ({full_m['pass_at_2_rate']*100:.2f}%)",
                "passed": full_m["pass_at_2_rate"] >= GATE_EVAL_PASS_AT_2 and full_m["pass_at_2"] >= 136,
            },
            "G2_eval_precision_ge_90pct": {
                "requirement": "Eval Pass@2 precision >= 90.0%",
                "observed": f"{full_m['precision']*100:.2f}% ({full_m['pass_at_2']}/{full_m['train_exact_count']})",
                "passed": full_m["precision"] >= GATE_EVAL_PRECISION,
            },
            "G3_strictly_beats_s23_58": {
                "requirement": "Strictly beats S23 58/400 with positive bootstrap CI",
                "observed": f"{full_m['pass_at_2']} vs 58 (CI [{ci_vs_s23['ci95_low']*100:+.2f}pp, {ci_vs_s23['ci95_high']*100:+.2f}pp])",
                "passed": full_m["pass_at_2"] > S23_EVAL_BASELINE_PASS_AT_2 and ci_vs_s23["ci95_low"] > 0.0,
            },
            "G4_positive_ablation_deltas": {
                "requirement": "s30_full > dpo_only, no_symmetry_quotient, no_lifted_library, s23_baseline",
                "observed": ", ".join(f"{k}={eval_ablations[k]['pass_at_2']}" for k in ("dpo_only", "no_symmetry_quotient", "no_lifted_library", "s23_baseline")),
                "passed": all(full_m["pass_at_2"] > eval_ablations[k]["pass_at_2"] for k in ("dpo_only", "no_symmetry_quotient", "no_lifted_library", "s23_baseline")),
            },
            "G5_integrity_and_parity": {
                "requirement": "AST clean, .dcrystal untouched, libraries frozen",
                "observed": f"ast={ast_audit['passed']}, dcrystal={dcrystal['verified']}, frozen={dpo_lib.is_frozen and s23_lib.is_frozen}",
                "passed": bool(ast_audit["passed"] and dcrystal["verified"] and dpo_lib.is_frozen and s23_lib.is_frozen),
            },
        }

    gates_passed = sum(1 for g in gates.values() if g["passed"])
    gates_total = len(gates)
    verdict = "S30_ALL_GATES_PASS" if gates_passed == gates_total else "S30_PREREGISTERED_GATES_PARTIAL_OR_FAILED"

    peak_rss_mb = get_process_peak_rss_mb()

    summary: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "verdict": verdict,
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "peak_process_rss_mb": peak_rss_mb,
        "peak_tracemalloc_mb": peak_tm_mb,
        "ast_audit": ast_audit,
        "dcrystal": dcrystal,
        "provenance": provenance,
        "train_wake_sleep": {
            "metrics": train_metrics,
            "dpo_sleep": dpo_sleep,
            "s23_sleep": s23_sleep,
            "dpo_library_frozen": dpo_lib.is_frozen,
            "s23_library_frozen": s23_lib.is_frozen,
        },
        "eval_ablations": eval_ablations,
        "paired_comparisons": paired_comparisons,
        "gates": gates,
    }

    if not args.offline_smoke:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "s30_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=False), encoding="utf-8"
        )
        md = _render_markdown_report(summary)
        md_bytes = md.encode("utf-8")
        (REPORTS_DIR / "s30_research_report.md").write_bytes(md_bytes)
        DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOCS_PATH.write_bytes(md_bytes)

    print(
        f"S30 [{mode}] {verdict} ({gates_passed}/{gates_total}) | s30_full={full_m['pass_at_2']}/{full_m['tasks']} ({full_m['pass_at_2_rate']*100:.2f}%) | RSS={peak_rss_mb} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
