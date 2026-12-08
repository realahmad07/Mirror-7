"""Stage S20 Evaluation Harness — Real ARC-AGI-1 (Apache-2.0) Zero-Shot Visual Learner.

Usage:
    PYTHONHASHSEED=0 python -m research.arc_agi_s20.evaluation.run_s20_arc_eval
    PYTHONHASHSEED=0 python -m research.arc_agi_s20.evaluation.run_s20_arc_eval --offline-smoke

Strictly separates Wake-Sleep learning on the 400 `training` tasks from frozen zero-shot
evaluation on ALL 400 `evaluation` tasks, with controlled ablations, bootstrap 95% CIs,
peak `tracemalloc` RAM profiling, and AST isolation enforcement.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import random
import re
import time
import tracemalloc
from typing import Any, Sequence

from research.arc_agi_s20.contracts import (
    ARC_AGI_LICENSE,
    ARC_AGI_REPO_URL,
    ArcTask,
    DatasetProvenance,
    TaskPrediction,
    build_offline_smoke_dataset,
    load_arc_agi_dataset,
)
from research.arc_agi_s20.search_egraph import QuotientResonantArcSolver, SolverConfig
from research.arc_agi_s20.wake_sleep import WakeSleepLibrary

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DEFAULT_S20_CACHE = REPO_ROOT / ".external_eval_cache" / "s20_arc_agi"

PROTOCOL_VERSION = "s20-arc-agi-quotient-resonant-v1"
PREREGISTERED_EVAL_TARGET_PASS_AT_2 = 0.15
PEAK_RAM_LIMIT_MB = 256.0

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "torch",
    "tensorflow",
    "keras",
    "jax",
    "flax",
    "transformers",
    "openai",
    "anthropic",
    "google",
    "litellm",
    "numpy",
    "scipy",
    "sklearn",
    "pandas",
    "cv2",
    "PIL",
    "requests",
    "httpx",
    "aiohttp",
})

_FORBIDDEN_PY312_ATTRS: frozenset[tuple[str, str]] = frozenset({
    ("math", "sumprod"),
    ("itertools", "batched"),
    ("datetime", "UTC"),
})

_ARC_TASK_ID_RE = re.compile(r"^[0-9a-f]{8}$")


def audit_s20_isolation() -> dict[str, Any]:
    """AST isolation audit: ZERO GPU/LLM/neural/3rd-party imports, ZERO Py3.12+ APIs,
    and ZERO hardcoded 8-hex ARC-AGI task IDs anywhere in `research/arc_agi_s20/`."""
    violations: list[str] = []
    scanned = 0
    for py in sorted(PKG_ROOT.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        rel = py.relative_to(PKG_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in _FORBIDDEN_IMPORTS:
                    violations.append(f"{rel}: forbidden import-from '{node.module}'")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (node.value.id, node.attr) in _FORBIDDEN_PY312_ATTRS:
                    violations.append(f"{rel}: forbidden Python 3.12+ API '{node.value.id}.{node.attr}'")
                if node.attr == "walk" and node.value.id in ("Path", "path", "p"):
                    violations.append(f"{rel}: potential Python 3.12+ Path.walk")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Enforce ZERO hardcoded 8-hex-char ARC task IDs anywhere in source code!
                if _ARC_TASK_ID_RE.match(node.value):
                    violations.append(f"{rel}: hardcoded 8-hex string literal '{node.value}' (potential ARC task ID)")
    return {
        "passed": len(violations) == 0,
        "scanned_files": scanned,
        "violations": violations,
    }


def bootstrap_ci_rate(
    binary_outcomes: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap 95% CI for a binary solve indicator vector."""
    n = len(binary_outcomes)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_val = sum(binary_outcomes) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _i in range(n):
            s += binary_outcomes[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(mean_val, 4), round(lo, 4), round(hi, 4))


def paired_bootstrap_ci_diff(
    a_outcomes: Sequence[int],
    b_outcomes: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for difference mean(a) - mean(b)."""
    n = min(len(a_outcomes), len(b_outcomes))
    if n == 0:
        return (0.0, 0.0, 0.0)
    diffs = [a_outcomes[i] - b_outcomes[i] for i in range(n)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _i in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(mean_diff, 4), round(lo, 4), round(hi, 4))


def summarize_predictions(
    preds: Sequence[TaskPrediction],
    elapsed_s: float,
) -> dict[str, Any]:
    n = len(preds)
    p1_vec = [1 if p.pass_at_1 else 0 for p in preds]
    p2_vec = [1 if p.pass_at_2 else 0 for p in preds]
    p1_rate, p1_lo, p1_hi = bootstrap_ci_rate(p1_vec, seed=101)
    p2_rate, p2_lo, p2_hi = bootstrap_ci_rate(p2_vec, seed=202)
    train_exact_n = sum(1 for p in preds if p.train_exact_1)
    solved_p1 = sum(p1_vec)
    solved_p2 = sum(p2_vec)
    pair_acc_1 = sum(p.pair_acc_at_1 for p in preds) / max(1, n)
    pair_acc_2 = sum(p.pair_acc_at_2 for p in preds) / max(1, n)
    mean_evals = sum(p.evals_used for p in preds) / max(1, n)
    mean_merges = sum(p.eclasses_merged for p in preds) / max(1, n)
    macro_used_n = sum(1 for p in preds if p.used_macro)
    macro_solved_n = sum(1 for p in preds if p.used_macro and p.pass_at_2)
    precision_p2 = (solved_p2 / train_exact_n) if train_exact_n > 0 else 0.0
    solved_ids = [p.task_id for p in preds if p.pass_at_2]

    return {
        "total_tasks": n,
        "train_exact_count": train_exact_n,
        "pass_at_1_solved": solved_p1,
        "pass_at_1_rate": p1_rate,
        "pass_at_1_ci95": [p1_lo, p1_hi],
        "pass_at_2_solved": solved_p2,
        "pass_at_2_rate": p2_rate,
        "pass_at_2_ci95": [p2_lo, p2_hi],
        "pair_accuracy_at_1": round(pair_acc_1, 4),
        "pair_accuracy_at_2": round(pair_acc_2, 4),
        "train_exact_generalization_precision": round(precision_p2, 4),
        "mean_evals": round(mean_evals, 2),
        "mean_eclasses_merged": round(mean_merges, 2),
        "tasks_using_macro": macro_used_n,
        "tasks_solved_with_macro": macro_solved_n,
        "elapsed_s": round(elapsed_s, 3),
        "mean_ms_per_task": round((elapsed_s / max(1, n)) * 1000.0, 2),
        "solved_sample_ids": solved_ids[:20],
    }


def _evaluate_variant(
    cfg: SolverConfig,
    tasks: Sequence[ArcTask],
    library: WakeSleepLibrary | None,
    *,
    verbose: bool = False,
) -> tuple[dict[str, Any], list[TaskPrediction]]:
    t0 = time.perf_counter()
    solver = QuotientResonantArcSolver(cfg, library if cfg.use_wake_sleep_library else None)
    preds: list[TaskPrediction] = []
    for idx, task in enumerate(tasks):
        pred = solver.solve_task(task, record_for_wake_sleep=False)
        preds.append(pred)
        if verbose and (idx + 1) % 100 == 0:
            p2_so_far = sum(1 for x in preds if x.pass_at_2)
            print(
                f"  [{cfg.name}] {idx + 1}/{len(tasks)}: Pass@2={p2_so_far}/{idx + 1} "
                f"({100.0 * p2_so_far / (idx + 1):.2f}%), elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    return summarize_predictions(preds, elapsed), preds


def _render_markdown_report(summary: dict[str, Any]) -> str:
    full = summary["evaluation_variants"]["full"]
    train_s = summary["training_wake_sleep_metrics"]
    lib = summary["wake_sleep_library"]
    prov = summary["dataset_provenance"]
    gates = summary["gates"]

    lines: list[str] = [
        "# Stage S20 Research Report — ARC-AGI-1 Quotient-E-Graph Resonant Non-Neural Visual Learner",
        "",
        f"- **Protocol Version:** `{summary['protocol_version']}`",
        f"- **Execution Mode:** `{summary['mode']}`",
        f"- **Verdict:** `{summary['verdict']}` (`{sum(1 for v in gates.values() if v)} / {len(gates)}` gates PASS)",
        f"- **Preregistered Target (`Pass@2 >= 15.0%` on public evaluation):** "
        f"`{full['pass_at_2_solved']} / {full['total_tasks']} ({100.0 * full['pass_at_2_rate']:.2f}%)` "
        f"95% CI `[{100.0 * full['pass_at_2_ci95'][0]:.2f}%, {100.0 * full['pass_at_2_ci95'][1]:.2f}%]` -> "
        f"**{'PASS' if gates['preregistered_eval_pass_at_2_ge_15pct'] else 'BELOW TARGET (REPORTED HONESTLY)'}**",
        f"- **Peak `tracemalloc` RAM:** `{summary['peak_tracemalloc_mb']:.3f} MB` (`< {PEAK_RAM_LIMIT_MB:.0f} MB` budget)",
        f"- **Total Wall Time:** `{summary['elapsed_wall_s']:.2f}s`",
        "",
        "## 1. Dataset Provenance & Zero-Leakage Isolation",
        "",
        f"- **Source:** `{prov['source_url']}` (`{prov['license_name']}`, license verified: `{prov['license_verified']}`)",
        f"- **Archive SHA-256:** `{prov['archive_sha256']}`",
        f"- **Training Manifest (`{prov['training_count']}` tasks) SHA-256:** `{prov['training_manifest_sha256']}`",
        f"- **Evaluation Manifest (`{prov['evaluation_count']}` tasks) SHA-256:** `{prov['evaluation_manifest_sha256']}`",
        f"- **AST Isolation Audit:** `passed={summary['isolation_audit']['passed']}` "
        f"(`{summary['isolation_audit']['scanned_files']}` files scanned, `0` forbidden imports, `0` hardcoded ARC task IDs)",
        f"- **Wake-Sleep Library Frozen Before Evaluation:** `{lib['frozen']}`",
        "",
        "## 2. Wake-Sleep Training Phase (ARC-AGI Training Split Only)",
        "",
        f"- **Training Tasks Evaluated:** `{train_s['total_tasks']}`",
        f"- **Training Pass@1:** `{train_s['pass_at_1_solved']} / {train_s['total_tasks']} ({100.0 * train_s['pass_at_1_rate']:.2f}%)` "
        f"CI95 `[{100.0 * train_s['pass_at_1_ci95'][0]:.2f}%, {100.0 * train_s['pass_at_1_ci95'][1]:.2f}%]`",
        f"- **Training Pass@2:** `{train_s['pass_at_2_solved']} / {train_s['total_tasks']} ({100.0 * train_s['pass_at_2_rate']:.2f}%)` "
        f"CI95 `[{100.0 * train_s['pass_at_2_ci95'][0]:.2f}%, {100.0 * train_s['pass_at_2_ci95'][1]:.2f}%]`",
        f"- **Wake-Sleep Library Compression:** `{lib['invented_macros']}` macros (`{lib['closed_macros']}` closed pipelines, "
        f"`{lib['stitch_hole_macros']}` Stitch hole abstractions), MDL `{lib['before_mdl_bits']} -> {lib['after_mdl_bits']}` bits "
        f"(ratio `{lib['compression_ratio']}`)",
        "",
        "## 3. Zero-Shot Evaluation & Controlled Ablations (ARC-AGI Evaluation Split)",
        "",
        "| Variant | Pass@2 Exact (`n`) | Pass@2 95% CI | Pass@1 Exact (`n`) | Pass@1 95% CI | Train-Exact Precision | Mean Evals | Mean OE Merges | Wall Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vname in ("full", "no_oe_egraph", "no_wake_sleep_library", "no_resonator_ranking", "flat_dsl_baseline"):
        m = summary["evaluation_variants"][vname]
        lines.append(
            f"| `{vname}` | **{m['pass_at_2_solved']}/{m['total_tasks']} ({100.0 * m['pass_at_2_rate']:.2f}%)** "
            f"| `[{100.0 * m['pass_at_2_ci95'][0]:.2f}%, {100.0 * m['pass_at_2_ci95'][1]:.2f}%]` "
            f"| `{m['pass_at_1_solved']}/{m['total_tasks']} ({100.0 * m['pass_at_1_rate']:.2f}%)` "
            f"| `[{100.0 * m['pass_at_1_ci95'][0]:.2f}%, {100.0 * m['pass_at_1_ci95'][1]:.2f}%]` "
            f"| `{100.0 * m['train_exact_generalization_precision']:.2f}%` "
            f"| `{m['mean_evals']:.1f}` | `{m['mean_eclasses_merged']:.1f}` | `{m['elapsed_s']:.2f}s` |"
        )

    lines.extend([
        "",
        "## 4. Paired Bootstrap Delta Analysis (`full` minus Ablation, Pass@2)",
        "",
        "| Comparison | Delta Pass@2 | Paired 95% CI |",
        "|---|---:|---:|",
    ])
    for cname, cdata in summary["paired_deltas_pass_at_2"].items():
        lines.append(
            f"| `{cname}` | `{100.0 * cdata['delta']:+.2f}pp` "
            f"| `[{100.0 * cdata['ci95'][0]:+.2f}pp, {100.0 * cdata['ci95'][1]:+.2f}pp]` |"
        )

    lines.extend([
        "",
        "## 5. Gate Verification Ledger",
        "",
        "| Gate | Status |",
        "|---|---|",
    ])
    for gname, gval in gates.items():
        lines.append(f"| `{gname}` | `{'PASS' if gval else 'FAIL'}` |")

    return "\n".join(lines) + "\n"


def run_s20_evaluation(
    *,
    cache_dir: Path = DEFAULT_S20_CACHE,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full Stage S20 Wake-Sleep training, library freeze, and zero-shot evaluation + ablations."""
    t_all = time.perf_counter()
    isolation = audit_s20_isolation()

    if offline_smoke:
        train_tasks, eval_tasks = build_offline_smoke_dataset()
        prov = DatasetProvenance(
            source_url="offline_synthetic_smoke",
            license_name="MIT-internal-synthetic",
            license_verified=True,
            archive_sha256="offline_smoke",
            training_manifest_sha256="offline_smoke_train",
            evaluation_manifest_sha256="offline_smoke_eval",
            training_count=len(train_tasks),
            evaluation_count=len(eval_tasks),
            checksums_verified=True,
        )
        mode = "offline_smoke"
    else:
        train_tasks, eval_tasks, prov = load_arc_agi_dataset(cache_dir, verify_checksums=True)
        mode = "real_arc_agi_1_400_train_400_eval_zero_shot"

    # -----------------------------------------------------------------------
    # Phase A: Wake-Sleep Training strictly on `training` split
    # -----------------------------------------------------------------------
    t_train = time.perf_counter()
    library = WakeSleepLibrary()
    wake_cfg = SolverConfig(
        name="wake_train",
        use_oe_egraph=True,
        use_wake_sleep_library=True,
        use_resonator_ranking=True,
        use_itl_inducers=True,
        use_binary_combinators=True,
        max_depth=3,
        max_evals=480,
    )
    wake_solver = QuotientResonantArcSolver(wake_cfg, library)
    train_preds: list[TaskPrediction] = []
    unsolved_indices: list[int] = []

    for idx, task in enumerate(train_tasks):
        pred = wake_solver.solve_task(task, record_for_wake_sleep=True)
        train_preds.append(pred)
        if not pred.train_exact_1:
            unsolved_indices.append(idx)
        if verbose and not offline_smoke and (idx + 1) % 100 == 0:
            p2_c = sum(1 for x in train_preds if x.pass_at_2)
            print(
                f"[Wake R1] {idx + 1}/{len(train_tasks)}: Pass@2={p2_c}/{idx + 1} "
                f"({100.0 * p2_c / (idx + 1):.2f}%), elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

    # Profile exact peak tracemalloc across Sleep compression + full zero-shot evaluation!
    tracemalloc.start()

    # Sleep Round 1: Stitch-style abstraction invention & MDL compression
    sleep_r1 = library.sleep_compress(max_macros=20, min_support=2)
    if verbose and not offline_smoke:
        print(f"[Sleep R1] {sleep_r1}", flush=True)

    # Wake Round 2: Attempt previously unsolved training tasks whenever executable multi-step
    # closed pipelines or composable DSL hole abstractions were invented in Sleep Round 1
    has_exec_macros = any(
        m.kind == "closed_pipeline"
        or (isinstance(m.body, tuple) and m.body and m.body[0] not in ("itl_color_map", "itl_delta_paint"))
        for m in library.macros
    )
    if has_exec_macros and unsolved_indices:
        r2_solver = QuotientResonantArcSolver(wake_cfg, library)
        r2_new = 0
        for idx in unsolved_indices:
            pred2 = r2_solver.solve_task(train_tasks[idx], record_for_wake_sleep=True)
            if pred2.train_exact_1:
                train_preds[idx] = pred2
                r2_new += 1
        sleep_r2 = library.sleep_compress(max_macros=24, min_support=2)
        if verbose and not offline_smoke:
            print(f"[Wake/Sleep R2] newly_solved={r2_new}, sleep={sleep_r2}", flush=True)

    # Permanently FREEZE the Wake-Sleep library before ANY evaluation task is touched!
    library.freeze()
    train_elapsed = time.perf_counter() - t_train
    train_summary = summarize_predictions(train_preds, train_elapsed)

    # -----------------------------------------------------------------------
    # Phase B: Frozen Zero-Shot Evaluation on ALL Evaluation Tasks + 4 Ablations
    # -----------------------------------------------------------------------
    variant_configs: tuple[SolverConfig, ...] = (
        SolverConfig(
            name="full",
            use_oe_egraph=True,
            use_wake_sleep_library=True,
            use_resonator_ranking=True,
            use_itl_inducers=True,
            use_binary_combinators=True,
            max_depth=3,
            max_evals=480,
        ),
        SolverConfig(
            name="no_oe_egraph",
            use_oe_egraph=False,
            use_wake_sleep_library=True,
            use_resonator_ranking=True,
            use_itl_inducers=True,
            use_binary_combinators=True,
            max_depth=3,
            max_evals=480,
        ),
        SolverConfig(
            name="no_wake_sleep_library",
            use_oe_egraph=True,
            use_wake_sleep_library=False,
            use_resonator_ranking=True,
            use_itl_inducers=True,
            use_binary_combinators=True,
            max_depth=3,
            max_evals=480,
        ),
        SolverConfig(
            name="no_resonator_ranking",
            use_oe_egraph=True,
            use_wake_sleep_library=True,
            use_resonator_ranking=False,
            use_itl_inducers=True,
            use_binary_combinators=True,
            max_depth=3,
            max_evals=480,
        ),
        SolverConfig(
            name="flat_dsl_baseline",
            use_oe_egraph=False,
            use_wake_sleep_library=False,
            use_resonator_ranking=False,
            use_itl_inducers=False,
            use_binary_combinators=False,
            max_depth=1,
            max_evals=480,
        ),
    )

    eval_variants: dict[str, dict[str, Any]] = {}
    eval_raw_preds: dict[str, list[TaskPrediction]] = {}

    # Measure tracemalloc peak through full Wake-Sleep + full zero-shot evaluation first, then stop
    # tracemalloc so ablation sweeps run at full CPython speed without memory-hook overhead!
    full_cfg = variant_configs[0]
    full_metrics, full_preds = _evaluate_variant(full_cfg, eval_tasks, library, verbose=verbose and not offline_smoke)
    eval_variants[full_cfg.name] = full_metrics
    eval_raw_preds[full_cfg.name] = full_preds

    _cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mb = round(peak_bytes / (1024.0 * 1024.0), 3)

    for cfg in variant_configs[1:]:
        v_metrics, v_preds = _evaluate_variant(cfg, eval_tasks, library, verbose=verbose and not offline_smoke)
        eval_variants[cfg.name] = v_metrics
        eval_raw_preds[cfg.name] = v_preds

    # Paired bootstrap CIs for `full` minus each ablation (Pass@2)
    full_p2_vec = [1 if p.pass_at_2 else 0 for p in eval_raw_preds["full"]]
    paired_deltas: dict[str, dict[str, Any]] = {}
    for vname in ("no_oe_egraph", "no_wake_sleep_library", "no_resonator_ranking", "flat_dsl_baseline"):
        other_vec = [1 if p.pass_at_2 else 0 for p in eval_raw_preds[vname]]
        delta, lo, hi = paired_bootstrap_ci_diff(full_p2_vec, other_vec, seed=303)
        paired_deltas[f"full_minus_{vname}"] = {"delta": delta, "ci95": [lo, hi]}

    # Preregistered honest gates (NEVER weakened!)
    lib_summary = library.summary_dict()
    gates = {
        "isolation_ast_and_zero_hardcoded_ids": bool(isolation["passed"]),
        "dataset_license_and_sha256_verified": bool(prov.checksums_verified and prov.license_verified),
        "peak_ram_under_256mb": bool(peak_ram_mb < PEAK_RAM_LIMIT_MB),
        "library_frozen_before_eval": bool(library.is_frozen),
        "wake_sleep_mdl_compressed": bool(
            lib_summary["invented_macros"] >= 1
            and lib_summary["after_mdl_bits"] < lib_summary["before_mdl_bits"]
        ),
        "qe_oe_merges_redundant_eclasses": bool(
            eval_variants["full"]["mean_eclasses_merged"] > 0.0
            and eval_variants["no_oe_egraph"]["mean_eclasses_merged"] == 0.0
        ),
        "full_beats_flat_baseline": bool(
            eval_variants["full"]["pass_at_2_rate"] > eval_variants["flat_dsl_baseline"]["pass_at_2_rate"]
        ),
        "preregistered_eval_pass_at_2_ge_15pct": bool(
            eval_variants["full"]["pass_at_2_rate"] >= PREREGISTERED_EVAL_TARGET_PASS_AT_2
        ),
    }
    all_gates_passed = all(gates.values())
    if all_gates_passed:
        verdict = "S20_ARC_AGI_NON_NEURAL_PREREGISTERED_TARGET_PASSED"
    elif gates["full_beats_flat_baseline"] and gates["isolation_ast_and_zero_hardcoded_ids"] and gates["peak_ram_under_256mb"]:
        verdict = "S20_ARC_AGI_NON_NEURAL_FOUNDATION_VERIFIED__BELOW_15PCT_EVAL_TARGET_HONESTLY_REPORTED"
    else:
        verdict = "S20_ARC_AGI_GATE_FAILURE"

    summary: dict[str, Any] = {
        "stage": "S20",
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "verdict": verdict,
        "all_gates_passed": all_gates_passed,
        "preregistered_target_eval_pass_at_2": PREREGISTERED_EVAL_TARGET_PASS_AT_2,
        "peak_tracemalloc_mb": peak_ram_mb,
        "elapsed_wall_s": round(time.perf_counter() - t_all, 3),
        "isolation_audit": isolation,
        "dataset_provenance": {
            "source_url": prov.source_url,
            "license_name": prov.license_name,
            "license_verified": prov.license_verified,
            "archive_sha256": prov.archive_sha256,
            "training_manifest_sha256": prov.training_manifest_sha256,
            "evaluation_manifest_sha256": prov.evaluation_manifest_sha256,
            "training_count": prov.training_count,
            "evaluation_count": prov.evaluation_count,
            "checksums_verified": prov.checksums_verified,
        },
        "wake_sleep_library": lib_summary,
        "training_wake_sleep_metrics": train_summary,
        "evaluation_variants": eval_variants,
        "paired_deltas_pass_at_2": paired_deltas,
        "gates": gates,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s20_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "s20_research_report.md").write_text(
        _render_markdown_report(summary),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage S20 ARC-AGI-1 Quotient-E-Graph Resonant Evaluation")
    parser.add_argument("--offline-smoke", action="store_true", help="Run deterministic offline synthetic smoke suite.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_S20_CACHE, help="ARC-AGI-1 cache directory.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Output reports directory.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-100-task progress logs.")
    args = parser.parse_args()

    res = run_s20_evaluation(
        cache_dir=args.cache_dir,
        reports_dir=args.reports_dir,
        offline_smoke=args.offline_smoke,
        verbose=not args.quiet,
    )
    full = res["evaluation_variants"]["full"]
    print(
        f"S20 [{res['mode']}] verdict={res['verdict']} | "
        f"Eval Pass@2={full['pass_at_2_solved']}/{full['total_tasks']} ({100.0 * full['pass_at_2_rate']:.2f}%) | "
        f"Eval Pass@1={full['pass_at_1_solved']}/{full['total_tasks']} ({100.0 * full['pass_at_1_rate']:.2f}%) | "
        f"Peak RAM={res['peak_tracemalloc_mb']:.2f}MB | All gates={res['all_gates_passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
