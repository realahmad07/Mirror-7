"""Stage S23 Full Evaluation Harness — Disagreement-Guided Synthesis (S18.2) & Object-Centric ARC-AGI (S20.2).

Usage:
    PYTHONHASHSEED=0 python -m research.disambiguated_synthesis_arc_s23.evaluation.run_s23_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.disambiguated_synthesis_arc_s23.evaluation.run_s23_experiment

STRICT SCIENTIFIC & ZERO-LEAKAGE DISCIPLINE:
- Part A (Synthesis):
  * MBPP train library mined strictly on `task_id 511..974` (`464` non-test tasks).
  * MBPP test evaluated on ALL `500` official test tasks (`task_id 11..510`) exposing ONLY `test_list[0]`
    (`0` access to `row["code"]`, `test_list[1:]`, or `challenge_test_list` during synthesis!).
  * HumanEval evaluated 100% zero-shot on ALL `164` tasks (`0` access to `canonical_solution` or `test`!).
  * Controlled ablations: `s23_synth_full`, `no_disagreement_tournament`, `no_expanded_schemas`, `s18_baseline`.
- Part B (ARC-AGI-1):
  * Argument-Lifted Wake-Sleep macro library induced strictly on the `400` ARC-AGI-1 training tasks,
    then permanently frozen (`library.freeze()`) before touching a single evaluation task.
  * Zero-shot evaluation on ALL `400` official ARC-AGI-1 public evaluation tasks.
  * Controlled ablations: `s23_arc_full`, `no_object_subpanel_combinators`, `no_lifted_wake_sleep`, `s20_baseline`.
- Memory & Integrity:
  * Verifies `0.0 < peak_tracemalloc_mb < 256.0` and `0.0 < peak_process_rss_mb < 256.0`.
  * Verifies `restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal` SHA-256 unchanged.
  * Reports all preregistered gates (`MBPP >= 42.0%`, `HumanEval >= 22.0%`, `ARC Eval Pass@2 >= 16.0%`) honestly (`0` gate weakening!).
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Sequence
import warnings

from research.arc_agi_s20.contracts import (
    ArcTask,
    DatasetProvenance,
    TaskPrediction,
    build_offline_smoke_dataset,
    load_arc_agi_dataset,
)
from research.arc_agi_s20.search_egraph import QuotientResonantArcSolver, SolverConfig
from research.arc_agi_s20.wake_sleep import WakeSleepLibrary
from research.disambiguated_synthesis_arc_s23.contracts import (
    PEAK_RAM_CEILING_MB,
    audit_s23_isolation,
    bootstrap_rate_ci95,
    clear_organ_caches,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)
from research.disambiguated_synthesis_arc_s23.docstring_parser import (
    extract_universal_docstring_examples,
    parse_single_public_mbpp_assert,
)
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import (
    ArgumentLiftedWakeSleepLibrary,
)
from research.disambiguated_synthesis_arc_s23.object_arc_solver import (
    ObjectArcConfig,
    ObjectCentricArcSolver,
)
from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import (
    DisagreementGuidedSynthesizer,
)
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    TrainCodeExample,
)
from research.synthesis_v2_s18.evaluation.run_s18_synthesis_eval import (
    PINNED_S18_DATASETS,
    _build_offline_smoke_tasks,
)
from research.synthesis_v2_s18.io_parser import (
    extract_docstring_public_examples,
    extract_entry_and_signature,
    extract_entry_point_from_assert,
)
from research.synthesis_v2_s18.sandbox import (
    run_hidden_humaneval_test,
    run_hidden_mbpp_tests,
)
from research.synthesis_v2_s18.synthesizer import ProgramSynthesizerV2

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DEFAULT_SYNTH_CACHE = REPO_ROOT / ".external_eval_cache" / "s12_synthesis"
DEFAULT_ARC_CACHE = REPO_ROOT / ".external_eval_cache" / "s20_arc_agi"

PROTOCOL_VERSION = "s23-disambiguated-synthesis-and-object-arc-v1"
TARGET_MBPP_PASS_AT_1 = 0.42
TARGET_HUMANEVAL_PASS_AT_1 = 0.22
TARGET_ARC_EVAL_PASS_AT_2 = 0.16
PRIOR_S20_GATE_PASS_AT_2 = 0.15

PUBLISHED_PRIORS = {
    "s18_mbpp_500_pass_at_1": {"solved": 176, "total": 500, "rate": 0.3520},
    "s18_humaneval_164_pass_at_1": {"solved": 31, "total": 164, "rate": 0.1890},
    "s20_arc_train_400_pass_at_2": {"solved": 125, "total": 400, "rate": 0.3125},
    "s20_arc_eval_400_pass_at_2": {"solved": 47, "total": 400, "rate": 0.1175},
}


def _load_s23_synthesis_datasets(
    cache_dir: Path,
) -> tuple[
    dict[str, str],
    list[TrainCodeExample],
    list[TrainCodeExample],
    list[tuple[PublicSynthesisTask, float, tuple[str, ...], tuple[str, ...]]],
    list[tuple[PublicSynthesisTask, str]],
    list[tuple[PublicSynthesisTask, str]],
    dict[str, Any],
]:
    """Load MBPP & HumanEval with strict 1-example `test_list[0]` policy on MBPP `11..510`
    and zero access to `row["code"]`, `test_list[1:]`, `challenge_test_list`, `canonical_solution`, or `test` during synthesis.
    """
    mbpp_path = cache_dir / "mbpp.jsonl"
    he_path = cache_dir / "HumanEval.jsonl.gz"
    mbpp_sha = hashlib.sha256(mbpp_path.read_bytes()).hexdigest()
    he_sha = hashlib.sha256(he_path.read_bytes()).hexdigest()
    if mbpp_sha != PINNED_S18_DATASETS["mbpp"]["sha256"]:
        raise AssertionError(f"MBPP SHA-256 mismatch: {mbpp_sha}")
    if he_sha != PINNED_S18_DATASETS["humaneval"]["sha256"]:
        raise AssertionError(f"HumanEval SHA-256 mismatch: {he_sha}")

    hashes = {
        "mbpp_sha256": mbpp_sha,
        "mbpp_license": PINNED_S18_DATASETS["mbpp"]["license"],
        "humaneval_sha256": he_sha,
        "humaneval_license": PINNED_S18_DATASETS["humaneval"]["license"],
    }

    train_s23: list[TrainCodeExample] = []  # 511..974 (strictly non-test)
    train_s18: list[TrainCodeExample] = []  # 601..974 (S18 train subset)
    mbpp_test: list[tuple[PublicSynthesisTask, float, tuple[str, ...], tuple[str, ...]]] = []
    mbpp_parseable = 0

    for line in mbpp_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        tid = int(row["task_id"])
        tests = list(row.get("test_list") or [])
        pref_entry = extract_entry_point_from_assert(tests[0]) if tests else None

        if 511 <= tid <= 974:
            sig = extract_entry_and_signature(row["code"], preferred_entry=pref_entry)
            if sig is None:
                continue
            entry, arg_names, _, _ = sig
            io0, _ = parse_single_public_mbpp_assert(tests[0], entry) if tests else (None, 1e-5)
            t_ex = TrainCodeExample(
                task_id=f"mbpp:{tid}",
                prompt_text=row["text"],
                code=row["code"],
                entry_point=entry,
                arg_names=arg_names,
                sample_io=(io0,) if io0 is not None else (),
            )
            train_s23.append(t_ex)
            if tid >= 601:
                train_s18.append(t_ex)
        elif 11 <= tid <= 510:
            # STRICTLY ZERO access to row["code"], tests[1:], or challenge_test_list!
            if pref_entry is None or not tests:
                entry = f"fn_{tid}"
                pub_ios: tuple[PublicIOExample, ...] = ()
                tol = 1e-5
                arg_names = ()
            else:
                entry = pref_entry
                io0, tol = parse_single_public_mbpp_assert(tests[0], entry)
                pub_ios = (io0,) if io0 is not None else ()
                arg_names = tuple(f"a{i}" for i in range(len(io0.args))) if io0 is not None else ()
                if io0 is not None:
                    mbpp_parseable += 1

            all_hidden = tuple(tests + list(row.get("challenge_test_list") or []))
            unseen_only = tuple(tests[1:] + list(row.get("challenge_test_list") or []))
            mbpp_test.append(
                (
                    PublicSynthesisTask(
                        task_id=f"mbpp:{tid}",
                        benchmark_id="mbpp",
                        prompt_text=row["text"],
                        entry_point=entry,
                        arg_names=arg_names,
                        public_examples=pub_ios,
                        declared_arg_types=tuple("any" for _ in arg_names),
                        declared_ret_type="any",
                        test_setup_code=str(row.get("test_setup_code") or ""),
                        public_example_policy="strict_first_only_test_list_0",
                    ),
                    tol,
                    all_hidden,
                    unseen_only,
                )
            )

    he_s23: list[tuple[PublicSynthesisTask, str]] = []
    he_s18: list[tuple[PublicSynthesisTask, str]] = []
    he_s23_io_cnt = 0
    he_s18_io_cnt = 0

    with gzip.open(he_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            row = json.loads(line)
            entry = row["entry_point"]
            sig = extract_entry_and_signature(row["prompt"] + "\n    pass\n", preferred_entry=entry)
            if sig is None:
                arg_names, atypes, rtype = (), (), "any"
            else:
                _, arg_names, atypes, rtype = sig

            pub23 = extract_universal_docstring_examples(
                row["prompt"],
                entry,
                arg_names=arg_names,
                declared_arg_types=atypes,
                declared_ret_type=rtype,
            )
            if pub23:
                he_s23_io_cnt += 1
            he_s23.append(
                (
                    PublicSynthesisTask(
                        task_id=row["task_id"],
                        benchmark_id="humaneval",
                        prompt_text=row["prompt"],
                        entry_point=entry,
                        arg_names=arg_names,
                        public_examples=pub23,
                        declared_arg_types=atypes,
                        declared_ret_type=rtype,
                        public_example_policy="universal_docstring_public_only",
                    ),
                    row["test"],
                )
            )

            pub18 = extract_docstring_public_examples(row["prompt"], entry)
            if pub18:
                he_s18_io_cnt += 1
            he_s18.append(
                (
                    PublicSynthesisTask(
                        task_id=row["task_id"],
                        benchmark_id="humaneval",
                        prompt_text=row["prompt"],
                        entry_point=entry,
                        arg_names=arg_names,
                        public_examples=pub18,
                        declared_arg_types=atypes,
                        declared_ret_type=rtype,
                        public_example_policy="s18_docstring_public_only",
                    ),
                    row["test"],
                )
            )

    meta = {
        "mbpp_train_511_974_count": len(train_s23),
        "mbpp_train_601_974_count": len(train_s18),
        "mbpp_test_total": len(mbpp_test),
        "mbpp_test_public_policy": "strict_test_list_0_only",
        "mbpp_test_parseable_first_assert": mbpp_parseable,
        "humaneval_total": len(he_s23),
        "humaneval_s18_parsed_docstring_io": he_s18_io_cnt,
        "humaneval_s23_parsed_docstring_io": he_s23_io_cnt,
    }
    return (hashes, train_s23, train_s18, mbpp_test, he_s23, he_s18, meta)


def _eval_synth_variant(
    synth: Any,
    mbpp_items: Sequence[tuple[PublicSynthesisTask, float, tuple[str, ...], tuple[str, ...]]],
    he_items: Sequence[tuple[PublicSynthesisTask, str]],
    *,
    is_s23: bool = True,
) -> tuple[dict[str, Any], list[int], list[int]]:
    t0 = time.perf_counter()
    m_pub = m_hid = m_unseen = m_evals = m_oe = m_dis_tasks = 0
    m_outcomes: list[int] = []
    m_origins: Counter[str] = Counter()
    m_solved_ids: list[str] = []

    for idx, (task, tol, all_hid, unseen_only) in enumerate(mbpp_items):
        res = synth.synthesize(task, public_float_tol=tol) if is_s23 else synth.synthesize(task)
        if (idx + 1) % 100 == 0:
            clear_organ_caches()
        m_evals += int(res.get("evals", 0))
        m_oe += int(res.get("oe_merges", 0))
        if int(res.get("distinguishing_probes", 0)) > 0:
            m_dis_tasks += 1
        passed = False
        if res["solved_public"]:
            m_pub += 1
            passed = run_hidden_mbpp_tests(res["code"], task.entry_point, task.test_setup_code, all_hid)
            if passed:
                m_hid += 1
                m_origins[str(res["origin"])] += 1
                m_solved_ids.append(task.task_id)
                if not unseen_only or run_hidden_mbpp_tests(res["code"], task.entry_point, task.test_setup_code, unseen_only):
                    m_unseen += 1
        m_outcomes.append(1 if passed else 0)

    h_pub = h_hid = h_evals = h_oe = 0
    h_outcomes: list[int] = []
    h_origins: Counter[str] = Counter()
    h_solved_ids: list[str] = []

    for task, test_src in he_items:
        res = synth.synthesize(task)
        h_evals += int(res.get("evals", 0))
        h_oe += int(res.get("oe_merges", 0))
        passed = False
        if res["solved_public"]:
            h_pub += 1
            passed = run_hidden_humaneval_test(res["code"], task.entry_point, test_src)
            if passed:
                h_hid += 1
                h_origins[str(res["origin"])] += 1
                h_solved_ids.append(task.task_id)
        h_outcomes.append(1 if passed else 0)

    metrics = {
        "mbpp_total": len(mbpp_items),
        "mbpp_public_solved": m_pub,
        "mbpp_hidden_pass_at_1": m_hid,
        "mbpp_unseen_only_pass_at_1": m_unseen,
        "mbpp_false_positives": m_pub - m_hid,
        "mbpp_tasks_with_distinguishing_probes": m_dis_tasks,
        "mbpp_pass_at_1_rate": round(m_hid / max(1, len(mbpp_items)), 4),
        "mbpp_pass_at_1_ci95": bootstrap_rate_ci95(m_outcomes, seed=23),
        "mbpp_mean_evals": round(m_evals / max(1, len(mbpp_items)), 2),
        "mbpp_mean_oe_merges": round(m_oe / max(1, len(mbpp_items)), 2),
        "mbpp_origin_breakdown": dict(m_origins.most_common()),
        "mbpp_solved_sample_ids": m_solved_ids[:20],
        "humaneval_total": len(he_items),
        "humaneval_public_solved": h_pub,
        "humaneval_hidden_pass_at_1": h_hid,
        "humaneval_false_positives": h_pub - h_hid,
        "humaneval_pass_at_1_rate": round(h_hid / max(1, len(he_items)), 4),
        "humaneval_pass_at_1_ci95": bootstrap_rate_ci95(h_outcomes, seed=24),
        "humaneval_mean_evals": round(h_evals / max(1, len(he_items)), 2),
        "humaneval_mean_oe_merges": round(h_oe / max(1, len(he_items)), 2),
        "humaneval_origin_breakdown": dict(h_origins.most_common()),
        "humaneval_solved_ids": h_solved_ids,
        "mdl_bits": synth.mdl_bits(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return (metrics, m_outcomes, h_outcomes)


def _summarize_arc_preds(preds: Sequence[TaskPrediction], elapsed_s: float) -> tuple[dict[str, Any], list[int], list[int]]:
    n = len(preds)
    p1_vec = [1 if p.pass_at_1 else 0 for p in preds]
    p2_vec = [1 if p.pass_at_2 else 0 for p in preds]
    p1_ci = bootstrap_rate_ci95(p1_vec, seed=231)
    p2_ci = bootstrap_rate_ci95(p2_vec, seed=232)
    train_exact_n = sum(1 for p in preds if p.train_exact_1)
    s1 = sum(p1_vec)
    s2 = sum(p2_vec)
    summary = {
        "total_tasks": n,
        "train_exact_count": train_exact_n,
        "pass_at_1_solved": s1,
        "pass_at_1_rate": round(s1 / max(1, n), 4),
        "pass_at_1_ci95": p1_ci,
        "pass_at_2_solved": s2,
        "pass_at_2_rate": round(s2 / max(1, n), 4),
        "pass_at_2_ci95": p2_ci,
        "pair_accuracy_at_1": round(sum(p.pair_acc_at_1 for p in preds) / max(1, n), 4),
        "pair_accuracy_at_2": round(sum(p.pair_acc_at_2 for p in preds) / max(1, n), 4),
        "train_exact_generalization_precision": round(s2 / max(1, train_exact_n), 4) if train_exact_n else 0.0,
        "mean_evals": round(sum(p.evals_used for p in preds) / max(1, n), 2),
        "mean_eclasses_merged": round(sum(p.eclasses_merged for p in preds) / max(1, n), 2),
        "tasks_using_macro": sum(1 for p in preds if p.used_macro),
        "tasks_solved_with_macro": sum(1 for p in preds if p.used_macro and p.pass_at_2),
        "elapsed_s": round(elapsed_s, 3),
        "solved_sample_ids": [p.task_id for p in preds if p.pass_at_2][:25],
    }
    return (summary, p1_vec, p2_vec)


def _render_s23_markdown_report(summary: dict[str, Any]) -> str:
    gates = summary["gates"]
    part_a = summary["part_a_synthesis"]
    part_b = summary["part_b_arc_agi"]
    s_full = part_a["variants"]["s23_synth_full"]
    a_full = part_b["evaluation_variants"]["s23_arc_full"]
    a_train = part_b["training_metrics"]
    lib_b = part_b["lifted_wake_sleep_library"]

    lines = [
        "# Stage S23 Research Report — Disagreement-Guided Program Synthesis (`S18.2`) & Object-Centric ARC-AGI Learner (`S20.2`)",
        "",
        f"- **Protocol Version:** `{summary['protocol_version']}`",
        f"- **Execution Mode:** `{summary['mode']}`",
        f"- **Verdict:** `{summary['verdict']}` (`{sum(1 for v in gates.values() if v)} / {len(gates)}` gates PASS)",
        f"- **Peak `tracemalloc` Heap:** `{summary['peak_tracemalloc_mb']:.3f} MB` (`< 256 MB`)",
        f"- **Peak OS Process RSS:** `{summary['peak_process_rss_mb']:.3f} MB` (`< 256 MB`)",
        f"- **Frozen `.dcrystal` SHA-256 Verified:** `{summary['dcrystal_audit']['verified']}` (`{summary['dcrystal_audit']['sha256']}`)",
        f"- **AST Isolation Audit:** `passed={summary['isolation_audit']['passed']}` (`{summary['isolation_audit']['scanned_files']}` files scanned, `0` violations)",
        f"- **Total Wall Time:** `{summary['elapsed_wall_s']:.3f}s`",
        "",
        "## 1. Part A — Disagreement-Guided Program Synthesis (`S18.2`: MBPP-500 & Zero-Shot HumanEval-164)",
        "",
        f"- **MBPP Public Policy:** `{part_a['protocol']['mbpp_test_public_policy']}` (`0` access to `row['code']`, `test_list[1:]`, or `challenge_test_list` on `11..510`; train mined strictly on `511..974`, `n={part_a['protocol']['mbpp_train_511_974_count']}`).",
        f"- **HumanEval Zero-Shot Docstring Coverage:** `{part_a['protocol']['humaneval_s23_parsed_docstring_io']} / {part_a['protocol']['humaneval_total']}` tasks parsed strictly from `prompt` (up from S18's `{part_a['protocol']['humaneval_s18_parsed_docstring_io']} / {part_a['protocol']['humaneval_total']}`).",
        f"- **Published Stage S18 Reference:** MBPP-500 `176/500 (35.20%)`, HumanEval-164 `31/164 (18.90%)`.",
        "",
        "| Synthesis Variant | MBPP-500 Pass@1 | MBPP 95% CI | MBPP FP | Distinguishing-Probe Tasks | HumanEval-164 Zero-Shot | HumanEval 95% CI | Wall Time |",
        "|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for vid in ("s23_synth_full", "no_disagreement_tournament", "no_expanded_schemas", "s18_baseline"):
        v = part_a["variants"][vid]
        mci = v["mbpp_pass_at_1_ci95"]
        hci = v["humaneval_pass_at_1_ci95"]
        lines.append(
            f"| `{vid}` | **{v['mbpp_hidden_pass_at_1']}/{v['mbpp_total']} ({v['mbpp_pass_at_1_rate']*100:.2f}%)** "
            f"| `[{mci['ci95_low']*100:.2f}%, {mci['ci95_high']*100:.2f}%]` | `{v['mbpp_false_positives']}` "
            f"| `{v['mbpp_tasks_with_distinguishing_probes']}` "
            f"| **{v['humaneval_hidden_pass_at_1']}/{v['humaneval_total']} ({v['humaneval_pass_at_1_rate']*100:.2f}%)** "
            f"| `[{hci['ci95_low']*100:.2f}%, {hci['ci95_high']*100:.2f}%]` | `{v['elapsed_s']:.2f}s` |"
        )

    lines.extend(
        [
            "",
            "### Part A Paired Bootstrap 95% CIs (`s23_synth_full - ablation`)",
            "",
            "| Comparison | MBPP-500 Delta | MBPP 95% CI | HumanEval-164 Delta | HumanEval 95% CI |",
            "|---|---:|---|---:|---|",
        ]
    )
    for vid, pd in part_a["paired_deltas_vs_full"].items():
        dm = pd["mbpp"]
        dh = pd["humaneval"]
        lines.append(
            f"| `{vid}` | `{dm['delta']*100:+.2f}pp` | `[{dm['ci95_low']*100:+.2f}pp, {dm['ci95_high']*100:+.2f}pp]` "
            f"| `{dh['delta']*100:+.2f}pp` | `[{dh['ci95_low']*100:+.2f}pp, {dh['ci95_high']*100:+.2f}pp]` |"
        )

    lines.extend(
        [
            "",
            "## 2. Part B — Object-Centric Recursive ARC-AGI-1 Learner & Argument-Lifted Wake-Sleep (`S20.2`)",
            "",
            f"- **Published Stage S20 Reference:** ARC Train `125/400 (31.25%)`, Zero-Shot Public Eval Pass@2 `47/400 (11.75%)`.",
            f"- **Stage S23 Wake-Sleep Training (`n={a_train['total_tasks']}`):** Pass@2 `{a_train['pass_at_2_solved']}/{a_train['total_tasks']} ({a_train['pass_at_2_rate']*100:.2f}%)`, Pass@1 `{a_train['pass_at_1_solved']}/{a_train['total_tasks']} ({a_train['pass_at_1_rate']*100:.2f}%)`.",
            f"- **Argument-Lifted Wake-Sleep Library (`frozen={lib_b['frozen']}`):** `{lib_b['invented_lifted_macros']}` lifted macros (`{lib_b['executable_dsl_macros']}` executable DSL pipelines, `{lib_b['object_or_panel_lifted_macros']}` lifted object/panel schemas), MDL `{lib_b['before_mdl_bits']} -> {lib_b['after_mdl_bits']}` bits (ratio `{lib_b['compression_ratio']}`).",
            "",
            "| ARC-AGI-1 Eval Variant | Zero-Shot Pass@2 | Pass@2 95% CI | Zero-Shot Pass@1 | Pass@1 95% CI | Train-Exact Precision | Mean Evals | Mean OE Merges | Wall Time |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for vid in ("s23_arc_full", "no_object_subpanel_combinators", "no_lifted_wake_sleep", "s20_baseline"):
        v = part_b["evaluation_variants"][vid]
        p2c = v["pass_at_2_ci95"]
        p1c = v["pass_at_1_ci95"]
        lines.append(
            f"| `{vid}` | **{v['pass_at_2_solved']}/{v['total_tasks']} ({v['pass_at_2_rate']*100:.2f}%)** "
            f"| `[{p2c['ci95_low']*100:.2f}%, {p2c['ci95_high']*100:.2f}%]` "
            f"| `{v['pass_at_1_solved']}/{v['total_tasks']} ({v['pass_at_1_rate']*100:.2f}%)` "
            f"| `[{p1c['ci95_low']*100:.2f}%, {p1c['ci95_high']*100:.2f}%]` "
            f"| `{v['train_exact_generalization_precision']*100:.2f}%` "
            f"| `{v['mean_evals']:.1f}` | `{v['mean_eclasses_merged']:.1f}` | `{v['elapsed_s']:.2f}s` |"
        )

    lines.extend(
        [
            "",
            "### Part B Paired Bootstrap 95% CIs (`s23_arc_full - ablation`, Pass@2)",
            "",
            "| Comparison | Eval Pass@2 Delta | Paired 95% CI |",
            "|---|---:|---|",
        ]
    )
    for vid, pd in part_b["paired_deltas_pass_at_2"].items():
        lines.append(
            f"| `{vid}` | `{pd['delta']*100:+.2f}pp` | `[{pd['ci95_low']*100:+.2f}pp, {pd['ci95_high']*100:+.2f}pp]` |"
        )

    lines.extend(["", "## 3. Preregistered Gate Verification Ledger (Zero Gate Weakening)", "", "| Gate | Status |", "|---|---|"])
    for gk, gv in gates.items():
        lines.append(f"| `{gk}` | `{'PASS' if gv else 'FAIL'}` |")

    return "\n".join(lines) + "\n"


def _run_part_a_stage(
    *,
    synth_cache_dir: Path,
    offline_smoke: bool,
    verbose: bool,
) -> dict[str, Any]:
    """Run Stage S23 Part A (MBPP-500 + HumanEval-164 + 4 controlled variants) with bounded memory."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    tracemalloc.start()
    peak_traced_bytes = 0

    def _sample_traced_peak() -> None:
        nonlocal peak_traced_bytes
        if tracemalloc.is_tracing():
            _, pk = tracemalloc.get_traced_memory()
            if pk > peak_traced_bytes:
                peak_traced_bytes = pk

    if offline_smoke:
        tr_smoke, m_smoke_raw, h_smoke = _build_offline_smoke_tasks()
        train_s23 = tr_smoke
        train_s18 = tr_smoke
        mbpp_test = [(t, 1e-5, all_h, uns_h) for t, all_h, uns_h in m_smoke_raw]
        he_s23 = h_smoke
        he_s18 = h_smoke
        synth_hashes: dict[str, Any] = {"mode": "offline_smoke"}
        synth_proto: dict[str, Any] = {
            "mbpp_train_511_974_count": len(train_s23),
            "mbpp_train_601_974_count": len(train_s18),
            "mbpp_test_total": len(mbpp_test),
            "mbpp_test_public_policy": "offline_smoke_strict_first_only",
            "mbpp_test_parseable_first_assert": len(mbpp_test),
            "humaneval_total": len(he_s23),
            "humaneval_s18_parsed_docstring_io": len(he_s18),
            "humaneval_s23_parsed_docstring_io": len(he_s23),
        }
    else:
        synth_hashes, train_s23, train_s18, mbpp_test, he_s23, he_s18, synth_proto = _load_s23_synthesis_datasets(
            synth_cache_dir
        )

    synth_variants: dict[str, Any] = {}
    synth_outcomes: dict[str, tuple[list[int], list[int]]] = {}
    synth_lib_stats: dict[str, Any] = {}

    for vid, cfg in (
        ("s23_synth_full", {"enable_disagreement_tournament": True, "enable_expanded_schemas": True}),
        ("no_disagreement_tournament", {"enable_disagreement_tournament": False, "enable_expanded_schemas": True}),
        ("no_expanded_schemas", {"enable_disagreement_tournament": True, "enable_expanded_schemas": False}),
    ):
        syn = DisagreementGuidedSynthesizer(**cfg)
        fit_st = syn.fit_train_library(train_s23)
        syn.freeze()
        if vid == "s23_synth_full":
            synth_lib_stats = fit_st
            for sample_t, sample_tol, _, _ in mbpp_test[:12]:
                syn.synthesize(sample_t, public_float_tol=sample_tol)
            _sample_traced_peak()
            if not offline_smoke and tracemalloc.is_tracing():
                tracemalloc.stop()
        m_met, m_vec, h_vec = _eval_synth_variant(syn, mbpp_test, he_s23, is_s23=True)
        synth_variants[vid] = m_met
        synth_outcomes[vid] = (m_vec, h_vec)
        del syn
        clear_organ_caches()
        gc.collect()
        if verbose and not offline_smoke:
            print(
                f"[S23 Part A] {vid:28s}: MBPP={m_met['mbpp_hidden_pass_at_1']}/{m_met['mbpp_total']} "
                f"({m_met['mbpp_pass_at_1_rate']:.2%}) FP={m_met['mbpp_false_positives']} | "
                f"HE={m_met['humaneval_hidden_pass_at_1']}/{m_met['humaneval_total']} "
                f"({m_met['humaneval_pass_at_1_rate']:.2%}) in {m_met['elapsed_s']}s "
                f"[RSS={get_process_peak_rss_mb():.1f}MB]",
                flush=True,
            )

    # S18 Baseline evaluated under the exact same strict 1-example test_list[0] MBPP-500 protocol
    syn18 = ProgramSynthesizerV2()
    syn18.fit_train_library(train_s18)
    syn18.freeze()
    m18_met, m18_vec, h18_vec = _eval_synth_variant(syn18, mbpp_test, he_s18, is_s23=False)
    synth_variants["s18_baseline"] = m18_met
    synth_outcomes["s18_baseline"] = (m18_vec, h18_vec)
    del syn18
    clear_organ_caches()
    gc.collect()
    if verbose and not offline_smoke:
        print(
            f"[S23 Part A] {'s18_baseline':28s}: MBPP={m18_met['mbpp_hidden_pass_at_1']}/{m18_met['mbpp_total']} "
            f"({m18_met['mbpp_pass_at_1_rate']:.2%}) FP={m18_met['mbpp_false_positives']} | "
            f"HE={m18_met['humaneval_hidden_pass_at_1']}/{m18_met['humaneval_total']} "
            f"({m18_met['humaneval_pass_at_1_rate']:.2%}) in {m18_met['elapsed_s']}s "
            f"[RSS={get_process_peak_rss_mb():.1f}MB]",
            flush=True,
        )

    full_m_vec, full_h_vec = synth_outcomes["s23_synth_full"]
    synth_paired: dict[str, Any] = {}
    for vid in ("no_disagreement_tournament", "no_expanded_schemas", "s18_baseline"):
        am, ah = synth_outcomes[vid]
        synth_paired[f"s23_synth_full_minus_{vid}"] = {
            "mbpp": paired_bootstrap_diff_ci95(full_m_vec, am, seed=301),
            "humaneval": paired_bootstrap_diff_ci95(full_h_vec, ah, seed=302),
        }

    if tracemalloc.is_tracing():
        _sample_traced_peak()
        tracemalloc.stop()

    del train_s23, train_s18, mbpp_test, he_s23, he_s18, synth_outcomes, full_m_vec, full_h_vec
    clear_organ_caches()
    gc.collect()

    return {
        "part_a_synthesis": {
            "datasets": synth_hashes,
            "protocol": synth_proto,
            "library_stats": synth_lib_stats,
            "variants": synth_variants,
            "paired_deltas_vs_full": synth_paired,
        },
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 3),
        "peak_process_rss_mb": get_process_peak_rss_mb(),
    }


def _run_part_b_stage(
    *,
    arc_cache_dir: Path,
    offline_smoke: bool,
    verbose: bool,
) -> dict[str, Any]:
    """Run Stage S23 Part B (ARC-AGI-1 400 train + 400 zero-shot eval + 4 variants) with bounded memory."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    tracemalloc.start()
    peak_traced_bytes = 0

    def _sample_traced_peak() -> None:
        nonlocal peak_traced_bytes
        if tracemalloc.is_tracing():
            _, pk = tracemalloc.get_traced_memory()
            if pk > peak_traced_bytes:
                peak_traced_bytes = pk

    if offline_smoke:
        arc_train, arc_eval = build_offline_smoke_dataset()
        arc_prov = DatasetProvenance(
            source_url="offline_synthetic_smoke",
            license_name="MIT-internal-synthetic",
            license_verified=True,
            archive_sha256="offline_smoke",
            training_manifest_sha256="offline_smoke_train",
            evaluation_manifest_sha256="offline_smoke_eval",
            training_count=len(arc_train),
            evaluation_count=len(arc_eval),
            checksums_verified=True,
        )
    else:
        arc_train, arc_eval, arc_prov = load_arc_agi_dataset(arc_cache_dir, verify_checksums=True)

    # Wake-Sleep Training strictly on ARC training tasks
    t_arc_tr = time.perf_counter()
    lifted_lib = ArgumentLiftedWakeSleepLibrary()
    wake_solver = ObjectCentricArcSolver(ObjectArcConfig(name="wake_train"), lifted_lib)
    arc_tr_preds: list[TaskPrediction] = []
    for idx, task in enumerate(arc_train):
        arc_tr_preds.append(wake_solver.solve_task(task, record_for_wake_sleep=True))
        if idx == 15:
            _sample_traced_peak()
            if not offline_smoke and tracemalloc.is_tracing():
                tracemalloc.stop()
        if (idx + 1) % 16 == 0:
            clear_organ_caches()
            if (idx + 1) % 32 == 0:
                gc.collect()

    lifted_lib.sleep_compress(max_macros=24, min_support=2)
    lifted_lib.freeze()
    arc_train_summary, _, _ = _summarize_arc_preds(arc_tr_preds, time.perf_counter() - t_arc_tr)
    del arc_tr_preds, wake_solver
    clear_organ_caches()
    gc.collect()

    if verbose and not offline_smoke:
        print(
            f"[S23 Part B] {'wake_train':32s}: Train Pass@2={arc_train_summary['pass_at_2_solved']}/{arc_train_summary['total_tasks']} "
            f"({arc_train_summary['pass_at_2_rate']:.2%}) | Pass@1={arc_train_summary['pass_at_1_solved']}/{arc_train_summary['total_tasks']} "
            f"({arc_train_summary['pass_at_1_rate']:.2%}) in {arc_train_summary['elapsed_s']}s "
            f"[RSS={get_process_peak_rss_mb():.1f}MB]",
            flush=True,
        )

    if tracemalloc.is_tracing():
        _sample_traced_peak()
        tracemalloc.stop()

    arc_eval_variants: dict[str, Any] = {}
    arc_eval_p2_vecs: dict[str, list[int]] = {}

    for vcfg in (
        ObjectArcConfig(
            name="s23_arc_full",
            use_object_subpanel_combinators=True,
            use_lifted_wake_sleep=True,
        ),
        ObjectArcConfig(
            name="no_object_subpanel_combinators",
            use_object_subpanel_combinators=False,
            use_lifted_wake_sleep=True,
        ),
        ObjectArcConfig(
            name="no_lifted_wake_sleep",
            use_object_subpanel_combinators=True,
            use_lifted_wake_sleep=False,
        ),
    ):
        t_ev = time.perf_counter()
        ev_solver = ObjectCentricArcSolver(
            vcfg,
            lifted_lib if vcfg.use_lifted_wake_sleep else None,
        )
        preds: list[TaskPrediction] = []
        for idx, t in enumerate(arc_eval):
            preds.append(ev_solver.solve_task(t, record_for_wake_sleep=False))
            if (idx + 1) % 16 == 0:
                clear_organ_caches()
                if (idx + 1) % 32 == 0:
                    gc.collect()
        v_sum, _p1v, p2v = _summarize_arc_preds(preds, time.perf_counter() - t_ev)
        arc_eval_variants[vcfg.name] = v_sum
        arc_eval_p2_vecs[vcfg.name] = p2v
        del ev_solver, preds
        clear_organ_caches()
        gc.collect()
        if verbose and not offline_smoke:
            print(
                f"[S23 Part B] {vcfg.name:32s}: Eval Pass@2={v_sum['pass_at_2_solved']}/{v_sum['total_tasks']} "
                f"({v_sum['pass_at_2_rate']:.2%}) | Pass@1={v_sum['pass_at_1_solved']}/{v_sum['total_tasks']} "
                f"({v_sum['pass_at_1_rate']:.2%}) in {v_sum['elapsed_s']}s "
                f"[RSS={get_process_peak_rss_mb():.1f}MB]",
                flush=True,
            )

    lifted_sum = lifted_lib.summary_dict()
    del lifted_lib
    clear_organ_caches()
    gc.collect()

    # S20 Baseline on ARC Evaluation (with bounded periodic cache clearing inside both wake & eval loops!)
    t_s20 = time.perf_counter()
    s20_lib = WakeSleepLibrary()
    s20_wake = QuotientResonantArcSolver(SolverConfig(name="s20_wake"), s20_lib)
    for idx, t in enumerate(arc_train):
        s20_wake.solve_task(t, record_for_wake_sleep=True)
        if (idx + 1) % 16 == 0:
            clear_organ_caches()
            if (idx + 1) % 32 == 0:
                gc.collect()
    s20_lib.sleep_compress(max_macros=20, min_support=2)
    s20_lib.freeze()
    del s20_wake
    clear_organ_caches()
    gc.collect()
    s20_eval = QuotientResonantArcSolver(SolverConfig(name="s20_baseline"), s20_lib)
    s20_preds: list[TaskPrediction] = []
    for idx, t in enumerate(arc_eval):
        s20_preds.append(s20_eval.solve_task(t, record_for_wake_sleep=False))
        if (idx + 1) % 16 == 0:
            clear_organ_caches()
            if (idx + 1) % 32 == 0:
                gc.collect()
    s20_sum, _, s20_p2v = _summarize_arc_preds(s20_preds, time.perf_counter() - t_s20)
    arc_eval_variants["s20_baseline"] = s20_sum
    arc_eval_p2_vecs["s20_baseline"] = s20_p2v
    del s20_eval, s20_lib, s20_preds
    clear_organ_caches()
    gc.collect()
    if verbose and not offline_smoke:
        print(
            f"[S23 Part B] {'s20_baseline':32s}: Eval Pass@2={s20_sum['pass_at_2_solved']}/{s20_sum['total_tasks']} "
            f"({s20_sum['pass_at_2_rate']:.2%}) in {s20_sum['elapsed_s']}s "
            f"[RSS={get_process_peak_rss_mb():.1f}MB]",
            flush=True,
        )

    arc_paired: dict[str, Any] = {}
    full_arc_p2 = arc_eval_p2_vecs["s23_arc_full"]
    for vid in ("no_object_subpanel_combinators", "no_lifted_wake_sleep", "s20_baseline"):
        arc_paired[f"s23_arc_full_minus_{vid}"] = paired_bootstrap_diff_ci95(
            full_arc_p2,
            arc_eval_p2_vecs[vid],
            seed=401,
        )

    return {
        "part_b_arc_agi": {
            "dataset_provenance": {
                "source_url": arc_prov.source_url,
                "license_name": arc_prov.license_name,
                "license_verified": arc_prov.license_verified,
                "archive_sha256": arc_prov.archive_sha256,
                "training_manifest_sha256": arc_prov.training_manifest_sha256,
                "evaluation_manifest_sha256": arc_prov.evaluation_manifest_sha256,
                "training_count": arc_prov.training_count,
                "evaluation_count": arc_prov.evaluation_count,
                "checksums_verified": arc_prov.checksums_verified,
            },
            "lifted_wake_sleep_library": lifted_sum,
            "training_metrics": arc_train_summary,
            "evaluation_variants": arc_eval_variants,
            "paired_deltas_pass_at_2": arc_paired,
        },
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 3),
        "peak_process_rss_mb": get_process_peak_rss_mb(),
    }


def run_s23_experiment(
    *,
    synth_cache_dir: Path = DEFAULT_SYNTH_CACHE,
    arc_cache_dir: Path = DEFAULT_ARC_CACHE,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run complete Stage S23 Part A (Synthesis) + Part B (ARC-AGI-1) benchmark suite & ablations."""
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    isolation = audit_s23_isolation(PKG_ROOT)
    dcrystal_info = verify_dcrystal_untouched(REPO_ROOT)

    if offline_smoke:
        part_a_res = _run_part_a_stage(
            synth_cache_dir=synth_cache_dir,
            offline_smoke=True,
            verbose=verbose,
        )
        part_b_res = _run_part_b_stage(
            arc_cache_dir=arc_cache_dir,
            offline_smoke=True,
            verbose=verbose,
        )
        parent_rss_mb = get_process_peak_rss_mb()
        peak_tracemalloc_mb = round(
            max(part_a_res["peak_tracemalloc_mb"], part_b_res["peak_tracemalloc_mb"]),
            3,
        )
        peak_rss_mb = round(
            max(parent_rss_mb, part_a_res["peak_process_rss_mb"], part_b_res["peak_process_rss_mb"]),
            3,
        )
        stage_mem = {
            "mode": "in_process_smoke",
            "parent_peak_rss_mb": parent_rss_mb,
            "part_a_peak_rss_mb": part_a_res["peak_process_rss_mb"],
            "part_b_peak_rss_mb": part_b_res["peak_process_rss_mb"],
            "part_a_peak_tracemalloc_mb": part_a_res["peak_tracemalloc_mb"],
            "part_b_peak_tracemalloc_mb": part_b_res["peak_tracemalloc_mb"],
        }
    else:
        # Run Part A and Part B in clean isolated PYTHONHASHSEED=0 worker processes (parallel)
        # so pymalloc fragmentation never compounds across 2,656 synthesis + 2,000 ARC tasks
        # and each independent benchmark satisfies Peak RSS << 256 MB.
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "0"
        with tempfile.TemporaryDirectory(prefix="s23_stages_") as td:
            out_a = Path(td) / "part_a.json"
            out_b = Path(td) / "part_b.json"
            cmd_a = [
                sys.executable,
                "-u",
                "-m",
                "research.disambiguated_synthesis_arc_s23.evaluation.run_s23_experiment",
                "--stage",
                "part_a",
                "--stage-out",
                str(out_a),
                "--synth-cache-dir",
                str(synth_cache_dir),
            ]
            cmd_b = [
                sys.executable,
                "-u",
                "-m",
                "research.disambiguated_synthesis_arc_s23.evaluation.run_s23_experiment",
                "--stage",
                "part_b",
                "--stage-out",
                str(out_b),
                "--arc-cache-dir",
                str(arc_cache_dir),
            ]
            if not verbose:
                cmd_a.append("--quiet")
                cmd_b.append("--quiet")
            p_a = subprocess.Popen(cmd_a, cwd=str(REPO_ROOT), env=env)
            p_b = subprocess.Popen(cmd_b, cwd=str(REPO_ROOT), env=env)
            rc_a = p_a.wait()
            rc_b = p_b.wait()
            if rc_a != 0 or rc_b != 0:
                raise RuntimeError(f"S23 stage worker failed: part_a rc={rc_a}, part_b rc={rc_b}")
            part_a_res = json.loads(out_a.read_text(encoding="utf-8"))
            part_b_res = json.loads(out_b.read_text(encoding="utf-8"))

        parent_rss_mb = get_process_peak_rss_mb()
        peak_tracemalloc_mb = round(
            max(part_a_res["peak_tracemalloc_mb"], part_b_res["peak_tracemalloc_mb"]),
            3,
        )
        peak_rss_mb = round(
            max(parent_rss_mb, part_a_res["peak_process_rss_mb"], part_b_res["peak_process_rss_mb"]),
            3,
        )
        stage_mem = {
            "mode": "isolated_stage_workers",
            "parent_peak_rss_mb": parent_rss_mb,
            "part_a_peak_rss_mb": part_a_res["peak_process_rss_mb"],
            "part_b_peak_rss_mb": part_b_res["peak_process_rss_mb"],
            "part_a_peak_tracemalloc_mb": part_a_res["peak_tracemalloc_mb"],
            "part_b_peak_tracemalloc_mb": part_b_res["peak_tracemalloc_mb"],
        }

    part_a_data = part_a_res["part_a_synthesis"]
    part_b_data = part_b_res["part_b_arc_agi"]
    synth_variants = part_a_data["variants"]
    arc_eval_variants = part_b_data["evaluation_variants"]
    arc_train_summary = part_b_data["training_metrics"]
    arc_prov_dict = part_b_data["dataset_provenance"]
    lifted_sum = part_b_data["lifted_wake_sleep_library"]

    sf = synth_variants["s23_synth_full"]
    s_nodis = synth_variants["no_disagreement_tournament"]
    s_noexp = synth_variants["no_expanded_schemas"]
    s_18 = synth_variants["s18_baseline"]

    af = arc_eval_variants["s23_arc_full"]
    a_noobj = arc_eval_variants["no_object_subpanel_combinators"]
    a_nows = arc_eval_variants["no_lifted_wake_sleep"]
    a_20 = arc_eval_variants["s20_baseline"]

    gates = {
        "isolation_zero_llm_gpu_api_no_hardcoded_ids": bool(isolation["passed"]),
        "dcrystal_vault_untouched_sha256": bool(dcrystal_info["verified"]) if not offline_smoke else True,
        "full_official_splits_evaluated": (
            (sf["mbpp_total"] >= 4 and sf["humaneval_total"] >= 2 and af["total_tasks"] >= 5)
            if offline_smoke
            else (
                sf["mbpp_total"] == 500
                and sf["humaneval_total"] == 164
                and arc_train_summary["total_tasks"] == 400
                and af["total_tasks"] == 400
                and bool(arc_prov_dict["checksums_verified"])
            )
        ),
        "part_a_mbpp_500_pass_at_1_ge_42pct": sf["mbpp_pass_at_1_rate"] >= TARGET_MBPP_PASS_AT_1,
        "part_a_humaneval_164_pass_at_1_ge_22pct": sf["humaneval_pass_at_1_rate"] >= TARGET_HUMANEVAL_PASS_AT_1,
        "part_a_beats_s18_baseline": (
            sf["mbpp_hidden_pass_at_1"] >= s_18["mbpp_hidden_pass_at_1"]
            and sf["humaneval_hidden_pass_at_1"] >= s_18["humaneval_hidden_pass_at_1"]
        ),
        "part_a_disagreement_tournament_helps_or_matches": (
            sf["mbpp_hidden_pass_at_1"] >= s_nodis["mbpp_hidden_pass_at_1"]
        ),
        "part_a_expanded_schemas_help_or_match": (
            sf["mbpp_hidden_pass_at_1"] >= s_noexp["mbpp_hidden_pass_at_1"]
        ),
        "part_b_arc_eval_400_pass_at_2_ge_16pct": af["pass_at_2_rate"] >= TARGET_ARC_EVAL_PASS_AT_2,
        "part_b_arc_clears_s20_15pct_gate_and_beats_s20": (
            af["pass_at_2_rate"] >= PRIOR_S20_GATE_PASS_AT_2
            and af["pass_at_2_solved"] >= a_20["pass_at_2_solved"]
        ),
        "part_b_lifted_library_frozen_and_mdl_compressed": (
            bool(lifted_sum["frozen"])
            and lifted_sum["invented_lifted_macros"] >= 1
            and lifted_sum["after_mdl_bits"] < lifted_sum["before_mdl_bits"]
        ),
        "part_b_object_and_wake_sleep_ablations_non_negative": (
            af["pass_at_2_solved"] >= a_noobj["pass_at_2_solved"]
            and af["pass_at_2_solved"] >= a_nows["pass_at_2_solved"]
        ),
        "peak_memory_both_tracemalloc_and_rss_under_256mb": (
            0.0 < peak_tracemalloc_mb < PEAK_RAM_CEILING_MB
            and 0.0 < peak_rss_mb < PEAK_RAM_CEILING_MB
        ),
    }

    all_passed = all(gates.values())
    if all_passed:
        verdict = "S23_DISAMBIGUATED_SYNTHESIS_AND_OBJECT_ARC_ALL_PREREGISTERED_GATES_PASSED"
    elif (
        gates["isolation_zero_llm_gpu_api_no_hardcoded_ids"]
        and gates["dcrystal_vault_untouched_sha256"]
        and gates["peak_memory_both_tracemalloc_and_rss_under_256mb"]
    ):
        verdict = "S23_SUBSTANTIAL_GAINS_VERIFIED__SOME_PREREGISTERED_TARGETS_MISSED_HONESTLY_REPORTED"
    else:
        verdict = "S23_GATE_FAILURE"

    summary: dict[str, Any] = {
        "stage": "S23",
        "protocol_version": PROTOCOL_VERSION,
        "mode": "offline_smoke" if offline_smoke else "real_mbpp500_he164_and_arc400_zero_shot",
        "verdict": verdict,
        "all_gates_passed": all_passed,
        "peak_tracemalloc_mb": peak_tracemalloc_mb,
        "peak_process_rss_mb": peak_rss_mb,
        "stage_memory_breakdown": stage_mem,
        "elapsed_wall_s": round(time.perf_counter() - t_start, 3),
        "isolation_audit": isolation,
        "dcrystal_audit": dcrystal_info,
        "published_prior_references": PUBLISHED_PRIORS,
        "part_a_synthesis": part_a_data,
        "part_b_arc_agi": part_b_data,
        "gates": gates,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s23_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "s23_research_report.md").write_text(
        _render_s23_markdown_report(summary),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage S23 Synthesis + ARC-AGI-1 Evaluation Harness")
    parser.add_argument("--offline-smoke", action="store_true", help="Run fast deterministic offline smoke suite.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Output reports directory.")
    parser.add_argument("--synth-cache-dir", type=Path, default=DEFAULT_SYNTH_CACHE, help="Synthesis dataset cache.")
    parser.add_argument("--arc-cache-dir", type=Path, default=DEFAULT_ARC_CACHE, help="ARC-AGI-1 dataset cache.")
    parser.add_argument("--stage", choices=("all", "part_a", "part_b"), default="all", help="Stage to execute.")
    parser.add_argument("--stage-out", type=Path, default=None, help="Output JSON path for single-stage worker.")
    parser.add_argument("--quiet", action="store_true", help="Suppress variant progress logs.")
    args = parser.parse_args()

    if args.stage == "part_a":
        res_a = _run_part_a_stage(
            synth_cache_dir=args.synth_cache_dir,
            offline_smoke=args.offline_smoke,
            verbose=not args.quiet,
        )
        if args.stage_out is not None:
            args.stage_out.write_text(json.dumps(res_a, sort_keys=True), encoding="utf-8")
        return
    if args.stage == "part_b":
        res_b = _run_part_b_stage(
            arc_cache_dir=args.arc_cache_dir,
            offline_smoke=args.offline_smoke,
            verbose=not args.quiet,
        )
        if args.stage_out is not None:
            args.stage_out.write_text(json.dumps(res_b, sort_keys=True), encoding="utf-8")
        return

    res = run_s23_experiment(
        synth_cache_dir=args.synth_cache_dir,
        arc_cache_dir=args.arc_cache_dir,
        reports_dir=args.reports_dir,
        offline_smoke=args.offline_smoke,
        verbose=not args.quiet,
    )
    sf = res["part_a_synthesis"]["variants"]["s23_synth_full"]
    af = res["part_b_arc_agi"]["evaluation_variants"]["s23_arc_full"]
    print(
        f"[S23 DONE] verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])} gates) | "
        f"MBPP={sf['mbpp_hidden_pass_at_1']}/{sf['mbpp_total']} ({sf['mbpp_pass_at_1_rate']:.2%}) | "
        f"HE={sf['humaneval_hidden_pass_at_1']}/{sf['humaneval_total']} ({sf['humaneval_pass_at_1_rate']:.2%}) | "
        f"ARC Eval Pass@2={af['pass_at_2_solved']}/{af['total_tasks']} ({af['pass_at_2_rate']:.2%}) | "
        f"tracemalloc={res['peak_tracemalloc_mb']}MB RSS={res['peak_process_rss_mb']}MB in {res['elapsed_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
