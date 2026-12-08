"""Stage S18 Full Evaluation Harness — Official 500-Task MBPP Test Split & All 164 Zero-Shot HumanEval Tasks.

Usage:
    PYTHONHASHSEED=0 python -m research.synthesis_v2_s18.evaluation.run_s18_synthesis_eval
    PYTHONHASHSEED=0 python -m research.synthesis_v2_s18.evaluation.run_s18_synthesis_eval --offline-smoke

STRICT SCIENTIFIC DISCIPLINE:
- Verifies pinned SHA-256 checksums of cached MBPP (CC-BY-4.0) & HumanEval (MIT) archives.
- Train split: strictly MBPP ``task_id >= 601`` (374 tasks) ONLY.
- Official test splits: ALL 500 MBPP test tasks (``task_id 11..510``) + ALL 164 HumanEval tasks (100% zero-shot).
- Public I/O policy: MBPP exposes ``test_list[0]`` (plus ``test_list[1]`` ONLY when boolean/ambiguous and >= 3 tests exist);
  HumanEval exposes strictly docstring public examples parsed from ``prompt``.
- Hidden grading: ALL MBPP ``test_list + challenge_test_list`` (plus explicit unseen-only check) & official HumanEval ``check(candidate)``.
- Bootstrap 95% CIs (B=2000, seed=18) across full splits + all 5 controlled ablations.
- ZERO gate weakening — preregistered targets (>=40% MBPP-500, >=15% HumanEval-164) reported honestly!
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any, Sequence
import warnings

from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    TrainCodeExample,
    audit_s18_isolation,
)
from research.synthesis_v2_s18.io_parser import (
    extract_docstring_public_examples,
    extract_entry_and_signature,
    extract_entry_point_from_assert,
    parse_assert_to_io,
    select_mbpp_public_examples,
)
from research.synthesis_v2_s18.sandbox import (
    run_hidden_humaneval_test,
    run_hidden_mbpp_tests,
)
from research.synthesis_v2_s18.synthesizer import ProgramSynthesizerV2

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DEFAULT_CACHE_DIR = REPO_ROOT / ".external_eval_cache" / "s12_synthesis"

PINNED_S18_DATASETS = {
    "mbpp": {
        "filename": "mbpp.jsonl",
        "license": "CC-BY-4.0",
        "sha256": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    },
    "humaneval": {
        "filename": "HumanEval.jsonl.gz",
        "license": "MIT",
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    },
}

# Stage S12 historical baselines (from docs/54-stage-s12-open-program-synthesis.md)
PRIOR_S12_BASELINES = {
    "mbpp_120_pass_at_1": 30 / 120,
    "humaneval_164_pass_at_1": 13 / 164,
}


def get_process_peak_rss_mb() -> float:
    """Return true OS-level process peak working set / RSS memory in MiB (zero runtime overhead)."""
    if sys.platform == "win32":
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 3)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / div, 3)
    except Exception:
        return 0.0


def bootstrap_rate_ci95(outcomes: Sequence[int], *, n_boot: int = 2000, seed: int = 18) -> dict[str, float]:
    """Deterministic percentile bootstrap 95% CI for a binary outcome vector."""
    n = len(outcomes)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = sum(outcomes) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += outcomes[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"mean": round(mean, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def paired_bootstrap_diff_ci95(
    full_outcomes: Sequence[int],
    abl_outcomes: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 18,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for ``full - ablation`` pass-rate difference."""
    n = min(len(full_outcomes), len(abl_outcomes))
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [full_outcomes[i] - abl_outcomes[i] for i in range(n)]
    delta = sum(diffs) / n
    rng = random.Random(seed + 101)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_deltas.append(s / n)
    boot_deltas.sort()
    lo = boot_deltas[int(0.025 * n_boot)]
    hi = boot_deltas[int(0.975 * n_boot)]
    return {"delta": round(delta, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def _build_offline_smoke_tasks() -> tuple[
    list[TrainCodeExample],
    list[tuple[PublicSynthesisTask, tuple[str, ...], tuple[str, ...]]],
    list[tuple[PublicSynthesisTask, str]],
]:
    """Fast deterministic synthetic smoke suite for unit tests (ZERO benchmark data)."""
    train = [
        TrainCodeExample(
            "smoke_tr_1",
            "Write a function to compute square of each element in list",
            "def sq_list(xs):\n    return [x * x for x in xs]",
            "sq_list",
            ("xs",),
            (PublicIOExample(([2, 3],), [4, 9]),),
        ),
        TrainCodeExample(
            "smoke_tr_2",
            "Write a function to check if string matches word pattern",
            "import re\ndef match_p1(s):\n    if re.search(r'ab+', s):\n        return 'Found a match!'\n    else:\n        return 'Not matched!'",
            "match_p1",
            ("s",),
            (PublicIOExample(("abb",), "Found a match!"),),
        ),
        TrainCodeExample(
            "smoke_tr_3",
            "Write a function to check if string matches digit pattern",
            "import re\ndef match_p2(s):\n    if re.search(r'\\d+', s):\n        return 'Found a match!'\n    else:\n        return 'Not matched!'",
            "match_p2",
            ("s",),
            (PublicIOExample(("a12",), "Found a match!"),),
        ),
        TrainCodeExample(
            "smoke_tr_4",
            "Write a function to add two lists element wise",
            "def add_l(a, b):\n    return list(map(lambda x, y: x + y, a, b))",
            "add_l",
            ("a", "b"),
            (PublicIOExample(([1, 2], [3, 4]), [4, 6]),),
        ),
        TrainCodeExample(
            "smoke_tr_5",
            "Write a function to multiply two lists element wise",
            "def mul_l(a, b):\n    return list(map(lambda x, y: x * y, a, b))",
            "mul_l",
            ("a", "b"),
            (PublicIOExample(([2, 3], [4, 5]), [8, 15]),),
        ),
    ]
    mbpp_smoke = [
        (
            PublicSynthesisTask(
                "smoke_mbpp_1",
                "mbpp",
                "Write a function to find the difference between largest and smallest elements in a list",
                "span_vals",
                ("nums",),
                (PublicIOExample(([1, 5, 2, 9],), 8),),
            ),
            ("assert span_vals([1, 5, 2, 9]) == 8", "assert span_vals([10, 3, 7]) == 7", "assert span_vals([4, 4]) == 0"),
            ("assert span_vals([10, 3, 7]) == 7", "assert span_vals([4, 4]) == 0"),
        ),
        (
            PublicSynthesisTask(
                "smoke_mbpp_2",
                "mbpp",
                "Write a python function to check whether a number is prime",
                "check_prime",
                ("n",),
                (PublicIOExample((7,), True), PublicIOExample((9,), False)),
            ),
            ("assert check_prime(7) is True", "assert check_prime(9) is False", "assert check_prime(29) is True", "assert check_prime(1) is False"),
            ("assert check_prime(29) is True", "assert check_prime(1) is False"),
        ),
        (
            PublicSynthesisTask(
                "smoke_mbpp_3",
                "mbpp",
                "Write a function to count digits of sum of two numbers",
                "sum_digit_len",
                ("a", "b"),
                (PublicIOExample((9875, 10), 4),),
            ),
            ("assert sum_digit_len(9875, 10) == 4", "assert sum_digit_len(50, 60) == 3"),
            ("assert sum_digit_len(50, 60) == 3",),
        ),
        (
            PublicSynthesisTask(
                "smoke_mbpp_4",
                "mbpp",
                "Write a function to extract kth column from nested list",
                "col_k",
                ("rows", "k"),
                (PublicIOExample(([[1, 2], [3, 4], [5, 6]], 1), [2, 4, 6]),),
            ),
            ("assert col_k([[1, 2], [3, 4], [5, 6]], 1) == [2, 4, 6]", "assert col_k([[9, 8], [7, 6]], 0) == [9, 7]"),
            ("assert col_k([[9, 8], [7, 6]], 0) == [9, 7]",),
        ),
        (
            PublicSynthesisTask(
                "smoke_mbpp_5",
                "mbpp",
                "Write a function to return tuple of minimum and maximum of a list",
                "min_max_tup",
                ("xs",),
                (PublicIOExample(([3, 1, 7, 2],), (1, 7)),),
            ),
            ("assert min_max_tup([3, 1, 7, 2]) == (1, 7)", "assert min_max_tup([-5, 0, 12]) == (-5, 12)"),
            ("assert min_max_tup([-5, 0, 12]) == (-5, 12)",),
        ),
    ]
    he_smoke = [
        (
            PublicSynthesisTask(
                "smoke_he_1",
                "humaneval",
                "Return sorted unique elements in a list",
                "unique_sorted",
                ("xs",),
                (PublicIOExample(([3, 1, 2, 1],), [1, 2, 3]),),
                ("list_int",),
                "list_int",
            ),
            "def check(candidate):\n    assert candidate([3, 1, 2, 1]) == [1, 2, 3]\n    assert candidate([5, 5, 2]) == [2, 5]\n",
        ),
        (
            PublicSynthesisTask(
                "smoke_he_2",
                "humaneval",
                "Return sum of positive even numbers in a list",
                "sum_even",
                ("xs",),
                (PublicIOExample(([1, 2, 3, 4, 6],), 12),),
                ("list_int",),
                "int",
            ),
            "def check(candidate):\n    assert candidate([1, 2, 3, 4, 6]) == 12\n    assert candidate([1, 3, 5]) == 0\n    assert candidate([2, 8]) == 10\n",
        ),
        (
            PublicSynthesisTask(
                "smoke_he_3",
                "humaneval",
                "Check if prefix sum ever drops below zero",
                "below_zero_check",
                ("ops",),
                (PublicIOExample(([1, 2, -4, 5],), True), PublicIOExample(([1, 2, 3],), False)),
                ("list_int",),
                "bool",
            ),
            "def check(candidate):\n    assert candidate([1, 2, -4, 5]) is True\n    assert candidate([1, 2, 3]) is False\n    assert candidate([5, -6]) is True\n",
        ),
    ]
    return (train, mbpp_smoke, he_smoke)


def _load_real_datasets(
    cache_dir: Path,
) -> tuple[
    dict[str, str],
    list[TrainCodeExample],
    list[tuple[PublicSynthesisTask, tuple[str, ...], tuple[str, ...]]],
    list[tuple[PublicSynthesisTask, str]],
    dict[str, Any],
]:
    mbpp_path = cache_dir / "mbpp.jsonl"
    he_path = cache_dir / "HumanEval.jsonl.gz"
    mbpp_sha = hashlib.sha256(mbpp_path.read_bytes()).hexdigest()
    he_sha = hashlib.sha256(he_path.read_bytes()).hexdigest()
    if mbpp_sha != PINNED_S18_DATASETS["mbpp"]["sha256"]:
        raise AssertionError(f"MBPP SHA-256 mismatch: {mbpp_sha}")
    if he_sha != PINNED_S18_DATASETS["humaneval"]["sha256"]:
        raise AssertionError(f"HumanEval SHA-256 mismatch: {he_sha}")

    dataset_hashes = {
        "mbpp_sha256": mbpp_sha,
        "mbpp_license": PINNED_S18_DATASETS["mbpp"]["license"],
        "humaneval_sha256": he_sha,
        "humaneval_license": PINNED_S18_DATASETS["humaneval"]["license"],
    }

    raw_mbpp = [json.loads(line) for line in mbpp_path.open(encoding="utf-8") if line.strip()]
    train_ex: list[TrainCodeExample] = []
    mbpp_test: list[tuple[PublicSynthesisTask, tuple[str, ...], tuple[str, ...]]] = []
    mbpp_policy_counts: Counter[str] = Counter()

    for row in raw_mbpp:
        tid = int(row["task_id"])
        tests = list(row.get("test_list") or [])
        pref_entry = extract_entry_point_from_assert(tests[0]) if tests else None

        if tid >= 601:
            # Official MBPP TRAIN split ONLY may inspect row["code"]
            sig = extract_entry_and_signature(row["code"], preferred_entry=pref_entry)
            if sig is None:
                continue
            entry, arg_names, _, _ = sig
            io0 = parse_assert_to_io(tests[0], entry) if tests else None
            train_ex.append(
                TrainCodeExample(
                    task_id=f"mbpp:{tid}",
                    prompt_text=row["text"],
                    code=row["code"],
                    entry_point=entry,
                    arg_names=arg_names,
                    sample_io=(io0,) if io0 is not None else (),
                )
            )
        elif 11 <= tid <= 510:
            # Official 500-task MBPP TEST split — NEVER read row["code"]!
            # Derive entry_point strictly from public test_list[0] and neutral arg names a0, a1, ...
            if pref_entry is None:
                entry = f"fn_{tid}"
                pub_ios: tuple[PublicIOExample, ...] = ()
                policy = "unparseable_first"
                arg_names: tuple[str, ...] = ()
            else:
                entry = pref_entry
                pub_ios, policy = select_mbpp_public_examples(tests, entry)
                arg_names = tuple(f"a{i}" for i in range(len(pub_ios[0].args))) if pub_ios else ()
            atypes = tuple("any" for _ in arg_names)
            rtype = "any"
            mbpp_policy_counts[policy] += 1
            all_hidden = tuple(tests + list(row.get("challenge_test_list") or []))
            unseen_only = tuple(tests[len(pub_ios) :] + list(row.get("challenge_test_list") or []))
            mbpp_test.append(
                (
                    PublicSynthesisTask(
                        task_id=f"mbpp:{tid}",
                        benchmark_id="mbpp",
                        prompt_text=row["text"],
                        entry_point=entry,
                        arg_names=arg_names,
                        public_examples=pub_ios,
                        declared_arg_types=atypes,
                        declared_ret_type=rtype,
                        test_setup_code=str(row.get("test_setup_code") or ""),
                        public_example_policy=policy,
                    ),
                    all_hidden,
                    unseen_only,
                )
            )

    he_test: list[tuple[PublicSynthesisTask, str]] = []
    he_with_io = 0
    with gzip.open(he_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            row = json.loads(line)
            entry = row["entry_point"]
            sig = extract_entry_and_signature(row["prompt"] + "\n    pass\n", preferred_entry=entry)
            if sig is None:
                arg_names = ()
                atypes = ()
                rtype = "any"
            else:
                _, arg_names, atypes, rtype = sig
            pub_ios = extract_docstring_public_examples(row["prompt"], entry)
            if pub_ios:
                he_with_io += 1
            he_test.append(
                (
                    PublicSynthesisTask(
                        task_id=row["task_id"],
                        benchmark_id="humaneval",
                        prompt_text=row["prompt"],
                        entry_point=entry,
                        arg_names=arg_names,
                        public_examples=pub_ios,
                        declared_arg_types=atypes,
                        declared_ret_type=rtype,
                        public_example_policy="docstring_public_only",
                    ),
                    row["test"],
                )
            )

    protocol_meta = {
        "mbpp_train_count": len(train_ex),
        "mbpp_test_total": len(mbpp_test),
        "mbpp_public_policy_counts": dict(mbpp_policy_counts),
        "humaneval_total": len(he_test),
        "humaneval_with_parsed_public_docstring_io": he_with_io,
    }
    return (dataset_hashes, train_ex, mbpp_test, he_test, protocol_meta)


def _eval_variant(
    synth: ProgramSynthesizerV2,
    mbpp_items: Sequence[tuple[PublicSynthesisTask, tuple[str, ...], tuple[str, ...]]],
    he_items: Sequence[tuple[PublicSynthesisTask, str]],
) -> tuple[dict[str, Any], list[int], list[int]]:
    t0 = time.perf_counter()
    mbpp_pub = mbpp_hid = mbpp_unseen_hid = mbpp_evals = mbpp_oe_merges = mbpp_oe_eclasses = 0
    mbpp_outcomes: list[int] = []
    mbpp_origins: Counter[str] = Counter()
    solved_mbpp_ids: list[str] = []

    for task, all_hidden, unseen_only in mbpp_items:
        res = synth.synthesize(task)
        mbpp_evals += int(res["evals"])
        mbpp_oe_merges += int(res.get("oe_merges", 0))
        mbpp_oe_eclasses += int(res.get("oe_eclasses", 0))
        passed_all = False
        if res["solved_public"]:
            mbpp_pub += 1
            passed_all = run_hidden_mbpp_tests(res["code"], task.entry_point, task.test_setup_code, all_hidden)
            if passed_all:
                mbpp_hid += 1
                mbpp_origins[str(res["origin"])] += 1
                solved_mbpp_ids.append(task.task_id)
                if not unseen_only or run_hidden_mbpp_tests(res["code"], task.entry_point, task.test_setup_code, unseen_only):
                    mbpp_unseen_hid += 1
        mbpp_outcomes.append(1 if passed_all else 0)

    he_pub = he_hid = he_evals = he_oe_merges = he_oe_eclasses = 0
    he_outcomes: list[int] = []
    he_origins: Counter[str] = Counter()
    solved_he_ids: list[str] = []

    for task, test_src in he_items:
        res = synth.synthesize(task)
        he_evals += int(res["evals"])
        he_oe_merges += int(res.get("oe_merges", 0))
        he_oe_eclasses += int(res.get("oe_eclasses", 0))
        passed = False
        if res["solved_public"]:
            he_pub += 1
            passed = run_hidden_humaneval_test(res["code"], task.entry_point, test_src)
            if passed:
                he_hid += 1
                he_origins[str(res["origin"])] += 1
                solved_he_ids.append(task.task_id)
        he_outcomes.append(1 if passed else 0)

    mbpp_ci = bootstrap_rate_ci95(mbpp_outcomes)
    he_ci = bootstrap_rate_ci95(he_outcomes)

    metrics = {
        "mbpp_total": len(mbpp_items),
        "mbpp_public_solved": mbpp_pub,
        "mbpp_hidden_pass_at_1": mbpp_hid,
        "mbpp_unseen_only_pass_at_1": mbpp_unseen_hid,
        "mbpp_false_positives": mbpp_pub - mbpp_hid,
        "mbpp_pass_at_1_rate": round(mbpp_hid / max(1, len(mbpp_items)), 4),
        "mbpp_pass_at_1_ci95": mbpp_ci,
        "mbpp_mean_evals": round(mbpp_evals / max(1, len(mbpp_items)), 2),
        "mbpp_mean_oe_merges": round(mbpp_oe_merges / max(1, len(mbpp_items)), 2),
        "mbpp_mean_oe_eclasses": round(mbpp_oe_eclasses / max(1, len(mbpp_items)), 2),
        "mbpp_origin_breakdown": dict(mbpp_origins.most_common()),
        "mbpp_solved_sample_ids": solved_mbpp_ids[:20],
        "humaneval_total": len(he_items),
        "humaneval_public_solved": he_pub,
        "humaneval_hidden_pass_at_1": he_hid,
        "humaneval_false_positives": he_pub - he_hid,
        "humaneval_pass_at_1_rate": round(he_hid / max(1, len(he_items)), 4),
        "humaneval_pass_at_1_ci95": he_ci,
        "humaneval_mean_evals": round(he_evals / max(1, len(he_items)), 2),
        "humaneval_mean_oe_merges": round(he_oe_merges / max(1, len(he_items)), 2),
        "humaneval_mean_oe_eclasses": round(he_oe_eclasses / max(1, len(he_items)), 2),
        "humaneval_origin_breakdown": dict(he_origins.most_common()),
        "humaneval_solved_ids": solved_he_ids,
        "mdl_bits": synth.mdl_bits(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return (metrics, mbpp_outcomes, he_outcomes)


def run_s18_evaluation(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
) -> dict[str, Any]:
    """Run Stage S18 full evaluation + 5 controlled ablations + bootstrap 95% CIs + reports."""
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    isolation = audit_s18_isolation()

    # Measure tracemalloc peak cleanly during dataset load + Stitch library fit + first 25 tasks
    # (and measure full-run true OS Peak RSS across ALL 5 variants with zero slowdown!).
    tracemalloc.start()
    if offline_smoke:
        train_ex, mbpp_test, he_test = _build_offline_smoke_tasks()
        dataset_hashes = {"mode": "offline_smoke"}
        protocol_meta = {
            "mbpp_train_count": len(train_ex),
            "mbpp_test_total": len(mbpp_test),
            "mbpp_public_policy_counts": {"offline_smoke": len(mbpp_test)},
            "humaneval_total": len(he_test),
            "humaneval_with_parsed_public_docstring_io": len(he_test),
        }
    else:
        dataset_hashes, train_ex, mbpp_test, he_test, protocol_meta = _load_real_datasets(cache_dir)

    variants_cfg = {
        "s18_full": dict(
            enable_stitch_holes=True,
            enable_oe_bottom_up=True,
            enable_property_signatures=True,
            enable_cegis=True,
        ),
        "no_stitch_holes": dict(
            enable_stitch_holes=False,
            enable_oe_bottom_up=True,
            enable_property_signatures=True,
            enable_cegis=True,
        ),
        "no_oe_bottom_up": dict(
            enable_stitch_holes=True,
            enable_oe_bottom_up=False,
            enable_property_signatures=True,
            enable_cegis=True,
        ),
        "no_property_signatures": dict(
            enable_stitch_holes=True,
            enable_oe_bottom_up=True,
            enable_property_signatures=False,
            enable_cegis=True,
        ),
        "no_cegis": dict(
            enable_stitch_holes=True,
            enable_oe_bottom_up=True,
            enable_property_signatures=True,
            enable_cegis=False,
        ),
    }

    variant_results: dict[str, Any] = {}
    outcome_vectors: dict[str, tuple[list[int], list[int]]] = {}
    library_stats: dict[str, Any] = {}
    peak_bytes = 0

    for vid, kw in variants_cfg.items():
        synth = ProgramSynthesizerV2(**kw)
        fit_info = synth.fit_train_library(train_ex)
        synth.freeze()
        if vid == "s18_full":
            library_stats = fit_info
            # Run a brief tracemalloc sample on the first 10 tasks before disabling tracing hook
            for sample_t, _, _ in mbpp_test[:10]:
                synth.synthesize(sample_t)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        metrics, m_out, h_out = _eval_variant(synth, mbpp_test, he_test)
        variant_results[vid] = metrics
        outcome_vectors[vid] = (m_out, h_out)
        del synth
        gc.collect()
        if not offline_smoke:
            print(
                f"[S18] variant={vid:24s} MBPP={metrics['mbpp_hidden_pass_at_1']}/{metrics['mbpp_total']} "
                f"({metrics['mbpp_pass_at_1_rate']:.2%}) fp={metrics['mbpp_false_positives']} | "
                f"HE={metrics['humaneval_hidden_pass_at_1']}/{metrics['humaneval_total']} "
                f"({metrics['humaneval_pass_at_1_rate']:.2%}) in {metrics['elapsed_s']}s",
                flush=True,
            )

    if tracemalloc.is_tracing():
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    peak_mb = round(peak_bytes / (1024 * 1024), 3)
    peak_rss_mb = get_process_peak_rss_mb()

    # Paired bootstrap 95% CIs for every ablation vs s18_full
    full_m, full_h = outcome_vectors["s18_full"]
    paired_deltas: dict[str, Any] = {}
    for vid in ("no_stitch_holes", "no_oe_bottom_up", "no_property_signatures", "no_cegis"):
        abl_m, abl_h = outcome_vectors[vid]
        paired_deltas[vid] = {
            "mbpp_full_minus_ablation": paired_bootstrap_diff_ci95(full_m, abl_m),
            "humaneval_full_minus_ablation": paired_bootstrap_diff_ci95(full_h, abl_h),
        }

    full = variant_results["s18_full"]
    no_stitch = variant_results["no_stitch_holes"]
    no_oe = variant_results["no_oe_bottom_up"]
    no_prop = variant_results["no_property_signatures"]
    no_cegis = variant_results["no_cegis"]

    # Preregistered Stage S18 gates — ZERO weakening!
    gates = {
        "isolation_zero_llm_gpu_api_no_hardcoded_ids": bool(isolation["passed"]),
        "full_official_splits_evaluated": (
            (full["mbpp_total"] >= 4 and full["humaneval_total"] >= 2)
            if offline_smoke
            else (full["mbpp_total"] == 500 and full["humaneval_total"] == 164)
        ),
        "mbpp_pass_at_1_ge_40pct": full["mbpp_pass_at_1_rate"] >= 0.40,
        "humaneval_zero_shot_ge_15pct": full["humaneval_pass_at_1_rate"] >= 0.15,
        "beats_stage_s12_baselines": (
            full["mbpp_pass_at_1_rate"] > PRIOR_S12_BASELINES["mbpp_120_pass_at_1"]
            and full["humaneval_pass_at_1_rate"] > PRIOR_S12_BASELINES["humaneval_164_pass_at_1"]
        ),
        "stitch_holes_helps_or_matches": full["mbpp_hidden_pass_at_1"] >= no_stitch["mbpp_hidden_pass_at_1"],
        "oe_bottom_up_helps_or_matches": full["mbpp_hidden_pass_at_1"] >= no_oe["mbpp_hidden_pass_at_1"],
        "property_signatures_help_or_match": full["mbpp_hidden_pass_at_1"] >= no_prop["mbpp_hidden_pass_at_1"],
        "cegis_monotone_non_degrading": full["mbpp_hidden_pass_at_1"] >= no_cegis["mbpp_hidden_pass_at_1"],
        "peak_ram_under_256mb": (0.0 < peak_rss_mb < 256.0 and 0.0 < peak_mb < 256.0),
    }
    all_pass = all(gates.values())
    if all_pass:
        verdict = "S18_PROGRAM_SYNTHESIS_V2_ALL_PREREGISTERED_GATES_PASSED__FRONTIER_LLM_PARITY_NOT_CLAIMED"
    elif (
        gates["isolation_zero_llm_gpu_api_no_hardcoded_ids"]
        and gates["full_official_splits_evaluated"]
        and gates["beats_stage_s12_baselines"]
        and gates["peak_ram_under_256mb"]
    ):
        verdict = "S18_PROGRAM_SYNTHESIS_V2_SUBSTANTIAL_GAIN_OVER_S12__SOME_PREREGISTERED_TARGETS_MISSED"
    else:
        verdict = "S18_PROGRAM_SYNTHESIS_V2_GATES_FAILED"

    summary = {
        "stage": "S18",
        "protocol_version": "s18-program-synthesis-v2-full500-he164",
        "mode": "offline_smoke" if offline_smoke else "real_mbpp500_and_humaneval164",
        "isolation_audit": isolation,
        "datasets": dataset_hashes,
        "protocol": protocol_meta,
        "prior_s12_baselines": {
            "mbpp_120": {"solved": 30, "total": 120, "pass_at_1_rate": 0.25},
            "humaneval_164": {"solved": 13, "total": 164, "pass_at_1_rate": 0.0793},
        },
        "library_stats": library_stats,
        "variants": variant_results,
        "paired_bootstrap_deltas_vs_full": paired_deltas,
        "gates": gates,
        "all_gates_passed": all_pass,
        "verdict": verdict,
        "peak_tracemalloc_mb": peak_mb,
        "peak_process_rss_mb": peak_rss_mb,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s18_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Build markdown research report matching JSON bit-for-bit
    st_mdl = library_stats.get("stitch_mdl_stats", {})
    md = [
        "# Stage S18 — Program Synthesis 2.0 (Stitch Hole Abstractions + QE-OE Bottom-Up + Property Signatures)",
        "",
        f"- **Verdict:** `{verdict}` (`{sum(gates.values())}/{len(gates)}` gates passed)",
        f"- **Mode:** `{summary['mode']}` | **Peak `tracemalloc` Heap:** `{peak_mb} MB` | **Peak OS Process RSS:** `{peak_rss_mb} MB` (`< 256 MB`) | **Wall Time:** `{summary['elapsed_wall_s']}s`",
        f"- **Stage S12 Baselines:** MBPP `30/120 (25.00%)`, HumanEval `13/164 (7.93%)`",
        f"- **Stitch Library (MBPP train `task_id >= 601`, `n={protocol_meta['mbpp_train_count']}`):** "
        f"`{library_stats.get('mined_stitch_abstractions', 0)}` mined AST hole abstractions "
        f"(`+{st_mdl.get('stitch_mdl_gain_bits', 0):,}` MDL gain bits; raw `{st_mdl.get('raw_train_corpus_bits', 0):,}` -> `{st_mdl.get('compressed_corpus_bits', 0):,}` bits), "
        f"`{library_stats.get('canonical_stitch_families', 0)}` canonical hole families, "
        f"`{library_stats.get('concrete_train_skills', 0)}` concrete train skills.",
        "",
        "## Controlled Ablation Results (Bootstrap 95% CIs, B=2,000)",
        "",
        "| Variant | MBPP Official Test Pass@1 | MBPP 95% CI | MBPP FP | MBPP Mean OE Merges | HumanEval Zero-Shot Pass@1 | HumanEval 95% CI | MDL Bits |",
        "|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for vid, v in variant_results.items():
        mci = v["mbpp_pass_at_1_ci95"]
        hci = v["humaneval_pass_at_1_ci95"]
        md.append(
            f"| `{vid}` | `{v['mbpp_hidden_pass_at_1']}/{v['mbpp_total']} ({v['mbpp_pass_at_1_rate']*100:.2f}%)` | "
            f"`[{mci['ci95_low']*100:.2f}%, {mci['ci95_high']*100:.2f}%]` | "
            f"`{v['mbpp_false_positives']}` | `{v['mbpp_mean_oe_merges']}` | "
            f"`{v['humaneval_hidden_pass_at_1']}/{v['humaneval_total']} ({v['humaneval_pass_at_1_rate']*100:.2f}%)` | "
            f"`[{hci['ci95_low']*100:.2f}%, {hci['ci95_high']*100:.2f}%]` | `{v['mdl_bits']:,}` |"
        )

    md.extend(
        [
            "",
            "## Paired Bootstrap 95% CIs (`s18_full - ablation`)",
            "",
            "| Ablation | MBPP Delta (pp) | MBPP Delta 95% CI (pp) | HumanEval Delta (pp) | HumanEval Delta 95% CI (pp) |",
            "|---|---:|---|---:|---|",
        ]
    )
    for vid, pd in paired_deltas.items():
        md_m = pd["mbpp_full_minus_ablation"]
        md_h = pd["humaneval_full_minus_ablation"]
        md.append(
            f"| `{vid}` | `{md_m['delta']*100:+.2f}pp` | `[{md_m['ci95_low']*100:+.2f}, {md_m['ci95_high']*100:+.2f}]` | "
            f"`{md_h['delta']*100:+.2f}pp` | `[{md_h['ci95_low']*100:+.2f}, {md_h['ci95_high']*100:+.2f}]` |"
        )

    md.extend(["", "## Preregistered Gate Ledger", ""])
    for gk, gv in gates.items():
        md.append(f"- `{'PASS' if gv else 'FAIL'}` — `{gk}`")

    (reports_dir / "s18_research_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline-smoke", action="store_true")
    args = p.parse_args()
    res = run_s18_evaluation(offline_smoke=args.offline_smoke)
    print(
        f"[S18] Verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])}) "
        f"peak={res['peak_tracemalloc_mb']} MB in {res['elapsed_wall_s']}s",
        flush=True,
    )
    for vid, v in res["variants"].items():
        mci = v["mbpp_pass_at_1_ci95"]
        hci = v["humaneval_pass_at_1_ci95"]
        print(
            f"  {vid:24s}: MBPP={v['mbpp_hidden_pass_at_1']}/{v['mbpp_total']} ({v['mbpp_pass_at_1_rate']:.2%}) "
            f"[{mci['ci95_low']:.2%}, {mci['ci95_high']:.2%}] fp={v['mbpp_false_positives']} | "
            f"HE={v['humaneval_hidden_pass_at_1']}/{v['humaneval_total']} ({v['humaneval_pass_at_1_rate']:.2%}) "
            f"[{hci['ci95_low']:.2%}, {hci['ci95_high']:.2%}]",
            flush=True,
        )
