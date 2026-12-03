"""Stage S12 Evaluation Harness — Real MBPP (CC-BY-4.0) & Zero-Shot HumanEval (MIT).

Usage:
    PYTHONHASHSEED=0 python -m research.open_synthesis_s12.evaluation.run_s12_synthesis_eval
    PYTHONHASHSEED=0 python -m research.open_synthesis_s12.evaluation.run_s12_synthesis_eval --offline-smoke
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import tracemalloc
from typing import Any, Sequence
import warnings

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge, _BoundedStepInjector
from research.open_synthesis_s12.contracts import PublicIOExample, PublicSynthesisTask, TrainCodeExample
from research.open_synthesis_s12.synthesizer import (
    SHARDITLRDCProgramSynthesizer,
    _restricted_import,
    _safe_exec_function,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DEFAULT_S12_CACHE = REPO_ROOT / ".external_eval_cache" / "s12_synthesis"

PINNED_S12_DATASETS = {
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

_FORBIDDEN_IMPORTS = frozenset({"torch", "transformers", "openai", "anthropic", "google.genai", "litellm"})


def audit_s12_isolation() -> dict[str, Any]:
    violations: list[str] = []
    scanned = 0
    for py in sorted(PKG_ROOT.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if set(a.name.split(".")) & _FORBIDDEN_IMPORTS:
                        violations.append(f"{py.name}: forbidden import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if set(node.module.split(".")) & _FORBIDDEN_IMPORTS:
                    violations.append(f"{py.name}: forbidden import {node.module}")
    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}


def _parse_assert_to_io(assert_str: str, expected_fn: str) -> PublicIOExample | None:
    """Safely parse ``assert fn(a, b) == out`` into a literal ``PublicIOExample`` via ``ast.literal_eval``."""
    try:
        tree = ast.parse(assert_str.strip())
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq) or len(test.comparators) != 1:
        return None
    left, right = test.left, test.comparators[0]
    if not isinstance(left, ast.Call) or not isinstance(left.func, ast.Name) or left.func.id != expected_fn or left.keywords:
        return None
    try:
        args = tuple(ast.literal_eval(a) for a in left.args)
        expected = ast.literal_eval(right)
    except Exception:
        return None
    return PublicIOExample(args=args, expected=expected)


def _extract_entry_and_args(code: str) -> tuple[str, tuple[str, ...]] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    # MBPP official convention: last top-level def is the entry point
    fn = fns[-1]
    return (fn.name, tuple(a.arg for a in fn.args.args))


def _extract_humaneval_doctests(prompt: str, entry_point: str) -> tuple[PublicIOExample, ...]:
    """Extract strictly public doctest I/O examples (``>>> entry_point(...)``) from HumanEval docstring."""
    lines = prompt.splitlines()
    out: list[PublicIOExample] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(f">>> {entry_point}("):
            call_expr = s[4:].strip()
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith(">>>") and not nxt.startswith('"""'):
                    io = _parse_assert_to_io(f"assert {call_expr} == {nxt}", entry_point)
                    if io is not None:
                        out.append(io)
    return tuple(out[:3])


def _run_hidden_mbpp_tests(code: str, entry_point: str, setup_code: str, tests: Sequence[str], max_steps: int = 30000) -> bool:
    if not code or not tests:
        return False
    full = f"{setup_code}\n{code}" if setup_code else code
    ok_ast, _ = ZeroTrustSandboxJudge.is_ast_safe(full)
    if not ok_ast:
        return False
    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s12_hidden_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "__builtins__": {
            "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytearray": bytearray,
            "bytes": bytes, "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
            "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
            "hex": hex, "int": int, "isinstance": isinstance, "iter": iter, "len": len,
            "list": list, "map": map, "max": max, "min": min, "next": next, "oct": oct,
            "ord": ord, "pow": pow, "range": range, "reversed": reversed, "round": round,
            "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
            "tuple": tuple, "type": type, "zip": zip, "Exception": Exception, "ValueError": ValueError,
            "TypeError": TypeError, "IndexError": IndexError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
            "__import__": _restricted_import,
        },
    }
    try:
        tree = _BoundedStepInjector().visit(ast.parse(full, filename="<s12_mbpp_eval>"))
        ast.fix_missing_locations(tree)
        exec(compile(tree, "<s12_mbpp_eval>", "exec"), ns, ns)
        for t_stmt in tests:
            exec(compile(t_stmt, "<s12_mbpp_test>", "exec"), ns, ns)
        return True
    except Exception:
        return False


def _run_hidden_humaneval_test(code: str, entry_point: str, test_src: str, max_steps: int = 30000) -> bool:
    if not code or not test_src:
        return False
    ok_ast, _ = ZeroTrustSandboxJudge.is_ast_safe(code)
    if not ok_ast:
        return False
    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s12_hidden_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "__builtins__": {
            "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytearray": bytearray,
            "bytes": bytes, "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
            "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
            "hex": hex, "int": int, "isinstance": isinstance, "iter": iter, "len": len,
            "list": list, "map": map, "max": max, "min": min, "next": next, "oct": oct,
            "ord": ord, "pow": pow, "range": range, "reversed": reversed, "round": round,
            "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
            "tuple": tuple, "type": type, "zip": zip, "Exception": Exception, "ValueError": ValueError,
            "TypeError": TypeError, "IndexError": IndexError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
            "__import__": _restricted_import,
        },
    }
    try:
        tree = _BoundedStepInjector().visit(ast.parse(code, filename="<s12_he_code>"))
        ast.fix_missing_locations(tree)
        exec(compile(tree, "<s12_he_code>", "exec"), ns, ns)
        exec(compile(test_src, "<s12_he_test>", "exec"), ns, ns)
        cand = ns.get(entry_point)
        check_fn = ns.get("check")
        if cand is None or check_fn is None:
            return False
        check_fn(cand)
        return True
    except Exception:
        return False


def _build_offline_smoke_tasks() -> tuple[list[TrainCodeExample], list[tuple[PublicSynthesisTask, tuple[str, ...]]], list[tuple[PublicSynthesisTask, str]]]:
    train = [
        TrainCodeExample("smoke_tr_1", "Write a python function to compute square of each element in list", "def sq_list(xs):\n    return [x * x for x in xs]", "sq_list", ("xs",)),
        TrainCodeExample("smoke_tr_2", "Write a python function to find common elements of two tuples", "def common_t(a, b):\n    return tuple(set(a) & set(b))", "common_t", ("a", "b")),
        TrainCodeExample("smoke_tr_3", "Write a python function to sum digits of an integer", "def dsum(n):\n    return sum(int(c) for c in str(abs(n)))", "dsum", ("n",)),
    ]
    mbpp_test = [
        (
            PublicSynthesisTask("smoke_mbpp_1", "mbpp", "Write a function to find the sum of elements in a list", "sum_vals", ("nums",), (PublicIOExample(([1, 2, 3],), 6),)),
            ("assert sum_vals([1, 2, 3]) == 6", "assert sum_vals([10, -2, 5]) == 13", "assert sum_vals([]) == 0"),
        ),
        (
            PublicSynthesisTask("smoke_mbpp_2", "mbpp", "Write a python function to check whether a number is prime", "check_prime", ("n",), (PublicIOExample((7,), True), PublicIOExample((9,), False))),
            ("assert check_prime(7) is True", "assert check_prime(9) is False", "assert check_prime(29) is True", "assert check_prime(1) is False"),
        ),
        (
            PublicSynthesisTask("smoke_mbpp_3", "mbpp", "Write a function to check if a string is palindrome", "is_pal", ("s",), (PublicIOExample(("radar",), True), PublicIOExample(("hello",), False))),
            ("assert is_pal('radar') is True", "assert is_pal('level') is True", "assert is_pal('mirror') is False"),
        ),
        (
            PublicSynthesisTask("smoke_mbpp_4", "mbpp", "Write a function to reverse words in a string", "rev_words", ("s",), (PublicIOExample(("hello world",), "world hello"),)),
            ("assert rev_words('hello world') == 'world hello'", "assert rev_words('a b c') == 'c b a'"),
        ),
    ]
    he_test = [
        (
            PublicSynthesisTask("smoke_he_1", "humaneval", "Return sorted unique elements in a list", "unique_sorted", ("xs",), (PublicIOExample(([3, 1, 2, 1],), [1, 2, 3]),)),
            "def check(candidate):\n    assert candidate([3, 1, 2, 1]) == [1, 2, 3]\n    assert candidate([5, 5, 2]) == [2, 5]\n",
        ),
        (
            PublicSynthesisTask("smoke_he_2", "humaneval", "Return sum of squares of positive numbers", "sum_pos_sq", ("xs",), (PublicIOExample(([2, 3],), 13),)),
            "def check(candidate):\n    assert candidate([2, 3]) == 13\n    assert candidate([1, 4]) == 17\n",
        ),
    ]
    return (train, mbpp_test, he_test)


def _eval_variant(
    synth: SHARDITLRDCProgramSynthesizer,
    mbpp_items: Sequence[tuple[PublicSynthesisTask, tuple[str, ...]]],
    he_items: Sequence[tuple[PublicSynthesisTask, str]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mbpp_pub = mbpp_hid = mbpp_evals = 0
    solved_mbpp_ids: list[str] = []
    for task, hidden_tests in mbpp_items:
        res = synth.synthesize(task)
        mbpp_evals += int(res["evals"])
        if res["solved_public"]:
            mbpp_pub += 1
            if _run_hidden_mbpp_tests(res["code"], task.entry_point, task.test_setup_code, hidden_tests):
                mbpp_hid += 1
                solved_mbpp_ids.append(task.task_id)

    he_pub = he_hid = he_evals = 0
    solved_he_ids: list[str] = []
    for task, test_src in he_items:
        res = synth.synthesize(task)
        he_evals += int(res["evals"])
        if res["solved_public"]:
            he_pub += 1
            if _run_hidden_humaneval_test(res["code"], task.entry_point, test_src):
                he_hid += 1
                solved_he_ids.append(task.task_id)

    return {
        "mbpp_total": len(mbpp_items),
        "mbpp_public_solved": mbpp_pub,
        "mbpp_hidden_pass_at_1": mbpp_hid,
        "mbpp_pass_at_1_rate": round(mbpp_hid / max(1, len(mbpp_items)), 4),
        "mbpp_mean_evals": round(mbpp_evals / max(1, len(mbpp_items)), 2),
        "mbpp_solved_sample_ids": solved_mbpp_ids[:15],
        "humaneval_total": len(he_items),
        "humaneval_public_solved": he_pub,
        "humaneval_hidden_pass_at_1": he_hid,
        "humaneval_pass_at_1_rate": round(he_hid / max(1, len(he_items)), 4),
        "humaneval_mean_evals": round(he_evals / max(1, len(he_items)), 2),
        "humaneval_solved_sample_ids": solved_he_ids[:15],
        "mdl_bits": synth.mdl_bits(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_s12_evaluation(
    *,
    cache_dir: Path = DEFAULT_S12_CACHE,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    max_mbpp_test: int = 120,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    isolation = audit_s12_isolation()
    tracemalloc.start()

    if offline_smoke:
        train_ex, mbpp_test, he_test = _build_offline_smoke_tasks()
        dataset_hashes = {"mode": "offline_smoke"}
    else:
        mbpp_path = cache_dir / "mbpp.jsonl"
        he_path = cache_dir / "HumanEval.jsonl.gz"
        mbpp_sha = hashlib.sha256(mbpp_path.read_bytes()).hexdigest()
        he_sha = hashlib.sha256(he_path.read_bytes()).hexdigest()
        assert mbpp_sha == PINNED_S12_DATASETS["mbpp"]["sha256"], "MBPP SHA-256 mismatch"
        assert he_sha == PINNED_S12_DATASETS["humaneval"]["sha256"], "HumanEval SHA-256 mismatch"
        dataset_hashes = {"mbpp_sha256": mbpp_sha, "humaneval_sha256": he_sha}

        raw_mbpp = [json.loads(l) for l in mbpp_path.open(encoding="utf-8") if l.strip()]
        train_ex = []
        mbpp_test = []
        for row in raw_mbpp:
            tid = int(row["task_id"])
            sig = _extract_entry_and_args(row["code"])
            if sig is None:
                continue
            entry, arg_names = sig
            if tid >= 601:
                # Official MBPP train split (task_id 601..974)
                train_ex.append(TrainCodeExample(f"mbpp:{tid}", row["text"], row["code"], entry, arg_names))
            elif 11 <= tid <= 510 and len(mbpp_test) < max_mbpp_test:
                # Official MBPP test split (strictly disjoint from train!)
                # Expose ONLY test_list[0] as public I/O spec; evaluate on ALL test_list + challenge_test_list!
                tests = list(row.get("test_list") or [])
                if len(tests) < 2:
                    continue
                pub_io = _parse_assert_to_io(tests[0], entry)
                if pub_io is None:
                    continue
                # Also allow 2nd assert ONLY if 1st is boolean (to prevent trivial `return True`)
                pub_list = [pub_io]
                if isinstance(pub_io.expected, bool) and len(tests) >= 3:
                    io2 = _parse_assert_to_io(tests[1], entry)
                    if io2 is not None:
                        pub_list.append(io2)
                all_hidden = tuple(tests + list(row.get("challenge_test_list") or []))
                mbpp_test.append(
                    (
                        PublicSynthesisTask(
                            task_id=f"mbpp:{tid}",
                            benchmark_id="mbpp",
                            prompt_text=row["text"],
                            entry_point=entry,
                            arg_names=arg_names,
                            public_examples=tuple(pub_list),
                            test_setup_code=str(row.get("test_setup_code") or ""),
                        ),
                        all_hidden,
                    )
                )

        he_test = []
        with gzip.open(he_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if not line.strip():
                    continue
                row = json.loads(line)
                entry = row["entry_point"]
                sig = _extract_entry_and_args(row["prompt"] + "\n    pass\n")
                if sig is None:
                    continue
                _, arg_names = sig
                pub_ios = _extract_humaneval_doctests(row["prompt"], entry)
                he_test.append(
                    (
                        PublicSynthesisTask(
                            task_id=row["task_id"],
                            benchmark_id="humaneval",
                            prompt_text=row["prompt"],
                            entry_point=entry,
                            arg_names=arg_names,
                            public_examples=pub_ios,
                        ),
                        row["test"],
                    )
                )

    variants_cfg = {
        "s12_shard_itl_rdc_full": dict(enable_train_library=True, enable_shard_ranking=True, enable_cegis_repairs=True, eval_budget=85),
        "ablation_no_train_library": dict(enable_train_library=False, enable_shard_ranking=True, enable_cegis_repairs=True, eval_budget=85),
        "ablation_no_cegis_repairs": dict(enable_train_library=True, enable_shard_ranking=True, enable_cegis_repairs=False, eval_budget=85),
        "ablation_no_shard_ranking": dict(enable_train_library=True, enable_shard_ranking=False, enable_cegis_repairs=True, eval_budget=85),
    }

    variant_results: dict[str, Any] = {}
    library_stats: dict[str, Any] = {}
    for vid, kw in variants_cfg.items():
        synth = SHARDITLRDCProgramSynthesizer(**kw)
        fit_info = synth.fit_train_library(train_ex)
        synth.freeze()
        if vid == "s12_shard_itl_rdc_full":
            library_stats = fit_info
        variant_results[vid] = _eval_variant(synth, mbpp_test, he_test)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    full = variant_results["s12_shard_itl_rdc_full"]
    no_lib = variant_results["ablation_no_train_library"]
    no_cegis = variant_results["ablation_no_cegis_repairs"]
    no_shard = variant_results["ablation_no_shard_ranking"]

    gates = {
        "isolation_zero_llm_gpu_api": isolation["passed"],
        "beats_prior_mirror_mbpp_zero_baseline": full["mbpp_hidden_pass_at_1"] >= (2 if offline_smoke else 10),
        "mbpp_pass_rate_ge_10pct": full["mbpp_pass_at_1_rate"] >= 0.10,
        "humaneval_zero_shot_nonzero": full["humaneval_hidden_pass_at_1"] >= (1 if offline_smoke else 4),
        "train_library_helps_or_matches": full["mbpp_hidden_pass_at_1"] >= no_lib["mbpp_hidden_pass_at_1"],
        "cegis_repairs_improve_or_match": full["mbpp_hidden_pass_at_1"] >= no_cegis["mbpp_hidden_pass_at_1"],
        "shard_ranking_beats_or_matches_unguided": full["mbpp_hidden_pass_at_1"] >= no_shard["mbpp_hidden_pass_at_1"],
        "peak_ram_under_128mb": (peak_bytes / (1024 * 1024)) < 128.0,
    }
    all_pass = all(gates.values())
    verdict = (
        "S12_OPEN_SYNTHESIS_NONZERO_FOUNDATION_PASSED__FULL_GPT_CODING_PARITY_NOT_CLAIMED"
        if all_pass
        else "S12_OPEN_SYNTHESIS_GATES_FAILED"
    )
    summary = {
        "stage": "S12",
        "protocol_version": "s12-open-program-synthesis-v1",
        "mode": "offline_smoke" if offline_smoke else "real_mbpp_and_humaneval",
        "datasets": dataset_hashes,
        "train_examples_count": len(train_ex),
        "library_stats": library_stats,
        "prior_mirror_mbpp_baseline": {"solved": 0, "total": 20, "pass_at_1_rate": 0.0},
        "variants": variant_results,
        "gates": gates,
        "all_gates_passed": all_pass,
        "verdict": verdict,
        "peak_tracemalloc_mb": round(peak_bytes / (1024 * 1024), 3),
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s12_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md = [
        "# Stage S12 — Open-Ended Compositional Program Synthesis & Library Invention (MBPP + HumanEval)",
        "",
        f"- **Verdict:** `{verdict}` (`{sum(gates.values())}/{len(gates)}` gates passed)",
        f"- **Prior Mirror 7 MBPP Baseline:** `0 / 20 (0.00%)` | **Peak RAM:** `{summary['peak_tracemalloc_mb']} MB`",
        f"- **Train Library Mined (MBPP train `task_id >= 601`):** `{library_stats.get('mined_skills', 0)}` AST templates (`{library_stats.get('total_skills', 0)}` total skills)",
        "",
        "| Variant | MBPP Held-Out Pass@1 | MBPP Mean Evals | HumanEval Zero-Shot Pass@1 | MDL Bits |",
        "|---|---:|---:|---:|---:|",
    ]
    for vid, v in variant_results.items():
        md.append(
            f"| `{vid}` | `{v['mbpp_hidden_pass_at_1']}/{v['mbpp_total']} ({v['mbpp_pass_at_1_rate']*100:.2f}%)` | "
            f"`{v['mbpp_mean_evals']}` | `{v['humaneval_hidden_pass_at_1']}/{v['humaneval_total']} ({v['humaneval_pass_at_1_rate']*100:.2f}%)` | `{v['mdl_bits']:,}` |"
        )
    (reports_dir / "s12_research_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline-smoke", action="store_true")
    p.add_argument("--max-mbpp-test", type=int, default=120)
    args = p.parse_args()
    res = run_s12_evaluation(offline_smoke=args.offline_smoke, max_mbpp_test=args.max_mbpp_test)
    print(f"[S12] Verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])}) peak={res['peak_tracemalloc_mb']} MB in {res['elapsed_wall_s']}s")
    for vid, v in res["variants"].items():
        print(f"  {vid:28s}: MBPP={v['mbpp_hidden_pass_at_1']}/{v['mbpp_total']} ({v['mbpp_pass_at_1_rate']:.2%}) evals={v['mbpp_mean_evals']} | HE={v['humaneval_hidden_pass_at_1']}/{v['humaneval_total']} ({v['humaneval_pass_at_1_rate']:.2%})")
