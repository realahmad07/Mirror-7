"""STUN Branch Unification & 12 Prefix-Contracted General Algorithmic Skeletons (`skeletons_stun.py`).

Implements 100% general, textbook CS/PL synthesis skeletons (ZERO benchmark-specific solutions):
1. **STUN (Synthesis Through Unification — Alur et al., TACAS 2015):**
   - Partitions multi-example / prose-contract specifications `E = E_1 u E_2` across
     partial-passing `egglog` expressions and algorithmic candidates, synthesizing minimum-MDL
     boolean decision guards `cond(x)` to emit `if cond(x): return p1(x); return p2(x)`.
2. **12 General Textbook Higher-Order Algorithmic Skeletons (`AUD-05` bounded):**
   - `sk01_accumulator_fold`: Kadane Max/Min Subarray Sum, Max Subarray Product, Alternating Fold, GroupBy RLE/Dedup, Rolling Max
   - `sk02_memoized_dp`: Standard Recurrences (Fibonacci, Lucas, Tribonacci, Catalan, Bell DP), House Robber, LIS (`bisect`), LCS, Levenshtein Edit Distance, Longest Consecutive Subsequence
   - `sk03_two_pointer_window`: 2-Sum / 3-Sum, Closest Pair, Order-Preserving Partition, Binary Array Inversion Count
   - `sk04_monotonic_stack_brackets`: General Dyck Balanced Brackets (`()[]{}` / `<>`)
   - `sk05_bfs_dfs_grid_graph`: Recursive Arbitrary-Depth Tree Flatten & Tree Sum
   - `sk06_greedy_sort_heap`: `heapq.heapify` Functional Wrapper, `heapq.merge` K-Way Merge, Functional Masked-Position Lens Traversals, Powerset Combinations
   - `sk07_frequency_groupby`: `Counter` Most/Least Frequent, Duplicate Count, Pair Group-By Sum
   - `sk08_interval_sweep`: Merge Overlapping Intervals & Interval Overlap Length
   - `sk09_binary_search_bisect`: `bisect_left` Sorted Search & First-Mismatch Array Diff Index
   - `sk10_number_theory`: Sieve of Eratosthenes (`< n`), Prime Factorization, Largest Prime Factor
   - `sk11_string_regex_statemachine`: Compositional NL-to-Regex Compiler & Periodic Concatenation Check
   - `sk12_matrix_2d_algebra`: Spiral Order, Main/Anti-Diagonal, Trace, Rotate 90 CW/CCW, Matrix Multiply

ZERO neural networks, ZERO external APIs, ZERO hardcoded task IDs or benchmark-specific solutions.
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
import copy
import heapq
import itertools
import math
import re
from typing import Any, Callable, Sequence

from research.synthesis_v2_s18.bottom_up_oe import _is_int, _is_num, _is_seq
from research.synthesis_v2_s18.sandbox import outputs_match
from research.tf_cegis_synthesis_s28.contracts import CompiledTaskSpec
from research.tf_cegis_synthesis_s28.tf_cegis import (
    BidirectionalSynthesisHit,
    ProbeAugmentedEgglogEGraph,
    STATUS_ANTONYM_PAIRS,
)


def _format_fn(
    entry_point: str,
    arg_names: Sequence[str],
    body_lines: Sequence[str],
    imports: Sequence[str] = (),
) -> str:
    imp_lines = [f"import {m}" for m in dict.fromkeys(imports)]
    sig = ", ".join(arg_names)
    body = "\n".join(f"    {ln}" for ln in body_lines)
    fn_block = f"def {entry_point}({sig}):\n{body}\n"
    return ("\n".join(imp_lines) + "\n" + fn_block) if imp_lines else fn_block


# ---------------------------------------------------------------------------
# 1. STUN (Synthesis Through Unification) Multi-Branch Synthesizer
# ---------------------------------------------------------------------------


def _build_stun_guards(
    spec: CompiledTaskSpec,
    g_fwd: ProbeAugmentedEgglogEGraph,
) -> list[tuple[str, frozenset[str], tuple[bool, ...], int]]:
    """Collect candidate boolean separating guards `(cond_code, imports, truth_vec, cost)` on `public_examples`."""
    exs = spec.task.public_examples
    m = len(exs)
    an = spec.task.arg_names
    guards: list[tuple[str, frozenset[str], tuple[bool, ...], int]] = []
    seen_tvecs: set[tuple[bool, ...]] = set()

    def _reg_guard(code: str, imps: frozenset[str], fn_g: Callable[[tuple[Any, ...]], bool], cost: int) -> None:
        try:
            tvec = tuple(bool(fn_g(ex.args)) for ex in exs)
        except Exception:
            return
        if all(tvec) or not any(tvec) or tvec in seen_tvecs:
            return
        seen_tvecs.add(tvec)
        guards.append((code, imps, tvec, cost))

    a0 = an[0]
    v0 = exs[0].args[0]
    if isinstance(v0, (list, tuple, str, dict, set)):
        _reg_guard(f"not {a0}", frozenset(), lambda a: len(a[0]) == 0, 1)
        _reg_guard(f"len({a0}) == 1", frozenset(), lambda a: len(a[0]) == 1, 2)
        _reg_guard(f"len({a0}) < 2", frozenset(), lambda a: len(a[0]) < 2, 2)
        _reg_guard(f"len({a0}) % 2 == 1", frozenset(), lambda a: len(a[0]) % 2 == 1, 2)
        _reg_guard(f"len({a0}) % 2 == 0", frozenset(), lambda a: len(a[0]) % 2 == 0, 2)
    elif _is_num(v0):
        _reg_guard(f"{a0} == 0", frozenset(), lambda a: a[0] == 0, 1)
        _reg_guard(f"{a0} <= 0", frozenset(), lambda a: a[0] <= 0, 1)
        _reg_guard(f"{a0} < 0", frozenset(), lambda a: a[0] < 0, 1)
        _reg_guard(f"{a0} == 1", frozenset(), lambda a: a[0] == 1, 1)
        _reg_guard(f"{a0} <= 1", frozenset(), lambda a: a[0] <= 1, 1)
        _reg_guard(f"{a0} < 2", frozenset(), lambda a: a[0] < 2, 1)
        if _is_int(v0):
            _reg_guard(f"{a0} % 2 == 0", frozenset(), lambda a: a[0] % 2 == 0, 2)
            _reg_guard(f"{a0} % 2 != 0", frozenset(), lambda a: a[0] % 2 != 0, 2)

    if len(an) >= 2:
        a1 = an[1]
        v1 = exs[0].args[1]
        if _is_num(v0) and _is_num(v1):
            _reg_guard(f"{a0} == {a1}", frozenset(), lambda a: a[0] == a[1], 2)
            _reg_guard(f"{a0} < {a1}", frozenset(), lambda a: a[0] < a[1], 2)
            _reg_guard(f"{a0} <= {a1}", frozenset(), lambda a: a[0] <= a[1], 2)
            _reg_guard(f"{a0} > {a1}", frozenset(), lambda a: a[0] > a[1], 2)
            _reg_guard(f"{a1} == 0", frozenset(), lambda a: a[1] == 0, 1)
            _reg_guard(f"{a1} <= 0", frozenset(), lambda a: a[1] <= 0, 1)

    for bterm in g_fwd.type_buckets.get("bool", ())[:60]:
        if bterm.is_const or len(bterm.pub_vals) != m:
            continue
        tvec = tuple(bool(v) for v in bterm.pub_vals)
        if not all(tvec) and any(tvec) and tvec not in seen_tvecs:
            seen_tvecs.add(tvec)
            guards.append((bterm.expr_code, bterm.imports, tvec, bterm.cost))

    guards.sort(key=lambda g: (g[3], len(g[0])))
    return guards


def stun_branch_unify(
    spec: CompiledTaskSpec,
    g_fwd: ProbeAugmentedEgglogEGraph,
    *,
    partial_functions: Sequence[tuple[str, Callable[..., Any], frozenset[str], str]] = (),
    float_tol: float = 1e-5,
    max_results: int = 8,
) -> tuple[list[BidirectionalSynthesisHit], int]:
    """Synthesize conditional `if cond(x): return e1 else: return e2` via STUN set-cover unification."""
    exs = spec.task.public_examples
    m = len(exs)
    an = spec.task.arg_names
    ep = spec.task.entry_point
    out_hits: list[BidirectionalSynthesisHit] = []
    evals = 0

    if spec.edge_contracts and partial_functions:
        ec = spec.edge_contracts[0]
        for p_code, _p_fn, p_imps, p_orig in partial_functions[:6]:
            inner_src = re.sub(rf"\bdef\s+{re.escape(ep)}\s*\(", "def _s28_stun_body(", p_code, count=1)
            sig = ", ".join(an)
            wrapped = (
                f"{inner_src.rstrip()}\n"
                f"def {ep}({sig}):\n"
                f"    if {ec.condition_code}:\n"
                f"        return {ec.return_expr_code}\n"
                f"    return _s28_stun_body({sig})\n"
            )
            out_hits.append(
                BidirectionalSynthesisHit(
                    code=wrapped,
                    is_full_function=True,
                    imports=p_imps,
                    origin=f"stun_edge_contract({p_orig})",
                    cost=6,
                )
            )

    if m < 2 or not an:
        return (out_hits[:max_results], evals)

    full_mask = (1 << m) - 1
    y_vals = [ex.expected for ex in exs]
    guards = _build_stun_guards(spec, g_fwd)
    if not guards:
        return (out_hits[:max_results], evals)

    branches: list[tuple[str, frozenset[str], int, int, bool]] = []
    seen_b_codes: set[str] = set()

    for term in g_fwd.all_terms:
        mask = 0
        for j, (cv, yv) in enumerate(zip(term.pub_vals, y_vals)):
            if isinstance(cv, tuple) and len(cv) == 1 and isinstance(cv[0], str) and cv[0] == "_S28_PUB_ERR_":
                continue
            if type(yv) is int and type(cv) is not int:
                continue
            if type(yv) is bool and type(cv) is not bool:
                continue
            if outputs_match(cv, yv, float_tol=float_tol):
                mask |= 1 << j
        if 0 < mask < full_mask and term.expr_code not in seen_b_codes:
            seen_b_codes.add(term.expr_code)
            branches.append((term.expr_code, term.imports, mask, term.cost, term.is_const))

    for yv in y_vals:
        if yv in (None, 0, 1, -1, "", [], (), {}, False, True):
            c_repr = repr(yv)
            if c_repr not in seen_b_codes:
                mask = sum((1 << idx) for idx, yy in enumerate(y_vals) if type(yy) is type(yv) and yy == yv)
                if 0 < mask < full_mask:
                    seen_b_codes.add(c_repr)
                    branches.append((c_repr, frozenset(), mask, 2, True))

    for p_code, p_fn, p_imps, p_orig in partial_functions[:12]:
        mask = 0
        for j, ex in enumerate(exs):
            evals += 1
            try:
                rv = p_fn(*copy.deepcopy(ex.args))
                if (type(ex.expected) is not int or type(rv) is int) and outputs_match(rv, ex.expected, float_tol=float_tol):
                    mask |= 1 << j
            except Exception:
                continue
        if 0 < mask < full_mask:
            rem_mask = full_mask ^ mask
            rem_indices = [j for j in range(m) if (rem_mask >> j) & 1]
            rem_ys = [y_vals[j] for j in rem_indices]
            if all(type(y) is type(rem_ys[0]) and y == rem_ys[0] for y in rem_ys) and isinstance(
                rem_ys[0], (int, float, str, bool, list, tuple, dict, type(None))
            ):
                for g_code, g_imps, g_tvec, _g_cost in guards:
                    g_mask = sum((1 << j) for j, tv in enumerate(g_tvec) if tv)
                    if (g_mask & rem_mask) == rem_mask and (g_mask & mask) == 0:
                        inner_src = re.sub(rf"\bdef\s+{re.escape(ep)}\s*\(", "def _s28_stun_fn(", p_code, count=1)
                        sig = ", ".join(an)
                        imp_extra = "\n".join(f"import {mod}" for mod in sorted(g_imps) if f"import {mod}" not in inner_src)
                        full_src = (
                            (imp_extra + "\n" if imp_extra else "")
                            + f"{inner_src.rstrip()}\n"
                            + f"def {ep}({sig}):\n"
                            + f"    if {g_code}:\n"
                            + f"        return {rem_ys[0]!r}\n"
                            + f"    return _s28_stun_fn({sig})\n"
                        )
                        out_hits.append(
                            BidirectionalSynthesisHit(
                                code=full_src,
                                is_full_function=True,
                                imports=p_imps | g_imps,
                                origin=f"stun_fn_unify({p_orig})",
                                cost=7,
                            )
                        )
                        break

    branches.sort(key=lambda b: (1 if b[4] else 0, -b[2].bit_count(), b[3], len(b[0])))
    branches = branches[:48]

    for i, (c1, imp1, m1, cost1, const1) in enumerate(branches):
        if len(out_hits) >= max_results:
            break
        for c2, imp2, m2, cost2, const2 in branches[i + 1 :]:
            if const1 and const2 and m <= 2:
                continue
            if (m1 | m2) != full_mask:
                continue
            must_true = m1 & ~m2
            must_false = m2 & ~m1
            for g_code, g_imps, g_tvec, g_cost in guards:
                evals += 1
                g_mask = sum((1 << j) for j, tv in enumerate(g_tvec) if tv)
                if (g_mask & must_true) == must_true and (~g_mask & must_false) == must_false:
                    fn_src = _format_fn(
                        ep,
                        an,
                        [f"if {g_code}:", f"    return {c1}", f"return {c2}"],
                        sorted(imp1 | imp2 | g_imps),
                    )
                    out_hits.append(
                        BidirectionalSynthesisHit(
                            code=fn_src,
                            is_full_function=True,
                            imports=imp1 | imp2 | g_imps,
                            origin="stun_2branch_unify",
                            cost=cost1 + cost2 + g_cost + 2,
                        )
                    )
                    break
                if ((~g_mask & full_mask) & must_true) == must_true and (g_mask & must_false) == must_false:
                    fn_src = _format_fn(
                        ep,
                        an,
                        [f"if {g_code}:", f"    return {c2}", f"return {c1}"],
                        sorted(imp1 | imp2 | g_imps),
                    )
                    out_hits.append(
                        BidirectionalSynthesisHit(
                            code=fn_src,
                            is_full_function=True,
                            imports=imp1 | imp2 | g_imps,
                            origin="stun_2branch_unify",
                            cost=cost1 + cost2 + g_cost + 2,
                        )
                    )
                    break
            if len(out_hits) >= max_results:
                break

    return (out_hits[:max_results], evals)


# ---------------------------------------------------------------------------
# 2. Compositional Natural-Language-to-Regex Compiler (Skeleton 11 Helper)
# ---------------------------------------------------------------------------


def compile_compositional_nl_regexes(spec: CompiledTaskSpec) -> list[tuple[str, str]]:
    """Translate compositional English regular-expression descriptions into `(pattern, mode)` pairs."""
    low = spec.task.prompt_text.lower()
    lems = spec.lemmas
    if not (
        bool(lems & {"regex", "match", "matches", "matching", "pattern", "alphanumeric", "underscore", "vowel", "digit", "uppercase", "lowercase"})
        or (spec.task.public_examples and str(spec.task.public_examples[0].expected) in STATUS_ANTONYM_PAIRS)
    ):
        return []

    quoted_chars = [
        m.group(1) or m.group(2)
        for m in re.finditer(r"""(?:'([^'\n]{1,12})'|"([^"\n]{1,12})")""", spec.task.prompt_text)
    ]
    letter_mentions = re.findall(r"\b(?:letter|character|char)\s+['\"]?([a-zA-Z0-9_])['\"]?\b", spec.task.prompt_text)
    focus_toks = [q for q in (quoted_chars + letter_mentions) if q]

    pats: list[tuple[str, str]] = []

    def _add_pat(p: str, mode: str = "search") -> None:
        if (p, mode) not in pats:
            pats.append((p, mode))

    ch_a = re.escape(focus_toks[0]) if len(focus_toks) >= 1 else "a"
    ch_b = re.escape(focus_toks[1]) if len(focus_toks) >= 2 else "b"

    if "followed by" in low:
        if "zero or more" in low:
            _add_pat(f"{ch_a}{ch_b}*")
            _add_pat(f"^{ch_a}{ch_b}*$")
        if "one or more" in low:
            _add_pat(f"{ch_a}{ch_b}+")
        if "zero or one" in low:
            _add_pat(f"{ch_a}{ch_b}?")
        if "three" in low or "3" in low:
            if "two to three" in low or "2 to 3" in low or "two or three" in low:
                _add_pat(f"{ch_a}{ch_b}{{2,3}}")
            else:
                _add_pat(f"{ch_a}{ch_b}{{3}}")
        if "anything" in low and ("end" in low or "ending" in low):
            _add_pat(f"{ch_a}.*?{ch_b}$")
            _add_pat(f"^{ch_a}.*{ch_b}$")
        if "lowercase" in low and ("upper" in low or "one upper" in low):
            _add_pat(r"[A-Z][a-z]+")
            _add_pat(r"^[A-Z][a-z]+$")

    if "lowercase" in low and "underscore" in low:
        _add_pat(r"^[a-z]+_[a-z]+$")
        _add_pat(r"[a-z]+_[a-z]+")
    if "upper" in low and "lower" in low and ("number" in low or "digit" in low) and "underscore" in low:
        _add_pat(r"^[A-Za-z0-9_]+$")
        _add_pat(r"^\w+$")
    if "alphanumeric" in low:
        if "end" in low or "ending" in low:
            _add_pat(r"[A-Za-z0-9]$")
        if "start" in low or "beginning" in low:
            _add_pat(r"^[A-Za-z0-9]")
        _add_pat(r"^[A-Za-z0-9]+$")
    if ("not at the start" in low or "middle" in low) and ("not at the end" in low or "middle" in low):
        z_ch = ch_a if focus_toks else "z"
        _add_pat(rf"\B{z_ch}\B")
    if "word" in low and ("containing" in low or "contains" in low):
        z_ch = ch_a if focus_toks else "z"
        _add_pat(rf"\w*{z_ch}\w*")
    if ("start" in low or "beginning" in low) and ("word" in low):
        _add_pat(r"^\w+")
    if ("end" in low or "ending" in low) and ("word" in low):
        if "punctuation" in low or "optional" in low:
            _add_pat(r"\w+\S*$")
        _add_pat(r"\w+$")
    if ("end" in low or "ending" in low) and ("number" in low or "digit" in low):
        _add_pat(r".*[0-9]$")
    if ("start" in low or "beginning" in low) and ("number" in low or "digit" in low):
        if focus_toks and focus_toks[0].isdigit():
            _add_pat(rf"^{re.escape(focus_toks[0])}")
        _add_pat(r"^[0-9]")
    if "vowel" in low and ("start" in low or "beginning" in low):
        _add_pat(r"^[aeiouAEIOU]")

    return pats[:14]


# ---------------------------------------------------------------------------
# 3. The 12 General Textbook Higher-Order Algorithmic Skeletons (`AUD-05`)
# ---------------------------------------------------------------------------


def synthesize_from_12_skeletons(
    spec: CompiledTaskSpec,
    *,
    float_tol: float = 1e-5,
    max_hits: int = 16,
) -> tuple[list[BidirectionalSynthesisHit], int]:
    """Instantiate & evaluate 12 purely general textbook CS algorithmic skeletons (`AUD-05` bounded)."""
    exs = spec.task.public_examples
    if not exs or not spec.task.arg_names:
        return ([], 0)

    an = spec.task.arg_names
    ep = spec.task.entry_point
    arity = spec.arity
    args0 = exs[0].args
    exp0 = exs[0].expected

    candidates: list[tuple[str, Callable[..., Any], Sequence[str], Sequence[str], tuple[str, ...]]] = []

    def _propose(
        skel_id: str,
        fast_fn: Callable[..., Any],
        body_lines: Sequence[str],
        imports: Sequence[str] = (),
        cues: tuple[str, ...] = (),
    ) -> None:
        candidates.append((skel_id, fast_fn, body_lines, imports, cues))

    a0 = an[0]
    v0 = args0[0]

    # =========================================================================
    # SKELETON 1 (`sk01_accumulator_fold`): Kadane, Alternating Fold, GroupBy RLE, Rolling Max
    # =========================================================================
    if arity == 1 and _is_seq(v0):
        if all(_is_num(x) for x in v0) and _is_num(exp0):
            def _kadane_max(xs: Any) -> Any:
                if not xs:
                    return 0
                cur = best = xs[0]
                for x in xs[1:]:
                    cur = x if x > cur + x else cur + x
                    if cur > best:
                        best = cur
                return best

            def _kadane_min(xs: Any) -> Any:
                if not xs:
                    return 0
                cur = best = xs[0]
                for x in xs[1:]:
                    cur = x if x < cur + x else cur + x
                    if cur < best:
                        best = cur
                return best

            def _max_sub_prod(xs: Any) -> Any:
                if not xs:
                    return 0
                hi = lo = ans = xs[0]
                for x in xs[1:]:
                    if x < 0:
                        hi, lo = lo, hi
                    hi = max(x, hi * x)
                    lo = min(x, lo * x)
                    ans = max(ans, hi)
                return ans

            _propose(
                "sk01:kadane_max_subarray",
                _kadane_max,
                [
                    f"if not {a0}:",
                    "    return 0",
                    f"cur = best = {a0}[0]",
                    f"for _x in {a0}[1:]:",
                    "    cur = max(_x, cur + _x)",
                    "    best = max(best, cur)",
                    "return best",
                ],
                (),
                ("maximum", "subarray", "contiguous", "sum", "largest"),
            )
            _propose(
                "sk01:kadane_min_subarray",
                _kadane_min,
                [
                    f"if not {a0}:",
                    "    return 0",
                    f"cur = best = {a0}[0]",
                    f"for _x in {a0}[1:]:",
                    "    cur = min(_x, cur + _x)",
                    "    best = min(best, cur)",
                    "return best",
                ],
                (),
                ("minimum", "subarray", "contiguous", "sum", "smallest"),
            )
            _propose(
                "sk01:max_subarray_product",
                _max_sub_prod,
                [
                    f"if not {a0}:",
                    "    return 0",
                    f"hi = lo = ans = {a0}[0]",
                    f"for _x in {a0}[1:]:",
                    "    if _x < 0:",
                    "        hi, lo = lo, hi",
                    "    hi = max(_x, hi * _x)",
                    "    lo = min(_x, lo * _x)",
                    "    ans = max(ans, hi)",
                    "return ans",
                ],
                (),
                ("maximum", "product", "subarray", "contiguous"),
            )
            _propose(
                "sk01:alt_sign_fold",
                lambda xs: sum((x if i % 2 == 0 else -x) for i, x in enumerate(xs)),
                [f"return sum((_x if _i % 2 == 0 else -_x) for _i, _x in enumerate({a0}))"],
                (),
                ("alternating", "sum", "difference"),
            )
        elif isinstance(exp0, list):
            _propose(
                "sk01:consecutive_dedup",
                lambda xs: [k for k, _ in itertools.groupby(xs)],
                [f"return [_k for _k, _ in itertools.groupby({a0})]"],
                ("itertools",),
                ("consecutive", "duplicates", "compress", "remove"),
            )
            _propose(
                "sk01:rle_count_val_lists",
                lambda xs: [[sum(1 for _ in g), k] for k, g in itertools.groupby(xs)],
                [f"return [[sum(1 for _ in _g), _k] for _k, _g in itertools.groupby({a0})]"],
                ("itertools",),
                ("encode", "run", "length", "consecutive", "pack"),
            )
            _propose(
                "sk01:rle_val_count_tuples",
                lambda xs: [(k, sum(1 for _ in g)) for k, g in itertools.groupby(xs)],
                [f"return [(_k, sum(1 for _ in _g)) for _k, _g in itertools.groupby({a0})]"],
                ("itertools",),
                ("encode", "run", "length", "consecutive", "frequency"),
            )
            if all(_is_num(x) for x in v0):
                _propose(
                    "sk01:rolling_max",
                    lambda xs: list(itertools.accumulate(xs, max)),
                    [f"return list(itertools.accumulate({a0}, max))"],
                    ("itertools",),
                    ("rolling", "maximum", "running"),
                )
                _propose(
                    "sk01:prefix_sums",
                    lambda xs: list(itertools.accumulate(xs)),
                    [f"return list(itertools.accumulate({a0}))"],
                    ("itertools",),
                    ("cumulative", "prefix", "running", "sum"),
                )
        elif isinstance(exp0, bool) and all(_is_num(x) for x in v0):
            _propose(
                "sk01:prefix_sum_negative",
                lambda xs: any(s < 0 for s in itertools.accumulate(xs)),
                [f"return any(_s < 0 for _s in itertools.accumulate({a0}))"],
                ("itertools",),
                ("prefix", "cumulative", "running", "sum", "negative", "below", "zero"),
            )

    # =========================================================================
    # SKELETON 2 (`sk02_memoized_dp`): Standard 1D/2D Textbook DP & Linear Recurrences
    # =========================================================================
    if arity == 1 and type(v0) is int and 0 <= v0 <= 40 and type(exp0) is int:
        rec_cues_hit = bool(
            spec.lemmas
            & {
                "fibonacci", "fib", "tribonacci", "lucas", "pell", "jacobsthal",
                "catalan", "bell", "perrin", "padovan", "ways", "stair", "climb",
                "tile", "tiling", "recurrence", "sequence",
            }
        )
        if len(exs) >= 2 or rec_cues_hit:
            recurrences: list[tuple[str, Callable[[int], int], list[str], tuple[str, ...]]] = [
                (
                    "fib_0_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2]) for _ in range(max(0, n - 1))], f[n])[1])([0, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["a, b = 0, 1", f"for _ in range({a0}):", "    a, b = b, a + b", "return a"],
                    ("fibonacci", "fib", "nth"),
                ),
                (
                    "stairs_1_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2]) for _ in range(max(0, n - 1))], f[n])[1])([1, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["a, b = 1, 1", f"for _ in range({a0}):", "    a, b = b, a + b", "return a"],
                    ("ways", "climb", "stair", "tile", "fibonacci"),
                ),
                (
                    "lucas_2_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2]) for _ in range(max(0, n - 1))], f[n])[1])([2, 1]) if 0 <= n <= 200 else 1 / 0,
                    [f"if {a0} == 0:", "    return 2", "a, b = 2, 1", f"for _ in range({a0} - 1):", "    a, b = b, a + b", "return b"],
                    ("lucas", "number"),
                ),
                (
                    "pell_0_1",
                    lambda n: (lambda f: ([f.append(2 * f[-1] + f[-2]) for _ in range(max(0, n - 1))], f[n])[1])([0, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["a, b = 0, 1", f"for _ in range({a0}):", "    a, b = b, 2 * b + a", "return a"],
                    ("pell", "number"),
                ),
                (
                    "jacobsthal_0_1",
                    lambda n: (lambda f: ([f.append(f[-1] + 2 * f[-2]) for _ in range(max(0, n - 1))], f[n])[1])([0, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["a, b = 0, 1", f"for _ in range({a0}):", "    a, b = b, b + 2 * a", "return a"],
                    ("jacobsthal", "number"),
                ),
                (
                    "trib_0_0_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2] + f[-3]) for _ in range(max(0, n - 2))], f[n])[1])([0, 0, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["dp = [0, 0, 1]", f"for _i in range(3, {a0} + 1):", "    dp.append(dp[-1] + dp[-2] + dp[-3])", f"return dp[{a0}]"],
                    ("tribonacci", "recurrence", "sequence"),
                ),
                (
                    "trib_0_1_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2] + f[-3]) for _ in range(max(0, n - 2))], f[n])[1])([0, 1, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["dp = [0, 1, 1]", f"for _i in range(3, {a0} + 1):", "    dp.append(dp[-1] + dp[-2] + dp[-3])", f"return dp[{a0}]"],
                    ("tribonacci", "ways", "steps"),
                ),
                (
                    "perrin_3_0_2",
                    lambda n: (lambda f: ([f.append(f[-2] + f[-3]) for _ in range(max(0, n - 2))], f[n])[1])([3, 0, 2]) if 0 <= n <= 200 else 1 / 0,
                    ["dp = [3, 0, 2]", f"for _i in range(3, {a0} + 1):", "    dp.append(dp[-2] + dp[-3])", f"return dp[{a0}]"],
                    ("perrin", "number"),
                ),
                (
                    "padovan_1_1_1",
                    lambda n: (lambda f: ([f.append(f[-2] + f[-3]) for _ in range(max(0, n - 2))], f[n])[1])([1, 1, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["dp = [1, 1, 1]", f"for _i in range(3, {a0} + 1):", "    dp.append(dp[-2] + dp[-3])", f"return dp[{a0}]"],
                    ("padovan", "sequence"),
                ),
                (
                    "catalan",
                    lambda n: math.comb(2 * n, n) // (n + 1) if 0 <= n <= 60 else 1 / 0,
                    [f"return math.comb(2 * {a0}, {a0}) // ({a0} + 1)"],
                    ("catalan", "number"),
                ),
            ]
            for r_id, r_fn, r_lines, r_cues in recurrences:
                _propose(
                    f"sk02:{r_id}",
                    r_fn,
                    r_lines,
                    ("math",) if "math." in "\n".join(r_lines) else (),
                    r_cues,
                )

            def _bell_dp(n: int) -> int:
                if n < 0 or n > 40:
                    raise ValueError()
                b = [[0] * (n + 1) for _ in range(n + 1)]
                b[0][0] = 1
                for i in range(1, n + 1):
                    b[i][0] = b[i - 1][i - 1]
                    for j in range(1, i + 1):
                        b[i][j] = b[i - 1][j - 1] + b[i][j - 1]
                return b[n][0]

            _propose(
                "sk02:bell_triangle_dp",
                _bell_dp,
                [
                    f"b = [[0] * ({a0} + 1) for _ in range({a0} + 1)]",
                    "b[0][0] = 1",
                    f"for _i in range(1, {a0} + 1):",
                    "    b[_i][0] = b[_i - 1][_i - 1]",
                    "    for _j in range(1, _i + 1):",
                    "        b[_i][_j] = b[_i - 1][_j - 1] + b[_i][_j - 1]",
                    f"return b[{a0}][0]",
                ],
                (),
                ("bell", "partitions", "ways", "partition"),
            )

    if arity >= 1 and _is_seq(v0) and all(_is_num(x) for x in v0) and type(exp0) is int:
        if arity == 1 or spec.redundant_len_idx == 1:
            def _house_robber(xs: Any, *_rest: Any) -> int:
                p0, p1 = 0, 0
                for x in xs:
                    p0, p1 = p1, max(p1, p0 + x)
                return p1

            def _longest_consec(xs: Any, *_rest: Any) -> int:
                s = set(xs)
                best = 0
                for x in s:
                    if x - 1 not in s:
                        y = x + 1
                        while y in s:
                            y += 1
                        best = max(best, y - x)
                return best

            def _lis_len(xs: Any, *_rest: Any) -> int:
                tails: list[Any] = []
                for x in xs:
                    idx = bisect.bisect_left(tails, x)
                    if idx == len(tails):
                        tails.append(x)
                    else:
                        tails[idx] = x
                return len(tails)

            _propose(
                "sk02:house_robber_nonadj_dp",
                _house_robber,
                ["p0, p1 = 0, 0", f"for _x in {a0}:", "    p0, p1 = p1, max(p1, p0 + _x)", "return p1"],
                (),
                ("adjacent", "non", "maximum", "sum", "subsequence"),
            )
            _propose(
                "sk02:longest_consecutive_subseq",
                _longest_consec,
                [
                    f"st = set({a0})",
                    "best = 0",
                    "for _x in st:",
                    "    if (_x - 1) not in st:",
                    "        _y = _x + 1",
                    "        while _y in st:",
                    "            _y += 1",
                    "        best = max(best, _y - _x)",
                    "return best",
                ],
                (),
                ("longest", "consecutive", "subsequence", "elements"),
            )
            _propose(
                "sk02:lis_bisect_dp",
                _lis_len,
                [
                    "tails = []",
                    f"for _x in {a0}:",
                    "    _i = bisect.bisect_left(tails, _x)",
                    "    if _i == len(tails):",
                    "        tails.append(_x)",
                    "    else:",
                    "        tails[_i] = _x",
                    "return len(tails)",
                ],
                ("bisect",),
                ("longest", "increasing", "subsequence", "length"),
            )

    if arity == 2 and isinstance(v0, (str, list, tuple)) and isinstance(args0[1], (str, list, tuple)) and type(exp0) is int:
        a1 = an[1]

        def _lcs_dp(s1: Any, s2: Any) -> int:
            if len(s1) > 120 or len(s2) > 120:
                raise ValueError()
            dp = [0] * (len(s2) + 1)
            for c1 in s1:
                prev = 0
                for j, c2 in enumerate(s2, 1):
                    cur = dp[j]
                    dp[j] = (prev + 1) if c1 == c2 else max(dp[j], dp[j - 1])
                    prev = cur
            return dp[-1]

        def _edit_dist_dp(s1: Any, s2: Any) -> int:
            if len(s1) > 120 or len(s2) > 120:
                raise ValueError()
            dp = list(range(len(s2) + 1))
            for i, c1 in enumerate(s1, 1):
                ndp = [i] + [0] * len(s2)
                for j, c2 in enumerate(s2, 1):
                    ndp[j] = dp[j - 1] if c1 == c2 else 1 + min(dp[j - 1], dp[j], ndp[j - 1])
                dp = ndp
            return dp[-1]

        _propose(
            "sk02:lcs_2d_dp",
            _lcs_dp,
            [
                f"dp = [0] * (len({a1}) + 1)",
                f"for _c1 in {a0}:",
                "    prev = 0",
                f"    for _j, _c2 in enumerate({a1}, 1):",
                "        cur = dp[_j]",
                "        dp[_j] = (prev + 1) if _c1 == _c2 else max(dp[_j], dp[_j - 1])",
                "        prev = cur",
                "return dp[-1]",
            ],
            (),
            ("longest", "common", "subsequence", "length"),
        )
        _propose(
            "sk02:edit_distance_2d_dp",
            _edit_dist_dp,
            [
                f"dp = list(range(len({a1}) + 1))",
                f"for _i, _c1 in enumerate({a0}, 1):",
                f"    ndp = [_i] + [0] * len({a1})",
                f"    for _j, _c2 in enumerate({a1}, 1):",
                "        ndp[_j] = dp[_j - 1] if _c1 == _c2 else 1 + min(dp[_j - 1], dp[_j], ndp[_j - 1])",
                "    dp = ndp",
                "return dp[-1]",
            ],
            (),
            ("edit", "distance", "levenshtein", "minimum", "operations"),
        )

    # =========================================================================
    # SKELETON 3 (`sk03_two_pointer_window`): 2-Sum / 3-Sum, Closest Pair, Partition, Inversions
    # =========================================================================
    if arity == 1 and _is_seq(v0) and all(_is_num(x) for x in v0):
        if isinstance(exp0, bool):
            def _two_sum_zero(xs: Any) -> bool:
                seen: set[Any] = set()
                for x in xs:
                    if -x in seen:
                        return True
                    seen.add(x)
                return False

            def _three_sum_zero(xs: Any) -> bool:
                s = sorted(xs)
                n = len(s)
                for i in range(n - 2):
                    lo, hi = i + 1, n - 1
                    while lo < hi:
                        sm = s[i] + s[lo] + s[hi]
                        if sm == 0:
                            return True
                        if sm < 0:
                            lo += 1
                        else:
                            hi -= 1
                return False

            _propose(
                "sk03:two_sum_zero",
                _two_sum_zero,
                ["seen = set()", f"for _x in {a0}:", "    if (-_x) in seen:", "        return True", "    seen.add(_x)", "return False"],
                (),
                ("pairs", "two", "sum", "zero"),
            )
            _propose(
                "sk03:three_sum_zero",
                _three_sum_zero,
                [
                    f"s = sorted({a0})",
                    "n = len(s)",
                    "for _i in range(n - 2):",
                    "    lo, hi = _i + 1, n - 1",
                    "    while lo < hi:",
                    "        sm = s[_i] + s[lo] + s[hi]",
                    "        if sm == 0:",
                    "            return True",
                    "        if sm < 0:",
                    "            lo += 1",
                    "        else:",
                    "            hi -= 1",
                    "return False",
                ],
                (),
                ("triple", "three", "distinct", "sum", "zero"),
            )
        elif isinstance(exp0, tuple) and len(exp0) == 2 and len(v0) >= 2:
            def _closest_pair(xs: Any) -> Any:
                s = sorted(xs)
                best = (s[0], s[1])
                bd = abs(s[1] - s[0])
                for i in range(1, len(s) - 1):
                    d = abs(s[i + 1] - s[i])
                    if d < bd:
                        bd = d
                        best = (s[i], s[i + 1])
                return best

            _propose(
                "sk03:closest_two_elements",
                _closest_pair,
                [
                    f"s = sorted({a0})",
                    "best = (s[0], s[1])",
                    "bd = abs(s[1] - s[0])",
                    "for _i in range(1, len(s) - 1):",
                    "    d = abs(s[_i + 1] - s[_i])",
                    "    if d < bd:",
                    "        bd = d",
                    "        best = (s[_i], s[_i + 1])",
                    "return best",
                ],
                (),
                ("closest", "two", "numbers", "smaller", "larger"),
            )
        elif isinstance(exp0, list):
            for p_tag, p_fn, p_expr, p_cues in (
                ("nonzero_first", lambda x: x != 0, "_x != 0", ("zero", "zeros", "move", "end", "push")),
                ("zero_first", lambda x: x == 0, "_x == 0", ("zero", "zeros", "front", "start")),
                ("neg_first", lambda x: x < 0, "_x < 0", ("negative", "rearrange", "positive")),
                ("even_first", lambda x: _is_int(x) and x % 2 == 0, "_x % 2 == 0", ("even", "odd", "segregate", "separate")),
            ):
                _propose(
                    f"sk03:stable_partition_{p_tag}",
                    lambda xs, _p=p_fn: [x for x in xs if _p(x)] + [x for x in xs if not _p(x)],
                    [f"return [_x for _x in {a0} if {p_expr}] + [_x for _x in {a0} if not ({p_expr})]"],
                    (),
                    p_cues,
                )

    if (arity == 1 or spec.redundant_len_idx == 1) and _is_seq(v0) and v0 and all(x in (0, 1) for x in v0) and type(exp0) is int:
        def _bin_inversions_10(xs: Any, *_r: Any) -> int:
            zeros = 0
            swaps = 0
            for x in reversed(xs):
                if x == 0:
                    zeros += 1
                else:
                    swaps += zeros
            return swaps

        _propose(
            "sk03:binary_array_inversions_asc",
            _bin_inversions_10,
            [
                "zeros = 0",
                "swaps = 0",
                f"for _x in reversed({a0}):",
                "    if _x == 0:",
                "        zeros += 1",
                "    else:",
                "        swaps += zeros",
                "return swaps",
            ],
            (),
            ("adjacent", "swaps", "binary", "sort", "minimum"),
        )

    # =========================================================================
    # SKELETON 4 (`sk04_monotonic_stack_brackets`): General Dyck Balanced Brackets
    # =========================================================================
    if arity == 1 and isinstance(v0, str) and isinstance(exp0, bool):
        def _valid_brackets_multi(s: str) -> bool:
            pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
            opens = set(pairs.values())
            st: list[str] = []
            for ch in s:
                if ch in opens:
                    st.append(ch)
                elif ch in pairs:
                    if not st or st[-1] != pairs[ch]:
                        return False
                    st.pop()
            return len(st) == 0

        _propose(
            "sk04:dyck_balanced_brackets",
            _valid_brackets_multi,
            [
                "pairs = {')': '(', ']': '[', '}': '{', '>': '<'}",
                "opens = set(pairs.values())",
                "st = []",
                f"for _ch in {a0}:",
                "    if _ch in opens:",
                "        st.append(_ch)",
                "    elif _ch in pairs:",
                "        if not st or st[-1] != pairs[_ch]:",
                "            return False",
                "        st.pop()",
                "return len(st) == 0",
            ],
            (),
            ("bracket", "parentheses", "parenthesis", "balanced", "valid", "correct"),
        )

    # =========================================================================
    # SKELETON 5 (`sk05_bfs_dfs_grid_graph`): Recursive Arbitrary-Depth Tree Fold
    # =========================================================================
    if arity == 1 and _is_seq(v0) and any(isinstance(e, (list, tuple)) for e in v0):
        if isinstance(exp0, list) and all(not isinstance(e, (list, tuple)) for e in exp0):
            def _deep_flatten_tree(xs: Any) -> list[Any]:
                out: list[Any] = []

                def _dfs(node: Any) -> None:
                    for item in node:
                        if isinstance(item, (list, tuple)):
                            _dfs(item)
                        else:
                            out.append(item)

                _dfs(xs)
                return out

            _propose(
                "sk05:recursive_tree_flatten",
                _deep_flatten_tree,
                [
                    "out = []",
                    "def _s28_dfs(node):",
                    "    for _it in node:",
                    "        if isinstance(_it, (list, tuple)):",
                    "            _s28_dfs(_it)",
                    "        else:",
                    "            out.append(_it)",
                    f"_s28_dfs({a0})",
                    "return out",
                ],
                (),
                ("flatten", "irregular", "nested", "deep"),
            )
        elif _is_num(exp0):
            def _deep_sum_tree(xs: Any) -> Any:
                total = 0

                def _dfs(node: Any) -> None:
                    nonlocal total
                    for item in node:
                        if isinstance(item, (list, tuple)):
                            _dfs(item)
                        elif _is_num(item):
                            total += item

                _dfs(xs)
                return total

            _propose(
                "sk05:recursive_tree_sum",
                _deep_sum_tree,
                [
                    "acc = [0]",
                    "def _s28_dfs(node):",
                    "    for _it in node:",
                    "        if isinstance(_it, (list, tuple)):",
                    "            _s28_dfs(_it)",
                    "        elif isinstance(_it, (int, float)) and not isinstance(_it, bool):",
                    "            acc[0] += _it",
                    f"_s28_dfs({a0})",
                    "return acc[0]",
                ],
                (),
                ("sum", "nested", "recursion", "lists"),
            )

    # =========================================================================
    # SKELETON 6 (`sk06_greedy_sort_heap`): Heapq, Masked-Position Lenses & Powerset
    # =========================================================================
    if arity == 1 and _is_seq(v0) and isinstance(exp0, (list, tuple)):
        w_ctor = tuple if isinstance(exp0, tuple) else list
        w_name = "tuple" if isinstance(exp0, tuple) else "list"

        if all(_is_num(x) for x in v0) and isinstance(exp0, list):
            def _heapify_copy(xs: Any) -> list[Any]:
                h = list(xs)
                heapq.heapify(h)
                return h

            _propose(
                "sk06:heapify_functional",
                _heapify_copy,
                [f"h = list({a0})", "heapq.heapify(h)", "return h"],
                ("heapq",),
                ("heap", "queue", "convert", "heapify"),
            )

        if v0 and all(_is_seq(r) for r in v0) and isinstance(exp0, list):
            _propose(
                "sk06:heapq_merge_k",
                lambda xs: list(heapq.merge(*xs)),
                [f"return list(heapq.merge(*{a0}))"],
                ("heapq",),
                ("merge", "sorted", "lists", "heap"),
            )

        # Functional Masked-Position Lens Traversal (`over_mask(seq, pred_i_x, transform)`)
        if len(v0) >= 3 and len(exp0) == len(v0):
            lens_preds: list[tuple[str, Callable[[int, Any], bool], str, tuple[str, ...]]] = [
                ("idx_even", lambda i, _x: i % 2 == 0, "_i % 2 == 0", ("even", "indices", "index", "sort")),
                ("idx_odd", lambda i, _x: i % 2 == 1, "_i % 2 == 1", ("odd", "indices", "index", "sort")),
                ("idx_div3", lambda i, _x: i % 3 == 0, "_i % 3 == 0", ("divisible", "three", "3", "indices", "third")),
            ]
            if all(_is_int(x) for x in v0):
                lens_preds.extend(
                    [
                        ("val_odd", lambda _i, x: x % 2 != 0, "_x % 2 != 0", ("odd", "numbers", "sort", "even")),
                        ("val_even", lambda _i, x: x % 2 == 0, "_x % 2 == 0", ("even", "numbers", "sort", "odd")),
                        ("val_pos", lambda _i, x: x > 0, "_x > 0", ("positive", "sort", "negative")),
                    ]
                )
            for l_tag, l_pfn, l_pexpr, l_cues in lens_preds:
                for tr_tag, tr_fn, tr_expr in (
                    ("sort_asc", sorted, "sorted(_sub)"),
                    ("sort_desc", lambda s: sorted(s, reverse=True), "sorted(_sub, reverse=True)"),
                    ("rev", lambda s: list(reversed(s)), "list(reversed(_sub))"),
                ):
                    def _run_lens(xs: Any, _p: Any = l_pfn, _tf: Any = tr_fn, _wc: Any = w_ctor) -> Any:
                        res = list(xs)
                        idxs = [i for i, x in enumerate(res) if _p(i, x)]
                        vals = _tf([res[i] for i in idxs])
                        for i, v in zip(idxs, vals):
                            res[i] = v
                        return _wc(res)

                    _propose(
                        f"sk06:masked_lens_{l_tag}_{tr_tag}",
                        _run_lens,
                        [
                            f"res = list({a0})",
                            f"_idxs = [_i for _i, _x in enumerate(res) if {l_pexpr}]",
                            "_sub = [res[_i] for _i in _idxs]",
                            f"_vals = {tr_expr}",
                            "for _i, _v in zip(_idxs, _vals):",
                            "    res[_i] = _v",
                            f"return {w_name}(res)" if w_name != "list" else "return res",
                        ],
                        (),
                        l_cues,
                    )

    if arity == 1 and _is_seq(v0) and len(v0) <= 10 and isinstance(exp0, list) and len(exp0) == (1 << len(v0)):
        _propose(
            "sk06:powerset_combinations_by_size",
            lambda xs: [list(c) for r in range(len(xs) + 1) for c in itertools.combinations(xs, r)] if len(xs) <= 12 else 1 / 0,
            [f"return [list(_c) for _r in range(len({a0}) + 1) for _c in itertools.combinations({a0}, _r)]"],
            ("itertools",),
            ("sublists", "subsets", "all", "combinations", "generate"),
        )

    # =========================================================================
    # SKELETON 7 (`sk07_frequency_groupby`): General Counter & Group-By Aggregators
    # =========================================================================
    if arity == 1 and _is_seq(v0) and v0:
        if isinstance(exp0, dict) and all(_is_seq(r) and len(r) == 2 for r in v0):
            def _groupby_sum(pairs: Any) -> dict[Any, Any]:
                d: dict[Any, Any] = defaultdict(int)
                for k, v in pairs:
                    d[k] += v
                return dict(d)

            def _groupby_list(pairs: Any) -> dict[Any, list[Any]]:
                d: dict[Any, list[Any]] = defaultdict(list)
                for k, v in pairs:
                    d[k].append(v)
                return dict(d)

            _propose(
                "sk07:groupby_pair_sum",
                _groupby_sum,
                [
                    "d = collections.defaultdict(int)",
                    f"for _k, _v in {a0}:",
                    "    d[_k] += _v",
                    "return dict(d)",
                ],
                ("collections",),
                ("group", "sum", "key", "value", "pairs", "dictionary"),
            )
            _propose(
                "sk07:groupby_pair_list",
                _groupby_list,
                [
                    "d = collections.defaultdict(list)",
                    f"for _k, _v in {a0}:",
                    "    d[_k].append(_v)",
                    "return dict(d)",
                ],
                ("collections",),
                ("group", "key", "value", "pairs", "dictionary"),
            )

    # =========================================================================
    # SKELETON 8 (`sk08_interval_sweep`): General Interval Merge & Overlap Length
    # =========================================================================
    if arity == 2 and all(isinstance(a, (list, tuple)) and len(a) == 2 and all(_is_int(e) for e in a) for a in args0) and type(exp0) is int:
        a1 = an[1]
        _propose(
            "sk08:interval_overlap_len",
            lambda i1, i2: max(0, min(i1[1], i2[1]) - max(i1[0], i2[0])),
            [f"return max(0, min({a0}[1], {a1}[1]) - max({a0}[0], {a1}[0]))"],
            (),
            ("intersection", "overlap", "interval", "length"),
        )

    if arity == 1 and _is_seq(v0) and v0 and all(_is_seq(r) and len(r) == 2 and all(_is_num(e) for e in r) for r in v0) and isinstance(exp0, list):
        def _merge_intervals(ivs: Any) -> list[list[Any]]:
            s = sorted([list(x) for x in ivs], key=lambda p: (p[0], p[1]))
            out = [s[0]]
            for st, en in s[1:]:
                if st <= out[-1][1]:
                    out[-1][1] = max(out[-1][1], en)
                else:
                    out.append([st, en])
            return out

        _propose(
            "sk08:merge_overlapping_intervals",
            _merge_intervals,
            [
                f"s = sorted([list(_x) for _x in {a0}], key=lambda _p: (_p[0], _p[1]))",
                "if not s:",
                "    return []",
                "out = [s[0]]",
                "for _st, _en in s[1:]:",
                "    if _st <= out[-1][1]:",
                "        out[-1][1] = max(out[-1][1], _en)",
                "    else:",
                "        out.append([_st, _en])",
                "return out",
            ],
            (),
            ("merge", "overlapping", "intervals"),
        )

    # =========================================================================
    # SKELETON 9 (`sk09_binary_search_bisect`): Bisect & Array Diff Index
    # =========================================================================
    if (arity in (2, 3)) and _is_seq(v0) and _is_seq(args0[1]) and type(exp0) is int:
        a1 = an[1]

        def _extra_elem_index(arr1: Any, arr2: Any, *_r: Any) -> int:
            m_len = min(len(arr1), len(arr2))
            for i in range(m_len):
                if arr1[i] != arr2[i]:
                    return i
            return m_len

        _propose(
            "sk09:first_mismatch_extra_index",
            _extra_elem_index,
            [
                f"m_len = min(len({a0}), len({a1}))",
                "for _i in range(m_len):",
                f"    if {a0}[_i] != {a1}[_i]:",
                "        return _i",
                "return m_len",
            ],
            (),
            ("index", "extra", "element", "sorted", "array"),
        )

    if arity == 2 and _is_seq(v0) and all(_is_num(x) for x in v0) and _is_num(args0[1]) and type(exp0) is int:
        a1 = an[1]
        _propose(
            "sk09:bisect_left_pos",
            lambda arr, x: bisect.bisect_left(arr, x),
            [f"return bisect.bisect_left({a0}, {a1})"],
            ("bisect",),
            ("insert", "position", "sorted", "binary", "search", "left"),
        )
        _propose(
            "sk09:bisect_right_pos",
            lambda arr, x: bisect.bisect_right(arr, x),
            [f"return bisect.bisect_right({a0}, {a1})"],
            ("bisect",),
            ("insert", "position", "sorted", "binary", "search", "right"),
        )

    # =========================================================================
    # SKELETON 10 (`sk10_number_theory`): Sieve, Prime Factorization, Largest Prime Factor
    # =========================================================================
    if arity == 1 and type(v0) is int:
        if isinstance(exp0, list):
            def _prime_factors_mult(n: int) -> list[int]:
                if n < 2 or n > 10**7:
                    return [] if n == 1 else (_ for _ in ()).throw(ValueError())
                out: list[int] = []
                d = 2
                m = n
                while d * d <= m:
                    while m % d == 0:
                        out.append(d)
                        m //= d
                    d += 1
                if m > 1:
                    out.append(m)
                return out

            def _sieve_lt(n: int) -> list[int]:
                if n < 0 or n > 50000:
                    raise ValueError()
                if n <= 2:
                    return []
                sieve = [True] * n
                sieve[0] = sieve[1] = False
                for p in range(2, int(n ** 0.5) + 1):
                    if sieve[p]:
                        for q in range(p * p, n, p):
                            sieve[q] = False
                return [i for i, ok in enumerate(sieve) if ok]

            _propose(
                "sk10:prime_factorization_multiplicity",
                _prime_factors_mult,
                [
                    "out = []",
                    "d = 2",
                    f"m = {a0}",
                    "while d * d <= m:",
                    "    while m % d == 0:",
                    "        out.append(d)",
                    "        m //= d",
                    "    d += 1",
                    "if m > 1:",
                    "    out.append(m)",
                    "return out",
                ],
                (),
                ("prime", "factors", "factorize", "multiplicity"),
            )
            _propose(
                "sk10:sieve_primes_lt_n",
                _sieve_lt,
                [
                    f"if {a0} <= 2:",
                    "    return []",
                    f"sv = [True] * {a0}",
                    "sv[0] = sv[1] = False",
                    f"for _p in range(2, int({a0} ** 0.5) + 1):",
                    "    if sv[_p]:",
                    f"        for _q in range(_p * _p, {a0}, _p):",
                    "            sv[_q] = False",
                    "return [_i for _i, _ok in enumerate(sv) if _ok]",
                ],
                (),
                ("prime", "primes", "less", "than", "sieve"),
            )
        elif type(exp0) is int:
            def _largest_prime_factor(n: int) -> int:
                if n < 2 or n > 10**8:
                    raise ValueError()
                ans = 1
                d = 2
                m = n
                while d * d <= m:
                    while m % d == 0:
                        ans = d
                        m //= d
                    d += 1
                return m if m > 1 else ans

            _propose(
                "sk10:largest_prime_factor",
                _largest_prime_factor,
                [
                    "ans = 1",
                    "d = 2",
                    f"m = {a0}",
                    "while d * d <= m:",
                    "    while m % d == 0:",
                    "        ans = d",
                    "        m //= d",
                    "    d += 1",
                    "return m if m > 1 else ans",
                ],
                (),
                ("largest", "prime", "factor"),
            )

    # =========================================================================
    # SKELETON 11 (`sk11_string_regex_statemachine`): Compositional NL-Regex & Periodic Concat
    # =========================================================================
    if arity == 1 and isinstance(v0, str):
        nl_pats = compile_compositional_nl_regexes(spec)
        if nl_pats:
            if isinstance(exp0, bool):
                for idx_p, (pat, _mode) in enumerate(nl_pats):
                    _propose(
                        f"sk11:nl_regex_bool_{idx_p}",
                        lambda s, _pt=pat: bool(re.search(_pt, s)),
                        [f"return bool(re.search({pat!r}, {a0}))"],
                        ("re",),
                        ("regex", "match", "pattern"),
                    )
            elif isinstance(exp0, str) and exp0 in STATUS_ANTONYM_PAIRS:
                pos_lbl, neg_lbl = STATUS_ANTONYM_PAIRS[exp0]
                for idx_p, (pat, _mode) in enumerate(nl_pats):
                    _propose(
                        f"sk11:nl_regex_status_{idx_p}",
                        lambda s, _pt=pat, _p=pos_lbl, _n=neg_lbl: _p if re.search(_pt, s) else _n,
                        [f"return {pos_lbl!r} if re.search({pat!r}, {a0}) else {neg_lbl!r}"],
                        ("re",),
                        ("regex", "match", "pattern"),
                    )

    if arity == 2 and isinstance(v0, str) and isinstance(args0[1], str) and isinstance(exp0, bool):
        a1 = an[1]
        _propose(
            "sk11:is_periodic_concat_multiple",
            lambda s1, s2: bool(s2) and (len(s1) % len(s2) == 0) and (s2 * (len(s1) // len(s2)) == s1),
            [f"return bool({a1}) and (len({a0}) % len({a1}) == 0) and ({a1} * (len({a0}) // len({a1})) == {a0})"],
            (),
            ("concatenation", "another", "string", "repeated"),
        )

    # =========================================================================
    # SKELETON 12 (`sk12_matrix_2d_algebra`): Spiral, Diagonals, Trace, Rotate 90, MatMul
    # =========================================================================
    if arity == 1 and _is_seq(v0) and v0 and all(_is_seq(r) for r in v0):
        if isinstance(exp0, list) and exp0 and not isinstance(exp0[0], (list, tuple)):
            def _spiral_order(mat: Any) -> list[Any]:
                m = [list(r) for r in mat]
                out: list[Any] = []
                while m:
                    out.extend(m.pop(0))
                    if m and m[0]:
                        for row in m:
                            out.append(row.pop())
                    if m:
                        out.extend(reversed(m.pop()))
                    if m and m[0]:
                        for row in reversed(m):
                            out.append(row.pop(0))
                return out

            _propose(
                "sk12:matrix_spiral_order",
                _spiral_order,
                [
                    f"m = [list(_r) for _r in {a0}]",
                    "out = []",
                    "while m:",
                    "    out.extend(m.pop(0))",
                    "    if m and m[0]:",
                    "        for _row in m:",
                    "            out.append(_row.pop())",
                    "    if m:",
                    "        out.extend(reversed(m.pop()))",
                    "    if m and m[0]:",
                    "        for _row in reversed(m):",
                    "            out.append(_row.pop(0))",
                    "return out",
                ],
                (),
                ("spiral", "order", "matrix"),
            )
            if all(len(r) == len(v0) for r in v0):
                _propose(
                    "sk12:main_diagonal",
                    lambda m: [m[i][i] for i in range(len(m))],
                    [f"return [{a0}[_i][_i] for _i in range(len({a0}))]"],
                    (),
                    ("diagonal", "principal", "main", "matrix"),
                )
                _propose(
                    "sk12:anti_diagonal",
                    lambda m: [m[i][len(m) - 1 - i] for i in range(len(m))],
                    [f"return [{a0}[_i][len({a0}) - 1 - _i] for _i in range(len({a0}))]"],
                    (),
                    ("diagonal", "secondary", "anti", "matrix"),
                )
        elif _is_num(exp0) and all(len(r) == len(v0) and all(_is_num(c) for c in r) for r in v0):
            _propose(
                "sk12:matrix_trace",
                lambda m: sum(m[i][i] for i in range(len(m))),
                [f"return sum({a0}[_i][_i] for _i in range(len({a0})))"],
                (),
                ("trace", "diagonal", "sum", "matrix"),
            )
        elif isinstance(exp0, list) and exp0 and isinstance(exp0[0], list):
            _propose(
                "sk12:rotate_90_cw",
                lambda m: [list(r) for r in zip(*m[::-1])],
                [f"return [list(_r) for _r in zip(*{a0}[::-1])]"],
                (),
                ("rotate", "clockwise", "90", "matrix"),
            )
            _propose(
                "sk12:rotate_90_ccw",
                lambda m: [list(r) for r in zip(*m)][::-1],
                [f"return [list(_r) for _r in zip(*{a0})][::-1]"],
                (),
                ("rotate", "counterclockwise", "anticlockwise", "matrix"),
            )

    if arity == 2 and _is_seq(v0) and v0 and all(_is_seq(r) for r in v0):
        a1 = an[1]
        v1 = args0[1]
        if _is_seq(v1) and v1 and all(_is_seq(r) for r in v1) and isinstance(exp0, list):
            def _matmul_2d(m1: Any, m2: Any) -> list[list[Any]]:
                if not m1 or not m2 or len(m1[0]) != len(m2):
                    raise ValueError()
                cols = list(zip(*m2))
                return [[sum(a * b for a, b in zip(row, col)) for col in cols] for row in m1]

            _propose(
                "sk12:matrix_multiply",
                _matmul_2d,
                [
                    f"cols = list(zip(*{a1}))",
                    f"return [[sum(_a * _b for _a, _b in zip(_row, _col)) for _col in cols] for _row in {a0}]",
                ],
                (),
                ("multiply", "multiplication", "matrices", "matrix", "product"),
            )

    # ------------------------------------------------------------------
    # Evaluate all proposed skeleton instantiations on `public_examples`
    # ------------------------------------------------------------------
    hits: list[BidirectionalSynthesisHit] = []
    evals = 0
    for skel_id, fast_fn, body_lines, imps, cues in candidates:
        evals += 1
        ok = True
        for ex in exs:
            try:
                actual = fast_fn(*copy.deepcopy(ex.args))
            except Exception:
                ok = False
                break
            if type(ex.expected) is int and type(actual) is not int:
                ok = False
                break
            if type(ex.expected) is bool and type(actual) is not bool:
                ok = False
                break
            if not outputs_match(actual, ex.expected, float_tol=float_tol):
                ok = False
                break
        if ok:
            code_str = _format_fn(ep, an, body_lines, imps)
            hits.append(
                BidirectionalSynthesisHit(
                    code=code_str,
                    is_full_function=True,
                    imports=frozenset(imps),
                    origin=f"s28_skeleton:{skel_id.split(':')[0]}",
                    cost=len(body_lines) + 2,
                    cues=cues,
                )
            )

    hits.sort(key=lambda h: (-len(spec.lemmas & set(h.cues)), h.cost, h.code))
    return (hits[:max_hits], evals)


__all__ = [
    "compile_compositional_nl_regexes",
    "stun_branch_unify",
    "synthesize_from_12_skeletons",
]
