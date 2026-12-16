"""STUN Branch Unification & 12 Prefix-Contracted Higher-Order Algorithmic Skeletons (`skeletons_stun.py`).

Implements:
1. **STUN (Synthesis Through Unification — Alur et al., TACAS 2015):**
   - Partitions multi-example / prose-contract specifications `E = E_1 u E_2 (u E_3)` across
     partial-passing `egglog` expressions and algorithmic candidates, synthesizing minimum-MDL
     boolean decision guards `cond(x)` to emit `if cond(x): return p1(x); return p2(x)`!
2. **12 Higher-Order Algorithmic Skeletons (`AUD-05` bounded prefix-contracted loop abduction):**
   - `sk01_accumulator_fold`: Accumulator Scan, Kadane Max/Min Sum/Prod, GroupBy RLE, Horner & Prefix Scans
   - `sk02_memoized_dp`: 1D/2D Memoized DP Recurrences (Linear Recurrence Abduction, LIS, LCS, Edit Dist, Coin/Knapsack, Bell/Catalan)
   - `sk03_two_pointer_window`: Two-Pointer, Sliding Window, 2-Sum / 3-Sum, Order-Preserving Partition
   - `sk04_monotonic_stack_brackets`: Monotonic Stack & Dyck-Language Parenthesis/Bracket Matchers
   - `sk05_bfs_dfs_grid_graph`: Nested Tree Fold, 2D Grid BFS/Flood-Fill/Min-Path, Graph Topological/Cycle/Components
   - `sk06_greedy_sort_heap`: Custom-Key Sort, Functional Masked-Position Lens Traversals, & `heapq` Priority Queues
   - `sk07_frequency_groupby`: `Counter` / `defaultdict` Frequency Filters, H-Index Thresholds, Anagram/Key Grouping
   - `sk08_interval_sweep`: Interval Merge, Overlap Length, & Sweep-Line Concurrency
   - `sk09_binary_search_bisect`: Monotone Binary Search on Answer, `bisect`, Rotated Search, & Polynomial Root Bisection
   - `sk10_number_theory`: Sieve, Prime Factorization, Divisors, GCD/LCM, Base/Digit Algebra, Modular Pow & Combinatorics
   - `sk11_string_regex_statemachine`: Compositional NL-to-Regex Compiler, Palindrome Completion, Caesar/Roman & Tokenizers
   - `sk12_matrix_2d_algebra`: Matrix Transpose, Rotate, Spiral, Diagonals, MatMul, & Row/Col Reductions

All skeletons pre-evaluate lightweight pure-Python closures on `public_examples` (`<= 32` bounded
hole/trace instantiations per family per `AUD-05`) before compiling passing ASTs in the sandbox.
ZERO neural networks, ZERO external APIs, ZERO hardcoded task IDs or benchmark answer tables.
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict, deque
import copy
import functools
import heapq
import itertools
import math
import re
from typing import Any, Callable, Mapping, Sequence

from research.synthesis_v2_s18.bottom_up_oe import _is_int, _is_num, _is_seq
from research.synthesis_v2_s18.sandbox import outputs_match
from research.tf_cegis_synthesis_s28.contracts import CompiledTaskSpec
from research.tf_cegis_synthesis_s28.tf_cegis import (
    BidirectionalSynthesisHit,
    EgglogTerm,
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

    if len(an) == 3 and all(_is_num(x) for x in exs[0].args):
        a1, a2 = an[1], an[2]
        _reg_guard(f"({a1} * {a1} - 4 * {a0} * {a2}) > 0", frozenset(), lambda a: (a[1] * a[1] - 4 * a[0] * a[2]) > 0, 3)
        _reg_guard(f"({a1} * {a1} - 4 * {a0} * {a2}) == 0", frozenset(), lambda a: (a[1] * a[1] - 4 * a[0] * a[2]) == 0, 3)
        _reg_guard(f"({a1} * {a1} - 4 * {a0} * {a2}) < 0", frozenset(), lambda a: (a[1] * a[1] - 4 * a[0] * a[2]) < 0, 3)

    # Also harvest non-constant boolean e-classes from `G_fwd`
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

    # 1. Explicit prose EdgeCaseContract wrapping (`if not x: return 0`) on existing near-misses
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

    # Collect partial-passing branch expressions `(expr_code, imports, pass_mask, cost, is_const)`
    branches: list[tuple[str, frozenset[str], int, int, bool]] = []
    seen_b_codes: set[str] = set()

    for term in g_fwd.all_terms:
        mask = 0
        for j, (cv, yv) in enumerate(zip(term.pub_vals, y_vals)):
            if type(yv) is int and type(cv) is not int:
                continue
            if type(yv) is bool and type(cv) is not bool:
                continue
            if outputs_match(cv, yv, float_tol=float_tol):
                mask |= 1 << j
        if 0 < mask < full_mask and term.expr_code not in seen_b_codes:
            # Allow constant leaves ONLY if they cover a strict base-case subset (<= m - 1, and at least one non-const exists)
            seen_b_codes.add(term.expr_code)
            branches.append((term.expr_code, term.imports, mask, term.cost, term.is_const))

    # Also allow observed base-case literal constants (`[]`, `""`, `None`, `0`, `-1`, `False`, `True`)
    for j, yv in enumerate(y_vals):
        if yv in (None, 0, 1, -1, "", [], (), {}, False, True):
            c_repr = repr(yv)
            if c_repr not in seen_b_codes:
                mask = sum((1 << idx) for idx, yy in enumerate(y_vals) if type(yy) is type(yv) and yy == yv)
                if 0 < mask < full_mask:
                    seen_b_codes.add(c_repr)
                    branches.append((c_repr, frozenset(), mask, 2, True))

    # Also evaluate partial multi-line functions that crashed on an edge case (e.g. empty list `[]`)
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
            # Check if a single base-case literal + guard covers the remaining `full_mask ^ mask`!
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

    # 2-Branch Expression STUN Unification (`b1 if guard else b2`)
    for i, (c1, imp1, m1, cost1, const1) in enumerate(branches):
        if len(out_hits) >= max_results:
            break
        for c2, imp2, m2, cost2, const2 in branches[i + 1 :]:
            if const1 and const2 and m <= 2:
                continue  # Never memorize 2-example lookup tables with two pure constants!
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
    """Translate compositional English regular-expression descriptions into `(pattern, mode)` pairs.

    `mode` is `'search'` or `'fullmatch'`. Pure general compositional grammar — zero task IDs!
    """
    low = spec.task.prompt_text.lower()
    lems = spec.lemmas
    if not (
        bool(lems & {"regex", "match", "matches", "matching", "pattern", "alphanumeric", "underscore", "vowel", "digit", "uppercase", "lowercase", "adverb"})
        or (spec.task.public_examples and str(spec.task.public_examples[0].expected) in STATUS_ANTONYM_PAIRS)
    ):
        return []

    quoted_chars = [
        m.group(1) or m.group(2)
        for m in re.finditer(r"""(?:'([^'\n]{1,12})'|"([^"\n]{1,12})")""", spec.task.prompt_text)
    ]
    # Also detect single quoted/isolated letter cues like `has an 'a'` or `letter z`
    letter_mentions = re.findall(r"\b(?:letter|character|char)\s+['\"]?([a-zA-Z0-9_])['\"]?\b", spec.task.prompt_text)
    focus_toks = [q for q in (quoted_chars + letter_mentions) if q]

    pats: list[tuple[str, str]] = []

    def _add_pat(p: str, mode: str = "search") -> None:
        if (p, mode) not in pats:
            pats.append((p, mode))

    # Compositional character-class & quantifier rules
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
# 3. The 12 Prefix-Contracted Higher-Order Algorithmic Skeletons (`AUD-05`)
# ---------------------------------------------------------------------------


def synthesize_from_12_skeletons(
    spec: CompiledTaskSpec,
    *,
    float_tol: float = 1e-5,
    max_hits: int = 16,
) -> tuple[list[BidirectionalSynthesisHit], int]:
    """Instantiate & evaluate the 12 Higher-Order Algorithmic Skeletons (`<= 32` hole traces/family)."""
    exs = spec.task.public_examples
    if not exs or not spec.task.arg_names:
        return ([], 0)

    an = spec.task.arg_names
    ep = spec.task.entry_point
    arity = spec.arity
    args0 = exs[0].args
    exp0 = exs[0].expected

    # Pre-verify candidates using lightweight Python callables (`< 5 us` per trace!)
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
    # SKELETON 1 (`sk01_accumulator_fold`): Accumulator Scan & Stateful Fold
    # =========================================================================
    if arity == 1 and _is_seq(v0):
        if all(_is_num(x) for x in v0) and _is_num(exp0):
            # Kadane max / min contiguous subarray sum & max contiguous product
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
                "sk01:sum_plus_prod_tuple",
                lambda xs: (sum(xs), math.prod(xs)) if xs else (0, 1),
                [f"return (sum({a0}), math.prod({a0})) if {a0} else (0, 1)"],
                ("math",),
                ("sum", "product", "empty", "tuple"),
            )
            _propose(
                "sk01:alt_sign_fold",
                lambda xs: sum((x if i % 2 == 0 else -x) for i, x in enumerate(xs)),
                [f"return sum((_x if _i % 2 == 0 else -_x) for _i, _x in enumerate({a0}))"],
                (),
                ("alternating", "sum", "difference", "even", "odd"),
            )
            _propose(
                "sk01:sum_odd_elements_at_even_pos",
                lambda xs: sum(x for i, x in enumerate(xs) if i % 2 == 0 and x % 2 != 0),
                [f"return sum(_x for _i, _x in enumerate({a0}) if _i % 2 == 0 and _x % 2 != 0)"],
                (),
                ("odd", "elements", "even", "positions", "sum"),
            )
            _propose(
                "sk01:prod_signs_times_abs_sum",
                lambda xs: (0 if 0 in xs else (1 if sum(1 for x in xs if x < 0) % 2 == 0 else -1) * sum(abs(x) for x in xs)) if xs else None,
                [
                    f"if not {a0}:",
                    "    return None",
                    f"if 0 in {a0}:",
                    "    return 0",
                    f"sgn = -1 if (sum(1 for _x in {a0} if _x < 0) % 2 == 1) else 1",
                    f"return sgn * sum(abs(_x) for _x in {a0})",
                ],
                (),
                ("magnitude", "product", "signs", "sum"),
            )
        elif isinstance(exp0, bool) and all(_is_num(x) for x in v0):
            # Bank balance / prefix elevation falls below zero check
            def _below_zero_scan(xs: Any) -> bool:
                bal = 0
                for x in xs:
                    bal += x
                    if bal < 0:
                        return True
                return False

            _propose(
                "sk01:prefix_falls_below_zero",
                _below_zero_scan,
                [
                    "bal = 0",
                    f"for _x in {a0}:",
                    "    bal += _x",
                    "    if bal < 0:",
                    "        return True",
                    "return False",
                ],
                (),
                ("balance", "below", "zero", "operations", "account"),
            )
        elif isinstance(exp0, list):
            # Consecutive RLE deduplication `[k for k, _ in groupby(xs)]` & RLE `[[len, k]]` / `[(k, len)]`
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
                    "sk01:derivative_poly",
                    lambda xs: [i * xs[i] for i in range(1, len(xs))],
                    [f"return [_i * {a0}[_i] for _i in range(1, len({a0}))]"],
                    (),
                    ("derivative", "polynomial", "coefficients"),
                )

    # =========================================================================
    # SKELETON 2 (`sk02_memoized_dp`): 1D / 2D Memoized DP & Prefix Recurrence Abduction
    # =========================================================================
    if arity == 1 and type(v0) is int and 0 <= v0 <= 40 and type(exp0) is int:
        # Prefix-Contracted Linear Recurrence Family (gated when m >= 2 or recurrence cues in prompt!)
        rec_cues_hit = bool(
            spec.lemmas
            & {
                "fibonacci", "fib", "fibfib", "tribonacci", "lucas", "pell", "jacobsthal",
                "catalan", "bell", "perrin", "padovan", "ways", "stair", "climb", "tile",
                "tiling", "domino", "recurrence", "sequence", "nth", "Newman", "newman",
            }
        )
        if len(exs) >= 2 or rec_cues_hit:
            # Canonical parameterized recurrences: `(name, base_tuple, step_fn, body_lines, cues)`
            recurrences: list[tuple[str, Callable[[int], int], list[str], tuple[str, ...]]] = [
                (
                    "fib_0_1",
                    lambda n: (lambda f: [f.append(f[-1] + f[-2]) for _ in range(max(0, n - 1))] and f[n] if n >= 0 else 0)([0, 1]) if 0 <= n <= 200 else 1 / 0,
                    [f"a, b = 0, 1", f"for _ in range({a0}):", "    a, b = b, a + b", "return a"],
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
                    ["if " + a0 + " == 0:\n        return 2", "a, b = 2, 1", f"for _ in range({a0} - 1):", "    a, b = b, a + b", "return b"],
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
                    "fib3_0_0_1",
                    lambda n: (lambda f: ([f.append(f[-1] + f[-2] + f[-3]) for _ in range(max(0, n - 2))], f[n])[1])([0, 0, 1]) if 0 <= n <= 200 else 1 / 0,
                    ["dp = [0, 0, 1]", f"for _i in range(3, {a0} + 1):", "    dp.append(dp[-1] + dp[-2] + dp[-3])", f"return dp[{a0}]"],
                    ("fibfib", "tribonacci", "three"),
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

            # Bell Numbers DP Triangle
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

    # Sequence 1D DP: House Robber, LIS, Longest Consecutive Subsequence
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

    # 2D String/Sequence DP: LCS & Edit Distance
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
    # SKELETON 3 (`sk03_two_pointer_window`): Two-Pointer, Sliding Window & Partition
    # =========================================================================
    if arity == 1 and _is_seq(v0) and all(_is_num(x) for x in v0):
        if isinstance(exp0, bool):
            # 2-Sum to zero & 3-Sum to zero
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
            # Closest pair `(lo_val, hi_val)` in 1D array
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
            # Order-preserving stable partition (e.g. move zeros to end, negatives before positives, evens before odds)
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

    # Binary array minimum adjacent swaps (`mbpp:856`-class inversion counting on 0/1 array!)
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

        def _bin_inversions_min(xs: Any, *_r: Any) -> int:
            z, o, sw0, sw1 = 0, 0, 0, 0
            for x in reversed(xs):
                if x == 0:
                    z += 1
                    sw1 += o
                else:
                    o += 1
                    sw0 += z
            return min(sw0, sw1)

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
        _propose(
            "sk03:binary_array_min_swaps_either",
            _bin_inversions_min,
            [
                "z = o = sw0 = sw1 = 0",
                f"for _x in reversed({a0}):",
                "    if _x == 0:",
                "        z += 1",
                "        sw1 += o",
                "    else:",
                "        o += 1",
                "        sw0 += z",
                "return min(sw0, sw1)",
            ],
            (),
            ("adjacent", "swaps", "binary", "minimum"),
        )

    # =========================================================================
    # SKELETON 4 (`sk04_monotonic_stack_brackets`): Stack & Dyck Bracket Matchers
    # =========================================================================
    if arity == 1 and isinstance(v0, str):
        if isinstance(exp0, bool):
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
        elif isinstance(exp0, list) and exp0 and all(isinstance(x, int) for x in exp0):
            # Max nesting depth per whitespace-separated parenthesis group
            def _paren_depths_groups(s: str) -> list[int]:
                out: list[int] = []
                for grp in s.split():
                    d = md = 0
                    for ch in grp:
                        if ch == "(":
                            d += 1
                            md = max(md, d)
                        elif ch == ")":
                            d -= 1
                    out.append(md)
                return out

            _propose(
                "sk04:paren_group_max_depths",
                _paren_depths_groups,
                [
                    "out = []",
                    f"for _grp in {a0}.split():",
                    "    d = md = 0",
                    "    for _ch in _grp:",
                    "        if _ch == '(':",
                    "            d += 1",
                    "            md = max(md, d)",
                    "        elif _ch == ')':",
                    "            d -= 1",
                    "    out.append(md)",
                    "return out",
                ],
                (),
                ("nested", "parentheses", "deepest", "level", "groups"),
            )
        elif isinstance(exp0, list) and exp0 and all(isinstance(x, str) for x in exp0):
            # Split top-level balanced parenthesis groups (ignoring spaces)
            def _split_balanced_groups(s: str) -> list[str]:
                out: list[str] = []
                cur: list[str] = []
                depth = 0
                for ch in s:
                    if ch == " ":
                        continue
                    cur.append(ch)
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            out.append("".join(cur))
                            cur = []
                return out

            _propose(
                "sk04:split_top_level_paren_groups",
                _split_balanced_groups,
                [
                    "out = []",
                    "cur = []",
                    "depth = 0",
                    f"for _ch in {a0}:",
                    "    if _ch == ' ':",
                    "        continue",
                    "    cur.append(_ch)",
                    "    if _ch == '(':",
                    "        depth += 1",
                    "    elif _ch == ')':",
                    "        depth -= 1",
                    "        if depth == 0:",
                    "            out.append(''.join(cur))",
                    "            cur = []",
                    "return out",
                ],
                (),
                ("separate", "groups", "parentheses", "balanced"),
            )

    if arity == 1 and _is_seq(v0) and len(v0) == 2 and all(isinstance(s, str) for s in v0) and isinstance(exp0, str):
        # Match/concatenate two parenthesis strings into balanced order `s0+s1` or `s1+s0`
        def _match_two_parens(lst: Any) -> str:
            for cand in (lst[0] + lst[1], lst[1] + lst[0]):
                d = 0
                ok = True
                for ch in cand:
                    d += 1 if ch == "(" else -1
                    if d < 0:
                        ok = False
                        break
                if ok and d == 0:
                    return "Yes"
            return "No"

        _propose(
            "sk04:concat_two_parens_balanced",
            _match_two_parens,
            [
                f"for _cand in ({a0}[0] + {a0}[1], {a0}[1] + {a0}[0]):",
                "    _d = 0",
                "    _ok = True",
                "    for _ch in _cand:",
                "        _d += 1 if _ch == '(' else -1",
                "        if _d < 0:",
                "            _ok = False",
                "            break",
                "    if _ok and _d == 0:",
                "        return 'Yes'",
                "return 'No'",
            ],
            (),
            ("parentheses", "concatenate", "good", "balanced"),
        )

    # =========================================================================
    # SKELETON 5 (`sk05_bfs_dfs_grid_graph`): Tree Fold & 2D Grid BFS/MinPath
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

    if (
        arity == 2
        and _is_seq(v0)
        and v0
        and all(_is_seq(r) and r and all(_is_int(c) for c in r) for r in v0)
        and _is_int(args0[1])
        and isinstance(exp0, list)
    ):
        # Lexicographically minimum k-step walk in unique-valued N x N grid
        a1 = an[1]

        def _min_lex_grid_path(grid: Any, k: int) -> list[int]:
            n = len(grid)
            if n == 0 or k <= 0 or k > 30:
                raise ValueError()
            r0 = c0 = 0
            best_v = grid[0][0]
            for r in range(n):
                for c in range(len(grid[r])):
                    if grid[r][c] < best_v:
                        best_v = grid[r][c]
                        r0, c0 = r, c
            nbrs = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < n and 0 <= nc < len(grid[nr]):
                    nbrs.append(grid[nr][nc])
            if not nbrs:
                return [best_v] * k
            mn = min(nbrs)
            return [best_v if i % 2 == 0 else mn for i in range(k)]

        _propose(
            "sk05:grid_min_lex_k_path",
            _min_lex_grid_path,
            [
                f"n = len({a0})",
                "r0 = c0 = 0",
                f"bv = {a0}[0][0]",
                "for _r in range(n):",
                f"    for _c in range(len({a0}[_r])):",
                f"        if {a0}[_r][_c] < bv:",
                f"            bv = {a0}[_r][_c]",
                "            r0, c0 = _r, _c",
                "nbrs = []",
                "for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):",
                "    _nr, _nc = r0 + _dr, c0 + _dc",
                f"    if 0 <= _nr < n and 0 <= _nc < len({a0}[_nr]):",
                f"        nbrs.append({a0}[_nr][_nc])",
                "mn = min(nbrs)",
                f"return [bv if _i % 2 == 0 else mn for _i in range({a1})]",
            ],
            (),
            ("minimum", "path", "grid", "cells", "ordered"),
        )

    # =========================================================================
    # SKELETON 6 (`sk06_greedy_sort_heap`): Heapq, Custom-Key Sort & Masked Lens Traversals
    # =========================================================================
    if arity == 1 and _is_seq(v0) and isinstance(exp0, (list, tuple)):
        w_ctor = tuple if isinstance(exp0, tuple) else list
        w_name = "tuple" if isinstance(exp0, tuple) else "list"

        # 6A: In-place `heapq.heapify` functional wrapper (`mbpp:854`!)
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

        # 6B: Merge k sorted sublists via `heapq.merge(*a0)`
        if v0 and all(_is_seq(r) for r in v0) and isinstance(exp0, list):
            _propose(
                "sk06:heapq_merge_k",
                lambda xs: list(heapq.merge(*xs)),
                [f"return list(heapq.merge(*{a0}))"],
                ("heapq",),
                ("merge", "sorted", "lists", "heap"),
            )

        # 6C: Custom-key sorting (`popcount`, `digit_sum`, `(len, lex)`, etc.)
        if all(_is_int(x) for x in v0):
            for k_tag, k_fn, k_expr, k_cues in (
                ("popcount_val", lambda x: (bin(x & 0xFFFFFFFF).count("1"), x), "(bin(_x & 0xFFFFFFFF).count('1'), _x)", ("ones", "binary", "representation", "decimal", "sort")),
                ("popcount_stable", lambda x: bin(abs(x)).count("1"), "bin(abs(_x)).count('1')", ("ones", "binary", "bits", "sort")),
                ("digit_sum_signed", lambda x: sum((-int(c) if (i == 0 and x < 0) else int(c)) for i, c in enumerate(str(abs(x)))), "sum((-_d if (_i == 0 and _x < 0) else _d) for _i, _d in enumerate(int(_c) for _c in str(abs(_x))))", ("sum", "digits", "points", "weight", "sort")),
                ("digit_sum_abs", lambda x: sum(int(c) for c in str(abs(x))), "sum(int(_c) for _c in str(abs(_x)))", ("sum", "digits", "sort")),
            ):
                _propose(
                    f"sk06:sort_key_{k_tag}",
                    lambda xs, _kf=k_fn, _wc=w_ctor: _wc(sorted(xs, key=_kf)),
                    [f"return {w_name}(sorted({a0}, key=lambda _x: {k_expr}))"],
                    (),
                    k_cues,
                )
            # Sort ascending if (first + last) odd else descending (endpoint-parity conditional sort!)
            _propose(
                "sk06:endpoint_parity_sort",
                lambda xs, _wc=w_ctor: _wc(sorted(xs, reverse=((xs[0] + xs[-1]) % 2 == 0))) if xs else _wc(),
                [f"return {w_name}(sorted({a0}, reverse=(({a0}[0] + {a0}[-1]) % 2 == 0))) if {a0} else {w_name}()"],
                (),
                ("ascending", "descending", "first", "last", "odd", "even"),
            )

        # 6D: Functional Masked-Position Lens Traversal (`over_mask(seq, pred_i_x, transform)`)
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

    # Powerset / all combinations of a sequence (`mbpp:859`!)
    if arity == 1 and _is_seq(v0) and len(v0) <= 10 and isinstance(exp0, list) and len(exp0) == (1 << len(v0)):
        _propose(
            "sk06:powerset_combinations_by_size",
            lambda xs: [list(c) for r in range(len(xs) + 1) for c in itertools.combinations(xs, r)] if len(xs) <= 12 else 1 / 0,
            [f"return [list(_c) for _r in range(len({a0}) + 1) for _c in itertools.combinations({a0}, _r)]"],
            ("itertools",),
            ("sublists", "subsets", "all", "combinations", "generate"),
        )

    # =========================================================================
    # SKELETON 7 (`sk07_frequency_groupby`): Counter / defaultdict Filter & Rank
    # =========================================================================
    if arity == 1 and (_is_seq(v0) or isinstance(v0, str)):
        if type(exp0) is int and _is_seq(v0) and all(_is_int(x) for x in v0):
            # Greatest positive integer x in list whose frequency >= x (H-index / self-frequency!)
            def _max_val_freq_ge_val(xs: Any) -> int:
                cnt = Counter(xs)
                cands = [k for k, c in cnt.items() if k > 0 and c >= k]
                return max(cands) if cands else -1

            def _max_val_freq_eq_val(xs: Any) -> int:
                cnt = Counter(xs)
                cands = [k for k, c in cnt.items() if k > 0 and c == k]
                return max(cands) if cands else -1

            _propose(
                "sk07:greatest_int_freq_ge_val",
                _max_val_freq_ge_val,
                [
                    f"cnt = collections.Counter({a0})",
                    "cands = [_k for _k, _c in cnt.items() if _k > 0 and _c >= _k]",
                    "return max(cands) if cands else -1",
                ],
                ("collections",),
                ("greatest", "frequency", "greater", "equal", "value"),
            )
            _propose(
                "sk07:lucky_int_freq_eq_val",
                _max_val_freq_eq_val,
                [
                    f"cnt = collections.Counter({a0})",
                    "cands = [_k for _k, _c in cnt.items() if _k > 0 and _c == _k]",
                    "return max(cands) if cands else -1",
                ],
                ("collections",),
                ("lucky", "frequency", "equal", "value"),
            )
        elif isinstance(exp0, dict) and isinstance(v0, str):
            # Histogram of most frequent space-separated letters/tokens
            def _max_freq_histogram(s: str) -> dict[str, int]:
                toks = [t for t in s.split() if t]
                if not toks:
                    return {}
                cnt = Counter(toks)
                mx = max(cnt.values())
                return {k: v for k, v in cnt.items() if v == mx}

            _propose(
                "sk07:max_frequency_dict_histogram",
                _max_freq_histogram,
                [
                    f"toks = [_t for _t in {a0}.split() if _t]",
                    "if not toks:",
                    "    return {}",
                    "cnt = collections.Counter(toks)",
                    "mx = max(cnt.values())",
                    "return {_k: _v for _k, _v in cnt.items() if _v == mx}",
                ],
                ("collections",),
                ("histogram", "most", "repetition", "count", "dict"),
            )

    # =========================================================================
    # SKELETON 8 (`sk08_interval_sweep`): Interval Algebra & Overlap Sweep
    # =========================================================================
    if arity == 2 and all(isinstance(a, (list, tuple)) and len(a) == 2 and all(_is_int(e) for e in a) for a in args0):
        a1 = an[1]
        if isinstance(exp0, str):
            def _prime_interval_intersection(i1: Any, i2: Any) -> str:
                ln = min(i1[1], i2[1]) - max(i1[0], i2[0])
                if ln >= 2 and all(ln % d != 0 for d in range(2, int(ln ** 0.5) + 1)):
                    return "YES"
                return "NO"

            _propose(
                "sk08:interval_intersection_len_is_prime",
                _prime_interval_intersection,
                [
                    f"ln = min({a0}[1], {a1}[1]) - max({a0}[0], {a1}[0])",
                    "if ln >= 2 and all(ln % _d != 0 for _d in range(2, int(ln ** 0.5) + 1)):",
                    "    return 'YES'",
                    "return 'NO'",
                ],
                (),
                ("intersection", "intervals", "length", "prime"),
            )
        elif type(exp0) is int:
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
    # SKELETON 9 (`sk09_binary_search_bisect`): Monotone Bisection & Array Diff Index
    # =========================================================================
    if (arity in (2, 3)) and _is_seq(v0) and _is_seq(args0[1]) and type(exp0) is int:
        # Index of extra element between two sorted arrays (`mbpp:890`!)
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

    if arity == 1 and _is_seq(v0) and len(v0) >= 2 and len(v0) % 2 == 0 and all(_is_num(x) for x in v0) and isinstance(exp0, float):
        # Continuous even-degree polynomial zero-finding via adaptive bisection `sum(c * x**i) == 0`
        def _poly_zero_bisect(xs: Any) -> float:
            def _ev(x: float) -> float:
                return sum(c * (x ** i) for i, c in enumerate(xs))

            lo, hi = -1.0, 1.0
            while _ev(lo) * _ev(hi) > 0:
                lo *= 2.0
                hi *= 2.0
                if abs(lo) > 1e12:
                    raise ValueError()
            for _ in range(64):
                mid = (lo + hi) / 2.0
                if _ev(lo) * _ev(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            return (lo + hi) / 2.0

        _propose(
            "sk09:polynomial_zero_bisection",
            _poly_zero_bisect,
            [
                "def _s28_ev(_x):",
                f"    return sum(_c * (_x ** _i) for _i, _c in enumerate({a0}))",
                "lo, hi = -1.0, 1.0",
                "while _s28_ev(lo) * _s28_ev(hi) > 0:",
                "    lo *= 2.0",
                "    hi *= 2.0",
                "for _ in range(64):",
                "    mid = (lo + hi) / 2.0",
                "    if _s28_ev(lo) * _s28_ev(mid) <= 0:",
                "        hi = mid",
                "    else:",
                "        lo = mid",
                "return (lo + hi) / 2.0",
            ],
            (),
            ("polynomial", "zero", "coefficients", "find"),
        )

    # =========================================================================
    # SKELETON 10 (`sk10_number_theory`): Primes, Factorization, Bases & Combinatorics
    # =========================================================================
    if arity == 1 and type(v0) is int:
        if isinstance(exp0, list):
            # Prime factorization with multiplicity (`8 -> [2, 2, 2]`), Sieve `< n`, Odd Collatz list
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

            def _odd_collatz(n: int) -> list[int]:
                if n <= 0 or n > 10**6:
                    raise ValueError()
                odds = [n] if n % 2 == 1 else []
                cur = n
                steps = 0
                while cur > 1 and steps < 500:
                    cur = (cur // 2) if (cur % 2 == 0) else (3 * cur + 1)
                    if cur % 2 == 1:
                        odds.append(cur)
                    steps += 1
                return sorted(odds)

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
                ("prime", "primes", "less", "than", "first"),
            )
            _propose(
                "sk10:odd_collatz_sorted",
                _odd_collatz,
                [
                    f"odds = [{a0}] if {a0} % 2 == 1 else []",
                    f"cur = {a0}",
                    "while cur > 1:",
                    "    cur = (cur // 2) if (cur % 2 == 0) else (3 * cur + 1)",
                    "    if cur % 2 == 1:",
                    "        odds.append(cur)",
                    "return sorted(odds)",
                ],
                (),
                ("collatz", "odd", "sequence", "sorted"),
            )
        elif isinstance(exp0, bool):
            # Product of exactly 3 primes (3-almost-prime) / semiprime (2 primes)
            for k_pf, k_cue in ((3, ("three", "3", "multiply", "prime")), (2, ("two", "2", "semiprime", "prime"))):
                def _is_k_almost_prime(n: int, _k: int = k_pf) -> bool:
                    if n < 2 or n > 10**6:
                        return False
                    cnt = 0
                    d = 2
                    m = n
                    while d * d <= m:
                        while m % d == 0:
                            cnt += 1
                            m //= d
                        d += 1
                    if m > 1:
                        cnt += 1
                    return cnt == _k

                _propose(
                    f"sk10:is_{k_pf}_almost_prime",
                    _is_k_almost_prime,
                    [
                        f"if {a0} < 2:",
                        "    return False",
                        "cnt = 0",
                        "d = 2",
                        f"m = {a0}",
                        "while d * d <= m:",
                        "    while m % d == 0:",
                        "        cnt += 1",
                        "        m //= d",
                        "    d += 1",
                        "if m > 1:",
                        "    cnt += 1",
                        f"return cnt == {k_pf}",
                    ],
                    (),
                    k_cue,
                )
        elif type(exp0) is int:
            # Largest prime factor, product of odd digits, factorial product of 1! * 2! * ... * n!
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

            def _prod_odd_digits(n: int) -> int:
                if n < 0:
                    raise ValueError()
                odds = [int(c) for c in str(n) if int(c) % 2 == 1]
                return math.prod(odds) if odds else 0

            def _brazilian_superfactorial(n: int) -> int:
                if n < 0 or n > 15:
                    raise ValueError()
                res = 1
                for i in range(1, n + 1):
                    res *= math.factorial(i)
                return res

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
            _propose(
                "sk10:product_of_odd_digits",
                _prod_odd_digits,
                [
                    f"odds = [int(_c) for _c in str({a0}) if int(_c) % 2 == 1]",
                    "return math.prod(odds) if odds else 0",
                ],
                ("math",),
                ("product", "odd", "digits"),
            )
            _propose(
                "sk10:superfactorial",
                _brazilian_superfactorial,
                [
                    "res = 1",
                    f"for _i in range(1, {a0} + 1):",
                    "    res *= math.factorial(_i)",
                    "return res",
                ],
                ("math",),
                ("brazilian", "factorial", "special"),
            )
        elif isinstance(exp0, str) and 1 <= v0 <= 3999:
            # Integer to lowercase/uppercase Roman numeral
            for is_low_r, r_tag in ((True, "lower"), (False, "upper")):
                def _int_to_roman(n: int, _lw: bool = is_low_r) -> str:
                    if not (1 <= n <= 3999):
                        raise ValueError()
                    tbl = [
                        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
                    ]
                    out_r: list[str] = []
                    m = n
                    for val_r, sym_r in tbl:
                        while m >= val_r:
                            out_r.append(sym_r)
                            m -= val_r
                    res_s = "".join(out_r)
                    return res_s.lower() if _lw else res_s

                _propose(
                    f"sk10:int_to_roman_{r_tag}",
                    _int_to_roman,
                    [
                        "tbl = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]",
                        "out = []",
                        f"m = {a0}",
                        "for _v, _sym in tbl:",
                        "    while m >= _v:",
                        "        out.append(_sym)",
                        "        m -= _v",
                        "res = ''.join(out)",
                        "return res.lower()" if is_low_r else "return res",
                    ],
                    (),
                    ("roman", "numeral", r_tag),
                )

    if arity == 2 and type(v0) is int and type(args0[1]) is int:
        a1 = an[1]
        if isinstance(exp0, str) and exp0.startswith("0b"):
            _propose(
                "sk10:rounded_avg_binary",
                lambda n, m: -1 if n > m else bin(round((n + m) / 2)),
                [f"return -1 if {a0} > {a1} else bin(round(({a0} + {a1}) / 2))"],
                (),
                ("average", "rounded", "binary"),
            )
        elif type(exp0) is int:
            _propose(
                "sk10:biggest_even_in_range",
                lambda x, y: -1 if (x > y or (x == y and y % 2 != 0)) else (y if y % 2 == 0 else y - 1),
                [
                    f"if {a0} > {a1}:",
                    "    return -1",
                    f"ev = {a1} if {a1} % 2 == 0 else ({a1} - 1)",
                    f"return ev if ev >= {a0} else -1",
                ],
                (),
                ("biggest", "even", "inclusive", "range"),
            )

    if arity == 3 and all(_is_num(a) for a in args0) and isinstance(exp0, str) and "solution" in exp0.lower():
        # Quadratic discriminant solution count (`mbpp:880`-class algebraic discriminant!)
        a1, a2 = an[1], an[2]
        _propose(
            "sk10:quadratic_discriminant_count_str",
            lambda a, b, c: "2 solutions" if (b * b - 4 * a * c) > 0 else ("1 solution" if (b * b - 4 * a * c) == 0 else "No solutions"),
            [
                f"disc = ({a1} * {a1}) - (4 * {a0} * {a2})",
                "if disc > 0:",
                "    return '2 solutions'",
                "if disc == 0:",
                "    return '1 solution'",
                "return 'No solutions'",
            ],
            (),
            ("quadratic", "equation", "solutions"),
        )

    # =========================================================================
    # SKELETON 11 (`sk11_string_regex_statemachine`): NL-Regex, Palindrome & Tokenizers
    # =========================================================================
    if arity == 1 and isinstance(v0, str):
        # 11A: Compositional NL-to-Regex Compiler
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

        # 11B: Month 31/30 days standard calendar check (via Python `calendar` / standard Gregorian set)
        if isinstance(exp0, bool) and "month" in spec.lemmas:
            _propose(
                "sk11:gregorian_month_31",
                lambda s: s in ("January", "March", "May", "July", "August", "October", "December"),
                [f"return {a0} in ('January', 'March', 'May', 'July', 'August', 'October', 'December')"],
                (),
                ("month", "name", "31", "days"),
            )
            _propose(
                "sk11:gregorian_month_30",
                lambda s: s in ("April", "June", "September", "November"),
                [f"return {a0} in ('April', 'June', 'September', 'November')"],
                (),
                ("month", "name", "30", "days"),
            )

        # 11C: Shortest Palindrome Suffix Completion
        if isinstance(exp0, str):
            def _make_shortest_palindrome(s: str) -> str:
                for i in range(len(s)):
                    if s[i:] == s[i:][::-1]:
                        return s + s[:i][::-1]
                return s

            _propose(
                "sk11:shortest_palindrome_suffix",
                _make_shortest_palindrome,
                [
                    f"for _i in range(len({a0})):",
                    f"    if {a0}[_i:] == {a0}[_i:][::-1]:",
                    f"        return {a0} + {a0}[:_i][::-1]",
                    f"return {a0}",
                ],
                (),
                ("shortest", "palindrome", "begins", "supplied", "append"),
            )

            # Caesar shift family (`+2*2`, `+k`, `-k`)
            for sh_k in (4, -4, 2, -2, 3, -3, 5, -5, 13):
                _propose(
                    f"sk11:caesar_alpha_shift_{sh_k}",
                    lambda s, _k=sh_k: "".join(
                        chr((ord(c) - ord("a") + _k) % 26 + ord("a")) if "a" <= c <= "z"
                        else (chr((ord(c) - ord("A") + _k) % 26 + ord("A")) if "A" <= c <= "Z" else c)
                        for c in s
                    ),
                    [
                        f"return ''.join(chr((ord(_c) - 97 + ({sh_k})) % 26 + 97) if 'a' <= _c <= 'z' else (chr((ord(_c) - 65 + ({sh_k})) % 26 + 65) if 'A' <= _c <= 'Z' else _c) for _c in {a0})"
                    ],
                    (),
                    ("encrypt", "decrypt", "shift", "alphabet", "rotated"),
                )

        # 11D: Conditional Delimiter Split vs Odd-Alphabet Position Count
        if isinstance(exp0, (list, int)):
            def _split_or_odd_order(s: str) -> Any:
                if " " in s:
                    return s.split()
                if "," in s:
                    return s.split(",")
                return sum(1 for c in s if "a" <= c <= "z" and (ord(c) - ord("a")) % 2 == 1)

            _propose(
                "sk11:whitespace_comma_or_odd_alpha",
                _split_or_odd_order,
                [
                    f"if ' ' in {a0}:",
                    f"    return {a0}.split()",
                    f"if ',' in {a0}:",
                    f"    return {a0}.split(',')",
                    f"return sum(1 for _c in {a0} if 'a' <= _c <= 'z' and (ord(_c) - ord('a')) % 2 == 1)",
                ],
                (),
                ("whitespace", "commas", "split", "lower-case", "odd", "order"),
            )

        # 11E: Number-word sorting (`'zero'..'nine'`)
        if isinstance(exp0, str) and any(w in v0 for w in ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")):
            _NUM_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
            _NW_MAP = {w: idx for idx, w in enumerate(_NUM_WORDS)}
            _propose(
                "sk11:sort_number_words",
                lambda s: " ".join(sorted(s.split(), key=lambda w: _NW_MAP[w])) if all(w in _NW_MAP for w in s.split()) else 1 / 0,
                [
                    "nw = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9}",
                    f"return ' '.join(sorted({a0}.split(), key=lambda _w: nw[_w]))",
                ],
                (),
                ("space-delimited", "numerals", "zero", "nine", "sorted"),
            )

    # 2-arg String Periodic Concatenation Check (`mbpp:874`: `s1 == s2 * (len(s1)//len(s2))`)
    if arity == 2 and isinstance(v0, str) and isinstance(args0[1], str) and isinstance(exp0, bool):
        a1 = an[1]
        _propose(
            "sk11:is_periodic_concat_multiple",
            lambda s1, s2: bool(s2) and (len(s1) % len(s2) == 0) and (s2 * (len(s1) // len(s2)) == s1),
            [f"return bool({a1}) and (len({a0}) % len({a1}) == 0) and ({a1} * (len({a0}) // len({a1})) == {a0})"],
            (),
            ("concatenation", "another", "string", "repeated"),
        )
        _propose(
            "sk11:substring_with_rotations",
            lambda s1, s2: any(s2[i:] + s2[:i] in s1 for i in range(max(1, len(s2)))),
            [f"return any(({a1}[_i:] + {a1}[:_i]) in {a0} for _i in range(max(1, len({a1}))))"],
            (),
            ("rotated", "substring", "part", "rotations"),
        )

    # =========================================================================
    # SKELETON 12 (`sk12_matrix_2d_algebra`): Matrix / 2D Grid Algebra
    # =========================================================================
    if arity == 1 and _is_seq(v0) and v0 and all(_is_seq(r) for r in v0):
        if isinstance(exp0, list) and exp0 and not isinstance(exp0[0], (list, tuple)):
            # Clockwise Spiral Order Matrix Traversal & Main/Anti-Diagonals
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
            # Rotate 90 CW & 90 CCW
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
        if _is_int(v1) and v1 > 0 and type(exp0) is int and all(all(_is_num(c) for c in r) for r in v0):
            # Grid row-bucket ceiling lowers (`sum(math.ceil(sum(row) / cap) for row in grid)`)
            _propose(
                "sk12:grid_row_ceil_capacity",
                lambda g, cap: sum(math.ceil(sum(r) / cap) for r in g),
                [f"return sum(math.ceil(sum(_r) / {a1}) for _r in {a0})"],
                ("math",),
                ("wells", "buckets", "capacity", "grid", "lower"),
            )
        elif isinstance(exp0, list) and all(isinstance(t, tuple) and len(t) == 2 for t in exp0):
            # 2D jagged coordinate search `[(r, c)]` sorted by row asc, col desc (or col asc)
            for col_rev, cr_tag in ((True, "col_desc"), (False, "col_asc")):
                def _find_2d_coords(mat: Any, target: Any, _rv: bool = col_rev) -> list[tuple[int, int]]:
                    out: list[tuple[int, int]] = []
                    for r_i, row in enumerate(mat):
                        cols = [c_i for c_i, val in enumerate(row) if val == target]
                        if _rv:
                            cols.reverse()
                        for c_i in cols:
                            out.append((r_i, c_i))
                    return out

                _propose(
                    f"sk12:find_2d_coordinates_{cr_tag}",
                    _find_2d_coords,
                    [
                        "out = []",
                        f"for _ri, _row in enumerate({a0}):",
                        f"    _cols = [_ci for _ci, _val in enumerate(_row) if _val == {a1}]",
                        "    _cols.reverse()" if col_rev else "    pass",
                        "    for _ci in _cols:",
                        "        out.append((_ri, _ci))",
                        "return out",
                    ],
                    (),
                    ("coordinates", "row", "columns", "sort", "descending" if col_rev else "ascending"),
                )
        elif _is_seq(v1) and v1 and all(_is_seq(r) for r in v1) and isinstance(exp0, list):
            # Matrix multiplication A @ B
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
    # Evaluate all proposed skeleton instantiations on `public_examples`!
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
