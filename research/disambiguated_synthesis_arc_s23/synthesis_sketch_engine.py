"""Stage S23 Part A2 — Fast Prompt-Guided Compositional Program Sketch Engine & Deep Train-Mined Stitch Generalizer.

Evaluates lightweight pure-Python closures on `public_examples` FIRST and compiles via
`safe_exec_function` ONLY for passing sketches (~50x faster than compiling every candidate!).

Pure CPU-native Python 3.11+ stdlib ONLY. ZERO neural/LLM/API calls, ZERO hardcoded task IDs.
"""
from __future__ import annotations

import ast
from collections import Counter
import copy
import heapq
import math
import re
from typing import Any, Callable, Sequence

from research.disambiguated_synthesis_arc_s23.synthesis_schemas import extract_s23_task_constants
from research.synthesis_v2_s18.contracts import (
    HoleSpec,
    PublicSynthesisTask,
    StitchAbstraction,
)
from research.synthesis_v2_s18.property_signatures import PropertySignature
from research.synthesis_v2_s18.sandbox import outputs_match, safe_exec_function
from research.synthesis_v2_s18.stitch_learner import encode_skill_hv


def _build_fn_code(
    entry: str,
    arg_names: Sequence[str],
    body_lines: Sequence[str],
    imports: Sequence[str] = (),
) -> str:
    imp_block = "\n".join(f"import {m}" for m in dict.fromkeys(imports))
    sig = ", ".join(arg_names)
    indented = "\n".join(f"    {line}" for line in body_lines)
    fn_def = f"def {entry}({sig}):\n{indented}\n"
    return f"{imp_block}\n{fn_def}" if imp_block else fn_def


def _is_num_val(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_seq_val(x: Any) -> bool:
    return isinstance(x, (list, tuple))


def _is_nested_seq_val(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(r, (list, tuple)) for r in x)


def _wrap_val(val: Any, exp: Any) -> Any:
    if isinstance(exp, tuple):
        return tuple(val)
    if isinstance(exp, set):
        return set(val)
    return list(val)


def generate_compositional_sketches(
    task: PublicSynthesisTask,
    prop_sig: PropertySignature,
    prompt_lemmas: frozenset[str],
    eval_public_fn: Callable[[Callable[..., Any]], bool],
    *,
    max_candidates: int = 14,
) -> tuple[list[tuple[str, Callable[..., Any], str, tuple[str, ...]]], int]:
    """Generate & evaluate typed compositional Python sketches guided by I/O types & S15 prompt cues.

    Pre-evaluates fast native Python closures on `task.public_examples`, then compiles & verifies
    ONLY the passing sketches in `safe_exec_function` (~50x speedup!).
    """
    if not task.public_examples or not task.arg_names:
        return ([], 0)

    ex0 = task.public_examples[0]
    args0 = ex0.args
    exp0 = ex0.expected
    arity = len(args0)
    an = task.arg_names
    ep = task.entry_point
    setup = task.test_setup_code
    consts = extract_s23_task_constants(task.prompt_text, task.public_examples)

    # Fast candidate specs: (sketch_id, fast_callable, expr_code, imports, cues)
    specs: list[tuple[str, Callable[..., Any], str, tuple[str, ...], tuple[str, ...]]] = []

    def _add(
        sid: str,
        fast_fn: Callable[..., Any],
        expr: str,
        imps: tuple[str, ...] = (),
        cues: tuple[str, ...] = (),
    ) -> None:
        specs.append((sid, fast_fn, expr, imps, cues))

    a0 = an[0]
    v0 = args0[0]

    # =========================================================================
    # SKETCH CLASS 1: Typed Higher-Order Sequence / Tuple / 2D Matrix Pipelines
    # =========================================================================
    if arity == 1 and _is_seq_val(v0):
        if isinstance(exp0, (list, tuple)):
            wrap = "tuple" if isinstance(exp0, tuple) else "list"
            w_fn = tuple if isinstance(exp0, tuple) else list
            if _is_nested_seq_val(v0):
                for k_name, k_fn, k_expr, k_cues in (
                    ("idx1", lambda x: x[1], "lambda x: x[1]", ("sort", "second", "tuple", "list")),
                    ("idx0", lambda x: x[0], "lambda x: x[0]", ("sort", "first", "tuple", "list")),
                    ("idx_last", lambda x: x[-1], "lambda x: x[-1]", ("sort", "last", "tuple", "list")),
                    ("sum", sum, "sum", ("sort", "sum", "row", "matrix", "sublist")),
                    ("len", len, "len", ("sort", "length", "sublist")),
                ):
                    for rev_flag, r_tag, r_cue in ((False, "asc", "ascending"), (True, "desc", "descending")):
                        rev_s = ", reverse=True" if rev_flag else ""
                        _add(
                            f"sk_sort_{k_name}_{r_tag}",
                            lambda x, _k=k_fn, _rv=rev_flag, _w=w_fn: _w(sorted(x, key=_k, reverse=_rv)),
                            f"{wrap}(sorted({a0}, key={k_expr}{rev_s}))",
                            (),
                            k_cues + (r_cue,),
                        )

                for agg_name, fn_agg, agg_expr, a_cues in (
                    ("row_sum", lambda x: [sum(r) for r in x], f"[sum(r) for r in {a0}]", ("sum", "row", "each", "tuple", "list")),
                    ("row_max", lambda x: [max(r) for r in x], f"[max(r) for r in {a0}]", ("max", "maximum", "row", "each")),
                    ("row_min", lambda x: [min(r) for r in x], f"[min(r) for r in {a0}]", ("min", "minimum", "row", "each")),
                    ("row_len", lambda x: [len(r) for r in x], f"[len(r) for r in {a0}]", ("length", "len", "each", "sublist")),
                    ("row_avg", lambda x: [sum(r) / len(r) for r in x], f"[sum(r) / len(r) for r in {a0}]", ("average", "mean", "row", "each")),
                    ("col_sum", lambda x: [sum(c) for c in zip(*x)], f"[sum(c) for c in zip(*{a0})]", ("sum", "column", "element", "wise", "tuple")),
                    ("col_avg", lambda x: [sum(c) / len(c) for c in zip(*x)], f"[sum(c) / len(c) for c in zip(*{a0})]", ("average", "mean", "column", "tuple")),
                    ("col_max", lambda x: [max(c) for c in zip(*x)], f"[max(c) for c in zip(*{a0})]", ("max", "maximum", "column")),
                    ("col_min", lambda x: [min(c) for c in zip(*x)], f"[min(c) for c in zip(*{a0})]", ("min", "minimum", "column")),
                    ("row_sort", lambda x: [sorted(r) for r in x], f"[sorted(r) for r in {a0}]", ("sort", "each", "sublist", "row")),
                    ("row_rev", lambda x: [r[::-1] for r in x], f"[r[::-1] for r in {a0}]", ("reverse", "each", "sublist", "row")),
                    ("row_first", lambda x: [r[0] for r in x], f"[r[0] for r in {a0}]", ("first", "element", "each", "sublist")),
                    ("row_last", lambda x: [r[-1] for r in x], f"[r[-1] for r in {a0}]", ("last", "element", "each", "sublist")),
                    ("row_second", lambda x: [r[1] for r in x], f"[r[1] for r in {a0}]", ("second", "element", "each", "sublist")),
                    ("rm_empty", lambda x: [r for r in x if r], f"[r for r in {a0} if r]", ("remove", "empty", "tuple", "list")),
                    ("flat_all", lambda x: [e for r in x for e in r], f"[x for r in {a0} for x in r]", ("flatten", "list", "tuple")),
                    ("flat_uniq", lambda x: sorted({e for r in x for e in r}), f"sorted({{x for r in {a0} for x in r}})", ("unique", "distinct", "flatten")),
                    ("to_tups", lambda x: [tuple(r) for r in x], f"[tuple(r) for r in {a0}]", ("convert", "tuple", "list")),
                    ("to_lists", lambda x: [list(r) for r in x], f"[list(r) for r in {a0}]", ("convert", "list", "tuple")),
                    ("int_cells", lambda x: [[int(e) for e in r] for r in x], f"[[int(x) for x in r] for r in {a0}]", ("convert", "integer", "int", "string")),
                    ("tup_int_cells", lambda x: [tuple(int(e) for e in r) for r in x], f"[tuple(int(x) for x in r) for r in {a0}]", ("convert", "integer", "int", "tuple")),
                    ("str_cells", lambda x: [[str(e) for e in r] for r in x], f"[[str(x) for x in r] for r in {a0}]", ("convert", "string", "str")),
                    ("abs_cells", lambda x: [[abs(e) for e in r] for r in x], f"[[abs(x) for x in r] for r in {a0}]", ("absolute", "abs")),
                    ("sort_each_tup", lambda x: [tuple(sorted(r)) for r in x], f"[tuple(sorted(r)) for r in {a0}]", ("sort", "tuple", "each")),
                    ("unique_rows_ord", lambda x: list(dict.fromkeys(tuple(r) for r in x)), f"list(dict.fromkeys(tuple(r) for r in {a0}))", ("unique", "duplicate", "row")),
                    ("trans_tup", lambda x: [tuple(c) for c in zip(*x)], f"[tuple(c) for c in zip(*{a0})]", ("transpose", "zip", "tuple")),
                    ("rm_all_none_tups", lambda x: [r for r in x if not all(e is None for e in r)], f"[r for r in {a0} if not all(e is None for e in r)]", ("remove", "none", "tuple", "all")),
                    ("keep_all_pos_tups", lambda x: [r for r in x if all(e > 0 for e in r)], f"[r for r in {a0} if all(e > 0 for e in r)]", ("positive", "tuples", "extract", "all")),
                    ("sort_by_digits", lambda x: sorted(x, key=lambda r: sum(len(str(abs(e))) for e in r)), f"sorted({a0}, key=lambda r: sum(len(str(abs(e))) for e in r))", ("sort", "digits", "total", "tuple")),
                    ("pair_mul_2d", lambda x: [r[0] * r[1] for r in x if len(r) == 2], f"[r[0] * r[1] for r in {a0}]", ("multiply", "product", "tuple", "pairs")),
                    ("pair_add_2d", lambda x: [r[0] + r[1] for r in x if len(r) == 2], f"[r[0] + r[1] for r in {a0}]", ("sum", "add", "tuple", "pairs")),
                    ("pair_abs_diff_2d", lambda x: [abs(r[0] - r[1]) for r in x if len(r) == 2], f"[abs(r[0] - r[1]) for r in {a0}]", ("difference", "absolute", "tuple", "pairs")),
                ):
                    expr_w = f"tuple({agg_expr})" if isinstance(exp0, tuple) else agg_expr
                    _add(f"sk_2d_{agg_name}", lambda x, _f=fn_agg, _w=w_fn: _w(_f(x)), expr_w, (), a_cues)
            else:
                for sname, sfn, sexpr, scues in (
                    ("uniq_once", lambda x: [k for k, c in Counter(x).items() if c == 1], f"[x for x, c in collections.Counter({a0}).items() if c == 1]", ("unique", "once", "non", "repeated")),
                    ("dups_only", lambda x: [k for k, c in Counter(x).items() if c > 1], f"[x for x, c in collections.Counter({a0}).items() if c > 1]", ("duplicate", "duplicates", "repeated")),
                    ("sort_by_freq_desc", lambda x: sorted(x, key=lambda e: (-Counter(x)[e], e)), f"sorted({a0}, key=lambda x: (-collections.Counter({a0})[x], x))", ("sort", "frequency")),
                    ("sort_by_abs", lambda x: sorted(x, key=abs), f"sorted({a0}, key=abs)", ("sort", "absolute")),
                    ("sort_by_len", lambda x: sorted(x, key=len), f"sorted({a0}, key=len)", ("sort", "length")),
                    ("sort_by_len_desc", lambda x: sorted(x, key=len, reverse=True), f"sorted({a0}, key=len, reverse=True)", ("sort", "length", "descending")),
                    ("rm_none", lambda x: [e for e in x if e is not None], f"[x for x in {a0} if x is not None]", ("remove", "none")),
                    ("only_even", lambda x: [e for e in x if e % 2 == 0], f"[x for x in {a0} if x % 2 == 0]", ("even", "filter", "extract")),
                    ("only_odd", lambda x: [e for e in x if e % 2 != 0], f"[x for x in {a0} if x % 2 != 0]", ("odd", "filter", "extract")),
                    ("only_pos", lambda x: [e for e in x if e > 0], f"[x for x in {a0} if x > 0]", ("positive", "filter", "extract")),
                    ("only_neg", lambda x: [e for e in x if e < 0], f"[x for x in {a0} if x < 0]", ("negative", "filter", "extract")),
                    ("map_sq", lambda x: [e * e for e in x], f"[x * x for x in {a0}]", ("square", "squares")),
                    ("map_cube", lambda x: [e ** 3 for e in x], f"[x ** 3 for x in {a0}]", ("cube", "cubes")),
                    ("map_int", lambda x: [int(e) for e in x], f"[int(x) for x in {a0}]", ("convert", "integer", "int")),
                    ("map_str", lambda x: [str(e) for e in x], f"[str(x) for x in {a0}]", ("convert", "string", "str")),
                    ("map_strip", lambda x: [e.strip() for e in x], f"[x.strip() for x in {a0}]", ("strip", "whitespace", "space")),
                    ("map_lower", lambda x: [e.lower() for e in x], f"[x.lower() for x in {a0}]", ("lower", "lowercase")),
                    ("map_upper", lambda x: [e.upper() for e in x], f"[x.upper() for x in {a0}]", ("upper", "uppercase")),
                    ("rev_each", lambda x: [e[::-1] for e in x], f"[x[::-1] for x in {a0}]", ("reverse", "each", "string")),
                    ("adj_diff", lambda x: [b - a for a, b in zip(x, x[1:])], f"[b - a for a, b in zip({a0}, {a0}[1:])]", ("consecutive", "adjacent", "difference")),
                    ("adj_sum", lambda x: [a + b for a, b in zip(x, x[1:])], f"[a + b for a, b in zip({a0}, {a0}[1:])]", ("consecutive", "adjacent", "sum")),
                    ("adj_prod", lambda x: [a * b for a, b in zip(x, x[1:])], f"[a * b for a, b in zip({a0}, {a0}[1:])]", ("consecutive", "adjacent", "multiply", "product")),
                    ("all_sublists", lambda x: [[]] + [list(x[i:j]) for i in range(len(x)) for j in range(i + 1, len(x) + 1)] if len(x) <= 12 else 1 / 0, f"[[]] + [list({a0}[i:j]) for i in range(len({a0})) for j in range(i + 1, len({a0}) + 1)]", ("sublists", "all", "generate")),
                ):
                    imps = ("collections",) if "collections." in sexpr else ()
                    expr_w = f"tuple({sexpr})" if isinstance(exp0, tuple) else sexpr
                    _add(f"sk_1d_{sname}", lambda x, _f=sfn, _w=w_fn: _w(_f(x)), expr_w, imps, scues)
        elif _is_nested_seq_val(v0):
            for sname, sfn, sexpr, scues in (
                ("max_by_1", lambda x: max(x, key=lambda e: e[1]), f"max({a0}, key=lambda x: x[1])", ("maximum", "max", "second", "tuple")),
                ("min_by_1", lambda x: min(x, key=lambda e: e[1]), f"min({a0}, key=lambda x: x[1])", ("minimum", "min", "second", "tuple")),
                ("max_by_1_val", lambda x: max(e[1] for e in x), f"max(x[1] for x in {a0})", ("maximum", "max", "second", "value")),
                ("min_by_1_val", lambda x: min(e[1] for e in x), f"min(x[1] for x in {a0})", ("minimum", "min", "second", "value")),
                ("max_by_0_val", lambda x: max(e[0] for e in x), f"max(x[0] for x in {a0})", ("maximum", "max", "first", "value")),
                ("min_by_0_val", lambda x: min(e[0] for e in x), f"min(x[0] for x in {a0})", ("minimum", "min", "first", "value")),
                ("sum_by_1", lambda x: sum(e[1] for e in x), f"sum(x[1] for x in {a0})", ("sum", "second", "tuple")),
                ("sum_by_0", lambda x: sum(e[0] for e in x), f"sum(x[0] for x in {a0})", ("sum", "first", "tuple")),
                ("max_len_val", lambda x: max(len(e) for e in x), f"max(len(x) for x in {a0})", ("maximum", "longest", "length", "sublist")),
                ("min_len_val", lambda x: min(len(e) for e in x), f"min(len(x) for x in {a0})", ("minimum", "shortest", "length", "sublist")),
                ("max_row_sum", lambda x: max(sum(r) for r in x), f"max(sum(r) for r in {a0})", ("maximum", "sum", "row", "sublist")),
                ("min_row_sum", lambda x: min(sum(r) for r in x), f"min(sum(r) for r in {a0})", ("minimum", "sum", "row", "sublist")),
                ("flat_max", lambda x: max(e for r in x for e in r), f"max(x for r in {a0} for x in r)", ("maximum", "max", "nested", "tuple", "list")),
                ("flat_min", lambda x: min(e for r in x for e in r), f"min(x for r in {a0} for x in r)", ("minimum", "min", "nested", "tuple", "list")),
                ("flat_prod", lambda x: math.prod(e for r in x for e in r), f"math.prod(x for r in {a0} for x in r)", ("product", "multiply", "nested")),
                ("len_max_pair", lambda x: (len(max(x, key=len)), max(x, key=len)), f"(len(max({a0}, key=len)), max({a0}, key=len))", ("maximum", "length", "list")),
                ("len_min_pair", lambda x: (len(min(x, key=len)), min(x, key=len)), f"(len(min({a0}, key=len)), min({a0}, key=len))", ("minimum", "length", "list")),
            ):
                imps = ("math",) if "math." in sexpr else ()
                _add(f"sk_2d_sc_{sname}", sfn, sexpr, imps, scues)
        elif isinstance(exp0, bool):
            _add("sk_all_even", lambda x: all(e % 2 == 0 for e in x), f"all(x % 2 == 0 for x in {a0})", (), ("all", "even"))
            _add("sk_all_odd", lambda x: all(e % 2 != 0 for e in x), f"all(x % 2 != 0 for x in {a0})", (), ("all", "odd"))
            _add("sk_any_even", lambda x: any(e % 2 == 0 for e in x), f"any(x % 2 == 0 for x in {a0})", (), ("any", "even"))
            _add("sk_any_odd", lambda x: any(e % 2 != 0 for e in x), f"any(x % 2 != 0 for x in {a0})", (), ("any", "odd"))
            _add("sk_is_desc", lambda x: all(a >= b for a, b in zip(x, x[1:])), f"all(a >= b for a, b in zip({a0}, {a0}[1:]))", (), ("decreasing", "descending", "sorted"))
            _add("sk_strict_asc", lambda x: all(a < b for a, b in zip(x, x[1:])), f"all(a < b for a, b in zip({a0}, {a0}[1:]))", (), ("strictly", "increasing", "ascending"))
            _add("sk_strict_desc", lambda x: all(a > b for a, b in zip(x, x[1:])), f"all(a > b for a, b in zip({a0}, {a0}[1:]))", (), ("strictly", "decreasing", "descending"))
            _add("sk_all_unique", lambda x: len(x) == len(set(x)), f"len({a0}) == len(set({a0}))", (), ("unique", "distinct", "duplicate"))
            _add("sk_has_dup", lambda x: len(x) != len(set(x)), f"len({a0}) != len(set({a0}))", (), ("duplicate", "duplicates"))
        elif _is_num_val(exp0):
            for sname, sfn, sexpr, scues in (
                ("sum_pos", lambda x: sum(e for e in x if e > 0), f"sum(x for x in {a0} if x > 0)", ("sum", "positive")),
                ("sum_neg", lambda x: sum(e for e in x if e < 0), f"sum(x for x in {a0} if x < 0)", ("sum", "negative")),
                ("sum_even", lambda x: sum(e for e in x if e % 2 == 0), f"sum(x for x in {a0} if x % 2 == 0)", ("sum", "even")),
                ("sum_odd", lambda x: sum(e for e in x if e % 2 != 0), f"sum(x for x in {a0} if x % 2 != 0)", ("sum", "odd")),
                ("cnt_pos", lambda x: sum(1 for e in x if e > 0), f"sum(1 for x in {a0} if x > 0)", ("count", "positive")),
                ("cnt_neg", lambda x: sum(1 for e in x if e < 0), f"sum(1 for x in {a0} if x < 0)", ("count", "negative")),
                ("cnt_even", lambda x: sum(1 for e in x if e % 2 == 0), f"sum(1 for x in {a0} if x % 2 == 0)", ("count", "even")),
                ("cnt_odd", lambda x: sum(1 for e in x if e % 2 != 0), f"sum(1 for x in {a0} if x % 2 != 0)", ("count", "odd")),
                ("second_max", lambda x: sorted(set(x))[-2], f"sorted(set({a0}))[-2]", ("second", "largest", "maximum")),
                ("second_min", lambda x: sorted(set(x))[1], f"sorted(set({a0}))[1]", ("second", "smallest", "minimum")),
                ("max_prod_3", lambda x: max(sorted(x)[-1] * sorted(x)[-2] * sorted(x)[-3], sorted(x)[0] * sorted(x)[1] * sorted(x)[-1]), f"max(sorted({a0})[-1] * sorted({a0})[-2] * sorted({a0})[-3], sorted({a0})[0] * sorted({a0})[1] * sorted({a0})[-1])", ("maximum", "product", "three")),
                ("min_pair_diff", lambda x: min(abs(a - b) for a, b in x), f"min(abs(a - b) for a, b in {a0})", ("minimum", "difference", "tuple", "pairs")),
                ("max_pair_diff", lambda x: max(abs(a - b) for a, b in x), f"max(abs(a - b) for a, b in {a0})", ("maximum", "difference", "tuple", "pairs")),
                ("sum_first_even_odd", lambda x: next(e for e in x if e % 2 == 0) + next(e for e in x if e % 2 != 0), f"next(x for x in {a0} if x % 2 == 0) + next(x for x in {a0} if x % 2 != 0)", ("sum", "first", "even", "odd")),
                ("min_add_even_sum", lambda x: 2 if sum(x) % 2 == 0 else 1, f"2 if sum({a0}) % 2 == 0 else 1", ("minimum", "add", "sum", "even")),
                ("sum_even_idx", lambda x: sum(x[i] for i in range(0, len(x), 2)), f"sum({a0}[i] for i in range(0, len({a0}), 2))", ("sum", "even", "index", "indices", "position")),
                ("sum_odd_idx", lambda x: sum(x[i] for i in range(1, len(x), 2)), f"sum({a0}[i] for i in range(1, len({a0}), 2))", ("sum", "odd", "index", "indices", "position")),
                ("most_freq_elem", lambda x: Counter(x).most_common(1)[0][0] if x else 0, f"collections.Counter({a0}).most_common(1)[0][0]", ("most", "frequent", "common", "element")),
                ("least_freq_elem", lambda x: Counter(x).most_common()[-1][0] if x else 0, f"collections.Counter({a0}).most_common()[-1][0]", ("least", "frequent", "common", "element")),
                ("cnt_int_elems", lambda x: sum(1 for e in x if type(e) is int), f"sum(1 for x in {a0} if type(x) is int)", ("count", "integer", "integers", "list")),
                ("cnt_max_occ", lambda x: x.count(max(x)) if x else 0, f"{a0}.count(max({a0}))", ("count", "maximum", "largest")),
                ("cnt_min_occ", lambda x: x.count(min(x)) if x else 0, f"{a0}.count(min({a0}))", ("count", "minimum", "smallest")),
            ):
                imps = ("collections",) if "collections." in sexpr else ()
                _add(f"sk_1d_sc_{sname}", sfn, sexpr, imps, scues)
        if v0 and isinstance(v0[0], dict):
            for dk in list(v0[0].keys())[:4]:
                if isinstance(exp0, list):
                    _add(f"sk_ld_sort_a_{dk}", lambda x, _k=dk: sorted(x, key=lambda d: d[_k]), f"sorted({a0}, key=lambda d: d[{dk!r}])", (), ("sort", "dictionary", "list"))
                    _add(f"sk_ld_sort_d_{dk}", lambda x, _k=dk: sorted(x, key=lambda d: d[_k], reverse=True), f"sorted({a0}, key=lambda d: d[{dk!r}], reverse=True)", (), ("sort", "descending", "dictionary", "list"))
                    _add(f"sk_ld_vals_{dk}", lambda x, _k=dk: [d[_k] for d in x], f"[d[{dk!r}] for d in {a0}]", (), ("extract", "values", "dictionary"))
                elif _is_num_val(exp0):
                    _add(f"sk_ld_sum_{dk}", lambda x, _k=dk: sum(d[_k] for d in x), f"sum(d[{dk!r}] for d in {a0})", (), ("sum", "dictionary"))
                elif isinstance(exp0, dict):
                    _add(f"sk_ld_max_{dk}", lambda x, _k=dk: max(x, key=lambda d: d[_k]), f"max({a0}, key=lambda d: d[{dk!r}])", (), ("maximum", "largest", "dictionary"))
                    _add(f"sk_ld_min_{dk}", lambda x, _k=dk: min(x, key=lambda d: d[_k]), f"min({a0}, key=lambda d: d[{dk!r}])", (), ("minimum", "smallest", "dictionary"))

    # =========================================================================
    # SKETCH CLASS 1C: General String 1-arg / 2-arg & Bitwise / Number-Theory Sketches
    # =========================================================================
    if arity == 1 and isinstance(v0, str):
        if isinstance(exp0, str):
            for sn, sfn, se, si, sc in (
                ("norm_ws", lambda s: " ".join(s.split()), f"' '.join({a0}.split())", (), ("multiple", "spaces", "remove", "whitespace")),
                ("rm_all_ws", lambda s: re.sub(r"\s+", "", s), f"re.sub(r'\\s+', '', {a0})", ("re",), ("remove", "whitespaces", "spaces", "all")),
                ("only_alpha", lambda s: "".join(c for c in s if c.isalpha()), f"''.join(c for c in {a0} if c.isalpha())", (), ("only", "letters", "alphabets")),
                ("only_digit", lambda s: "".join(c for c in s if c.isdigit()), f"''.join(c for c in {a0} if c.isdigit())", (), ("extract", "digits", "numbers")),
                ("no_digit", lambda s: "".join(c for c in s if not c.isdigit()), f"''.join(c for c in {a0} if not c.isdigit())", (), ("remove", "digits", "numbers")),
                ("only_upper", lambda s: "".join(c for c in s if c.isupper()), f"''.join(c for c in {a0} if c.isupper())", (), ("uppercase", "capital", "extract")),
                ("only_lower", lambda s: "".join(c for c in s if c.islower()), f"''.join(c for c in {a0} if c.islower())", (), ("lowercase", "remove", "uppercase")),
                ("rev_words", lambda s: " ".join(s.split()[::-1]), f"' '.join({a0}.split()[::-1])", (), ("reverse", "words", "string")),
                ("rm_non_alnum", lambda s: re.sub(r"[^A-Za-z0-9]+", "", s), f"re.sub(r'[^A-Za-z0-9]+', '', {a0})", ("re",), ("remove", "special", "characters", "alphanumeric")),
                ("rm_vowels", lambda s: re.sub(r"[aeiouAEIOU]", "", s), f"re.sub(r'[aeiouAEIOU]', '', {a0})", ("re",), ("remove", "vowels", "string")),
                ("cap_space_split", lambda s: re.sub(r"([A-Z])", r" \1", s).strip(), f"re.sub(r'([A-Z])', r' \\1', {a0}).strip()", ("re",), ("spaces", "capital", "words", "insert")),
            ):
                _add(f"sk_str1_{sn}", sfn, se, si, sc)
        elif isinstance(exp0, bool):
            _add("sk_str_pal_ci", lambda s: s.lower() == s.lower()[::-1], f"{a0}.lower() == {a0}.lower()[::-1]", (), ("palindrome", "string"))
            _add("sk_str_is_bin", lambda s: bool(s) and all(c in "01" for c in s), f"bool({a0}) and all(c in '01' for c in {a0})", (), ("binary", "string", "check"))
            _add("sk_str_is_dig", lambda s: s.isdigit(), f"{a0}.isdigit()", (), ("digit", "digits", "numeric", "integer"))
            _add("sk_str_is_alpha", lambda s: s.isalpha(), f"{a0}.isalpha()", (), ("alphabet", "letters", "alpha"))
        elif type(exp0) is int:
            _add("sk_last_word_len", lambda s: len(s.strip().split()[-1]) if s.strip() else 0, f"len({a0}.strip().split()[-1]) if {a0}.strip() else 0", (), ("length", "last", "word"))
            _add("sk_word_cnt", lambda s: len(s.split()), f"len({a0}.split())", (), ("count", "words", "number"))
            _add("sk_max_word_len", lambda s: max((len(w) for w in s.split()), default=0), f"max((len(w) for w in {a0}.split()), default=0)", (), ("longest", "maximum", "word", "length"))
            _add("sk_min_word_len", lambda s: min((len(w) for w in s.split()), default=0), f"min((len(w) for w in {a0}.split()), default=0)", (), ("shortest", "minimum", "word", "length"))
        elif isinstance(exp0, tuple):
            _add("sk_float_str_tup", lambda s: tuple(float(x) for x in s.split(", ")), f"tuple(float(x) for x in {a0}.split(', '))", (), ("convert", "string", "float", "tuple"))
            _add("sk_float_str_tup2", lambda s: tuple(float(x.strip()) for x in s.split(",")), f"tuple(float(x.strip()) for x in {a0}.split(','))", (), ("convert", "string", "float", "tuple"))

    if arity == 2 and isinstance(v0, str):
        a1 = an[1]
        v1 = args0[1]
        if isinstance(v1, int):
            if isinstance(exp0, list):
                _add("sk_mc_words", lambda s, k: Counter(s.split()).most_common(k), f"collections.Counter({a0}.split()).most_common({a1})", ("collections",), ("most", "common", "words", "occurrences"))
                _add("sk_mc_chars", lambda s, k: Counter(s).most_common(k), f"collections.Counter({a0}).most_common({a1})", ("collections",), ("most", "common", "elements", "counts"))
                _add("sk_words_gt_k", lambda s, k: [w for w in s.split() if len(w) > k], f"[w for w in {a0}.split() if len(w) > {a1}]", (), ("words", "longer", "greater", "length"))
                _add("sk_words_eq_k", lambda s, k: [w for w in s.split() if len(w) == k], f"[w for w in {a0}.split() if len(w) == {a1}]", (), ("words", "length", "exact"))
            elif isinstance(exp0, str):
                _add("sk_rm_w_len_k", lambda s, k: " ".join(w for w in s.split() if len(w) != k), f"' '.join(w for w in {a0}.split() if len(w) != {a1})", (), ("remove", "words", "length"))
        elif isinstance(v1, str) and isinstance(exp0, str):
            _add("sk_str_space_to", lambda s, c: s.replace(" ", c), f"{a0}.replace(' ', {a1})", (), ("replace", "spaces", "character"))
            _add("sk_str_rm_first", lambda s, c: s.replace(c, "", 1), f"{a0}.replace({a1}, '', 1)", (), ("remove", "first", "occurrence"))
            _add("sk_str_rm_all", lambda s, c: s.replace(c, ""), f"{a0}.replace({a1}, '')", (), ("remove", "delete", "occurrence", "character"))
        elif isinstance(v1, str) and isinstance(exp0, list):
            _add("sk_str_all_idx", lambda s, sub: [i for i in range(len(s)) if s.startswith(sub, i)] if sub else [], f"[i for i in range(len({a0})) if {a0}.startswith({a1}, i)]", (), ("occurrence", "indices", "positions", "all", "substring"))
            _add("sk_str_split_by", lambda s, sep: s.split(sep) if sep else 1 / 0, f"{a0}.split({a1})", (), ("split", "delimiter", "string"))

    if arity == 1 and type(v0) is int:
        if type(exp0) is int:
            for bn, bfn, be, bi, bc in (
                ("lcm_1_n", lambda n: math.lcm(*range(1, n + 1)) if 1 <= n <= 40 else 1 / 0, f"math.lcm(*range(1, {a0} + 1))", ("math",), ("smallest", "multiple", "first", "numbers")),
                ("bit_len", lambda n: n.bit_length(), f"({a0}).bit_length()", (), ("bits", "binary", "length", "count")),
                ("rightmost_set_pos", lambda n: (n & -n).bit_length() if n > 0 else 0, f"(({a0}) & -({a0})).bit_length() if ({a0}) > 0 else 0", (), ("rightmost", "first", "set", "bit", "position")),
                ("toggle_all_bits", lambda n: n ^ ((1 << n.bit_length()) - 1) if n > 0 else 1, f"(({a0}) ^ ((1 << ({a0}).bit_length()) - 1)) if ({a0}) > 0 else 1", (), ("toggle", "invert", "bits", "complement")),
                ("sum_even_divs", lambda n: sum(i for i in range(1, n + 1) if n % i == 0 and i % 2 == 0) if 1 <= n <= 5000 else 1 / 0, f"sum(i for i in range(1, {a0} + 1) if {a0} % i == 0 and i % 2 == 0)", (), ("sum", "even", "factors", "divisors")),
                ("sum_odd_divs", lambda n: sum(i for i in range(1, n + 1) if n % i == 0 and i % 2 != 0) if 1 <= n <= 5000 else 1 / 0, f"sum(i for i in range(1, {a0} + 1) if {a0} % i == 0 and i % 2 != 0)", (), ("sum", "odd", "factors", "divisors")),
                ("sum_prime_divs", lambda n: sum(d for d in range(2, n + 1) if n % d == 0 and all(d % k != 0 for k in range(2, int(d ** 0.5) + 1))) if 2 <= n <= 5000 else 1 / 0, f"sum(d for d in range(2, {a0} + 1) if {a0} % d == 0 and all(d % k != 0 for k in range(2, int(d ** 0.5) + 1)))", (), ("sum", "prime", "divisors", "factors")),
                ("prev_pal", lambda n: next(x for x in range(n - 1, -1, -1) if str(x) == str(x)[::-1]) if 1 <= n <= 50000 else 1 / 0, f"next(x for x in range({a0} - 1, -1, -1) if str(x) == str(x)[::-1])", (), ("previous", "smaller", "palindrome")),
                ("next_pal", lambda n: next(x for x in range(n + 1, n + 50000) if str(x) == str(x)[::-1]) if 0 <= n <= 50000 else 1 / 0, f"next(x for x in range({a0} + 1, {a0} + 50000) if str(x) == str(x)[::-1])", (), ("next", "smallest", "palindrome")),
                ("cnt_divs", lambda n: sum(1 for i in range(1, n + 1) if n % i == 0) if 1 <= n <= 5000 else 1 / 0, f"sum(1 for i in range(1, {a0} + 1) if {a0} % i == 0)", (), ("count", "divisors", "factors")),
                ("rev_digits", lambda n: int(str(abs(n))[::-1]) * (-1 if n < 0 else 1), f"int(str(abs({a0}))[::-1]) * (-1 if {a0} < 0 else 1)", (), ("reverse", "digits", "number")),
                ("prod_digits", lambda n: math.prod(int(c) for c in str(abs(n))), f"math.prod(int(c) for c in str(abs({a0})))", ("math",), ("product", "multiply", "digits")),
                ("max_digit", lambda n: max(int(c) for c in str(abs(n))), f"max(int(c) for c in str(abs({a0})))", (), ("largest", "maximum", "digit")),
                ("min_digit", lambda n: min(int(c) for c in str(abs(n))), f"min(int(c) for c in str(abs({a0})))", (), ("smallest", "minimum", "digit")),
                ("cnt_digits", lambda n: len(str(abs(n))), f"len(str(abs({a0})))", (), ("count", "length", "digits")),
                ("pairs_n", lambda n: n * (n - 1) // 2, f"({a0}) * (({a0}) - 1) // 2", (), ("pairs", "handshakes", "combinations")),
            ):
                _add(f"sk_int1_{bn}", bfn, be, bi, bc)
        elif isinstance(exp0, bool):
            _add("sk_int_armstrong", lambda n: n >= 0 and sum(int(c) ** len(str(n)) for c in str(n)) == n, f"{a0} >= 0 and sum(int(c) ** len(str({a0})) for c in str({a0})) == {a0}", (), ("armstrong", "number"))
            _add("sk_int_perfect", lambda n: 1 < n <= 5000 and sum(i for i in range(1, n) if n % i == 0) == n, f"{a0} > 1 and sum(i for i in range(1, {a0}) if {a0} % i == 0) == {a0}", (), ("perfect", "number"))
            _add("sk_int_harshad", lambda n: n > 0 and n % sum(int(c) for c in str(n)) == 0, f"{a0} > 0 and {a0} % sum(int(c) for c in str({a0})) == 0", (), ("harshad", "niven", "divisible", "digits"))
            _add("sk_int_pal", lambda n: str(n) == str(n)[::-1], f"str({a0}) == str({a0})[::-1]", (), ("palindrome", "number"))
            _add("sk_int_month31", lambda n: n in (1, 3, 5, 7, 8, 10, 12), f"{a0} in (1, 3, 5, 7, 8, 10, 12)", (), ("month", "31", "days"))
            _add("sk_int_month30", lambda n: n in (4, 6, 9, 11), f"{a0} in (4, 6, 9, 11)", (), ("month", "30", "days"))
        elif isinstance(exp0, list):
            _add("sk_int_divs_list", lambda n: [i for i in range(1, n + 1) if n % i == 0] if 1 <= n <= 5000 else 1 / 0, f"[i for i in range(1, {a0} + 1) if {a0} % i == 0]", (), ("divisors", "factors", "list"))
            _add("sk_int_sq_list", lambda n: [i * i for i in range(1, n + 1)] if 0 <= n <= 200 else 1 / 0, f"[i * i for i in range(1, {a0} + 1)]", (), ("squares", "first", "list"))
            _add("sk_int_cube_list", lambda n: [i ** 3 for i in range(1, n + 1)] if 0 <= n <= 200 else 1 / 0, f"[i ** 3 for i in range(1, {a0} + 1)]", (), ("cubes", "first", "list"))
    elif arity == 2 and type(v0) is int and type(args0[1]) is int:
        a1 = an[1]
        if type(exp0) is int:
            for bn, bfn, be, bi, bc in (
                ("comb", lambda n, k: math.comb(n, k) if 0 <= k <= n <= 100 else 1 / 0, f"math.comb({a0}, {a1})", ("math",), ("binomial", "coefficient", "combinations", "choose")),
                ("perm", lambda n, k: math.perm(n, k) if 0 <= k <= n <= 100 else 1 / 0, f"math.perm({a0}, {a1})", ("math",), ("permutation", "permutations")),
                ("hamming", lambda x, y: bin(x ^ y).count("1") if x >= 0 and y >= 0 else 1 / 0, f"bin({a0} ^ {a1}).count('1')", (), ("differ", "bits", "hamming", "flipped", "count")),
                ("sum_comm_div", lambda x, y: sum(i for i in range(1, min(x, y) + 1) if x % i == 0 and y % i == 0) if 1 <= min(x, y) <= 5000 else 1 / 0, f"sum(i for i in range(1, min({a0}, {a1}) + 1) if {a0} % i == 0 and {a1} % i == 0)", (), ("sum", "common", "divisors")),
                ("cnt_comm_div", lambda x, y: sum(1 for i in range(1, min(x, y) + 1) if x % i == 0 and y % i == 0) if 1 <= min(x, y) <= 5000 else 1 / 0, f"sum(1 for i in range(1, min({a0}, {a1}) + 1) if {a0} % i == 0 and {a1} % i == 0)", (), ("count", "common", "divisors")),
                ("set_kth_bit", lambda n, k: n | (1 << (k - 1)) if 1 <= k <= 64 else 1 / 0, f"({a0}) | (1 << (({a1}) - 1))", (), ("set", "bit", "kth", "nth")),
                ("toggle_kth_bit", lambda n, k: n ^ (1 << (k - 1)) if 1 <= k <= 64 else 1 / 0, f"({a0}) ^ (1 << (({a1}) - 1))", (), ("toggle", "bit", "kth", "nth")),
                ("clear_kth_bit", lambda n, k: n & ~(1 << (k - 1)) if 1 <= k <= 64 else 1 / 0, f"({a0}) & ~(1 << (({a1}) - 1))", (), ("clear", "unset", "bit", "kth", "nth")),
            ):
                _add(f"sk_int2_{bn}", bfn, be, bi, bc)
        elif isinstance(exp0, bool):
            _add("sk_diff_1bit", lambda x, y: (x ^ y) > 0 and ((x ^ y) & ((x ^ y) - 1)) == 0, f"((({a0}) ^ ({a1})) > 0 and ((({a0}) ^ ({a1})) & ((({a0}) ^ ({a1})) - 1)) == 0)", (), ("differ", "one", "bit", "position"))
            _add("sk_opp_signs", lambda x, y: (x ^ y) < 0, f"(({a0}) ^ ({a1})) < 0", (), ("opposite", "signs"))
            _add("sk_kth_bit_set", lambda n, k: bool(n & (1 << (k - 1))) if 1 <= k <= 64 else False, f"bool(({a0}) & (1 << (({a1}) - 1)))", (), ("set", "bit", "kth", "check"))

    # Additional 3-arg list filters (`divisible by m and n`, `sublist in range`)
    if arity == 3 and _is_seq_val(v0) and _is_num_val(args0[1]) and _is_num_val(args0[2]) and isinstance(exp0, (list, tuple)):
        a1, a2 = an[1], an[2]
        wrap = "tuple" if isinstance(exp0, tuple) else "list"
        w_fn = tuple if isinstance(exp0, tuple) else list
        _add("sk_seq3_div_and", lambda x, m, n, _w=w_fn: _w(e for e in x if e % m == 0 and e % n == 0), f"{wrap}(x for x in {a0} if x % {a1} == 0 and x % {a2} == 0)", (), ("divisible", "and", "numbers", "lambda"))
        if _is_nested_seq_val(v0):
            _add("sk_seq3_sub_in_rng", lambda x, lo, hi, _w=w_fn: _w(r for r in x if min(r) >= lo and max(r) <= hi), f"{wrap}(r for r in {a0} if min(r) >= {a1} and max(r) <= {a2})", (), ("remove", "sublists", "outside", "range"))

    # =========================================================================
    # SKETCH CLASS 1B: 2-arg Sequence Pipelines `(seq, scalar)` & `(seq, seq)`
    # =========================================================================
    if arity == 2 and _is_seq_val(args0[0]):
        a1 = an[1]
        v1 = args0[1]
        if _is_seq_val(v1):
            if isinstance(exp0, (list, tuple, set)):
                wrap = "tuple" if isinstance(exp0, tuple) else ("set" if isinstance(exp0, set) else "list")
                w_fn = tuple if isinstance(exp0, tuple) else (set if isinstance(exp0, set) else list)
                if _is_nested_seq_val(v0) and _is_nested_seq_val(v1):
                    in_w = "tuple" if (exp0 and isinstance(next(iter(exp0)), tuple)) else "list"
                    iw_fn = tuple if in_w == "tuple" else list
                    for op_n, op_fn, op_s, oc in (
                        ("add", lambda u, v: u + v, "+", ("add", "sum", "matrix", "tuple")),
                        ("sub", lambda u, v: u - v, "-", ("subtract", "difference", "matrix", "tuple")),
                        ("mul", lambda u, v: u * v, "*", ("multiply", "product", "matrix", "tuple")),
                        ("mod", lambda u, v: u % v, "%", ("modulo", "remainder", "matrix", "tuple")),
                        ("fdiv", lambda u, v: u // v, "//", ("divide", "division", "matrix", "tuple")),
                        ("xor", lambda u, v: u ^ v, "^", ("xor", "matrix", "tuple")),
                    ):
                        _add(
                            f"sk_2d_zip_{op_n}",
                            lambda x, y, _op=op_fn, _w=w_fn, _iw=iw_fn: _w(_iw(_op(u, v) for u, v in zip(r1, r2)) for r1, r2 in zip(x, y)),
                            f"{wrap}({in_w}(x {op_s} y for x, y in zip(r1, r2)) for r1, r2 in zip({a0}, {a1}))",
                            (),
                            oc,
                        )
                else:
                    for op_n, op_fn, op_s, oc in (
                        ("add", lambda u, v: u + v, "x + y", ("add", "sum", "element")),
                        ("sub", lambda u, v: u - v, "x - y", ("subtract", "difference", "element")),
                        ("mul", lambda u, v: u * v, "x * y", ("multiply", "product", "element")),
                        ("div", lambda u, v: u / v, "x / y", ("divide", "division", "element")),
                        ("fdiv", lambda u, v: u // v, "x // y", ("divide", "floor", "element")),
                        ("mod", lambda u, v: u % v, "x % y", ("modulo", "remainder", "element")),
                        ("pow", lambda u, v: u ** v if abs(v) <= 20 else 1 / 0, "x ** y", ("power", "exponent", "element")),
                        ("xor", lambda u, v: u ^ v, "x ^ y", ("xor", "bitwise", "element")),
                        ("and", lambda u, v: u & v, "x & y", ("and", "bitwise", "element")),
                        ("or", lambda u, v: u | v, "x | y", ("or", "bitwise", "element")),
                        ("max", max, "max(x, y)", ("max", "maximum", "element")),
                        ("min", min, "min(x, y)", ("min", "minimum", "element")),
                        ("pair", lambda u, v: (u, v), "(x, y)", ("pair", "zip", "combine", "tuple")),
                        ("pair_l", lambda u, v: [u, v], "[x, y]", ("pair", "zip", "combine", "list")),
                    ):
                        _add(
                            f"sk_zip_{op_n}",
                            lambda x, y, _op=op_fn, _w=w_fn: _w(_op(u, v) for u, v in zip(x, y)),
                            f"{wrap}({op_s} for x, y in zip({a0}, {a1}))",
                            (),
                            oc,
                        )
                    for sn, sfn, se, sc in (
                        ("inter_ord", lambda x, y: [e for e in x if e in y], f"[x for x in {a0} if x in {a1}]", ("common", "intersection", "shared")),
                        ("diff_ord", lambda x, y: [e for e in x if e not in y], f"[x for x in {a0} if x not in {a1}]", ("difference", "remove", "not")),
                        ("symdiff_ord", lambda x, y: [e for e in x if e not in y] + [e for e in y if e not in x], f"[x for x in {a0} if x not in {a1}] + [x for x in {a1} if x not in {a0}]", ("difference", "dissimilar", "symmetric")),
                        ("inter_sort", lambda x, y: sorted(set(x) & set(y)), f"sorted(set({a0}) & set({a1}))", ("common", "intersection", "shared")),
                        ("union_sort", lambda x, y: sorted(set(x) | set(y)), f"sorted(set({a0}) | set({a1}))", ("union", "merge", "combine")),
                        ("symdiff_sort", lambda x, y: sorted(set(x) ^ set(y)), f"sorted(set({a0}) ^ set({a1}))", ("dissimilar", "symmetric", "difference")),
                        ("concat", lambda x, y: list(x) + list(y), f"list({a0}) + list({a1})", ("concatenate", "append", "combine", "join")),
                        ("interleave", lambda x, y: [e for pair in zip(x, y) for e in pair], f"[e for pair in zip({a0}, {a1}) for e in pair]", ("interleave", "alternate", "merge")),
                    ):
                        expr_w = f"{wrap}({se})" if wrap != "list" else se
                        _add(f"sk_set2_{sn}", lambda x, y, _f=sfn, _w=w_fn: _w(_f(x, y)), expr_w, (), sc)
            elif isinstance(exp0, bool):
                _add("sk_seq_subset", lambda x, y: set(y).issubset(x), f"set({a1}).issubset({a0})", (), ("subset", "sublist", "contains"))
                _add("sk_seq_common_any", lambda x, y: any(e in y for e in x), f"any(x in {a1} for x in {a0})", (), ("common", "member", "shared"))
                _add("sk_seq_disjoint", lambda x, y: set(x).isdisjoint(y), f"set({a0}).isdisjoint({a1})", (), ("disjoint", "common", "none"))
                _add("sk_seq_same_bag", lambda x, y: sorted(x) == sorted(y), f"sorted({a0}) == sorted({a1})", (), ("equal", "same", "permutation"))
            elif type(exp0) is int:
                _add("sk_seq2_match_pos", lambda x, y: sum(1 for u, v in zip(x, y) if u == v), f"sum(1 for u, v in zip({a0}, {a1}) if u == v)", (), ("same", "position", "index", "count", "identical"))
                _add("sk_seq2_diff_pos", lambda x, y: sum(1 for u, v in zip(x, y) if u != v), f"sum(1 for u, v in zip({a0}, {a1}) if u != v)", (), ("differ", "different", "position", "count"))
                _add("sk_seq2_comm_cnt", lambda x, y: len(set(x) & set(y)), f"len(set({a0}) & set({a1}))", (), ("common", "shared", "count", "elements"))
                _add("sk_seq2_dot", lambda x, y: sum(u * v for u, v in zip(x, y)), f"sum(u * v for u, v in zip({a0}, {a1}))", (), ("dot", "product", "sum", "multiply"))
        else:
            if isinstance(exp0, (list, tuple, set)):
                wrap = "tuple" if isinstance(exp0, tuple) else ("set" if isinstance(exp0, set) else "list")
                w_fn = tuple if isinstance(exp0, tuple) else (set if isinstance(exp0, set) else list)
                if _is_nested_seq_val(v0) and isinstance(v1, int):
                    for nn, nfn, ne, nc in (
                        ("rm_len_k", lambda x, k: [r for r in x if len(r) != k], f"[r for r in {a0} if len(r) != {a1}]", ("remove", "length", "tuple", "list")),
                        ("keep_len_k", lambda x, k: [r for r in x if len(r) == k], f"[r for r in {a0} if len(r) == {a1}]", ("extract", "keep", "length", "tuple", "list")),
                        ("keep_len_gt", lambda x, k: [r for r in x if len(r) > k], f"[r for r in {a0} if len(r) > {a1}]", ("greater", "longer", "length")),
                        ("extract_col", lambda x, k: [r[k] for r in x], f"[r[{a1}] for r in {a0}]", ("extract", "column", "nth", "index", "element")),
                        ("sort_col", lambda x, k: sorted(x, key=lambda r: r[k]), f"sorted({a0}, key=lambda r: r[{a1}])", ("sort", "index", "column", "nth")),
                        ("slice_each", lambda x, k: [r[:k] for r in x], f"[r[:{a1}] for r in {a0}]", ("first", "slice", "each")),
                        ("add_each_2d", lambda x, k: [[e + k for e in r] for r in x], f"[[x + {a1} for x in r] for r in {a0}]", ("add", "each", "matrix")),
                        ("mul_each_2d", lambda x, k: [[e * k for e in r] for r in x], f"[[x * {a1} for x in r] for r in {a0}]", ("multiply", "each", "matrix")),
                        ("all_div_k_tups", lambda x, k: [r for r in x if all(e % k == 0 for e in r)], f"[r for r in {a0} if all(e % {a1} == 0 for e in r)]", ("divisible", "tuples", "extract", "all")),
                        ("tups_any_in_k", lambda x, k: [r for r in x if any(e in k for e in r)] if isinstance(k, (list, tuple, set)) else 1 / 0, f"[r for r in {a0} if any(e in {a1} for e in r)]", ("extract", "tuples", "contains", "elements")),
                        ("tups_all_in_k", lambda x, k: [r for r in x if all(e in k for e in r)] if isinstance(k, (list, tuple, set)) else 1 / 0, f"[r for r in {a0} if all(e in {a1} for e in r)]", ("extract", "tuples", "all", "elements")),
                    ):
                        expr_w = f"{wrap}({ne})" if wrap != "list" else ne
                        _add(f"sk_2dk_{nn}", lambda x, k, _f=nfn, _w=w_fn: _w(_f(x, k)), expr_w, (), nc)
                for fn_n, ffn, fe, fc in (
                    ("filt_gt", lambda x, k: [e for e in x if e > k], f"[x for x in {a0} if x > {a1}]", ("greater", "larger", "more")),
                    ("filt_ge", lambda x, k: [e for e in x if e >= k], f"[x for x in {a0} if x >= {a1}]", ("greater", "least", "equal")),
                    ("filt_lt", lambda x, k: [e for e in x if e < k], f"[x for x in {a0} if x < {a1}]", ("less", "smaller", "below")),
                    ("filt_le", lambda x, k: [e for e in x if e <= k], f"[x for x in {a0} if x <= {a1}]", ("less", "most", "equal")),
                    ("filt_ne", lambda x, k: [e for e in x if e != k], f"[x for x in {a0} if x != {a1}]", ("remove", "delete", "exclude")),
                    ("filt_div", lambda x, k: [e for e in x if e % k == 0], f"[x for x in {a0} if x % {a1} == 0]", ("divisible", "multiple")),
                    ("filt_len_eq", lambda x, k: [e for e in x if len(e) == k], f"[x for x in {a0} if len(x) == {a1}]", ("length", "extract", "specified")),
                    ("filt_len_ne", lambda x, k: [e for e in x if len(e) != k], f"[x for x in {a0} if len(x) != {a1}]", ("remove", "length")),
                    ("filt_len_gt", lambda x, k: [e for e in x if len(e) > k], f"[x for x in {a0} if len(x) > {a1}]", ("longer", "greater", "length")),
                    ("filt_has", lambda x, k: [e for e in x if k in e], f"[x for x in {a0} if {a1} in x]", ("contains", "matching", "substring")),
                    ("filt_nohas", lambda x, k: [e for e in x if k not in e], f"[x for x in {a0} if {a1} not in x]", ("remove", "without", "not")),
                    ("map_add", lambda x, k: [e + k for e in x], f"[x + {a1} for x in {a0}]", ("add", "increment", "each")),
                    ("map_sub", lambda x, k: [e - k for e in x], f"[x - {a1} for x in {a0}]", ("subtract", "decrement", "each")),
                    ("map_mul", lambda x, k: [e * k for e in x], f"[x * {a1} for x in {a0}]", ("multiply", "scale", "each")),
                    ("map_pow", lambda x, k: [e ** k for e in x] if isinstance(k, int) and 0 <= k <= 12 else 1 / 0, f"[x ** {a1} for x in {a0}]", ("power", "nth", "each")),
                    ("map_mod", lambda x, k: [e % k for e in x], f"[x % {a1} for x in {a0}]", ("modulo", "remainder", "each")),
                    ("pair_after", lambda x, k: [(e, k) for e in x], f"[(x, {a1}) for x in {a0}]", ("pair", "tuple", "add")),
                    ("append_one", lambda x, k: list(x) + [k], f"list({a0}) + [{a1}]", ("append", "add", "end")),
                    ("prepend_one", lambda x, k: [k] + list(x), f"[{a1}] + list({a0})", ("prepend", "insert", "beginning")),
                    ("freq_k", lambda x, k: [u for u, c in Counter(x).items() if c == k], f"[k for k, v in collections.Counter({a0}).items() if v == {a1}]", ("frequency", "occur", "times")),
                    ("freq_ge_k", lambda x, k: [u for u, c in Counter(x).items() if c >= k], f"[k for k, v in collections.Counter({a0}).items() if v >= {a1}]", ("frequency", "least", "times")),
                    ("k_most_freq", lambda x, k: [u for u, _ in Counter(x).most_common(k)], f"[u for u, _ in collections.Counter({a0}).most_common({a1})]", ("most", "frequent", "common", "top")),
                    ("anagram_filter", lambda x, w: [s for s in x if isinstance(s, str) and isinstance(w, str) and sorted(s) == sorted(w)], f"[s for s in {a0} if sorted(s) == sorted({a1})]", ("anagram", "anagrams", "lambda", "strings")),
                    ("repeat_each_k", lambda x, k: [e for e in x for _ in range(k)] if isinstance(k, int) and 0 <= k <= 10 else 1 / 0, f"[e for e in {a0} for _ in range({a1})]", ("repeat", "duplicate", "each", "times")),
                    ("drop_every_kth", lambda x, k: [e for i, e in enumerate(x) if (i + 1) % k != 0] if isinstance(k, int) and k > 0 else 1 / 0, f"[e for i, e in enumerate({a0}) if (i + 1) % {a1} != 0]", ("remove", "drop", "every", "nth", "kth")),
                    ("split_at_k", lambda x, k: (x[:k], x[k:]) if isinstance(k, int) else 1 / 0, f"({a0}[:{a1}], {a0}[{a1}:])", ("split", "two", "parts", "length")),
                    ("take_first_k", lambda x, k: x[:k] if isinstance(k, int) else 1 / 0, f"{a0}[:{a1}]", ("first", "extract", "slice", "elements")),
                    ("take_last_k", lambda x, k: x[-k:] if isinstance(k, int) and k > 0 else 1 / 0, f"{a0}[-{a1}:]", ("last", "extract", "slice", "elements")),
                    ("every_kth", lambda x, k: x[::k] if isinstance(k, int) and k != 0 else 1 / 0, f"{a0}[::{a1}]", ("every", "nth", "kth", "elements")),
                    ("rot_left_k", lambda x, k: x[k % len(x) :] + x[: k % len(x)] if x and isinstance(k, int) else 1 / 0, f"{a0}[({a1}) % len({a0}):] + {a0}[:({a1}) % len({a0})]", ("rotate", "left", "shift")),
                    ("rot_right_k", lambda x, k: x[-(k % len(x)) :] + x[: -(k % len(x))] if x and isinstance(k, int) and (k % len(x)) else (x if x and isinstance(k, int) else 1 / 0), f"{a0}[-({a1} % len({a0})):] + {a0}[:-({a1} % len({a0}))] if ({a1} % len({a0})) else {a0}", ("rotate", "right", "shift")),
                    ("chunk_k", lambda x, k: [x[i : i + k] for i in range(0, len(x), k)] if isinstance(k, int) and k > 0 else 1 / 0, f"[{a0}[i : i + {a1}] for i in range(0, len({a0}), {a1})]", ("chunk", "split", "chunks", "size")),
                    ("nlargest_k", lambda x, k: heapq.nlargest(k, x) if isinstance(k, int) and k >= 0 else 1 / 0, f"heapq.nlargest({a1}, {a0})", ("largest", "maximum", "top", "heapq")),
                    ("nsmallest_k", lambda x, k: heapq.nsmallest(k, x) if isinstance(k, int) and k >= 0 else 1 / 0, f"heapq.nsmallest({a1}, {a0})", ("smallest", "minimum", "bottom", "heapq")),
                ):
                    imps = ("collections",) if "collections." in fe else (("heapq",) if "heapq." in fe else ())
                    expr_w = f"{wrap}({fe})" if wrap != "list" else fe
                    _add(f"sk_seqk_{fn_n}", lambda x, k, _f=ffn, _w=w_fn: _w(_f(x, k)), expr_w, imps, fc)
            elif _is_num_val(exp0):
                for cn, cfn, ce, cc in (
                    ("cnt_gt", lambda x, k: sum(1 for e in x if e > k), f"sum(1 for x in {a0} if x > {a1})", ("count", "greater", "larger")),
                    ("cnt_ge", lambda x, k: sum(1 for e in x if e >= k), f"sum(1 for x in {a0} if x >= {a1})", ("count", "greater", "least")),
                    ("cnt_lt", lambda x, k: sum(1 for e in x if e < k), f"sum(1 for x in {a0} if x < {a1})", ("count", "less", "smaller")),
                    ("cnt_le", lambda x, k: sum(1 for e in x if e <= k), f"sum(1 for x in {a0} if x <= {a1})", ("count", "less", "most")),
                    ("cnt_div", lambda x, k: sum(1 for e in x if e % k == 0), f"sum(1 for x in {a0} if x % {a1} == 0)", ("count", "divisible", "multiple")),
                    ("sum_gt", lambda x, k: sum(e for e in x if e > k), f"sum(x for x in {a0} if x > {a1})", ("sum", "greater", "larger")),
                    ("sum_lt", lambda x, k: sum(e for e in x if e < k), f"sum(x for x in {a0} if x < {a1})", ("sum", "less", "smaller")),
                    ("sum_div", lambda x, k: sum(e for e in x if e % k == 0), f"sum(x for x in {a0} if x % {a1} == 0)", ("sum", "divisible", "multiple")),
                    ("kth_small", lambda x, k: sorted(x)[k - 1], f"sorted({a0})[{a1} - 1]", ("kth", "smallest", "nth")),
                    ("kth_large", lambda x, k: sorted(x, reverse=True)[k - 1], f"sorted({a0}, reverse=True)[{a1} - 1]", ("kth", "largest", "nth")),
                    ("max_sum_k_win", lambda x, k: max(sum(x[i : i + k]) for i in range(len(x) - k + 1)) if isinstance(k, int) and 1 <= k <= len(x) else 1 / 0, f"max(sum({a0}[i : i + {a1}]) for i in range(len({a0}) - {a1} + 1))", ("maximum", "sum", "consecutive", "subarray", "window")),
                    ("cnt_pairs_sum_k", lambda x, k: sum(1 for i in range(len(x)) for j in range(i + 1, len(x)) if x[i] + x[j] == k) if len(x) <= 200 else 1 / 0, f"sum(1 for i in range(len({a0})) for j in range(i + 1, len({a0})) if {a0}[i] + {a0}[j] == {a1})", ("count", "pairs", "sum", "equal")),
                    ("cnt_pairs_diff_k", lambda x, k: sum(1 for i in range(len(x)) for j in range(i + 1, len(x)) if abs(x[i] - x[j]) == k) if len(x) <= 200 else 1 / 0, f"sum(1 for i in range(len({a0})) for j in range(i + 1, len({a0})) if abs({a0}[i] - {a0}[j]) == {a1})", ("count", "pairs", "difference", "equal")),
                    ("cnt_nested_occ", lambda x, k: sum(r.count(k) for r in x) if _is_nested_seq_val(x) else 1 / 0, f"sum(r.count({a1}) for r in {a0})", ("count", "occurrences", "nested", "sublist")),
                ):
                    _add(f"sk_seqk_sc_{cn}", cfn, ce, (), cc)
            elif isinstance(exp0, bool):
                _add("sk_all_gt", lambda x, k: all(e > k for e in x), f"all(x > {a1} for x in {a0})", (), ("all", "greater"))
                _add("sk_all_ge", lambda x, k: all(e >= k for e in x), f"all(x >= {a1} for x in {a0})", (), ("all", "greater", "equal"))
                _add("sk_all_lt", lambda x, k: all(e < k for e in x), f"all(x < {a1} for x in {a0})", (), ("all", "less"))
                _add("sk_all_div", lambda x, k: all(e % k == 0 for e in x), f"all(x % {a1} == 0 for x in {a0})", (), ("all", "divisible"))
                _add("sk_any_gt", lambda x, k: any(e > k for e in x), f"any(x > {a1} for x in {a0})", (), ("any", "greater"))
                _add("sk_cnt_ge_half", lambda x, k: x.count(k) > len(x) // 2, f"{a0}.count({a1}) > len({a0}) // 2", (), ("majority", "more", "half"))

    # =========================================================================
    # SKETCH CLASS 2: Full Typed Dictionary Comprehension & Transform Sketches
    # =========================================================================
    if isinstance(v0, dict) or isinstance(exp0, dict):
        if arity == 1 and isinstance(v0, dict):
            if isinstance(exp0, dict):
                for dn, dfn, de, dc in (
                    ("drop_none", lambda d: {k: v for k, v in d.items() if v is not None}, f"{{k: v for k, v in {a0}.items() if v is not None}}", ("drop", "remove", "empty", "none", "dictionary")),
                    ("drop_falsy", lambda d: {k: v for k, v in d.items() if v}, f"{{k: v for k, v in {a0}.items() if v}}", ("drop", "remove", "empty", "dictionary")),
                    ("sort_by_key", lambda d: dict(sorted(d.items())), f"dict(sorted({a0}.items()))", ("sort", "key", "dictionary")),
                    ("sort_by_key_desc", lambda d: dict(sorted(d.items(), reverse=True)), f"dict(sorted({a0}.items(), reverse=True))", ("sort", "key", "descending", "dictionary")),
                    ("sort_by_val", lambda d: dict(sorted(d.items(), key=lambda kv: kv[1])), f"dict(sorted({a0}.items(), key=lambda kv: kv[1]))", ("sort", "value", "ascending", "dictionary")),
                    ("sort_by_val_desc", lambda d: dict(sorted(d.items(), key=lambda kv: kv[1], reverse=True)), f"dict(sorted({a0}.items(), key=lambda kv: kv[1], reverse=True))", ("sort", "value", "descending", "dictionary")),
                    ("val_sorted", lambda d: {k: sorted(v) for k, v in d.items()}, f"{{k: sorted(v) for k, v in {a0}.items()}}", ("sort", "list", "dictionary")),
                    ("val_clear", lambda d: {k: [] for k in d}, f"{{k: [] for k in {a0}}}", ("clear", "empty", "list", "dictionary")),
                    ("val_len", lambda d: {k: len(v) for k, v in d.items()}, f"{{k: len(v) for k, v in {a0}.items()}}", ("length", "count", "dictionary")),
                    ("val_sum", lambda d: {k: sum(v) for k, v in d.items()}, f"{{k: sum(v) for k, v in {a0}.items()}}", ("sum", "values", "dictionary")),
                    ("invert_kv", lambda d: {v: k for k, v in d.items()}, f"{{v: k for k, v in {a0}.items()}}", ("invert", "swap", "reverse", "dictionary")),
                ):
                    _add(f"sk_dict1_{dn}", dfn, de, (), dc)
            elif isinstance(exp0, (list, tuple)):
                wrap = "tuple" if isinstance(exp0, tuple) else "list"
                w_fn = tuple if isinstance(exp0, tuple) else list
                _add("sk_dict_items", lambda d, _w=w_fn: _w(d.items()), f"{wrap}({a0}.items())", (), ("items", "tuples", "dictionary"))
                _add("sk_dict_sort_items", lambda d, _w=w_fn: _w(sorted(d.items(), key=lambda kv: kv[1])), f"{wrap}(sorted({a0}.items(), key=lambda kv: kv[1]))", (), ("sort", "value", "dictionary"))
                _add("sk_dict_sort_items_desc", lambda d, _w=w_fn: _w(sorted(d.items(), key=lambda kv: kv[1], reverse=True)), f"{wrap}(sorted({a0}.items(), key=lambda kv: kv[1], reverse=True))", (), ("sort", "value", "descending", "dictionary"))
                _add("sk_dict_uniq_vals", lambda d, _w=w_fn: _w(sorted({x for v in d.values() for x in (v if isinstance(v, (list, tuple, set)) else [v])})), f"{wrap}(sorted({{x for v in {a0}.values() for x in (v if isinstance(v, (list, tuple, set)) else [v])}}))", (), ("unique", "values", "dictionary"))
            elif _is_num_val(exp0):
                _add("sk_dict_sum_vals", lambda d: sum(d.values()), f"sum({a0}.values())", (), ("sum", "values", "dictionary"))
                _add("sk_dict_max_val", lambda d: max(d.values()), f"max({a0}.values())", (), ("max", "maximum", "value", "dictionary"))
                _add("sk_dict_min_val", lambda d: min(d.values()), f"min({a0}.values())", (), ("min", "minimum", "value", "dictionary"))
                _add("sk_dict_cnt_list_vals", lambda d: sum(len(v) for v in d.values() if isinstance(v, (list, tuple))), f"sum(len(v) for v in {a0}.values() if isinstance(v, (list, tuple)))", (), ("count", "items", "list", "dictionary"))
            elif isinstance(exp0, bool):
                _add("sk_dict_empty", lambda d: not bool(d), f"not bool({a0})", (), ("empty", "dictionary"))
                _add("sk_dict_all_same_v", lambda d: len(set(d.values())) <= 1, f"len(set({a0}.values())) <= 1", (), ("same", "equal", "values", "dictionary"))
        elif arity == 2 and isinstance(v0, dict) and isinstance(exp0, dict):
            a1 = an[1]
            if isinstance(args0[1], dict):
                _add("sk_dict_merge", lambda d1, d2: {**d1, **d2}, f"{{**{a0}, **{a1}}}", (), ("merge", "combine", "dictionary"))
                _add("sk_dict_add_vals", lambda d1, d2: dict(Counter(d1) + Counter(d2)), f"dict(collections.Counter({a0}) + collections.Counter({a1}))", ("collections",), ("combine", "adding", "sum", "common", "keys", "dictionary"))
            else:
                for dn, dfn, de, dc in (
                    ("filt_v_gt", lambda d, k: {u: v for u, v in d.items() if v > k}, f"{{k: v for k, v in {a0}.items() if v > {a1}}}", ("filter", "greater", "dictionary")),
                    ("filt_v_ge", lambda d, k: {u: v for u, v in d.items() if v >= k}, f"{{k: v for k, v in {a0}.items() if v >= {a1}}}", ("filter", "greater", "equal", "dictionary")),
                    ("filt_v_lt", lambda d, k: {u: v for u, v in d.items() if v < k}, f"{{k: v for k, v in {a0}.items() if v < {a1}}}", ("filter", "less", "dictionary")),
                    ("filt_v_eq", lambda d, k: {u: v for u, v in d.items() if v == k}, f"{{k: v for k, v in {a0}.items() if v == {a1}}}", ("filter", "equal", "dictionary")),
                    ("filt_k_ne", lambda d, k: {u: v for u, v in d.items() if u != k}, f"{{k: v for k, v in {a0}.items() if k != {a1}}}", ("remove", "delete", "key", "dictionary")),
                    ("filt_k_in", lambda d, k: {u: d[u] for u in k if u in d}, f"{{k: {a0}[k] for k in {a1} if k in {a0}}}", ("extract", "keys", "dictionary")),
                    ("filt_k_notin", lambda d, k: {u: v for u, v in d.items() if u not in k}, f"{{k: v for k, v in {a0}.items() if k not in {a1}}}", ("remove", "keys", "dictionary")),
                ):
                    _add(f"sk_dict2_{dn}", dfn, de, (), dc)
        elif arity == 2 and isinstance(exp0, dict) and _is_seq_val(v0):
            a1 = an[1]
            if _is_seq_val(args0[1]):
                _add("sk_dict_zip", lambda x, y: dict(zip(x, y)), f"dict(zip({a0}, {a1}))", (), ("map", "two", "lists", "dictionary"))
            else:
                _add("sk_dict_fromkeys", lambda x, y: {k: y for k in x}, f"{{k: {a1} for k in {a0}}}", (), ("dictionary", "default", "value", "keys"))
        elif arity == 3 and isinstance(exp0, dict) and all(isinstance(x, dict) for x in args0):
            _add("sk_dict_merge3", lambda x, y, z: {**x, **y, **z}, f"{{**{an[0]}, **{an[1]}, **{an[2]}}}", (), ("merge", "three", "dictionaries"))
        elif arity == 3 and isinstance(exp0, list) and all(_is_seq_val(x) for x in args0):
            _add("sk_nested_dict_3lists", lambda x, y, z: [{a: {b: c}} for a, b, c in zip(x, y, z)], f"[{{a: {{b: c}}}} for a, b, c in zip({an[0]}, {an[1]}, {an[2]})]", (), ("nested", "dictionary", "three", "lists"))

    # =========================================================================
    # SKETCH CLASS 3: 3-arg Sequence & String Operations
    # =========================================================================
    if arity == 3:
        a1, a2 = an[1], an[2]
        if isinstance(v0, str) and isinstance(args0[1], str) and isinstance(args0[2], str):
            _add("sk_str3_replace", lambda s, u, v: s.replace(u, v), f"{a0}.replace({a1}, {a2})", (), ("replace", "string"))
            _add("sk_str3_replace1", lambda s, u, v: s.replace(u, v, 1), f"{a0}.replace({a1}, {a2}, 1)", (), ("replace", "first", "string"))
        if _is_seq_val(v0) and _is_seq_val(args0[1]) and _is_seq_val(args0[2]) and isinstance(exp0, (list, tuple)):
            wrap = "tuple" if isinstance(exp0, tuple) else "list"
            w_fn = tuple if isinstance(exp0, tuple) else list
            _add("sk_zip3_add", lambda x, y, z, _w=w_fn: _w(u + v + w for u, v, w in zip(x, y, z)), f"{wrap}(x + y + z for x, y, z in zip({a0}, {a1}, {a2}))", (), ("add", "sum", "three", "lists", "tuples"))
            _add("sk_zip3_mul", lambda x, y, z, _w=w_fn: _w(u * v * w for u, v, w in zip(x, y, z)), f"{wrap}(x * y * z for x, y, z in zip({a0}, {a1}, {a2}))", (), ("multiply", "three", "lists", "tuples"))
            _add("sk_zip3_tup", lambda x, y, z, _w=w_fn: _w(zip(x, y, z)), f"{wrap}(zip({a0}, {a1}, {a2}))", (), ("zip", "three", "lists", "tuples"))
            _add("sk_inter3", lambda x, y, z, _w=w_fn: _w(sorted(set(x) & set(y) & set(z))), f"{wrap}(sorted(set({a0}) & set({a1}) & set({a2})))", (), ("common", "three", "lists", "tuples"))
        if _is_seq_val(v0) and _is_num_val(args0[1]) and _is_num_val(args0[2]):
            if isinstance(exp0, (list, tuple)):
                wrap = "tuple" if isinstance(exp0, tuple) else "list"
                w_fn = tuple if isinstance(exp0, tuple) else list
                _add("sk_seq3_range", lambda x, lo, hi, _w=w_fn: _w(e for e in x if lo <= e <= hi), f"{wrap}(x for x in {a0} if {a1} <= x <= {a2})", (), ("range", "between", "filter"))
                _add("sk_seq3_slice", lambda x, lo, hi, _w=w_fn: _w(x[lo:hi]), f"{wrap}({a0}[{a1}:{a2}])", (), ("slice", "sublist", "range"))
                _add("sk_seq3_slice_inc", lambda x, lo, hi, _w=w_fn: _w(x[lo : hi + 1]), f"{wrap}({a0}[{a1}:{a2} + 1])", (), ("slice", "sublist", "range"))
                _add("sk_seq3_repl", lambda x, u, v, _w=w_fn: _w(v if e == u else e for e in x), f"{wrap}({a2} if x == {a1} else x for x in {a0})", (), ("replace", "element"))
            elif type(exp0) is int:
                _add("sk_seq3_cnt_range", lambda x, lo, hi: sum(1 for e in x if lo <= e <= hi), f"sum(1 for x in {a0} if {a1} <= x <= {a2})", (), ("count", "range", "between"))
                _add("sk_seq3_sum_range", lambda x, lo, hi: sum(x[lo : hi + 1]), f"sum({a0}[{a1}:{a2} + 1])", (), ("sum", "range", "indices"))

    # =========================================================================
    # SKETCH CLASS 4: Prompt-Conditioned Geometry & Figurate Number Formulas
    # =========================================================================
    geo_cues = {
        "area", "volume", "surface", "perimeter", "circumference", "diagonal", "cylinder",
        "cone", "sphere", "hemisphere", "cube", "cuboid", "prism", "pyramid", "polygon",
        "pentagon", "hexagon", "heptagon", "octagon", "rhombus", "parallelogram", "trapezium",
        "trapezoid", "triangle", "circle", "sector", "arc", "radian", "degree", "lateral",
        "square", "rectangle",
    }
    if bool(prompt_lemmas & geo_cues) and all(_is_num_val(x) for x in args0) and _is_num_val(exp0):
        if arity == 1:
            for gn, gfn, ge, gi, gc in (
                ("cube_surf", lambda x: 6 * (x ** 2), f"6 * ({a0} ** 2)", (), ("surface", "area", "cube")),
                ("cube_lat", lambda x: 4 * (x ** 2), f"4 * ({a0} ** 2)", (), ("lateral", "surface", "cube")),
                ("cube_vol", lambda x: x ** 3, f"({a0} ** 3)", (), ("volume", "cube")),
                ("sq_perim", lambda x: 4 * x, f"4 * {a0}", (), ("perimeter", "square")),
                ("pent_perim", lambda x: 5 * x, f"5 * {a0}", (), ("perimeter", "pentagon")),
                ("hex_perim", lambda x: 6 * x, f"6 * {a0}", (), ("perimeter", "hexagon")),
                ("sphere_vol", lambda x: (4.0 / 3.0) * math.pi * (x ** 3), f"(4.0 / 3.0) * math.pi * ({a0} ** 3)", ("math",), ("volume", "sphere")),
                ("sphere_vol_31415", lambda x: (4.0 / 3.0) * 3.1415 * (x ** 3), f"(4.0 / 3.0) * 3.1415 * ({a0} ** 3)", (), ("volume", "sphere")),
                ("sphere_surf", lambda x: 4.0 * math.pi * (x ** 2), f"4.0 * math.pi * ({a0} ** 2)", ("math",), ("surface", "area", "sphere")),
                ("sphere_surf_31415", lambda x: 4.0 * 3.1415 * (x ** 2), f"4.0 * 3.1415 * ({a0} ** 2)", (), ("surface", "area", "sphere")),
                ("eq_tri_area", lambda x: (math.sqrt(3) / 4.0) * (x ** 2), f"(math.sqrt(3) / 4.0) * ({a0} ** 2)", ("math",), ("area", "equilateral", "triangle")),
                ("hex_area", lambda x: (3.0 * math.sqrt(3) / 2.0) * (x ** 2), f"(3.0 * math.sqrt(3) / 2.0) * ({a0} ** 2)", ("math",), ("area", "hexagon")),
                ("oct_area", lambda x: 2.0 * (1.0 + math.sqrt(2)) * (x ** 2), f"2.0 * (1.0 + math.sqrt(2)) * ({a0} ** 2)", ("math",), ("area", "octagon")),
                ("tetra_vol", lambda x: (x ** 3) / (6.0 * math.sqrt(2)), f"({a0} ** 3) / (6.0 * math.sqrt(2))", ("math",), ("volume", "tetrahedron")),
                ("circ_area_31415", lambda x: 3.1415 * (x ** 2), f"3.1415 * ({a0} ** 2)", (), ("area", "circle", "cylinder", "top", "bottom")),
                ("circ_perim_31415", lambda x: 2.0 * 3.1415 * x, f"2.0 * 3.1415 * {a0}", (), ("circumference", "perimeter", "circle")),
            ):
                _add(f"sk_geo1_{gn}", gfn, ge, gi, gc)
        elif arity == 2:
            a1 = an[1]
            for gn, gfn, ge, gi, gc in (
                ("cyl_vol_pi", lambda r, h: math.pi * (r ** 2) * h, f"math.pi * ({a0} ** 2) * {a1}", ("math",), ("volume", "cylinder")),
                ("cyl_vol_31415", lambda r, h: 3.1415 * (r ** 2) * h, f"3.1415 * ({a0} ** 2) * {a1}", (), ("volume", "cylinder")),
                ("cyl_surf_pi", lambda r, h: 2.0 * math.pi * r * (r + h), f"2.0 * math.pi * {a0} * ({a0} + {a1})", ("math",), ("surface", "area", "cylinder")),
                ("cyl_surf_31415", lambda r, h: 2.0 * 3.1415 * r * (r + h), f"2.0 * 3.1415 * {a0} * ({a0} + {a1})", (), ("surface", "area", "cylinder")),
                ("cyl_lat_pi", lambda r, h: 2.0 * math.pi * r * h, f"2.0 * math.pi * {a0} * {a1}", ("math",), ("lateral", "surface", "cylinder")),
                ("cyl_lat_31415", lambda r, h: 2.0 * 3.1415 * r * h, f"2.0 * 3.1415 * {a0} * {a1}", (), ("lateral", "surface", "cylinder")),
                ("cone_vol_pi", lambda r, h: (1.0 / 3.0) * math.pi * (r ** 2) * h, f"(1.0 / 3.0) * math.pi * ({a0} ** 2) * {a1}", ("math",), ("volume", "cone")),
                ("cone_surf_pi", lambda r, h: math.pi * r * (r + math.sqrt(r ** 2 + h ** 2)), f"math.pi * {a0} * ({a0} + math.sqrt({a0} ** 2 + {a1} ** 2))", ("math",), ("surface", "area", "cone")),
                ("cone_lat_pi", lambda r, h: math.pi * r * math.sqrt(r ** 2 + h ** 2), f"math.pi * {a0} * math.sqrt({a0} ** 2 + {a1} ** 2)", ("math",), ("lateral", "surface", "cone")),
                ("reg_poly_area", lambda n, s: (n * (s ** 2)) / (4.0 * math.tan(math.pi / n)), f"({a0} * ({a1} ** 2)) / (4.0 * math.tan(math.pi / {a0}))", ("math",), ("area", "regular", "polygon")),
                ("rhombus_area", lambda x, y: 0.5 * x * y, f"0.5 * {a0} * {a1}", (), ("area", "rhombus", "triangle")),
                ("rect_perim", lambda x, y: 2 * (x + y), f"2 * ({a0} + {a1})", (), ("perimeter", "rectangle", "parallelogram")),
                ("sq_pyr_surf", lambda b, s: (b ** 2) + 2 * b * s, f"({a0} ** 2) + 2 * {a0} * {a1}", (), ("surface", "area", "square", "pyramid")),
                ("tri_pyr_vol", lambda b, h: (1.0 / 3.0) * (b ** 2) * h, f"(1.0 / 3.0) * ({a0} ** 2) * {a1}", (), ("volume", "pyramid")),
            ):
                _add(f"sk_geo2_{gn}", gfn, ge, gi, gc)
        elif arity == 3:
            a1, a2 = an[1], an[2]
            for gn, gfn, ge, gi, gc in (
                ("cuboid_surf", lambda x, y, z: 2 * (x * y + y * z + x * z), f"2 * ({a0} * {a1} + {a1} * {a2} + {a0} * {a2})", (), ("surface", "area", "cuboid")),
                ("cuboid_lat", lambda x, y, z: 2 * z * (x + y), f"2 * {a2} * ({a0} + {a1})", (), ("lateral", "surface", "cuboid")),
                ("tri_prism_vol", lambda x, y, z: 0.5 * x * y * z, f"0.5 * {a0} * {a1} * {a2}", (), ("volume", "triangular", "prism")),
                ("trap_area", lambda x, y, z: 0.5 * (x + y) * z, f"0.5 * ({a0} + {a1}) * {a2}", (), ("area", "trapezium", "trapezoid")),
            ):
                _add(f"sk_geo3_{gn}", gfn, ge, gi, gc)

    # Figurate & Closed-Form Integer Sequences (prompt-guarded!)
    if (
        arity == 1
        and type(v0) is int
        and type(exp0) is int
        and bool(prompt_lemmas & {"nth", "number", "series", "sum", "star", "centered", "tetrahedral", "octahedral", "catalan", "hexagonal", "pentagonal", "heptagonal", "octagonal", "nonagonal", "decagonal"})
    ):
        for sn, sfn, se, si, sc in (
            ("star_num", lambda n: 6 * n * (n - 1) + 1, f"6 * {a0} * ({a0} - 1) + 1", (), ("star", "nth", "number")),
            ("centered_hex", lambda n: 3 * n * (n - 1) + 1, f"3 * {a0} * ({a0} - 1) + 1", (), ("centered", "hexagonal", "nth", "number")),
            ("centered_pent", lambda n: (5 * n * (n - 1)) // 2 + 1, f"(5 * {a0} * ({a0} - 1)) // 2 + 1", (), ("centered", "pentagonal", "nth", "number")),
            ("tetrahedral", lambda n: n * (n + 1) * (n + 2) // 6, f"{a0} * ({a0} + 1) * ({a0} + 2) // 6", (), ("tetrahedral", "nth", "number")),
            ("octahedral", lambda n: n * (2 * n * n + 1) // 3, f"{a0} * (2 * {a0} * {a0} + 1) // 3", (), ("octahedral", "nth", "number")),
            ("catalan", lambda n: math.comb(2 * n, n) // (n + 1) if 0 <= n <= 50 else 1 / 0, f"math.comb(2 * {a0}, {a0}) // ({a0} + 1)", ("math",), ("catalan", "nth", "number")),
            ("sum_n_odd_sq", lambda n: n * (2 * n - 1) * (2 * n + 1) // 3, f"{a0} * (2 * {a0} - 1) * (2 * {a0} + 1) // 3", (), ("sum", "squares", "odd", "natural")),
            ("sum_n_even_sq", lambda n: 2 * n * (n + 1) * (2 * n + 1) // 3, f"2 * {a0} * ({a0} + 1) * (2 * {a0} + 1) // 3", (), ("sum", "squares", "even", "natural")),
            ("sum_n_odd_cube", lambda n: (n ** 2) * (2 * (n ** 2) - 1), f"({a0} ** 2) * (2 * ({a0} ** 2) - 1)", (), ("sum", "cubes", "odd", "natural")),
            ("sum_n_even_cube", lambda n: 2 * ((n * (n + 1)) ** 2), f"2 * (({a0} * ({a0} + 1)) ** 2)", (), ("sum", "cubes", "even", "natural")),
            ("sum_n_4th", lambda n: sum(i ** 4 for i in range(1, n + 1)) if 0 <= n <= 200 else 1 / 0, f"sum(i ** 4 for i in range(1, {a0} + 1))", (), ("sum", "fourth", "power", "natural")),
            ("sum_n_5th", lambda n: sum(i ** 5 for i in range(1, n + 1)) if 0 <= n <= 200 else 1 / 0, f"sum(i ** 5 for i in range(1, {a0} + 1))", (), ("sum", "fifth", "power", "natural")),
            ("sum_even_n", lambda n: n * (n + 1), f"{a0} * ({a0} + 1)", (), ("sum", "first", "even", "natural")),
            ("sum_odd_n", lambda n: n * n, f"{a0} * {a0}", (), ("sum", "first", "odd", "natural")),
        ):
            _add(f"sk_seqn_{sn}", sfn, se, si, sc)

    # Prompt-extracted string-constant replacements & regex findall (1-arg str)
    if arity == 1 and isinstance(v0, str) and isinstance(exp0, (str, list)):
        s_consts = consts["str"][:5]
        if isinstance(exp0, str) and len(s_consts) >= 2:
            for c_a in s_consts[:4]:
                if not c_a or c_a not in v0:
                    continue
                for c_b in s_consts[:4]:
                    if c_a != c_b:
                        _add(f"sk_str_repl_{len(specs)}", lambda s, _a=c_a, _b=c_b: s.replace(_a, _b), f"{a0}.replace({c_a!r}, {c_b!r})", (), ("replace", "abbreviate", "substitute"))
        if isinstance(exp0, list):
            for k_val in consts["int"][:3]:
                if 1 <= k_val <= 20:
                    pat_eq = r"\b\w{" + str(k_val) + r"}\b"
                    pat_ge = r"\b\w{" + str(k_val) + r",}\b"
                    _add(f"sk_re_wlen_{k_val}", lambda s, _p=pat_eq: re.findall(_p, s), f"re.findall(r'{pat_eq}', {a0})", ("re",), ("words", "length", "characters", "regex"))
                    _add(f"sk_re_wge_{k_val}", lambda s, _p=pat_ge: re.findall(_p, s), f"re.findall(r'{pat_ge}', {a0})", ("re",), ("words", "least", "length", "regex"))
            for rn, rpat, rc in (
                ("upper_words", r"[A-Z][a-z]+", ("uppercase", "lowercase", "words", "regex")),
                ("lower_under", r"[a-z]+_[a-z]+", ("lowercase", "underscore", "regex")),
                ("digits_re", r"\d+", ("numbers", "digits", "extract", "regex")),
                ("quoted_re", r'"(.*?)"', ("quotation", "quotes", "between", "regex")),
            ):
                _add(f"sk_re_find_{rn}", lambda s, _p=rpat: re.findall(_p, s), f"re.findall(r'{rpat}', {a0})", ("re",), rc)

    # FAST TWO-STAGE FILTER: evaluate native Python closures FIRST (~0.01ms), compile ONLY hits!
    passing: list[tuple[str, Callable[..., Any], str, tuple[str, ...]]] = []
    seen_codes: set[str] = set()
    evals = 0

    for sid, fast_fn, expr, imps, cues in specs:
        if len(passing) >= max_candidates:
            break
        evals += 1
        if not eval_public_fn(fast_fn):
            continue
        code = _build_fn_code(ep, an, (f"return {expr}",), imps)
        if code in seen_codes:
            continue
        seen_codes.add(code)
        fn = safe_exec_function(code, ep, setup)
        if fn is None:
            continue
        if eval_public_fn(fn):
            passing.append((code, fn, sid, cues))

    return (passing, evals)


def mine_single_hole_train_abstractions(
    concrete_train_programs: Sequence[Any],
    *,
    max_abstractions: int = 80,
) -> list[StitchAbstraction]:
    """Mine reusable 1-hole Stitch abstractions strictly from canonicalized MBPP train programs (`511..974`)."""
    seen_tpls: set[str] = set()
    out: list[StitchAbstraction] = []

    for cp in concrete_train_programs:
        if len(out) >= max_abstractions:
            break
        if cp.ast_size > 48 or cp.arity not in (1, 2):
            continue
        code = cp.canonical_code
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue

        str_lits: list[str] = []
        int_lits: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str) and 1 <= len(node.value) <= 24:
                    if node.value not in ("Found a match!", "Not matched!", "YES", "NO", "Yes", "No", ""):
                        str_lits.append(node.value)
                elif type(node.value) is int and 2 <= node.value <= 20:
                    int_lits.append(node.value)

        hole_kind = ""
        target_repr = ""
        if len(str_lits) == 1:
            lit = str_lits[0]
            hole_kind = "regex" if ("re." in code and any(ch in lit for ch in "\\[]+*?^$")) else "const_str"
            target_repr = repr(lit)
        elif len(int_lits) == 1 and not str_lits:
            hole_kind = "const_int"
            target_repr = repr(int_lits[0])
        else:
            continue

        if target_repr not in code or code.count(target_repr) != 1:
            continue
        tpl = code.replace(target_repr, "__S18_H0__", 1)
        if tpl in seen_tpls:
            continue
        seen_tpls.add(tpl)

        holes = (HoleSpec("__S18_H0__", hole_kind, "str" if hole_kind != "const_int" else "int"),)
        hv = encode_skill_hv(cp.cue_tokens, cp.arity, cp.arg_types, cp.ret_type, (hole_kind,))
        out.append(
            StitchAbstraction(
                abstraction_id=f"s23_mined_1h_{len(out):03d}",
                origin="stitch_mined_train",
                arity=cp.arity,
                arg_types=cp.arg_types,
                ret_type=cp.ret_type,
                template_code=tpl,
                holes=holes,
                cue_tokens=cp.cue_tokens,
                support_count=1,
                mdl_gain_bits=48,
                ast_size=cp.ast_size,
                shard_hv=hv,
            )
        )

    return out
