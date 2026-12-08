"""Typed Bottom-Up Enumerative Search with Quotient E-Graph Observational Equivalence (Stage S18 Pillar 2).

Uses Mirror 7's ``QuotientEGraph`` to collapse all synthesized sub-expressions producing identical
output tuples across public I/O examples into a single shortest-MDL equivalence class representative.
Supports:
- Depth 0 -> 1 -> 2 -> 3 typed bottom-up composition across scalars, strings, lists, tuples,
  nested matrices, sets, dicts, and booleans.
- O(k) tuple/pair decomposition lookup directly from the QE-OE value table when output is a tuple.
- Property-signature-guided operator selection (BUSTLE + SHARD Resonator).
- Strictly bounded runtime & memory (safe arithmetic, capped container sizes, zero runaway loops).
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import heapq
import itertools
import math
import re
import statistics
from typing import Any, Callable, Sequence

from mirror_crystal.quotient_egraph_resonator import ENode, QuotientEGraph
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    infer_value_type,
)
from research.synthesis_v2_s18.io_parser import extract_task_constants
from research.synthesis_v2_s18.property_signatures import PropertySignature
from research.synthesis_v2_s18.sandbox import outputs_match


@dataclass(frozen=True)
class OEExpr:
    """One equivalence-class representative expression inside the bottom-up QE-OE table."""

    expr_code: str
    sexpr: Any
    val_type: str
    values: tuple[Any, ...]
    cost: int
    imports: frozenset[str]
    eclass_id: int
    depth: int


@dataclass(frozen=True)
class OESearchResult:
    """Passing expressions + near-misses for CEGIS + exact Quotient E-Graph OE statistics."""

    solutions: tuple[tuple[str, frozenset[str], int], ...]  # (expr_code, imports, cost)
    evaluated_candidates: int
    unique_eclasses: int
    oe_merges: int
    egraph_enodes: int
    near_misses: tuple[tuple[str, frozenset[str], int, tuple[Any, ...]], ...] = ()


def _obs_signature_one(val: Any, depth: int = 0) -> Any:
    """Convert one runtime value into a type-distinguishing hashable key (bounded for speed/RAM)."""
    if depth > 4:
        return ("depth_cap", type(val).__name__)
    if val is None:
        return ("none",)
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        if val.bit_length() > 256:
            raise ValueError("oe_int_too_large")
        return ("int", val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ("float", str(val))
        return ("float", round(val, 6))
    if isinstance(val, str):
        if len(val) > 800:
            raise ValueError("oe_str_too_long")
        return ("str", val)
    if isinstance(val, list):
        if len(val) > 200:
            raise ValueError("oe_list_too_long")
        return ("list", tuple(_obs_signature_one(x, depth + 1) for x in val))
    if isinstance(val, tuple):
        if len(val) > 200:
            raise ValueError("oe_tuple_too_long")
        return ("tuple", tuple(_obs_signature_one(x, depth + 1) for x in val))
    if isinstance(val, set):
        if len(val) > 200:
            raise ValueError("oe_set_too_long")
        items = sorted((_obs_signature_one(x, depth + 1) for x in val), key=repr)
        return ("set", tuple(items))
    if isinstance(val, dict):
        if len(val) > 200:
            raise ValueError("oe_dict_too_long")
        items = sorted(
            ((_obs_signature_one(k, depth + 1), _obs_signature_one(v, depth + 1)) for k, v in val.items()),
            key=repr,
        )
        return ("dict", tuple(items))
    raise ValueError(f"oe_unsupported_type:{type(val).__name__}")


def obs_signature(values: Sequence[Any]) -> tuple[Any, ...] | None:
    try:
        return tuple(_obs_signature_one(v) for v in values)
    except Exception:
        return None


def _safe_b_pow(a: Any, b: Any) -> Any:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(b) > 30 or (abs(a) > 500 and abs(b) > 6) or (a < 0 and isinstance(b, float)):
            raise ValueError("pow_cap")
        return a ** b
    raise TypeError("pow_type")


def _safe_b_mul(a: Any, b: Any) -> Any:
    if isinstance(a, (list, tuple, str)) and isinstance(b, int):
        if b < 0 or len(a) * b > 400:
            raise ValueError("seq_mul_cap")
        return a * b
    if isinstance(b, (list, tuple, str)) and isinstance(a, int):
        if a < 0 or len(b) * a > 400:
            raise ValueError("seq_mul_cap")
        return a * b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return a * b
    raise TypeError("mul_type")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple))


def _is_num_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(_is_num(x) for x in v)


def _is_int_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(_is_int(x) for x in v)


def _is_str_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, str) for x in v)


def _is_nested_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, (list, tuple)) for x in v)


def _deep_flatten_vals(seq: Any) -> list[Any]:
    out: list[Any] = []
    stack = [seq]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            for item in reversed(cur):
                stack.append(item)
        else:
            out.append(cur)
        if len(out) > 250:
            raise ValueError("flatten_cap")
    return out


def _is_prime_fast(n: int) -> bool:
    if not _is_int(n) or n < 2 or n > 500000:
        raise ValueError("prime_range")
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _build_unary_ops() -> list[tuple[str, str, int, frozenset[str], Callable[[Any], bool], Callable[[Any], Any], Callable[[str], str]]]:
    """Return universal typed unary Python operators: (op_id, family, cost, imports, guard, fn, render)."""
    return [
        # --- Numeric unary ---
        ("abs", "num", 1, frozenset(), _is_num, abs, lambda s: f"abs({s})"),
        ("neg", "num", 1, frozenset(), _is_num, lambda x: -x, lambda s: f"(-({s}))"),
        ("inc1", "num", 1, frozenset(), _is_int, lambda x: x + 1, lambda s: f"({s} + 1)"),
        ("dec1", "num", 1, frozenset(), _is_int, lambda x: x - 1, lambda s: f"({s} - 1)"),
        ("dbl", "num", 1, frozenset(), _is_num, lambda x: x * 2, lambda s: f"(2 * ({s}))"),
        ("half_f", "num", 2, frozenset(), _is_num, lambda x: x / 2, lambda s: f"(({s}) / 2)"),
        ("half_i", "num", 2, frozenset(), _is_int, lambda x: x // 2, lambda s: f"(({s}) // 2)"),
        ("sq", "num", 1, frozenset(), lambda x: _is_num(x) and abs(x) <= 10**6, lambda x: x * x, lambda s: f"(({s}) * ({s}))"),
        ("cube", "num", 2, frozenset(), lambda x: _is_num(x) and abs(x) <= 10**4, lambda x: x ** 3, lambda s: f"(({s}) ** 3)"),
        ("mod2", "num", 2, frozenset(), _is_int, lambda x: x % 2, lambda s: f"(({s}) % 2)"),
        ("mod10", "num", 2, frozenset(), _is_int, lambda x: abs(x) % 10, lambda s: f"(abs({s}) % 10)"),
        ("is_even", "pred", 2, frozenset(), _is_int, lambda x: x % 2 == 0, lambda s: f"(({s}) % 2 == 0)"),
        ("is_odd", "pred", 2, frozenset(), _is_int, lambda x: x % 2 != 0, lambda s: f"(({s}) % 2 != 0)"),
        ("is_pos", "pred", 2, frozenset(), _is_num, lambda x: x > 0, lambda s: f"(({s}) > 0)"),
        ("sqrt", "num", 2, frozenset({"math"}), lambda x: _is_num(x) and x >= 0, math.sqrt, lambda s: f"math.sqrt({s})"),
        ("isqrt", "num", 2, frozenset({"math"}), lambda x: _is_int(x) and x >= 0, math.isqrt, lambda s: f"math.isqrt({s})"),
        ("int_cast", "num", 1, frozenset(), lambda x: isinstance(x, float) or (isinstance(x, str) and x.strip().lstrip("+-").isdigit()), int, lambda s: f"int({s})"),
        ("float_cast", "num", 2, frozenset(), lambda x: _is_int(x) or isinstance(x, str), float, lambda s: f"float({s})"),
        ("round0", "num", 2, frozenset(), lambda x: isinstance(x, float), round, lambda s: f"round({s})"),
        ("floor", "num", 2, frozenset({"math"}), lambda x: isinstance(x, float), math.floor, lambda s: f"math.floor({s})"),
        ("ceil", "num", 2, frozenset({"math"}), lambda x: isinstance(x, float), math.ceil, lambda s: f"math.ceil({s})"),
        ("to_str", "str", 1, frozenset(), lambda x: _is_int(x) or isinstance(x, float), str, lambda s: f"str({s})"),
        ("bin_str", "num", 2, frozenset(), lambda x: _is_int(x) and x >= 0, lambda x: bin(x)[2:], lambda s: f"bin({s})[2:]"),
        ("bin_ones", "num", 2, frozenset(), lambda x: _is_int(x) and x >= 0, lambda x: bin(x).count("1"), lambda s: f"bin({s}).count('1')"),
        ("hex_str", "num", 2, frozenset(), lambda x: _is_int(x) and x >= 0, lambda x: hex(x)[2:], lambda s: f"hex({s})[2:]"),
        ("digit_sum", "num", 2, frozenset(), _is_int, lambda x: sum(int(c) for c in str(abs(x))), lambda s: f"sum(int(c) for c in str(abs({s})))"),
        ("digits_list", "num", 2, frozenset(), lambda x: _is_int(x) and x >= 0, lambda x: [int(c) for c in str(x)], lambda s: f"[int(c) for c in str({s})]"),
        ("sum_n", "num", 2, frozenset(), lambda x: _is_int(x) and 0 <= x <= 10**6, lambda x: x * (x + 1) // 2, lambda s: f"(({s}) * (({s}) + 1) // 2)"),
        ("sum_sq_n", "num", 3, frozenset(), lambda x: _is_int(x) and 0 <= x <= 10**5, lambda x: x * (x + 1) * (2 * x + 1) // 6, lambda s: f"(({s}) * (({s}) + 1) * (2 * ({s}) + 1) // 6)"),
        ("sum_cube_n", "num", 3, frozenset(), lambda x: _is_int(x) and 0 <= x <= 10**4, lambda x: (x * (x + 1) // 2) ** 2, lambda s: f"((({s}) * (({s}) + 1) // 2) ** 2)"),
        ("factorial", "num", 2, frozenset({"math"}), lambda x: _is_int(x) and 0 <= x <= 25, math.factorial, lambda s: f"math.factorial({s})"),
        ("circle_area", "num", 3, frozenset({"math"}), lambda x: _is_num(x) and x >= 0, lambda x: math.pi * x * x, lambda s: f"(math.pi * ({s}) * ({s}))"),
        ("circle_circ", "num", 3, frozenset({"math"}), lambda x: _is_num(x) and x >= 0, lambda x: 2.0 * math.pi * x, lambda s: f"(2.0 * math.pi * ({s}))"),
        ("deg2rad", "num", 3, frozenset({"math"}), _is_num, math.radians, lambda s: f"math.radians({s})"),
        ("rad2deg", "num", 3, frozenset({"math"}), _is_num, math.degrees, lambda s: f"math.degrees({s})"),
        ("range_0", "num", 2, frozenset(), lambda x: _is_int(x) and 0 <= x <= 120, lambda x: list(range(x)), lambda s: f"list(range({s}))"),
        ("range_1", "num", 2, frozenset(), lambda x: _is_int(x) and 0 <= x <= 120, lambda x: list(range(1, x + 1)), lambda s: f"list(range(1, ({s}) + 1))"),
        ("is_pow2", "pred", 3, frozenset(), _is_int, lambda x: x > 0 and (x & (x - 1)) == 0, lambda s: f"(({s}) > 0 and (({s}) & (({s}) - 1)) == 0)"),
        ("is_prime", "pred", 3, frozenset(), lambda x: _is_int(x) and -100 <= x <= 200000, lambda x: x >= 2 and all(x % d != 0 for d in range(2, int(x ** 0.5) + 1)), lambda s: f"(({s}) >= 2 and all(({s}) % d != 0 for d in range(2, int(({s}) ** 0.5) + 1)))"),
        ("div_sum", "num", 3, frozenset(), lambda x: _is_int(x) and 1 <= x <= 5000, lambda x: sum(i for i in range(1, x + 1) if x % i == 0), lambda s: f"sum(i for i in range(1, ({s}) + 1) if ({s}) % i == 0)"),
        ("prop_div_sum", "num", 3, frozenset(), lambda x: _is_int(x) and 1 <= x <= 5000, lambda x: sum(i for i in range(1, x) if x % i == 0), lambda s: f"sum(i for i in range(1, {s}) if ({s}) % i == 0)"),

        # --- String unary ---
        ("str_len", "str", 1, frozenset(), lambda x: isinstance(x, str), len, lambda s: f"len({s})"),
        ("str_lower", "str", 1, frozenset(), lambda x: isinstance(x, str), lambda x: x.lower(), lambda s: f"({s}).lower()"),
        ("str_upper", "str", 1, frozenset(), lambda x: isinstance(x, str), lambda x: x.upper(), lambda s: f"({s}).upper()"),
        ("str_swap", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.swapcase(), lambda s: f"({s}).swapcase()"),
        ("str_title", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.title(), lambda s: f"({s}).title()"),
        ("str_cap", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.capitalize(), lambda s: f"({s}).capitalize()"),
        ("str_strip", "str", 1, frozenset(), lambda x: isinstance(x, str), lambda x: x.strip(), lambda s: f"({s}).strip()"),
        ("str_rev", "str", 1, frozenset(), lambda x: isinstance(x, str), lambda x: x[::-1], lambda s: f"({s})[::-1]"),
        ("str_split", "str", 1, frozenset(), lambda x: isinstance(x, str), lambda x: x.split(), lambda s: f"({s}).split()"),
        ("str_list", "str", 1, frozenset(), lambda x: isinstance(x, str), list, lambda s: f"list({s})"),
        ("str_set", "str", 2, frozenset(), lambda x: isinstance(x, str), set, lambda s: f"set({s})"),
        ("str_sorted_join", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: "".join(sorted(x)), lambda s: f"''.join(sorted({s}))"),
        ("str_nospace", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.replace(" ", ""), lambda s: f"({s}).replace(' ', '')"),
        ("str_even_idx", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x[::2], lambda s: f"({s})[::2]"),
        ("str_odd_idx", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x[1::2], lambda s: f"({s})[1::2]"),
        ("str_is_pal", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x == x[::-1], lambda s: f"(({s}) == ({s})[::-1])"),
        ("str_cnt_vow", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: sum(1 for c in x.lower() if c in "aeiou"), lambda s: f"sum(1 for c in ({s}).lower() if c in 'aeiou')"),
        ("str_cnt_upp", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: sum(1 for c in x if c.isupper()), lambda s: f"sum(1 for c in ({s}) if c.isupper())"),
        ("str_cnt_low", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: sum(1 for c in x if c.islower()), lambda s: f"sum(1 for c in ({s}) if c.islower())"),
        ("str_cnt_dig", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: sum(1 for c in x if c.isdigit()), lambda s: f"sum(1 for c in ({s}) if c.isdigit())"),
        ("str_rm_vow", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: "".join(c for c in x if c.lower() not in "aeiou"), lambda s: f"''.join(c for c in ({s}) if c.lower() not in 'aeiou')"),
        ("str_only_alnum", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: "".join(c for c in x if c.isalnum()), lambda s: f"''.join(c for c in ({s}) if c.isalnum())"),
        ("str_dedup", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: "".join(dict.fromkeys(x)), lambda s: f"''.join(dict.fromkeys({s}))"),
        ("str_re_ints", "regex", 2, frozenset({"re"}), lambda x: isinstance(x, str), lambda x: [int(m) for m in re.findall(r"-?\d+", x)], lambda s: f"[int(m) for m in re.findall(r'-?\\d+', {s})]"),
        ("str_re_words", "regex", 2, frozenset({"re"}), lambda x: isinstance(x, str), lambda x: re.findall(r"[A-Za-z0-9]+", x), lambda s: f"re.findall(r'[A-Za-z0-9]+', {s})"),
        ("str_re_upper", "regex", 2, frozenset({"re"}), lambda x: isinstance(x, str), lambda x: re.findall(r"[A-Z][^A-Z]*", x), lambda s: f"re.findall(r'[A-Z][^A-Z]*', {s})"),

        # --- Sequence (list / tuple) unary ---
        ("seq_len", "seq", 1, frozenset(), _is_seq, len, lambda s: f"len({s})"),
        ("seq_sorted", "seq", 1, frozenset(), _is_seq, sorted, lambda s: f"sorted({s})"),
        ("seq_sorted_desc", "seq", 2, frozenset(), _is_seq, lambda x: sorted(x, reverse=True), lambda s: f"sorted({s}, reverse=True)"),
        ("seq_rev", "seq", 1, frozenset(), _is_seq, lambda x: x[::-1], lambda s: f"({s})[::-1]"),
        ("seq_list", "seq", 1, frozenset(), lambda x: isinstance(x, (tuple, set)), list, lambda s: f"list({s})"),
        ("seq_tuple", "seq", 1, frozenset(), lambda x: isinstance(x, (list, set)), tuple, lambda s: f"tuple({s})"),
        ("seq_set", "seq", 1, frozenset(), _is_seq, set, lambda s: f"set({s})"),
        ("seq_uniq_ord", "seq", 2, frozenset(), _is_seq, lambda x: list(dict.fromkeys(x)), lambda s: f"list(dict.fromkeys({s}))"),
        ("seq_uniq_sort", "seq", 2, frozenset(), _is_seq, lambda x: sorted(set(x)), lambda s: f"sorted(set({s}))"),
        ("seq_first", "seq", 1, frozenset(), lambda x: _is_seq(x) and len(x) > 0, lambda x: x[0], lambda s: f"({s})[0]"),
        ("seq_last", "seq", 1, frozenset(), lambda x: _is_seq(x) and len(x) > 0, lambda x: x[-1], lambda s: f"({s})[-1]"),
        ("seq_tail", "seq", 2, frozenset(), lambda x: _is_seq(x) and len(x) > 0, lambda x: x[1:], lambda s: f"({s})[1:]"),
        ("seq_init", "seq", 2, frozenset(), lambda x: _is_seq(x) and len(x) > 0, lambda x: x[:-1], lambda s: f"({s})[:-1]"),
        ("seq_even_idx", "seq", 2, frozenset(), _is_seq, lambda x: x[::2], lambda s: f"({s})[::2]"),
        ("seq_odd_idx", "seq", 2, frozenset(), _is_seq, lambda x: x[1::2], lambda s: f"({s})[1::2]"),
        ("seq_max", "reduce", 1, frozenset(), lambda x: _is_seq(x) and len(x) > 0, max, lambda s: f"max({s})"),
        ("seq_min", "reduce", 1, frozenset(), lambda x: _is_seq(x) and len(x) > 0, min, lambda s: f"min({s})"),
        ("seq_sum", "reduce", 1, frozenset(), _is_num_seq, sum, lambda s: f"sum({s})"),
        ("seq_prod", "reduce", 2, frozenset({"math"}), _is_num_seq, math.prod, lambda s: f"math.prod({s})"),
        ("seq_mean", "reduce", 2, frozenset(), _is_num_seq, lambda x: sum(x) / len(x), lambda s: f"(sum({s}) / len({s}))"),
        ("seq_median", "reduce", 2, frozenset({"statistics"}), _is_num_seq, statistics.median, lambda s: f"statistics.median({s})"),
        ("seq_gcd_all", "reduce", 2, frozenset({"math"}), _is_int_seq, lambda x: math.gcd(*x), lambda s: f"math.gcd(*{s})"),
        ("seq_lcm_all", "reduce", 2, frozenset({"math"}), _is_int_seq, lambda x: math.lcm(*x), lambda s: f"math.lcm(*{s})"),
        ("seq_range_span", "reduce", 2, frozenset(), _is_num_seq, lambda x: max(x) - min(x), lambda s: f"(max({s}) - min({s}))"),
        ("seq_cumsum", "map", 2, frozenset({"itertools"}), _is_num_seq, lambda x: list(itertools.accumulate(x)), lambda s: f"list(itertools.accumulate({s}))"),
        ("seq_cummax", "map", 2, frozenset({"itertools"}), _is_num_seq, lambda x: list(itertools.accumulate(x, max)), lambda s: f"list(itertools.accumulate({s}, max))"),
        ("seq_cummin", "map", 2, frozenset({"itertools"}), _is_num_seq, lambda x: list(itertools.accumulate(x, min)), lambda s: f"list(itertools.accumulate({s}, min))"),
        ("seq_adj_diff", "map", 2, frozenset(), lambda x: _is_num_seq(x) and len(x) >= 2, lambda x: [b - a for a, b in zip(x, x[1:])], lambda s: f"[b - a for a, b in zip({s}, ({s})[1:])]"),
        ("seq_only_once", "filter", 2, frozenset({"collections"}), _is_seq, lambda x: [v for v in x if Counter(x)[v] == 1], lambda s: f"[v for v in {s} if collections.Counter({s})[v] == 1]"),
        ("seq_filt_int", "filter", 2, frozenset(), _is_seq, lambda x: [v for v in x if type(v) is int], lambda s: f"[v for v in {s} if type(v) is int]"),
        ("seq_prefixes", "seq", 2, frozenset(), lambda x: (_is_seq(x) or isinstance(x, str)) and len(x) <= 60, lambda x: [x[:i] for i in range(1, len(x) + 1)], lambda s: f"[({s})[:i] for i in range(1, len({s}) + 1)]"),
        ("seq_map_abs", "map", 2, frozenset(), _is_num_seq, lambda x: [abs(v) for v in x], lambda s: f"[abs(v) for v in {s}]"),
        ("seq_map_sq", "map", 2, frozenset(), _is_num_seq, lambda x: [v * v for v in x], lambda s: f"[v * v for v in {s}]"),
        ("seq_map_cube", "map", 2, frozenset(), _is_num_seq, lambda x: [v ** 3 for v in x], lambda s: f"[v ** 3 for v in {s}]"),
        ("seq_filt_even", "filter", 2, frozenset(), _is_int_seq, lambda x: [v for v in x if v % 2 == 0], lambda s: f"[v for v in {s} if v % 2 == 0]"),
        ("seq_filt_odd", "filter", 2, frozenset(), _is_int_seq, lambda x: [v for v in x if v % 2 != 0], lambda s: f"[v for v in {s} if v % 2 != 0]"),
        ("seq_filt_pos", "filter", 2, frozenset(), _is_num_seq, lambda x: [v for v in x if v > 0], lambda s: f"[v for v in {s} if v > 0]"),
        ("seq_filt_neg", "filter", 2, frozenset(), _is_num_seq, lambda x: [v for v in x if v < 0], lambda s: f"[v for v in {s} if v < 0]"),
        ("seq_filt_nz", "filter", 2, frozenset(), _is_seq, lambda x: [v for v in x if v], lambda s: f"[v for v in {s} if v]"),
        ("seq_map_str", "map", 2, frozenset(), _is_seq, lambda x: [str(v) for v in x], lambda s: f"[str(v) for v in {s}]"),
        ("seq_map_int", "map", 2, frozenset(), _is_str_seq, lambda x: [int(v) for v in x], lambda s: f"[int(v) for v in {s}]"),
        ("seq_map_len", "map", 2, frozenset(), lambda x: _is_str_seq(x) or _is_nested_seq(x), lambda x: [len(v) for v in x], lambda s: f"[len(v) for v in {s}]"),
        ("seq_join_empty", "str", 2, frozenset(), _is_seq, lambda x: "".join(str(v) for v in x), lambda s: f"''.join(str(v) for v in {s})"),
        ("seq_join_space", "str", 2, frozenset(), _is_seq, lambda x: " ".join(str(v) for v in x), lambda s: f"' '.join(str(v) for v in {s})"),
        ("seq_join_dot", "str", 2, frozenset(), _is_seq, lambda x: ".".join(str(v) for v in x), lambda s: f"'.'.join(str(v) for v in {s})"),
        ("seq_freq", "dict", 2, frozenset({"collections"}), _is_seq, lambda x: dict(Counter(x)), lambda s: f"dict(collections.Counter({s}))"),
        ("seq_mode", "dict", 2, frozenset({"collections"}), lambda x: _is_seq(x) and len(x) > 0, lambda x: Counter(x).most_common(1)[0][0], lambda s: f"collections.Counter({s}).most_common(1)[0][0]"),
        ("seq_all_uniq", "pred", 2, frozenset(), _is_seq, lambda x: len(x) == len(set(x)), lambda s: f"(len({s}) == len(set({s})))"),
        ("seq_has_dup", "pred", 2, frozenset(), _is_seq, lambda x: len(x) != len(set(x)), lambda s: f"(len({s}) != len(set({s})))"),
        ("seq_all_eq", "pred", 2, frozenset(), _is_seq, lambda x: len(set(x)) <= 1, lambda s: f"(len(set({s})) <= 1)"),
        ("seq_is_sorted", "pred", 2, frozenset(), _is_seq, lambda x: all(a <= b for a, b in zip(x, x[1:])), lambda s: f"all(a <= b for a, b in zip({s}, ({s})[1:]))"),
        ("seq_is_mono", "pred", 3, frozenset(), _is_seq, lambda x: all(a <= b for a, b in zip(x, x[1:])) or all(a >= b for a, b in zip(x, x[1:])), lambda s: f"(all(a <= b for a, b in zip({s}, ({s})[1:])) or all(a >= b for a, b in zip({s}, ({s})[1:])))"),
        ("seq_max_len", "reduce", 2, frozenset(), lambda x: _is_str_seq(x) or _is_nested_seq(x), lambda x: max(x, key=len), lambda s: f"max({s}, key=len)"),
        ("seq_min_len", "reduce", 2, frozenset(), lambda x: _is_str_seq(x) or _is_nested_seq(x), lambda x: min(x, key=len), lambda s: f"min({s}, key=len)"),
        ("seq_sort_len", "reorder", 2, frozenset(), lambda x: _is_str_seq(x) or _is_nested_seq(x), lambda x: sorted(x, key=len), lambda s: f"sorted({s}, key=len)"),
        ("seq_swap_ends", "reorder", 2, frozenset(), lambda x: isinstance(x, list) and len(x) >= 2, lambda x: [x[-1]] + x[1:-1] + [x[0]], lambda s: f"([{s}[-1]] + ({s})[1:-1] + [{s}[0]])"),

        # --- Nested sequence unary ---
        ("nest_flat", "nested", 2, frozenset(), _is_nested_seq, lambda x: [v for sub in x for v in sub], lambda s: f"[v for sub in {s} for v in sub]"),
        ("nest_flat_mix", "nested", 2, frozenset(), lambda x: _is_seq(x) and any(isinstance(e, (list, tuple)) for e in x), lambda x: [v for sub in x for v in (sub if isinstance(sub, (list, tuple)) else [sub])], lambda s: f"[v for sub in {s} for v in (sub if isinstance(sub, (list, tuple)) else [sub])]"),
        ("nest_trans_l", "nested", 2, frozenset(), _is_nested_seq, lambda x: [list(r) for r in zip(*x)], lambda s: f"[list(r) for r in zip(*{s})]"),
        ("nest_trans_t", "nested", 2, frozenset(), _is_nested_seq, lambda x: [tuple(r) for r in zip(*x)], lambda s: f"[tuple(r) for r in zip(*{s})]"),
        ("nest_row_sum", "nested", 2, frozenset(), _is_nested_seq, lambda x: [sum(sub) for sub in x], lambda s: f"[sum(sub) for sub in {s}]"),
        ("nest_row_max", "nested", 2, frozenset(), _is_nested_seq, lambda x: [max(sub) for sub in x], lambda s: f"[max(sub) for sub in {s}]"),
        ("nest_row_min", "nested", 2, frozenset(), _is_nested_seq, lambda x: [min(sub) for sub in x], lambda s: f"[min(sub) for sub in {s}]"),
        ("nest_col_avg", "nested", 3, frozenset(), _is_nested_seq, lambda x: [sum(c) / len(c) for c in zip(*x)], lambda s: f"[sum(c) / len(c) for c in zip(*{s})]"),
        ("nest_col_sum", "nested", 2, frozenset(), _is_nested_seq, lambda x: [sum(c) for c in zip(*x)], lambda s: f"[sum(c) for c in zip(*{s})]"),
        ("nest_total_sum", "nested", 2, frozenset(), _is_nested_seq, lambda x: sum(sum(sub) for sub in x), lambda s: f"sum(sum(sub) for sub in {s})"),
        ("nest_firsts", "nested", 2, frozenset(), _is_nested_seq, lambda x: [sub[0] for sub in x], lambda s: f"[sub[0] for sub in {s}]"),
        ("nest_lasts", "nested", 2, frozenset(), _is_nested_seq, lambda x: [sub[-1] for sub in x], lambda s: f"[sub[-1] for sub in {s}]"),
        ("nest_to_dict", "dict", 2, frozenset(), lambda x: _is_nested_seq(x) and all(len(sub) == 2 for sub in x), dict, lambda s: f"dict({s})"),

        # --- Dict / Set / Bool unary ---
        ("dict_keys", "dict", 1, frozenset(), lambda x: isinstance(x, dict), lambda x: list(x.keys()), lambda s: f"list(({s}).keys())"),
        ("dict_vals", "dict", 1, frozenset(), lambda x: isinstance(x, dict), lambda x: list(x.values()), lambda s: f"list(({s}).values())"),
        ("dict_sum_v", "dict", 2, frozenset(), lambda x: isinstance(x, dict) and all(_is_num(v) for v in x.values()), lambda x: sum(x.values()), lambda s: f"sum(({s}).values())"),
        ("dict_max_k", "dict", 2, frozenset(), lambda x: isinstance(x, dict) and len(x) > 0, lambda x: max(x, key=x.get), lambda s: f"max({s}, key=({s}).get)"),
        ("dict_min_k", "dict", 2, frozenset(), lambda x: isinstance(x, dict) and len(x) > 0, lambda x: min(x, key=x.get), lambda s: f"min({s}, key=({s}).get)"),
        ("dict_len", "dict", 1, frozenset(), lambda x: isinstance(x, dict), len, lambda s: f"len({s})"),
        ("set_sorted", "set", 1, frozenset(), lambda x: isinstance(x, set), sorted, lambda s: f"sorted({s})"),
        ("set_len", "set", 1, frozenset(), lambda x: isinstance(x, set), len, lambda s: f"len({s})"),
        ("bool_not", "pred", 1, frozenset(), lambda x: isinstance(x, bool), lambda x: not x, lambda s: f"(not ({s}))"),
    ]


def _build_binary_ops() -> list[tuple[str, str, int, frozenset[str], Callable[[Any, Any], bool], Callable[[Any, Any], Any], Callable[[str, str], str]]]:
    """Return universal typed binary Python operators."""
    return [
        # --- Numeric binary ---
        ("add", "num", 1, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: a + b, lambda x, y: f"({x} + {y})"),
        ("sub", "num", 1, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: a - b, lambda x, y: f"({x} - {y})"),
        ("mul", "num", 1, frozenset(), lambda a, b: _is_num(a) and _is_num(b), _safe_b_mul, lambda x, y: f"({x} * {y})"),
        ("div", "num", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b) and b != 0, lambda a, b: a / b, lambda x, y: f"({x} / {y})"),
        ("fdiv", "num", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b) and b != 0, lambda a, b: a // b, lambda x, y: f"({x} // {y})"),
        ("mod", "num", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b) and b != 0, lambda a, b: a % b, lambda x, y: f"({x} % {y})"),
        ("pow", "num", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b), _safe_b_pow, lambda x, y: f"({x} ** {y})"),
        ("abs_diff", "num", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: abs(a - b), lambda x, y: f"abs({x} - {y})"),
        ("max2", "num", 1, frozenset(), lambda a, b: _is_num(a) and _is_num(b), max, lambda x, y: f"max({x}, {y})"),
        ("min2", "num", 1, frozenset(), lambda a, b: _is_num(a) and _is_num(b), min, lambda x, y: f"min({x}, {y})"),
        ("gcd2", "num", 2, frozenset({"math"}), lambda a, b: _is_int(a) and _is_int(b), math.gcd, lambda x, y: f"math.gcd({x}, {y})"),
        ("lcm2", "num", 2, frozenset({"math"}), lambda a, b: _is_int(a) and _is_int(b), math.lcm, lambda x, y: f"math.lcm({x}, {y})"),
        ("bit_and", "num", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b), lambda a, b: a & b, lambda x, y: f"({x} & {y})"),
        ("bit_or", "num", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b), lambda a, b: a | b, lambda x, y: f"({x} | {y})"),
        ("bit_xor", "num", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b), lambda a, b: a ^ b, lambda x, y: f"({x} ^ {y})"),
        ("eq", "pred", 2, frozenset(), lambda a, b: type(a) is type(b) or (_is_num(a) and _is_num(b)), lambda a, b: a == b, lambda x, y: f"({x} == {y})"),
        ("neq", "pred", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: a != b, lambda x, y: f"({x} != {y})"),
        ("lt", "pred", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: a < b, lambda x, y: f"({x} < {y})"),
        ("le", "pred", 2, frozenset(), lambda a, b: _is_num(a) and _is_num(b), lambda a, b: a <= b, lambda x, y: f"({x} <= {y})"),
        ("is_div", "pred", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b) and b != 0, lambda a, b: a % b == 0, lambda x, y: f"({y} != 0 and {x} % {y} == 0)"),
        ("round_k", "num", 2, frozenset(), lambda a, b: isinstance(a, float) and _is_int(b) and 0 <= b <= 8, round, lambda x, y: f"round({x}, {y})"),

        # --- Sequence + int binary ---
        ("idx", "seq", 1, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and -len(a) <= b < len(a), lambda a, b: a[b], lambda x, y: f"({x})[{y}]"),
        ("slice_to", "seq", 1, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b), lambda a, b: a[:b], lambda x, y: f"({x})[:{y}]"),
        ("slice_from", "seq", 1, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b), lambda a, b: a[b:], lambda x, y: f"({x})[{y}:]"),
        ("slice_step", "seq", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and b != 0, lambda a, b: a[::b], lambda x, y: f"({x})[::{y}]"),
        ("slice_last_k", "seq", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and b > 0, lambda a, b: a[-b:], lambda x, y: f"({x})[-({y}):]"),
        ("rm_kth_1", "seq", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and b >= 1, lambda a, b: a[: b - 1] + a[b:], lambda x, y: f"(({x})[:({y}) - 1] + ({x})[{y}:])"),
        ("rm_kth_0", "seq", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and b >= 0, lambda a, b: a[:b] + a[b + 1 :], lambda x, y: f"(({x})[:{y}] + ({x})[({y}) + 1:])"),
        ("rot_left", "reorder", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and len(a) > 0 and _is_int(b), lambda a, b: a[b % len(a) :] + a[: b % len(a)], lambda x, y: f"(({x})[({y}) % len({x}):] + ({x})[:({y}) % len({x})])"),
        ("rot_right", "reorder", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and len(a) > 0 and _is_int(b), lambda a, b: a[-(b % len(a)) :] + a[: -(b % len(a))] if (b % len(a)) else a, lambda x, y: f"(({x})[-(({y}) % len({x})):] + ({x})[:-(({y}) % len({x}))] if (({y}) % len({x})) else ({x}))"),
        ("rev_upto_k", "reorder", 2, frozenset(), lambda a, b: _is_seq(a) and _is_int(b) and 1 <= b <= len(a), lambda a, b: a[b - 1 :: -1] + a[b:], lambda x, y: f"(({x})[({y}) - 1::-1] + ({x})[{y}:])"),
        ("nlargest", "reduce", 2, frozenset({"heapq"}), lambda a, b: _is_num_seq(a) and _is_int(b) and b >= 0, lambda a, b: heapq.nlargest(b, a), lambda x, y: f"heapq.nlargest({y}, {x})"),
        ("nsmallest", "reduce", 2, frozenset({"heapq"}), lambda a, b: _is_num_seq(a) and _is_int(b) and b >= 0, lambda a, b: heapq.nsmallest(b, a), lambda x, y: f"heapq.nsmallest({y}, {x})"),
        ("col_extract", "nested", 2, frozenset(), lambda a, b: _is_nested_seq(a) and _is_int(b) and all(-len(sub) <= b < len(sub) for sub in a), lambda a, b: [sub[b] for sub in a], lambda x, y: f"[sub[{y}] for sub in {x}]"),
        ("chunk_k", "seq", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and _is_int(b) and b > 0, lambda a, b: [a[i : i + b] for i in range(0, len(a), b)], lambda x, y: f"[({x})[i : i + ({y})] for i in range(0, len({x}), {y})]"),
        ("map_add_k", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b), lambda a, b: [v + b for v in a], lambda x, y: f"[v + ({y}) for v in {x}]"),
        ("map_sub_k", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b), lambda a, b: [v - b for v in a], lambda x, y: f"[v - ({y}) for v in {x}]"),
        ("map_mul_k", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b), lambda a, b: [v * b for v in a], lambda x, y: f"[v * ({y}) for v in {x}]"),
        ("map_div_k", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b) and b != 0, lambda a, b: [v / b for v in a], lambda x, y: f"[v / ({y}) for v in {x}]"),
        ("map_pow_k", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_int(b) and 0 <= b <= 12, lambda a, b: [v ** b for v in a], lambda x, y: f"[v ** ({y}) for v in {x}]"),
        ("filt_gt_k", "filter", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b), lambda a, b: [v for v in a if v > b], lambda x, y: f"[v for v in {x} if v > ({y})]"),
        ("filt_lt_k", "filter", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num(b), lambda a, b: [v for v in a if v < b], lambda x, y: f"[v for v in {x} if v < ({y})]"),
        ("filt_div_k", "filter", 2, frozenset(), lambda a, b: _is_int_seq(a) and _is_int(b) and b != 0, lambda a, b: [v for v in a if v % b == 0], lambda x, y: f"[v for v in {x} if v % ({y}) == 0]"),
        ("filt_str_sub", "filter", 2, frozenset(), lambda a, b: _is_str_seq(a) and isinstance(b, str), lambda a, b: [s for s in a if b in s], lambda x, y: f"[s for s in {x} if ({y}) in s]"),
        ("filt_str_pre", "filter", 2, frozenset(), lambda a, b: _is_str_seq(a) and isinstance(b, str), lambda a, b: [s for s in a if s.startswith(b)], lambda x, y: f"[s for s in {x} if s.startswith({y})]"),
        ("filt_str_suf", "filter", 2, frozenset(), lambda a, b: _is_str_seq(a) and isinstance(b, str), lambda a, b: [s for s in a if s.endswith(b)], lambda x, y: f"[s for s in {x} if s.endswith({y})]"),
        ("seq_intersperse", "map", 2, frozenset(), lambda a, b: _is_seq(a) and not isinstance(b, list), lambda a, b: [e for i, v in enumerate(a) for e in ((b, v) if i > 0 else (v,))], lambda x, y: f"[e for i, v in enumerate({x}) for e in (({y}, v) if i > 0 else (v,))]"),

        # --- Sequence + any binary ---
        ("count_in", "reduce", 1, frozenset(), lambda a, b: _is_seq(a) or isinstance(a, str), lambda a, b: a.count(b), lambda x, y: f"({x}).count({y})"),
        ("contains", "pred", 1, frozenset(), lambda a, b: _is_seq(a) or isinstance(a, (str, set, dict)), lambda a, b: b in a, lambda x, y: f"({y} in {x})"),
        ("rm_val", "filter", 2, frozenset(), lambda a, b: _is_seq(a), lambda a, b: [v for v in a if v != b], lambda x, y: f"[v for v in {x} if v != ({y})]"),
        ("interleave_after", "map", 2, frozenset(), lambda a, b: _is_seq(a) and not isinstance(b, list), lambda a, b: [e for sub in a for e in (sub, b)], lambda x, y: f"[e for sub in {x} for e in (sub, {y})]"),
        ("interleave_before", "map", 2, frozenset(), lambda a, b: _is_seq(a) and not isinstance(b, list), lambda a, b: [e for sub in a for e in (b, sub)], lambda x, y: f"[e for sub in {x} for e in ({y}, sub)]"),

        # --- Sequence + Sequence binary ---
        ("concat", "seq", 1, frozenset(), lambda a, b: type(a) is type(b) and (_is_seq(a) or isinstance(a, str)), lambda a, b: a + b, lambda x, y: f"({x} + {y})"),
        ("inter_ord", "set_op", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: [v for v in a if v in b], lambda x, y: f"[v for v in {x} if v in {y}]"),
        ("diff_ord", "set_op", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: [v for v in a if v not in b], lambda x, y: f"[v for v in {x} if v not in {y}]"),
        ("union_sort", "set_op", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: sorted(set(a) | set(b)), lambda x, y: f"sorted(set({x}) | set({y}))"),
        ("inter_sort", "set_op", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: sorted(set(a) & set(b)), lambda x, y: f"sorted(set({x}) & set({y}))"),
        ("symdiff_sort", "set_op", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: sorted(set(a) ^ set(b)), lambda x, y: f"sorted(set({x}) ^ set({y}))"),
        ("is_subset", "pred", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: set(b).issubset(a), lambda x, y: f"set({y}).issubset({x})"),
        ("is_disjoint", "pred", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: set(a).isdisjoint(b), lambda x, y: f"set({x}).isdisjoint({y})"),
        ("zip_add", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num_seq(b), lambda a, b: [u + v for u, v in zip(a, b)], lambda x, y: f"[u + v for u, v in zip({x}, {y})]"),
        ("zip_sub", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num_seq(b), lambda a, b: [u - v for u, v in zip(a, b)], lambda x, y: f"[u - v for u, v in zip({x}, {y})]"),
        ("zip_mul", "map", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num_seq(b), lambda a, b: [u * v for u, v in zip(a, b)], lambda x, y: f"[u * v for u, v in zip({x}, {y})]"),
        ("zip_mod", "map", 2, frozenset(), lambda a, b: _is_int_seq(a) and _is_int_seq(b) and all(v != 0 for v in b), lambda a, b: [u % v for u, v in zip(a, b)], lambda x, y: f"[u % v for u, v in zip({x}, {y})]"),
        ("zip_pow", "map", 2, frozenset(), lambda a, b: _is_int_seq(a) and _is_int_seq(b) and all(0 <= v <= 15 for v in b), lambda a, b: [u ** v for u, v in zip(a, b)], lambda x, y: f"[u ** v for u, v in zip({x}, {y})]"),
        ("dot_prod", "reduce", 2, frozenset(), lambda a, b: _is_num_seq(a) and _is_num_seq(b), lambda a, b: sum(u * v for u, v in zip(a, b)), lambda x, y: f"sum(u * v for u, v in zip({x}, {y}))"),
        ("zip_dict", "dict", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: dict(zip(a, b)), lambda x, y: f"dict(zip({x}, {y}))"),
        ("zip_pairs", "seq", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: list(zip(a, b)), lambda x, y: f"list(zip({x}, {y}))"),

        # --- String + String / String + list_str binary ---
        ("str_startswith", "pred", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: a.startswith(b), lambda x, y: f"({x}).startswith({y})"),
        ("str_endswith", "pred", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: a.endswith(b), lambda x, y: f"({x}).endswith({y})"),
        ("str_find", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: a.find(b), lambda x, y: f"({x}).find({y})"),
        ("str_rfind", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: a.rfind(b), lambda x, y: f"({x}).rfind({y})"),
        ("str_split_by", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str) and len(b) > 0, lambda a, b: a.split(b), lambda x, y: f"({x}).split({y})"),
        ("str_rm_sub", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str) and len(b) > 0, lambda a, b: a.replace(b, ""), lambda x, y: f"({x}).replace({y}, '')"),
        ("str_char_diff", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: "".join(c for c in a if c not in set(b)), lambda x, y: f"''.join(c for c in ({x}) if c not in set({y}))"),
        ("str_is_anagram", "pred", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: sorted(a.lower()) == sorted(b.lower()), lambda x, y: f"(sorted(({x}).lower()) == sorted(({y}).lower()))"),
        ("str_same_chars", "pred", 2, frozenset(), lambda a, b: isinstance(a, str) and isinstance(b, str), lambda a, b: set(a) == set(b), lambda x, y: f"(set({x}) == set({y}))"),
        ("str_join_sep", "str", 2, frozenset(), lambda a, b: isinstance(a, str) and _is_str_seq(b), lambda a, b: a.join(b), lambda x, y: f"({x}).join({y})"),

        # --- Dict binary ---
        ("dict_merge", "dict", 2, frozenset(), lambda a, b: isinstance(a, dict) and isinstance(b, dict), lambda a, b: {**a, **b}, lambda x, y: f"{{**({x}), **({y})}}"),
    ]


_UNARY_OPS = _build_unary_ops()
_BINARY_OPS = _build_binary_ops()


class QuotientEGraphBottomUpEnumerator:
    """Typed Bottom-Up Enumerator backed by Mirror 7's ``QuotientEGraph`` observational equivalence."""

    def __init__(
        self,
        *,
        max_depth: int = 2,
        max_eclasses: int = 380,
        max_evals: int = 1800,
        max_solutions: int = 10,
    ) -> None:
        self.max_depth = int(max_depth)
        self.max_eclasses = int(max_eclasses)
        self.max_evals = int(max_evals)
        self.max_solutions = int(max_solutions)

    def search(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        *,
        enable_property_guidance: bool = True,
    ) -> OESearchResult:
        if not task.public_examples or not task.arg_names:
            return OESearchResult((), 0, 0, 0, 0)

        examples = task.public_examples
        expected_vals = tuple(ex.expected for ex in examples)
        expected_type = prop_sig.ret_type

        egraph = QuotientEGraph()
        obs_to_eclass: dict[tuple[Any, ...], int] = {}
        obs_to_best: dict[tuple[Any, ...], OEExpr] = {}
        solutions: list[tuple[str, frozenset[str], int]] = []
        seen_sol_exprs: set[str] = set()
        evals = 0
        merges = 0

        def _is_target(vals: tuple[Any, ...]) -> bool:
            return all(outputs_match(v, exp) for v, exp in zip(vals, expected_vals))

        def _register(
            expr_code: str,
            op_name: str,
            child_eids: tuple[int, ...],
            vals: tuple[Any, ...],
            cost: int,
            imports: frozenset[str],
            depth: int,
            *,
            is_const: bool = False,
        ) -> OEExpr | None:
            nonlocal merges
            sig = obs_signature(vals)
            if sig is None:
                return None

            # Always record passing expressions even if observationally equivalent to an earlier one
            # (so the semantic/property reranker can compare e.g. sum(x) vs math.prod(x) on [1,2,3]!)
            if _is_target(vals) and expr_code not in seen_sol_exprs and len(solutions) < self.max_solutions:
                seen_sol_exprs.add(expr_code)
                solutions.append((expr_code, imports, cost))

            existing_cid = obs_to_eclass.get(sig)
            if existing_cid is not None:
                # O(1) Quotient E-Graph union (cap witness e-nodes per e-class to <=4 to prevent O(M^2) rebuild bloat)
                root_cid = egraph.find(existing_cid)
                ec = egraph._classes.get(root_cid)
                if ec is not None and len(ec.nodes) < 4:
                    cid = egraph.add_node(ENode(op_name, child_eids))
                    egraph.union(cid, root_cid)
                    root_cid = egraph.find(root_cid)
                merges += 1
                prev = obs_to_best[sig]
                prev_is_const = str(prev.sexpr).startswith(("int:", "str:"))
                prefer_new = (prev_is_const and not is_const) or (
                    (prev_is_const == is_const)
                    and (cost, len(expr_code), expr_code) < (prev.cost, len(prev.expr_code), prev.expr_code)
                )
                if prefer_new:
                    better = OEExpr(
                        expr_code=expr_code,
                        sexpr=op_name,
                        val_type=infer_value_type(vals[0]),
                        values=vals,
                        cost=cost,
                        imports=imports,
                        eclass_id=root_cid,
                        depth=depth,
                    )
                    obs_to_best[sig] = better
                    return better
                return None

            if len(obs_to_best) >= self.max_eclasses:
                return None
            cid = egraph.add_node(ENode(op_name, child_eids))
            obs_to_eclass[sig] = cid
            item = OEExpr(
                expr_code=expr_code,
                sexpr=op_name,
                val_type=infer_value_type(vals[0]),
                values=vals,
                cost=cost,
                imports=imports,
                eclass_id=cid,
                depth=depth,
            )
            obs_to_best[sig] = item
            return item

        # --- Depth 0: Input parameters + extracted public constants ---
        depth_layers: list[list[OEExpr]] = [[]]
        arg_eids: list[int] = []
        for i, aname in enumerate(task.arg_names):
            vals = tuple(copy.deepcopy(ex.args[i]) for ex in examples)
            item = _register(aname, f"arg:{aname}", (), vals, cost=1, imports=frozenset(), depth=0)
            if item is not None:
                depth_layers[0].append(item)
                arg_eids.append(item.eclass_id)
            else:
                arg_eids.append(egraph.add_node(ENode(f"arg:{aname}", ())))

        # Task-extracted small constants (strictly from public prompt & public examples)
        consts = extract_task_constants(task.prompt_text, examples)
        for ic in consts["int"][:7]:
            vals = tuple(ic for _ in examples)
            item = _register(repr(ic), f"int:{ic}", (), vals, cost=2, imports=frozenset(), depth=0, is_const=True)
            if item is not None:
                depth_layers[0].append(item)
        if "in0_str" in prop_sig.active_properties or "out_str" in prop_sig.active_properties or not enable_property_guidance:
            for sc in consts["str"][:7]:
                vals = tuple(sc for _ in examples)
                item = _register(repr(sc), f"str:{sc}", (), vals, cost=2, imports=frozenset(), depth=0, is_const=True)
                if item is not None:
                    depth_layers[0].append(item)

        # --- Direct Ternary Patterns on Input Args (Depth 1, cheap O(1)) ---
        if len(task.arg_names) == 3:
            a0n, a1n, a2n = task.arg_names
            v0s = tuple(ex.args[0] for ex in examples)
            v1s = tuple(ex.args[1] for ex in examples)
            v2s = tuple(ex.args[2] for ex in examples)
            ternary_specs: list[tuple[str, str, frozenset[str], Callable[[Any, Any, Any], Any]]] = [
                (f"({a0n})[{a1n}:{a2n}]", "slice3", frozenset(), lambda a, b, c: a[b:c] if (_is_seq(a) or isinstance(a, str)) and _is_int(b) and _is_int(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n})[{a1n}:({a2n}) + 1]", "slice3_inc", frozenset(), lambda a, b, c: a[b : c + 1] if (_is_seq(a) or isinstance(a, str)) and _is_int(b) and _is_int(c) else (_ for _ in ()).throw(TypeError())),
                (f"sum(({a0n})[{a1n}:({a2n}) + 1])", "sum_slice3_inc", frozenset(), lambda a, b, c: sum(a[b : c + 1]) if _is_num_seq(a) and _is_int(b) and _is_int(c) else (_ for _ in ()).throw(TypeError())),
                (f"sum(({a0n})[{a1n}:{a2n}])", "sum_slice3", frozenset(), lambda a, b, c: sum(a[b:c]) if _is_num_seq(a) and _is_int(b) and _is_int(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n}).replace({a1n}, {a2n})", "str_rep3", frozenset(), lambda a, b, c: a.replace(b, c) if isinstance(a, str) and isinstance(b, str) and isinstance(c, str) else (_ for _ in ()).throw(TypeError())),
                (f"max({a0n}, {a1n}, {a2n})", "max3", frozenset(), lambda a, b, c: max(a, b, c) if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"min({a0n}, {a1n}, {a2n})", "min3", frozenset(), lambda a, b, c: min(a, b, c) if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"sorted([{a0n}, {a1n}, {a2n}])[1]", "med3", frozenset(), lambda a, b, c: sorted([a, b, c])[1] if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n} + {a1n} + {a2n})", "sum3", frozenset(), lambda a, b, c: a + b + c if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n} * {a1n} * {a2n})", "mul3", frozenset(), lambda a, b, c: a * b * c if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n} == {a1n} == {a2n})", "eq3", frozenset(), lambda a, b, c: a == b == c),
                (f"({a0n} != {a1n} and {a1n} != {a2n} and {a0n} != {a2n})", "scalene3", frozenset(), lambda a, b, c: a != b and b != c and a != c),
                (f"({a0n} == {a1n} or {a1n} == {a2n} or {a0n} == {a2n})", "iso3", frozenset(), lambda a, b, c: a == b or b == c or a == c),
                (f"({a1n} <= {a0n} <= {a2n})", "in_range3", frozenset(), lambda a, b, c: b <= a <= c if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"({a0n} + {a1n} > {a2n} and {a1n} + {a2n} > {a0n} and {a0n} + {a2n} > {a1n})", "tri3", frozenset(), lambda a, b, c: a + b > c and b + c > a and a + c > b if _is_num(a) and _is_num(b) and _is_num(c) else (_ for _ in ()).throw(TypeError())),
                (f"pow({a0n}, {a1n}, {a2n})", "powmod3", frozenset(), lambda a, b, c: pow(a, b, c) if _is_int(a) and _is_int(b) and _is_int(c) and b >= 0 and c > 0 else (_ for _ in ()).throw(TypeError())),
            ]
            t_cids = tuple(arg_eids[:3])
            for expr_str, tag, imps, fn3 in ternary_specs:
                evals += 1
                try:
                    vals = tuple(fn3(x, y, z) for x, y, z in zip(v0s, v1s, v2s))
                except Exception:
                    continue
                item = _register(expr_str, tag, t_cids, vals, cost=3, imports=imps, depth=1)
                if item is not None:
                    depth_layers[0].append(item)

        # Property-guided operator prioritization
        preferred_families: set[str] = set()
        if enable_property_guidance:
            for m in prop_sig.pipeline_modes:
                if m in {"filter", "filter_reduce"}:
                    preferred_families.update({"filter", "reduce", "seq", "pred"})
                elif m in {"map", "map_reduce"}:
                    preferred_families.update({"map", "reduce", "seq", "num"})
                elif m == "reduce":
                    preferred_families.update({"reduce", "num", "seq", "filter", "map"})
                elif m == "reorder":
                    preferred_families.update({"reorder", "seq"})
                elif m == "set_op":
                    preferred_families.update({"set_op", "set", "seq", "pred"})
                elif m == "nested_matrix":
                    preferred_families.update({"nested", "seq", "reduce"})
                elif m == "string_op":
                    preferred_families.update({"str", "regex", "seq", "pred"})
                elif m == "regex":
                    preferred_families.update({"regex", "str"})
                elif m == "dict_op":
                    preferred_families.update({"dict", "seq"})
                elif m == "numeric":
                    preferred_families.update({"num", "pred"})
                elif m == "predicate":
                    preferred_families.update({"pred", "num", "seq", "str", "set_op"})

        ordered_unary = sorted(_UNARY_OPS, key=lambda op: (0 if op[1] in preferred_families else 1, op[2]))
        ordered_binary = sorted(_BINARY_OPS, key=lambda op: (0 if op[1] in preferred_families else 1, op[2]))

        # --- Bottom-Up Depth Expansion (depth = 1 .. max_depth) with phase-fair budgets ---
        # Reserve ~25% of max_evals so Depth-2 binary NEVER starves Depth-3 unary/compare finishing!
        d3_reserve = max(250, self.max_evals // 4) if self.max_depth >= 2 else 0
        all_terms: list[OEExpr] = list(depth_layers[0])
        for depth in range(1, self.max_depth + 1):
            phase_limit = self.max_evals - d3_reserve
            if evals >= phase_limit or len(solutions) >= self.max_solutions:
                break
            prev_layer = depth_layers[depth - 1]
            new_layer: list[OEExpr] = []

            # Skip applying unary ops to bare constants at depth 1 (avoids wasting budget on abs(1), str(2), etc.)
            unary_inputs = [t for t in prev_layer if not (depth == 1 and str(t.sexpr).startswith(("int:", "str:")))]
            if depth >= 2:
                # Cap depth-2 expansion inputs to lowest-cost non-constant terms (prioritizing multi-arg expressions!)
                unary_inputs = sorted(
                    unary_inputs,
                    key=lambda t: (0 if any(an in t.expr_code for an in task.arg_names[1:]) else 1, t.cost, len(t.expr_code)),
                )[:45]

            # 1. Unary expansion
            unary_cap = min(phase_limit, evals + (350 if depth == 1 else 450))
            for term in unary_inputs:
                if evals >= unary_cap or len(solutions) >= self.max_solutions:
                    break
                for op_id, _fam, op_cost, op_imps, guard, fn, render in ordered_unary:
                    if evals >= unary_cap:
                        break
                    try:
                        if not all(guard(v) for v in term.values):
                            continue
                        evals += 1
                        vals = tuple(fn(v) for v in term.values)
                    except Exception:
                        continue
                    expr_str = render(term.expr_code)
                    item = _register(
                        expr_str,
                        op_id,
                        (term.eclass_id,),
                        vals,
                        cost=term.cost + op_cost,
                        imports=term.imports | op_imps,
                        depth=depth,
                    )
                    if item is not None:
                        new_layer.append(item)

            # 2. Binary expansion (prioritize arg-arg pairs first, then arg-const, with phase-fair budget!)
            left_pool = sorted(
                [t for t in all_terms if not str(t.sexpr).startswith(("int:", "str:"))],
                key=lambda t: (t.depth, t.cost, len(t.expr_code)),
            )[: (14 if depth == 1 else 18)]
            right_pool = sorted(
                all_terms,
                key=lambda t: (0 if not str(t.sexpr).startswith(("int:", "str:")) else 1, t.depth, t.cost, len(t.expr_code)),
            )[: (16 if depth == 1 else 16)]

            bin_cap = min(phase_limit, evals + (420 if depth == 1 else 360))
            for lhs in left_pool:
                if evals >= bin_cap or len(solutions) >= self.max_solutions:
                    break
                for rhs in right_pool:
                    if evals >= bin_cap or len(solutions) >= self.max_solutions:
                        break
                    if depth > 1 and lhs.depth < depth - 1 and rhs.depth < depth - 1:
                        continue
                    if str(lhs.sexpr).startswith(("int:", "str:")) and str(rhs.sexpr).startswith(("int:", "str:")):
                        continue
                    for op_id, _fam, op_cost, op_imps, guard, fn, render in ordered_binary:
                        if evals >= bin_cap:
                            break
                        if lhs.expr_code == rhs.expr_code and op_id in {"sub", "eq", "neq", "lt", "le", "abs_diff", "max2", "min2", "gcd2", "lcm2", "bit_and", "bit_or", "bit_xor", "inter_ord", "diff_ord", "union_sort", "inter_sort", "symdiff_sort", "is_subset", "is_disjoint"}:
                            continue
                        try:
                            if not all(guard(a, b) for a, b in zip(lhs.values, rhs.values)):
                                continue
                            evals += 1
                            vals = tuple(fn(a, b) for a, b in zip(lhs.values, rhs.values))
                        except Exception:
                            continue
                        expr_str = render(lhs.expr_code, rhs.expr_code)
                        item = _register(
                            expr_str,
                            op_id,
                            (lhs.eclass_id, rhs.eclass_id),
                            vals,
                            cost=lhs.cost + rhs.cost + op_cost,
                            imports=lhs.imports | rhs.imports | op_imps,
                            depth=depth,
                        )
                        if item is not None:
                            new_layer.append(item)

            depth_layers.append(new_layer)
            all_terms.extend(new_layer)

        # --- Depth-3 Targeted Finishing Pass (all type-guarded unary + scalar-compare/scale against depth-0/1) ---
        if self.max_depth >= 2 and len(depth_layers) >= 3 and evals < self.max_evals and len(solutions) < self.max_solutions:
            d2_terms = sorted(
                [t for t in depth_layers[2] if not str(t.sexpr).startswith(("int:", "str:"))],
                key=lambda t: (
                    0 if t.val_type in {"str", "list_int", "list_num", "list_str", "list"} else 1,
                    0 if any(an in t.expr_code for an in task.arg_names[1:]) else 1,
                    t.cost,
                    len(t.expr_code),
                ),
            )[:36]
            d3_layer: list[OEExpr] = []
            for term in d2_terms:
                if evals >= self.max_evals or len(solutions) >= self.max_solutions:
                    break
                for op_id, _fam, op_cost, op_imps, guard, fn, render in ordered_unary:
                    if evals >= self.max_evals:
                        break
                    try:
                        if not all(guard(v) for v in term.values):
                            continue
                        evals += 1
                        vals = tuple(fn(v) for v in term.values)
                    except Exception:
                        continue
                    expr_str = render(term.expr_code)
                    it3 = _register(
                        expr_str,
                        op_id,
                        (term.eclass_id,),
                        vals,
                        cost=term.cost + op_cost,
                        imports=term.imports | op_imps,
                        depth=3,
                    )
                    if it3 is not None:
                        d3_layer.append(it3)

            # Lightweight Depth-3 binary finish: compare/divide depth-2/3 terms with depth-0/1 scalars
            d01_scalars = [
                t for t in (depth_layers[0] + depth_layers[1])
                if t.val_type in {"int", "float"}
            ][:10]
            finish_bin_ids = {"lt", "le", "eq", "div", "map_div_k", "round_k", "sub", "mul"}
            finish_bins = [op for op in ordered_binary if op[0] in finish_bin_ids]
            for lhs in (d2_terms[:16] + d3_layer[:16]):
                if evals >= self.max_evals or len(solutions) >= self.max_solutions:
                    break
                for rhs in d01_scalars:
                    if evals >= self.max_evals or len(solutions) >= self.max_solutions:
                        break
                    for op_id, _fam, op_cost, op_imps, guard, fn, render in finish_bins:
                        if evals >= self.max_evals:
                            break
                        try:
                            if not all(guard(a, b) for a, b in zip(lhs.values, rhs.values)):
                                continue
                            evals += 1
                            vals = tuple(fn(a, b) for a, b in zip(lhs.values, rhs.values))
                        except Exception:
                            continue
                        expr_str = render(lhs.expr_code, rhs.expr_code)
                        _register(
                            expr_str,
                            op_id,
                            (lhs.eclass_id, rhs.eclass_id),
                            vals,
                            cost=lhs.cost + rhs.cost + op_cost,
                            imports=lhs.imports | rhs.imports | op_imps,
                            depth=3,
                        )

        # --- O(k) Tuple / Pair Composition Lookup directly from QE-OE Table (non-constant components only!) ---
        if (
            len(solutions) < self.max_solutions
            and expected_type.startswith("tuple")
            and all(isinstance(exp, tuple) and 2 <= len(exp) <= 3 for exp in expected_vals)
            and len({len(exp) for exp in expected_vals}) == 1
        ):
            k = len(expected_vals[0])
            comp_exprs: list[OEExpr] = []
            for j in range(k):
                comp_vals = tuple(exp[j] for exp in expected_vals)
                comp_sig = obs_signature(comp_vals)
                if comp_sig is not None and comp_sig in obs_to_best:
                    cand_comp = obs_to_best[comp_sig]
                    # Reject bare constants to prevent memorizing literal tuples on 1 public example
                    if str(cand_comp.sexpr).startswith(("int:", "str:")):
                        break
                    comp_exprs.append(cand_comp)
                else:
                    break
            if len(comp_exprs) == k:
                tup_code = "(" + ", ".join(c.expr_code for c in comp_exprs) + ")"
                tup_imps = frozenset().union(*(c.imports for c in comp_exprs))
                tup_cost = 1 + sum(c.cost for c in comp_exprs)
                if tup_code not in seen_sol_exprs:
                    seen_sol_exprs.add(tup_code)
                    solutions.append((tup_code, tup_imps, tup_cost))

        # Collect compact CEGIS near-misses from QE-OE table when no exact solution was found
        oe_near: list[tuple[str, frozenset[str], int, tuple[Any, ...]]] = []
        if not solutions and expected_vals:
            exp0 = expected_vals[0]
            for cand in sorted(obs_to_best.values(), key=lambda e: (e.cost, len(e.expr_code))):
                if len(oe_near) >= 10:
                    break
                if cand.depth == 0 or not cand.values:
                    continue
                v0 = cand.values[0]
                is_near = False
                if isinstance(exp0, (list, tuple, set)) and isinstance(v0, (list, tuple, set)) and len(exp0) == len(v0) and len(exp0) > 0:
                    is_near = True
                elif isinstance(exp0, float) and isinstance(v0, (int, float)) and not isinstance(v0, bool):
                    if abs(float(v0) - exp0) <= max(0.05, 0.02 * abs(exp0)):
                        is_near = True
                elif isinstance(exp0, int) and not isinstance(exp0, bool) and isinstance(v0, (int, float)) and not isinstance(v0, bool):
                    if abs(v0 - exp0) <= 2 or abs(v0) == abs(exp0):
                        is_near = True
                elif isinstance(exp0, bool) and isinstance(v0, bool) and v0 != exp0:
                    is_near = True
                elif isinstance(exp0, str) and isinstance(v0, str) and (v0.lower() == exp0.lower() or v0.strip() == exp0):
                    is_near = True
                elif isinstance(exp0, str) and isinstance(v0, bool):
                    is_near = True
                elif len(expected_vals) >= 2:
                    # Passes at least half of multi-example specs (candidate for CEGIS edge-case guard!)
                    pass_cnt = sum(1 for vv, ee in zip(cand.values, expected_vals) if outputs_match(vv, ee))
                    if pass_cnt >= len(expected_vals) - 1 and pass_cnt >= 1:
                        is_near = True
                if is_near:
                    oe_near.append((cand.expr_code, cand.imports, cand.cost, cand.values))

        egraph.rebuild()
        return OESearchResult(
            solutions=tuple(solutions),
            evaluated_candidates=evals,
            unique_eclasses=len(obs_to_best),
            oe_merges=merges,
            egraph_enodes=len(egraph._hashcons),
            near_misses=tuple(oe_near),
        )


def wrap_expr_as_function(
    expr_code: str,
    imports: frozenset[str],
    entry_point: str,
    arg_names: Sequence[str],
) -> str:
    """Wrap a synthesized bottom-up expression into a standalone Python function."""
    imp_lines = [f"import {mod}" for mod in sorted(imports)]
    sig = ", ".join(arg_names)
    body = f"def {entry_point}({sig}):\n    return {expr_code}\n"
    return ("\n".join(imp_lines) + "\n" + body) if imp_lines else body
