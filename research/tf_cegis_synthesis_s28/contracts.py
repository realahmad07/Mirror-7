"""Immutable contracts, 32-Byte Galois Abstract Domain, Zero-Leakage Audit & Telemetry for Stage S28.

Stage S28: Trace-Factored Bidirectional `egglog` CEGIS, 12 Higher-Order Algorithmic Skeletons
& Permissive Code Macro Crystal.

STRICT GOVERNANCE & ZERO-LEAKAGE INVARIANTS:
- 100% CPU-native Python 3.11+ standard library ONLY (zero Python 3.12+ stdlib APIs, zero 3rd-party ML/LLM packages).
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training/backpropagation.
- ZERO hardcoded MBPP or HumanEval task IDs, function-name answer tables, or memorized benchmark solutions.
- MBPP-500 (`11..510`): STRICT zero access to `row["code"]`, `test_list[1:]`, or `challenge_test_list` during synthesis.
- HumanEval-164: STRICT 100% Zero-Shot — zero access to `canonical_solution` or `test` during synthesis.
- Frozen `.dcrystal` vault (`restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal`) untouched.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
from typing import Any, Callable, Mapping, Sequence
import zlib

from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    SynthesizedCandidate,
    TrainCodeExample,
    infer_value_type,
    types_compatible,
)

DCRYSTAL_EXPECTED_SHA256 = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "transformers",
        "openai",
        "anthropic",
        "google",
        "genai",
        "litellm",
        "ollama",
        "vllm",
        "cohere",
        "mistralai",
        "groq",
        "huggingface_hub",
        "sklearn",
        "xgboost",
        "lightgbm",
        "numpy",
        "scipy",
        "pandas",
        "cv2",
        "PIL",
        "requests",
        "httpx",
        "aiohttp",
    }
)

_PY312_PLUS_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("itertools", "batched"),
        ("math", "sumprod"),
        ("datetime", "UTC"),
    }
)

_HARDCODED_BENCH_ID_RE = re.compile(r"\b(?:HumanEval/\d+|MBPP[_:/-]\d+|mbpp:\d+)\b")
_FORBIDDEN_SYNTH_DICT_KEYS = frozenset({"canonical_solution", "challenge_test_list"})

# ---------------------------------------------------------------------------
# 1. 32-Byte (256-Bit) Galois Abstract Domain A
#    A := A_type(32b) x A_order(32b) x A_interval(64b) x A_len_oct(64b) x A_mset_bloom(64b)
# ---------------------------------------------------------------------------

# Low 32 bits of w0: A_type bitmask
T_NONE = 1 << 0
T_BOOL = 1 << 1
T_INT = 1 << 2
T_FLOAT = 1 << 3
T_STR = 1 << 4
T_LIST = 1 << 5
T_TUPLE = 1 << 6
T_SET = 1 << 7
T_DICT = 1 << 8
T_LIST_INT = 1 << 9
T_LIST_FLOAT = 1 << 10
T_LIST_STR = 1 << 11
T_LIST_TUPLE = 1 << 12
T_LIST_LIST = 1 << 13
T_LIST_DICT = 1 << 14
T_TUPLE_NUM = 1 << 15
T_TUPLE_STR = 1 << 16
T_TUPLE_SEQ = 1 << 17
T_LIST_BOOL = 1 << 18
T_TYPE_OBJ = 1 << 19
T_ANY_MASK = (1 << 20) - 1

T_NUMERIC_MASK = T_INT | T_FLOAT
T_SEQ_MASK = (
    T_LIST
    | T_TUPLE
    | T_LIST_INT
    | T_LIST_FLOAT
    | T_LIST_STR
    | T_LIST_TUPLE
    | T_LIST_LIST
    | T_LIST_DICT
    | T_LIST_BOOL
    | T_TUPLE_NUM
    | T_TUPLE_STR
    | T_TUPLE_SEQ
)
T_CONTAINER_MASK = T_SEQ_MASK | T_STR | T_SET | T_DICT

# High 32 bits of w0 (bits 0..31 before << 32): A_order_props universal property bits
# Note: bit=1 means property holds across ALL observed elements/examples in the set (sound over-approx:
# we store MAY-satisfy flags so meet is bitwise AND and bottom check is fast).
P_MAY_NONNEG = 1 << 0
P_MAY_NEG = 1 << 1
P_MAY_ZERO = 1 << 2
P_MAY_EVEN = 1 << 3
P_MAY_ODD = 1 << 4
P_MAY_SORTED_ASC = 1 << 5
P_MAY_SORTED_DESC = 1 << 6
P_MAY_UNSORTED = 1 << 7
P_MAY_UNIQUE = 1 << 8
P_MAY_HAS_DUP = 1 << 9
P_MAY_EMPTY = 1 << 10
P_MAY_NONEMPTY = 1 << 11
P_MAY_LOWER = 1 << 12
P_MAY_UPPER = 1 << 13
P_MAY_MIXED_CASE = 1 << 14
P_MAY_DIGITS = 1 << 15
P_MAY_ALPHA = 1 << 16
P_MAY_BOOL_TRUE = 1 << 17
P_MAY_BOOL_FALSE = 1 << 18
P_ALL_PROPS_MASK = (1 << 19) - 1

_I32_MIN = -(1 << 30)
_I32_MAX = (1 << 30) - 1
_U16_MAX = 65535
_I16_MIN = -32767
_I16_MAX = 32767

_TYPE_NAME_TO_BITS: dict[str, int] = {
    "none": T_NONE,
    "bool": T_BOOL,
    "int": T_INT,
    "float": T_FLOAT,
    "num": T_INT | T_FLOAT,
    "str": T_STR,
    "list": T_LIST | T_LIST_INT | T_LIST_FLOAT | T_LIST_STR | T_LIST_TUPLE | T_LIST_LIST | T_LIST_DICT | T_LIST_BOOL,
    "list_int": T_LIST | T_LIST_INT,
    "list_num": T_LIST | T_LIST_INT | T_LIST_FLOAT,
    "list_float": T_LIST | T_LIST_FLOAT,
    "list_str": T_LIST | T_LIST_STR,
    "list_bool": T_LIST | T_LIST_BOOL,
    "list_tuple": T_LIST | T_LIST_TUPLE,
    "list_list": T_LIST | T_LIST_LIST,
    "list_seq": T_LIST | T_LIST_LIST | T_LIST_TUPLE,
    "list_dict": T_LIST | T_LIST_DICT,
    "tuple": T_TUPLE | T_TUPLE_NUM | T_TUPLE_STR | T_TUPLE_SEQ,
    "tuple_num": T_TUPLE | T_TUPLE_NUM,
    "tuple_str": T_TUPLE | T_TUPLE_STR,
    "tuple_seq": T_TUPLE | T_TUPLE_SEQ,
    "seq": T_SEQ_MASK | T_STR,
    "iter": T_CONTAINER_MASK,
    "set": T_SET,
    "dict": T_DICT,
    "any": T_ANY_MASK,
}


def type_tag_to_mask(tag: str) -> int:
    return _TYPE_NAME_TO_BITS.get(tag, T_ANY_MASK)


def _clamp_i32(v: int) -> int:
    return _I32_MIN if v < _I32_MIN else (_I32_MAX if v > _I32_MAX else v)


def _clamp_u16(v: int) -> int:
    return 0 if v < 0 else (_U16_MAX if v > _U16_MAX else v)


def _clamp_i16(v: int) -> int:
    return _I16_MIN if v < _I16_MIN else (_I16_MAX if v > _I16_MAX else v)


def _bloom64_elem(x: Any) -> int:
    """Deterministic 2-bit 64-bit Bloom hash for one scalar element or character."""
    if isinstance(x, bool):
        raw = b"b:1" if x else b"b:0"
    elif isinstance(x, int):
        raw = f"i:{x}".encode("ascii", errors="ignore")
    elif isinstance(x, float):
        raw = f"f:{round(x, 4)}".encode("ascii", errors="ignore")
    elif isinstance(x, str):
        raw = b"s:" + x[:32].encode("utf-8", errors="ignore")
    elif x is None:
        raw = b"n:0"
    else:
        raw = f"t:{type(x).__name__}".encode("ascii", errors="ignore")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    h = int.from_bytes(digest, "little")
    b1 = h & 63
    b2 = (h >> 8) & 63
    return (1 << b1) | (1 << b2)


def compute_bloom64_for_value(val: Any) -> int:
    """Compute 64-bit multiset/charset Bloom mask for a Python value."""
    if isinstance(val, str):
        mask = 0
        for ch in val[:128]:
            mask |= _bloom64_elem(ch)
        return mask
    if isinstance(val, (list, tuple, set, frozenset)):
        mask = 0
        for idx, item in enumerate(val):
            if idx >= 128:
                break
            if isinstance(item, (list, tuple)):
                for sub in item[:16]:
                    mask |= _bloom64_elem(sub)
            else:
                mask |= _bloom64_elem(item)
        return mask
    if isinstance(val, dict):
        mask = 0
        for idx, k in enumerate(val.keys()):
            if idx >= 64:
                break
            mask |= _bloom64_elem(k)
        return mask
    return _bloom64_elem(val)


@dataclass(frozen=True, slots=True)
class GaloisDescriptor32B:
    """Bit-packed 32-byte (4 x uint64) Galois Abstract Domain element `a in A`.

    Satisfies `alpha(C) <= a <=> C subseteq gamma(a)` with fast bitwise/interval meet & join.
    """

    type_mask: int
    order_props: int
    num_lo: int
    num_hi: int
    len_lo: int
    len_hi: int
    dlen_lo: int
    dlen_hi: int
    mset_bloom: int

    @property
    def is_bottom(self) -> bool:
        if (self.type_mask & T_ANY_MASK) == 0:
            return True
        if self.num_lo > self.num_hi:
            return True
        if self.len_lo > self.len_hi:
            return True
        if self.dlen_lo > self.dlen_hi:
            return True
        return False

    def to_words4(self) -> tuple[int, int, int, int]:
        w0 = (self.type_mask & 0xFFFFFFFF) | ((self.order_props & 0xFFFFFFFF) << 32)
        lo32 = self.num_lo & 0xFFFFFFFF
        hi32 = self.num_hi & 0xFFFFFFFF
        w1 = lo32 | (hi32 << 32)
        w2 = (
            (self.len_lo & 0xFFFF)
            | ((self.len_hi & 0xFFFF) << 16)
            | ((self.dlen_lo & 0xFFFF) << 32)
            | ((self.dlen_hi & 0xFFFF) << 48)
        )
        w3 = self.mset_bloom & 0xFFFFFFFFFFFFFFFF
        return (w0, w1, w2, w3)

    def to_bytes32(self) -> bytes:
        w0, w1, w2, w3 = self.to_words4()
        return struct.pack("<4Q", w0, w1, w2, w3)

    @classmethod
    def from_bytes32(cls, raw: bytes) -> GaloisDescriptor32B:
        w0, w1, w2, w3 = struct.unpack("<4Q", raw)
        t_mask = w0 & 0xFFFFFFFF
        o_props = (w0 >> 32) & 0xFFFFFFFF
        lo32 = w1 & 0xFFFFFFFF
        if lo32 & 0x80000000:
            lo32 -= 0x100000000
        hi32 = (w1 >> 32) & 0xFFFFFFFF
        if hi32 & 0x80000000:
            hi32 -= 0x100000000
        l_lo = w2 & 0xFFFF
        l_hi = (w2 >> 16) & 0xFFFF
        dl_lo = (w2 >> 32) & 0xFFFF
        if dl_lo & 0x8000:
            dl_lo -= 0x10000
        dl_hi = (w2 >> 48) & 0xFFFF
        if dl_hi & 0x8000:
            dl_hi -= 0x10000
        return cls(t_mask, o_props, lo32, hi32, l_lo, l_hi, dl_lo, dl_hi, w3)

    @classmethod
    def top(cls, type_mask: int = T_ANY_MASK) -> GaloisDescriptor32B:
        return cls(
            type_mask=type_mask & T_ANY_MASK,
            order_props=P_ALL_PROPS_MASK,
            num_lo=_I32_MIN,
            num_hi=_I32_MAX,
            len_lo=0,
            len_hi=_U16_MAX,
            dlen_lo=_I16_MIN,
            dlen_hi=_I16_MAX,
            mset_bloom=0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def bottom(cls) -> GaloisDescriptor32B:
        return cls(0, 0, 1, -1, 1, 0, 1, -1, 0)

    def meet(self, other: GaloisDescriptor32B) -> GaloisDescriptor32B:
        """Galois lattice meet `a1 sqcap a2` (< 4 logical/interval ops)."""
        tm = self.type_mask & other.type_mask
        op = self.order_props & other.order_props
        n_lo = self.num_lo if self.num_lo > other.num_lo else other.num_lo
        n_hi = self.num_hi if self.num_hi < other.num_hi else other.num_hi
        l_lo = self.len_lo if self.len_lo > other.len_lo else other.len_lo
        l_hi = self.len_hi if self.len_hi < other.len_hi else other.len_hi
        dl_lo = self.dlen_lo if self.dlen_lo > other.dlen_lo else other.dlen_lo
        dl_hi = self.dlen_hi if self.dlen_hi < other.dlen_hi else other.dlen_hi
        bm = self.mset_bloom & other.mset_bloom
        return GaloisDescriptor32B(tm, op, n_lo, n_hi, l_lo, l_hi, dl_lo, dl_hi, bm)

    def join(self, other: GaloisDescriptor32B) -> GaloisDescriptor32B:
        """Galois lattice join `a1 sqcup a2`."""
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        return GaloisDescriptor32B(
            type_mask=self.type_mask | other.type_mask,
            order_props=self.order_props | other.order_props,
            num_lo=min(self.num_lo, other.num_lo),
            num_hi=max(self.num_hi, other.num_hi),
            len_lo=min(self.len_lo, other.len_lo),
            len_hi=max(self.len_hi, other.len_hi),
            dlen_lo=min(self.dlen_lo, other.dlen_lo),
            dlen_hi=max(self.dlen_hi, other.dlen_hi),
            mset_bloom=self.mset_bloom | other.mset_bloom,
        )

    @classmethod
    def alpha_values(
        cls,
        values: Sequence[Any],
        ref_in0_values: Sequence[Any] | None = None,
    ) -> GaloisDescriptor32B:
        """Abstraction map `alpha(v_1..v_m)` lifting concrete values to `GaloisDescriptor32B`."""
        if not values:
            return cls.top()
        t_mask = 0
        o_props = 0
        n_lo = _I32_MAX
        n_hi = _I32_MIN
        saw_num = False
        l_lo = _U16_MAX
        l_hi = 0
        saw_len = False
        dl_lo = _I16_MAX
        dl_hi = _I16_MIN
        saw_dlen = False
        bloom = 0

        for idx, v in enumerate(values):
            vt = infer_value_type(v)
            t_mask |= _TYPE_NAME_TO_BITS.get(vt, T_ANY_MASK)
            if isinstance(v, type):
                t_mask |= T_TYPE_OBJ
            bloom |= compute_bloom64_for_value(v)

            if isinstance(v, bool):
                o_props |= P_MAY_BOOL_TRUE if v else P_MAY_BOOL_FALSE
            elif isinstance(v, (int, float)):
                saw_num = True
                iv = _clamp_i32(int(round(v))) if isinstance(v, float) and not (v != v or abs(v) > 1e15) else (
                    _clamp_i32(v) if isinstance(v, int) else 0
                )
                if iv < n_lo:
                    n_lo = iv
                if iv > n_hi:
                    n_hi = iv
                if v >= 0:
                    o_props |= P_MAY_NONNEG
                if v < 0:
                    o_props |= P_MAY_NEG
                if v == 0:
                    o_props |= P_MAY_ZERO
                if isinstance(v, int):
                    o_props |= P_MAY_EVEN if (v % 2 == 0) else P_MAY_ODD
            elif isinstance(v, (list, tuple, str, set, dict)):
                saw_len = True
                lv = _clamp_u16(len(v))
                if lv < l_lo:
                    l_lo = lv
                if lv > l_hi:
                    l_hi = lv
                o_props |= P_MAY_EMPTY if len(v) == 0 else P_MAY_NONEMPTY
                if ref_in0_values is not None and idx < len(ref_in0_values):
                    r0 = ref_in0_values[idx]
                    if isinstance(r0, (list, tuple, str, set, dict)):
                        saw_dlen = True
                        dl = _clamp_i16(len(v) - len(r0))
                        if dl < dl_lo:
                            dl_lo = dl
                        if dl > dl_hi:
                            dl_hi = dl
                if isinstance(v, str):
                    if v == v.lower():
                        o_props |= P_MAY_LOWER
                    if v == v.upper():
                        o_props |= P_MAY_UPPER
                    if v != v.lower() and v != v.upper():
                        o_props |= P_MAY_MIXED_CASE
                    if v.isdigit():
                        o_props |= P_MAY_DIGITS
                    if v.isalpha():
                        o_props |= P_MAY_ALPHA
                elif isinstance(v, (list, tuple)) and v:
                    nums = [x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]
                    if nums:
                        saw_num = True
                        lo_e = _clamp_i32(int(min(nums)))
                        hi_e = _clamp_i32(int(max(nums)))
                        if lo_e < n_lo:
                            n_lo = lo_e
                        if hi_e > n_hi:
                            n_hi = hi_e
                        if all(x >= 0 for x in nums):
                            o_props |= P_MAY_NONNEG
                        if any(x < 0 for x in nums):
                            o_props |= P_MAY_NEG
                        if all(isinstance(x, int) and x % 2 == 0 for x in nums):
                            o_props |= P_MAY_EVEN
                        if all(isinstance(x, int) and x % 2 != 0 for x in nums):
                            o_props |= P_MAY_ODD
                    try:
                        asc = all(v[k] <= v[k + 1] for k in range(len(v) - 1))
                        desc = all(v[k] >= v[k + 1] for k in range(len(v) - 1))
                        if asc:
                            o_props |= P_MAY_SORTED_ASC
                        if desc:
                            o_props |= P_MAY_SORTED_DESC
                        if not asc and not desc:
                            o_props |= P_MAY_UNSORTED
                    except TypeError:
                        o_props |= P_MAY_UNSORTED
                    try:
                        if len(set(v)) == len(v):
                            o_props |= P_MAY_UNIQUE
                        else:
                            o_props |= P_MAY_HAS_DUP
                    except TypeError:
                        pass

        if not saw_num:
            n_lo, n_hi = _I32_MIN, _I32_MAX
        if not saw_len:
            l_lo, l_hi = 0, _U16_MAX
        if not saw_dlen:
            dl_lo, dl_hi = _I16_MIN, _I16_MAX
        if o_props == 0:
            o_props = P_ALL_PROPS_MASK
        return cls(t_mask or T_ANY_MASK, o_props, n_lo, n_hi, l_lo, l_hi, dl_lo, dl_hi, bloom)


# ---------------------------------------------------------------------------
# 2. Liquid Precondition & Specification Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArgPrecondition:
    """Decidable Liquid Refinement qualifier `{x_j : tau_j | phi_pre_j(x_j)}` for parameter j."""

    arg_name: str
    type_tag: str
    non_empty: bool = False
    min_len: int = 0
    max_len: int = 10000
    int_min: int | None = None
    int_max: int | None = None
    strictly_positive: bool = False
    non_negative: bool = False
    rectangular_matrix: bool = False
    square_matrix: bool = False
    fixed_tuple_elem_arity: int | None = None
    sorted_input: bool = False
    unique_elements: bool = False
    binary_chars_only: bool = False
    numeric_strings_only: bool = False
    alpha_only: bool = False
    lowercase_only: bool = False

    def accepts(self, val: Any) -> bool:
        """Evaluate `phi_pre_j(val)` in O(1)/O(|val|) without SMT calls."""
        if self.type_tag != "any" and not types_compatible(self.type_tag, infer_value_type(val)):
            if not (self.type_tag.startswith("list") and isinstance(val, list) and len(val) == 0):
                if not (self.type_tag.startswith("tuple") and isinstance(val, tuple) and len(val) == 0):
                    return False
        if isinstance(val, bool):
            return self.type_tag in {"any", "bool"}
        if isinstance(val, (int, float)):
            if self.strictly_positive and val <= 0:
                return False
            if self.non_negative and val < 0:
                return False
            if self.int_min is not None and val < self.int_min:
                return False
            if self.int_max is not None and val > self.int_max:
                return False
        if isinstance(val, (list, tuple, str, set, dict)):
            if self.non_empty and len(val) == 0:
                return False
            if len(val) < self.min_len or len(val) > self.max_len:
                return False
        if isinstance(val, str):
            if self.binary_chars_only and any(c not in "01 " for c in val):
                return False
            if self.numeric_strings_only and (not val or not val.lstrip("+-").isdigit()):
                return False
            if self.alpha_only and val and not all(c.isalpha() or c.isspace() for c in val):
                return False
            if self.lowercase_only and val != val.lower():
                return False
        if isinstance(val, (list, tuple)) and val:
            if self.strictly_positive and all(isinstance(x, (int, float)) for x in val):
                if any(x <= 0 for x in val):
                    return False
            if self.non_negative and all(isinstance(x, (int, float)) for x in val):
                if any(x < 0 for x in val):
                    return False
            if self.rectangular_matrix:
                if not all(isinstance(r, (list, tuple)) for r in val):
                    return False
                w0 = len(val[0])
                if w0 == 0 or any(len(r) != w0 for r in val):
                    return False
                if self.square_matrix and len(val) != w0:
                    return False
            if self.fixed_tuple_elem_arity is not None:
                if not all(isinstance(r, (list, tuple)) and len(r) == self.fixed_tuple_elem_arity for r in val):
                    return False
            if self.sorted_input:
                try:
                    if not all(val[i] <= val[i + 1] for i in range(len(val) - 1)):
                        return False
                except TypeError:
                    return False
            if self.unique_elements:
                try:
                    if len(set(val)) != len(val):
                        return False
                except TypeError:
                    pass
        return True


@dataclass(frozen=True)
class EdgeCaseContract:
    """Explicit prose-extracted edge case rule (e.g. `if not x: return 0` or `if n <= 0: return []`)."""

    condition_code: str
    return_expr_code: str
    trigger_probe: tuple[Any, ...] | None = None
    confidence: float = 1.0


@dataclass(frozen=True)
class CompiledTaskSpec:
    """Complete Liquid Refinement & Decomposed Specification compiled from prompt + public examples."""

    task: PublicSynthesisTask
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    arg_preconditions: tuple[ArgPrecondition, ...]
    target_galois: GaloisDescriptor32B
    input0_galois: GaloisDescriptor32B
    lemmas: frozenset[str]
    extracted_constants: Mapping[str, tuple[Any, ...]]
    edge_contracts: tuple[EdgeCaseContract, ...]
    redundant_len_idx: int | None
    one_indexed: bool
    case_insensitive: bool
    modulo_const: int | None
    round_digits: int | None
    sorted_output: str | None  # "asc" | "desc" | None
    unique_output: bool
    skeleton_priors: tuple[str, ...]
    inline_probes: tuple[tuple[Any, ...], ...]  # up to 4 phi_pre-valid boundary/content probes

    def accepts_args(self, args: Sequence[Any]) -> bool:
        if len(args) != self.arity:
            return False
        if self.redundant_len_idx is not None and 0 < self.redundant_len_idx < self.arity:
            a0 = args[0]
            if isinstance(a0, (list, tuple, str)) and args[self.redundant_len_idx] != len(a0):
                return False
        return all(pre.accepts(val) for pre, val in zip(self.arg_preconditions, args))


# ---------------------------------------------------------------------------
# 3. Code Crystal Entry & Synthesis Telemetry Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodeCrystalEntry:
    """One mined typed AST expression, comprehension idiom, hole macro, or pure helper function."""

    entry_id: str
    kind: str  # "expr" | "comprehension" | "hole_macro" | "helper_fn" | "train_skill"
    source_provenance: str  # e.g. "stdlib:itertools" | "stdlib:collections" | "mbpp_train:612"
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    code_template: str
    holes: tuple[str, ...]
    imports: tuple[str, ...]
    cue_tokens: tuple[str, ...]
    ast_size: int
    support_count: int
    mdl_gain_bits: int
    galois_out: GaloisDescriptor32B


@dataclass
class ZeroLeakageAuditCounter:
    """Runtime & static verification ledger guaranteeing zero benchmark leakage."""

    mbpp_test_tasks_loaded: int = 0
    mbpp_code_reads_on_test: int = 0
    mbpp_hidden_assert_reads_during_synth: int = 0
    humaneval_tasks_loaded: int = 0
    humaneval_solution_reads_during_synth: int = 0
    humaneval_test_reads_during_synth: int = 0
    emitted_programs_checked: int = 0
    syntax_error_emissions: int = 0
    ast_unsafe_emissions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mbpp_test_tasks_loaded": self.mbpp_test_tasks_loaded,
            "mbpp_code_reads_on_test": self.mbpp_code_reads_on_test,
            "mbpp_hidden_assert_reads_during_synth": self.mbpp_hidden_assert_reads_during_synth,
            "humaneval_tasks_loaded": self.humaneval_tasks_loaded,
            "humaneval_solution_reads_during_synth": self.humaneval_solution_reads_during_synth,
            "humaneval_test_reads_during_synth": self.humaneval_test_reads_during_synth,
            "emitted_programs_checked": self.emitted_programs_checked,
            "syntax_error_emissions": self.syntax_error_emissions,
            "ast_unsafe_emissions": self.ast_unsafe_emissions,
            "zero_leakage_verified": (
                self.mbpp_code_reads_on_test == 0
                and self.mbpp_hidden_assert_reads_during_synth == 0
                and self.humaneval_solution_reads_during_synth == 0
                and self.humaneval_test_reads_during_synth == 0
            ),
            "zero_broken_or_unsafe_emissions": (
                self.syntax_error_emissions == 0 and self.ast_unsafe_emissions == 0
            ),
        }


# ---------------------------------------------------------------------------
# 4. Shared Integrity, Memory & Statistical Bootstrap Utilities
# ---------------------------------------------------------------------------


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compressed_bits(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    return len(zlib.compress(raw, level=9)) * 8 if raw else 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_dcrystal_untouched(repo_root: Path) -> dict[str, Any]:
    """Verify the frozen `.dcrystal` vault exists and matches its pinned SHA-256."""
    dc_path = repo_root / "restorevalutecrytaled" / "mirror_crystal_all_datasets.dcrystal"
    if not dc_path.is_file():
        return {
            "exists": False,
            "sha256": "",
            "expected_sha256": DCRYSTAL_EXPECTED_SHA256,
            "verified": False,
        }
    actual = sha256_file(dc_path)
    return {
        "exists": True,
        "sha256": actual,
        "expected_sha256": DCRYSTAL_EXPECTED_SHA256,
        "verified": actual == DCRYSTAL_EXPECTED_SHA256,
    }


def get_process_peak_rss_mb() -> float:
    """Return true 64-bit Windows / POSIX OS-level process peak working set (RSS) in MiB."""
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
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(usage / div, 3)
    except Exception:
        return 0.0


def bootstrap_rate_ci95(outcomes: Sequence[int], *, n_boot: int = 2000, seed: int = 28) -> dict[str, float]:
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
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(mean, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def paired_bootstrap_diff_ci95(
    full_outcomes: Sequence[int],
    abl_outcomes: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 128,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for `full - ablation` pass-rate difference."""
    n = min(len(full_outcomes), len(abl_outcomes))
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [full_outcomes[i] - abl_outcomes[i] for i in range(n)]
    delta = sum(diffs) / n
    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_deltas.append(s / n)
    boot_deltas.sort()
    lo = boot_deltas[int(0.025 * n_boot)]
    hi = boot_deltas[min(n_boot - 1, int(0.975 * n_boot))]
    return {"delta": round(delta, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def audit_s28_isolation(pkg_root: Path | None = None) -> dict[str, Any]:
    """Static AST audit enforcing zero LLM/GPU/3rd-party imports, Py3.11 compat,
    zero hardcoded benchmark task IDs, and zero hidden-field accesses in learner modules.
    """
    root = pkg_root or Path(__file__).resolve().parent
    violations: list[str] = []
    scanned = 0
    for py in sorted(root.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(py))
        except SyntaxError as exc:
            violations.append(f"{py.name}: SyntaxError {exc}")
            continue
        rel = py.relative_to(root).as_posix()
        is_learner_file = not (
            rel.startswith("tests/")
            or rel.startswith("evaluation/")
            or rel == "contracts.py"
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    if parts & FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                if parts & FORBIDDEN_IMPORTS:
                    violations.append(f"{rel}: forbidden from-import {node.module}")
                if node.module == "itertools" and any(a.name == "batched" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ itertools.batched")
                if node.module == "math" and any(a.name == "sumprod" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ math.sumprod")
                if node.module == "datetime" and any(a.name == "UTC" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ datetime.UTC")
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and (node.value.id, node.attr) in _PY312_PLUS_ATTRS:
                    violations.append(f"{rel}: Python 3.12+ attribute {node.value.id}.{node.attr}")
                if node.attr == "walk" and isinstance(node.value, ast.Name) and "path" in node.value.id.lower():
                    violations.append(f"{rel}: potential Python 3.12+ Path.walk")
            elif is_learner_file and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _HARDCODED_BENCH_ID_RE.search(node.value):
                    violations.append(f"{rel}: hardcoded benchmark ID literal {node.value!r}")
                if node.value in _FORBIDDEN_SYNTH_DICT_KEYS:
                    violations.append(f"{rel}: forbidden hidden benchmark field literal {node.value!r}")

    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}


__all__ = [
    "ArgPrecondition",
    "CodeCrystalEntry",
    "CompiledTaskSpec",
    "DCRYSTAL_EXPECTED_SHA256",
    "EdgeCaseContract",
    "FORBIDDEN_IMPORTS",
    "GaloisDescriptor32B",
    "P_ALL_PROPS_MASK",
    "P_MAY_ALPHA",
    "P_MAY_BOOL_FALSE",
    "P_MAY_BOOL_TRUE",
    "P_MAY_DIGITS",
    "P_MAY_EMPTY",
    "P_MAY_EVEN",
    "P_MAY_HAS_DUP",
    "P_MAY_LOWER",
    "P_MAY_MIXED_CASE",
    "P_MAY_NEG",
    "P_MAY_NONEMPTY",
    "P_MAY_NONNEG",
    "P_MAY_ODD",
    "P_MAY_SORTED_ASC",
    "P_MAY_SORTED_DESC",
    "P_MAY_UNIQUE",
    "P_MAY_UNSORTED",
    "P_MAY_UPPER",
    "P_MAY_ZERO",
    "PublicIOExample",
    "PublicSynthesisTask",
    "SynthesizedCandidate",
    "T_ANY_MASK",
    "T_BOOL",
    "T_CONTAINER_MASK",
    "T_DICT",
    "T_FLOAT",
    "T_INT",
    "T_LIST",
    "T_LIST_BOOL",
    "T_LIST_DICT",
    "T_LIST_FLOAT",
    "T_LIST_INT",
    "T_LIST_LIST",
    "T_LIST_STR",
    "T_LIST_TUPLE",
    "T_NONE",
    "T_NUMERIC_MASK",
    "T_SEQ_MASK",
    "T_SET",
    "T_STR",
    "T_TUPLE",
    "T_TUPLE_NUM",
    "T_TUPLE_SEQ",
    "T_TUPLE_STR",
    "T_TYPE_OBJ",
    "TrainCodeExample",
    "ZeroLeakageAuditCounter",
    "audit_s28_isolation",
    "bootstrap_rate_ci95",
    "canonical_json_bytes",
    "compressed_bits",
    "compute_bloom64_for_value",
    "get_process_peak_rss_mb",
    "infer_value_type",
    "paired_bootstrap_diff_ci95",
    "sha256_file",
    "type_tag_to_mask",
    "types_compatible",
    "verify_dcrystal_untouched",
]
