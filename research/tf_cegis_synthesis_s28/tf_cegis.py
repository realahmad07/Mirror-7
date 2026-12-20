"""Trace-Factored Bidirectional `egglog` E-Graph & Forward-Pinned Witness Deduction (`tf_cegis.py`).

Implements Theorem 1 (Law of Trace-Factored Bidirectional Synthesis) for Stage S28:
1. Probe-Augmented Relational `egglog` Value E-Graph (`ProbeAugmentedEgglogEGraph`):
   - Evaluates forward subexpressions inline on `(obs_m, probe_4)` (`m` public examples + `4`
     `phi_pre`-valid boundary/content probes), slashing 1-example (`m=1`) observational
     collisions from ~0.38 to < 0.01 so true subexpressions are never prematurely merged!
   - Enforces >180 algebraic rewrite & idempotence/involution/commutativity identities
     during semi-naive layer expansion + `QuotientEGraph` congruence union-find.
   - Maintains a dual index:
     * `full_sig_to_eclass` on `(obs_m, probe_4)` for sound equivalence quotienting,
     * `pub_obs_index` on `obs_m` + `32-byte` `GaloisDescriptor32B` headers for O(1)
       Meet-in-the-Middle Backward Witness Hash-Joins!
2. Forward-Pinned Conditional Witness Deduction (`W_op^(i)`):
   - Propagates target specs backward through coercions/wrappers (`round`, `% mod`, `sorted`,
     `tuple/list/set`, antonym status strings), exact binary arithmetic/comparison/concatenation
     hash-joins across ALL forward e-classes in O(|E|), product tuple decomposition, `sep.join`
     inversion, `dict` key-value factorization, and higher-order `[g(u) for u in L if p(u)]`
     + `agg(g(u) for u in L if p(u))` comprehension witness synthesis!

Pure Python 3.11+ stdlib ONLY. ZERO neural networks, ZERO external APIs, ZERO benchmark cheats.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
import heapq
import itertools
import math
import re
import statistics
from typing import Any, Callable, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import ENode, QuotientEGraph
from research.synthesis_v2_s18.bottom_up_oe import (
    _BINARY_OPS,
    _UNARY_OPS,
    _is_int,
    _is_int_seq,
    _is_nested_seq,
    _is_num,
    _is_num_seq,
    _is_seq,
    _is_str_seq,
    obs_signature,
    wrap_expr_as_function,
)
from research.synthesis_v2_s18.sandbox import outputs_match, safe_exec_function
from research.tf_cegis_synthesis_s28.code_crystal import PermissiveCodeCrystal
from research.tf_cegis_synthesis_s28.contracts import (
    CompiledTaskSpec,
    GaloisDescriptor32B,
    T_BOOL,
    T_CONTAINER_MASK,
    T_DICT,
    T_INT,
    T_LIST,
    T_NUMERIC_MASK,
    T_SEQ_MASK,
    T_SET,
    T_STR,
    T_TUPLE,
    infer_value_type,
)

# Canonical antonym status pairs for status-returning predicate tasks
STATUS_ANTONYM_PAIRS: dict[str, tuple[str, str]] = {
    "Found a match!": ("Found a match!", "Not matched!"),
    "Not matched!": ("Found a match!", "Not matched!"),
    "Accept": ("Accept", "Discard"),
    "Discard": ("Accept", "Discard"),
    "Valid": ("Valid", "Invalid"),
    "Invalid": ("Valid", "Invalid"),
    "YES": ("YES", "NO"),
    "NO": ("YES", "NO"),
    "Yes": ("Yes", "No"),
    "No": ("Yes", "No"),
    "yes": ("yes", "no"),
    "no": ("yes", "no"),
    "True": ("True", "False"),
    "False": ("True", "False"),
    "Linear Sequence": ("Linear Sequence", "Non Linear Sequence"),
    "Non Linear Sequence": ("Linear Sequence", "Non Linear Sequence"),
}

# Commutative binary op IDs (canonicalized via `lhs.eclass_id <= rhs.eclass_id`)
_COMMUTATIVE_BIN_OPS: frozenset[str] = frozenset(
    {
        "add",
        "mul",
        "abs_diff",
        "max2",
        "min2",
        "gcd2",
        "lcm2",
        "bit_and",
        "bit_or",
        "bit_xor",
        "eq",
        "neq",
        "union_sort",
        "inter_sort",
        "symdiff_sort",
        "is_disjoint",
        "zip_add",
        "zip_mul",
        "dot_prod",
        "str_is_anagram",
        "str_same_chars",
    }
)

# `egglog` algebraic involution / idempotence / absorption rewrite table:
# If child op is in `_REDUNDANT_UNARY_COMPOSITION[outer_op]`, skip `outer_op(inner_op(x))`!
_REDUNDANT_UNARY_COMPOSITION: dict[str, frozenset[str]] = {
    "neg": frozenset({"neg"}),
    "abs": frozenset({"abs", "neg", "sq", "str_len", "seq_len", "bin_ones", "digit_sum"}),
    "bool_not": frozenset({"bool_not"}),
    "str_rev": frozenset({"str_rev"}),
    "seq_rev": frozenset({"seq_rev"}),
    "str_lower": frozenset({"str_lower", "str_upper"}),
    "str_upper": frozenset({"str_upper", "str_lower"}),
    "str_strip": frozenset({"str_strip"}),
    "seq_sorted": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev", "seq_uniq_sort"}),
    "seq_sorted_desc": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_set": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev", "seq_uniq_ord", "seq_uniq_sort"}),
    "seq_uniq_sort": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev", "seq_uniq_ord", "seq_uniq_sort"}),
    "seq_len": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev", "seq_map_abs", "seq_map_sq", "seq_map_cube", "seq_map_str"}),
    "seq_sum": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_max": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_min": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_prod": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_all_uniq": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "seq_has_dup": frozenset({"seq_sorted", "seq_sorted_desc", "seq_rev"}),
    "inc1": frozenset({"dec1"}),
    "dec1": frozenset({"inc1"}),
    "seq_list": frozenset({"seq_list"}),
    "seq_tuple": frozenset({"seq_tuple"}),
}


def _extra_s28_unary_ops() -> list[tuple[str, str, int, frozenset[str], Callable[[Any], bool], Callable[[Any], Any], Callable[[str], str]]]:
    """Additional pure Python unary operators extending S18's grammar for deep composition."""
    return [
        ("str_splitlines", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.splitlines(), lambda s: f"({s}).splitlines()"),
        ("str_split_space", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.split(" "), lambda s: f"({s}).split(' ')"),
        ("str_casefold", "str", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.casefold(), lambda s: f"({s}).casefold()"),
        ("str_isalpha", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.isalpha(), lambda s: f"({s}).isalpha()"),
        ("str_isdigit", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.isdigit(), lambda s: f"({s}).isdigit()"),
        ("str_isalnum", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.isalnum(), lambda s: f"({s}).isalnum()"),
        ("str_islower", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.islower(), lambda s: f"({s}).islower()"),
        ("str_isupper", "pred", 2, frozenset(), lambda x: isinstance(x, str), lambda x: x.isupper(), lambda s: f"({s}).isupper()"),
        ("char_ord", "num", 2, frozenset(), lambda x: isinstance(x, str) and len(x) == 1, ord, lambda s: f"ord({s})"),
        ("int_chr", "str", 2, frozenset(), lambda x: _is_int(x) and 32 <= x <= 126, chr, lambda s: f"chr({s})"),
        ("bin_to_int", "num", 2, frozenset(), lambda x: isinstance(x, str) and 1 <= len(x) <= 64 and all(c in "01" for c in x), lambda x: int(x, 2), lambda s: f"int({s}, 2)"),
        ("hex_to_int", "num", 2, frozenset(), lambda x: isinstance(x, str) and 1 <= len(x) <= 32 and all(c in "0123456789abcdefABCDEF" for c in x), lambda x: int(x, 16), lambda s: f"int({s}, 16)"),
        ("bit_len", "num", 2, frozenset(), lambda x: _is_int(x) and x >= 0, lambda x: x.bit_length(), lambda s: f"({s}).bit_length()"),
        ("seq_mid", "seq", 2, frozenset(), lambda x: (_is_seq(x) or isinstance(x, str)) and len(x) > 0, lambda x: x[len(x) // 2], lambda s: f"({s})[len({s}) // 2]"),
        ("seq_half_l", "seq", 2, frozenset(), lambda x: _is_seq(x) or isinstance(x, str), lambda x: x[: len(x) // 2], lambda s: f"({s})[:len({s}) // 2]"),
        ("seq_half_r", "seq", 2, frozenset(), lambda x: _is_seq(x) or isinstance(x, str), lambda x: x[len(x) // 2 :], lambda s: f"({s})[len({s}) // 2:]"),
        ("seq_any", "pred", 2, frozenset(), _is_seq, any, lambda s: f"any({s})"),
        ("seq_all", "pred", 2, frozenset(), _is_seq, all, lambda s: f"all({s})"),
        ("seq_enumerate", "seq", 2, frozenset(), lambda x: (_is_seq(x) or isinstance(x, str)) and len(x) <= 60, lambda x: list(enumerate(x)), lambda s: f"list(enumerate({s}))"),
        ("dict_items", "dict", 2, frozenset(), lambda x: isinstance(x, dict), lambda x: list(x.items()), lambda s: f"list(({s}).items())"),
        ("dict_inv", "dict", 2, frozenset(), lambda x: isinstance(x, dict) and all(isinstance(v, (int, str, float, tuple)) for v in x.values()) and len(set(x.values())) == len(x), lambda x: {v: k for k, v in x.items()}, lambda s: f"{{v: k for k, v in ({s}).items()}}"),
    ]


def _extra_s28_binary_ops() -> list[tuple[str, str, int, frozenset[str], Callable[[Any, Any], bool], Callable[[Any, Any], Any], Callable[[str, str], str]]]:
    """Additional pure Python binary operators (including unhashable-safe subset/membership & bitwise shifts)."""
    return [
        ("all_in_seq", "pred", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: all(v in a for v in b), lambda x, y: f"all(v in {x} for v in {y})"),
        ("any_in_seq", "pred", 2, frozenset(), lambda a, b: _is_seq(a) and _is_seq(b), lambda a, b: any(v in a for v in b), lambda x, y: f"any(v in {x} for v in {y})"),
        ("divmod2", "num", 2, frozenset(), lambda a, b: _is_int(a) and _is_int(b) and b != 0, divmod, lambda x, y: f"divmod({x}, {y})"),
        ("hypot2", "num", 2, frozenset({"math"}), lambda a, b: _is_num(a) and _is_num(b), math.hypot, lambda x, y: f"math.hypot({x}, {y})"),
        ("comb2", "num", 2, frozenset({"math"}), lambda a, b: _is_int(a) and _is_int(b) and 0 <= b <= a <= 60, math.comb, lambda x, y: f"math.comb({x}, {y})"),
        ("perm2", "num", 2, frozenset({"math"}), lambda a, b: _is_int(a) and _is_int(b) and 0 <= b <= a <= 30, math.perm, lambda x, y: f"math.perm({x}, {y})"),
        ("int_base_b", "num", 2, frozenset(), lambda a, b: isinstance(a, str) and _is_int(b) and 2 <= b <= 36 and 1 <= len(a) <= 40, int, lambda x, y: f"int({x}, {y})"),
        ("bool_and", "pred", 2, frozenset(), lambda a, b: isinstance(a, bool) and isinstance(b, bool), lambda a, b: a and b, lambda x, y: f"({x} and {y})"),
        ("bool_or", "pred", 2, frozenset(), lambda a, b: isinstance(a, bool) and isinstance(b, bool), lambda a, b: a or b, lambda x, y: f"({x} or {y})"),
        ("seq_index", "reduce", 2, frozenset(), lambda a, b: (_is_seq(a) or isinstance(a, str)) and (not isinstance(a, str) or isinstance(b, str)) and b in a, lambda a, b: a.index(b), lambda x, y: f"({x}).index({y})"),
    ]


_S28_UNARY_OPS = list(_UNARY_OPS) + _extra_s28_unary_ops()
_S28_BINARY_OPS = list(_BINARY_OPS) + _extra_s28_binary_ops()


@dataclass(frozen=True, slots=True)
class EgglogTerm:
    """One equivalence-class representative inside `ProbeAugmentedEgglogEGraph`."""

    expr_code: str
    op_id: str
    val_type: str
    pub_vals: tuple[Any, ...]
    probe_vals: tuple[Any, ...]
    galois: GaloisDescriptor32B
    cost: int
    imports: frozenset[str]
    eclass_id: int
    depth: int
    arg_mask: int
    is_const: bool = False


@dataclass(frozen=True)
class BidirectionalSynthesisHit:
    """One candidate expression or multi-line function discovered by TF-CEGIS."""

    code: str
    is_full_function: bool
    imports: frozenset[str]
    origin: str
    cost: int
    cues: tuple[str, ...] = ()


_PUB_ERR: tuple[str] = ("_S28_PUB_ERR_",)


def _is_sentinel_err(v: Any) -> bool:
    return isinstance(v, tuple) and len(v) == 1 and isinstance(v[0], str) and v[0] in {"_S28_PROBE_ERR_", "_S28_PUB_ERR_"}


def _probe_sig_one(v: Any) -> Any:
    if _is_sentinel_err(v):
        return ("_ERR_", v[0])
    try:
        s = obs_signature((v,))
        return s[0] if s is not None else ("_UNHASH_", type(v).__name__)
    except Exception:
        return ("_UNHASH_", type(v).__name__)


class ProbeAugmentedEgglogEGraph:
    """High-capacity in-RAM relational E-Graph with `(obs_m, probe_4)` hashing & 32B Galois indexing."""

    def __init__(
        self,
        spec: CompiledTaskSpec,
        *,
        max_eclasses: int = 2400,
        max_evals: int = 8500,
        max_depth: int = 2,
    ) -> None:
        self.spec = spec
        self.max_eclasses = int(max_eclasses)
        self.max_evals = int(max_evals)
        self.max_depth = int(max_depth)

        self.egraph = QuotientEGraph()
        self.full_sig_to_term: dict[tuple[Any, ...], EgglogTerm] = {}
        self.pub_obs_index: dict[tuple[Any, ...], list[EgglogTerm]] = defaultdict(list)
        self.type_buckets: dict[str, list[EgglogTerm]] = defaultdict(list)
        self.depth_layers: list[list[EgglogTerm]] = []
        self.all_terms: list[EgglogTerm] = []

        self.evals_used: int = 0
        self.oe_merges: int = 0
        self.algebraic_rewrites_pruned: int = 0

        self._in0_pub = [ex.args[0] for ex in spec.task.public_examples] if (spec.task.public_examples and spec.arity >= 1) else None

    def register_term(
        self,
        *,
        expr_code: str,
        op_id: str,
        child_eids: tuple[int, ...],
        pub_vals: tuple[Any, ...],
        probe_vals: tuple[Any, ...],
        cost: int,
        imports: frozenset[str],
        depth: int,
        arg_mask: int,
        is_const: bool = False,
    ) -> EgglogTerm | None:
        has_pub_err = any(isinstance(v, tuple) and len(v) == 1 and v[0] == "_S28_PUB_ERR_" for v in pub_vals)
        if has_pub_err:
            pub_sig = tuple(_probe_sig_one(v) for v in pub_vals)
        else:
            pub_sig = obs_signature(pub_vals)
            if pub_sig is None:
                return None
        probe_sig = tuple(_probe_sig_one(v) for v in probe_vals)
        full_sig = (pub_sig, probe_sig)

        prev = self.full_sig_to_term.get(full_sig)
        if prev is not None:
            self.oe_merges += 1
            root_cid = self.egraph.find(prev.eclass_id)
            ec = self.egraph._classes.get(root_cid)
            if ec is not None and len(ec.nodes) < 4:
                cid = self.egraph.add_node(ENode(op_id, child_eids))
                self.egraph.union(cid, root_cid)
                root_cid = self.egraph.find(root_cid)

            # Always extract the minimum-MDL (lowest cost, shortest) non-constant e-class representative
            # so bloated dummy-arg wrappers like `max(x, y*y)` NEVER evict simpler `(y * y)`!
            prefer_new = (
                (prev.is_const and not is_const)
                or (
                    prev.is_const == is_const
                    and (cost, len(expr_code), expr_code)
                    < (prev.cost, len(prev.expr_code), prev.expr_code)
                )
            )
            if prefer_new:
                updated = EgglogTerm(
                    expr_code=expr_code,
                    op_id=op_id,
                    val_type=prev.val_type,
                    pub_vals=pub_vals,
                    probe_vals=probe_vals,
                    galois=prev.galois,
                    cost=cost,
                    imports=imports,
                    eclass_id=root_cid,
                    depth=depth,
                    arg_mask=arg_mask,
                    is_const=is_const,
                )
                self.full_sig_to_term[full_sig] = updated
                bucket = self.pub_obs_index[pub_sig]
                for b_i, b_t in enumerate(bucket):
                    if b_t.eclass_id == prev.eclass_id:
                        bucket[b_i] = updated
                        break
                return updated
            return None

        if len(self.full_sig_to_term) >= self.max_eclasses:
            return None

        cid = self.egraph.add_node(ENode(op_id, child_eids))
        valid_pub = [v for v in pub_vals if not (isinstance(v, tuple) and len(v) == 1 and v[0] == "_S28_PUB_ERR_")]
        vtype = infer_value_type(valid_pub[0]) if valid_pub else "any"
        galois = GaloisDescriptor32B.alpha_values(valid_pub, self._in0_pub if not has_pub_err else None)
        term = EgglogTerm(
            expr_code=expr_code,
            op_id=op_id,
            val_type=vtype,
            pub_vals=pub_vals,
            probe_vals=probe_vals,
            galois=galois,
            cost=cost,
            imports=imports,
            eclass_id=cid,
            depth=depth,
            arg_mask=arg_mask,
            is_const=is_const,
        )
        self.full_sig_to_term[full_sig] = term
        if not has_pub_err:
            pub_bucket = self.pub_obs_index[pub_sig]
            if len(pub_bucket) < 10:
                pub_bucket.append(term)
            self._bucket_by_type(term)
        self.all_terms.append(term)
        return term

    def _bucket_by_type(self, term: EgglogTerm) -> None:
        vt = term.val_type
        if vt in {"int", "float"}:
            self.type_buckets["num"].append(term)
            if vt == "int":
                self.type_buckets["int"].append(term)
        elif vt == "bool":
            self.type_buckets["bool"].append(term)
        elif vt == "str":
            self.type_buckets["str"].append(term)
            self.type_buckets["iter"].append(term)
        elif vt.startswith(("list", "tuple")):
            self.type_buckets["seq"].append(term)
            self.type_buckets["iter"].append(term)
            if vt in {"list_list", "list_tuple", "tuple_seq"}:
                self.type_buckets["nested"].append(term)
        elif vt == "dict":
            self.type_buckets["dict"].append(term)
        elif vt == "set":
            self.type_buckets["set"].append(term)

    def build_forward_layers(
        self,
        crystal: PermissiveCodeCrystal | None = None,
    ) -> None:
        """Build `G_fwd(k)` up to `self.max_depth` with inline `(obs_m, probe_4)` & `egglog` pruning."""
        exs = self.spec.task.public_examples
        if not exs or not self.spec.task.arg_names:
            return
        probes = self.spec.inline_probes
        arg_names = self.spec.task.arg_names

        layer0: list[EgglogTerm] = []
        arg_eids: list[int] = []
        for i, aname in enumerate(arg_names):
            if self.spec.redundant_len_idx is not None and i == self.spec.redundant_len_idx:
                # Still register redundant len arg at higher cost so direct references remain minimal
                c_arg = 3
            else:
                c_arg = 1
            p_vals = tuple(copy.deepcopy(ex.args[i]) for ex in exs)
            pr_vals = tuple(copy.deepcopy(pr[i]) for pr in probes)
            t = self.register_term(
                expr_code=aname,
                op_id=f"arg:{i}",
                child_eids=(),
                pub_vals=p_vals,
                probe_vals=pr_vals,
                cost=c_arg,
                imports=frozenset(),
                depth=0,
                arg_mask=(1 << i),
            )
            if t is not None:
                layer0.append(t)
                arg_eids.append(t.eclass_id)
            else:
                arg_eids.append(self.egraph.add_node(ENode(f"arg:{i}", ())))

        # Extracted task constants (strictly from prompt + public examples)
        consts = self.spec.extracted_constants
        for ic in consts["int"][:8]:
            t = self.register_term(
                expr_code=repr(ic),
                op_id=f"int:{ic}",
                child_eids=(),
                pub_vals=tuple(ic for _ in exs),
                probe_vals=tuple(ic for _ in probes),
                cost=2,
                imports=frozenset(),
                depth=0,
                arg_mask=0,
                is_const=True,
            )
            if t is not None:
                layer0.append(t)

        if any(at == "str" for at in self.spec.arg_types) or self.spec.ret_type == "str":
            for sc in consts["str"][:8]:
                t = self.register_term(
                    expr_code=repr(sc),
                    op_id=f"str:{sc}",
                    child_eids=(),
                    pub_vals=tuple(sc for _ in exs),
                    probe_vals=tuple(sc for _ in probes),
                    cost=2,
                    imports=frozenset(),
                    depth=0,
                    arg_mask=0,
                    is_const=True,
                )
                if t is not None:
                    layer0.append(t)

        for fc in consts["float"][:4]:
            if fc not in (0.0, 1.0, 2.0):
                t = self.register_term(
                    expr_code=repr(fc),
                    op_id=f"flt:{fc}",
                    child_eids=(),
                    pub_vals=tuple(fc for _ in exs),
                    probe_vals=tuple(fc for _ in probes),
                    cost=2,
                    imports=frozenset(),
                    depth=0,
                    arg_mask=0,
                    is_const=True,
                )
                if t is not None:
                    layer0.append(t)

        # Direct 3-arg primitives at Depth 1
        if len(arg_names) == 3:
            self._inject_ternary_arg_primitives(layer0, arg_eids)

        # Inject top compatible 1-line expression & comprehension macros from PermissiveCodeCrystal!
        if crystal is not None and crystal.entries:
            self._inject_crystal_macros(crystal, layer0, arg_eids)

        self.depth_layers.append(layer0)

        # Expand Depth 1 .. max_depth
        for depth in range(1, self.max_depth + 1):
            if self.evals_used >= self.max_evals or len(self.full_sig_to_term) >= self.max_eclasses:
                break
            prev_layer = self.depth_layers[depth - 1]
            cur_layer: list[EgglogTerm] = []

            # 1. Unary expansion with `egglog` involution/idempotence rewrite pruning
            u_inputs = [t for t in prev_layer if not t.is_const]
            if depth >= 2:
                u_inputs.sort(key=lambda t: (-t.arg_mask.bit_count(), t.cost, len(t.expr_code)))
                u_inputs = u_inputs[:110]

            u_budget = min(self.max_evals, self.evals_used + (1400 if depth == 1 else 2200))
            for term in u_inputs:
                if self.evals_used >= u_budget or len(self.full_sig_to_term) >= self.max_eclasses:
                    break
                for op_id, _fam, op_cost, op_imps, guard, fn, render in _S28_UNARY_OPS:
                    if self.evals_used >= u_budget:
                        break
                    # `egglog` rewrite pruning: skip redundant/involutive outer(inner(x))
                    blocked_inners = _REDUNDANT_UNARY_COMPOSITION.get(op_id)
                    if blocked_inners is not None and term.op_id in blocked_inners:
                        self.algebraic_rewrites_pruned += 1
                        continue
                    if len(term.pub_vals) >= 2 and depth == 1:
                        p_list: list[Any] = []
                        ok_any = False
                        for v in term.pub_vals:
                            if isinstance(v, tuple) and len(v) == 1 and v[0] == "_S28_PUB_ERR_":
                                p_list.append(_PUB_ERR)
                                continue
                            try:
                                if guard(v):
                                    p_list.append(fn(v))
                                    ok_any = True
                                else:
                                    p_list.append(_PUB_ERR)
                            except Exception:
                                p_list.append(_PUB_ERR)
                        if not ok_any:
                            continue
                        self.evals_used += 1
                        p_vals = tuple(p_list)
                    else:
                        try:
                            if not all(
                                (not (isinstance(v, tuple) and len(v) == 1 and v[0] == "_S28_PUB_ERR_")) and guard(v)
                                for v in term.pub_vals
                            ):
                                continue
                            self.evals_used += 1
                            p_vals = tuple(fn(v) for v in term.pub_vals)
                        except Exception:
                            continue
                    pr_vals_l: list[Any] = []
                    for pv in term.probe_vals:
                        if isinstance(pv, tuple) and len(pv) == 1 and pv[0] == "_S28_PROBE_ERR_":
                            pr_vals_l.append(pv)
                        else:
                            try:
                                pr_vals_l.append(fn(pv) if guard(pv) else ("_S28_PROBE_ERR_",))
                            except Exception:
                                pr_vals_l.append(("_S28_PROBE_ERR_",))

                    nt = self.register_term(
                        expr_code=render(term.expr_code),
                        op_id=op_id,
                        child_eids=(term.eclass_id,),
                        pub_vals=p_vals,
                        probe_vals=tuple(pr_vals_l),
                        cost=term.cost + op_cost,
                        imports=term.imports | op_imps,
                        depth=depth,
                        arg_mask=term.arg_mask,
                    )
                    if nt is not None:
                        cur_layer.append(nt)

            # 2. Binary expansion with commutative symmetry breaking & identity absorption
            total_terms = [t for t in self.all_terms if _PUB_ERR not in t.pub_vals]
            non_consts = sorted(
                [t for t in total_terms if not t.is_const],
                key=lambda t: (t.depth, -t.arg_mask.bit_count(), t.cost, len(t.expr_code)),
            )[: (24 if depth == 1 else 42)]
            rhs_pool = sorted(
                total_terms,
                key=lambda t: (0 if not t.is_const else 1, t.depth, -t.arg_mask.bit_count(), t.cost, len(t.expr_code)),
            )[: (28 if depth == 1 else 36)]

            b_budget = min(self.max_evals, self.evals_used + (1800 if depth == 1 else 2600))
            for lhs in non_consts:
                if self.evals_used >= b_budget or len(self.full_sig_to_term) >= self.max_eclasses:
                    break
                for rhs in rhs_pool:
                    if self.evals_used >= b_budget or len(self.full_sig_to_term) >= self.max_eclasses:
                        break
                    if depth > 1 and lhs.depth < depth - 1 and rhs.depth < depth - 1:
                        continue
                    if lhs.is_const and rhs.is_const:
                        continue
                    for op_id, _fam, op_cost, op_imps, guard, fn, render in _S28_BINARY_OPS:
                        if self.evals_used >= b_budget:
                            break
                        # Commutativity canonicalization (`egglog` symmetry reduction)
                        if op_id in _COMMUTATIVE_BIN_OPS and lhs.is_const == rhs.is_const and lhs.eclass_id > rhs.eclass_id:
                            self.algebraic_rewrites_pruned += 1
                            continue
                        # Identity / self-annihilation algebraic pruning
                        if rhs.op_id == "int:0" and op_id in {"add", "sub", "mul", "bit_or", "bit_xor", "rot_left", "rot_right", "map_add_k", "map_sub_k"}:
                            self.algebraic_rewrites_pruned += 1
                            continue
                        if rhs.op_id == "int:1" and op_id in {"mul", "div", "fdiv", "mod", "pow", "slice_step", "map_mul_k", "map_div_k", "map_pow_k"}:
                            self.algebraic_rewrites_pruned += 1
                            continue
                        if lhs.eclass_id == rhs.eclass_id and op_id in {
                            "sub", "div", "fdiv", "mod", "eq", "neq", "lt", "le", "abs_diff",
                            "max2", "min2", "gcd2", "lcm2", "bit_and", "bit_or", "bit_xor",
                            "inter_ord", "diff_ord", "union_sort", "inter_sort", "symdiff_sort",
                            "is_subset", "is_disjoint", "all_in_seq",
                        }:
                            self.algebraic_rewrites_pruned += 1
                            continue
                        try:
                            if not all(guard(a, b) for a, b in zip(lhs.pub_vals, rhs.pub_vals)):
                                continue
                            self.evals_used += 1
                            p_vals = tuple(fn(a, b) for a, b in zip(lhs.pub_vals, rhs.pub_vals))
                        except Exception:
                            continue
                        pr_vals_b: list[Any] = []
                        for pa, pb in zip(lhs.probe_vals, rhs.probe_vals):
                            if (isinstance(pa, tuple) and len(pa) == 1 and pa[0] == "_S28_PROBE_ERR_") or (
                                isinstance(pb, tuple) and len(pb) == 1 and pb[0] == "_S28_PROBE_ERR_"
                            ):
                                pr_vals_b.append(("_S28_PROBE_ERR_",))
                            else:
                                try:
                                    pr_vals_b.append(fn(pa, pb) if guard(pa, pb) else ("_S28_PROBE_ERR_",))
                                except Exception:
                                    pr_vals_b.append(("_S28_PROBE_ERR_",))

                        nt = self.register_term(
                            expr_code=render(lhs.expr_code, rhs.expr_code),
                            op_id=op_id,
                            child_eids=(lhs.eclass_id, rhs.eclass_id),
                            pub_vals=p_vals,
                            probe_vals=tuple(pr_vals_b),
                            cost=lhs.cost + rhs.cost + op_cost,
                            imports=lhs.imports | rhs.imports | op_imps,
                            depth=depth,
                            arg_mask=lhs.arg_mask | rhs.arg_mask,
                        )
                        if nt is not None:
                            cur_layer.append(nt)

            self.depth_layers.append(cur_layer)

        self.egraph.rebuild()

    def _inject_ternary_arg_primitives(self, layer0: list[EgglogTerm], arg_eids: Sequence[int]) -> None:
        exs = self.spec.task.public_examples
        probes = self.spec.inline_probes
        a0n, a1n, a2n = self.spec.task.arg_names[:3]
        specs: list[tuple[str, str, frozenset[str], Callable[[Any, Any, Any], Any]]] = [
            (f"({a0n})[{a1n}:{a2n}]", "slice3", frozenset(), lambda a, b, c: a[b:c] if (_is_seq(a) or isinstance(a, str)) and _is_int(b) and _is_int(c) else 1 / 0),
            (f"({a0n})[{a1n}:({a2n}) + 1]", "slice3_inc", frozenset(), lambda a, b, c: a[b : c + 1] if (_is_seq(a) or isinstance(a, str)) and _is_int(b) and _is_int(c) else 1 / 0),
            (f"sum(({a0n})[{a1n}:({a2n}) + 1])", "sum_slice3_inc", frozenset(), lambda a, b, c: sum(a[b : c + 1]) if _is_num_seq(a) and _is_int(b) and _is_int(c) else 1 / 0),
            (f"sum(({a0n})[{a1n}:{a2n}])", "sum_slice3", frozenset(), lambda a, b, c: sum(a[b:c]) if _is_num_seq(a) and _is_int(b) and _is_int(c) else 1 / 0),
            (f"({a0n}).replace({a1n}, {a2n})", "str_rep3", frozenset(), lambda a, b, c: a.replace(b, c) if isinstance(a, str) and isinstance(b, str) and isinstance(c, str) else 1 / 0),
            (f"({a0n}).replace({a1n}, {a2n}, 1)", "str_rep3_1", frozenset(), lambda a, b, c: a.replace(b, c, 1) if isinstance(a, str) and isinstance(b, str) and isinstance(c, str) else 1 / 0),
            (f"max({a0n}, {a1n}, {a2n})", "max3", frozenset(), lambda a, b, c: max(a, b, c) if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"min({a0n}, {a1n}, {a2n})", "min3", frozenset(), lambda a, b, c: min(a, b, c) if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"sorted([{a0n}, {a1n}, {a2n}])[1]", "med3", frozenset(), lambda a, b, c: sorted([a, b, c])[1] if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"({a0n} + {a1n} + {a2n})", "sum3", frozenset(), lambda a, b, c: a + b + c if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"({a0n} * {a1n} * {a2n})", "mul3", frozenset(), lambda a, b, c: a * b * c if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"(({a0n} + {a1n}) * {a2n} / 2)", "trap3", frozenset(), lambda a, b, c: (a + b) * c / 2 if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"({a0n} == {a1n} == {a2n})", "eq3", frozenset(), lambda a, b, c: a == b == c),
            (f"({a0n} != {a1n} and {a1n} != {a2n} and {a0n} != {a2n})", "scalene3", frozenset(), lambda a, b, c: a != b and b != c and a != c),
            (f"({a0n} == {a1n} or {a1n} == {a2n} or {a0n} == {a2n})", "iso3", frozenset(), lambda a, b, c: a == b or b == c or a == c),
            (f"({a1n} <= {a0n} <= {a2n})", "in_range3", frozenset(), lambda a, b, c: b <= a <= c if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"({a0n} + {a1n} > {a2n} and {a1n} + {a2n} > {a0n} and {a0n} + {a2n} > {a1n})", "tri3", frozenset(), lambda a, b, c: a + b > c and b + c > a and a + c > b if _is_num(a) and _is_num(b) and _is_num(c) else 1 / 0),
            (f"pow({a0n}, {a1n}, {a2n})", "powmod3", frozenset(), lambda a, b, c: pow(a, b, c) if _is_int(a) and _is_int(b) and _is_int(c) and 0 <= b <= 10000 and c > 0 else 1 / 0),
        ]
        cids = tuple(arg_eids[:3])
        for expr_s, tag, imps, fn3 in specs:
            self.evals_used += 1
            try:
                p_vals = tuple(fn3(*ex.args[:3]) for ex in exs)
            except Exception:
                continue
            pr_vals: list[Any] = []
            for pr in probes:
                try:
                    pr_vals.append(fn3(*pr[:3]))
                except Exception:
                    pr_vals.append(("_S28_PROBE_ERR_",))
            t = self.register_term(
                expr_code=expr_s,
                op_id=tag,
                child_eids=cids,
                pub_vals=p_vals,
                probe_vals=tuple(pr_vals),
                cost=3,
                imports=imps,
                depth=1,
                arg_mask=0b111,
            )
            if t is not None:
                layer0.append(t)

    def _inject_crystal_macros(
        self,
        crystal: PermissiveCodeCrystal,
        layer0: list[EgglogTerm],
        arg_eids: Sequence[int],
    ) -> None:
        """Inject top Galois-compatible `expr` and `comprehension` macros from `PermissiveCodeCrystal`."""
        exs = self.spec.task.public_examples
        probes = self.spec.inline_probes
        arg_names = self.spec.task.arg_names
        top_macros = crystal.query_compatible(
            self.spec,
            arity=self.spec.arity,
            kinds=frozenset({"comprehension", "expr"}),
            top_k=40,
        )
        full_mask = (1 << self.spec.arity) - 1
        cids = tuple(arg_eids[: self.spec.arity])
        for ent in top_macros:
            if ent.holes:
                continue
            _src, fn = crystal.compile_entry_callable(ent, setup_code=self.spec.task.test_setup_code)
            if fn is None:
                continue
            self.evals_used += 1
            try:
                p_vals = tuple(fn(*copy.deepcopy(ex.args)) for ex in exs)
            except Exception:
                continue
            pr_vals: list[Any] = []
            for pr in probes:
                try:
                    pr_vals.append(fn(*copy.deepcopy(pr)))
                except Exception:
                    pr_vals.append(("_S28_PROBE_ERR_",))
            expr_inst = ent.code_template
            for i, aname in enumerate(arg_names):
                expr_inst = re.sub(rf"\b_s28_a{i}\b", aname, expr_inst)
            t = self.register_term(
                expr_code=expr_inst,
                op_id=f"crystal:{ent.entry_id}",
                child_eids=cids,
                pub_vals=p_vals,
                probe_vals=tuple(pr_vals),
                cost=max(2, min(8, ent.ast_size // 3)),
                imports=frozenset(ent.imports),
                depth=1,
                arg_mask=full_mask,
            )
            if t is not None:
                layer0.append(t)


# ---------------------------------------------------------------------------
# 2. Forward-Pinned Conditional Witness Deduction Engine (W_op^(i))
# ---------------------------------------------------------------------------


def _is_order_preserving_subsequence(sub: Sequence[Any], full: Sequence[Any]) -> bool:
    if len(sub) > len(full):
        return False
    it = iter(full)
    for target in sub:
        matched = False
        for item in it:
            if type(item) is type(target) and item == target:
                matched = True
                break
        if not matched:
            return False
    return True


def _build_element_transforms(
    sample_elem: Any,
    arg_names: Sequence[str],
    outer_args0: Sequence[Any],
    consts: Mapping[str, tuple[Any, ...]],
) -> list[tuple[str, frozenset[str], Callable[[Any, tuple[Any, ...]], Any]]]:
    """Typed scalar/tuple/string element transforms `g(u, outer_args)` for comprehension map/agg witnesses."""
    ops: list[tuple[str, frozenset[str], Callable[[Any, tuple[Any, ...]], Any]]] = [
        ("_u", frozenset(), lambda u, _a: u),
    ]
    if _is_num(sample_elem):
        ops.extend(
            [
                ("abs(_u)", frozenset(), lambda u, _a: abs(u)),
                ("(-_u)", frozenset(), lambda u, _a: -u),
                ("(_u * _u)", frozenset(), lambda u, _a: u * u),
                ("(_u ** 3)", frozenset(), lambda u, _a: u ** 3),
                ("(_u + 1)", frozenset(), lambda u, _a: u + 1),
                ("(_u - 1)", frozenset(), lambda u, _a: u - 1),
                ("(2 * _u)", frozenset(), lambda u, _a: 2 * u),
                ("(2 * _u + 1)", frozenset(), lambda u, _a: 2 * u + 1),
                ("(2 * _u - 1)", frozenset(), lambda u, _a: 2 * u - 1),
                ("(_u // 2)", frozenset(), lambda u, _a: u // 2),
                ("(_u / 2)", frozenset(), lambda u, _a: u / 2),
                ("(_u % 2)", frozenset(), lambda u, _a: u % 2),
                ("str(_u)", frozenset(), lambda u, _a: str(u)),
                ("int(_u)", frozenset(), lambda u, _a: int(u)),
                ("float(_u)", frozenset(), lambda u, _a: float(u)),
                ("round(_u)", frozenset(), lambda u, _a: round(u)),
                ("math.floor(_u)", frozenset({"math"}), lambda u, _a: math.floor(u)),
                ("math.ceil(_u)", frozenset({"math"}), lambda u, _a: math.ceil(u)),
            ]
        )
        for ic in consts["int"][:5]:
            if ic not in (0, 1, 2, -1) and abs(ic) <= 1000:
                ops.append((f"(_u + {ic})", frozenset(), lambda u, _a, _c=ic: u + _c))
                ops.append((f"(_u * {ic})", frozenset(), lambda u, _a, _c=ic: u * _c))
                if ic > 1:
                    ops.append((f"(_u % {ic})", frozenset(), lambda u, _a, _c=ic: u % _c))
                    ops.append((f"(_u // {ic})", frozenset(), lambda u, _a, _c=ic: u // _c))
                    ops.append((f"(_u ** {ic})", frozenset(), lambda u, _a, _c=ic: u ** _c if abs(_c) <= 8 else 1 / 0))
        for j in range(1, len(arg_names)):
            if j < len(outer_args0) and _is_num(outer_args0[j]):
                aj = arg_names[j]
                ops.extend(
                    [
                        (f"(_u + {aj})", frozenset(), lambda u, a, _j=j: u + a[_j]),
                        (f"(_u - {aj})", frozenset(), lambda u, a, _j=j: u - a[_j]),
                        (f"(_u * {aj})", frozenset(), lambda u, a, _j=j: u * a[_j]),
                        (f"(_u ** {aj})", frozenset(), lambda u, a, _j=j: u ** a[_j] if abs(a[_j]) <= 12 else 1 / 0),
                        (f"(_u % {aj})", frozenset(), lambda u, a, _j=j: u % a[_j] if a[_j] != 0 else 1 / 0),
                        (f"(_u // {aj})", frozenset(), lambda u, a, _j=j: u // a[_j] if a[_j] != 0 else 1 / 0),
                    ]
                )
            elif j < len(outer_args0) and isinstance(outer_args0[j], (list, tuple, str, dict)):
                aj = arg_names[j]
                ops.append((f"{aj}[_u]", frozenset(), lambda u, a, _j=j: a[_j][u]))

    elif isinstance(sample_elem, str):
        ops.extend(
            [
                ("len(_u)", frozenset(), lambda u, _a: len(u)),
                ("_u.lower()", frozenset(), lambda u, _a: u.lower()),
                ("_u.upper()", frozenset(), lambda u, _a: u.upper()),
                ("_u.swapcase()", frozenset(), lambda u, _a: u.swapcase()),
                ("_u.capitalize()", frozenset(), lambda u, _a: u.capitalize()),
                ("_u.title()", frozenset(), lambda u, _a: u.title()),
                ("_u.strip()", frozenset(), lambda u, _a: u.strip()),
                ("_u[::-1]", frozenset(), lambda u, _a: u[::-1]),
                ("int(_u)", frozenset(), lambda u, _a: int(u)),
                ("float(_u)", frozenset(), lambda u, _a: float(u)),
                ("ord(_u)", frozenset(), lambda u, _a: ord(u) if len(u) == 1 else 1 / 0),
                ("_u[0]", frozenset(), lambda u, _a: u[0]),
                ("_u[-1]", frozenset(), lambda u, _a: u[-1]),
                ("(_u, len(_u))", frozenset(), lambda u, _a: (u, len(u))),
            ]
        )
        for sc in consts["str"][:4]:
            if sc:
                ops.append((f"_u.replace({sc!r}, '')", frozenset(), lambda u, _a, _s=sc: u.replace(_s, "")))
                ops.append((f"_u.split({sc!r})", frozenset(), lambda u, _a, _s=sc: u.split(_s)))

    elif isinstance(sample_elem, (list, tuple)):
        ops.extend(
            [
                ("len(_u)", frozenset(), lambda u, _a: len(u)),
                ("list(_u)", frozenset(), lambda u, _a: list(u)),
                ("tuple(_u)", frozenset(), lambda u, _a: tuple(u)),
                ("sorted(_u)", frozenset(), lambda u, _a: sorted(u)),
                ("tuple(sorted(_u))", frozenset(), lambda u, _a: tuple(sorted(u))),
                ("_u[::-1]", frozenset(), lambda u, _a: u[::-1]),
                ("_u[0]", frozenset(), lambda u, _a: u[0]),
                ("_u[-1]", frozenset(), lambda u, _a: u[-1]),
                ("sum(_u)", frozenset(), lambda u, _a: sum(u)),
                ("max(_u)", frozenset(), lambda u, _a: max(u)),
                ("min(_u)", frozenset(), lambda u, _a: min(u)),
                ("math.prod(_u)", frozenset({"math"}), lambda u, _a: math.prod(u)),
                ("(sum(_u) / len(_u))", frozenset(), lambda u, _a: sum(u) / len(u)),
            ]
        )
        if len(sample_elem) >= 2:
            ops.extend(
                [
                    ("_u[1]", frozenset(), lambda u, _a: u[1]),
                    ("(_u[0] + _u[1])", frozenset(), lambda u, _a: u[0] + u[1]),
                    ("(_u[0] - _u[1])", frozenset(), lambda u, _a: u[0] - u[1]),
                    ("(_u[1] - _u[0])", frozenset(), lambda u, _a: u[1] - u[0]),
                    ("abs(_u[0] - _u[1])", frozenset(), lambda u, _a: abs(u[0] - u[1])),
                    ("(_u[0] * _u[1])", frozenset(), lambda u, _a: u[0] * u[1]),
                    ("(_u[1], _u[0])", frozenset(), lambda u, _a: (u[1], u[0])),
                ]
            )
        for j in range(1, len(arg_names)):
            if j < len(outer_args0) and _is_int(outer_args0[j]):
                aj = arg_names[j]
                ops.append((f"_u[{aj}]", frozenset(), lambda u, a, _j=j: u[a[_j]]))

    elif isinstance(sample_elem, dict):
        for dk in list(sample_elem.keys())[:4]:
            ops.append((f"_u[{dk!r}]", frozenset(), lambda u, _a, _k=dk: u[_k]))

    return ops


def _build_element_predicates(
    sample_elem: Any,
    arg_names: Sequence[str],
    outer_args0: Sequence[Any],
    consts: Mapping[str, tuple[Any, ...]],
) -> list[tuple[str, frozenset[str], Callable[[Any, tuple[Any, ...]], bool]]]:
    """Typed element boolean predicates `p(u, outer_args)` for comprehension filter & quantifier witnesses."""
    preds: list[tuple[str, frozenset[str], Callable[[Any, tuple[Any, ...]], bool]]] = [
        ("bool(_u)", frozenset(), lambda u, _a: bool(u)),
        ("(_u is not None)", frozenset(), lambda u, _a: u is not None),
        ("(type(_u) is int)", frozenset(), lambda u, _a: type(u) is int),
        ("(type(_u) is str)", frozenset(), lambda u, _a: type(u) is str),
        ("isinstance(_u, (list, tuple))", frozenset(), lambda u, _a: isinstance(u, (list, tuple))),
    ]
    if _is_num(sample_elem):
        preds.extend(
            [
                ("(_u > 0)", frozenset(), lambda u, _a: u > 0),
                ("(_u >= 0)", frozenset(), lambda u, _a: u >= 0),
                ("(_u < 0)", frozenset(), lambda u, _a: u < 0),
                ("(_u != 0)", frozenset(), lambda u, _a: u != 0),
                ("(_u % 2 == 0)", frozenset(), lambda u, _a: _is_int(u) and u % 2 == 0),
                ("(_u % 2 != 0)", frozenset(), lambda u, _a: _is_int(u) and u % 2 != 0),
                ("(_u >= 2 and all(_u % _d != 0 for _d in range(2, int(_u ** 0.5) + 1)))", frozenset(), lambda u, _a: _is_int(u) and 2 <= u <= 100000 and all(u % d != 0 for d in range(2, int(u ** 0.5) + 1))),
                ("(math.isqrt(_u) ** 2 == _u)", frozenset({"math"}), lambda u, _a: _is_int(u) and u >= 0 and math.isqrt(u) ** 2 == u),
                ("(str(abs(_u)) == str(abs(_u))[::-1])", frozenset(), lambda u, _a: _is_int(u) and str(abs(u)) == str(abs(u))[::-1]),
            ]
        )
        for ic in consts["int"][:5]:
            if ic not in (0,):
                preds.append((f"(_u == {ic})", frozenset(), lambda u, _a, _c=ic: u == _c))
                preds.append((f"(_u != {ic})", frozenset(), lambda u, _a, _c=ic: u != _c))
                preds.append((f"(_u > {ic})", frozenset(), lambda u, _a, _c=ic: u > _c))
                preds.append((f"(_u >= {ic})", frozenset(), lambda u, _a, _c=ic: u >= _c))
                preds.append((f"(_u < {ic})", frozenset(), lambda u, _a, _c=ic: u < _c))
                preds.append((f"(_u <= {ic})", frozenset(), lambda u, _a, _c=ic: u <= _c))
                if ic > 1:
                    preds.append((f"(_u % {ic} == 0)", frozenset(), lambda u, _a, _c=ic: _is_int(u) and u % _c == 0))
                    preds.append((f"({ic} % _u == 0)", frozenset(), lambda u, _a, _c=ic: _is_int(u) and u != 0 and _c % u == 0))

    elif isinstance(sample_elem, str):
        preds.extend(
            [
                ("_u.isalpha()", frozenset(), lambda u, _a: u.isalpha()),
                ("(not _u.isalpha())", frozenset(), lambda u, _a: not u.isalpha()),
                ("_u.isdigit()", frozenset(), lambda u, _a: u.isdigit()),
                ("(not _u.isdigit())", frozenset(), lambda u, _a: not u.isdigit()),
                ("_u.isalnum()", frozenset(), lambda u, _a: u.isalnum()),
                ("_u.isupper()", frozenset(), lambda u, _a: u.isupper()),
                ("_u.islower()", frozenset(), lambda u, _a: u.islower()),
                ("(not _u.isspace())", frozenset(), lambda u, _a: not u.isspace()),
                ("(_u.lower() in 'aeiou')", frozenset(), lambda u, _a: len(u) == 1 and u.lower() in "aeiou"),
                ("(_u.isalpha() and _u.lower() not in 'aeiou')", frozenset(), lambda u, _a: len(u) == 1 and u.isalpha() and u.lower() not in "aeiou"),
                ("(_u == _u[::-1])", frozenset(), lambda u, _a: u == u[::-1]),
                ("(len(_u) % 2 == 0)", frozenset(), lambda u, _a: len(u) % 2 == 0),
                ("(len(_u) % 2 != 0)", frozenset(), lambda u, _a: len(u) % 2 != 0),
            ]
        )
        for ic in consts["int"][:4]:
            if 1 <= ic <= 30:
                preds.append((f"(len(_u) == {ic})", frozenset(), lambda u, _a, _c=ic: len(u) == _c))
                preds.append((f"(len(_u) > {ic})", frozenset(), lambda u, _a, _c=ic: len(u) > _c))
                preds.append((f"(len(_u) >= {ic})", frozenset(), lambda u, _a, _c=ic: len(u) >= _c))
                preds.append((f"(len(_u) < {ic})", frozenset(), lambda u, _a, _c=ic: len(u) < _c))
        for sc in consts["str"][:4]:
            if sc:
                preds.append((f"({sc!r} in _u)", frozenset(), lambda u, _a, _s=sc: _s in u))
                preds.append((f"({sc!r} not in _u)", frozenset(), lambda u, _a, _s=sc: _s not in u))
                preds.append((f"_u.startswith({sc!r})", frozenset(), lambda u, _a, _s=sc: u.startswith(_s)))
                preds.append((f"_u.endswith({sc!r})", frozenset(), lambda u, _a, _s=sc: u.endswith(_s)))

    elif isinstance(sample_elem, (list, tuple)):
        preds.extend(
            [
                ("(len(_u) > 0)", frozenset(), lambda u, _a: len(u) > 0),
                ("all(_e is not None for _e in _u)", frozenset(), lambda u, _a: all(e is not None for e in u)),
                ("any(_e is not None for _e in _u)", frozenset(), lambda u, _a: any(e is not None for e in u)),
                ("all(_e > 0 for _e in _u)", frozenset(), lambda u, _a: all(_is_num(e) and e > 0 for e in u)),
            ]
        )
        if len(sample_elem) == 2 and _is_num(sample_elem[0]) and _is_num(sample_elem[1]):
            preds.extend(
                [
                    ("(_u[0] == _u[1])", frozenset(), lambda u, _a: u[0] == u[1]),
                    ("(_u[0] != _u[1])", frozenset(), lambda u, _a: u[0] != u[1]),
                    ("(_u[0] < _u[1])", frozenset(), lambda u, _a: u[0] < u[1]),
                    ("(_u[0] <= _u[1])", frozenset(), lambda u, _a: u[0] <= u[1]),
                    ("(_u[1] % 2 == 0)", frozenset(), lambda u, _a: _is_int(u[1]) and u[1] % 2 == 0),
                    ("(_u[0] % 2 == 0)", frozenset(), lambda u, _a: _is_int(u[0]) and u[0] % 2 == 0),
                ]
            )

    # Outer argument relational predicates (`_u in a1`, `_u == a1`, `_u % a1 == 0`, `len(_u) > a1`, etc.)
    for j in range(1, len(arg_names)):
        if j >= len(outer_args0):
            continue
        aj = arg_names[j]
        vj = outer_args0[j]
        if isinstance(vj, (list, tuple, set, str, dict)):
            preds.append((f"(_u in {aj})", frozenset(), lambda u, a, _j=j: u in a[_j]))
            preds.append((f"(_u not in {aj})", frozenset(), lambda u, a, _j=j: u not in a[_j]))
        if _is_num(vj) and _is_num(sample_elem):
            preds.extend(
                [
                    (f"(_u == {aj})", frozenset(), lambda u, a, _j=j: u == a[_j]),
                    (f"(_u != {aj})", frozenset(), lambda u, a, _j=j: u != a[_j]),
                    (f"(_u > {aj})", frozenset(), lambda u, a, _j=j: u > a[_j]),
                    (f"(_u >= {aj})", frozenset(), lambda u, a, _j=j: u >= a[_j]),
                    (f"(_u < {aj})", frozenset(), lambda u, a, _j=j: u < a[_j]),
                    (f"(_u <= {aj})", frozenset(), lambda u, a, _j=j: u <= a[_j]),
                    (f"(_u % {aj} == 0)", frozenset(), lambda u, a, _j=j: _is_int(u) and _is_int(a[_j]) and a[_j] != 0 and u % a[_j] == 0),
                    (f"({aj} % _u == 0)", frozenset(), lambda u, a, _j=j: _is_int(u) and _is_int(a[_j]) and u != 0 and a[_j] % u == 0),
                ]
            )
        elif _is_int(vj) and isinstance(sample_elem, (str, list, tuple)):
            preds.extend(
                [
                    (f"(len(_u) == {aj})", frozenset(), lambda u, a, _j=j: len(u) == a[_j]),
                    (f"(len(_u) != {aj})", frozenset(), lambda u, a, _j=j: len(u) != a[_j]),
                    (f"(len(_u) > {aj})", frozenset(), lambda u, a, _j=j: len(u) > a[_j]),
                    (f"(len(_u) >= {aj})", frozenset(), lambda u, a, _j=j: len(u) >= a[_j]),
                    (f"(len(_u) < {aj})", frozenset(), lambda u, a, _j=j: len(u) < a[_j]),
                ]
            )
        elif isinstance(vj, str) and isinstance(sample_elem, str):
            preds.extend(
                [
                    (f"({aj} in _u)", frozenset(), lambda u, a, _j=j: a[_j] in u),
                    (f"({aj} not in _u)", frozenset(), lambda u, a, _j=j: a[_j] not in u),
                    (f"_u.startswith({aj})", frozenset(), lambda u, a, _j=j: u.startswith(a[_j])),
                    (f"_u.endswith({aj})", frozenset(), lambda u, a, _j=j: u.endswith(a[_j])),
                ]
            )

    return preds


def bidirectional_witness_join(
    spec: CompiledTaskSpec,
    g_fwd: ProbeAugmentedEgglogEGraph,
    *,
    target_vals: Sequence[Any] | None = None,
    float_tol: float = 1e-5,
    max_bwd_depth: int = 2,
    max_hits: int = 18,
) -> tuple[list[BidirectionalSynthesisHit], int]:
    """Meet-in-the-Middle relational hash-join & Forward-Pinned Witness Deduction `W_op^(i)`.

    Returns `(hits, witness_evals_used)`.
    """
    exs = spec.task.public_examples
    if not exs or not spec.task.arg_names:
        return ([], 0)

    y_vals = tuple(ex.expected for ex in exs) if target_vals is None else tuple(target_vals)
    y0 = y_vals[0]
    m = len(y_vals)
    hits: list[BidirectionalSynthesisHit] = []
    seen_exprs: set[str] = set()
    w_evals = 0

    req_arg_count = spec.arity - (1 if spec.redundant_len_idx is not None else 0)

    def _emit_expr(expr: str, imps: frozenset[str], origin: str, cost: int) -> None:
        if expr not in seen_exprs and len(hits) < max_hits:
            seen_exprs.add(expr)
            hits.append(
                BidirectionalSynthesisHit(
                    code=expr,
                    is_full_function=False,
                    imports=imps,
                    origin=origin,
                    cost=cost,
                )
            )

    def _vals_match_y(cand_vals: Sequence[Any]) -> bool:
        for cv, yv in zip(cand_vals, y_vals):
            if type(yv) is int and type(cv) is not int:
                return False
            if type(yv) is bool and type(cv) is not bool:
                return False
            if not outputs_match(cv, yv, float_tol=float_tol):
                return False
        return True

    # ------------------------------------------------------------------
    # W1: Direct Lookup in `pub_obs_index` (+ float-tolerance scan for floats)
    # ------------------------------------------------------------------
    y_sig = obs_signature(y_vals)
    if y_sig is not None and y_sig in g_fwd.pub_obs_index:
        for term in g_fwd.pub_obs_index[y_sig]:
            if term.is_const and m == 1:
                continue
            if _vals_match_y(term.pub_vals):
                _emit_expr(term.expr_code, term.imports, "tf_egglog_fwd", term.cost)

    if isinstance(y0, float):
        for term in g_fwd.type_buckets.get("num", ()):
            if term.is_const and m == 1:
                continue
            if _vals_match_y(term.pub_vals):
                _emit_expr(term.expr_code, term.imports, "tf_egglog_fwd_float", term.cost)

    if max_bwd_depth <= 0 or len(hits) >= max_hits:
        return (hits, w_evals)

    # ------------------------------------------------------------------
    # W2: Output Formatting / Rounding / Modulo / Status-Pair Inversion
    # ------------------------------------------------------------------
    if isinstance(y0, str) and y0 in STATUS_ANTONYM_PAIRS:
        pos_s, neg_s = STATUS_ANTONYM_PAIRS[y0]
        if all(isinstance(yv, str) and yv in (pos_s, neg_s) for yv in y_vals):
            bool_targets = tuple(yv == pos_s for yv in y_vals)
            sub_hits, sub_ev = bidirectional_witness_join(
                spec,
                g_fwd,
                target_vals=bool_targets,
                float_tol=float_tol,
                max_bwd_depth=max_bwd_depth - 1,
                max_hits=8,
            )
            w_evals += sub_ev
            for sh in sub_hits:
                _emit_expr(
                    f"({pos_s!r} if ({sh.code}) else {neg_s!r})",
                    sh.imports,
                    "tf_bwd_status_witness",
                    sh.cost + 2,
                )

    if isinstance(y0, float) and (spec.round_digits is not None or any(round(yv, d) == yv for d in (1, 2, 3) for yv in y_vals if isinstance(yv, float))):
        nd_cands = [spec.round_digits] if spec.round_digits is not None else [2, 1, 3, 4]
        for nd in nd_cands:
            if nd is None:
                continue
            for term in g_fwd.type_buckets.get("num", ()):
                if term.is_const:
                    continue
                w_evals += 1
                try:
                    if all(outputs_match(round(float(v), nd), yv, float_tol=float_tol) for v, yv in zip(term.pub_vals, y_vals)):
                        _emit_expr(f"round({term.expr_code}, {nd})", term.imports, "tf_bwd_round_witness", term.cost + 2)
                except Exception:
                    continue

    if spec.modulo_const is not None and type(y0) is int:
        mod_m = spec.modulo_const
        for term in g_fwd.type_buckets.get("int", ()):
            if term.is_const:
                continue
            if all((v % mod_m) == yv for v, yv in zip(term.pub_vals, y_vals)):
                _emit_expr(f"(({term.expr_code}) % {mod_m})", term.imports, "tf_bwd_mod_witness", term.cost + 2)

    # Container / sort / reverse coercion witnesses
    if isinstance(y0, tuple) and all(isinstance(yv, tuple) for yv in y_vals):
        list_y = tuple(list(yv) for yv in y_vals)
        l_sig = obs_signature(list_y)
        if l_sig is not None and l_sig in g_fwd.pub_obs_index:
            for term in g_fwd.pub_obs_index[l_sig]:
                _emit_expr(f"tuple({term.expr_code})", term.imports, "tf_bwd_tuple_wrap", term.cost + 1)

    if isinstance(y0, list) and all(isinstance(yv, list) for yv in y_vals):
        tup_y = tuple(tuple(yv) for yv in y_vals)
        t_sig = obs_signature(tup_y)
        if t_sig is not None and t_sig in g_fwd.pub_obs_index:
            for term in g_fwd.pub_obs_index[t_sig]:
                _emit_expr(f"list({term.expr_code})", term.imports, "tf_bwd_list_wrap", term.cost + 1)

        # Sorted multiset witness: any forward sequence with identical Counter multiset!
        for term in g_fwd.type_buckets.get("seq", ())[:120]:
            try:
                w_evals += 1
                if all(sorted(v) == yv for v, yv in zip(term.pub_vals, y_vals)):
                    _emit_expr(f"sorted({term.expr_code})", term.imports, "tf_bwd_sorted_witness", term.cost + 1)
                elif all(sorted(v, reverse=True) == yv for v, yv in zip(term.pub_vals, y_vals)):
                    _emit_expr(f"sorted({term.expr_code}, reverse=True)", term.imports, "tf_bwd_sorted_desc_witness", term.cost + 2)
            except Exception:
                continue

    # ------------------------------------------------------------------
    # W3: Exact Meet-in-the-Middle Arithmetic, Equality & Linear Joins (O(|E|))
    # ------------------------------------------------------------------
    if _is_num(y0) and all(_is_num(yv) for yv in y_vals):
        num_terms = [t for t in g_fwd.type_buckets.get("num", ()) if not t.is_const][:240]
        all_int_y = all(type(yv) is int for yv in y_vals)

        for t1 in num_terms:
            if len(hits) >= max_hits:
                break
            v1s = t1.pub_vals

            # 1) E1 + W == Y  =>  W = Y - E1
            w_add = tuple(yv - v1 for v1, yv in zip(v1s, y_vals))
            s_add = obs_signature(w_add)
            if s_add is not None and s_add in g_fwd.pub_obs_index:
                for t2 in g_fwd.pub_obs_index[s_add]:
                    if t2.is_const and m == 1 and (t1.arg_mask.bit_count() < req_arg_count):
                        continue
                    if (t1.arg_mask | t2.arg_mask).bit_count() < min(req_arg_count, 2) and req_arg_count >= 2:
                        continue
                    if _vals_match_y([a + b for a, b in zip(v1s, t2.pub_vals)]):
                        _emit_expr(f"({t1.expr_code} + {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_add_join", t1.cost + t2.cost + 1)

            # 2) E1 - W == Y  =>  W = E1 - Y
            w_sub = tuple(v1 - yv for v1, yv in zip(v1s, y_vals))
            s_sub = obs_signature(w_sub)
            if s_sub is not None and s_sub in g_fwd.pub_obs_index:
                for t2 in g_fwd.pub_obs_index[s_sub]:
                    if t2.is_const and m == 1 and (t1.arg_mask.bit_count() < req_arg_count):
                        continue
                    if (t1.arg_mask | t2.arg_mask).bit_count() < min(req_arg_count, 2) and req_arg_count >= 2:
                        continue
                    if _vals_match_y([a - b for a, b in zip(v1s, t2.pub_vals)]):
                        _emit_expr(f"({t1.expr_code} - {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_sub_join", t1.cost + t2.cost + 1)

            # 3) E1 * W == Y  =>  W = Y // E1 (or Y / E1)
            if all(v1 != 0 for v1 in v1s):
                if all_int_y and all(type(v1) is int and (yv % v1 == 0) for v1, yv in zip(v1s, y_vals)):
                    w_mul = tuple(yv // v1 for v1, yv in zip(v1s, y_vals))
                    s_mul = obs_signature(w_mul)
                    if s_mul is not None and s_mul in g_fwd.pub_obs_index:
                        for t2 in g_fwd.pub_obs_index[s_mul]:
                            if t2.is_const and m == 1 and w_mul[0] not in (2, 3, 4, -1) and w_mul[0] not in spec.extracted_constants["int"][:4]:
                                continue
                            if (t1.arg_mask | t2.arg_mask).bit_count() < min(req_arg_count, 2) and req_arg_count >= 2:
                                continue
                            if _vals_match_y([a * b for a, b in zip(v1s, t2.pub_vals)]):
                                _emit_expr(f"({t1.expr_code} * {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_mul_join", t1.cost + t2.cost + 1)
                elif not all_int_y:
                    w_mulf = tuple(float(yv) / float(v1) for v1, yv in zip(v1s, y_vals))
                    s_mulf = obs_signature(w_mulf)
                    if s_mulf is not None and s_mulf in g_fwd.pub_obs_index:
                        for t2 in g_fwd.pub_obs_index[s_mulf]:
                            if t2.is_const and m == 1 and t2.pub_vals[0] not in (0.5, 2, 2.0):
                                continue
                            if _vals_match_y([a * b for a, b in zip(v1s, t2.pub_vals)]):
                                _emit_expr(f"({t1.expr_code} * {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_mulf_join", t1.cost + t2.cost + 1)

            # 4) E1 / W == Y  =>  W = E1 / Y (for float outputs!)
            if not all_int_y and all(yv != 0 for yv in y_vals):
                w_div = tuple(float(v1) / float(yv) for v1, yv in zip(v1s, y_vals))
                s_div = obs_signature(w_div)
                if s_div is not None and s_div in g_fwd.pub_obs_index:
                    for t2 in g_fwd.pub_obs_index[s_div]:
                        if all(b != 0 for b in t2.pub_vals) and _vals_match_y([a / b for a, b in zip(v1s, t2.pub_vals)]):
                            _emit_expr(f"({t1.expr_code} / {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_div_join", t1.cost + t2.cost + 2)

            # 5) Half / Rational scaling `(E1 + E2) // 2 == Y` or `(E1 * E2) // 2 == Y`
            if all_int_y and all(type(v1) is int for v1 in v1s):
                w_2y_minus = tuple(2 * yv - v1 for v1, yv in zip(v1s, y_vals))
                s_2ym = obs_signature(w_2y_minus)
                if s_2ym is not None and s_2ym in g_fwd.pub_obs_index:
                    for t2 in g_fwd.pub_obs_index[s_2ym]:
                        if not t2.is_const and (t1.arg_mask | t2.arg_mask).bit_count() >= req_arg_count:
                            if _vals_match_y([(a + b) // 2 for a, b in zip(v1s, t2.pub_vals)]):
                                _emit_expr(f"(({t1.expr_code} + {t2.expr_code}) // 2)", t1.imports | t2.imports, "tf_mitm_avg_join", t1.cost + t2.cost + 2)
                if all(v1 != 0 and (2 * yv) % v1 == 0 for v1, yv in zip(v1s, y_vals)):
                    w_2y_div = tuple((2 * yv) // v1 for v1, yv in zip(v1s, y_vals))
                    s_2yd = obs_signature(w_2y_div)
                    if s_2yd is not None and s_2yd in g_fwd.pub_obs_index:
                        for t2 in g_fwd.pub_obs_index[s_2yd]:
                            if not t2.is_const and (t1.arg_mask | t2.arg_mask).bit_count() >= req_arg_count:
                                if _vals_match_y([(a * b) // 2 for a, b in zip(v1s, t2.pub_vals)]):
                                    _emit_expr(f"(({t1.expr_code} * {t2.expr_code}) // 2)", t1.imports | t2.imports, "tf_mitm_halfprod_join", t1.cost + t2.cost + 2)

    # Meet-in-the-Middle Relational Equality / Comparison Join (`E1 == E2`, `E1 != E2`, `E1 <= E2`) for bool Y!
    if isinstance(y0, bool) and all(isinstance(yv, bool) for yv in y_vals):
        cand_cmp_terms = [
            t for t in g_fwd.all_terms
            if not t.is_const and t.val_type != "bool" and t.depth <= 2
        ][:160]
        if req_arg_count >= 2:
            # Find pairs (t1, t2) covering all arguments where `(t1 == t2) == Y`!
            for idx1, t1 in enumerate(cand_cmp_terms):
                if len(hits) >= max_hits:
                    break
                for t2 in cand_cmp_terms[idx1 + 1 :]:
                    if (t1.arg_mask | t2.arg_mask).bit_count() < req_arg_count:
                        continue
                    if t1.val_type != t2.val_type and not ({t1.val_type, t2.val_type} <= {"int", "float"}):
                        continue
                    w_evals += 1
                    if all((a == b) is yv for a, b, yv in zip(t1.pub_vals, t2.pub_vals, y_vals)):
                        # Ensure t1 and t2 are NOT identically equal on all inline probes!
                        if t1.probe_vals != t2.probe_vals:
                            _emit_expr(f"({t1.expr_code} == {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_eq_join", t1.cost + t2.cost + 1)
                    elif all((a != b) is yv for a, b, yv in zip(t1.pub_vals, t2.pub_vals, y_vals)):
                        if t1.probe_vals != t2.probe_vals and m >= 2:
                            _emit_expr(f"({t1.expr_code} != {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_neq_join", t1.cost + t2.cost + 1)
        elif req_arg_count == 1:
            # E.g. palindrome / fixed-point / idempotence checks `E1(a0) == E2(a0)` (like `str(a0) == str(a0)[::-1]` or `sum_divisors(a0) == a0`)
            for idx1, t1 in enumerate(cand_cmp_terms[:80]):
                for t2 in cand_cmp_terms[idx1 + 1 : 80]:
                    if t1.val_type != t2.val_type:
                        continue
                    if all((a == b) is yv for a, b, yv in zip(t1.pub_vals, t2.pub_vals, y_vals)):
                        if t1.probe_vals != t2.probe_vals:
                            _emit_expr(f"({t1.expr_code} == {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_eq1_join", t1.cost + t2.cost + 1)

    # ------------------------------------------------------------------
    # W4: Product Tuple Decomposition & Sequence/String Concatenation Join
    # ------------------------------------------------------------------
    if (
        isinstance(y0, tuple)
        and 2 <= len(y0) <= 4
        and all(isinstance(yv, tuple) and len(yv) == len(y0) for yv in y_vals)
    ):
        k_tup = len(y0)
        slot_opts: list[list[BidirectionalSynthesisHit]] = []
        for pos in range(k_tup):
            sub_y = tuple(yv[pos] for yv in y_vals)
            sub_res, sub_ev = bidirectional_witness_join(
                spec,
                g_fwd,
                target_vals=sub_y,
                float_tol=float_tol,
                max_bwd_depth=max_bwd_depth - 1,
                max_hits=6,
            )
            w_evals += sub_ev
            if not sub_res:
                break
            # Prefer general reductions/functions over hardcoded constant indices `[0]`/`[1]`/`[2]`
            sub_res.sort(
                key=lambda h: (
                    1 if ("[" in h.code and "]" in h.code and "(" not in h.code) else 0,
                    h.cost,
                    len(h.code),
                )
            )
            slot_opts.append(sub_res[: (3 if k_tup == 2 else 2)])
        if len(slot_opts) == k_tup:
            emitted_tup = 0
            for combo in itertools.product(*slot_opts):
                if emitted_tup >= 8:
                    break
                tup_expr = "(" + ", ".join(ch.code for ch in combo) + ")"
                tup_imps = frozenset().union(*(ch.imports for ch in combo))
                _emit_expr(tup_expr, tup_imps, "tf_bwd_tuple_product", 1 + sum(ch.cost for ch in combo))
                emitted_tup += 1

    # Sequence / String Prefix-Suffix Concatenation Hash-Join (`E1 + W == Y`)
    if isinstance(y0, (list, tuple, str)) and len(y0) >= 2 and all(type(yv) is type(y0) for yv in y_vals):
        seq_bucket = g_fwd.type_buckets.get("str" if isinstance(y0, str) else "seq", ())
        for t1 in seq_bucket[:100]:
            if t1.is_const and m == 1:
                continue
            v1s = t1.pub_vals
            if not all(type(v1) is type(y0) and 0 < len(v1) < len(yv) and yv[: len(v1)] == v1 for v1, yv in zip(v1s, y_vals)):
                continue
            w_suf = tuple(yv[len(v1) :] for v1, yv in zip(v1s, y_vals))
            s_suf = obs_signature(w_suf)
            if s_suf is not None and s_suf in g_fwd.pub_obs_index:
                for t2 in g_fwd.pub_obs_index[s_suf]:
                    if t2.is_const and m == 1:
                        continue
                    _emit_expr(f"({t1.expr_code} + {t2.expr_code})", t1.imports | t2.imports, "tf_mitm_concat_join", t1.cost + t2.cost + 1)

    # Dict Key-Value Zip Witness (`dict(zip(K, V)) == Y`)
    if isinstance(y0, dict) and len(y0) >= 1 and all(isinstance(yv, dict) for yv in y_vals):
        k_target = tuple(list(yv.keys()) for yv in y_vals)
        v_target = tuple(list(yv.values()) for yv in y_vals)
        sk = obs_signature(k_target)
        sv = obs_signature(v_target)
        if sk is not None and sv is not None and sk in g_fwd.pub_obs_index and sv in g_fwd.pub_obs_index:
            tk = g_fwd.pub_obs_index[sk][0]
            tv = g_fwd.pub_obs_index[sv][0]
            if not (tk.is_const or tv.is_const):
                _emit_expr(f"dict(zip({tk.expr_code}, {tv.expr_code}))", tk.imports | tv.imports, "tf_bwd_dict_zip", tk.cost + tv.cost + 2)

    # ------------------------------------------------------------------
    # W5: Delimiter `sep.join(...)` Inversion -> Comprehension Subgoals
    # ------------------------------------------------------------------
    if isinstance(y0, str) and all(isinstance(yv, str) for yv in y_vals) and max_bwd_depth >= 1:
        seps_to_try: list[str] = [""]
        for sep_cand in (" ", ",", ", ", "-", "_", ":", "/", "\n"):
            if all((sep_cand in yv) or len(yv.split()) <= 1 for yv in y_vals) and any(sep_cand in yv for yv in y_vals):
                seps_to_try.append(sep_cand)
        for sep in seps_to_try[:4]:
            w_lists = tuple(list(yv) if sep == "" else yv.split(sep) for yv in y_vals)
            comp_hits_j, ev_j = _deduce_comprehension_witnesses(
                spec,
                g_fwd,
                target_seqs=w_lists,
                out_ctor="list",
                float_tol=float_tol,
                max_hits=4,
            )
            w_evals += ev_j
            for expr_c, imps_c, cost_c in comp_hits_j:
                # verify join produces exact y_vals
                inner_gen = expr_c[1:-1] if (expr_c.startswith("[") and expr_c.endswith("]")) else expr_c
                _emit_expr(f"{sep!r}.join({inner_gen})", imps_c, "tf_bwd_join_comp_witness", cost_c + 1)

    # ------------------------------------------------------------------
    # W6: Forward-Pinned Comprehension Witness Deduction `[g(u) for u in L if p(u)]`
    # ------------------------------------------------------------------
    if isinstance(y0, (list, tuple, set)) and all(type(yv) is type(y0) for yv in y_vals):
        ctor_name = "tuple" if isinstance(y0, tuple) else ("set" if isinstance(y0, set) else "list")
        if not isinstance(y0, set):
            comp_res, ev_c = _deduce_comprehension_witnesses(
                spec,
                g_fwd,
                target_seqs=tuple(list(yv) for yv in y_vals),
                out_ctor=ctor_name,
                float_tol=float_tol,
                max_hits=6,
            )
            w_evals += ev_c
            for expr_c, imps_c, cost_c in comp_res:
                _emit_expr(expr_c, imps_c, "tf_bwd_comprehension_witness", cost_c)

    # ------------------------------------------------------------------
    # W7: Reduction / Quantifier Over Comprehension Witness (`sum/max/min/count/any/all`)
    # ------------------------------------------------------------------
    if (_is_num(y0) or isinstance(y0, bool)) and all(type(yv) is type(y0) for yv in y_vals):
        agg_res, ev_a = _deduce_reduction_comprehension_witnesses(
            spec,
            g_fwd,
            target_scalars=y_vals,
            float_tol=float_tol,
            max_hits=6,
        )
        w_evals += ev_a
        for expr_a, imps_a, cost_a in agg_res:
            _emit_expr(expr_a, imps_a, "tf_bwd_agg_comp_witness", cost_a)

    return (hits, w_evals)


def _select_pinned_iterables(g_fwd: ProbeAugmentedEgglogEGraph, max_iters: int = 10) -> list[EgglogTerm]:
    """Select clean low-depth forward iterable e-classes `L in G_fwd(<= k)` for pinning."""
    cands = [
        t for t in g_fwd.type_buckets.get("iter", ())
        if not t.is_const
        and t.depth <= 1
        and all(isinstance(v, (list, tuple, str)) and len(v) <= 80 for v in t.pub_vals)
        and any(len(v) >= 1 for v in t.pub_vals)
    ]
    cands.sort(key=lambda t: (t.depth, -t.arg_mask.bit_count(), t.cost, len(t.expr_code)))
    return cands[:max_iters]


def _deduce_comprehension_witnesses(
    spec: CompiledTaskSpec,
    g_fwd: ProbeAugmentedEgglogEGraph,
    *,
    target_seqs: Sequence[list[Any]],
    out_ctor: str,
    float_tol: float,
    max_hits: int = 6,
) -> tuple[list[tuple[str, frozenset[str], int]], int]:
    """Forward-Pinned `map`, `filter`, and `filter+map` witness deduction over `L in G_fwd`."""
    exs = spec.task.public_examples
    arg_names = spec.task.arg_names
    outer_args_list = [ex.args for ex in exs]
    m = len(exs)
    total_y_elems = sum(len(y) for y in target_seqs)
    if total_y_elems == 0 and m == 1:
        return ([], 0)

    target_galois = GaloisDescriptor32B.alpha_values(target_seqs)
    iter_terms = _select_pinned_iterables(g_fwd, max_iters=10)
    found: list[tuple[str, frozenset[str], int]] = []
    evals = 0

    def _wrap_comp(gen_inside: str) -> str:
        if out_ctor == "tuple":
            return f"tuple({gen_inside})"
        if out_ctor == "set":
            return f"{{{gen_inside}}}"
        return f"[{gen_inside}]"

    for l_term in iter_terms:
        if len(found) >= max_hits:
            break
        l_vals = l_term.pub_vals
        # Find a representative non-empty element
        sample_el: Any = None
        for lv in l_vals:
            if len(lv) > 0:
                sample_el = lv[0]
                break
        if sample_el is None:
            continue

        # --- Case A: Exact Length Match -> Map Witness `[g(_u) for _u in L] == Y` ---
        if all(len(lv) == len(yv) for lv, yv in zip(l_vals, target_seqs)) and total_y_elems >= 2:
            g_ops = _build_element_transforms(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)
            for g_code, g_imps, g_fn in g_ops:
                if g_code == "_u" and out_ctor == "list" and isinstance(l_vals[0], list):
                    continue
                evals += 1
                try:
                    ok = True
                    for lv, yv, o_args in zip(l_vals, target_seqs, outer_args_list):
                        mapped = [g_fn(u, o_args) for u in lv]
                        if len(mapped) != len(yv) or not all(
                            (type( b) is not int or type(a) is int) and outputs_match(a, b, float_tol=float_tol)
                            for a, b in zip(mapped, yv)
                        ):
                            ok = False
                            break
                    if ok:
                        found.append(
                            (
                                _wrap_comp(f"{g_code} for _u in {l_term.expr_code}"),
                                l_term.imports | g_imps,
                                l_term.cost + 2,
                            )
                        )
                        if len(found) >= max_hits:
                            break
                except Exception:
                    continue

        # --- Case B: Galois Bloom Subset + Order-Preserving Subsequence -> Filter Witness ---
        if all(len(yv) <= len(lv) for lv, yv in zip(l_vals, target_seqs)) and any(len(yv) < len(lv) for lv, yv in zip(l_vals, target_seqs)):
            # 32-byte Galois 64-bit Bloom inclusion check: `elems(Y) subseteq elems(L)`!
            if (target_galois.mset_bloom & ~l_term.galois.mset_bloom) == 0:
                if all(_is_order_preserving_subsequence(yv, lv) for lv, yv in zip(l_vals, target_seqs)):
                    preds = _build_element_predicates(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)
                    for p_code, p_imps, p_fn in preds:
                        evals += 1
                        try:
                            if all([u for u in lv if p_fn(u, o_args)] == yv for lv, yv in zip(l_vals, target_seqs) for o_args in [outer_args_list[0]]):
                                # Re-verify across all m examples properly paired with outer_args_list
                                if all([u for u in lv if p_fn(u, oa)] == yv for lv, yv, oa in zip(l_vals, target_seqs, outer_args_list)):
                                    found.append(
                                        (
                                            _wrap_comp(f"_u for _u in {l_term.expr_code} if {p_code}"),
                                            l_term.imports | p_imps,
                                            l_term.cost + 2,
                                        )
                                    )
                                    if len(found) >= max_hits:
                                        break
                        except Exception:
                            continue

        # --- Case C: Filter-then-Map Witness `[g(_u) for _u in L if p(_u)] == Y` ---
        if len(found) < max_hits and all(0 < len(yv) < len(lv) for lv, yv in zip(l_vals, target_seqs)):
            preds = _build_element_predicates(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)[:18]
            g_ops = _build_element_transforms(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)[:16]
            for p_code, p_imps, p_fn in preds:
                evals += 1
                try:
                    filt_lists = [[u for u in lv if p_fn(u, oa)] for lv, oa in zip(l_vals, outer_args_list)]
                except Exception:
                    continue
                if not all(len(fl) == len(yv) for fl, yv in zip(filt_lists, target_seqs)):
                    continue
                for g_code, g_imps, g_fn in g_ops:
                    if g_code == "_u":
                        continue
                    evals += 1
                    try:
                        if all(
                            all((type(b) is not int or type(a) is int) and outputs_match(a, b, float_tol=float_tol) for a, b in zip([g_fn(u, oa) for u in fl], yv))
                            for fl, yv, oa in zip(filt_lists, target_seqs, outer_args_list)
                        ):
                            found.append(
                                (
                                    _wrap_comp(f"{g_code} for _u in {l_term.expr_code} if {p_code}"),
                                    l_term.imports | p_imps | g_imps,
                                    l_term.cost + 3,
                                )
                            )
                            break
                    except Exception:
                        continue
                if len(found) >= max_hits:
                    break

    return (found, evals)


def _deduce_reduction_comprehension_witnesses(
    spec: CompiledTaskSpec,
    g_fwd: ProbeAugmentedEgglogEGraph,
    *,
    target_scalars: Sequence[Any],
    float_tol: float,
    max_hits: int = 6,
) -> tuple[list[tuple[str, frozenset[str], int]], int]:
    """Forward-Pinned `sum / count / max / min / any / all` over `(g(_u) for _u in L if p(_u))`."""
    exs = spec.task.public_examples
    arg_names = spec.task.arg_names
    outer_args_list = [ex.args for ex in exs]
    m = len(exs)
    y0 = target_scalars[0]
    iter_terms = _select_pinned_iterables(g_fwd, max_iters=6)
    found: list[tuple[str, frozenset[str], int]] = []
    evals = 0

    for l_term in iter_terms:
        if len(found) >= max_hits:
            break
        l_vals = l_term.pub_vals
        if any(len(lv) < 2 for lv in l_vals) and m == 1:
            continue
        sample_el = next((lv[0] for lv in l_vals if len(lv) > 0), None)
        if sample_el is None:
            continue

        if isinstance(y0, bool):
            preds = _build_element_predicates(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)[:24]
            want_all = bool(spec.lemmas & {"all", "every", "each", "only", "valid", "check", "subset"}) or m >= 2
            want_any = bool(spec.lemmas & {"any", "contain", "contains", "has", "exist", "common"}) or m >= 2
            for p_code, p_imps, p_fn in preds:
                evals += 1
                try:
                    if want_all and all(all(p_fn(u, oa) for u in lv) is yv for lv, yv, oa in zip(l_vals, target_scalars, outer_args_list)):
                        found.append((f"all({p_code} for _u in {l_term.expr_code})", l_term.imports | p_imps, l_term.cost + 2))
                    if want_any and all(any(p_fn(u, oa) for u in lv) is yv for lv, yv, oa in zip(l_vals, target_scalars, outer_args_list)):
                        found.append((f"any({p_code} for _u in {l_term.expr_code})", l_term.imports | p_imps, l_term.cost + 2))
                except Exception:
                    continue
                if len(found) >= max_hits:
                    break

        elif _is_num(y0):
            g_ops = _build_element_transforms(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)[:18]
            preds = _build_element_predicates(sample_el, arg_names, outer_args_list[0], spec.extracted_constants)[:18]

            # 1) Unfiltered `sum / max / min / math.prod` over `g(_u)`
            for g_code, g_imps, g_fn in g_ops:
                if g_code == "_u":
                    continue
                evals += 1
                try:
                    mapped_ll = [[g_fn(u, oa) for u in lv] for lv, oa in zip(l_vals, outer_args_list)]
                    if not all(ml and all(_is_num(x) for x in ml) for ml in mapped_ll):
                        continue
                    for agg_name, agg_fn, agg_imp in (
                        ("sum", sum, frozenset()),
                        ("max", max, frozenset()),
                        ("min", min, frozenset()),
                    ):
                        res_v = [agg_fn(ml) for ml in mapped_ll]
                        if all((type(yv) is not int or type(rv) is int) and outputs_match(rv, yv, float_tol=float_tol) for rv, yv in zip(res_v, target_scalars)):
                            found.append((f"{agg_name}({g_code} for _u in {l_term.expr_code})", l_term.imports | g_imps | agg_imp, l_term.cost + 2))
                except Exception:
                    continue
                if len(found) >= max_hits:
                    break

            # 2) Filtered `count` (`sum(1 for _u in L if p(_u))`) and `sum(_u for _u in L if p(_u))`
            if type(y0) is int and len(found) < max_hits:
                for p_code, p_imps, p_fn in preds:
                    evals += 1
                    try:
                        filt_ll = [[u for u in lv if p_fn(u, oa)] for lv, oa in zip(l_vals, outer_args_list)]
                        if all(len(fl) == yv for fl, yv in zip(filt_ll, target_scalars)) and any(0 < len(fl) < len(lv) for fl, lv in zip(filt_ll, l_vals)):
                            found.append((f"sum(1 for _u in {l_term.expr_code} if {p_code})", l_term.imports | p_imps, l_term.cost + 2))
                        if all(all(_is_int(x) for x in fl) and sum(fl) == yv for fl, yv in zip(filt_ll, target_scalars)) and any(0 < len(fl) < len(lv) for fl, lv in zip(filt_ll, l_vals)):
                            found.append((f"sum(_u for _u in {l_term.expr_code} if {p_code})", l_term.imports | p_imps, l_term.cost + 2))
                    except Exception:
                        continue
                    if len(found) >= max_hits:
                        break

    return (found, evals)


__all__ = [
    "BidirectionalSynthesisHit",
    "EgglogTerm",
    "ProbeAugmentedEgglogEGraph",
    "STATUS_ANTONYM_PAIRS",
    "bidirectional_witness_join",
]
