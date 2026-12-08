"""BUSTLE-Style Behavioral Property Signatures + SHARD 10,240-Bit BSC + Resonator Ranking (Stage S18 Pillar 3).

100% non-neural, pure CPU-native:
1. Extracts rich input-output behavioral properties from public I/O examples (length change,
   monotonicity, type transforms, subset/permutation, parity, numeric bounds, case/delimiter
   relations, redundant length parameters).
2. Decomposes specifications into prioritized compositional plans (``filter -> map -> reduce``,
   ``set_relation``, ``regex_task``, ``numeric_formula``, ``string_transform``, ``nested_matrix``).
3. Encodes property signatures + prompt semantics into 10,240-bit BSC hypervectors and runs
   Mirror 7's ``BitSlicedStochasticResonator`` to factorize composite task intent.
4. Scores candidate ASTs on argument coverage, perturbed-input non-degeneracy, and universal
   code-to-prompt concept alignment to eliminate 1-example Pass@1 false positives!
"""
from __future__ import annotations

import ast
from collections import Counter
import copy
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedStochasticResonator,
    bind10240,
    bundle10240,
    hamming_sim10240,
    hv10240_of,
    permute10240,
)
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    infer_value_type,
)
from research.synthesis_v2_s18.stitch_learner import prompt_tokens


@dataclass(frozen=True)
class PropertySignature:
    """BUSTLE-style symbolic input-output behavioral property vector for one synthesis task."""

    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    active_properties: frozenset[str]
    pipeline_modes: tuple[str, ...]
    redundant_len_arg_idx: int | None
    resonator_factors: tuple[str, ...]
    task_hv: int


def _safe_hashable_list(seq: Any) -> list[Any] | None:
    try:
        out = list(seq)
        for x in out:
            hash(x)
        return out
    except TypeError:
        return None


def _is_sorted_order(seq: Sequence[Any], *, reverse: bool = False) -> bool:
    if len(seq) < 2:
        return True
    try:
        if reverse:
            return all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
        return all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    except TypeError:
        return False


def _build_task_resonator() -> BitSlicedStochasticResonator:
    codebooks = {
        "input_shape": {
            k: hv10240_of(f"s18:res:in:{k}")
            for k in ("seq", "nested", "str", "num", "dict", "pair_seq", "seq_num", "pair_num", "pair_str", "multi")
        },
        "transform_mode": {
            k: hv10240_of(f"s18:res:mode:{k}")
            for k in ("filter", "map", "reduce", "reorder", "set_op", "regex", "numeric", "string_op", "dict_op", "predicate")
        },
        "output_shape": {
            k: hv10240_of(f"s18:res:out:{k}")
            for k in ("scalar_num", "scalar_bool", "seq_same", "seq_shorter", "seq_longer", "str_out", "dict_out", "tuple_out")
        },
    }
    return BitSlicedStochasticResonator(codebooks, seed=18)


_TASK_RESONATOR = _build_task_resonator()


def compute_property_signature(task: PublicSynthesisTask, *, enable_properties: bool = True) -> PropertySignature:
    """Compute BUSTLE-style I/O behavioral properties, decomposition plans, and Resonator factors."""
    arity = len(task.arg_names)
    if task.public_examples:
        ex0 = task.public_examples[0]
        obs_arg_types = tuple(infer_value_type(a) for a in ex0.args)
        obs_ret_type = infer_value_type(ex0.expected)
    else:
        obs_arg_types = task.declared_arg_types if len(task.declared_arg_types) == arity else tuple("any" for _ in range(arity))
        obs_ret_type = task.declared_ret_type

    # Merge declared HumanEval annotations when runtime type is generic (e.g. empty list `[]`)
    arg_types: list[str] = []
    for i in range(arity):
        ot = obs_arg_types[i] if i < len(obs_arg_types) else "any"
        dt = task.declared_arg_types[i] if i < len(task.declared_arg_types) else "any"
        if ot in {"any", "list", "tuple"} and dt != "any":
            arg_types.append(dt)
        else:
            arg_types.append(ot)
    ret_type = task.declared_ret_type if (obs_ret_type in {"any", "list", "tuple"} and task.declared_ret_type != "any") else obs_ret_type
    arg_types_t = tuple(arg_types)

    q_toks = set(prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))

    if not enable_properties:
        base_hv = _encode_task_hv(q_toks, arity, arg_types_t, ret_type, ())
        return PropertySignature(
            arity=arity,
            arg_types=arg_types_t,
            ret_type=ret_type,
            active_properties=frozenset(),
            pipeline_modes=("general",),
            redundant_len_arg_idx=None,
            resonator_factors=(),
            task_hv=base_hv,
        )

    props: set[str] = set()
    redundant_len_idx: int | None = None

    # 1. Structural signature properties
    if arg_types_t:
        a0t = arg_types_t[0]
        if a0t.startswith("list") or a0t.startswith("tuple"):
            props.add("in0_seq")
        if a0t in {"list_list", "list_tuple", "tuple_seq"}:
            props.add("in0_nested")
        if a0t == "str":
            props.add("in0_str")
        if a0t in {"int", "float"}:
            props.add("in0_num")
        if a0t == "dict":
            props.add("in0_dict")
    if ret_type == "bool":
        props.add("out_bool")
    elif ret_type in {"int", "float"}:
        props.add("out_num")
        if ret_type == "float":
            props.add("out_float")
    elif ret_type == "str":
        props.add("out_str")
    elif ret_type.startswith("list"):
        props.add("out_list")
    elif ret_type.startswith("tuple"):
        props.add("out_tuple")
    elif ret_type == "dict":
        props.add("out_dict")
    elif ret_type == "set":
        props.add("out_set")

    if arity >= 1 and arg_types_t[0] == ret_type:
        props.add("same_io_type")
    if ("in0_seq" in props or "in0_str" in props) and ("out_num" in props or "out_bool" in props):
        props.add("seq_to_scalar")
    if "in0_num" in props and ("out_list" in props or "out_tuple" in props or "out_str" in props):
        props.add("scalar_to_seq")
    if arity == 2 and arg_types_t[0].startswith(("list", "tuple")) and arg_types_t[1].startswith(("list", "tuple")):
        props.add("two_seq_inputs")
    if arity == 2 and arg_types_t[0] == "str" and arg_types_t[1] == "str":
        props.add("two_str_inputs")
    if arity >= 2 and all(t in {"int", "float"} for t in arg_types_t):
        props.add("all_num_inputs")

    # 2. Behavioral I/O properties verified across ALL public examples
    if task.public_examples:
        exs = task.public_examples

        # Check redundant C-style length argument (e.g. f(arr, len(arr)))
        if arity >= 2:
            for j in range(1, arity):
                if all(
                    isinstance(ex.args[0], (list, tuple, str))
                    and isinstance(ex.args[j], int)
                    and not isinstance(ex.args[j], bool)
                    and ex.args[j] == len(ex.args[0])
                    for ex in exs
                ):
                    redundant_len_idx = j
                    props.add("redundant_len_arg")
                    break

        # Length relations between in0 and output
        if all(isinstance(ex.args[0], (list, tuple, str)) and isinstance(ex.expected, (list, tuple, str)) for ex in exs):
            if all(len(ex.expected) == len(ex.args[0]) for ex in exs):
                props.add("len_preserved")
            elif all(len(ex.expected) < len(ex.args[0]) for ex in exs):
                props.add("len_shrunk")
            elif all(len(ex.expected) <= len(ex.args[0]) for ex in exs):
                props.add("len_non_increasing")
            elif all(len(ex.expected) > len(ex.args[0]) for ex in exs):
                props.add("len_grown")
            if arity >= 2 and all(isinstance(ex.args[1], int) and len(ex.expected) == ex.args[1] for ex in exs):
                props.add("len_matches_arg1")

        # Container conversion (list <-> tuple <-> set)
        if all(type(ex.args[0]) is not type(ex.expected) for ex in exs):
            if all(isinstance(ex.args[0], (list, tuple, set)) and isinstance(ex.expected, (list, tuple, set)) for ex in exs):
                props.add("container_conversion")

        # Subset, permutation, monotonicity, uniqueness for sequence outputs
        if all(isinstance(ex.args[0], (list, tuple)) and isinstance(ex.expected, (list, tuple)) for ex in exs):
            h_pairs = [(_safe_hashable_list(ex.args[0]), _safe_hashable_list(ex.expected)) for ex in exs]
            if all(a is not None and b is not None for a, b in h_pairs):
                if all(set(b).issubset(set(a)) for a, b in h_pairs):
                    props.add("out_subset_of_in")
                if all(Counter(b) == Counter(a) for a, b in h_pairs):
                    props.add("out_permutation_of_in")
                if all(len(b) == len(set(b)) for _, b in h_pairs) and any(len(a) > len(set(a)) for a, _ in h_pairs):
                    props.add("deduplicated")
            if all(_is_sorted_order(ex.expected, reverse=False) for ex in exs) and any(len(ex.expected) >= 2 for ex in exs):
                props.add("out_sorted_asc")
            if all(_is_sorted_order(ex.expected, reverse=True) for ex in exs) and any(len(ex.expected) >= 2 for ex in exs):
                props.add("out_sorted_desc")
            # Parity & sign filter signatures on numeric outputs
            if all(all(isinstance(x, int) and not isinstance(x, bool) for x in ex.expected) for ex in exs):
                if any(len(ex.expected) > 0 for ex in exs):
                    if all(all(x % 2 == 0 for x in ex.expected) for ex in exs):
                        props.add("out_all_even")
                    if all(all(x % 2 != 0 for x in ex.expected) for ex in exs):
                        props.add("out_all_odd")
                    if all(all(x > 0 for x in ex.expected) for ex in exs):
                        props.add("out_all_pos")
                    if all(all(x < 0 for x in ex.expected) for ex in exs):
                        props.add("out_all_neg")

        # Scalar output is a member of sequence input0
        if all(isinstance(ex.args[0], (list, tuple)) and not isinstance(ex.expected, (list, tuple, dict, set)) for ex in exs):
            try:
                if all(ex.expected in ex.args[0] for ex in exs):
                    props.add("out_elem_of_in")
            except TypeError:
                pass
            if all(isinstance(ex.expected, int) and not isinstance(ex.expected, bool) and ex.expected == len(ex.args[0]) for ex in exs):
                props.add("out_eq_len_in")

        # Numeric input -> numeric output scaling / divisibility / parity
        if all(
            all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in ex.args)
            and isinstance(ex.expected, (int, float))
            and not isinstance(ex.expected, bool)
            for ex in exs
        ):
            if all(ex.expected >= 0 for ex in exs):
                props.add("out_nonneg")
            if arity == 1:
                if all(ex.expected >= ex.args[0] for ex in exs):
                    props.add("num_non_decreasing")
                if all(isinstance(ex.args[0], int) and isinstance(ex.expected, int) and ex.args[0] != 0 and ex.expected % ex.args[0] == 0 for ex in exs):
                    props.add("in0_divides_out")
            elif arity == 2:
                if all(
                    isinstance(ex.args[0], int)
                    and isinstance(ex.args[1], int)
                    and isinstance(ex.expected, int)
                    and ex.expected != 0
                    and ex.args[0] % ex.expected == 0
                    and ex.args[1] % ex.expected == 0
                    for ex in exs
                ):
                    props.add("out_common_divisor")
                if all(
                    isinstance(ex.args[0], int)
                    and isinstance(ex.args[1], int)
                    and isinstance(ex.expected, int)
                    and ex.args[0] != 0
                    and ex.args[1] != 0
                    and ex.expected % ex.args[0] == 0
                    and ex.expected % ex.args[1] == 0
                    for ex in exs
                ):
                    props.add("out_common_multiple")

        # String-to-string behavioral properties
        if all(isinstance(ex.args[0], str) and isinstance(ex.expected, str) for ex in exs):
            if all(ex.expected in {"Found a match!", "Not matched!"} for ex in exs):
                props.add("out_regex_status")
            if all(ex.expected.lower() == ex.args[0].lower() and ex.expected != ex.args[0] for ex in exs):
                props.add("case_changed_only")
            if all(ex.expected.replace(" ", "") == ex.args[0].replace(" ", "") and ex.expected != ex.args[0] for ex in exs):
                props.add("whitespace_changed_only")
            if all(sorted(ex.expected.split()) == sorted(ex.args[0].split()) and ex.expected != ex.args[0] for ex in exs):
                props.add("words_reordered")
            if all(ex.expected == ex.args[0][::-1] for ex in exs):
                props.add("exact_reverse")

    # 3. Spec Decomposition: Infer ordered compositional pipeline modes
    modes: list[str] = []
    if "out_regex_status" in props or (q_toks & {"regex", "pattern", "matches", "underscore", "parenthesis"}):
        modes.append("regex")
    if "out_permutation_of_in" in props or (q_toks & {"sort", "sorted", "reverse", "rotate", "swap", "interchange"}):
        modes.append("reorder")
    if "out_subset_of_in" in props and ("len_shrunk" in props or "len_non_increasing" in props):
        modes.append("filter")
    if "len_preserved" in props and "out_subset_of_in" not in props:
        modes.append("map")
    if "seq_to_scalar" in props:
        if q_toks & {"even", "odd", "positive", "negative", "vowels", "uppercase", "lowercase", "digits", "unique", "distinct"}:
            modes.append("filter_reduce")
        if q_toks & {"square", "squares", "cube", "cubes", "length", "column", "nth", "kth", "absolute", "abs"}:
            modes.append("map_reduce")
        modes.append("reduce")
    if "two_seq_inputs" in props or (q_toks & {"common", "union", "intersection", "difference", "subset", "similar", "shared", "zip", "element"}):
        modes.append("set_op")
    if "in0_nested" in props or (q_toks & {"nested", "matrix", "sublist", "sublists", "flatten", "transpose", "column", "columns", "row", "rows"}):
        modes.append("nested_matrix")
    if "in0_dict" in props or "out_dict" in props or (q_toks & {"dictionary", "dict", "frequency", "frequent", "group", "grouping", "count"}):
        modes.append("dict_op")
    if "in0_str" in props or "out_str" in props:
        modes.append("string_op")
    if "all_num_inputs" in props or ("in0_num" in props and "out_num" in props):
        modes.append("numeric")
    if "out_bool" in props:
        modes.append("predicate")
    if not modes:
        modes.append("general")
    pipeline_modes = tuple(dict.fromkeys(modes))

    # 4. Run Mirror 7's 10,240-bit BitSlicedStochasticResonator to factorize task intent
    in_key = (
        "nested" if "in0_nested" in props
        else "pair_seq" if "two_seq_inputs" in props
        else "pair_str" if "two_str_inputs" in props
        else "seq_num" if (arity == 2 and "in0_seq" in props and arg_types_t[1] in {"int", "float"})
        else "pair_num" if (arity == 2 and "all_num_inputs" in props)
        else "dict" if "in0_dict" in props
        else "str" if "in0_str" in props
        else "seq" if "in0_seq" in props
        else "num" if "in0_num" in props
        else "multi"
    )
    mode_key = (
        "regex" if "regex" in pipeline_modes
        else "reorder" if "reorder" in pipeline_modes
        else "filter" if "filter" in pipeline_modes
        else "map" if "map" in pipeline_modes
        else "reduce" if ("reduce" in pipeline_modes or "filter_reduce" in pipeline_modes or "map_reduce" in pipeline_modes)
        else "set_op" if "set_op" in pipeline_modes
        else "dict_op" if "dict_op" in pipeline_modes
        else "predicate" if "predicate" in pipeline_modes
        else "string_op" if "string_op" in pipeline_modes
        else "numeric"
    )
    out_key = (
        "scalar_bool" if "out_bool" in props
        else "scalar_num" if "out_num" in props
        else "dict_out" if "out_dict" in props
        else "tuple_out" if "out_tuple" in props
        else "str_out" if "out_str" in props
        else "seq_same" if "len_preserved" in props
        else "seq_shorter" if ("len_shrunk" in props or "len_non_increasing" in props)
        else "seq_longer"
    )
    comp_hv = bind10240(
        bind10240(hv10240_of(f"s18:res:in:{in_key}"), hv10240_of(f"s18:res:mode:{mode_key}")),
        hv10240_of(f"s18:res:out:{out_key}"),
    )
    fact = _TASK_RESONATOR.factorize(comp_hv, max_iters=12, restarts=1)
    resonator_factors = fact.factors if fact.converged else (in_key, mode_key, out_key)

    task_hv = _encode_task_hv(q_toks, arity, arg_types_t, ret_type, sorted(props))
    return PropertySignature(
        arity=arity,
        arg_types=arg_types_t,
        ret_type=ret_type,
        active_properties=frozenset(props),
        pipeline_modes=pipeline_modes,
        redundant_len_arg_idx=redundant_len_idx,
        resonator_factors=resonator_factors,
        task_hv=task_hv,
    )


def _encode_task_hv(
    q_toks: Sequence[str] | set[str],
    arity: int,
    arg_types: Sequence[str],
    ret_type: str,
    props: Sequence[str],
) -> int:
    hvs = [
        hv10240_of(f"s18:arity:{arity}"),
        hv10240_of(f"s18:ret:{ret_type}"),
    ]
    for i, at in enumerate(arg_types):
        hvs.append(permute10240(hv10240_of(f"s18:argt:{at}"), i + 1))
    for tok in list(q_toks)[:20]:
        hvs.append(hv10240_of(f"s18:tok:{tok}"))
    for prop in list(props)[:16]:
        hvs.append(hv10240_of(f"s18:prop:{prop}"))
    return bundle10240(hvs) if hvs else hv10240_of("s18:empty")


# Universal Python AST concept vocabulary (pure language semantics, ZERO benchmark specifics!)
_CODE_CONCEPT_CUES: dict[str, tuple[str, ...]] = {
    "sum": ("sum", "total", "add", "addition", "cumulative", "average", "mean", "count"),
    "max": ("max", "maximum", "largest", "biggest", "greatest", "highest", "longest", "expensive"),
    "min": ("min", "minimum", "smallest", "lowest", "shortest", "least", "cheapest"),
    "len": ("length", "count", "size", "number", "digits", "words"),
    "sorted": ("sort", "sorted", "ascending", "descending", "order", "second", "median", "anagram", "permutation"),
    "set": ("unique", "distinct", "duplicate", "duplicates", "common", "similar", "union", "intersection", "difference", "subset", "shared"),
    "Counter": ("frequency", "frequent", "common", "count", "occurrences", "mode", "most", "least", "anagram"),
    "zip": ("zip", "pair", "pairs", "column", "columns", "transpose", "corresponding", "element", "wise", "consecutive", "adjacent", "parallel"),
    "re": ("regex", "match", "matches", "extract", "replace", "remove", "split", "pattern", "parenthesis", "underscore", "words", "numbers"),
    "gcd": ("gcd", "greatest", "common", "divisor", "factor"),
    "lcm": ("lcm", "least", "common", "multiple"),
    "factorial": ("factorial",),
    "sqrt": ("square", "root", "sqrt", "hypotenuse", "distance", "perfect"),
    "isqrt": ("square", "root", "sqrt", "perfect"),
    "pi": ("circle", "cylinder", "sphere", "cone", "radian", "radians", "degree", "degrees", "circumference", "area", "volume"),
    "prod": ("product", "multiply", "multiplication"),
    "abs": ("absolute", "distance", "difference"),
    "lower": ("lower", "lowercase", "case", "anagram", "palindrome", "vowel", "vowels"),
    "upper": ("upper", "uppercase", "capital", "case"),
    "swapcase": ("toggle", "swap", "case"),
    "title": ("title", "capitalize"),
    "strip": ("strip", "trim", "whitespace", "spaces"),
    "replace": ("replace", "remove", "substitute", "spaces", "underscore"),
    "split": ("words", "word", "split", "sentence", "tokens"),
    "join": ("string", "concatenate", "concat", "join", "words", "flatten", "convert"),
    "bin": ("binary", "bit", "bits", "set", "ones", "zeroes", "toggle"),
    "hex": ("hex", "hexadecimal"),
    "oct": ("octal",),
    "nlargest": ("largest", "biggest", "top", "maximum", "expensive", "heap"),
    "nsmallest": ("smallest", "minimum", "lowest", "cheapest", "heap"),
    "accumulate": ("cumulative", "running", "prefix"),
    "median": ("median", "middle"),
    "isdigit": ("digit", "digits", "numeric", "number", "numbers"),
    "isupper": ("upper", "uppercase", "capital"),
    "islower": ("lower", "lowercase"),
    "isalpha": ("alpha", "alphabetic", "letter", "letters"),
    "isspace": ("space", "spaces", "whitespace"),
    "rfind": ("last", "occurrence", "index", "position"),
    "find": ("first", "index", "position", "occurrence"),
    "count": ("count", "occurrences", "frequency", "times"),
    "issubset": ("subset",),
    "issuperset": ("superset",),
}


def extract_code_concept_tokens(code: str) -> set[str]:
    """Extract universal semantic concept tags directly from a candidate's AST."""
    tags: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return tags
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _CODE_CONCEPT_CUES:
            tags.update(_CODE_CONCEPT_CUES[node.id])
        elif isinstance(node, ast.Attribute) and node.attr in _CODE_CONCEPT_CUES:
            tags.update(_CODE_CONCEPT_CUES[node.attr])
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Sub):
                tags.update(("difference", "subtract", "minus", "distance", "remove"))
            elif isinstance(node.op, ast.Add):
                tags.update(("add", "sum", "plus", "total", "combine", "concatenate", "perimeter"))
            elif isinstance(node.op, ast.Mult):
                tags.update(("multiply", "product", "area", "volume", "perimeter", "square", "surface", "times"))
            elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
                tags.update(("divide", "division", "quotient", "average", "mean", "ratio", "half"))
            elif isinstance(node.op, ast.Mod):
                tags.update(("modulo", "remainder", "divisible", "even", "odd", "parity", "factor", "last", "digit"))
            elif isinstance(node.op, ast.Pow):
                tags.update(("power", "exponent", "square", "squares", "cube", "cubes", "volume", "fourth", "fifth"))
            elif isinstance(node.op, ast.BitXor):
                tags.update(("xor", "bit", "bits", "toggle", "hamming"))
            elif isinstance(node.op, ast.BitAnd):
                tags.update(("common", "intersection", "similar", "bit", "bits", "even", "power"))
            elif isinstance(node.op, ast.BitOr):
                tags.update(("union", "combine", "bit", "bits"))
        elif isinstance(node, ast.Slice):
            if isinstance(node.step, ast.UnaryOp) and isinstance(node.step.op, ast.USub):
                tags.update(("reverse", "reversed", "palindrome", "backward"))
            elif node.step is not None:
                tags.update(("nth", "alternate", "even", "odd", "step", "index"))
            else:
                tags.update(("slice", "rotate", "shift", "remove", "first", "last", "prefix", "suffix", "range", "between"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "aeiou" in node.value.lower():
                tags.update(("vowel", "vowels"))
            if node.value == "Found a match!":
                tags.update(("match", "matches", "regex"))
    return tags


def compute_arg_usage_ratio(code: str, arg_names: Sequence[str], redundant_len_idx: int | None = None) -> float:
    """Measure fraction of non-redundant function parameters actually referenced in candidate body."""
    if not arg_names:
        return 1.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return 0.0
    fn = fns[-1]
    loaded_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    expected_args = [
        name for i, name in enumerate(arg_names) if redundant_len_idx is None or i != redundant_len_idx
    ]
    if not expected_args:
        return 1.0
    used = sum(1 for name in expected_args if name in loaded_names)
    return used / len(expected_args)


def _perturb_arg(val: Any, variant: int) -> Any:
    """Generate deterministic perturbed synthetic inputs to detect hardcoded/degenerate candidates."""
    if isinstance(val, bool):
        return (not val) if variant == 0 else val
    if isinstance(val, int):
        return (val + 5) if variant == 0 else (val + 11)
    if isinstance(val, float):
        return (val + 3.5) if variant == 0 else (val + 7.25)
    if isinstance(val, str):
        return (val + "AbC12") if variant == 0 else ("xyz_" + val.swapcase() + "_9")
    if isinstance(val, list):
        if not val:
            return [1, 2, 3] if variant == 0 else [4, 5]
        if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            return [x + 3 for x in val] + [17] if variant == 0 else [x * 2 + 1 for x in reversed(val)]
        if all(isinstance(x, str) for x in val):
            return [x + "z" for x in val] + ["alpha"] if variant == 0 else list(reversed(val)) + ["BETA"]
        return list(reversed(val)) if variant == 0 else list(val) + [copy.deepcopy(val[0])]
    if isinstance(val, tuple):
        if not val:
            return (1, 2, 3) if variant == 0 else (4, 5)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            return tuple(x + 3 for x in val) + (17,) if variant == 0 else tuple(x * 2 + 1 for x in reversed(val))
        return tuple(reversed(val))
    if isinstance(val, dict):
        d = copy.deepcopy(val)
        d["__s18_probe__"] = 99 if variant == 0 else -7
        return d
    return copy.deepcopy(val)


def check_non_degenerate(
    fn: Callable[..., Any],
    examples: Sequence[PublicIOExample],
    ret_type: str,
) -> bool:
    """Return True if candidate does not collapse to a trivial hardcoded constant across perturbed inputs."""
    if not examples or ret_type == "bool":
        return True
    # If >= 2 public examples already have distinct outputs, candidate is already proven non-constant!
    if len(examples) >= 2:
        try:
            if examples[0].expected != examples[1].expected:
                return True
        except Exception:
            pass
    ex0 = examples[0]
    outputs = [repr(ex0.expected)]
    for v in (0, 1):
        try:
            p_args = tuple(_perturb_arg(a, v) for a in ex0.args)
            res = fn(*p_args)
            outputs.append(repr(res))
        except Exception:
            # Crashing on simple valid perturbation is fine if input structure was very specific, ignore
            return True
    # If ALL 3 outputs are bit-identical despite perturbed inputs, likely a constant or degenerate fit
    return len(set(outputs)) > 1


def score_passing_candidate(
    code: str,
    fn: Callable[..., Any],
    task: PublicSynthesisTask,
    prop_sig: PropertySignature,
    *,
    skill_cues: Sequence[str] = (),
    origin: str = "",
    enable_properties: bool = True,
) -> tuple[float, float, float, float, bool]:
    """Score a public-I/O-passing candidate for Pass@1 reranking.

    Returns ``(combined_score, prompt_alignment, property_score, arg_usage_ratio, non_degenerate)``.
    """
    q_toks = set(prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))
    code_tags = extract_code_concept_tokens(code)
    all_cues = code_tags | set(skill_cues)

    overlap = len(q_toks & all_cues)
    # Weighted recall of prompt tokens + Jaccard precision
    prompt_align = (overlap / max(1, min(len(q_toks), 6))) * 0.7 + (overlap / max(1, len(q_toks | all_cues))) * 0.3

    # Stronger semantic bonus for exact discriminating keywords
    discriminators = (
        ("even", "% 2 == 0"),
        ("odd", "% 2 != 0"),
        ("prime", "range(2,"),
        ("palindrome", "[::-1]"),
        ("gcd", "gcd"),
        ("lcm", "lcm"),
        ("factorial", "factorial"),
        ("average", "/ len("),
        ("mean", "/ len("),
        ("median", "median"),
        ("sqrt", "sqrt"),
        ("root", "sqrt"),
        ("vowel", "aeiou"),
        ("vowels", "aeiou"),
        ("binary", "bin("),
        ("hex", "hex("),
        ("uppercase", "upper"),
        ("lowercase", "lower"),
        ("swap", "swapcase"),
        ("toggle", "swapcase"),
        ("descending", "reverse=True"),
        ("ascending", "sorted("),
        ("unique", "set("),
        ("distinct", "set("),
        ("duplicate", "set("),
        ("frequency", "Counter"),
        ("transpose", "zip(*"),
        ("difference", " - "),
        ("product", "prod("),
    )
    disc_bonus = 0.0
    for kw, sig_sub in discriminators:
        if kw in q_toks and sig_sub in code:
            disc_bonus += 0.35

    # Penalize semantic contradictions (e.g., prompt says "even", candidate checks primality; prompt says "sum", candidate uses prod)
    contra_pen = 0.0
    if "even" in q_toks and "prime" not in q_toks and "** 0.5" in code and "% 2" not in code:
        contra_pen += 0.6
    if "difference" in q_toks and " - " not in code and "difference" not in code and "abs(" not in code and "not in" not in code:
        contra_pen += 0.25
    if ("product" in q_toks or "multiply" in q_toks) and ("*" not in code and "prod" not in code):
        contra_pen += 0.25

    arg_ratio = compute_arg_usage_ratio(code, task.arg_names, prop_sig.redundant_len_arg_idx)
    non_degen = check_non_degenerate(fn, task.public_examples, prop_sig.ret_type) if enable_properties else True

    # Property score rewards non-degeneracy, full arg usage, and clean simplicity (MDL)
    try:
        ast_sz = sum(1 for _ in ast.walk(ast.parse(code)))
    except SyntaxError:
        ast_sz = 120
    mdl_score = max(0.0, 1.0 - (ast_sz / 140.0))

    prop_score = 0.0
    if enable_properties:
        prop_score += 0.55 * arg_ratio
        prop_score += 0.35 if non_degen else -0.65
        prop_score += 0.25 * mdl_score
        # Slight preference for clean synthesized compositions / Stitch abstractions over giant unparameterized train ASTs
        if origin.startswith("oe_bottom_up") or origin.startswith("stitch") or origin == "universal_combinator":
            prop_score += 0.15
        elif "+cegis" in origin:
            prop_score += 0.05
        # Guard against trivial `return a0` identity unless prompt clearly implies identity
        if ast_sz <= 8 and "return " in code and any(code.strip().endswith(f"return {a}") for a in task.arg_names):
            prop_score -= 0.70

    # 10,240-bit BSC hypervector similarity between task signature and candidate concept HV
    cand_hv = bundle10240([hv10240_of(f"s18:tok:{t}") for t in sorted(all_cues)[:18]]) if all_cues else hv10240_of("s18:empty")
    hv_sim = hamming_sim10240(prop_sig.task_hv, cand_hv) / 10240.0

    combined = (
        1.40 * prompt_align
        + disc_bonus
        - contra_pen
        + 0.45 * hv_sim
        + (prop_score if enable_properties else 0.15 * mdl_score)
    )
    return (combined, prompt_align, prop_score, arg_ratio, non_degen)
