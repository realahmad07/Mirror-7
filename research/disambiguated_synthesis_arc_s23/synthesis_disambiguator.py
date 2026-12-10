"""Stage S23 Part A — Disagreement-Guided Program Synthesis (`S18.2`).

Solves the 1-example specification ambiguity bottleneck in non-neural program synthesis:
1. Expanded Top-K (K <= 24) Multi-Channel Candidate Pool across Stitch hole abstractions mined
   strictly from MBPP train (`511..974`), Depth-3 QE-OE bottom-up enumeration, expanded general
   algorithmic schemas, and compositional/counterexample repairs.
2. Active Disagreement Input Prober: deterministically mutates `pub_ios[0].args` across domain-typed
   probe roles (10x value scaling, same-length content change, unsorted/reversed, duplicate injection,
   parity/primality flip, mixed sign/zero, string case/whitespace/punctuation, non-square matrices,
   per-argument sensitivity, 2-arg symmetry swap, and empty/zero boundaries) and executes all
   candidates in the hardened sandbox to discover distinguishing inputs `x*` where `p_i(x*) != p_j(x*)`.
3. Robustness + Prompt-Postcondition Tournament Voter: extracts lexical/semantic postconditions
   (using Stage S15 lemmatization & number-word normalization + corpus IDF alignment) and ranks
   candidates by strict return-type invariance, crash robustness, empirical argument & content
   sensitivity, non-degeneracy, dynamic postcondition satisfaction on distinguishing probes,
   unprompted exotic-operator penalties, pairwise tournament dominance, and MDL tie-breaking.
"""
from __future__ import annotations

import ast
from collections import Counter
import copy
from dataclasses import dataclass, field
import itertools
import math
import re
from typing import Any, Callable, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import hamming_sim10240
from research.disambiguated_synthesis_arc_s23.docstring_parser import (
    extract_universal_docstring_examples,
    parse_single_public_mbpp_assert,
)
from research.disambiguated_synthesis_arc_s23.synthesis_schemas import (
    EXPANDED_ALGORITHMIC_SCHEMAS,
    build_expanded_stitch_abstractions,
    detect_any_redundant_len_arg,
    extra_hole_fillers,
)
from research.disambiguated_synthesis_arc_s23.synthesis_sketch_engine import (
    generate_compositional_sketches,
    mine_single_hole_train_abstractions,
)
from research.semantic_logic_s15.lexicon import IRREGULAR_LEMMAS, NUMBER_WORD_TO_DIGIT
from research.synthesis_v2_s18.bottom_up_oe import (
    QuotientEGraphBottomUpEnumerator,
    wrap_expr_as_function,
)
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    StitchAbstraction,
    SynthesizedCandidate,
    TrainCodeExample,
    compressed_bits,
    infer_value_type,
    types_compatible,
)
from research.synthesis_v2_s18.property_signatures import (
    PropertySignature,
    compute_property_signature,
    extract_code_concept_tokens,
    score_passing_candidate,
)
from research.synthesis_v2_s18.sandbox import (
    outputs_match,
    safe_exec_function,
)
from research.synthesis_v2_s18.stitch_learner import (
    StitchHoleLearner,
    encode_skill_hv,
    instantiate_stitch_template,
    prompt_tokens,
)
from research.synthesis_v2_s18.synthesizer import (
    ConcreteSkill,
    ProgramSynthesizerV2,
    _UNIVERSAL_ALGORITHMS,
    _hole_value_candidates,
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def s15_normalized_lemmas(text: str) -> tuple[str, ...]:
    """Normalize prompt tokens using Stage S15 closed-class English morphology & numeral lexicon."""
    out: list[str] = []
    for raw in _WORD_RE.findall(text):
        w = raw.casefold()
        if w in IRREGULAR_LEMMAS:
            w = IRREGULAR_LEMMAS[w]
        elif w in NUMBER_WORD_TO_DIGIT:
            out.append(NUMBER_WORD_TO_DIGIT[w].rstrip("stndrh"))
        elif len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith("es") and not w.endswith(("ses", "xes", "zes")):
            w = w[:-1]
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class PromptPostconditions:
    """Explicit structural postconditions parsed from the natural-language prompt & signature."""

    lemmas: frozenset[str]
    expects_pure_container_len: bool
    expects_count_or_index: bool
    expects_value_or_agg: bool
    expects_elem_of_input: bool
    expects_max_polarity: bool
    expects_min_polarity: bool
    expects_sorted_asc: bool
    expects_sorted_desc: bool
    expects_unique_dedup: bool
    expects_len_preserved: bool
    expects_len_filtered: bool
    expects_symmetric_2arg: bool
    expects_nonneg: bool
    expects_lowercase: bool
    expects_uppercase: bool
    allows_empty_or_zero: bool


def parse_prompt_postconditions(
    task: PublicSynthesisTask,
    prop_sig: PropertySignature,
) -> PromptPostconditions:
    """Extract behavioral postconditions from prompt text + entry_point using S15 lexical cues."""
    full_txt = f"{task.prompt_text} {task.entry_point.replace('_', ' ')}"
    low = full_txt.lower()
    lems = frozenset(s15_normalized_lemmas(full_txt))

    # Does the prompt ONLY ask for the raw length of the input container itself?
    pure_len = (
        ("length" in lems or "len" in lems or "size" in lems)
        and not bool(
            lems
            & {
                "subsequence", "subarray", "substring", "word", "minimum", "maximum",
                "longest", "shortest", "increasing", "decreasing", "bitonic", "common",
                "unique", "distinct", "even", "odd", "prime",
            }
        )
    )

    has_count_phrase = (
        bool(lems & {"count", "frequency", "index", "position", "many", "occurrence", "occurence"})
        or "number of " in low
        or "how many" in low
        or pure_len
        or (
            prop_sig.ret_type == "int"
            and bool(lems & {"longest", "shortest"})
            and bool(lems & {"subsequence", "subarray", "substring", "bitonic", "increasing", "decreasing", "common", "palindrome"})
        )
    )
    has_val_agg = bool(
        lems
        & {
            "sum", "total", "product", "multiply", "average", "mean", "median",
            "area", "volume", "perimeter", "surface", "circumference", "distance",
            "difference", "maximum", "max", "largest", "biggest", "greatest", "highest",
            "minimum", "min", "smallest", "lowest",
        }
    )
    if "digit" in lems:
        # Scaling an integer by 10 appends '0', preserving its digit sum / nonzero digit count!
        expects_count = False
        expects_val = False
    elif ("number of " in low or "count of " in low or "times" in lems) and not bool(
        lems & {"sum", "area", "volume", "product", "average"}
    ):
        expects_count = True
        expects_val = False
    else:
        expects_count = has_count_phrase and not has_val_agg
        expects_val = has_val_agg and not has_count_phrase

    expects_max = bool(lems & {"max", "maximum", "largest", "biggest", "greatest", "highest", "longest", "most"}) and not bool(
        lems & {"min", "minimum", "smallest", "lowest", "shortest", "least"}
    )
    expects_min = bool(lems & {"min", "minimum", "smallest", "lowest", "shortest", "least"}) and not bool(
        lems & {"max", "maximum", "largest", "biggest", "greatest", "highest", "longest", "most"}
    )

    expects_elem = (
        ("in0_seq" in prop_sig.active_properties)
        and (prop_sig.ret_type in {"int", "float", "str"})
        and (expects_max or expects_min)
        and not expects_count
        and not bool(
            lems
            & {
                "sum", "product", "difference", "subarray", "subsequence", "length",
                "count", "index", "position", "distance", "pair", "divisor", "digit",
            }
        )
    )

    expects_desc = bool(lems & {"descending", "decreasing"}) or "reverse order" in low
    expects_asc = (
        (bool(lems & {"sort", "sorted", "ascending", "increasing", "alphabetical", "alphabetically", "lexicographical"}) and not expects_desc)
        and prop_sig.ret_type.startswith(("list", "tuple"))
    )
    if expects_desc and not prop_sig.ret_type.startswith(("list", "tuple")):
        expects_desc = False

    expects_uniq = (
        bool(lems & {"unique", "distinct", "deduplicate"})
        or "remove duplicate" in low
        or "without duplicate" in low
    ) and prop_sig.ret_type.startswith(("list", "tuple"))

    filter_cues = bool(lems & {"remove", "filter", "delete", "drop", "exclude", "only", "extract", "select", "without"})
    map_cues = bool(lems & {"each", "every", "replace", "substitute", "capitalize", "toggle", "swap"})
    expects_preserved = map_cues and not filter_cues and ("same_io_type" in prop_sig.active_properties)
    expects_filtered = filter_cues and not map_cues and prop_sig.ret_type.startswith(("list", "tuple", "str"))

    expects_sym = (
        prop_sig.arity == 2
        and len(prop_sig.arg_types) == 2
        and prop_sig.arg_types[0] == prop_sig.arg_types[1]
        and bool(
            lems
            & {
                "common", "gcd", "lcm", "anagram", "intersection", "union",
                "similar", "dissimilar", "shared", "equal", "same", "parallel",
            }
            | ({"permutation"} if "each other" in low else set())
        )
        and not bool(lems & {"difference", "subtract", "divide", "subsequence", "prefix", "suffix", "index", "occurrence", "occurence"})
    )

    expects_nonneg = (
        prop_sig.ret_type in {"int", "float"}
        and (
            expects_count
            or bool(lems & {"length", "size", "area", "volume", "perimeter", "surface", "circumference", "distance", "factorial", "divisor"})
        )
        and "negative" not in lems
        and "-1" not in low
        and "occurrence" not in lems
        and "index" not in lems
    )

    expects_lower = ("lowercase" in lems or "lower case" in low) and "uppercase" not in lems and prop_sig.ret_type == "str"
    expects_upper = ("uppercase" in lems or "upper case" in low) and "lowercase" not in lems and prop_sig.ret_type == "str"
    allows_empty = ("empty" in lems or "0 <=" in low)

    return PromptPostconditions(
        lemmas=lems,
        expects_pure_container_len=pure_len,
        expects_count_or_index=expects_count,
        expects_value_or_agg=expects_val,
        expects_elem_of_input=expects_elem,
        expects_max_polarity=expects_max,
        expects_min_polarity=expects_min,
        expects_sorted_asc=expects_asc,
        expects_sorted_desc=expects_desc,
        expects_unique_dedup=expects_uniq,
        expects_len_preserved=expects_preserved,
        expects_len_filtered=expects_filtered,
        expects_symmetric_2arg=expects_sym,
        expects_nonneg=expects_nonneg,
        expects_lowercase=expects_lower,
        expects_uppercase=expects_upper,
        allows_empty_or_zero=allows_empty,
    )


@dataclass(frozen=True)
class ProbeCase:
    """One deterministic domain-typed probe input generated from `pub_ios[0].args`."""

    role: str
    args: tuple[Any, ...]
    is_boundary: bool = False
    perturbed_arg_idx: int | None = None
    is_same_len_content: bool = False


def _sync_redundant_len(args: list[Any], redundant_len_idx: int | None) -> tuple[Any, ...]:
    if redundant_len_idx is not None and 0 < redundant_len_idx < len(args) and isinstance(args[0], (list, tuple, str)):
        args[redundant_len_idx] = len(args[0])
    return tuple(args)


def _mutate_single_value(val: Any, mode: str) -> Any:
    """Apply a specific typed mutation `mode` to a single argument value."""
    if isinstance(val, type):
        return str if val is int else int
    if isinstance(val, bool):
        return not val
    if isinstance(val, int):
        if mode == "scale_10x":
            return val * 10 if val != 0 else 20
        if mode == "parity_flip":
            return val + 1 if val >= 0 else val - 1
        if mode == "prime":
            return 7 if val != 7 else 11
        if mode == "odd_composite":
            return 15 if val != 15 else 9
        if mode == "even_composite":
            return 12 if val != 12 else 18
        if mode == "small_pos":
            return 3 if val != 3 else 5
        if mode == "boundary_zero":
            return 0
        if mode == "boundary_one":
            return 1
        return val + 4
    if isinstance(val, float):
        if mode == "scale_10x":
            return val * 10.0 if val != 0.0 else 12.5
        if mode == "parity_flip":
            return val + 1.5
        if mode == "small_pos":
            return 2.5 if val != 2.5 else 3.75
        if mode == "boundary_zero":
            return 0.0
        return val + 2.25
    if isinstance(val, str):
        if mode == "same_len_uniform":
            ch = "q" if (not val or val[0] != "q") else "z"
            return ch * max(1, len(val))
        if mode == "same_len_alt":
            n = max(1, len(val))
            return "".join("m" if i % 2 == 0 else "k" for i in range(n))
        if mode == "reverse_unsorted":
            return val[::-1] if len(val) > 1 and val[::-1] != val else (val + "ba")
        if mode == "inject_dup":
            return (val + val[:2]) if val else "aabb"
        if mode == "case_ws_punct":
            return (val.swapcase() + " test") if val else "Abc xyz"
        if mode == "distinct_alpha":
            return "xyzpq" if val != "xyzpq" else "mnkrt"
        if mode == "boundary_empty":
            return ""
        return val + "z"
    if isinstance(val, (list, tuple)):
        is_tup = isinstance(val, tuple)
        ctor = tuple if is_tup else list
        if not val:
            return ctor([2, 5, 3]) if mode != "boundary_empty" else ctor()
        first = val[0]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            if mode == "same_len_uniform":
                fill_v = 7 if any(x != 7 for x in val) else 3
                return ctor(fill_v for _ in val)
            if mode == "same_len_alt":
                return ctor((2 if i % 2 == 0 else 9) for i in range(len(val)))
            if mode == "scale_10x":
                return ctor(x * 10 if x != 0 else 10 for x in val)
            if mode == "reverse_unsorted":
                rev = list(reversed(val))
                if rev == list(val):
                    rev = [val[-1] + 5] + list(val) + [val[0] - 2]
                return ctor(rev)
            if mode == "inject_dup":
                return ctor(list(val) + [val[0], val[-1]])
            if mode == "parity_flip":
                return ctor((int(x) + 1) for x in val)
            if mode == "neg_and_zero":
                return ctor([-5, 0, 4, 9, -2])
            if mode == "all_odd_pos":
                return ctor([3, 11, 7, 15])
            if mode == "boundary_empty":
                return ctor()
            return ctor(x + 3 for x in val)
        if all(isinstance(x, str) for x in val):
            if mode == "same_len_uniform":
                return ctor("qq" for _ in val)
            if mode == "reverse_unsorted":
                return ctor(list(reversed(val)) + ["zeta", "alpha"])
            if mode == "inject_dup":
                return ctor(list(val) + [val[0]])
            if mode == "case_ws_punct":
                return ctor([s.swapcase() for s in val] + ["ab", "abcd"])
            if mode == "boundary_empty":
                return ctor()
            return ctor([s + "x" for s in val])
        if all(isinstance(x, (list, tuple)) for x in val):
            sub_ctor = tuple if isinstance(first, tuple) else list
            if mode in ("same_len_uniform", "same_len_alt", "scale_10x"):
                return ctor(_mutate_single_value(sub, mode) for sub in val)
            if mode == "nonsquare_matrix" and all(all(isinstance(e, (int, float)) for e in r) for r in val):
                w = max(2, len(first))
                r1 = sub_ctor(i + 2 for i in range(w))
                r2 = sub_ctor((i + 1) * 3 for i in range(w))
                return ctor([r1, r2]) if len(val) != 2 else ctor([r1, r2, r1])
            if mode == "reverse_unsorted":
                return ctor(reversed(val))
            if mode == "inject_dup":
                return ctor(list(val) + [copy.deepcopy(first)])
            if mode == "boundary_empty":
                return ctor()
            return ctor(list(reversed(val)))
        if mode == "reverse_unsorted":
            return ctor(reversed(val))
        if mode == "inject_dup":
            return ctor(list(val) + [copy.deepcopy(first)])
        if mode == "boundary_empty":
            return ctor()
        return ctor(list(val))
    if isinstance(val, dict):
        if mode == "boundary_empty":
            return {}
        d = copy.deepcopy(val)
        if d:
            k0 = next(iter(d))
            v0 = d[k0]
            new_k = (k0 + "_p") if isinstance(k0, str) else (k0 + 99 if isinstance(k0, int) else "_p")
            d[new_k] = (v0 * 2 + 1) if isinstance(v0, (int, float)) and not isinstance(v0, bool) else v0
        else:
            d["a"] = 1
        return d
    if isinstance(val, set):
        if mode == "boundary_empty":
            return set()
        s = set(val)
        s.add(97 if all(isinstance(x, int) for x in s) else "probe")
        return s
    return copy.deepcopy(val)


def generate_probe_inputs(
    task: PublicSynthesisTask,
    redundant_len_idx: int | None,
    *,
    max_probes: int = 18,
) -> list[ProbeCase]:
    """Deterministically generate domain-typed probe inputs `x*` from `task.public_examples[0]`."""
    if not task.public_examples:
        return []
    base_args = list(task.public_examples[0].args)
    arity = len(base_args)
    if arity == 0:
        return []

    probes: list[ProbeCase] = []
    seen_reprs: set[str] = {repr(ex.args) for ex in task.public_examples}

    def _add_probe(
        role: str,
        raw_args: list[Any],
        *,
        is_boundary: bool = False,
        pert_idx: int | None = None,
        same_len_content: bool = False,
    ) -> None:
        if len(probes) >= max_probes:
            return
        synced = _sync_redundant_len(list(raw_args), redundant_len_idx)
        key = repr(synced)
        if key not in seen_reprs:
            seen_reprs.add(key)
            probes.append(
                ProbeCase(
                    role=role,
                    args=synced,
                    is_boundary=is_boundary,
                    perturbed_arg_idx=pert_idx,
                    is_same_len_content=same_len_content,
                )
            )

    a0 = base_args[0]

    # 1. Same-length content-change probes (catches length-only cheats like `len(a0) ^ len(a1)` or `len(a0) % 10`!)
    if any(isinstance(a, (list, tuple, str)) and len(a) > 0 for a in base_args):
        sl_u = [
            _mutate_single_value(a, "same_len_uniform") if isinstance(a, (list, tuple, str)) else copy.deepcopy(a)
            for a in base_args
        ]
        _add_probe("same_len_uniform", sl_u, pert_idx=0, same_len_content=True)
        sl_a = [
            _mutate_single_value(a, "same_len_alt") if isinstance(a, (list, tuple, str)) else copy.deepcopy(a)
            for a in base_args
        ]
        _add_probe("same_len_alt", sl_a, pert_idx=0, same_len_content=True)

    # 2. Per-argument sensitivity probes (perturb ONLY arg j for each non-redundant parameter j!)
    for j in range(arity):
        if redundant_len_idx is not None and j == redundant_len_idx:
            continue
        mut_a = copy.deepcopy(base_args)
        mut_a[j] = _mutate_single_value(
            base_args[j],
            "same_len_uniform" if isinstance(base_args[j], str) and len(base_args[j]) == 1 else "parity_flip",
        )
        _add_probe(f"arg_sens_{j}_a", mut_a, pert_idx=j)
        mut_b = copy.deepcopy(base_args)
        mut_b[j] = _mutate_single_value(
            base_args[j],
            "small_pos" if isinstance(base_args[j], (int, float)) else "reverse_unsorted",
        )
        _add_probe(f"arg_sens_{j}_b", mut_b, pert_idx=j)

    # 3. Value-scaling probe (`10x` — scale all same-domain numeric args together!)
    if isinstance(a0, (int, float, list, tuple)) and not isinstance(a0, bool):
        sc_args = copy.deepcopy(base_args)
        sc_args[0] = _mutate_single_value(a0, "scale_10x")
        if isinstance(a0, (int, float)):
            for j in range(1, arity):
                if (redundant_len_idx is None or j != redundant_len_idx) and isinstance(base_args[j], (int, float)) and not isinstance(base_args[j], bool):
                    sc_args[j] = _mutate_single_value(base_args[j], "scale_10x")
        _add_probe("scale_10x", sc_args, pert_idx=0)

    # 4. Sequence / string / integer structural probes
    if isinstance(a0, (list, tuple)):
        for mode in ("reverse_unsorted", "inject_dup", "all_odd_pos", "neg_and_zero", "nonsquare_matrix"):
            m_args = copy.deepcopy(base_args)
            m_args[0] = _mutate_single_value(a0, mode)
            _add_probe(mode, m_args, pert_idx=0)
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a0):
            odd_len_args = copy.deepcopy(base_args)
            odd_len_args[0] = (2, 3, 5) if isinstance(a0, tuple) else [2, 3, 5]
            _add_probe("odd_len_pos", odd_len_args, pert_idx=0)
    elif isinstance(a0, str):
        for mode in ("reverse_unsorted", "inject_dup", "case_ws_punct", "distinct_alpha"):
            m_args = copy.deepcopy(base_args)
            m_args[0] = _mutate_single_value(a0, mode)
            _add_probe(mode, m_args, pert_idx=0)
        if arity == 2 and isinstance(base_args[1], str):
            _add_probe("str_pair_anagram", ["aab", "aba"])
            _add_probe("str_pair_non_anagram", ["abc", "xyz"])
    elif isinstance(a0, int) and not isinstance(a0, bool):
        for mode in ("prime", "odd_composite", "even_composite", "boundary_one"):
            m_args = copy.deepcopy(base_args)
            m_args[0] = _mutate_single_value(a0, mode)
            _add_probe(mode, m_args, is_boundary=(mode == "boundary_one"), pert_idx=0)

    # 5. 2-arg symmetry / commutativity swap probe
    if arity == 2 and redundant_len_idx is None and type(base_args[0]) is type(base_args[1]):
        if base_args[0] != base_args[1]:
            _add_probe("arg_swap", [copy.deepcopy(base_args[1]), copy.deepcopy(base_args[0])])
        else:
            p0 = _mutate_single_value(base_args[0], "small_pos")
            _add_probe("arg_swap_pair_a", [p0, copy.deepcopy(base_args[1])])
            _add_probe("arg_swap_pair_b", [copy.deepcopy(base_args[1]), p0])

    # 6. Targeted Regex Disambiguation Probes when expected is a match/no-match status!
    if isinstance(task.public_examples[0].expected, str) and task.public_examples[0].expected in (
        "Found a match!",
        "Not matched!",
    ) and isinstance(a0, str):
        for r_role, r_str in (
            ("re_upper_only", "A"),
            ("re_upper_lower", "Aa"),
            ("re_ab1", "ab"),
            ("re_ab3", "abbb"),
            ("re_start_a_no_b", "azzz"),
            ("re_start_a_end_b", "axxb"),
            ("re_under", "a_b"),
            ("re_mid_z", "azb"),
            ("re_edge_z", "zabc"),
        ):
            r_args = copy.deepcopy(base_args)
            r_args[0] = r_str
            _add_probe(r_role, r_args, pert_idx=0)

    # 7. Targeted Boolean Discrimination Probes (defeats tautologies like `all(bool(x)...)`!)
    if isinstance(task.public_examples[0].expected, bool):
        if isinstance(a0, (list, tuple)) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a0):
            ctor_b = tuple if isinstance(a0, tuple) else list
            for b_role, b_seq in (
                ("bool_sorted_asc", [1, 2, 5, 9]),
                ("bool_sorted_desc", [9, 5, 2, 1]),
                ("bool_unsorted", [3, 1, 4, 2]),
                ("bool_all_eq", [5, 5, 5, 5]),
                ("bool_has_neg", [-2, 1, 3]),
            ):
                b_args = copy.deepcopy(base_args)
                b_args[0] = ctor_b(b_seq)
                _add_probe(b_role, b_args, pert_idx=0)
        elif isinstance(a0, str):
            for b_role, b_str in (
                ("bool_pal", "aba"),
                ("bool_nonpal", "abc"),
                ("bool_all_same", "aaaa"),
                ("bool_digits", "12345"),
                ("bool_mixed", "Ab1_!"),
            ):
                b_args = copy.deepcopy(base_args)
                b_args[0] = b_str
                _add_probe(b_role, b_args, pert_idx=0)
        elif arity == 3 and all(isinstance(x, int) and not isinstance(x, bool) for x in base_args):
            _add_probe("bool_tri_eq", [3, 3, 3])
            _add_probe("bool_tri_iso", [3, 3, 5])
            _add_probe("bool_tri_sca", [3, 4, 5])
            _add_probe("bool_tri_bad", [1, 2, 10])
        elif isinstance(a0, int) and not isinstance(a0, bool):
            for b_role, b_int in (("bool_neg_int", -4), ("bool_pow2", 16), ("bool_odd_sq", 9)):
                b_args = copy.deepcopy(base_args)
                b_args[0] = b_int
                _add_probe(b_role, b_args, pert_idx=0)

    # 7. Boundary empty / zero probe
    if isinstance(a0, (list, tuple, str, dict, set)):
        b_args = copy.deepcopy(base_args)
        b_args[0] = _mutate_single_value(a0, "boundary_empty")
        _add_probe("boundary_empty", b_args, is_boundary=True)
    elif isinstance(a0, int) and not isinstance(a0, bool):
        b_args = copy.deepcopy(base_args)
        b_args[0] = 0
        _add_probe("boundary_zero", b_args, is_boundary=True)

    return probes[: max(max_probes, 22)]


@dataclass
class CandidateProbeReport:
    """Execution profile of one public-passing candidate across all disagreement probes."""

    candidate: SynthesizedCandidate
    fn: Callable[..., Any]
    cues: tuple[str, ...] = ()
    probe_outputs: list[tuple[str, Any, str]] = field(default_factory=list)
    core_crash_rate: float = 0.0
    type_mismatch_rate: float = 0.0
    is_constant_collapse: bool = False
    is_input_echo: bool = False
    is_len_only_shortcut: bool = False
    empirical_arg_sensitivity: float = 1.0
    idf_alignment_bonus: float = 0.0
    exotic_op_penalty: float = 0.0
    postcondition_score: float = 0.0
    tournament_wins: float = 0.0
    final_tournament_score: float = 0.0


def _type_family_compatible(expected_ret_type: str, actual_val: Any, code: str = "") -> bool:
    """Strict runtime return-type invariance across probes (rejects `float` when `int` is expected,
    while allowing intentional `None` sentinel returns from search/find functions!).
    """
    if actual_val is None:
        if expected_ret_type in {"none", "any", "int"}:
            return True
        if expected_ret_type != "bool" and ("None" in code or "re.search" in code or ".find(" in code):
            return True
        return False
    if expected_ret_type == "int":
        return type(actual_val) is int
    if expected_ret_type == "bool":
        return type(actual_val) is bool
    obs = infer_value_type(actual_val)
    if expected_ret_type in {"float", "num"}:
        return obs in {"int", "float"}
    if expected_ret_type == "str":
        return obs == "str"
    if expected_ret_type.startswith("list"):
        return obs.startswith("list")
    if expected_ret_type.startswith("tuple"):
        return obs.startswith("tuple")
    if expected_ret_type == "dict":
        return obs == "dict"
    if expected_ret_type == "set":
        return obs == "set"
    return True


def _unprompted_exotic_operator_penalty(code: str, prompt_lemmas: frozenset[str]) -> float:
    """Penalize candidates that synthesize exotic operators (`^`, `% 10`, `% 2`, `bin().count('1')`)
    completely unsupported by the natural-language task prompt.
    """
    pen = 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0

    has_bitxor = any(isinstance(n, ast.BitXor) for n in ast.walk(tree))
    if has_bitxor and not bool(
        prompt_lemmas & {"xor", "bit", "bitwise", "toggle", "hamming", "dissimilar", "symmetric", "difference", "differ"}
    ):
        pen += 1.05

    if "% 10" in code and not bool(prompt_lemmas & {"digit", "last", "unit", "10", "decimal", "palindrome", "reverse", "armstrong"}):
        pen += 0.90

    if ("% 2 == 0" in code or "% 2 != 0" in code or "% 2" in code) and not bool(
        prompt_lemmas
        & {
            "even", "odd", "parity", "divisible", "2", "half", "alternate",
            "bisect", "binary", "bit", "prime", "factor", "divisor", "median", "palindrome",
        }
    ):
        pen += 0.75

    if ".count('1')" in code and "bin(" in code and not bool(
        prompt_lemmas & {"bit", "binary", "set", "one", "1", "hamming", "weight", "parity"}
    ):
        pen += 0.95

    return pen


_GENERIC_CUE_WORDS: frozenset[str] = frozenset(
    {
        "list", "tuple", "string", "number", "numbers", "array", "element", "elements",
        "check", "find", "given", "python", "function", "write", "return", "value", "values",
        "integer", "integers", "character", "characters", "item", "items", "input", "output",
        "set", "dict", "dictionary", "sequence", "pair", "pairs", "data",
    }
)


def _s23_code_concept_tokens(code: str) -> set[str]:
    """Enrich static concept tokens for synthesized Python expressions (especially `oe_bottom_up`)."""
    toks = set(extract_code_concept_tokens(code))
    if "% 2 != 0" in code or "% 2 == 1" in code:
        toks.update({"odd", "parity"})
    if "% 2 == 0" in code:
        toks.update({"even", "parity", "divisible"})
    if ".islower()" in code:
        toks.update({"lower", "lowercase"})
    if ".isupper()" in code:
        toks.update({"upper", "uppercase"})
    if ".isdigit()" in code:
        toks.update({"digit", "digits", "number", "numeric"})
    if ".endswith(" in code:
        toks.update({"end", "ends", "ending", "suffix"})
    if ".startswith(" in code:
        toks.update({"start", "starts", "starting", "begin", "prefix"})
    if ".count(" in code:
        toks.update({"count", "occurrences", "occurrence", "frequency", "times"})
    if ".replace(" in code:
        toks.update({"replace", "remove", "substitute"})
    if " is None" in code or " is not None" in code:
        toks.update({"none", "null", "empty"})
    if "max(" in code:
        toks.update({"max", "maximum", "largest", "biggest", "highest", "longest"})
    if "min(" in code:
        toks.update({"min", "minimum", "smallest", "lowest", "shortest"})
    if "math.prod(" in code:
        toks.update({"product", "multiply", "multiplication"})
    if "a <= b" in code or "sorted(" in code:
        toks.update({"sort", "sorted", "increasing", "ascending", "heap"})
    if "a >= b" in code or "reverse=True" in code:
        toks.update({"decreasing", "descending", "reverse"})
    if "sum(" in code:
        toks.update({"sum", "total"})
    if "Counter(" in code:
        toks.update({"frequency", "count", "occurrence", "common"})
    if "math.gcd(" in code:
        toks.update({"gcd", "divisor", "common"})
    if "math.lcm(" in code:
        toks.update({"lcm", "multiple"})
    if "str(abs(" in code and "int(c)" in code:
        toks.update({"digit", "digits", "sum"})
    return toks


def _regex_prompt_alignment(code: str, prompt_text: str, prompt_lemmas: frozenset[str]) -> float:
    """Score regex pattern fidelity against natural-language regex prompt specifications."""
    if "re." not in code:
        return 0.0
    m = re.search(r"""re\.(?:search|match|fullmatch|findall|sub)\(\s*r?(['"])(.*?)\1""", code)
    if not m:
        return 0.0
    pat = m.group(2)
    low = prompt_text.lower()
    score = 0.0
    if "upper" in low and "lower" in low:
        if "[A-Z]" in pat and "[a-z]" in pat:
            score += 0.95
        elif "[A-Z]" in pat or "[a-z]" in pat:
            score -= 0.40
    if "underscore" in low:
        score += 0.85 if "_" in pat else -0.55
    if ("middle" in low or "not at the start" in low) and "z" in low:
        score += 0.95 if "\\Bz\\B" in pat or "Bz" in pat else -0.45
    if ("three" in low or "3" in low) and ("b" in low or "followed" in low):
        score += 0.90 if ("{3}" in pat or "bbb" in pat) else -0.45
    if ("two to three" in low or "2 to 3" in low or "two or three" in low):
        score += 0.90 if "{2,3}" in pat else -0.45
    if ("starts with" in low or "starting with" in low or "beginning" in low) and ("end" in low or "ending" in low):
        if ("a" in low and "b" in low) and ("a" in pat and "b$" in pat):
            score += 0.95
        elif "b$" not in pat:
            score -= 0.45
    if "zero or more" in low:
        score += 0.70 if "*" in pat else -0.40
    elif "one or more" in low:
        score += 0.70 if "+" in pat else -0.40
    if "only upper" in low or ("upper" in low and "lower" in low and "number" in low and "underscore" in low):
        if "A-Za-z0-9_" in pat or "a-zA-Z0-9_" in pat or "\\w" in pat:
            score += 0.75
    return score


def _unprompted_magic_constant_penalty(
    code: str,
    origin: str,
    prompt_text: str,
    prompt_lemmas: frozenset[str],
) -> float:
    """Penalize bottom-up synthesized expressions that overfit 1-example tasks via hardcoded magic ints."""
    if not origin.startswith("oe_bottom_up"):
        return 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    allowed: set[int] = {-1, 0, 1}
    for m in re.finditer(r"(?<![A-Za-z0-9_])(-?\d+)(?![A-Za-z0-9_])", prompt_text):
        try:
            allowed.add(int(m.group(1)))
        except ValueError:
            pass
    for w in prompt_lemmas:
        if w.isdigit():
            allowed.add(int(w))
    if prompt_lemmas & {"even", "odd", "half", "pair", "two", "second", "square", "binary", "bit", "double"}:
        allowed.add(2)
    if prompt_lemmas & {"three", "third", "cube", "triple"}:
        allowed.add(3)
    if prompt_lemmas & {"digit", "decimal", "ten", "tenth"}:
        allowed.add(10)
    magic_vals: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            v = int(node.value)
            if abs(v) >= 2 and v not in allowed:
                magic_vals.add(v)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
            v = -int(node.operand.value)
            if abs(v) >= 2 and v not in allowed:
                magic_vals.add(v)
    return min(1.80, 0.65 * len(magic_vals))


def _is_sorted_seq(seq: Any, *, reverse: bool = False) -> bool:
    if not isinstance(seq, (list, tuple)) or len(seq) < 2:
        return True
    try:
        if reverse:
            return all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
        return all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    except TypeError:
        return False


def run_disagreement_tournament(
    candidates: Sequence[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]],
    task: PublicSynthesisTask,
    prop_sig: PropertySignature,
    redundant_len_idx: int | None,
    token_idf: Mapping[str, float] | None = None,
) -> tuple[list[CandidateProbeReport], dict[str, Any]]:
    """Probe all public-passing candidates on domain mutations `x*` and rank via tournament voting."""
    if not candidates:
        return ([], {"probes_generated": 0, "distinguishing_probes": 0, "equivalence_classes": 0})

    if len(candidates) == 1:
        only_c, only_fn, only_cues = candidates[0]
        rep = CandidateProbeReport(
            candidate=only_c,
            fn=only_fn,
            cues=only_cues,
            final_tournament_score=only_c.combined_score,
        )
        return ([rep], {"probes_generated": 0, "distinguishing_probes": 0, "equivalence_classes": 1})

    post = parse_prompt_postconditions(task, prop_sig)
    probes = generate_probe_inputs(task, redundant_len_idx)
    ex0 = task.public_examples[0]
    ex0_out_repr = repr(ex0.expected)

    reports: list[CandidateProbeReport] = [
        CandidateProbeReport(candidate=c, fn=fn, cues=cues) for c, fn, cues in candidates
    ]

    # Compute IDF-weighted domain alignment & unprompted exotic-operator penalty
    idf_map = token_idf or {}
    q_lems = post.lemmas
    multi_ex_scale = 0.20 if len(task.public_examples) >= 2 else 1.0
    for rep in reports:
        code_concepts = _s23_code_concept_tokens(rep.candidate.code)
        if rep.candidate.origin.startswith("mbpp_train_mined"):
            # Guard against generic prompt-word inflation on retrieved training programs!
            rare_cue_lems = (
                (set(s15_normalized_lemmas(" ".join(rep.cues))) | set(rep.cues))
                - _GENERIC_CUE_WORDS
            )
            cand_lems = rare_cue_lems | code_concepts
        else:
            cand_lems = set(s15_normalized_lemmas(" ".join(rep.cues))) | set(rep.cues) | code_concepts
        matched = q_lems & cand_lems
        high_idf_sum = sum(idf_map.get(tok, 1.8) for tok in matched if idf_map.get(tok, 1.8) >= 2.0)
        direct_code_hits = (q_lems & code_concepts) - _GENERIC_CUE_WORDS
        code_hit_bonus = min(0.65, 0.32 * len(direct_code_hits)) if rep.candidate.origin.startswith(("oe_bottom_up", "s23_sketch", "s23_stitch")) else 0.0
        rep.idf_alignment_bonus = min(1.85, 0.24 * high_idf_sum) + code_hit_bonus + _regex_prompt_alignment(
            rep.candidate.code, task.prompt_text, q_lems
        )
        rep.exotic_op_penalty = multi_ex_scale * (
            _unprompted_exotic_operator_penalty(rep.candidate.code, q_lems)
            + _unprompted_magic_constant_penalty(
                rep.candidate.code, rep.candidate.origin, task.prompt_text, q_lems
            )
        )

    # 1. Execute every candidate across every probe in the step-bounded sandbox
    same_len_indices = [
        idx for idx, pr in enumerate(probes)
        if pr.is_same_len_content and pr.args != ex0.args
    ]

    for rep in reports:
        core_total = 0
        core_crashes = 0
        type_errs = 0
        ok_outputs: list[str] = [ex0_out_repr]
        echo_matches = 0
        ok_core_count = 0

        for pr in probes:
            if not pr.is_boundary:
                core_total += 1
            try:
                val = rep.fn(*copy.deepcopy(pr.args))
                if not _type_family_compatible(prop_sig.ret_type, val, rep.candidate.code):
                    rep.probe_outputs.append(("type_err", val, f"<TYPE_ERR:{type(val).__name__}>"))
                    if not pr.is_boundary:
                        type_errs += 1
                else:
                    r_str = repr(val)[:300]
                    rep.probe_outputs.append(("ok", val, r_str))
                    if not pr.is_boundary:
                        ok_core_count += 1
                        ok_outputs.append(r_str)
                        if any(type(val) is type(a) and val == a for a in pr.args):
                            echo_matches += 1
            except Exception:
                rep.probe_outputs.append(("err", None, "<ERR>"))
                if not pr.is_boundary:
                    core_crashes += 1

        rep.core_crash_rate = core_crashes / max(1, core_total)
        rep.type_mismatch_rate = type_errs / max(1, core_total)
        if len(task.public_examples) == 1 and ok_core_count >= 2:
            if prop_sig.ret_type == "bool":
                rep.is_constant_collapse = len(set(ok_outputs)) <= 1
            else:
                rep.is_constant_collapse = len(set(ok_outputs)) <= 1
        if ok_core_count >= 3 and echo_matches == ok_core_count and prop_sig.arity == 1:
            rep.is_input_echo = True

        # Check Length-Only Shortcut Cheat (completely invariant to element/char replacement at same length!)
        if len(task.public_examples) == 1 and same_len_indices and not post.expects_pure_container_len and prop_sig.ret_type != "bool":
            sl_ok = [rep.probe_outputs[i][2] for i in same_len_indices if rep.probe_outputs[i][0] == "ok"]
            if len(sl_ok) == len(same_len_indices) and all(r == ex0_out_repr for r in sl_ok):
                rep.is_len_only_shortcut = True

        # Empirical per-argument sensitivity check
        req_indices = [
            j for j in range(len(ex0.args)) if redundant_len_idx is None or j != redundant_len_idx
        ]
        if len(req_indices) >= 2:
            sensitive_args = 0
            for j in req_indices:
                j_probes = [idx_p for idx_p, pr in enumerate(probes) if pr.perturbed_arg_idx == j]
                if not j_probes:
                    sensitive_args += 1
                    continue
                if any(
                    rep.probe_outputs[idx_p][0] == "ok" and rep.probe_outputs[idx_p][2] != ex0_out_repr
                    for idx_p in j_probes
                ):
                    sensitive_args += 1
            rep.empirical_arg_sensitivity = sensitive_args / len(req_indices)
        else:
            rep.empirical_arg_sensitivity = 1.0

    any_non_len_shortcut = any(not rep.is_len_only_shortcut for rep in reports)
    any_non_const = any(not rep.is_constant_collapse for rep in reports)
    any_static_full_args = any(rep.candidate.arg_usage_ratio >= 0.99 for rep in reports)

    # 2. Count distinguishing probes & behavioral equivalence classes
    distinguishing_indices: list[int] = []
    for p_idx in range(len(probes)):
        ok_reprs = {rep.probe_outputs[p_idx][2] for rep in reports if rep.probe_outputs[p_idx][0] == "ok"}
        statuses = {rep.probe_outputs[p_idx][0] for rep in reports}
        if len(ok_reprs) > 1 or ("ok" in statuses and len(statuses) > 1):
            distinguishing_indices.append(p_idx)

    eq_classes = {tuple(o[2] for o in rep.probe_outputs) for rep in reports}
    any_core_clean = any(rep.core_crash_rate == 0.0 and rep.type_mismatch_rate == 0.0 for rep in reports)
    any_full_arg_sens = any(rep.empirical_arg_sensitivity >= 0.99 for rep in reports)

    # 3. Evaluate Prompt Structural Postconditions dynamically on probe executions
    probe_by_role: dict[str, int] = {pr.role: idx for idx, pr in enumerate(probes)}

    for rep in reports:
        pscore = 0.0

        if "scale_10x" in probe_by_role:
            sc_idx = probe_by_role["scale_10x"]
            st, _sc_val, sc_repr = rep.probe_outputs[sc_idx]
            if st == "ok":
                scaled_changed = sc_repr != ex0_out_repr
                if post.expects_value_or_agg:
                    pscore += 0.55 if scaled_changed else -0.75
                elif post.expects_count_or_index:
                    pscore += 0.45 if not scaled_changed else -0.45

        if post.expects_elem_of_input:
            elem_checks = 0
            elem_hits = 0
            for idx_p, pr in enumerate(probes):
                if pr.is_boundary or not isinstance(pr.args[0], (list, tuple)) or not pr.args[0]:
                    continue
                st, val, _ = rep.probe_outputs[idx_p]
                if st == "ok":
                    elem_checks += 1
                    if val in pr.args[0]:
                        elem_hits += 1
            if elem_checks > 0:
                ratio = elem_hits / elem_checks
                pscore += 0.70 * ratio - 0.70 * (1.0 - ratio)

        if (post.expects_sorted_asc or post.expects_sorted_desc) and "reverse_unsorted" in probe_by_role:
            u_idx = probe_by_role["reverse_unsorted"]
            st, u_val, _ = rep.probe_outputs[u_idx]
            if st == "ok" and isinstance(u_val, (list, tuple)) and len(u_val) >= 2:
                ok_sort = _is_sorted_seq(u_val, reverse=post.expects_sorted_desc)
                pscore += 0.65 if ok_sort else -0.80

        if post.expects_unique_dedup and "inject_dup" in probe_by_role:
            d_idx = probe_by_role["inject_dup"]
            st, d_val, _ = rep.probe_outputs[d_idx]
            if st == "ok" and isinstance(d_val, (list, tuple)):
                try:
                    is_uniq = len(d_val) == len(set(d_val))
                    pscore += 0.65 if is_uniq else -0.85
                except TypeError:
                    pass

        if post.expects_len_preserved or post.expects_len_filtered:
            pres_ok = 0
            filt_ok = 0
            checked = 0
            for idx_p, pr in enumerate(probes):
                if pr.is_boundary or not isinstance(pr.args[0], (list, tuple, str)):
                    continue
                st, val, _ = rep.probe_outputs[idx_p]
                if st == "ok" and isinstance(val, (list, tuple, str)):
                    checked += 1
                    if len(val) == len(pr.args[0]):
                        pres_ok += 1
                    if len(val) <= len(pr.args[0]):
                        filt_ok += 1
            if checked > 0:
                if post.expects_len_preserved:
                    pscore += 0.45 if pres_ok == checked else -0.40
                if post.expects_len_filtered:
                    pscore += 0.30 if filt_ok == checked else -0.55

        if post.expects_symmetric_2arg:
            if "arg_swap" in probe_by_role:
                sw_idx = probe_by_role["arg_swap"]
                st, sw_val, _ = rep.probe_outputs[sw_idx]
                if st == "ok":
                    pscore += 0.55 if outputs_match(sw_val, ex0.expected) else -0.65
            elif "arg_swap_pair_a" in probe_by_role and "arg_swap_pair_b" in probe_by_role:
                ia, ib = probe_by_role["arg_swap_pair_a"], probe_by_role["arg_swap_pair_b"]
                sta, va, _ = rep.probe_outputs[ia]
                stb, vb, _ = rep.probe_outputs[ib]
                if sta == "ok" and stb == "ok":
                    pscore += 0.55 if outputs_match(va, vb) else -0.65

        if "anagram" in post.lemmas or ("permutation" in post.lemmas and prop_sig.arity == 2):
            if "str_pair_anagram" in probe_by_role and "str_pair_non_anagram" in probe_by_role:
                ia = probe_by_role["str_pair_anagram"]
                in_a = probe_by_role["str_pair_non_anagram"]
                sta, va, _ = rep.probe_outputs[ia]
                stn, vn, _ = rep.probe_outputs[in_a]
                if sta == "ok" and va is True:
                    pscore += 0.60
                if stn == "ok" and vn is False:
                    pscore += 0.60

        if prop_sig.ret_type == "bool":
            # Dynamic boolean postconditions on discriminating domain probes!
            def _bprobe(role_name: str) -> bool | None:
                idx_b = probe_by_role.get(role_name)
                if idx_b is None:
                    return None
                st_b, val_b, _ = rep.probe_outputs[idx_b]
                return val_b if (st_b == "ok" and isinstance(val_b, bool)) else None

            if bool(post.lemmas & {"sorted", "sort", "increasing", "ascending", "issort"}) and not bool(
                post.lemmas & {"decreasing", "descending"}
            ):
                va = _bprobe("bool_sorted_asc")
                vu = _bprobe("bool_unsorted")
                if va is not None:
                    pscore += 0.85 if va is True else -0.95
                if vu is not None:
                    pscore += 0.85 if vu is False else -0.95
            elif bool(post.lemmas & {"decreasing", "descending"}) and not bool(
                post.lemmas & {"increasing", "ascending"}
            ):
                vd = _bprobe("bool_sorted_desc")
                vu = _bprobe("bool_unsorted")
                if vd is not None:
                    pscore += 0.85 if vd is True else -0.95
                if vu is not None:
                    pscore += 0.85 if vu is False else -0.95

            if "palindrome" in post.lemmas:
                vp = _bprobe("bool_pal")
                vn = _bprobe("bool_nonpal")
                if vp is not None:
                    pscore += 0.80 if vp is True else -0.90
                if vn is not None:
                    pscore += 0.80 if vn is False else -0.90

            if bool(post.lemmas & {"same", "identical"}) and prop_sig.arity == 1:
                vs = _bprobe("bool_all_same") if _bprobe("bool_all_same") is not None else _bprobe("bool_all_eq")
                vd = _bprobe("bool_nonpal") if _bprobe("bool_nonpal") is not None else _bprobe("bool_unsorted")
                if vs is not None:
                    pscore += 0.80 if vs is True else -0.90
                if vd is not None:
                    pscore += 0.80 if vd is False else -0.90

            if "equilateral" in post.lemmas:
                ve, vi, vs = _bprobe("bool_tri_eq"), _bprobe("bool_tri_iso"), _bprobe("bool_tri_sca")
                if ve is not None:
                    pscore += 0.85 if ve is True else -0.95
                if vi is not None:
                    pscore += 0.70 if vi is False else -0.80
                if vs is not None:
                    pscore += 0.70 if vs is False else -0.80
            elif "isosceles" in post.lemmas:
                vi, vs = _bprobe("bool_tri_iso"), _bprobe("bool_tri_sca")
                if vi is not None:
                    pscore += 0.85 if vi is True else -0.95
                if vs is not None:
                    pscore += 0.70 if vs is False else -0.80
            elif "scalene" in post.lemmas:
                ve, vi, vs = _bprobe("bool_tri_eq"), _bprobe("bool_tri_iso"), _bprobe("bool_tri_sca")
                if vs is not None:
                    pscore += 0.85 if vs is True else -0.95
                if ve is not None:
                    pscore += 0.70 if ve is False else -0.80
                if vi is not None:
                    pscore += 0.70 if vi is False else -0.80

        if post.expects_nonneg:
            neg_violations = 0
            for idx_p, pr in enumerate(probes):
                if pr.is_boundary:
                    continue
                if pr.role == "neg_and_zero" and not isinstance(ex0.args[0], (list, tuple)):
                    continue
                st, val, _ = rep.probe_outputs[idx_p]
                if st == "ok" and isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
                    neg_violations += 1
            if neg_violations > 0:
                pscore -= 0.70

        if post.expects_lowercase or post.expects_uppercase:
            for idx_p, pr in enumerate(probes):
                if pr.role == "case_ws_punct":
                    st, val, _ = rep.probe_outputs[idx_p]
                    if st == "ok" and isinstance(val, str) and any(c.isalpha() for c in val):
                        if post.expects_lowercase:
                            pscore += 0.50 if val == val.lower() else -0.50
                        if post.expects_uppercase:
                            pscore += 0.50 if val == val.upper() else -0.50

        # Numeric-key disambiguation for list-of-dicts top-k / sort tasks (e.g. 'price' vs 'name')
        if (
            isinstance(ex0.args[0], (list, tuple))
            and ex0.args[0]
            and isinstance(ex0.args[0][0], dict)
            and bool(post.lemmas & {"expensive", "cheap", "price", "cost", "value", "amount", "score", "highest", "lowest", "largest", "smallest"})
        ):
            d0 = ex0.args[0][0]
            num_keys = [k for k, v in d0.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            str_keys = [k for k, v in d0.items() if isinstance(v, str)]
            if num_keys and str_keys:
                uses_num_k = any(repr(k) in rep.candidate.code for k in num_keys)
                uses_str_k = any(repr(k) in rep.candidate.code for k in str_keys)
                if uses_num_k and not uses_str_k:
                    pscore += 0.55
                elif uses_str_k and not uses_num_k:
                    pscore -= 0.45

        for idx_p, pr in enumerate(probes):
            if pr.is_boundary:
                st, _val, _ = rep.probe_outputs[idx_p]
                if st == "ok":
                    pscore += 0.22 if post.allows_empty_or_zero else 0.06

        rep.postcondition_score = pscore

    # 4. Pairwise Disagreement Tournament across distinguishing probes
    n_cands = len(reports)
    for i in range(n_cands):
        ri = reports[i]
        wins = 0.0
        for j in range(n_cands):
            if i == j:
                continue
            rj = reports[j]
            pair_adv = 0.0
            for p_idx in distinguishing_indices:
                pr = probes[p_idx]
                if pr.is_boundary:
                    continue
                sti, vi, rstri = ri.probe_outputs[p_idx]
                stj, vj, rstrj = rj.probe_outputs[p_idx]
                if sti == "ok" and stj != "ok":
                    pair_adv += 1.0
                elif stj == "ok" and sti != "ok":
                    pair_adv -= 1.0
                elif sti == "ok" and stj == "ok" and rstri != rstrj:
                    if (
                        isinstance(vi, (int, float))
                        and isinstance(vj, (int, float))
                        and not isinstance(vi, bool)
                        and not isinstance(vj, bool)
                    ):
                        if post.expects_elem_of_input and isinstance(pr.args[0], (list, tuple)):
                            in_i = vi in pr.args[0]
                            in_j = vj in pr.args[0]
                            if in_i and not in_j:
                                pair_adv += 1.5
                            elif in_j and not in_i:
                                pair_adv -= 1.5
                            elif in_i and in_j:
                                if post.expects_max_polarity and vi > vj:
                                    pair_adv += 0.6
                                elif post.expects_min_polarity and vi < vj:
                                    pair_adv += 0.6
            if pair_adv > 0:
                wins += 1.0
            elif pair_adv == 0 and ri.postcondition_score > rj.postcondition_score:
                wins += 0.5
        ri.tournament_wins = wins / max(1, n_cands - 1)

    # 5. Final Tournament Voter Score
    for rep in reports:
        c = rep.candidate
        rob_pen = 0.0
        if any_core_clean:
            rob_pen += 3.20 * rep.core_crash_rate
            rob_pen += 2.60 * rep.type_mismatch_rate
        if "odd_len_pos" in probe_by_role and bool(post.lemmas & {"multiply", "product", "sum"}) and "negative" not in post.lemmas:
            oi = probe_by_role["odd_len_pos"]
            st_o, val_o, _ = rep.probe_outputs[oi]
            if st_o == "ok" and isinstance(val_o, (int, float)) and not isinstance(val_o, bool) and val_o < 0:
                rob_pen += 1.40
        if any_non_const and rep.is_constant_collapse:
            rob_pen += 2.15
        if rep.is_input_echo:
            rob_pen += 1.50
        if any_non_len_shortcut and rep.is_len_only_shortcut:
            rob_pen += 2.10
        if any_full_arg_sens and rep.empirical_arg_sensitivity < 0.99:
            rob_pen += 1.55 * (1.0 - rep.empirical_arg_sensitivity)
        if redundant_len_idx is None and prop_sig.arity >= 2 and any_static_full_args and c.arg_usage_ratio < 0.99:
            rob_pen += 2.25 * (1.0 - c.arg_usage_ratio)

        origin_prior = 0.0
        if "+cegis" in c.origin and "+cegis_guard" not in c.origin:
            origin_prior -= 0.45 * multi_ex_scale
        elif c.origin == "s23_sketch":
            origin_prior = 0.35 if rep.idf_alignment_bonus >= 0.45 else 0.15
        elif c.origin.startswith("s23_alg") or c.origin == "universal_combinator":
            origin_prior = 0.45 if rep.idf_alignment_bonus >= 0.70 else (-0.25 * multi_ex_scale)
        elif c.origin.startswith("s23_stitch") or c.origin.startswith("stitch"):
            origin_prior = 0.20
        elif c.origin.startswith("oe_bottom_up"):
            origin_prior = 0.22
        elif c.origin == "mbpp_train_mined" and c.ast_size > 45 and rep.idf_alignment_bonus < 0.40:
            origin_prior = -0.45 * multi_ex_scale

        mdl_bonus = 0.20 * max(0.0, 1.0 - (c.ast_size / 160.0))

        rep.final_tournament_score = (
            c.combined_score
            + (multi_ex_scale * rep.idf_alignment_bonus)
            + (multi_ex_scale * rep.postcondition_score)
            + (0.45 * multi_ex_scale * rep.tournament_wins)
            + (multi_ex_scale * origin_prior)
            + mdl_bonus
            - (multi_ex_scale * rob_pen)
            - rep.exotic_op_penalty
        )

    reports.sort(
        key=lambda r: (
            -round(r.final_tournament_score, 6),
            r.candidate.ast_size,
            r.candidate.code,
        )
    )
    meta = {
        "probes_generated": len(probes),
        "distinguishing_probes": len(distinguishing_indices),
        "equivalence_classes": len(eq_classes),
    }
    return (reports, meta)


def _instantiate_s23_skill(
    code: str,
    fn_token: str,
    arg_prefix: str,
    entry_point: str,
    arg_names: Sequence[str],
    *,
    swap_args: bool = False,
    drop_len_idx: int | None = None,
) -> str:
    """Alpha-rename a canonical skill (`_s18_fn` or `_s23_fn`) to target `entry_point(arg_names)`."""
    if drop_len_idx is not None:
        kept = [name for i, name in enumerate(arg_names) if i != drop_len_idx]
        inner = code.replace(fn_token, "_s23_inner")
        for i, name in enumerate(kept):
            inner = inner.replace(f"{arg_prefix}{i}", name)
        sig = ", ".join(arg_names)
        call = ", ".join(kept)
        return f"{inner}\ndef {entry_point}({sig}):\n    return _s23_inner({call})\n"

    if swap_args and len(arg_names) == 2:
        inner = code.replace(fn_token, "_s23_inner")
        for i in range(2):
            inner = inner.replace(f"{arg_prefix}{i}", f"_s23_p{i}")
        inner = inner.replace(f"def _s23_inner({arg_prefix}0, {arg_prefix}1)", "def _s23_inner(_s23_p0, _s23_p1)")
        sig = ", ".join(arg_names)
        return f"{inner}\ndef {entry_point}({sig}):\n    return _s23_inner({arg_names[1]}, {arg_names[0]})\n"

    out = code.replace(fn_token, entry_point)
    for i, name in enumerate(arg_names):
        out = out.replace(f"{arg_prefix}{i}", name)
    return out


class DisagreementGuidedSynthesizer:
    """Stage S23 Disagreement-Guided Program Synthesizer (`S18.2`)."""

    def __init__(
        self,
        *,
        enable_disagreement_tournament: bool = True,
        enable_expanded_schemas: bool = True,
        max_pool_k: int = 24,
        skill_eval_budget: int = 600,
        stitch_eval_budget: int = 420,
        oe_max_evals: int = 2200,
    ) -> None:
        self.enable_disagreement_tournament = bool(enable_disagreement_tournament)
        self.enable_expanded_schemas = bool(enable_expanded_schemas)
        self.max_pool_k = min(24, max(4, int(max_pool_k)))
        self.skill_eval_budget = int(skill_eval_budget)
        self.stitch_eval_budget = int(stitch_eval_budget)
        self.oe_max_evals = int(oe_max_evals)

        self.skills: list[tuple[ConcreteSkill, str, str]] = []
        self.stitch_learner = StitchHoleLearner(max_mined_abstractions=120, min_support=2)
        self.extra_stitch: list[StitchAbstraction] = (
            build_expanded_stitch_abstractions() if self.enable_expanded_schemas else []
        )
        self.oe_enumerator = QuotientEGraphBottomUpEnumerator(
            max_depth=2,
            max_eclasses=400 if self.enable_expanded_schemas else 340,
            max_evals=1800 if self.enable_expanded_schemas else 1500,
            max_solutions=12,
        )
        self._token_idf: dict[str, float] = {}
        self._compiled_cache: dict[str, Callable[..., Any] | None] = {}
        self._frozen = False
        self._init_base_and_expanded_skills()

    def _init_base_and_expanded_skills(self) -> None:
        self.skills = []
        for sid, arity, atypes, rtype, cues, code in _UNIVERSAL_ALGORITHMS:
            hv = encode_skill_hv(cues, arity, atypes, rtype)
            self.skills.append(
                (
                    ConcreteSkill(
                        skill_id=sid,
                        origin="universal_combinator",
                        arity=arity,
                        arg_types=atypes,
                        ret_type=rtype,
                        cue_tokens=cues,
                        canonical_code=code,
                        shard_hv=hv,
                        support_count=2,
                        ast_size=len(code) // 5,
                    ),
                    "_s18_fn",
                    "_s18_a",
                )
            )
        if self.enable_expanded_schemas:
            for sid, arity, atypes, rtype, cues, code in EXPANDED_ALGORITHMIC_SCHEMAS:
                hv = encode_skill_hv(cues, arity, atypes, rtype)
                self.skills.append(
                    (
                        ConcreteSkill(
                            skill_id=sid,
                            origin="s23_alg_schema",
                            arity=arity,
                            arg_types=atypes,
                            ret_type=rtype,
                            cue_tokens=cues,
                            canonical_code=code,
                            shard_hv=hv,
                            support_count=3,
                            ast_size=len(code) // 5,
                        ),
                        "_s23_fn",
                        "_s23_a",
                    )
                )
        if self.enable_expanded_schemas:
            mined_1h = mine_single_hole_train_abstractions(
                self.stitch_learner.concrete_train_programs,
                max_abstractions=80,
            )
            existing_tpls = {a.template_code for a in self.extra_stitch} | {
                a.template_code for a in self.stitch_learner.learned_abstractions
            }
            for ab in mined_1h:
                if ab.template_code not in existing_tpls:
                    self.extra_stitch.append(ab)
                    existing_tpls.add(ab.template_code)

        self._rebuild_idf_table()

    def _rebuild_idf_table(self) -> None:
        df: Counter[str] = Counter()
        n_docs = 0
        for sk, _, _ in self.skills:
            n_docs += 1
            lems = set(s15_normalized_lemmas(" ".join(sk.cue_tokens))) | set(sk.cue_tokens)
            for t in lems:
                df[t] += 1
        for ab in (
            list(self.stitch_learner.learned_abstractions)
            + list(self.stitch_learner.canonical_families)
            + list(self.extra_stitch)
        ):
            n_docs += 1
            lems = set(s15_normalized_lemmas(" ".join(ab.cue_tokens))) | set(ab.cue_tokens)
            for t in lems:
                df[t] += 1
        self._token_idf = {
            t: math.log(1.0 + (n_docs / (1.0 + cnt))) for t, cnt in df.items()
        }

    def _get_compiled(self, cache_key: str, code: str, entry: str, setup_code: str = "") -> Callable[..., Any] | None:
        if setup_code:
            return safe_exec_function(code, entry, setup_code)
        if cache_key not in self._compiled_cache:
            if len(self._compiled_cache) > 512:
                self._compiled_cache.clear()
            self._compiled_cache[cache_key] = safe_exec_function(code, entry)
        return self._compiled_cache[cache_key]

    def fit_train_library(self, train_examples: Sequence[TrainCodeExample]) -> dict[str, Any]:
        """Mine Stitch hole abstractions & concrete AST skills strictly from MBPP train (`511..974`)."""
        if self._frozen:
            raise RuntimeError("DisagreementGuidedSynthesizer is frozen")

        fit_stats = self.stitch_learner.fit(train_examples)
        seen_codes: set[str] = {sk.canonical_code for sk, _, _ in self.skills}
        added_concrete = 0
        for idx, cp in enumerate(self.stitch_learner.concrete_train_programs):
            if cp.canonical_code in seen_codes:
                continue
            hv = encode_skill_hv(cp.cue_tokens, cp.arity, cp.arg_types, cp.ret_type)
            self.skills.append(
                (
                    ConcreteSkill(
                        skill_id=f"train_ast_{idx:03d}",
                        origin="mbpp_train_mined",
                        arity=cp.arity,
                        arg_types=cp.arg_types,
                        ret_type=cp.ret_type,
                        cue_tokens=cp.cue_tokens,
                        canonical_code=cp.canonical_code,
                        shard_hv=hv,
                        support_count=1,
                        ast_size=cp.ast_size,
                    ),
                    "_s18_fn",
                    "_s18_a",
                )
            )
            seen_codes.add(cp.canonical_code)
            added_concrete += 1

        if self.enable_expanded_schemas:
            mined_1h = mine_single_hole_train_abstractions(
                self.stitch_learner.concrete_train_programs,
                max_abstractions=80,
            )
            existing_tpls = {a.template_code for a in self.extra_stitch} | {
                a.template_code for a in self.stitch_learner.learned_abstractions
            }
            for ab in mined_1h:
                if ab.template_code not in existing_tpls:
                    self.extra_stitch.append(ab)
                    existing_tpls.add(ab.template_code)

        self._rebuild_idf_table()

        return {
            "train_examples_seen": len(train_examples),
            "concrete_train_skills": added_concrete,
            "total_concrete_skills": len(self.skills),
            "mined_stitch_abstractions": len(self.stitch_learner.learned_abstractions),
            "canonical_stitch_families": len(self.stitch_learner.canonical_families) + len(self.extra_stitch),
            "expanded_alg_schemas": len(EXPANDED_ALGORITHMIC_SCHEMAS) if self.enable_expanded_schemas else 0,
            "stitch_mdl_stats": fit_stats,
            "mdl_bits": self.mdl_bits(),
        }

    def freeze(self) -> None:
        self._frozen = True

    def mdl_bits(self) -> int:
        payload: dict[str, Any] = {
            "concrete": [{"id": sk.skill_id, "code": sk.canonical_code} for sk, _, _ in self.skills],
            "stitch": [
                {"id": a.abstraction_id, "tpl": a.template_code}
                for a in (
                    list(self.stitch_learner.learned_abstractions)
                    + list(self.stitch_learner.canonical_families)
                    + list(self.extra_stitch)
                )
            ],
        }
        return compressed_bits(payload)

    def _rank_skills(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        target_arity: int,
        target_arg_types: Sequence[str],
    ) -> list[tuple[ConcreteSkill, str, str]]:
        compatible = []
        for item in self.skills:
            sk = item[0]
            if sk.arity != target_arity:
                continue
            # Hard arg-type incompatibility guard for curated typed schemas
            if sk.origin in {"s23_alg_schema", "universal_combinator"}:
                if any(
                    sa != "any" and ta != "any" and not types_compatible(sa, ta)
                    for sa, ta in zip(sk.arg_types, target_arg_types)
                ):
                    continue
            compatible.append(item)
        q_toks = set(s15_normalized_lemmas(task.prompt_text + " " + task.entry_point.replace("_", " "))) | set(
            prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " "))
        )
        q_idf_total = max(1.0, sum(self._token_idf.get(t, 1.5) for t in q_toks))
        scored: list[tuple[float, int, tuple[ConcreteSkill, str, str]]] = []
        for idx, item in enumerate(compatible):
            sk = item[0]
            sk_toks = set(sk.cue_tokens) | set(s15_normalized_lemmas(" ".join(sk.cue_tokens)))
            hv_sim = hamming_sim10240(prop_sig.task_hv, sk.shard_hv) / 10240.0
            ov = q_toks & sk_toks
            idf_recall = sum(self._token_idf.get(t, 1.5) for t in ov) / q_idf_total
            jac = len(ov) / max(1, len(q_toks | sk_toks))
            type_bonus = 0.0
            if sk.ret_type != "any" and prop_sig.ret_type != "any":
                type_bonus += 0.30 if types_compatible(sk.ret_type, prop_sig.ret_type) else -0.25
            for sa, ta in zip(sk.arg_types, target_arg_types):
                if sa != "any" and ta != "any":
                    type_bonus += 0.16 if types_compatible(sa, ta) else -0.18
            prior = 0.20 if sk.origin in {"universal_combinator", "s23_alg_schema"} else 0.05
            score = 1.65 * idf_recall + 0.80 * jac + 0.80 * hv_sim + type_bonus + prior
            scored.append((score, -idx, item))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [it for _, _, it in scored]

    def _rank_stitch(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
    ) -> list[StitchAbstraction]:
        pool = (
            list(self.stitch_learner.learned_abstractions)
            + list(self.stitch_learner.canonical_families)
            + list(self.extra_stitch)
        )
        compatible = [a for a in pool if a.arity == prop_sig.arity]
        q_toks = set(s15_normalized_lemmas(task.prompt_text + " " + task.entry_point.replace("_", " "))) | set(
            prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " "))
        )
        scored: list[tuple[float, int, StitchAbstraction]] = []
        for idx, ab in enumerate(compatible):
            ab_toks = set(ab.cue_tokens) | set(s15_normalized_lemmas(" ".join(ab.cue_tokens)))
            hv_sim = hamming_sim10240(prop_sig.task_hv, ab.shard_hv) / 10240.0
            tok_ov = len(q_toks & ab_toks) / max(1, len(q_toks | ab_toks))
            type_bonus = 0.0
            if ab.ret_type != "any" and prop_sig.ret_type != "any":
                type_bonus += 0.30 if types_compatible(ab.ret_type, prop_sig.ret_type) else -0.35
            for sa, ta in zip(ab.arg_types, prop_sig.arg_types):
                if sa != "any" and ta != "any":
                    type_bonus += 0.20 if types_compatible(sa, ta) else -0.30
            if "out_regex_status" in prop_sig.active_properties and "Found a match!" in ab.template_code:
                type_bonus += 1.20
            elif "regex" in prop_sig.pipeline_modes and any(h.hole_kind == "regex" for h in ab.holes):
                type_bonus += 0.45
            mdl_prior = min(0.25, ab.mdl_gain_bits / 1000.0)
            scored.append((1.45 * tok_ov + 0.80 * hv_sim + type_bonus + mdl_prior, -idx, ab))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [ab for _, _, ab in scored]

    def _eval_public_with_tol(
        self,
        fn: Callable[..., Any],
        examples: Sequence[PublicIOExample],
        float_tol: float,
    ) -> tuple[bool, list[Any]]:
        """Strict type-exact public I/O evaluation (rejects `float` `4.0` when `int` `4` is expected!)."""
        actuals: list[Any] = []
        for ex in examples:
            try:
                actual = fn(*copy.deepcopy(ex.args))
            except Exception:
                return (False, actuals)
            actuals.append(actual)
            if type(ex.expected) is int and type(actual) is not int:
                return (False, actuals)
            if not outputs_match(actual, ex.expected, float_tol=float_tol):
                return (False, actuals)
        return (True, actuals)

    def synthesize(self, task: PublicSynthesisTask, *, public_float_tol: float = 1e-5) -> dict[str, Any]:
        """Synthesize a Pass@1 Python function strictly from public spec + public I/O examples."""
        if not task.public_examples or not task.arg_names:
            return {
                "solved_public": False,
                "code": "",
                "evals": 0,
                "oe_merges": 0,
                "oe_eclasses": 0,
                "origin": "abstain_no_public_io",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }

        prop_sig = compute_property_signature(task, enable_properties=True)
        red_len_idx = (
            detect_any_redundant_len_arg(task)
            if self.enable_expanded_schemas
            else prop_sig.redundant_len_arg_idx
        )

        pool: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]] = []
        seen_codes: set[str] = set()
        near_misses: list[tuple[ConcreteSkill, str, str, Callable[..., Any], list[Any], bool, int | None]] = []
        evals = 0

        def _add_candidate(
            code: str,
            exec_fn: Callable[..., Any] | None,
            *,
            origin: str,
            skill_id: str,
            cues: Sequence[str] = (),
        ) -> None:
            if code in seen_codes:
                return
            fn_target = exec_fn if exec_fn is not None else safe_exec_function(code, task.entry_point, task.test_setup_code)
            if fn_target is None:
                return
            seen_codes.add(code)
            try:
                ast_sz = sum(1 for _ in ast.walk(ast.parse(code)))
            except SyntaxError:
                ast_sz = 120
            comb, p_align, p_score, a_ratio, non_deg = score_passing_candidate(
                code,
                fn_target,
                task,
                prop_sig,
                skill_cues=cues,
                origin=origin,
                enable_properties=True,
            )
            pool.append(
                (
                    SynthesizedCandidate(
                        code=code,
                        origin=origin,
                        skill_id=skill_id,
                        ast_size=ast_sz,
                        prompt_alignment=p_align,
                        property_score=p_score,
                        arg_usage_ratio=a_ratio,
                        non_degenerate=non_deg,
                        combined_score=comb,
                    ),
                    fn_target,
                    tuple(cues),
                )
            )

        # CHANNEL 1: Ranked Universal Combinators + S23 Schemas + Train Skills
        ranked_skills = self._rank_skills(task, prop_sig, prop_sig.arity, prop_sig.arg_types)
        for sk, fn_tok, arg_pref in ranked_skills[: self.skill_eval_budget]:
            evals += 1
            fn = self._get_compiled(sk.skill_id, sk.canonical_code, fn_tok, task.test_setup_code)
            if fn is None:
                continue
            ok, actuals = self._eval_public_with_tol(fn, task.public_examples, public_float_tol)
            if ok:
                cand_code = _instantiate_s23_skill(sk.canonical_code, fn_tok, arg_pref, task.entry_point, task.arg_names)
                _add_candidate(cand_code, None, origin=sk.origin, skill_id=sk.skill_id, cues=sk.cue_tokens)
            elif actuals and len(near_misses) < 24:
                near_misses.append((sk, fn_tok, arg_pref, fn, actuals, False, None))

            if prop_sig.arity == 2 and not ok:
                evals += 1
                swapped_fn = lambda a, b, _f=fn: _f(b, a)
                ok_sw, act_sw = self._eval_public_with_tol(swapped_fn, task.public_examples, public_float_tol)
                if ok_sw:
                    cand_code = _instantiate_s23_skill(
                        sk.canonical_code, fn_tok, arg_pref, task.entry_point, task.arg_names, swap_args=True
                    )
                    _add_candidate(cand_code, None, origin=f"{sk.origin}+argswap", skill_id=f"{sk.skill_id}:swap", cues=sk.cue_tokens)
                elif act_sw and len(near_misses) < 24:
                    near_misses.append((sk, fn_tok, arg_pref, swapped_fn, act_sw, True, None))

        if red_len_idx is not None and prop_sig.arity >= 2:
            reduced_types = tuple(t for i, t in enumerate(prop_sig.arg_types) if i != red_len_idx)
            ranked_red = self._rank_skills(task, prop_sig, prop_sig.arity - 1, reduced_types)
            for sk, fn_tok, arg_pref in ranked_red[:50]:
                evals += 1
                fn = self._get_compiled(sk.skill_id, sk.canonical_code, fn_tok, task.test_setup_code)
                if fn is None:
                    continue
                adapted_fn = lambda *args, _f=fn, _d=red_len_idx: _f(*(a for i, a in enumerate(args) if i != _d))
                ok, actuals = self._eval_public_with_tol(adapted_fn, task.public_examples, public_float_tol)
                if ok:
                    cand_code = _instantiate_s23_skill(
                        sk.canonical_code,
                        fn_tok,
                        arg_pref,
                        task.entry_point,
                        task.arg_names,
                        drop_len_idx=red_len_idx,
                    )
                    _add_candidate(
                        cand_code,
                        None,
                        origin=f"{sk.origin}+len_adapter",
                        skill_id=f"{sk.skill_id}:len_adapt",
                        cues=sk.cue_tokens,
                    )
                elif actuals and len(near_misses) < 28:
                    near_misses.append((sk, fn_tok, arg_pref, adapted_fn, actuals, False, red_len_idx))

        # CHANNEL 2: Stitch Hole Abstractions
        ranked_stitch = self._rank_stitch(task, prop_sig)
        canon_args = tuple(f"_s18_a{i}" for i in range(prop_sig.arity))
        stitch_evals = 0
        for ab in ranked_stitch[:44]:
            if stitch_evals >= self.stitch_eval_budget:
                break
            hole_lists: list[list[str]] = []
            for h in ab.holes:
                ext = extra_hole_fillers(h.hole_kind, task, prop_sig) if self.enable_expanded_schemas else None
                if ext is not None:
                    hole_lists.append(ext)
                else:
                    base_hl = _hole_value_candidates(h.hole_kind, task, prop_sig)
                    if self.enable_expanded_schemas and h.hole_kind == "pred":
                        base_hl = list(dict.fromkeys(base_hl + ["abs(x) < 100", "abs(x) >= 10", "x % 3 == 0"]))
                    hole_lists.append(base_hl)
            per_hole_cap = 16 if len(ab.holes) == 1 else 7
            capped_lists = [hl[:per_hole_cap] for hl in hole_lists]
            for combo in itertools.product(*capped_lists):
                if stitch_evals >= self.stitch_eval_budget:
                    break
                bindings = {h.hole_name: val for h, val in zip(ab.holes, combo)}
                cache_key = f"stitch23:{ab.abstraction_id}:{combo}"
                if not task.test_setup_code and cache_key in self._compiled_cache:
                    fn = self._compiled_cache[cache_key]
                else:
                    canon_code = instantiate_stitch_template(ab, bindings, "_s18_fn", canon_args)
                    fn = self._get_compiled(cache_key, canon_code, "_s18_fn", task.test_setup_code)
                if fn is None:
                    continue
                stitch_evals += 1
                evals += 1
                ok, actuals = self._eval_public_with_tol(fn, task.public_examples, public_float_tol)
                if ok:
                    cand_code = instantiate_stitch_template(ab, bindings, task.entry_point, task.arg_names)
                    _add_candidate(
                        cand_code,
                        None,
                        origin=ab.origin,
                        skill_id=f"{ab.abstraction_id}{combo}",
                        cues=ab.cue_tokens,
                    )
                elif actuals and len(near_misses) < 28:
                    canon_code = instantiate_stitch_template(ab, bindings, "_s18_fn", canon_args)
                    pseudo_sk = ConcreteSkill(
                        skill_id=f"{ab.abstraction_id}{combo}",
                        origin=ab.origin,
                        arity=ab.arity,
                        arg_types=ab.arg_types,
                        ret_type=ab.ret_type,
                        cue_tokens=ab.cue_tokens,
                        canonical_code=canon_code,
                        shard_hv=ab.shard_hv,
                    )
                    near_misses.append((pseudo_sk, "_s18_fn", "_s18_a", fn, actuals, False, None))

        # CHANNEL 2.5: Prompt-Guided Compositional Program Sketch Engine (S23!)
        if self.enable_expanded_schemas:
            q_lems_sk = frozenset(s15_normalized_lemmas(f"{task.prompt_text} {task.entry_point.replace('_', ' ')}"))
            sk_hits, sk_evals = generate_compositional_sketches(
                task,
                prop_sig,
                q_lems_sk,
                lambda f: self._eval_public_with_tol(f, task.public_examples, public_float_tol)[0],
                max_candidates=14,
            )
            evals += sk_evals
            for sk_code, sk_fn, sk_id, sk_cues in sk_hits:
                _add_candidate(sk_code, sk_fn, origin="s23_sketch", skill_id=sk_id, cues=sk_cues)

            # Also run Sketch Engine on C-style `len_adapter` stripped signature (e.g. `(arr, n)` -> `(arr,)`)!
            if red_len_idx is not None and prop_sig.arity >= 2:
                kept_names = tuple(n for i, n in enumerate(task.arg_names) if i != red_len_idx)
                kept_exs = tuple(
                    PublicIOExample(
                        args=tuple(a for i, a in enumerate(ex.args) if i != red_len_idx),
                        expected=ex.expected,
                    )
                    for ex in task.public_examples
                )
                sub_t = PublicSynthesisTask(
                    task_id=task.task_id,
                    benchmark_id=task.benchmark_id,
                    prompt_text=task.prompt_text,
                    entry_point="_s23_sk_inner",
                    arg_names=kept_names,
                    public_examples=kept_exs,
                    test_setup_code=task.test_setup_code,
                )
                sub_ps = compute_property_signature(sub_t, enable_properties=True)
                sk_hits_r, sk_evals_r = generate_compositional_sketches(
                    sub_t,
                    sub_ps,
                    q_lems_sk,
                    lambda f, _exs=kept_exs: self._eval_public_with_tol(f, _exs, public_float_tol)[0],
                    max_candidates=8,
                )
                evals += sk_evals_r
                sig_full = ", ".join(task.arg_names)
                call_kept = ", ".join(kept_names)
                for sk_code, _sk_fn, sk_id, sk_cues in sk_hits_r:
                    wrapped = f"{sk_code}\ndef {task.entry_point}({sig_full}):\n    return _s23_sk_inner({call_kept})\n"
                    _add_candidate(wrapped, None, origin="s23_sketch+len_adapter", skill_id=f"{sk_id}:len", cues=sk_cues)

            # Also run Sketch Engine on swapped 2-arg `(scalar, seq/dict)` -> `(seq/dict, scalar)`!
            if (
                prop_sig.arity == 2
                and red_len_idx is None
                and isinstance(task.public_examples[0].args[1], (list, tuple, dict, str))
                and not isinstance(task.public_examples[0].args[0], (list, tuple, dict))
            ):
                sw_names = (task.arg_names[1], task.arg_names[0])
                sw_exs = tuple(
                    PublicIOExample(args=(ex.args[1], ex.args[0]), expected=ex.expected)
                    for ex in task.public_examples
                )
                sub_sw = PublicSynthesisTask(
                    task_id=task.task_id,
                    benchmark_id=task.benchmark_id,
                    prompt_text=task.prompt_text,
                    entry_point="_s23_sk_sw",
                    arg_names=sw_names,
                    public_examples=sw_exs,
                    test_setup_code=task.test_setup_code,
                )
                sub_ps_sw = compute_property_signature(sub_sw, enable_properties=True)
                sk_hits_sw, sk_evals_sw = generate_compositional_sketches(
                    sub_sw,
                    sub_ps_sw,
                    q_lems_sk,
                    lambda f, _exs=sw_exs: self._eval_public_with_tol(f, _exs, public_float_tol)[0],
                    max_candidates=6,
                )
                evals += sk_evals_sw
                sig_full = ", ".join(task.arg_names)
                for sk_code, _sk_fn, sk_id, sk_cues in sk_hits_sw:
                    wrapped = f"{sk_code}\ndef {task.entry_point}({sig_full}):\n    return _s23_sk_sw({task.arg_names[1]}, {task.arg_names[0]})\n"
                    _add_candidate(wrapped, None, origin="s23_sketch+argswap", skill_id=f"{sk_id}:swap", cues=sk_cues)

        # CHANNEL 3: Typed Bottom-Up Quotient E-Graph OE Search
        oe_res = self.oe_enumerator.search(task, prop_sig, enable_property_guidance=True)
        evals += oe_res.evaluated_candidates
        oe_merges = oe_res.oe_merges
        oe_eclasses = oe_res.unique_eclasses
        for expr_code, imps, _cost in oe_res.solutions:
            cand_code = wrap_expr_as_function(expr_code, imps, task.entry_point, task.arg_names)
            fn = safe_exec_function(cand_code, task.entry_point, task.test_setup_code)
            if fn is not None and self._eval_public_with_tol(fn, task.public_examples, public_float_tol)[0]:
                oe_cues = tuple(_s23_code_concept_tokens(cand_code))
                _add_candidate(cand_code, fn, origin="oe_bottom_up", skill_id=expr_code[:48], cues=oe_cues)

        if oe_res.near_misses:
            for expr_code, imps, _cost, vals in oe_res.near_misses[:10]:
                if len(near_misses) >= 34:
                    break
                canon_expr = expr_code
                for idx_a, aname in enumerate(task.arg_names):
                    canon_expr = re.sub(rf"\b{re.escape(aname)}\b", f"_s18_a{idx_a}", canon_expr)
                canon_fn_code = wrap_expr_as_function(canon_expr, imps, "_s18_fn", canon_args)
                oe_fn = safe_exec_function(canon_fn_code, "_s18_fn", task.test_setup_code)
                if oe_fn is not None:
                    pseudo_sk = ConcreteSkill(
                        skill_id=f"oe:{expr_code[:36]}",
                        origin="oe_bottom_up",
                        arity=prop_sig.arity,
                        arg_types=prop_sig.arg_types,
                        ret_type=prop_sig.ret_type,
                        cue_tokens=(),
                        canonical_code=canon_fn_code,
                        shard_hv=0,
                    )
                    near_misses.append((pseudo_sk, "_s18_fn", "_s18_a", oe_fn, list(vals), False, None))

        # CHANNEL 4: Strict Monotone CEGIS & 2-Step Composition
        has_strong_direct = any(
            c.non_degenerate and c.arg_usage_ratio >= 0.5 and c.combined_score >= 0.70
            for c, _, _ in pool
        )
        evals += self._collect_cegis_and_compositions(
            near_misses,
            ranked_skills,
            task,
            prop_sig,
            pool,
            _add_candidate,
            public_float_tol,
            lightweight_only=has_strong_direct,
        )

        if not pool:
            return {
                "solved_public": False,
                "code": "",
                "evals": evals,
                "oe_merges": oe_merges,
                "oe_eclasses": oe_eclasses,
                "origin": "unsolved_abstained",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }

        capped_pool = self._select_diverse_top_k(pool, self.max_pool_k, task=task)

        if self.enable_disagreement_tournament:
            ranked_reports, dis_meta = run_disagreement_tournament(
                capped_pool,
                task,
                prop_sig,
                red_len_idx,
                token_idf=self._token_idf,
            )
            best_rep = ranked_reports[0]
            best = best_rep.candidate
            best_score = best_rep.final_tournament_score
        else:
            capped_pool.sort(key=lambda item: (-item[0].combined_score, item[0].ast_size, item[0].code))
            best = capped_pool[0][0]
            best_score = best.combined_score
            dis_meta = {
                "probes_generated": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": len(capped_pool),
            }

        return {
            "solved_public": True,
            "code": best.code,
            "evals": evals,
            "oe_merges": oe_merges,
            "oe_eclasses": oe_eclasses,
            "origin": best.origin,
            "skill_id": best.skill_id,
            "candidate_pool_size": len(capped_pool),
            "combined_score": round(best_score, 4),
            "distinguishing_probes": dis_meta["distinguishing_probes"],
            "equivalence_classes": dis_meta["equivalence_classes"],
            "resonator_factors": prop_sig.resonator_factors,
        }

    def _select_diverse_top_k(
        self,
        pool: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]],
        k: int,
        task: PublicSynthesisTask | None = None,
    ) -> list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]]:
        if len(pool) <= k:
            return list(pool)
        q_lems = (
            set(s15_normalized_lemmas(f"{task.prompt_text} {task.entry_point.replace('_', ' ')}"))
            if task is not None
            else set()
        )

        def _pre_score(item: tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]) -> float:
            c, _fn, cues = item
            sc = c.combined_score
            if q_lems and cues:
                c_lems = set(s15_normalized_lemmas(" ".join(cues))) | set(cues)
                ov = q_lems & c_lems
                sc += min(1.50, 0.22 * sum(self._token_idf.get(t, 1.5) for t in ov if self._token_idf.get(t, 1.5) >= 2.2))
            if c.origin.startswith("s23_alg"):
                sc += 0.35
            return sc

        ordered = sorted(pool, key=lambda p: (-_pre_score(p), p[0].ast_size, p[0].code))
        selected: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]] = []
        used_codes: set[str] = set()
        origin_counts: Counter[str] = Counter()

        for cand, fn, cues in ordered:
            bucket = cand.origin.split("+")[0]
            if origin_counts[bucket] < 6 and len(selected) < k:
                selected.append((cand, fn, cues))
                used_codes.add(cand.code)
                origin_counts[bucket] += 1

        for cand, fn, cues in ordered:
            if len(selected) >= k:
                break
            if cand.code not in used_codes:
                selected.append((cand, fn, cues))
                used_codes.add(cand.code)
        return selected

    def _collect_cegis_and_compositions(
        self,
        near_misses: Sequence[tuple[ConcreteSkill, str, str, Callable[..., Any], list[Any], bool, int | None]],
        ranked_skills: Sequence[tuple[ConcreteSkill, str, str]],
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        pool: Sequence[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]],
        add_fn: Callable[..., None],
        float_tol: float,
        *,
        lightweight_only: bool = False,
    ) -> int:
        evals = 0
        exp0 = task.public_examples[0].expected
        q_toks = set(prompt_tokens(task.prompt_text))

        status_pair: tuple[str, str] | None = None
        if isinstance(exp0, str):
            known_pairs = {
                "Found a match!": ("Found a match!", "Not matched!"),
                "Not matched!": ("Found a match!", "Not matched!"),
                "YES": ("YES", "NO"),
                "NO": ("YES", "NO"),
                "Yes": ("Yes", "No"),
                "No": ("Yes", "No"),
                "Linear Sequence": ("Linear Sequence", "Non Linear Sequence"),
                "Non Linear Sequence": ("Linear Sequence", "Non Linear Sequence"),
            }
            if exp0 in known_pairs:
                status_pair = known_pairs[exp0]

        for sk, fn_tok, arg_pref, fn, actuals, swapped, drop_idx in near_misses[:32]:
            if not actuals:
                continue
            first_actual = actuals[0]
            wraps: list[tuple[str, Callable[[Any], Any]]] = []

            if isinstance(exp0, tuple) and isinstance(first_actual, (list, set)):
                wraps.append(("tuple(_res)", tuple))
                wraps.append(("tuple(sorted(_res))", lambda r: tuple(sorted(r))))
            elif isinstance(exp0, list) and isinstance(first_actual, (tuple, set)):
                wraps.append(("list(_res)", list))
                wraps.append(("sorted(list(_res))", lambda r: sorted(list(r))))
            elif isinstance(exp0, set) and isinstance(first_actual, (list, tuple)):
                wraps.append(("set(_res)", set))
            elif isinstance(exp0, list) and isinstance(first_actual, list) and len(exp0) == len(first_actual):
                wraps.append(("sorted(_res)", sorted))
                wraps.append(("sorted(_res, reverse=True)", lambda r: sorted(r, reverse=True)))
                wraps.append(("_res[::-1]", lambda r: r[::-1]))
            elif isinstance(exp0, bool) and isinstance(first_actual, bool) and exp0 != first_actual:
                # Strict guard against 1-bit inversion false positives: require >= 2 public examples!
                if len(task.public_examples) >= 2:
                    wraps.append(("not _res", lambda r: not r))
            elif status_pair is not None and isinstance(first_actual, bool):
                pos_lbl, neg_lbl = status_pair
                if (exp0 == pos_lbl) == first_actual:
                    wraps.append((f"{pos_lbl!r} if _res else {neg_lbl!r}", lambda r, _p=pos_lbl, _n=neg_lbl: _p if r else _n))
            elif (
                isinstance(exp0, (int, float))
                and not isinstance(exp0, bool)
                and isinstance(first_actual, (int, float))
                and not isinstance(first_actual, bool)
            ):
                if abs(first_actual) == abs(exp0) and first_actual != exp0:
                    wraps.append(("abs(_res)", abs))
                    wraps.append(("-_res", lambda r: -r))
                if isinstance(exp0, int) and isinstance(first_actual, float) and first_actual.is_integer():
                    wraps.append(("int(_res)", int))
                elif isinstance(exp0, float) and isinstance(first_actual, float):
                    for nd in (1, 2, 3, 4):
                        if outputs_match(round(first_actual, nd), exp0, float_tol=float_tol):
                            wraps.append((f"round(_res, {nd})", lambda r, _n=nd: round(r, _n)))
                            break
                diff = exp0 - first_actual
                if isinstance(diff, int) and abs(diff) <= 2 and diff != 0:
                    if len(task.public_examples) >= 2 or (diff == 1 and bool(q_toks & {"position", "index", "occurrence", "1-based"})):
                        wraps.append((f"_res + ({diff})", lambda r, _d=diff: r + _d))
            elif isinstance(exp0, str) and not isinstance(first_actual, (str, bool)):
                if str(first_actual) == exp0:
                    wraps.append(("str(_res)", str))
            elif isinstance(exp0, str) and isinstance(first_actual, str):
                if first_actual.strip() == exp0:
                    wraps.append(("_res.strip()", lambda r: r.strip()))
                elif first_actual.lower() == exp0:
                    wraps.append(("_res.lower()", lambda r: r.lower()))
                elif first_actual.upper() == exp0:
                    wraps.append(("_res.upper()", lambda r: r.upper()))

            for wrap_expr, wrap_fn in wraps:
                evals += 1
                ok, _ = self._eval_public_with_tol(
                    lambda *a, _f=fn, _w=wrap_fn: _w(_f(*a)),
                    task.public_examples,
                    float_tol,
                )
                if ok:
                    base_code = _instantiate_s23_skill(
                        sk.canonical_code,
                        fn_tok,
                        arg_pref,
                        "_s23_wrap_inner",
                        task.arg_names,
                        swap_args=swapped,
                        drop_len_idx=drop_idx,
                    )
                    sig = ", ".join(task.arg_names)
                    repaired = (
                        f"{base_code}\n"
                        f"def {task.entry_point}({sig}):\n"
                        f"    _res = _s23_wrap_inner({sig})\n"
                        f"    return {wrap_expr}\n"
                    )
                    add_fn(
                        repaired,
                        None,
                        origin=f"{sk.origin}+cegis",
                        skill_id=f"{sk.skill_id}+{wrap_expr}",
                        cues=sk.cue_tokens,
                    )

        # Base-case condition abduction when >= 2 public examples include an empty/zero edge case
        if not lightweight_only and len(task.public_examples) >= 2 and task.arg_names:
            edge_exs = [ex for ex in task.public_examples if ex.args and ex.args[0] in ([], (), "", 0, {})]
            non_edge = [ex for ex in task.public_examples if ex not in edge_exs]
            if len(edge_exs) == 1 and non_edge:
                edge_exp = edge_exs[0].expected
                if isinstance(edge_exp, (int, float, bool, str, type(None))) or edge_exp in ([], (), {}):
                    a0_name = task.arg_names[0]
                    guard_cond = (
                        f"{a0_name} == 0"
                        if edge_exs[0].args[0] == 0 and type(edge_exs[0].args[0]) is int
                        else f"not {a0_name}"
                    )
                    sig = ", ".join(task.arg_names)
                    for sk, fn_tok, arg_pref, fn, _act, swapped, drop_idx in near_misses[:12]:
                        evals += 1
                        if self._eval_public_with_tol(fn, non_edge, float_tol)[0]:
                            base_code = _instantiate_s23_skill(
                                sk.canonical_code,
                                fn_tok,
                                arg_pref,
                                "_s23_guard_inner",
                                task.arg_names,
                                swap_args=swapped,
                                drop_len_idx=drop_idx,
                            )
                            repaired = (
                                f"{base_code}\n"
                                f"def {task.entry_point}({sig}):\n"
                                f"    if {guard_cond}:\n"
                                f"        return {edge_exp!r}\n"
                                f"    return _s23_guard_inner({sig})\n"
                            )
                            add_fn(
                                repaired,
                                None,
                                origin=f"{sk.origin}+cegis_guard",
                                skill_id=f"{sk.skill_id}+guard",
                                cues=sk.cue_tokens,
                            )
                    if len(pool) < 4:
                        sub_task = PublicSynthesisTask(
                            task_id=task.task_id,
                            benchmark_id=task.benchmark_id,
                            prompt_text=task.prompt_text,
                            entry_point=task.entry_point,
                            arg_names=task.arg_names,
                            public_examples=tuple(non_edge),
                            declared_arg_types=task.declared_arg_types,
                            declared_ret_type=task.declared_ret_type,
                            test_setup_code=task.test_setup_code,
                        )
                        sub_ps = compute_property_signature(sub_task, enable_properties=True)
                        sub_enum = QuotientEGraphBottomUpEnumerator(max_depth=2, max_eclasses=220, max_evals=600, max_solutions=6)
                        sub_res = sub_enum.search(sub_task, sub_ps, enable_property_guidance=True)
                        evals += sub_res.evaluated_candidates
                        for expr_code, imps, _cost in sub_res.solutions:
                            imp_lines = [f"import {mod}" for mod in sorted(imps)]
                            body = (
                                f"def {task.entry_point}({sig}):\n"
                                f"    if {guard_cond}:\n"
                                f"        return {edge_exp!r}\n"
                                f"    return {expr_code}\n"
                            )
                            full_code = ("\n".join(imp_lines) + "\n" + body) if imp_lines else body
                            add_fn(
                                full_code,
                                None,
                                origin="oe_bottom_up+cegis_guard",
                                skill_id=f"{expr_code[:36]}+guard",
                                cues=(),
                            )

        if not lightweight_only and len(task.arg_names) == 1 and not pool:
            unary = [
                it for it in ranked_skills[:16]
                if it[0].arity == 1 and it[0].origin in {"universal_combinator", "s23_alg_schema"}
            ][:8]
            arg0 = task.arg_names[0]
            for f_sk, f_tok, f_pref in unary:
                f_fn = self._get_compiled(f_sk.skill_id, f_sk.canonical_code, f_tok, task.test_setup_code)
                if f_fn is None:
                    continue
                for g_sk, g_tok, g_pref in unary:
                    if f_sk.skill_id == g_sk.skill_id:
                        continue
                    g_fn = self._get_compiled(g_sk.skill_id, g_sk.canonical_code, g_tok, task.test_setup_code)
                    if g_fn is None:
                        continue
                    evals += 1
                    ok, _ = self._eval_public_with_tol(
                        lambda x, _f=f_fn, _g=g_fn: _g(_f(x)),
                        task.public_examples,
                        float_tol,
                    )
                    if ok:
                        f_code = f_sk.canonical_code.replace(f_tok, "_s23_f").replace(f"{f_pref}0", arg0)
                        g_code = g_sk.canonical_code.replace(g_tok, "_s23_g").replace(f"{g_pref}0", "_s23_mid")
                        comp = f"{f_code}\n{g_code}\ndef {task.entry_point}({arg0}):\n    return _s23_g(_s23_f({arg0}))\n"
                        add_fn(
                            comp,
                            None,
                            origin="s23_2step_comp",
                            skill_id=f"{g_sk.skill_id}({f_sk.skill_id})",
                            cues=tuple(dict.fromkeys(f_sk.cue_tokens + g_sk.cue_tokens)),
                        )

        return evals


class ActiveDisagreementProber:
    """Stateless namespace wrapper exposing deterministic domain-typed probe generation & tournament execution."""

    generate_probes = staticmethod(generate_probe_inputs)
    run_tournament = staticmethod(run_disagreement_tournament)


__all__ = [
    "ActiveDisagreementProber",
    "CandidateProbeReport",
    "DisagreementGuidedSynthesizer",
    "ProbeCase",
    "ProgramSynthesizerV2",
    "PromptPostconditions",
    "extract_universal_docstring_examples",
    "generate_probe_inputs",
    "parse_prompt_postconditions",
    "parse_single_public_mbpp_assert",
    "run_disagreement_tournament",
]
