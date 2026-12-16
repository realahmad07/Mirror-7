"""Liquid Precondition & Prompt Specification Compiler for Stage S28 (`spec_compiler.py`).

Compiles Python function signatures, type annotations, universal pure-AST docstring examples,
public assertions, and natural-language prompt constraints into:
  1. Formal Liquid Preconditions `phi_pre(x)` (`ArgPrecondition` per argument),
  2. `32-byte` Galois Abstract Domain targets (`target_galois`, `input0_galois`),
  3. Explicit prose edge-case & modifier contracts (`if empty return ...`, `case_insensitive`,
     `1-indexed`, `modulo M`, `round to k decimals`, `sorted_output`, `unique_output`),
  4. Deterministically projected `phi_pre`-valid inline probes `probe_4` (eliminating S23's
     out-of-precondition negative/empty probe regressions and 1-example E-graph collisions),
  5. Prioritized routing across the 12 Higher-Order Algorithmic Skeletons.

STRICT ZERO-LEAKAGE INVARIANT:
- Inspects ONLY `task.prompt_text`, `task.entry_point`, `task.arg_names`, `task.declared_arg_types`,
  `task.declared_ret_type`, and `task.public_examples`. ZERO hidden test or solution access!
"""
from __future__ import annotations

import ast
import copy
import re
from typing import Any, Sequence
import warnings

from research.disambiguated_synthesis_arc_s23.docstring_parser import (
    _parse_literal_text,
    extract_universal_docstring_examples,
    parse_single_public_mbpp_assert,
    safe_const_eval_s23,
)
from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import s15_normalized_lemmas
from research.disambiguated_synthesis_arc_s23.synthesis_schemas import (
    detect_any_redundant_len_arg,
    extract_s23_task_constants,
)
from research.semantic_logic_s15.lexicon import NUMBER_WORD_TO_DIGIT
from research.synthesis_v2_s18.sandbox import safe_exec_function
from research.tf_cegis_synthesis_s28.contracts import (
    ArgPrecondition,
    CompiledTaskSpec,
    EdgeCaseContract,
    GaloisDescriptor32B,
    PublicIOExample,
    PublicSynthesisTask,
    infer_value_type,
    type_tag_to_mask,
)

_MODULO_PATTERNS: tuple[tuple[re.Pattern[str], int | None], ...] = (
    (re.compile(r"10\s*(?:\*\*|\^)\s*9\s*\+\s*7"), 1_000_000_007),
    (re.compile(r"1000000007|1_000_000_007"), 1_000_000_007),
    (re.compile(r"998244353"), 998_244_353),
    (re.compile(r"(?:modulo|mod)\s+(\d{2,12})\b", re.IGNORECASE), None),
)

_ROUND_DECIMALS_RE = re.compile(
    r"round(?:ed)?\s+(?:off\s+)?to\s+(\d+|one|two|three|four|five|six)\s+decimal",
    re.IGNORECASE,
)

_BARE_ARROW_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(.+?)\s*(?:==>|=>|->|\u279e|\u2192|\u21d2)\s*(.+?)\s*$"
)


def extract_s28_public_examples(
    prompt: str,
    entry_point: str,
    *,
    arg_names: Sequence[str] = (),
    declared_arg_types: Sequence[str] = (),
    declared_ret_type: str = "any",
    max_examples: int = 8,
) -> tuple[PublicIOExample, ...]:
    """Enhanced pure-AST zero-shot docstring example extractor strictly over `prompt`.

    Extends S23's `extract_universal_docstring_examples` (`161/164`) with:
    1. Diverse multi-length inverse encoder induction when `prompt` defines `encode_*` above `decode_*`
       (prevents length-3 coincidences on cyclic/shift encoders),
    2. Nameless `Example:` arrow lines (`[1, 2, 3] -> [2, 4, 6]` or `(a, b) => c`),
    3. Explicit prose base-case I/O statements when 0 examples were found (`If n == 0, return 1`).
    """
    # 1. If prompt itself defines an executable `encode_<X>` helper above `def decode_<X>`,
    #    induce 6 diverse-length I/O pairs strictly from `encode_<X>` inside the sandbox!
    if entry_point.startswith("decode_") and len(arg_names) == 1:
        enc_name = "encode_" + entry_point[len("decode_") :]
        if f"def {enc_name}(" in prompt:
            safe_src = prompt.rstrip() + "\n    pass\n"
            enc_fn = safe_exec_function(safe_src, enc_name, max_steps=1200)
            if enc_fn is not None:
                probes = ("abc", "abcd", "abcdef", "hello world", "xy", "python")
                induced: list[PublicIOExample] = []
                for p in probes:
                    try:
                        enc_out = enc_fn(p)
                    except Exception:
                        continue
                    if isinstance(enc_out, (str, list, tuple)):
                        induced.append(PublicIOExample(args=(enc_out,), expected=p))
                if induced:
                    return tuple(induced[:max_examples])

    base = list(
        extract_universal_docstring_examples(
            prompt,
            entry_point,
            arg_names=arg_names,
            declared_arg_types=declared_arg_types,
            declared_ret_type=declared_ret_type,
            max_examples=max_examples,
        )
    )
    seen = {repr((e.args, e.expected)) for e in base}

    doc_text = prompt
    m_def = re.search(rf"def\s+{re.escape(entry_point)}\s*\([^)]*\).*?:", prompt, flags=re.DOTALL)
    if m_def:
        doc_text = prompt[m_def.end() :]

    arity = len(arg_names) if arg_names else None

    # 2. Nameless arrow examples inside docstring (`[1, 2, 3] -> [1, 4, 9]` or `1, 5 => [1, 3, 5]`)
    if len(base) < max_examples and arity is not None and arity >= 1:
        in_example_zone = False
        for raw_line in doc_text.splitlines():
            s = raw_line.strip()
            if not s:
                continue
            if re.match(r"^(?:for\s+example|examples?|sample)\b", s, flags=re.IGNORECASE):
                in_example_zone = True
            m_arr = _BARE_ARROW_LINE_RE.match(s)
            if not m_arr:
                continue
            lhs_s, rhs_s = m_arr.group(1).strip(), m_arr.group(2).strip()
            if entry_point in lhs_s or lhs_s.startswith("def "):
                continue
            if not in_example_zone and not (lhs_s[0] in "[('\"0123456789-"):
                continue
            ok_r, exp_v = _parse_literal_text(rhs_s)
            if not ok_r:
                continue
            parsed_args: tuple[Any, ...] | None = None
            if arity == 1:
                ok_l, lv = _parse_literal_text(lhs_s)
                if ok_l:
                    parsed_args = (lv,)
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", SyntaxWarning)
                        call_ast = ast.parse(f"_f({lhs_s})", mode="eval").body
                    if isinstance(call_ast, ast.Call) and len(call_ast.args) == arity:
                        parsed_args = tuple(safe_const_eval_s23(a) for a in call_ast.args)
                except Exception:
                    parsed_args = None
            if parsed_args is not None:
                key = repr((parsed_args, exp_v))
                if key not in seen:
                    seen.add(key)
                    base.append(PublicIOExample(args=parsed_args, expected=exp_v))
                    if len(base) >= max_examples:
                        break

    return tuple(base[:max_examples])


def _extract_prose_modifiers(prompt_text: str, lemmas: frozenset[str]) -> tuple[bool, bool, int | None, int | None, str | None, bool]:
    """Extract `(one_indexed, case_insensitive, modulo_const, round_digits, sorted_output, unique_output)`."""
    low = prompt_text.lower()

    one_indexed = bool(
        "1-indexed" in low
        or "1-based" in low
        or "one-indexed" in low
        or "one-based" in low
        or "1 indexed" in low
        or "starting from 1" in low
    )
    case_insensitive = bool(
        "case-insensitive" in low
        or "case insensitive" in low
        or "ignore case" in low
        or "ignoring case" in low
        or "regardless of case" in low
    )

    modulo_const: int | None = None
    for pat, fixed_mod in _MODULO_PATTERNS:
        m = pat.search(prompt_text)
        if m:
            modulo_const = fixed_mod if fixed_mod is not None else int(m.group(1))
            break

    round_digits: int | None = None
    m_rnd = _ROUND_DECIMALS_RE.search(prompt_text)
    if m_rnd:
        tok = m_rnd.group(1).lower()
        if tok.isdigit():
            round_digits = int(tok)
        elif tok in NUMBER_WORD_TO_DIGIT and NUMBER_WORD_TO_DIGIT[tok].isdigit():
            round_digits = int(NUMBER_WORD_TO_DIGIT[tok])

    sorted_output: str | None = None
    if ("descending" in lemmas or "decreasing" in lemmas or "reverse order" in low) and (
        lemmas & {"sort", "sorted", "order"}
    ):
        sorted_output = "desc"
    elif (
        "sorted order" in low
        or "ascending order" in low
        or "increasing order" in low
        or "alphabetical order" in low
        or "lexicographical order" in low
        or "lexicographically" in low
    ):
        sorted_output = "asc"

    unique_output = bool(
        "without duplicate" in low
        or "remove duplicate" in low
        or "no duplicate" in low
        or ("unique" in lemmas and "return" in lemmas and "list" in lemmas)
    )
    return (one_indexed, case_insensitive, modulo_const, round_digits, sorted_output, unique_output)


def _extract_edge_case_contracts(
    prompt_text: str,
    arg_names: Sequence[str],
    arg_types: Sequence[str],
    ret_type: str,
) -> tuple[EdgeCaseContract, ...]:
    """Compile explicit natural-language edge-case rules like `If the list is empty, return 0`."""
    if not arg_names:
        return ()
    a0 = arg_names[0]
    t0 = arg_types[0] if arg_types else "any"
    low = prompt_text.lower()
    contracts: list[EdgeCaseContract] = []

    # Pattern 1: Empty container return value (`if ... is empty[,] return <lit>`)
    if t0.startswith(("list", "tuple", "str", "dict", "set")) or t0 in {"seq", "iter", "any"}:
        m_emp = re.search(
            r"if\s+(?:the\s+)?(?:given\s+)?(?:list|array|string|tuple|dict|dictionary|set|input|"
            + re.escape(a0.lower())
            + r")\s+is\s+empty\s*,?\s*(?:then\s+)?(?:it\s+)?(?:should\s+)?returns?\s+([^\n.,;]+)",
            low,
        )
        if not m_emp:
            m_emp = re.search(
                r"returns?\s+([^\n.,;]+?)\s+if\s+(?:the\s+)?(?:list|array|string|input|"
                + re.escape(a0.lower())
                + r")\s+is\s+empty",
                low,
            )
        if m_emp:
            raw_lit = m_emp.group(1).strip()
            lit_map = {
                "none": "None",
                "null": "None",
                "empty list": "[]",
                "an empty list": "[]",
                "empty string": "''",
                "an empty string": "''",
                "empty tuple": "()",
                "zero": "0",
                "0": "0",
                "-1": "-1",
                "false": "False",
                "true": "True",
            }
            ret_code = lit_map.get(raw_lit)
            if ret_code is None:
                ok_l, lv = _parse_literal_text(raw_lit)
                if ok_l and isinstance(lv, (int, float, str, bool, list, tuple, type(None))):
                    ret_code = repr(lv)
            if ret_code is not None:
                empty_val: Any = "" if t0 == "str" else (() if t0.startswith("tuple") else ({} if t0 == "dict" else []))
                probe = (empty_val,) if len(arg_names) == 1 else None
                contracts.append(
                    EdgeCaseContract(
                        condition_code=f"not {a0}",
                        return_expr_code=ret_code,
                        trigger_probe=probe,
                    )
                )

    # Pattern 2: `if n <= 0, return ...` or `if n < 0, return ...`
    if t0 in {"int", "float", "num"} and len(arg_names) == 1:
        m_neg = re.search(
            rf"if\s+{re.escape(a0.lower())}\s*(<=|<|==)\s*0\s*,?\s*(?:then\s+)?returns?\s+(-?\d+|None|False|True|\[\]|'')",
            prompt_text,
            flags=re.IGNORECASE,
        )
        if m_neg:
            op_s = m_neg.group(1)
            rhs_s = m_neg.group(2)
            if rhs_s.lower() == "none":
                rhs_s = "None"
            elif rhs_s.lower() == "false":
                rhs_s = "False"
            elif rhs_s.lower() == "true":
                rhs_s = "True"
            contracts.append(
                EdgeCaseContract(
                    condition_code=f"{a0} {op_s} 0",
                    return_expr_code=rhs_s,
                    trigger_probe=(0,) if op_s in {"<=", "=="} else (-1,),
                )
            )

    return tuple(contracts)


def _compile_arg_preconditions(
    task: PublicSynthesisTask,
    arg_types: Sequence[str],
    lemmas: frozenset[str],
    edge_contracts: Sequence[EdgeCaseContract],
) -> tuple[ArgPrecondition, ...]:
    """Compile Liquid Preconditions `phi_pre_j(x_j)` from prompt qualifiers + observed public inputs."""
    low = task.prompt_text.lower()
    exs = task.public_examples
    has_explicit_empty_contract = any("not " in ec.condition_code for ec in edge_contracts) or any(
        ex.args and isinstance(ex.args[0], (list, tuple, str, dict, set)) and len(ex.args[0]) == 0
        for ex in exs
    )

    # Detect prompt-level domain assumptions
    says_nonempty = (
        "non-empty" in low
        or "nonempty" in low
        or "non empty" in low
        or "at least one" in low
    )
    says_at_least_two = "at least two" in low or "two or more" in low or ("second" in lemmas and bool(lemmas & {"largest", "smallest", "maximum", "minimum"}))
    needs_nonempty_by_semantics = (
        not has_explicit_empty_contract
        and "empty" not in lemmas
        and bool(
            lemmas
            & {
                "maximum",
                "minimum",
                "max",
                "min",
                "largest",
                "smallest",
                "first",
                "last",
                "average",
                "mean",
                "median",
                "mode",
            }
        )
    )

    says_pos_int = (
        "positive integer" in low
        or "positive number" in low
        or "natural number" in low
        or "> 0" in low
        or ">= 1" in low
    )
    says_nonneg_int = (
        "non-negative" in low
        or "nonnegative" in low
        or ">= 0" in low
        or bool(lemmas & {"factorial", "fibonacci", "index", "count", "length", "radius", "side", "height", "width", "base"})
    )
    says_sorted_in = (
        "sorted array" in low
        or "sorted list" in low
        or "given sorted" in low
    )
    says_square_mat = "square matrix" in low or "n x n" in low or "nxn" in low
    says_binary_str = "binary string" in low

    preconds: list[ArgPrecondition] = []
    for j, aname in enumerate(task.arg_names):
        at = arg_types[j] if j < len(arg_types) else "any"
        obs_vals = [ex.args[j] for ex in exs if j < len(ex.args)]

        non_empty = False
        min_len = 0
        strictly_pos = False
        non_neg = False
        int_min: int | None = None
        int_max: int | None = None
        rect_mat = False
        sq_mat = False
        fixed_tup_arity: int | None = None
        sorted_in = False
        bin_chars = False

        if obs_vals and all(isinstance(v, (list, tuple, str, set, dict)) for v in obs_vals):
            all_obs_nonempty = all(len(v) > 0 for v in obs_vals)
            if all_obs_nonempty and (says_nonempty or needs_nonempty_by_semantics):
                non_empty = True
                min_len = 1
            if says_at_least_two and all(len(v) >= 2 for v in obs_vals):
                non_empty = True
                min_len = 2

            if j == 0 and says_sorted_in and all(isinstance(v, (list, tuple)) for v in obs_vals):
                try:
                    if all(all(v[k] <= v[k + 1] for k in range(len(v) - 1)) for v in obs_vals):
                        sorted_in = True
                except TypeError:
                    pass

            if all(isinstance(v, str) for v in obs_vals):
                if says_binary_str and all(all(c in "01 " for c in v) for v in obs_vals):
                    bin_chars = True

            if all(isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(r, (list, tuple)) for r in v) for v in obs_vals):
                # Check if fixed-arity tuple pairs/triples vs 2D rectangular matrix
                inner_lens = {len(r) for v in obs_vals for r in v}
                all_inner_tuples = all(all(isinstance(r, tuple) for r in v) for v in obs_vals)
                if len(inner_lens) == 1:
                    k_len = next(iter(inner_lens))
                    if all_inner_tuples and k_len in {2, 3} and "matrix" not in lemmas:
                        fixed_tup_arity = k_len
                    else:
                        rect_mat = True
                        if says_square_mat and all(len(v) == k_len for v in obs_vals):
                            sq_mat = True

            # Numeric element positivity inside sequences if all observed > 0 and prompt demands positive
            if says_pos_int and all(
                isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in v)
                for v in obs_vals
            ):
                strictly_pos = True

        elif obs_vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in obs_vals):
            all_pos = all(v > 0 for v in obs_vals)
            all_nonneg = all(v >= 0 for v in obs_vals)
            if all_pos and (
                says_pos_int
                or aname.lower() in {"k", "n", "m", "r", "radius", "base", "height", "width", "length", "size"}
                and "negative" not in lemmas
                and not any("<= 0" in ec.condition_code or "== 0" in ec.condition_code for ec in edge_contracts)
            ):
                # Be careful: allow 0 unless strictly positive is required or divisor/index-1/month/size
                if says_pos_int or bool(lemmas & {"divisor", "divisors", "factor", "factors", "prime", "lcm", "gcd", "month", "kth", "nth"}):
                    strictly_pos = True
                    int_min = 1
                else:
                    non_neg = True
                    int_min = 0
            elif all_nonneg and (says_nonneg_int or "negative" not in lemmas):
                non_neg = True
                int_min = 0

            # If arg j is an index/count bound into arg 0 (`0 <= k <= len(a0)`), bound `int_max` reasonably
            if j >= 1 and exs and isinstance(exs[0].args[0], (list, tuple, str)):
                if all(isinstance(v, int) and 0 <= v <= max(1, len(ex.args[0])) for v, ex in zip(obs_vals, exs)):
                    non_neg = True
                    if all_pos and bool(lemmas & {"kth", "nth", "chunk", "split", "group", "every", "rotate"}):
                        strictly_pos = True
                        int_min = 1

        preconds.append(
            ArgPrecondition(
                arg_name=aname,
                type_tag=at,
                non_empty=non_empty,
                min_len=min_len,
                int_min=int_min,
                int_max=int_max,
                strictly_positive=strictly_pos,
                non_negative=non_neg,
                rectangular_matrix=rect_mat,
                square_matrix=sq_mat,
                fixed_tuple_elem_arity=fixed_tup_arity,
                sorted_input=sorted_in,
                binary_chars_only=bin_chars,
            )
        )
    return tuple(preconds)


def _mutate_respecting_precondition(val: Any, pre: ArgPrecondition, variant: int) -> Any:
    """Deterministically generate a `phi_pre`-satisfying perturbation of `val` for variant `0..5`."""
    if isinstance(val, type):
        return str if val is int else int
    if isinstance(val, bool):
        return (not val) if variant % 2 == 0 else val
    if isinstance(val, int):
        if pre.strictly_positive or (pre.int_min is not None and pre.int_min >= 1):
            cands = [
                val + 1,
                val + 2,
                max(1, val * 2),
                3 if val != 3 else 5,
                6 if val != 6 else 10,
                1 if val != 1 else 4,
            ]
        elif pre.non_negative or (pre.int_min is not None and pre.int_min == 0):
            cands = [
                val + 1,
                val + 3,
                val * 2 + 1,
                0 if val != 0 else 2,
                5 if val != 5 else 8,
                12 if val != 12 else 7,
            ]
        else:
            cands = [val + 1, val - 2, -val if val != 0 else -3, val * 2 + 1, 0, 7]
        chosen = cands[variant % len(cands)]
        if pre.int_min is not None and chosen < pre.int_min:
            chosen = pre.int_min
        if pre.int_max is not None and chosen > pre.int_max:
            chosen = pre.int_max
        return chosen

    if isinstance(val, float):
        if pre.strictly_positive:
            cands_f = [val + 1.25, val * 2.0, 1.5, 3.75, val + 0.5, 6.25]
        elif pre.non_negative:
            cands_f = [val + 1.25, val * 2.0 + 0.5, 0.5, 2.75, 0.0, 4.5]
        else:
            cands_f = [val + 1.25, -val - 0.5, val * 2.0, 0.0, 2.5, -1.75]
        return cands_f[variant % len(cands_f)]

    if isinstance(val, str):
        if pre.binary_chars_only:
            b_cands = ["10110", "0101", "111", "0", "1001", "10"]
            out_s = b_cands[variant % len(b_cands)]
            if pre.non_empty and not out_s:
                out_s = "1"
            return out_s
        n = max(pre.min_len, len(val), 1)
        if variant == 0:
            # Same-length distinct content
            s0 = "".join("x" if (i % 2 == 0) else "y" for i in range(n))
            return s0 if s0 != val else ("z" * n)
        if variant == 1:
            rev = val[::-1]
            return rev if (len(val) > 1 and rev != val) else (val + "ab")
        if variant == 2:
            return (val + "Z1") if not pre.lowercase_only else (val + "mk")
        if variant == 3:
            return "" if (not pre.non_empty and pre.min_len == 0) else ("a" * max(1, pre.min_len))
        return (val.swapcase() if not pre.lowercase_only else (val + "q")) or "abc"

    if isinstance(val, (list, tuple)):
        ctor = tuple if isinstance(val, tuple) else list
        if not val:
            return ctor([2, 5, 3][: max(2, pre.min_len)])

        # Case A: Fixed-arity tuple elements (e.g. `[(3, 5), (1, 7)]`)
        if pre.fixed_tuple_elem_arity is not None:
            k = pre.fixed_tuple_elem_arity
            sub_ctor = tuple if isinstance(val[0], tuple) else list
            first = val[0]
            if all(isinstance(e, (int, float)) and not isinstance(e, bool) for e in first):
                if variant == 0:
                    return ctor(sub_ctor(int(e) + (idx + 2) * (pos + 1) for pos, e in enumerate(r)) for idx, r in enumerate(val))
                if variant == 1:
                    return ctor(reversed(val)) if len(val) > 1 else ctor(list(val) + [sub_ctor(i + 2 for i in range(k))])
                if variant == 2:
                    return ctor([sub_ctor((i + 1) * 4 for i in range(k)), sub_ctor(i + 1 for i in range(k))])
                return ctor(sub_ctor(int(e) * 2 + 1 for e in r) for r in val)

        # Case B: Rectangular / square 2D matrix
        if pre.rectangular_matrix or (all(isinstance(r, (list, tuple)) for r in val)):
            sub_ctor = tuple if isinstance(val[0], tuple) else list
            h = len(val)
            w = len(val[0]) if val[0] else 2
            if all(all(isinstance(e, (int, float)) and not isinstance(e, bool) for e in r) for r in val):
                if variant == 0:
                    return ctor(sub_ctor(e + r_i + c_i + 1 for c_i, e in enumerate(r)) for r_i, r in enumerate(val))
                if variant == 1:
                    return ctor(reversed(val)) if h > 1 else ctor([sub_ctor(e * 2 for e in val[0])])
                if variant == 2 and not pre.square_matrix:
                    w2 = w + 1 if w < 4 else max(2, w - 1)
                    return ctor(sub_ctor((r_i + 1) * 2 + c_i for c_i in range(w2)) for r_i in range(h))
                return ctor(sub_ctor(e * 3 + 1 for e in r) for r in val)

        # Case C: 1D numeric sequence
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            if variant == 0:
                out = [x + (i + 1) * 2 for i, x in enumerate(val)]
            elif variant == 1:
                out = list(reversed(val))
                if out == list(val):
                    out = [x + (3 if i == 0 else 1) for i, x in enumerate(val)]
            elif variant == 2:
                out = [3, 8, 3, 5, 11] if (pre.strictly_positive or pre.non_negative) else [-4, 0, 5, -1, 8]
            elif variant == 3:
                out = [] if (not pre.non_empty and pre.min_len == 0) else [4, 9][: max(1, pre.min_len)]
            else:
                out = [x * 3 + 1 for x in val]

            if pre.strictly_positive:
                out = [abs(int(x)) + 1 for x in out]
            elif pre.non_negative:
                out = [abs(int(x)) for x in out]
            if len(out) < pre.min_len:
                while len(out) < pre.min_len:
                    out.append((out[-1] + 2) if out else 2)
            if pre.sorted_input:
                out = sorted(out)
            if pre.unique_elements:
                dedup: list[Any] = []
                for x in out:
                    while x in dedup:
                        x = x + 1
                    dedup.append(x)
                out = dedup
            return ctor(out)

        # Case D: 1D string sequence
        if all(isinstance(x, str) for x in val):
            if variant == 0:
                out_str_l = [s + "x" for s in val]
            elif variant == 1:
                out_str_l = list(reversed(val)) + ["pear"]
            elif variant == 2:
                out_str_l = ["alpha", "beta", "alpha"]
            else:
                out_str_l = [] if (not pre.non_empty and pre.min_len == 0) else ["hello"]
            if pre.sorted_input:
                out_str_l = sorted(out_str_l)
            return ctor(out_str_l)

        # Generic sequence fallback
        return ctor(reversed(val)) if (variant % 2 == 0 and len(val) > 1) else ctor(copy.deepcopy(val))

    if isinstance(val, dict):
        if variant == 3 and not pre.non_empty:
            return {}
        d = copy.deepcopy(val)
        if d:
            k0 = next(iter(d))
            v0 = d[k0]
            nk = (k0 + "_2") if isinstance(k0, str) else (k0 + 10 if isinstance(k0, int) else "k2")
            d[nk] = (v0 + 3) if isinstance(v0, (int, float)) and not isinstance(v0, bool) else v0
        else:
            d["k"] = 1
        return d

    if isinstance(val, set):
        if variant == 3 and not pre.non_empty:
            return set()
        st = set(val)
        st.add(41 if all(isinstance(x, int) for x in st) else "p")
        return st

    return copy.deepcopy(val)


def generate_precondition_valid_inline_probes(
    examples: Sequence[PublicIOExample],
    arg_preconditions: Sequence[ArgPrecondition],
    redundant_len_idx: int | None,
    *,
    num_probes: int = 4,
) -> tuple[tuple[Any, ...], ...]:
    """Generate `p = 4` deterministic `phi_pre`-valid inline probes `tilde_x^(1..4)` for E-Graph hashing."""
    if not examples or not arg_preconditions:
        return ()
    base_args = list(examples[0].args)
    arity = len(base_args)
    if arity == 0 or len(arg_preconditions) != arity:
        return ()

    seen: set[str] = {repr(ex.args) for ex in examples}
    probes: list[tuple[Any, ...]] = []

    for v_idx in range(10):
        if len(probes) >= num_probes:
            break
        cand_args: list[Any] = []
        for j in range(arity):
            if redundant_len_idx is not None and j == redundant_len_idx:
                cand_args.append(base_args[j])
                continue
            # Vary argument perturbations orthogonally across v_idx so multi-arg projections separate!
            if arity >= 2 and v_idx < arity:
                if j == v_idx:
                    cand_args.append(_mutate_respecting_precondition(base_args[j], arg_preconditions[j], 0))
                else:
                    cand_args.append(copy.deepcopy(base_args[j]))
            else:
                cand_args.append(
                    _mutate_respecting_precondition(base_args[j], arg_preconditions[j], (v_idx + j) % 5)
                )

        if redundant_len_idx is not None and 0 < redundant_len_idx < arity and isinstance(cand_args[0], (list, tuple, str)):
            cand_args[redundant_len_idx] = len(cand_args[0])

        tup = tuple(cand_args)
        if not all(pre.accepts(v) for pre, v in zip(arg_preconditions, tup)):
            continue
        r_key = repr(tup)
        if r_key not in seen:
            seen.add(r_key)
            probes.append(tup)

    return tuple(probes[:num_probes])


def _rank_12_skeleton_priors(
    lemmas: frozenset[str],
    arg_types: Sequence[str],
    ret_type: str,
    prompt_text: str,
) -> tuple[str, ...]:
    """Rank the 12 Higher-Order Algorithmic Skeletons by prompt semantics + type signature."""
    low = prompt_text.lower()
    scores: list[tuple[float, str]] = [
        (0.10, "sk01_accumulator_fold"),
        (0.10, "sk02_memoized_dp"),
        (0.10, "sk03_two_pointer_window"),
        (0.10, "sk04_monotonic_stack_brackets"),
        (0.10, "sk05_bfs_dfs_grid_graph"),
        (0.10, "sk06_greedy_sort_heap"),
        (0.10, "sk07_frequency_groupby"),
        (0.10, "sk08_interval_sweep"),
        (0.10, "sk09_binary_search_bisect"),
        (0.10, "sk10_number_theory"),
        (0.10, "sk11_string_regex_statemachine"),
        (0.10, "sk12_matrix_2d_algebra"),
    ]
    bonus: dict[str, float] = {k: s for s, k in scores}

    a0 = arg_types[0] if arg_types else "any"
    if a0 in {"int", "float"} or all(t in {"int", "float"} for t in arg_types if t != "any"):
        bonus["sk10_number_theory"] += 1.20
        bonus["sk02_memoized_dp"] += 0.55
        bonus["sk09_binary_search_bisect"] += 0.35
    if a0 == "str" or ret_type == "str" or "regex" in lemmas or "pattern" in lemmas or "word" in lemmas:
        bonus["sk11_string_regex_statemachine"] += 1.35
        bonus["sk04_monotonic_stack_brackets"] += 0.35
    if a0 in {"list_list", "list_tuple", "tuple_seq"} or bool(lemmas & {"matrix", "grid", "row", "column", "transpose", "spiral", "diagonal"}):
        bonus["sk12_matrix_2d_algebra"] += 1.40
        bonus["sk05_bfs_dfs_grid_graph"] += 0.55
        bonus["sk08_interval_sweep"] += 0.45

    if lemmas & {"subarray", "contiguous", "window", "consecutive", "pair", "sum", "closest", "palindrome"}:
        bonus["sk03_two_pointer_window"] += 0.85
    if lemmas & {"subsequence", "ways", "climb", "stair", "coin", "change", "knapsack", "edit", "distance", "path", "fibonacci", "tribonacci", "catalan", "bell", "lucas", "jacobsthal", "pell"}:
        bonus["sk02_memoized_dp"] += 1.15
    if lemmas & {"bracket", "parenthesis", "parentheses", "brace", "valid", "balanced", "nested", "stack", "next", "greater"}:
        bonus["sk04_monotonic_stack_brackets"] += 1.35
    if lemmas & {"graph", "tree", "island", "path", "cell", "neighbor", "cycle", "course", "topological", "connected", "flood"}:
        bonus["sk05_bfs_dfs_grid_graph"] += 1.30
    if lemmas & {"heap", "kth", "largest", "smallest", "sort", "sorted", "top", "minimum", "maximum", "merge"}:
        bonus["sk06_greedy_sort_heap"] += 0.90
    if lemmas & {"frequency", "frequent", "occurrence", "count", "duplicate", "unique", "distinct", "group", "majority", "common", "anagram", "dictionary", "dict"}:
        bonus["sk07_frequency_groupby"] += 1.15
    if lemmas & {"interval", "overlap", "overlapping", "meeting", "schedule", "merge", "range"}:
        bonus["sk08_interval_sweep"] += 1.25
    if lemmas & {"search", "sorted", "rotated", "peak", "root", "sqrt", "insert", "position", "extra", "missing"}:
        bonus["sk09_binary_search_bisect"] += 0.95
    if lemmas & {"prime", "factor", "divisor", "gcd", "lcm", "digit", "binary", "bit", "hex", "octal", "base", "modulo", "power", "armstrong", "perfect", "factorial", "combination", "binomial"}:
        bonus["sk10_number_theory"] += 1.25
    if "prefix" in low or "running" in low or "cumulative" in low or "scan" in low or a0.startswith(("list", "tuple")):
        bonus["sk01_accumulator_fold"] += 0.75

    ordered = sorted(bonus.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(k for k, _ in ordered)


def compile_liquid_spec(task: PublicSynthesisTask) -> CompiledTaskSpec:
    """Compile `PublicSynthesisTask` into a `CompiledTaskSpec` with Liquid Preconditions & 32B Galois domains."""
    arity = len(task.arg_names)
    exs = task.public_examples

    if exs:
        obs_atypes = [infer_value_type(a) for a in exs[0].args]
        for ex in exs[1:]:
            for i, a in enumerate(ex.args):
                if i < len(obs_atypes):
                    t_i = infer_value_type(a)
                    if obs_atypes[i] in {"list", "tuple", "any"} and t_i not in {"list", "tuple", "any"}:
                        obs_atypes[i] = t_i
        obs_rtype = infer_value_type(exs[0].expected)
        for ex in exs[1:]:
            rt_i = infer_value_type(ex.expected)
            if obs_rtype in {"list", "tuple", "any", "none"} and rt_i not in {"list", "tuple", "any", "none"}:
                obs_rtype = rt_i
    else:
        obs_atypes = list(task.declared_arg_types) if len(task.declared_arg_types) == arity else ["any"] * arity
        obs_rtype = task.declared_ret_type

    merged_atypes: list[str] = []
    for i in range(arity):
        ot = obs_atypes[i] if i < len(obs_atypes) else "any"
        dt = task.declared_arg_types[i] if i < len(task.declared_arg_types) else "any"
        merged_atypes.append(dt if (ot in {"any", "list", "tuple"} and dt != "any") else ot)
    arg_types = tuple(merged_atypes)
    ret_type = (
        task.declared_ret_type
        if (obs_rtype in {"any", "list", "tuple"} and task.declared_ret_type != "any")
        else obs_rtype
    )

    full_text = f"{task.prompt_text} {task.entry_point.replace('_', ' ')}"
    lemmas = frozenset(s15_normalized_lemmas(full_text))
    consts = extract_s23_task_constants(task.prompt_text, exs)
    red_len_idx = detect_any_redundant_len_arg(task) if exs else None

    one_idx, case_ins, mod_c, rnd_d, sort_out, uniq_out = _extract_prose_modifiers(task.prompt_text, lemmas)
    edge_contracts = _extract_edge_case_contracts(task.prompt_text, task.arg_names, arg_types, ret_type)
    arg_preconds = _compile_arg_preconditions(task, arg_types, lemmas, edge_contracts)

    if exs:
        in0_vals = [ex.args[0] for ex in exs] if arity >= 1 else []
        out_vals = [ex.expected for ex in exs]
        in0_galois = GaloisDescriptor32B.alpha_values(in0_vals) if in0_vals else GaloisDescriptor32B.top()
        target_galois = GaloisDescriptor32B.alpha_values(out_vals, in0_vals if in0_vals else None)
    else:
        in0_galois = GaloisDescriptor32B.top(type_tag_to_mask(arg_types[0]) if arg_types else type_tag_to_mask("any"))
        target_galois = GaloisDescriptor32B.top(type_tag_to_mask(ret_type))

    inline_probes = generate_precondition_valid_inline_probes(
        exs,
        arg_preconds,
        red_len_idx,
        num_probes=4,
    )
    skel_priors = _rank_12_skeleton_priors(lemmas, arg_types, ret_type, task.prompt_text)

    return CompiledTaskSpec(
        task=task,
        arity=arity,
        arg_types=arg_types,
        ret_type=ret_type,
        arg_preconditions=arg_preconds,
        target_galois=target_galois,
        input0_galois=in0_galois,
        lemmas=lemmas,
        extracted_constants=consts,
        edge_contracts=edge_contracts,
        redundant_len_idx=red_len_idx,
        one_indexed=one_idx,
        case_insensitive=case_ins,
        modulo_const=mod_c,
        round_digits=rnd_d,
        sorted_output=sort_out,
        unique_output=uniq_out,
        skeleton_priors=skel_priors,
        inline_probes=inline_probes,
    )


__all__ = [
    "compile_liquid_spec",
    "extract_s28_public_examples",
    "generate_precondition_valid_inline_probes",
    "parse_single_public_mbpp_assert",
]
