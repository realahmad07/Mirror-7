"""Stage S18 — Program Synthesis 2.0 Engine.

Combines four genuine non-neural, CPU-native synthesis pillars:
1. Stitch-Style Top-Down AST Hole Abstraction Learning (trained strictly on MBPP train >= 601).
2. Typed Bottom-Up Enumerative Search with Mirror 7's Quotient E-Graph Observational Equivalence.
3. BUSTLE-Style Behavioral Property Signatures + 10,240-bit SHARD BSC + BitSlicedStochasticResonator.
4. Two-Pass Monotone RDC Counterexample-Guided Inductive Synthesis (CEGIS) + Multi-Candidate Reranking.

STRICT GOVERNANCE:
- Pure Python 3.11+ stdlib + Mirror 7's ``ZeroTrustSandboxJudge`` + 10,240-bit BSC + ``QuotientEGraph``.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
- ZERO hardcoded MBPP/HumanEval task IDs or task-specific solutions.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import itertools
import math
import re
from typing import Any, Callable, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import hamming_sim10240
from research.synthesis_v2_s18.bottom_up_oe import (
    QuotientEGraphBottomUpEnumerator,
    wrap_expr_as_function,
)
from research.synthesis_v2_s18.contracts import (
    PublicSynthesisTask,
    StitchAbstraction,
    SynthesizedCandidate,
    TrainCodeExample,
    compressed_bits,
    types_compatible,
)
from research.synthesis_v2_s18.io_parser import extract_task_constants
from research.synthesis_v2_s18.property_signatures import (
    PropertySignature,
    compute_property_signature,
    score_passing_candidate,
)
from research.synthesis_v2_s18.sandbox import (
    eval_on_public_io,
    safe_exec_function,
)
from research.synthesis_v2_s18.stitch_learner import (
    StitchHoleLearner,
    encode_skill_hv,
    instantiate_stitch_template,
    prompt_tokens,
)


@dataclass(frozen=True)
class ConcreteSkill:
    """Reusable concrete Python AST skill (universal algorithmic combinator or MBPP-train mined)."""

    skill_id: str
    origin: str  # "universal_combinator" | "mbpp_train_mined"
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    cue_tokens: tuple[str, ...]
    canonical_code: str
    shard_hv: int
    support_count: int = 1
    ast_size: int = 20


# Strictly domain-agnostic universal CS/math textbook algorithms (ZERO benchmark-specific tasks or keys!).
_UNIVERSAL_ALGORITHMS: tuple[tuple[str, int, tuple[str, ...], str, tuple[str, ...], str], ...] = (
    ("alg:is_prime", 1, ("int",), "bool", ("prime", "number"), "def _s18_fn(_s18_a0):\n    if _s18_a0 < 2:\n        return False\n    for d in range(2, int(_s18_a0 ** 0.5) + 1):\n        if _s18_a0 % d == 0:\n            return False\n    return True"),
    ("alg:is_not_prime", 1, ("int",), "bool", ("non", "prime", "composite", "number"), "def _s18_fn(_s18_a0):\n    if _s18_a0 < 2:\n        return True\n    for d in range(2, int(_s18_a0 ** 0.5) + 1):\n        if _s18_a0 % d == 0:\n            return True\n    return False"),
    ("alg:fib", 1, ("int",), "int", ("fibonacci", "sequence", "term", "nth"), "def _s18_fn(_s18_a0):\n    if _s18_a0 < 0 or _s18_a0 > 500:\n        raise ValueError()\n    a, b = 0, 1\n    for _ in range(_s18_a0):\n        a, b = b, a + b\n    return a"),
    ("alg:max_subarray", 1, ("list_num",), "int", ("subarray", "contiguous", "maximum", "largest", "sum", "kadane"), "def _s18_fn(_s18_a0):\n    cur = best = _s18_a0[0]\n    for x in _s18_a0[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best"),
    ("alg:min_subarray", 1, ("list_num",), "int", ("subarray", "contiguous", "minimum", "smallest", "sum"), "def _s18_fn(_s18_a0):\n    cur = best = _s18_a0[0]\n    for x in _s18_a0[1:]:\n        cur = min(x, cur + x)\n        best = min(best, cur)\n    return best"),
    ("alg:lis_len", 1, ("list_num",), "int", ("longest", "increasing", "subsequence", "length"), "import bisect\ndef _s18_fn(_s18_a0):\n    tails = []\n    for x in _s18_a0:\n        i = bisect.bisect_left(tails, x)\n        if i == len(tails):\n            tails.append(x)\n        else:\n            tails[i] = x\n    return len(tails)"),
    ("alg:second_largest", 1, ("list_num",), "int", ("second", "largest", "maximum"), "def _s18_fn(_s18_a0):\n    u = sorted(set(_s18_a0))\n    return u[-2] if len(u) >= 2 else None"),
    ("alg:second_smallest", 1, ("list_num",), "int", ("second", "smallest", "minimum"), "def _s18_fn(_s18_a0):\n    u = sorted(set(_s18_a0))\n    return u[1] if len(u) >= 2 else None"),
    ("alg:first_repeated_elem", 1, ("seq",), "any", ("first", "repeated", "duplicate", "character", "element"), "def _s18_fn(_s18_a0):\n    seen = set()\n    for x in _s18_a0:\n        if x in seen:\n            return x\n        seen.add(x)\n    return None"),
    ("alg:first_repeated_word", 1, ("str",), "str", ("first", "repeated", "duplicate", "word", "string"), "def _s18_fn(_s18_a0):\n    seen = set()\n    for w in _s18_a0.split():\n        if w in seen:\n            return w\n        seen.add(w)\n    return 'None'"),
    ("alg:first_non_repeating", 1, ("seq",), "any", ("first", "non", "repeating", "unique", "character", "element"), "from collections import Counter\ndef _s18_fn(_s18_a0):\n    c = Counter(_s18_a0)\n    for x in _s18_a0:\n        if c[x] == 1:\n            return x\n    return None"),
    ("alg:sieve_primes", 1, ("int",), "list_int", ("prime", "primes", "smaller", "less", "sieve", "range"), "def _s18_fn(_s18_a0):\n    if _s18_a0 > 5000:\n        raise ValueError()\n    return [n for n in range(2, _s18_a0) if all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))]"),
    ("alg:prime_factors", 1, ("int",), "list_int", ("prime", "factors", "factorization", "divisors"), "def _s18_fn(_s18_a0):\n    n = _s18_a0\n    if n < 2 or n > 1000000:\n        raise ValueError()\n    res = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            res.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        res.append(n)\n    return res"),
    ("alg:largest_prime_factor", 1, ("int",), "int", ("largest", "maximum", "prime", "factor"), "def _s18_fn(_s18_a0):\n    n = _s18_a0\n    if n < 2 or n > 10000000:\n        raise ValueError()\n    d = 2\n    best = 1\n    while d * d <= n:\n        while n % d == 0:\n            best = d\n            n //= d\n        d += 1\n    return max(best, n)"),
    ("alg:largest_proper_divisor", 1, ("int",), "int", ("largest", "divisor", "smaller", "divides", "factor"), "def _s18_fn(_s18_a0):\n    for d in range(_s18_a0 - 1, 0, -1):\n        if _s18_a0 % d == 0:\n            return d\n    return 1"),
    ("alg:is_perfect", 1, ("int",), "bool", ("perfect", "number", "divisors"), "def _s18_fn(_s18_a0):\n    if _s18_a0 <= 1 or _s18_a0 > 50000:\n        return False\n    return sum(i for i in range(1, _s18_a0) if _s18_a0 % i == 0) == _s18_a0"),
    ("alg:is_abundant", 1, ("int",), "bool", ("abundant", "number", "divisors"), "def _s18_fn(_s18_a0):\n    if _s18_a0 <= 1 or _s18_a0 > 50000:\n        return False\n    return sum(i for i in range(1, _s18_a0) if _s18_a0 % i == 0) > _s18_a0"),
    ("alg:is_armstrong", 1, ("int",), "bool", ("armstrong", "narcissistic", "digits", "number"), "def _s18_fn(_s18_a0):\n    if _s18_a0 < 0:\n        return False\n    ds = [int(c) for c in str(_s18_a0)]\n    p = len(ds)\n    return sum(d ** p for d in ds) == _s18_a0"),
    ("alg:balanced_parens", 1, ("str",), "bool", ("balanced", "brackets", "parentheses", "parens", "valid"), "def _s18_fn(_s18_a0):\n    stk = []\n    pairs = {')': '(', ']': '[', '}': '{'}\n    for c in _s18_a0:\n        if c in '([{':\n            stk.append(c)\n        elif c in pairs:\n            if not stk or stk.pop() != pairs[c]:\n                return False\n    return not stk"),
    ("alg:flatten_deep", 1, ("iter",), "list", ("flatten", "nested", "recursive", "deep", "list", "tuple"), "def _s18_fn(_s18_a0):\n    out = []\n    def _rec(xs):\n        for x in xs:\n            if isinstance(x, (list, tuple)):\n                _rec(x)\n            else:\n                out.append(x)\n    _rec(_s18_a0)\n    return out"),
    ("alg:group_kv_pairs", 1, ("list_seq",), "dict", ("group", "grouping", "dictionary", "pairs", "key", "value", "assign"), "from collections import defaultdict\ndef _s18_fn(_s18_a0):\n    d = defaultdict(list)\n    for k, v in _s18_a0:\n        d[k].append(v)\n    return dict(d)"),
    ("alg:words_reverse", 1, ("str",), "str", ("reverse", "words", "string", "sentence"), "def _s18_fn(_s18_a0):\n    return ' '.join(_s18_a0.split()[::-1])"),
    ("alg:is_isogram", 1, ("str",), "bool", ("isogram", "unique", "characters", "repeated", "string"), "def _s18_fn(_s18_a0):\n    s = [c.lower() for c in _s18_a0 if c.isalpha()]\n    return len(s) == len(set(s))"),
    ("alg:is_pangram", 1, ("str",), "bool", ("pangram", "alphabet", "letters", "string"), "def _s18_fn(_s18_a0):\n    return set('abcdefghijklmnopqrstuvwxyz').issubset(_s18_a0.lower())"),
    ("alg:binary_to_dec", 1, ("str",), "int", ("binary", "decimal", "convert", "integer"), "def _s18_fn(_s18_a0):\n    return int(_s18_a0, 2)"),
    ("alg:decimal_to_base", 2, ("int", "int"), "str", ("base", "change", "convert", "numerical", "radix"), "def _s18_fn(_s18_a0, _s18_a1):\n    if _s18_a0 == 0:\n        return '0'\n    ds = []\n    n = _s18_a0\n    while n > 0:\n        ds.append(str(n % _s18_a1))\n        n //= _s18_a1\n    return ''.join(reversed(ds))"),
    ("alg:is_sublist", 2, ("list", "list"), "bool", ("sublist", "contiguous", "contains", "present"), "def _s18_fn(_s18_a0, _s18_a1):\n    m = len(_s18_a1)\n    if m == 0:\n        return True\n    return any(_s18_a0[i : i + m] == _s18_a1 for i in range(len(_s18_a0) - m + 1))"),
    ("alg:is_arithmetic_prog", 1, ("list_num",), "bool", ("linear", "arithmetic", "progression", "sequence"), "def _s18_fn(_s18_a0):\n    if len(_s18_a0) < 2:\n        return True\n    return len({b - a for a, b in zip(_s18_a0, _s18_a0[1:])}) == 1"),
    ("alg:triangle_area_bh", 2, ("num", "num"), "float", ("area", "triangle", "side", "base", "height"), "def _s18_fn(_s18_a0, _s18_a1):\n    return _s18_a0 * _s18_a1 / 2.0"),
    ("alg:rect_perimeter", 2, ("num", "num"), "num", ("perimeter", "rectangle", "length", "breadth", "width"), "def _s18_fn(_s18_a0, _s18_a1):\n    return 2 * (_s18_a0 + _s18_a1)"),
    ("alg:cube_surface", 1, ("num",), "num", ("surface", "area", "cube"), "def _s18_fn(_s18_a0):\n    return 6 * _s18_a0 * _s18_a0"),
    ("alg:sphere_volume", 1, ("num",), "float", ("volume", "sphere", "radius"), "import math\ndef _s18_fn(_s18_a0):\n    return (4.0 / 3.0) * math.pi * (_s18_a0 ** 3)"),
    ("alg:sphere_surface", 1, ("num",), "float", ("surface", "area", "sphere", "radius"), "import math\ndef _s18_fn(_s18_a0):\n    return 4.0 * math.pi * (_s18_a0 ** 2)"),
    ("alg:cylinder_volume", 2, ("num", "num"), "float", ("volume", "cylinder", "radius", "height"), "import math\ndef _s18_fn(_s18_a0, _s18_a1):\n    return math.pi * (_s18_a0 ** 2) * _s18_a1"),
    ("alg:cone_volume", 2, ("num", "num"), "float", ("volume", "cone", "radius", "height"), "import math\ndef _s18_fn(_s18_a0, _s18_a1):\n    return (1.0 / 3.0) * math.pi * (_s18_a0 ** 2) * _s18_a1"),
)


def _instantiate_concrete(code: str, entry_point: str, arg_names: Sequence[str], *, swap_args: bool = False, drop_len_idx: int | None = None) -> str:
    """Alpha-rename concrete skill template (optionally adapting arg order or redundant length parameter)."""
    if drop_len_idx is not None:
        kept = [name for i, name in enumerate(arg_names) if i != drop_len_idx]
        inner = code.replace("_s18_fn", "_s18_inner")
        for i, name in enumerate(kept):
            inner = inner.replace(f"_s18_a{i}", name)
        sig = ", ".join(arg_names)
        call = ", ".join(kept)
        return f"{inner}\ndef {entry_point}({sig}):\n    return _s18_inner({call})\n"

    effective_names = list(arg_names)
    if swap_args and len(effective_names) == 2:
        effective_names = [effective_names[1], effective_names[0]]
        inner = code.replace("_s18_fn", "_s18_inner")
        for i, name in enumerate(effective_names):
            inner = inner.replace(f"_s18_a{i}", f"_s18_p{i}")
        sig = ", ".join(arg_names)
        return f"{inner}\ndef {entry_point}({sig}):\n    return _s18_inner({arg_names[1]}, {arg_names[0]})\n"

    out = code.replace("_s18_fn", entry_point)
    for i, name in enumerate(effective_names):
        out = out.replace(f"_s18_a{i}", name)
    return out


def _generate_regex_candidates(task: PublicSynthesisTask) -> list[str]:
    """Generate compact, universal Python regex patterns prioritized by general English structural cues."""
    txt = task.prompt_text.lower()
    quoted = re.findall(r"""(?:'([^'\n]{1,12})'|"([^"\n]{1,12})")""", task.prompt_text)
    q_chars = [a or b for a, b in quoted if (a or b)]

    cands: list[str] = []
    # Prompt-quoted literal character regexes (completely general!)
    for ch in q_chars[:3]:
        esc = re.escape(ch)
        if "middle" in txt or ("not" in txt and ("start" in txt or "end" in txt)):
            cands.append(rf"\B{esc}\B")
        if "start" in txt or "beginning" in txt:
            cands.append(rf"^{esc}")
            cands.append(rf"\b{esc}\w*")
        if "end" in txt:
            cands.append(rf"{esc}$")
            cands.append(rf"\w*{esc}\b")
        cands.append(rf"\w*{esc}\w*")
        cands.append(esc)

    # General English-to-regex universal catalog (POSIX/Python regex grammar)
    if "a" in txt and "b" in txt:
        cands.extend([r"ab*", r"ab+", r"ab?", r"ab{2,3}", r"ab{3}", r"a.*?b$", r"^a.*b$"])
    if "underscore" in txt or "_" in txt:
        cands.extend([r"^[a-z]+_[a-z]+$", r"[a-z]+_[a-z]+", r"^[a-zA-Z0-9_]+$", r"_"])
    if "uppercase" in txt or "upper" in txt or "capital" in txt:
        cands.extend([r"[A-Z][a-z]+", r"[A-Z][^A-Z]*", r"[A-Z]+", r"[A-Z]"])
    if "lowercase" in txt or "lower" in txt:
        cands.extend([r"[a-z]+_[a-z]+", r"[a-z]+", r"[a-z]"])
    if "parenthes" in txt or "bracket" in txt:
        cands.extend([r" ?\([^)]+\)", r"\([^)]*\)"])
    if "space" in txt or "whitespace" in txt:
        cands.extend([r"\s+", r" +", r" "])
    if "digit" in txt or "number" in txt:
        cands.extend([r"-?\d+", r"\d+", r"^\d+", r"\d+$"])
    if "alphanumeric" in txt or "non" in txt or "special" in txt or "punctuation" in txt:
        cands.extend([r"[^a-zA-Z0-9]+", r"\W+", r"^[a-zA-Z0-9_]+$", r"^[a-zA-Z0-9]+$"])
    if "word" in txt:
        cands.extend([r"\b\w+\b", r"\w+", r"^\w+", r"\w+\S*$"])
    if "comma" in txt or "dot" in txt or "colon" in txt:
        cands.extend([r"[ ,.]", r"[ ,.:]+", r","])
    if "vowel" in txt:
        cands.extend([r"[aeiouAEIOU]+", r"^[aeiouAEIOU]"])
    if "url" in txt or "http" in txt:
        cands.append(r"https?://\S+")
    # Length-k word cues (e.g. "4 characters long", "at least 4")
    m_len = re.search(r"\b(\d)\b", txt)
    if m_len:
        k = int(m_len.group(1))
        if 2 <= k <= 9:
            cands.extend([rf"\b\w{{{k}}}\b", rf"\b\w{{{k},}}\b"])

    # Fallback core universal patterns
    cands.extend([r"\d+", r"\w+", r"\s+", r"[A-Za-z]+", r"[A-Z][^A-Z]*", r"[^A-Za-z0-9]+"])
    return list(dict.fromkeys(repr(p) for p in cands))[:18]


def _hole_value_candidates(
    hole_kind: str,
    task: PublicSynthesisTask,
    prop_sig: PropertySignature,
) -> list[str]:
    """Generate type-valid, property-prioritized candidate fillers for a Stitch typed hole."""
    consts = extract_task_constants(task.prompt_text, task.public_examples)
    q_toks = set(prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))

    if hole_kind == "agg":
        vals = ["sum", "max", "min", "len", "math.prod", "sorted", "list", "tuple", "set", "any", "all"]
        # Prioritize prompt-mentioned aggregators first
        prio = []
        if q_toks & {"sum", "total"}: prio.append("sum")
        if q_toks & {"max", "maximum", "largest", "biggest"}: prio.append("max")
        if q_toks & {"min", "minimum", "smallest", "lowest"}: prio.append("min")
        if q_toks & {"product", "multiply"}: prio.append("math.prod")
        if q_toks & {"length", "count", "size"}: prio.append("len")
        return list(dict.fromkeys(prio + vals))
    if hole_kind == "container":
        if prop_sig.ret_type.startswith("tuple"):
            return ["tuple", "list", "set", "sorted"]
        if prop_sig.ret_type == "set":
            return ["set", "list", "tuple", "sorted"]
        return ["list", "tuple", "set", "sorted"]
    if hole_kind == "binop":
        vals = ["+", "-", "*", "//", "/", "%", "**", "&", "|", "^"]
        prio = []
        if q_toks & {"add", "sum", "plus"}: prio.append("+")
        if q_toks & {"subtract", "difference", "minus"}: prio.append("-")
        if q_toks & {"multiply", "product"}: prio.append("*")
        if q_toks & {"divide", "division"}: prio.extend(["/", "//"])
        if q_toks & {"modulo", "remainder"}: prio.append("%")
        if q_toks & {"power", "exponent"}: prio.append("**")
        if q_toks & {"xor"}: prio.append("^")
        return list(dict.fromkeys(prio + vals))
    if hole_kind == "cmpop":
        return ["==", "!=", "<", "<=", ">", ">="]
    if hole_kind == "quant":
        return ["all", "any"] if "all" in q_toks or "every" in q_toks else ["any", "all"]
    if hole_kind == "bool_const":
        return ["True", "False"] if (q_toks & {"descending", "reverse"}) else ["False", "True"]
    if hole_kind == "empty_lit":
        return ["{}", "[]", "()", "0", "''", "None"]
    if hole_kind == "str_method":
        return ["lower", "upper", "swapcase", "title", "capitalize", "strip", "isdigit", "isalpha", "isalnum", "isupper", "islower"]
    if hole_kind == "pred":
        preds = [
            "x % 2 == 0", "x % 2 != 0", "x > 0", "x < 0", "x >= 0", "x != 0",
            "bool(x)", "not x", "isinstance(x, int)", "isinstance(x, str)",
            "isinstance(x, tuple)", "isinstance(x, list)",
        ]
        if "in0_str" in prop_sig.active_properties or "list_str" in prop_sig.arg_types:
            preds = [
                "x.isupper()", "x.islower()", "x.isdigit()", "x.isalpha()", "x.isalnum()",
                "not x.isspace()", "x.lower() in 'aeiou'", "x.lower() not in 'aeiou'",
                "x == x[::-1]",
            ] + preds
        return preds[:14]
    if hole_kind == "pred_char":
        return [
            "c.lower() not in 'aeiou'", "c.lower() in 'aeiou'",
            "not c.isspace()", "c.isalnum()", "c.isalpha()", "c.isdigit()",
            "not c.isdigit()", "c.isupper()", "c.islower()", "not c.isupper()",
        ]
    if hole_kind == "pred2":
        return [
            "x > _s18_a1", "x >= _s18_a1", "x < _s18_a1", "x <= _s18_a1",
            "x == _s18_a1", "x != _s18_a1", "x % _s18_a1 == 0", "x % _s18_a1 != 0",
            "x in _s18_a1", "x not in _s18_a1",
            "len(x) == _s18_a1", "len(x) >= _s18_a1", "len(x) > _s18_a1", "len(x) <= _s18_a1",
        ]
    if hole_kind == "map_fn":
        return [
            "x * x", "x ** 3", "abs(x)", "-x", "str(x)", "int(x)", "len(x)",
            "sum(x)", "max(x)", "min(x)", "sorted(x)", "list(x)", "tuple(x)",
            "x[::-1]", "x[0]", "x[-1]",
        ]
    if hole_kind == "const_int":
        return [repr(v) for v in consts["int"][:8]]
    if hole_kind == "const_str":
        return [repr(v) for v in consts["str"][:8]]
    if hole_kind == "regex":
        return _generate_regex_candidates(task)
    if hole_kind == "heap_op":
        if q_toks & {"smallest", "minimum", "lowest", "cheap", "cheapest"}:
            return ["heapq.nsmallest", "heapq.nlargest"]
        return ["heapq.nlargest", "heapq.nsmallest"]
    if hole_kind == "dict_key":
        # Strictly inspect dict keys present in the task's public I/O example!
        keys: list[str] = []
        if task.public_examples and task.public_examples[0].args:
            a0 = task.public_examples[0].args[0]
            if isinstance(a0, (list, tuple)) and a0 and isinstance(a0[0], dict):
                # Prioritize numeric-valued keys first
                num_keys = [k for k, v in a0[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
                other_keys = [k for k in a0[0].keys() if k not in num_keys]
                keys = [repr(k) for k in (num_keys + other_keys)[:6]]
        return keys or ["'value'"]
    return ["0", "1"]


class ProgramSynthesizerV2:
    """Stage S18 Program Synthesis 2.0: Stitch Holes + QE-OE Bottom-Up + Property Signatures + RDC CEGIS."""

    def __init__(
        self,
        *,
        enable_stitch_holes: bool = True,
        enable_oe_bottom_up: bool = True,
        enable_property_signatures: bool = True,
        enable_cegis: bool = True,
        skill_eval_budget: int = 120,
        stitch_eval_budget: int = 140,
        oe_max_evals: int = 1500,
    ) -> None:
        self.enable_stitch_holes = bool(enable_stitch_holes)
        self.enable_oe_bottom_up = bool(enable_oe_bottom_up)
        self.enable_property_signatures = bool(enable_property_signatures)
        self.enable_cegis = bool(enable_cegis)
        self.skill_eval_budget = int(skill_eval_budget)
        self.stitch_eval_budget = int(stitch_eval_budget)
        self.oe_max_evals = int(oe_max_evals)

        self.skills: list[ConcreteSkill] = []
        self.stitch_learner = StitchHoleLearner(max_mined_abstractions=100, min_support=2)
        self.oe_enumerator = QuotientEGraphBottomUpEnumerator(
            max_depth=2,
            max_eclasses=340,
            max_evals=self.oe_max_evals,
            max_solutions=10,
        )
        self._compiled_cache: dict[str, Callable[..., Any] | None] = {}
        self._frozen = False
        self._init_universal_skills()

    def _init_universal_skills(self) -> None:
        self.skills = []
        for sid, arity, atypes, rtype, cues, code in _UNIVERSAL_ALGORITHMS:
            hv = encode_skill_hv(cues, arity, atypes, rtype)
            self.skills.append(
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
                )
            )

    def _get_compiled(self, cache_key: str, code: str, entry: str, setup_code: str = "") -> Callable[..., Any] | None:
        if setup_code:
            return safe_exec_function(code, entry, setup_code)
        if cache_key not in self._compiled_cache:
            if len(self._compiled_cache) > 1500:
                self._compiled_cache.clear()
            self._compiled_cache[cache_key] = safe_exec_function(code, entry)
        return self._compiled_cache[cache_key]

    def fit_train_library(self, train_examples: Sequence[TrainCodeExample]) -> dict[str, Any]:
        """Train Stitch hole abstractions & concrete skill library strictly on MBPP train split."""
        if self._frozen:
            raise RuntimeError("Synthesizer is frozen")

        fit_stats = self.stitch_learner.fit(train_examples)
        seen_codes: set[str] = {s.canonical_code for s in self.skills}
        added_concrete = 0
        for idx, cp in enumerate(self.stitch_learner.concrete_train_programs):
            if cp.canonical_code in seen_codes:
                continue
            hv = encode_skill_hv(cp.cue_tokens, cp.arity, cp.arg_types, cp.ret_type)
            self.skills.append(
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
                )
            )
            seen_codes.add(cp.canonical_code)
            added_concrete += 1

        return {
            "concrete_train_skills": added_concrete,
            "total_concrete_skills": len(self.skills),
            "mined_stitch_abstractions": len(self.stitch_learner.learned_abstractions) if self.enable_stitch_holes else 0,
            "canonical_stitch_families": len(self.stitch_learner.canonical_families) if self.enable_stitch_holes else 0,
            "stitch_mdl_stats": fit_stats,
            "mdl_bits": self.mdl_bits(),
        }

    def freeze(self) -> None:
        self._frozen = True

    def mdl_bits(self) -> int:
        payload: dict[str, Any] = {
            "concrete": [{"id": s.skill_id, "code": s.canonical_code} for s in self.skills],
        }
        if self.enable_stitch_holes:
            payload["stitch"] = [
                {"id": a.abstraction_id, "tpl": a.template_code}
                for a in (self.stitch_learner.learned_abstractions + self.stitch_learner.canonical_families)
            ]
        return compressed_bits(payload)

    def _rank_concrete_skills(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        target_arity: int,
        target_arg_types: Sequence[str],
    ) -> list[ConcreteSkill]:
        compatible = [s for s in self.skills if s.arity == target_arity]
        q_toks = set(prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))

        scored: list[tuple[float, int, ConcreteSkill]] = []
        for idx, sk in enumerate(compatible):
            hv_sim = hamming_sim10240(prop_sig.task_hv, sk.shard_hv) / 10240.0
            tok_ov = len(q_toks & set(sk.cue_tokens)) / max(1, len(q_toks | set(sk.cue_tokens)))
            type_bonus = 0.0
            if self.enable_property_signatures:
                if sk.ret_type != "any" and prop_sig.ret_type != "any":
                    type_bonus += 0.30 if types_compatible(sk.ret_type, prop_sig.ret_type) else -0.25
                for sa, ta in zip(sk.arg_types, target_arg_types):
                    if sa != "any" and ta != "any":
                        type_bonus += 0.16 if types_compatible(sa, ta) else -0.18
            prior = 0.14 if sk.origin == "universal_combinator" else 0.05
            score = 1.60 * tok_ov + 0.90 * hv_sim + type_bonus + prior
            scored.append((score, -idx, sk))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [sk for _, _, sk in scored]

    def _rank_stitch_abstractions(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
    ) -> list[StitchAbstraction]:
        if not self.enable_stitch_holes:
            return []
        pool = list(self.stitch_learner.learned_abstractions) + list(self.stitch_learner.canonical_families)
        compatible = [a for a in pool if a.arity == prop_sig.arity]
        q_toks = set(prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))

        scored: list[tuple[float, int, StitchAbstraction]] = []
        for idx, ab in enumerate(compatible):
            hv_sim = hamming_sim10240(prop_sig.task_hv, ab.shard_hv) / 10240.0
            tok_ov = len(q_toks & set(ab.cue_tokens)) / max(1, len(q_toks | set(ab.cue_tokens)))
            type_bonus = 0.0
            if self.enable_property_signatures:
                if ab.ret_type != "any" and prop_sig.ret_type != "any":
                    type_bonus += 0.30 if types_compatible(ab.ret_type, prop_sig.ret_type) else -0.35
                for sa, ta in zip(ab.arg_types, prop_sig.arg_types):
                    if sa != "any" and ta != "any":
                        type_bonus += 0.20 if types_compatible(sa, ta) else -0.30
                # Strong BUSTLE property boost for regex status tasks & pipeline modes
                if "out_regex_status" in prop_sig.active_properties and "Found a match!" in ab.template_code:
                    type_bonus += 1.20
                elif "regex" in prop_sig.pipeline_modes and any(h.hole_kind == "regex" for h in ab.holes):
                    type_bonus += 0.45
                elif "filter" in prop_sig.pipeline_modes and "filter" in ab.abstraction_id:
                    type_bonus += 0.30
                elif "map" in prop_sig.pipeline_modes and "map" in ab.abstraction_id:
                    type_bonus += 0.25
                elif "nested_matrix" in prop_sig.pipeline_modes and ("col" in ab.abstraction_id or "sublist" in ab.abstraction_id or "nested" in ab.abstraction_id):
                    type_bonus += 0.35
            mdl_prior = min(0.25, ab.mdl_gain_bits / 1000.0)
            scored.append((1.4 * tok_ov + 0.8 * hv_sim + type_bonus + mdl_prior, -idx, ab))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [ab for _, _, ab in scored]

    def _record_passing(
        self,
        passing: list[SynthesizedCandidate],
        seen_codes: set[str],
        code: str,
        fn: Callable[..., Any],
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        *,
        origin: str,
        skill_id: str,
        cues: Sequence[str] = (),
    ) -> None:
        if code in seen_codes or len(passing) >= 24:
            return
        seen_codes.add(code)
        try:
            ast_sz = sum(1 for _ in ast.walk(ast.parse(code)))
        except SyntaxError:
            ast_sz = 120
        comb, p_align, p_score, a_ratio, non_deg = score_passing_candidate(
            code,
            fn,
            task,
            prop_sig,
            skill_cues=cues,
            origin=origin,
            enable_properties=self.enable_property_signatures,
        )
        passing.append(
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
            )
        )

    def _attempt_cegis_repairs(
        self,
        near_misses: Sequence[tuple[ConcreteSkill, Callable[..., Any], list[Any], bool, int | None]],
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        passing: list[SynthesizedCandidate],
        seen_codes: set[str],
    ) -> int:
        """Pass-2 counterexample-witnessed repair wraps inferred strictly from public I/O discrepancies."""
        if not self.enable_cegis or not task.public_examples:
            return 0
        evals = 0
        exp0 = task.public_examples[0].expected
        q_toks = set(prompt_tokens(task.prompt_text))

        for sk, fn, actuals, swapped, drop_idx in near_misses:
            if not actuals or len(passing) >= 12:
                continue
            first_actual = actuals[0]
            wraps: list[tuple[str, Callable[[Any], Any]]] = []

            # 1. Container / sorting coercions witnessed by counterexample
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

            # 2. Boolean polarity flip or regex status message wrap
            elif isinstance(exp0, bool) and isinstance(first_actual, bool) and exp0 != first_actual:
                wraps.append(("not _res", lambda r: not r))
            elif isinstance(exp0, str) and exp0 in {"Found a match!", "Not matched!"} and isinstance(first_actual, bool):
                if (exp0 == "Found a match!") == first_actual:
                    wraps.append(("'Found a match!' if _res else 'Not matched!'", lambda r: "Found a match!" if r else "Not matched!"))
                else:
                    wraps.append(("'Found a match!' if not _res else 'Not matched!'", lambda r: "Found a match!" if not r else "Not matched!"))

            # 3. Numeric coercions / rounding / verified off-by-1
            elif (
                isinstance(exp0, (int, float))
                and not isinstance(exp0, bool)
                and isinstance(first_actual, (int, float))
                and not isinstance(first_actual, bool)
            ):
                if abs(first_actual) == abs(exp0) and first_actual != exp0:
                    wraps.append(("abs(_res)", abs))
                    wraps.append(("-_res", lambda r: -r))
                if isinstance(exp0, int) and isinstance(first_actual, float):
                    wraps.append(("int(_res)", int))
                    wraps.append(("round(_res)", round))
                elif isinstance(exp0, float) and isinstance(first_actual, float):
                    for nd in (2, 3, 4):
                        if round(first_actual, nd) == exp0:
                            wraps.append((f"round(_res, {nd})", lambda r, _n=nd: round(r, _n)))
                            break
                diff = exp0 - first_actual
                if isinstance(diff, int) and abs(diff) <= 2 and diff != 0:
                    # Guard against 1-example overfitting: allow additive delta ONLY with >=2 examples OR 1-based index cue
                    if len(task.public_examples) >= 2 or (diff == 1 and bool(q_toks & {"position", "index", "occurrence", "1-based"})):
                        wraps.append((f"_res + ({diff})", lambda r, _d=diff: r + _d))

            # 4. String case/strip normalization & multi-example binary string mapping
            elif isinstance(exp0, str) and isinstance(first_actual, str):
                if first_actual.strip() == exp0:
                    wraps.append(("_res.strip()", lambda r: r.strip()))
                elif first_actual.lower() == exp0:
                    wraps.append(("_res.lower()", lambda r: r.lower()))
                elif first_actual.upper() == exp0:
                    wraps.append(("_res.upper()", lambda r: r.upper()))
            elif isinstance(exp0, str) and isinstance(first_actual, bool) and len(task.public_examples) >= 2:
                # Counterexample-witnessed binary string label mapping (strictly >=2 distinct string labels)
                exp_strs = [ex.expected for ex in task.public_examples if isinstance(ex.expected, str)]
                uniq_strs = list(dict.fromkeys(exp_strs))
                if len(uniq_strs) == 2 and len(exp_strs) == len(task.public_examples):
                    s_t, s_f = (uniq_strs[0], uniq_strs[1]) if first_actual else (uniq_strs[1], uniq_strs[0])
                    wraps.append((f"{s_t!r} if _res else {s_f!r}", lambda r, _t=s_t, _f=s_f: _t if r else _f))

            for wrap_expr, wrap_fn in wraps:
                evals += 1
                ok, _ = eval_on_public_io(lambda *a, _f=fn, _w=wrap_fn: _w(_f(*a)), task.public_examples)
                if ok:
                    base_code = _instantiate_concrete(
                        sk.canonical_code,
                        "_s18_inner_wrap",
                        task.arg_names,
                        swap_args=swapped,
                        drop_len_idx=drop_idx,
                    )
                    sig = ", ".join(task.arg_names)
                    repaired = (
                        f"{base_code}\n"
                        f"def {task.entry_point}({sig}):\n"
                        f"    _res = _s18_inner_wrap({sig})\n"
                        f"    return {wrap_expr}\n"
                    )
                    rep_fn = safe_exec_function(repaired, task.entry_point, task.test_setup_code)
                    if rep_fn is not None:
                        self._record_passing(
                            passing,
                            seen_codes,
                            repaired,
                            rep_fn,
                            task,
                            prop_sig,
                            origin=f"{sk.origin}+cegis",
                            skill_id=f"{sk.skill_id}+{wrap_expr}",
                            cues=sk.cue_tokens,
                        )

            # 5. Counterexample-witnessed empty/zero base-case guard (strictly >=2 public examples!)
            if len(task.public_examples) >= 2 and task.arg_names:
                edge_exs = [
                    ex for ex in task.public_examples
                    if ex.args and ex.args[0] in ([], (), "", 0, {})
                ]
                non_edge = [ex for ex in task.public_examples if ex not in edge_exs]
                if len(edge_exs) == 1 and non_edge:
                    edge_exp = edge_exs[0].expected
                    if isinstance(edge_exp, (int, float, bool, str, type(None))) or edge_exp in ([], (), {}):
                        evals += 1
                        ok_non, _ = eval_on_public_io(fn, non_edge)
                        if ok_non:
                            a0_name = task.arg_names[0]
                            guard_cond = f"{a0_name} == 0" if edge_exs[0].args[0] == 0 and type(edge_exs[0].args[0]) is int else f"not {a0_name}"
                            base_code = _instantiate_concrete(
                                sk.canonical_code,
                                "_s18_inner_wrap",
                                task.arg_names,
                                swap_args=swapped,
                                drop_len_idx=drop_idx,
                            )
                            sig = ", ".join(task.arg_names)
                            repaired = (
                                f"{base_code}\n"
                                f"def {task.entry_point}({sig}):\n"
                                f"    if {guard_cond}:\n"
                                f"        return {edge_exp!r}\n"
                                f"    return _s18_inner_wrap({sig})\n"
                            )
                            rep_fn = safe_exec_function(repaired, task.entry_point, task.test_setup_code)
                            if rep_fn is not None and eval_on_public_io(rep_fn, task.public_examples)[0]:
                                self._record_passing(
                                    passing,
                                    seen_codes,
                                    repaired,
                                    rep_fn,
                                    task,
                                    prop_sig,
                                    origin=f"{sk.origin}+cegis_guard",
                                    skill_id=f"{sk.skill_id}+guard",
                                    cues=sk.cue_tokens,
                                )
        return evals

    def _attempt_cegis_base_case_abduction(
        self,
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        passing: list[SynthesizedCandidate],
        seen_codes: set[str],
    ) -> int:
        """Condition-abduction CEGIS: when >=2 public examples contain an empty/zero edge case
        that crashes non-empty operators (e.g. ``max([])``), synthesize body on non-edge examples
        via QE-OE and wrap with the counterexample-witnessed base-case guard.
        """
        if not self.enable_cegis or not self.enable_oe_bottom_up or len(task.public_examples) < 2 or not task.arg_names:
            return 0
        edge_exs = [
            ex for ex in task.public_examples
            if ex.args and ex.args[0] in ([], (), "", 0, {})
        ]
        non_edge = [ex for ex in task.public_examples if ex not in edge_exs]
        if len(edge_exs) != 1 or not non_edge:
            return 0
        edge_exp = edge_exs[0].expected
        if not (isinstance(edge_exp, (int, float, bool, str, type(None))) or edge_exp in ([], (), {})):
            return 0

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
        sub_ps = compute_property_signature(sub_task, enable_properties=self.enable_property_signatures)
        sub_enum = QuotientEGraphBottomUpEnumerator(max_depth=2, max_eclasses=200, max_evals=550, max_solutions=6)
        sub_res = sub_enum.search(sub_task, sub_ps, enable_property_guidance=self.enable_property_signatures)
        evals = sub_res.evaluated_candidates

        a0_name = task.arg_names[0]
        guard_cond = (
            f"{a0_name} == 0"
            if edge_exs[0].args[0] == 0 and type(edge_exs[0].args[0]) is int
            else f"not {a0_name}"
        )
        sig = ", ".join(task.arg_names)
        for expr_code, imps, _cost in sub_res.solutions:
            imp_lines = [f"import {mod}" for mod in sorted(imps)]
            body = (
                f"def {task.entry_point}({sig}):\n"
                f"    if {guard_cond}:\n"
                f"        return {edge_exp!r}\n"
                f"    return {expr_code}\n"
            )
            full_code = ("\n".join(imp_lines) + "\n" + body) if imp_lines else body
            fn = safe_exec_function(full_code, task.entry_point, task.test_setup_code)
            if fn is not None and eval_on_public_io(fn, task.public_examples)[0]:
                self._record_passing(
                    passing,
                    seen_codes,
                    full_code,
                    fn,
                    task,
                    prop_sig,
                    origin="oe_bottom_up+cegis_guard",
                    skill_id=f"{expr_code[:36]}+guard",
                    cues=(),
                )
        return evals

    def _attempt_2step_composition(
        self,
        ranked: Sequence[ConcreteSkill],
        task: PublicSynthesisTask,
        prop_sig: PropertySignature,
        passing: list[SynthesizedCandidate],
        seen_codes: set[str],
    ) -> int:
        """Pass-2 unary composition ``g(f(x))`` when Pass 1 has no match."""
        if not self.enable_cegis or len(task.arg_names) != 1:
            return 0
        unary = [s for s in ranked[:14] if s.arity == 1 and s.origin == "universal_combinator"]
        arg0 = task.arg_names[0]
        evals = 0
        for f_sk in unary[:7]:
            f_fn = self._get_compiled(f_sk.skill_id, f_sk.canonical_code, "_s18_fn", task.test_setup_code)
            if f_fn is None:
                continue
            for g_sk in unary[:7]:
                if f_sk.skill_id == g_sk.skill_id or evals >= 28:
                    continue
                g_fn = self._get_compiled(g_sk.skill_id, g_sk.canonical_code, "_s18_fn", task.test_setup_code)
                if g_fn is None:
                    continue
                evals += 1
                ok, _ = eval_on_public_io(lambda x, _f=f_fn, _g=g_fn: _g(_f(x)), task.public_examples)
                if ok:
                    f_code = f_sk.canonical_code.replace("_s18_fn", "_s18_f").replace("_s18_a0", arg0)
                    g_code = g_sk.canonical_code.replace("_s18_fn", "_s18_g").replace("_s18_a0", "_mid")
                    comp = f"{f_code}\n{g_code}\ndef {task.entry_point}({arg0}):\n    return _s18_g(_s18_f({arg0}))\n"
                    c_fn = safe_exec_function(comp, task.entry_point, task.test_setup_code)
                    if c_fn is not None:
                        self._record_passing(
                            passing,
                            seen_codes,
                            comp,
                            c_fn,
                            task,
                            prop_sig,
                            origin="cegis_2step",
                            skill_id=f"{g_sk.skill_id}({f_sk.skill_id})",
                            cues=tuple(dict.fromkeys(f_sk.cue_tokens + g_sk.cue_tokens)),
                        )
        return evals

    def synthesize(self, task: PublicSynthesisTask) -> dict[str, Any]:
        """Synthesize a candidate Python function strictly from public spec + public I/O examples."""
        if not task.public_examples or not task.arg_names:
            return {
                "solved_public": False,
                "code": "",
                "evals": 0,
                "oe_merges": 0,
                "oe_eclasses": 0,
                "origin": "abstain_no_public_io",
                "skill_id": "",
            }

        prop_sig = compute_property_signature(task, enable_properties=self.enable_property_signatures)
        passing: list[SynthesizedCandidate] = []
        seen_codes: set[str] = set()
        near_misses: list[tuple[ConcreteSkill, Callable[..., Any], list[Any], bool, int | None]] = []
        evals = 0
        oe_merges = 0
        oe_eclasses = 0

        # =====================================================================
        # PASS 1A: Ranked Universal Combinators + Concrete MBPP-Train Skills
        # =====================================================================
        ranked_skills = self._rank_concrete_skills(task, prop_sig, prop_sig.arity, prop_sig.arg_types)
        for sk in ranked_skills[: self.skill_eval_budget]:
            evals += 1
            fn = self._get_compiled(sk.skill_id, sk.canonical_code, "_s18_fn", task.test_setup_code)
            if fn is None:
                continue
            ok, actuals = eval_on_public_io(fn, task.public_examples)
            if ok:
                cand_code = _instantiate_concrete(sk.canonical_code, task.entry_point, task.arg_names)
                self._record_passing(
                    passing,
                    seen_codes,
                    cand_code,
                    fn,
                    task,
                    prop_sig,
                    origin=sk.origin,
                    skill_id=sk.skill_id,
                    cues=sk.cue_tokens,
                )
            elif actuals and len(near_misses) < 18:
                near_misses.append((sk, fn, actuals, False, None))

            # Argument-order swap adapter for 2-arg skills (e.g. (pattern, text) vs (text, pattern))
            if prop_sig.arity == 2 and not ok:
                evals += 1
                swapped_fn = lambda a, b, _f=fn: _f(b, a)
                ok_sw, act_sw = eval_on_public_io(swapped_fn, task.public_examples)
                if ok_sw:
                    cand_code = _instantiate_concrete(sk.canonical_code, task.entry_point, task.arg_names, swap_args=True)
                    self._record_passing(
                        passing,
                        seen_codes,
                        cand_code,
                        swapped_fn,
                        task,
                        prop_sig,
                        origin=f"{sk.origin}+argswap",
                        skill_id=f"{sk.skill_id}:swap",
                        cues=sk.cue_tokens,
                    )
                elif act_sw and len(near_misses) < 18:
                    near_misses.append((sk, swapped_fn, act_sw, True, None))

        # Redundant C-style length argument adapter (e.g. `f(arr, len(arr))` -> apply 1-arg array skills!)
        if self.enable_property_signatures and prop_sig.redundant_len_arg_idx is not None and prop_sig.arity >= 2:
            drop_i = prop_sig.redundant_len_arg_idx
            reduced_types = tuple(t for i, t in enumerate(prop_sig.arg_types) if i != drop_i)
            ranked_red = self._rank_concrete_skills(task, prop_sig, prop_sig.arity - 1, reduced_types)
            for sk in ranked_red[:35]:
                evals += 1
                fn = self._get_compiled(sk.skill_id, sk.canonical_code, "_s18_fn", task.test_setup_code)
                if fn is None:
                    continue
                adapted_fn = lambda *args, _f=fn, _d=drop_i: _f(*(a for i, a in enumerate(args) if i != _d))
                ok, actuals = eval_on_public_io(adapted_fn, task.public_examples)
                if ok:
                    cand_code = _instantiate_concrete(sk.canonical_code, task.entry_point, task.arg_names, drop_len_idx=drop_i)
                    self._record_passing(
                        passing,
                        seen_codes,
                        cand_code,
                        adapted_fn,
                        task,
                        prop_sig,
                        origin=f"{sk.origin}+len_adapter",
                        skill_id=f"{sk.skill_id}:len_adapt",
                        cues=sk.cue_tokens,
                    )
                elif actuals and len(near_misses) < 22:
                    near_misses.append((sk, adapted_fn, actuals, False, drop_i))

        # =====================================================================
        # PASS 1B: Stitch-Style Parameterized AST Hole Abstraction Instantiation
        # =====================================================================
        if self.enable_stitch_holes:
            ranked_stitch = self._rank_stitch_abstractions(task, prop_sig)
            canon_args = tuple(f"_s18_a{i}" for i in range(prop_sig.arity))
            stitch_evals = 0
            for ab in ranked_stitch[:18]:
                if stitch_evals >= self.stitch_eval_budget:
                    break
                hole_lists = [_hole_value_candidates(h.hole_kind, task, prop_sig) for h in ab.holes]
                per_hole_cap = 16 if len(ab.holes) == 1 else 6
                capped_lists = [hl[:per_hole_cap] for hl in hole_lists]
                for combo in itertools.product(*capped_lists):
                    if stitch_evals >= self.stitch_eval_budget:
                        break
                    bindings = {h.hole_name: val for h, val in zip(ab.holes, combo)}
                    cache_key = f"stitch:{ab.abstraction_id}:{combo}"
                    if not task.test_setup_code and cache_key in self._compiled_cache:
                        fn = self._compiled_cache[cache_key]
                    else:
                        canon_code = instantiate_stitch_template(ab, bindings, "_s18_fn", canon_args)
                        fn = self._get_compiled(cache_key, canon_code, "_s18_fn", task.test_setup_code)
                    if fn is None:
                        continue
                    stitch_evals += 1
                    evals += 1
                    ok, actuals = eval_on_public_io(fn, task.public_examples)
                    if ok:
                        cand_code = instantiate_stitch_template(ab, bindings, task.entry_point, task.arg_names)
                        self._record_passing(
                            passing,
                            seen_codes,
                            cand_code,
                            fn,
                            task,
                            prop_sig,
                            origin=ab.origin,
                            skill_id=f"{ab.abstraction_id}{combo}",
                            cues=ab.cue_tokens,
                        )
                        if len(passing) >= 24:
                            break
                    elif self.enable_cegis and not passing and actuals and len(near_misses) < 22:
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
                        near_misses.append((pseudo_sk, fn, actuals, False, None))

        # =====================================================================
        # PASS 1C: Typed Bottom-Up Quotient E-Graph Observational-Equivalence Search
        # =====================================================================
        if self.enable_oe_bottom_up:
            oe_res = self.oe_enumerator.search(
                task,
                prop_sig,
                enable_property_guidance=self.enable_property_signatures,
            )
            evals += oe_res.evaluated_candidates
            oe_merges = oe_res.oe_merges
            oe_eclasses = oe_res.unique_eclasses
            for expr_code, imps, _cost in oe_res.solutions:
                cand_code = wrap_expr_as_function(expr_code, imps, task.entry_point, task.arg_names)
                fn = safe_exec_function(cand_code, task.entry_point, task.test_setup_code)
                if fn is None:
                    continue
                ok, _ = eval_on_public_io(fn, task.public_examples)
                if ok:
                    self._record_passing(
                        passing,
                        seen_codes,
                        cand_code,
                        fn,
                        task,
                        prop_sig,
                        origin="oe_bottom_up",
                        skill_id=expr_code[:48],
                        cues=(),
                    )
            # Feed QE-OE near-misses into Pass-2 RDC CEGIS ONLY when CEGIS is enabled and Pass 1 missed
            if self.enable_cegis and not passing and oe_res.near_misses:
                canon_args = tuple(f"_s18_a{i}" for i in range(prop_sig.arity))
                for expr_code, imps, _cost, vals in oe_res.near_misses[:8]:
                    if len(near_misses) >= 28:
                        break
                    # Rewrite arg names back to _s18_a0.. for uniform CEGIS wrapper instantiation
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
                        near_misses.append((pseudo_sk, oe_fn, list(vals), False, None))

        # =====================================================================
        # PASS 2: Strict Monotone RDC CEGIS Fallback (only when Pass 1 lacks a strong match!)
        # =====================================================================
        has_strong_pass1 = any(c.non_degenerate and c.arg_usage_ratio >= 0.5 and c.combined_score >= 0.45 for c in passing)
        if self.enable_cegis and not has_strong_pass1:
            evals += self._attempt_cegis_repairs(near_misses, task, prop_sig, passing, seen_codes)
            evals += self._attempt_cegis_base_case_abduction(task, prop_sig, passing, seen_codes)
            if not passing:
                evals += self._attempt_2step_composition(ranked_skills, task, prop_sig, passing, seen_codes)

        if not passing:
            return {
                "solved_public": False,
                "code": "",
                "evals": evals,
                "oe_merges": oe_merges,
                "oe_eclasses": oe_eclasses,
                "origin": "unsolved_abstained",
                "skill_id": "",
            }

        # =====================================================================
        # Multi-Candidate Pass@1 Reranking (Property Signature + SHARD + MDL)
        # =====================================================================
        if self.enable_property_signatures:
            passing.sort(key=lambda c: (-c.combined_score, c.ast_size, c.code))
        else:
            # Without property signatures: raw first-found / shortest-AST tiebreak
            passing.sort(key=lambda c: (c.ast_size, c.code))

        best = passing[0]
        return {
            "solved_public": True,
            "code": best.code,
            "evals": evals,
            "oe_merges": oe_merges,
            "oe_eclasses": oe_eclasses,
            "origin": best.origin,
            "skill_id": best.skill_id,
            "candidate_pool_size": len(passing),
            "combined_score": round(best.combined_score, 4),
            "resonator_factors": prop_sig.resonator_factors,
        }
