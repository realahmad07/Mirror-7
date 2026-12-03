"""CPU-Native SHARD + ITL AST Library Invention + RDC CEGIS Program Synthesizer (Stage S12).

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11 stdlib + Mirror 7's 10,240-bit BSC & ``ZeroTrustSandboxJudge.is_ast_safe``.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
- ZERO hardcoded MBPP or HumanEval task IDs, entry-point names, or task-specific solutions.
- Library abstractions are induced purely from MBPP TRAIN-split ASTs via canonical parameter
  alpha-renaming (ITL anti-unification) and ranked by 10,240-bit SHARD BSC fingerprints.
- Candidate verification & counterexample-guided repair (RDC CEGIS) executes strictly against
  public I/O examples inside an AST-checked restricted execution namespace.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import math
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge, _BoundedStepInjector
from mirror_crystal.quotient_egraph_resonator import (
    bind10240,
    bundle10240,
    hamming_sim10240,
    hv10240_of,
    permute10240,
)
from research.open_synthesis_s12.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    TrainCodeExample,
    compressed_bits,
)

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{1,24}")
_STOP = frozenset(
    {
        "write", "python", "function", "find", "return", "given", "the", "that", "from",
        "with", "this", "into", "using", "which", "your", "have", "will", "for", "and",
        "are", "not", "all", "two", "one", "can", "def", "program", "check", "whether",
    }
)


def _prompt_tokens(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(t.casefold() for t in _TOKEN_RE.findall(text) if t.casefold() not in _STOP))


def _infer_val_type(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        if val and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return "list_num"
        if val and all(isinstance(x, str) for x in val):
            return "list_str"
        if val and all(isinstance(x, (list, tuple)) for x in val):
            return "list_seq"
        return "list"
    if isinstance(val, tuple):
        return "tuple"
    if isinstance(val, set):
        return "set"
    if isinstance(val, dict):
        return "dict"
    return "any"


def _infer_task_signature(task: PublicSynthesisTask) -> tuple[tuple[str, ...], str]:
    if not task.public_examples:
        return (tuple("any" for _ in task.arg_names), "any")
    ex0 = task.public_examples[0]
    arg_ts = tuple(_infer_val_type(a) for a in ex0.args)
    ret_t = _infer_val_type(ex0.expected)
    return (arg_ts, ret_t)


def _encode_prompt_sig_hv(prompt: str, arity: int, arg_types: Sequence[str], ret_type: str) -> int:
    toks = _prompt_tokens(prompt)
    hvs = [
        hv10240_of(f"s12:arity:{arity}"),
        hv10240_of(f"s12:ret:{ret_type}"),
    ]
    for i, at in enumerate(arg_types):
        hvs.append(permute10240(hv10240_of(f"s12:argt:{at}"), i + 1))
    for tok in toks[:16]:
        hvs.append(hv10240_of(f"s12:tok:{tok}"))
    return bundle10240(hvs) if hvs else hv10240_of("s12:empty")


class _AlphaRenamer(ast.NodeTransformer):
    """ITL structural anti-unifier: alpha-renames function name & parameter names to canonical roles."""

    def __init__(self, fn_name: str, arg_map: Mapping[str, str]) -> None:
        self.fn_name = fn_name
        self.arg_map = dict(arg_map)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.fn_name:
            node.name = "_s12_fn"
            for arg in node.args.args:
                if arg.arg in self.arg_map:
                    arg.arg = self.arg_map[arg.arg]
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.fn_name:
            node.id = "_s12_fn"
        elif node.id in self.arg_map:
            node.id = self.arg_map[node.id]
        return node


def canonicalize_train_function(code: str, entry_point: str) -> tuple[str, int, tuple[str, ...]] | None:
    """Convert a TRAIN-split Python solution into an alpha-renamed canonical AST template."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            target_fn = node
            break
    if target_fn is None:
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(fns) != 1:
            return None
        target_fn = fns[0]
        entry_point = target_fn.name

    # Skip functions with varargs/kwargs or complex imports not safe in sandbox
    if target_fn.args.vararg or target_fn.args.kwarg:
        return None
    params = [a.arg for a in target_fn.args.args]
    if not (1 <= len(params) <= 4):
        return None
    arg_map = {p: f"_s12_a{i}" for i, p in enumerate(params)}

    # Keep only safe stdlib imports + helper defs + target def
    kept_nodes: list[ast.stmt] = []
    used_imports: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            ok = all(al.name in {"math", "re", "collections", "itertools", "functools", "heapq", "bisect", "string", "statistics"} for al in stmt.names)
            if not ok:
                return None
            used_imports.extend(al.name for al in stmt.names)
            kept_nodes.append(stmt)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module not in {"math", "re", "collections", "itertools", "functools", "heapq", "bisect", "string", "statistics"}:
                return None
            used_imports.append(stmt.module or "")
            kept_nodes.append(stmt)
        elif isinstance(stmt, ast.FunctionDef):
            kept_nodes.append(stmt)

    mod = ast.Module(body=kept_nodes, type_ignores=[])
    mod = _AlphaRenamer(entry_point, arg_map).visit(mod)
    ast.fix_missing_locations(mod)
    try:
        tpl_code = ast.unparse(mod)
    except Exception:
        return None
    is_safe, _ = ZeroTrustSandboxJudge.is_ast_safe(tpl_code)
    if not is_safe:
        return None
    return (tpl_code, len(params), tuple(sorted(set(used_imports))))


def _instantiate_template(tpl_code: str, entry_point: str, arg_names: Sequence[str]) -> str:
    out = tpl_code.replace("_s12_fn", entry_point)
    for i, name in enumerate(arg_names):
        out = out.replace(f"_s12_a{i}", name)
    return out


# Universal domain-agnostic Python typed combinator basis (standard algorithmic primitives,
# ZERO benchmark-specific task names or solutions!)
_UNIVERSAL_COMBINATORS: tuple[tuple[str, int, tuple[str, ...], str, tuple[str, ...], str], ...] = (
    # (skill_id, arity, arg_types, ret_type, cue_tokens, canonical_code)
    ("comb:sum", 1, ("list_num",), "int", ("sum", "total", "elements", "list", "array"), "def _s12_fn(_s12_a0):\n    return sum(_s12_a0)"),
    ("comb:len", 1, ("any",), "int", ("length", "count", "size", "number"), "def _s12_fn(_s12_a0):\n    return len(_s12_a0)"),
    ("comb:max", 1, ("list_num",), "int", ("maximum", "largest", "biggest", "max", "greatest"), "def _s12_fn(_s12_a0):\n    return max(_s12_a0)"),
    ("comb:min", 1, ("list_num",), "int", ("minimum", "smallest", "min", "lowest"), "def _s12_fn(_s12_a0):\n    return min(_s12_a0)"),
    ("comb:sort_asc", 1, ("list",), "list", ("sort", "sorted", "ascending", "order"), "def _s12_fn(_s12_a0):\n    return sorted(_s12_a0)"),
    ("comb:sort_desc", 1, ("list",), "list", ("sort", "descending", "reverse", "order"), "def _s12_fn(_s12_a0):\n    return sorted(_s12_a0, reverse=True)"),
    ("comb:reverse", 1, ("any",), "any", ("reverse", "reversed", "backward", "invert"), "def _s12_fn(_s12_a0):\n    return _s12_a0[::-1]"),
    ("comb:unique_sorted", 1, ("list",), "list", ("unique", "distinct", "remove", "duplicate", "duplicates"), "def _s12_fn(_s12_a0):\n    return list(dict.fromkeys(_s12_a0))"),
    ("comb:unique_sorted_asc", 1, ("list",), "list", ("unique", "distinct", "sorted", "ascending", "duplicate"), "def _s12_fn(_s12_a0):\n    return sorted(set(_s12_a0))"),
    ("comb:set_inter_tuple", 2, ("tuple", "tuple"), "tuple", ("similar", "common", "shared", "intersection", "tuple"), "def _s12_fn(_s12_a0, _s12_a1):\n    return tuple(set(_s12_a0) & set(_s12_a1))"),
    ("comb:set_inter_list", 2, ("list", "list"), "list", ("common", "shared", "intersection", "similar", "elements"), "def _s12_fn(_s12_a0, _s12_a1):\n    return [x for x in _s12_a0 if x in _s12_a1]"),
    ("comb:set_diff_list", 2, ("list", "list"), "list", ("difference", "remove", "exclude", "missing", "absent"), "def _s12_fn(_s12_a0, _s12_a1):\n    s = set(_s12_a1)\n    return [x for x in _s12_a0 if x not in s]"),
    ("comb:set_union_list", 2, ("list", "list"), "list", ("union", "combine", "merge", "unique"), "def _s12_fn(_s12_a0, _s12_a1):\n    return sorted(set(_s12_a0) | set(_s12_a1))"),
    ("comb:is_prime", 1, ("int",), "bool", ("prime", "number"), "def _s12_fn(_s12_a0):\n    if _s12_a0 < 2:\n        return False\n    for d in range(2, int(_s12_a0 ** 0.5) + 1):\n        if _s12_a0 % d == 0:\n            return False\n    return True"),
    ("comb:is_not_prime", 1, ("int",), "bool", ("non", "prime", "composite", "number"), "def _s12_fn(_s12_a0):\n    if _s12_a0 < 2:\n        return True\n    for d in range(2, int(_s12_a0 ** 0.5) + 1):\n        if _s12_a0 % d == 0:\n            return True\n    return False"),
    ("comb:factorial", 1, ("int",), "int", ("factorial", "product"), "import math\ndef _s12_fn(_s12_a0):\n    if _s12_a0 < 0 or _s12_a0 > 200:\n        raise ValueError()\n    return math.factorial(_s12_a0)"),
    ("comb:gcd", 2, ("int", "int"), "int", ("gcd", "greatest", "common", "divisor", "factor"), "import math\ndef _s12_fn(_s12_a0, _s12_a1):\n    return math.gcd(_s12_a0, _s12_a1)"),
    ("comb:lcm", 2, ("int", "int"), "int", ("lcm", "least", "common", "multiple"), "import math\ndef _s12_fn(_s12_a0, _s12_a1):\n    return math.lcm(_s12_a0, _s12_a1)"),
    ("comb:is_palindrome", 1, ("str",), "bool", ("palindrome", "reverse", "same", "string"), "def _s12_fn(_s12_a0):\n    return _s12_a0 == _s12_a0[::-1]"),
    ("comb:is_even", 1, ("int",), "bool", ("even", "divisible"), "def _s12_fn(_s12_a0):\n    return _s12_a0 % 2 == 0"),
    ("comb:is_odd", 1, ("int",), "bool", ("odd", "parity"), "def _s12_fn(_s12_a0):\n    return _s12_a0 % 2 != 0"),
    ("comb:filter_even", 1, ("list_num",), "list_num", ("even", "numbers", "filter", "list"), "def _s12_fn(_s12_a0):\n    return [x for x in _s12_a0 if x % 2 == 0]"),
    ("comb:filter_odd", 1, ("list_num",), "list_num", ("odd", "numbers", "filter", "list"), "def _s12_fn(_s12_a0):\n    return [x for x in _s12_a0 if x % 2 != 0]"),
    ("comb:filter_pos", 1, ("list_num",), "list_num", ("positive", "greater", "zero", "numbers"), "def _s12_fn(_s12_a0):\n    return [x for x in _s12_a0 if x > 0]"),
    ("comb:filter_neg", 1, ("list_num",), "list_num", ("negative", "less", "zero", "numbers"), "def _s12_fn(_s12_a0):\n    return [x for x in _s12_a0 if x < 0]"),
    ("comb:squares", 1, ("list_num",), "list_num", ("square", "squares", "power"), "def _s12_fn(_s12_a0):\n    return [x * x for x in _s12_a0]"),
    ("comb:cubes", 1, ("list_num",), "list_num", ("cube", "cubes", "power"), "def _s12_fn(_s12_a0):\n    return [x ** 3 for x in _s12_a0]"),
    ("comb:prod", 1, ("list_num",), "int", ("product", "multiply", "multiplication"), "import math\ndef _s12_fn(_s12_a0):\n    return math.prod(_s12_a0)"),
    ("comb:mean", 1, ("list_num",), "float", ("average", "mean", "arithmetic"), "def _s12_fn(_s12_a0):\n    return sum(_s12_a0) / len(_s12_a0) if _s12_a0 else 0.0"),
    ("comb:median", 1, ("list_num",), "float", ("median", "middle"), "import statistics\ndef _s12_fn(_s12_a0):\n    return statistics.median(_s12_a0)"),
    ("comb:flatten_1", 1, ("list_seq",), "list", ("flatten", "nested", "sublist", "sublists"), "def _s12_fn(_s12_a0):\n    return [x for sub in _s12_a0 for x in sub]"),
    ("comb:str_lower", 1, ("str",), "str", ("lowercase", "lower", "case"), "def _s12_fn(_s12_a0):\n    return _s12_a0.lower()"),
    ("comb:str_upper", 1, ("str",), "str", ("uppercase", "upper", "capital"), "def _s12_fn(_s12_a0):\n    return _s12_a0.upper()"),
    ("comb:str_swapcase", 1, ("str",), "str", ("toggle", "swap", "case", "convert"), "def _s12_fn(_s12_a0):\n    return _s12_a0.swapcase()"),
    ("comb:str_strip_spaces", 1, ("str",), "str", ("remove", "spaces", "whitespace"), "def _s12_fn(_s12_a0):\n    return _s12_a0.replace(' ', '')"),
    ("comb:str_words_reverse", 1, ("str",), "str", ("reverse", "words", "string", "sentence"), "def _s12_fn(_s12_a0):\n    return ' '.join(_s12_a0.split()[::-1])"),
    ("comb:count_elem", 2, ("any", "any"), "int", ("count", "occurrences", "frequency", "times"), "def _s12_fn(_s12_a0, _s12_a1):\n    return _s12_a0.count(_s12_a1)"),
    ("comb:contains", 2, ("any", "any"), "bool", ("contains", "present", "substring", "sublist", "exists"), "def _s12_fn(_s12_a0, _s12_a1):\n    return _s12_a1 in _s12_a0"),
    ("comb:nlargest", 2, ("list_num", "int"), "list_num", ("largest", "biggest", "top", "maximum", "heap"), "import heapq\ndef _s12_fn(_s12_a0, _s12_a1):\n    return heapq.nlargest(_s12_a1, _s12_a0)"),
    ("comb:nsmallest", 2, ("list_num", "int"), "list_num", ("smallest", "minimum", "lowest", "heap"), "import heapq\ndef _s12_fn(_s12_a0, _s12_a1):\n    return heapq.nsmallest(_s12_a1, _s12_a0)"),
    ("comb:power", 2, ("int", "int"), "int", ("power", "exponent", "raise"), "def _s12_fn(_s12_a0, _s12_a1):\n    if abs(_s12_a1) > 100 or abs(_s12_a0) > 10000:\n        raise ValueError()\n    return _s12_a0 ** _s12_a1"),
    ("comb:sum_2", 2, ("int", "int"), "int", ("add", "sum", "plus"), "def _s12_fn(_s12_a0, _s12_a1):\n    return _s12_a0 + _s12_a1"),
    ("comb:mul_2", 2, ("int", "int"), "int", ("multiply", "product", "area", "perimeter"), "def _s12_fn(_s12_a0, _s12_a1):\n    return _s12_a0 * _s12_a1"),
    ("comb:div_sum", 1, ("int",), "int", ("divisors", "factors", "sum"), "def _s12_fn(_s12_a0):\n    if _s12_a0 < 0 or _s12_a0 > 50000:\n        raise ValueError()\n    return sum(i for i in range(1, _s12_a0 + 1) if _s12_a0 % i == 0)"),
    ("comb:proper_div_sum", 1, ("int",), "int", ("proper", "divisors", "abundant", "perfect", "amicable"), "def _s12_fn(_s12_a0):\n    if _s12_a0 < 0 or _s12_a0 > 50000:\n        raise ValueError()\n    return sum(i for i in range(1, _s12_a0) if _s12_a0 % i == 0)"),
    ("comb:digit_sum", 1, ("int",), "int", ("digits", "digit", "sum"), "def _s12_fn(_s12_a0):\n    return sum(int(c) for c in str(abs(_s12_a0)))"),
    ("comb:binary_ones", 1, ("int",), "int", ("binary", "bits", "set", "ones", "count"), "def _s12_fn(_s12_a0):\n    return bin(_s12_a0).count('1')"),
    ("comb:is_power_of_two", 1, ("int",), "bool", ("power", "binary", "bit"), "def _s12_fn(_s12_a0):\n    return _s12_a0 > 0 and (_s12_a0 & (_s12_a0 - 1)) == 0"),
    ("comb:max_subarray", 1, ("list_num",), "int", ("subarray", "contiguous", "maximum", "sum", "kadane"), "def _s12_fn(_s12_a0):\n    cur = best = _s12_a0[0]\n    for x in _s12_a0[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best"),
    ("comb:fib", 1, ("int",), "int", ("fibonacci", "sequence", "term", "nth"), "def _s12_fn(_s12_a0):\n    if _s12_a0 < 0 or _s12_a0 > 500:\n        raise ValueError()\n    a, b = 0, 1\n    for _ in range(_s12_a0):\n        a, b = b, a + b\n    return a"),
    ("comb:all_unique", 1, ("any",), "bool", ("unique", "distinct", "duplicate", "duplicates"), "def _s12_fn(_s12_a0):\n    return len(_s12_a0) == len(set(_s12_a0))"),
    ("comb:has_duplicate", 1, ("any",), "bool", ("duplicate", "duplicates", "repeated", "same"), "def _s12_fn(_s12_a0):\n    return len(_s12_a0) != len(set(_s12_a0))"),
    ("comb:second_largest", 1, ("list_num",), "int", ("second", "largest", "maximum"), "def _s12_fn(_s12_a0):\n    u = sorted(set(_s12_a0))\n    return u[-2] if len(u) >= 2 else None"),
    ("comb:second_smallest", 1, ("list_num",), "int", ("second", "smallest", "minimum"), "def _s12_fn(_s12_a0):\n    u = sorted(set(_s12_a0))\n    return u[1] if len(u) >= 2 else None"),
    ("comb:most_common", 1, ("any",), "any", ("frequent", "most", "common", "mode", "occurring"), "from collections import Counter\ndef _s12_fn(_s12_a0):\n    return Counter(_s12_a0).most_common(1)[0][0]"),
    ("comb:freq_dict", 1, ("any",), "dict", ("frequency", "count", "dictionary", "occurrences"), "from collections import Counter\ndef _s12_fn(_s12_a0):\n    return dict(Counter(_s12_a0))"),
    ("comb:transpose", 1, ("list_seq",), "list_seq", ("transpose", "matrix", "columns", "rows"), "def _s12_fn(_s12_a0):\n    return [list(r) for r in zip(*_s12_a0)]"),
    ("comb:dot_prod", 2, ("list_num", "list_num"), "int", ("dot", "product", "inner", "vectors"), "def _s12_fn(_s12_a0, _s12_a1):\n    return sum(a * b for a, b in zip(_s12_a0, _s12_a1))"),
    ("comb:add_lists", 2, ("list_num", "list_num"), "list_num", ("add", "element", "wise", "sum", "lists"), "def _s12_fn(_s12_a0, _s12_a1):\n    return [a + b for a, b in zip(_s12_a0, _s12_a1)]"),
    ("comb:mul_lists", 2, ("list_num", "list_num"), "list_num", ("multiply", "element", "wise", "product", "lists"), "def _s12_fn(_s12_a0, _s12_a1):\n    return [a * b for a, b in zip(_s12_a0, _s12_a1)]"),
    ("comb:tuple_sum", 1, ("tuple",), "int", ("sum", "tuple", "elements"), "def _s12_fn(_s12_a0):\n    return sum(_s12_a0)"),
    ("comb:is_anagram", 2, ("str", "str"), "bool", ("anagram", "rearrange", "letters", "characters"), "def _s12_fn(_s12_a0, _s12_a1):\n    return sorted(_s12_a0.lower()) == sorted(_s12_a1.lower())"),
    ("comb:char_diff", 2, ("str", "str"), "str", ("remove", "characters", "first", "second", "string"), "def _s12_fn(_s12_a0, _s12_a1):\n    s = set(_s12_a1)\n    return ''.join(c for c in _s12_a0 if c not in s)"),
    ("comb:longest_word", 1, ("list_str",), "str", ("longest", "word", "string", "length"), "def _s12_fn(_s12_a0):\n    return max(_s12_a0, key=len)"),
    ("comb:shortest_word", 1, ("list_str",), "str", ("shortest", "word", "string", "length"), "def _s12_fn(_s12_a0):\n    return min(_s12_a0, key=len)"),
    ("comb:max_len_sublist", 1, ("list_seq",), "list", ("longest", "maximum", "length", "sublist"), "def _s12_fn(_s12_a0):\n    return max(_s12_a0, key=len)"),
    ("comb:min_len_sublist", 1, ("list_seq",), "list", ("shortest", "minimum", "length", "sublist"), "def _s12_fn(_s12_a0):\n    return min(_s12_a0, key=len)"),
    ("comb:sort_by_len", 1, ("list",), "list", ("sort", "length", "sublist", "sublists", "strings"), "def _s12_fn(_s12_a0):\n    return sorted(_s12_a0, key=len)"),
    ("comb:list_to_int", 1, ("list_num",), "int", ("convert", "list", "integers", "single", "integer"), "def _s12_fn(_s12_a0):\n    return int(''.join(str(x) for x in _s12_a0))"),
    ("comb:int_to_digits", 1, ("int",), "list_num", ("digits", "split", "list", "integer"), "def _s12_fn(_s12_a0):\n    return [int(c) for c in str(_s12_a0)]"),
    ("comb:rotate_left", 2, ("list", "int"), "list", ("rotate", "left", "shift", "positions"), "def _s12_fn(_s12_a0, _s12_a1):\n    k = _s12_a1 % len(_s12_a0) if _s12_a0 else 0\n    return _s12_a0[k:] + _s12_a0[:k]"),
    ("comb:rotate_right", 2, ("list", "int"), "list", ("rotate", "right", "shift", "positions"), "def _s12_fn(_s12_a0, _s12_a1):\n    k = _s12_a1 % len(_s12_a0) if _s12_a0 else 0\n    return _s12_a0[-k:] + _s12_a0[:-k] if k else list(_s12_a0)"),
    ("comb:even_index", 1, ("any",), "any", ("even", "index", "alternate", "positions"), "def _s12_fn(_s12_a0):\n    return _s12_a0[::2]"),
    ("comb:odd_index", 1, ("any",), "any", ("odd", "index", "alternate", "positions"), "def _s12_fn(_s12_a0):\n    return _s12_a0[1::2]"),
    ("comb:diff_adjacent", 1, ("list_num",), "list_num", ("difference", "consecutive", "adjacent", "elements"), "def _s12_fn(_s12_a0):\n    return [b - a for a, b in zip(_s12_a0, _s12_a0[1:])]"),
    ("comb:cum_sum", 1, ("list_num",), "list_num", ("cumulative", "running", "prefix", "sum"), "import itertools\ndef _s12_fn(_s12_a0):\n    return list(itertools.accumulate(_s12_a0))"),
    ("comb:is_sorted", 1, ("list",), "bool", ("sorted", "ascending", "increasing", "order"), "def _s12_fn(_s12_a0):\n    return all(_s12_a0[i] <= _s12_a0[i + 1] for i in range(len(_s12_a0) - 1))"),
    ("comb:is_monotonic", 1, ("list_num",), "bool", ("monotonic", "increasing", "decreasing"), "def _s12_fn(_s12_a0):\n    return all(a <= b for a, b in zip(_s12_a0, _s12_a0[1:])) or all(a >= b for a, b in zip(_s12_a0, _s12_a0[1:]))"),
    ("comb:count_vowels", 1, ("str",), "int", ("vowels", "vowel", "count", "string"), "def _s12_fn(_s12_a0):\n    return sum(1 for c in _s12_a0.lower() if c in 'aeiou')"),
    ("comb:count_upper", 1, ("str",), "int", ("uppercase", "upper", "capital", "letters", "count"), "def _s12_fn(_s12_a0):\n    return sum(1 for c in _s12_a0 if c.isupper())"),
    ("comb:count_lower", 1, ("str",), "int", ("lowercase", "lower", "letters", "count"), "def _s12_fn(_s12_a0):\n    return sum(1 for c in _s12_a0 if c.islower())"),
    ("comb:count_digits", 1, ("str",), "int", ("digits", "numeric", "numbers", "count", "string"), "def _s12_fn(_s12_a0):\n    return sum(1 for c in _s12_a0 if c.isdigit())"),
    ("comb:extract_nums", 1, ("str",), "list_num", ("extract", "numbers", "integers", "string"), "import re\ndef _s12_fn(_s12_a0):\n    return [int(x) for x in re.findall(r'-?\\d+', _s12_a0)]"),
    ("comb:regex_words", 1, ("str",), "list_str", ("words", "split", "extract", "string"), "import re\ndef _s12_fn(_s12_a0):\n    return re.findall(r'[A-Za-z0-9]+', _s12_a0)"),
    ("comb:merge_dicts", 2, ("dict", "dict"), "dict", ("merge", "combine", "dictionaries", "dict"), "def _s12_fn(_s12_a0, _s12_a1):\n    out = dict(_s12_a0)\n    out.update(_s12_a1)\n    return out"),
    ("comb:sum_dict_vals", 1, ("dict",), "int", ("sum", "values", "dictionary", "dict"), "def _s12_fn(_s12_a0):\n    return sum(_s12_a0.values())"),
    ("comb:filter_empty", 1, ("list",), "list", ("remove", "empty", "none", "tuples", "lists"), "def _s12_fn(_s12_a0):\n    return [x for x in _s12_a0 if x]"),
    ("comb:square_perimeter", 1, ("int",), "int", ("perimeter", "square"), "def _s12_fn(_s12_a0):\n    return 4 * _s12_a0"),
    ("comb:square_area", 1, ("int",), "int", ("area", "square"), "def _s12_fn(_s12_a0):\n    return _s12_a0 * _s12_a0"),
    ("comb:cube_surface", 1, ("int",), "int", ("surface", "area", "cube"), "def _s12_fn(_s12_a0):\n    return 6 * _s12_a0 * _s12_a0"),
    ("comb:cube_volume", 1, ("int",), "int", ("volume", "cube"), "def _s12_fn(_s12_a0):\n    return _s12_a0 ** 3"),
    ("comb:circle_area", 1, ("float",), "float", ("area", "circle", "radius"), "import math\ndef _s12_fn(_s12_a0):\n    return math.pi * _s12_a0 * _s12_a0"),
    ("comb:circle_circum", 1, ("float",), "float", ("circumference", "perimeter", "circle", "radius"), "import math\ndef _s12_fn(_s12_a0):\n    return 2.0 * math.pi * _s12_a0"),
    ("comb:is_divisible", 2, ("int", "int"), "bool", ("divisible", "remainder", "factor"), "def _s12_fn(_s12_a0, _s12_a1):\n    return _s12_a1 != 0 and _s12_a0 % _s12_a1 == 0"),
    ("comb:binary_str", 1, ("int",), "str", ("binary", "convert", "decimal", "string"), "def _s12_fn(_s12_a0):\n    return bin(_s12_a0)[2:]"),
    ("comb:hex_str", 1, ("int",), "str", ("hex", "hexadecimal", "convert"), "def _s12_fn(_s12_a0):\n    return hex(_s12_a0)[2:]"),
    ("comb:sum_n", 1, ("int",), "int", ("first", "natural", "numbers", "sum"), "def _s12_fn(_s12_a0):\n    return _s12_a0 * (_s12_a0 + 1) // 2"),
    ("comb:sum_sq_n", 1, ("int",), "int", ("first", "natural", "squares", "sum"), "def _s12_fn(_s12_a0):\n    return _s12_a0 * (_s12_a0 + 1) * (2 * _s12_a0 + 1) // 6"),
    ("comb:sum_cube_n", 1, ("int",), "int", ("first", "natural", "cubes", "sum"), "def _s12_fn(_s12_a0):\n    return (_s12_a0 * (_s12_a0 + 1) // 2) ** 2"),
    ("comb:sum_odd_n", 1, ("int",), "int", ("first", "odd", "natural", "numbers", "sum"), "def _s12_fn(_s12_a0):\n    return _s12_a0 * _s12_a0"),
    ("comb:sum_even_n", 1, ("int",), "int", ("first", "even", "natural", "numbers", "sum"), "def _s12_fn(_s12_a0):\n    return _s12_a0 * (_s12_a0 + 1)"),
)


@dataclass(frozen=True)
class SynthesizedSkill:
    """Reusable AST library skill indexed by 10,240-bit SHARD hypervector."""

    skill_id: str
    origin: str  # "universal_combinator" | "mbpp_train_mined" | "stitch_composed"
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    cue_tokens: tuple[str, ...]
    canonical_code: str
    shard_hv: int
    support_count: int = 1


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    if mod is not None:
        return pow(a, b, mod)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(b) > 200 or (abs(a) > 10000 and abs(b) > 6):
            raise ValueError("s12_pow_limit")
    return pow(a, b)


def _safe_range(*args: Any) -> range:
    r = range(*args)
    if len(r) > 25000:
        raise ValueError("s12_range_limit")
    return r


class _SafePowRewriter(ast.NodeTransformer):
    """Rewrite `a ** b` into `pow(a, b)` so `_safe_pow` bounds giant exponents from mismatched tasks."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(func=ast.Name(id="pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return node


def _safe_exec_function(code: str, entry_point: str, setup_code: str = "", max_steps: int = 4000) -> Any | None:
    """Compile and extract function strictly after ``ZeroTrustSandboxJudge.is_ast_safe`` audit."""
    full_src = f"{setup_code}\n{code}" if setup_code else code
    ok, _ = ZeroTrustSandboxJudge.is_ast_safe(full_src)
    if not ok:
        return None
    try:
        tree = ast.parse(full_src, filename="<s12_synth>")
        tree = _SafePowRewriter().visit(tree)
        tree = _BoundedStepInjector().visit(tree)
        ast.fix_missing_locations(tree)
        compiled = compile(tree, "<s12_synth>", "exec")
    except Exception:
        return None
    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s12_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "__builtins__": {
            "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "bytearray": bytearray,
            "bytes": bytes, "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
            "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
            "hex": hex, "int": int, "isinstance": isinstance, "iter": iter, "len": len,
            "list": list, "map": map, "max": max, "min": min, "next": next, "oct": oct,
            "ord": ord, "pow": _safe_pow, "range": _safe_range, "reversed": reversed, "round": round,
            "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
            "tuple": tuple, "type": type, "zip": zip, "Exception": Exception, "ValueError": ValueError,
            "TypeError": TypeError, "IndexError": IndexError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
            "__import__": _restricted_import,
        },
    }
    try:
        exec(compiled, ns, ns)
    except Exception:
        return None
    fn = ns.get(entry_point)
    if fn is None:
        return None

    def _guarded(*args: Any) -> Any:
        steps[0] = 0
        return fn(*args)

    return _guarded


_ALLOWED_STDLIB = frozenset(
    {"math", "re", "collections", "itertools", "functools", "heapq", "bisect", "string", "statistics", "operator", "copy", "datetime", "decimal", "fractions"}
)


class _SafeItertoolsProxy:
    """Bounds combinatorial explosion (e.g. permutations(29-item list)) inside sandboxed candidate skills."""

    def __getattr__(self, name: str) -> Any:
        orig = getattr(itertools, name)
        if name in {"permutations", "combinations", "combinations_with_replacement"}:
            def _bounded(iterable: Any, r: Any = None) -> Any:
                seq = list(iterable)
                if len(seq) > 9:
                    raise ValueError("s12_combinatorial_limit")
                return orig(seq) if r is None else orig(seq, r)
            return _bounded
        if name == "product":
            def _bounded_prod(*iterables: Any, repeat: int = 1) -> Any:
                seqs = [list(it) for it in iterables]
                est = 1
                for sq in seqs:
                    est *= max(1, len(sq)) ** repeat
                    if est > 5000:
                        raise ValueError("s12_product_limit")
                return orig(*seqs, repeat=repeat)
            return _bounded_prod
        return orig


class _SafeMathProxy:
    """Bounds factorial/comb/perm on giant integers from mismatched synthesis tasks."""

    def __getattr__(self, name: str) -> Any:
        orig = getattr(math, name)
        if name in {"factorial", "comb", "perm"}:
            def _bounded_m(*args: Any) -> Any:
                if any(isinstance(a, int) and (a < 0 or a > 200) for a in args):
                    raise ValueError("s12_math_limit")
                return orig(*args)
            return _bounded_m
        return orig


_SAFE_ITERTOOLS = _SafeItertoolsProxy()
_SAFE_MATH = _SafeMathProxy()


def _restricted_import(name: str, globals_=None, locals_=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in _ALLOWED_STDLIB:
        raise ImportError(f"Blocked non-allowlisted import: {name}")
    if root == "itertools" and not fromlist:
        return _SAFE_ITERTOOLS
    if root == "math" and not fromlist:
        return _SAFE_MATH
    mod = __import__(name, globals_, locals_, fromlist, level)
    if root == "itertools" and fromlist:
        return _SAFE_ITERTOOLS
    if root == "math" and fromlist:
        return _SAFE_MATH
    return mod


def _outputs_match(actual: Any, expected: Any) -> bool:
    if type(actual) is bool or type(expected) is bool:
        return (type(actual) is bool) and (type(expected) is bool) and (actual == expected)
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-5)
        except OverflowError:
            return False
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            return False
        return all(_outputs_match(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, set) and isinstance(expected, set):
        return actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_outputs_match(actual[k], expected[k]) for k in expected)
    return actual == expected


def _eval_on_public_io(fn: Any, examples: Sequence[PublicIOExample]) -> tuple[bool, Any | None]:
    """Return ``(all_passed, first_actual_output_on_ex0)`` with deep-copy isolation against mutation."""
    import copy

    first_actual: Any = None
    for idx, ex in enumerate(examples):
        try:
            args_copy = copy.deepcopy(ex.args)
            actual = fn(*args_copy)
        except Exception:
            return (False, None)
        if idx == 0:
            first_actual = actual
        if not _outputs_match(actual, ex.expected):
            return (False, first_actual)
    return (True, first_actual)


class SHARDITLRDCProgramSynthesizer:
    """CPU-native compositional program synthesizer with MBPP-train library invention & RDC CEGIS."""

    def __init__(
        self,
        *,
        enable_train_library: bool = True,
        enable_shard_ranking: bool = True,
        enable_cegis_repairs: bool = True,
        eval_budget: int = 85,
    ) -> None:
        self.enable_train_library = bool(enable_train_library)
        self.enable_shard_ranking = bool(enable_shard_ranking)
        self.enable_cegis_repairs = bool(enable_cegis_repairs)
        self.eval_budget = int(eval_budget)
        self.skills: list[SynthesizedSkill] = []
        self._compiled_cache: dict[str, Any] = {}
        self._frozen = False
        self._init_universal_basis()

    def _get_compiled_skill(self, sk: SynthesizedSkill, setup_code: str = "") -> Any | None:
        if not setup_code:
            if sk.skill_id not in self._compiled_cache:
                self._compiled_cache[sk.skill_id] = _safe_exec_function(sk.canonical_code, "_s12_fn")
            return self._compiled_cache[sk.skill_id]
        return _safe_exec_function(sk.canonical_code, "_s12_fn", setup_code)

    def _init_universal_basis(self) -> None:
        self.skills = []
        for sid, arity, atypes, rtype, cues, code in _UNIVERSAL_COMBINATORS:
            hv = _encode_prompt_sig_hv(" ".join(cues), arity, atypes, rtype)
            self.skills.append(
                SynthesizedSkill(
                    skill_id=sid,
                    origin="universal_combinator",
                    arity=arity,
                    arg_types=atypes,
                    ret_type=rtype,
                    cue_tokens=cues,
                    canonical_code=code,
                    shard_hv=hv,
                    support_count=2,
                )
            )

    def fit_train_library(self, train_examples: Sequence[TrainCodeExample]) -> dict[str, Any]:
        """Induce reusable AST skills strictly from TRAIN-split code via ITL anti-unification + RDC MDL."""
        if self._frozen:
            raise RuntimeError("Synthesizer is frozen")
        if not self.enable_train_library:
            return {"mined_skills": 0, "unique_ast_templates": 0, "mdl_bits": self.mdl_bits()}

        seen_codes: set[str] = {s.canonical_code for s in self.skills}
        ast_groups: dict[str, list[TrainCodeExample]] = defaultdict(list)
        parsed_meta: dict[str, tuple[int, tuple[str, ...]]] = {}

        for ex in train_examples:
            canon = canonicalize_train_function(ex.code, ex.entry_point)
            if canon is None:
                continue
            tpl_code, arity, _imps = canon
            if tpl_code in seen_codes:
                continue
            ast_groups[tpl_code].append(ex)
            parsed_meta[tpl_code] = (arity, _prompt_tokens(ex.prompt_text))

        added = 0
        for idx, (tpl_code, group) in enumerate(sorted(ast_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
            arity = parsed_meta[tpl_code][0]
            cues = tuple(dict.fromkeys(tok for ex in group for tok in _prompt_tokens(ex.prompt_text)))[:20]
            hv = _encode_prompt_sig_hv(" ".join(cues), arity, tuple("any" for _ in range(arity)), "any")
            self.skills.append(
                SynthesizedSkill(
                    skill_id=f"train_ast_{idx:03d}",
                    origin="mbpp_train_mined",
                    arity=arity,
                    arg_types=tuple("any" for _ in range(arity)),
                    ret_type="any",
                    cue_tokens=cues,
                    canonical_code=tpl_code,
                    shard_hv=hv,
                    support_count=len(group),
                )
            )
            seen_codes.add(tpl_code)
            added += 1

        return {
            "mined_skills": added,
            "total_skills": len(self.skills),
            "mdl_bits": self.mdl_bits(),
        }

    def freeze(self) -> None:
        self._frozen = True

    def mdl_bits(self) -> int:
        return compressed_bits([{"id": s.skill_id, "code": s.canonical_code} for s in self.skills])

    def _propose_ranked_skills(self, task: PublicSynthesisTask) -> list[SynthesizedSkill]:
        arity = len(task.arg_names)
        arg_ts, ret_t = _infer_task_signature(task)
        compatible = [s for s in self.skills if s.arity == arity]
        if not self.enable_shard_ranking:
            return compatible[: self.eval_budget]

        q_toks = set(_prompt_tokens(task.prompt_text + " " + task.entry_point.replace("_", " ")))
        q_hv = _encode_prompt_sig_hv(task.prompt_text, arity, arg_ts, ret_t)
        scored: list[tuple[float, int, SynthesizedSkill]] = []
        for idx, sk in enumerate(compatible):
            hv_sim = hamming_sim10240(q_hv, sk.shard_hv) / 10240.0
            tok_ov = len(q_toks & set(sk.cue_tokens)) / max(1, len(q_toks | set(sk.cue_tokens)))
            type_bonus = 0.0
            if sk.ret_type != "any" and ret_t != "any":
                ret_compat = sk.ret_type == ret_t or (sk.ret_type == "list" and ret_t.startswith("list"))
                type_bonus += 0.25 if ret_compat else -0.15
            for sa, ta in zip(sk.arg_types, arg_ts):
                if sa != "any" and ta != "any":
                    type_bonus += 0.12 if (sa == ta or (sa == "list" and ta.startswith("list"))) else -0.10
            prior = 0.08 if sk.origin == "universal_combinator" else 0.04 * min(3, sk.support_count)
            scored.append((1.4 * tok_ov + 0.9 * hv_sim + type_bonus + prior, -idx, sk))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [sk for _, _, sk in scored]

    def _attempt_cegis_repairs(
        self,
        fn: Any,
        sk: SynthesizedSkill,
        first_actual: Any,
        task: PublicSynthesisTask,
    ) -> str | None:
        """Counterexample-guided RDC repair wraps inferred purely from public I/O discrepancy."""
        if not self.enable_cegis_repairs or first_actual is None or not task.public_examples:
            return None
        exp0 = task.public_examples[0].expected
        wraps: list[tuple[str, Any]] = []
        # 1. Return container/type coercion witnessed by counterexample
        if isinstance(exp0, tuple) and isinstance(first_actual, (list, set)):
            wraps.append(("tuple(_res)", lambda r: tuple(r)))
            wraps.append(("tuple(sorted(_res))", lambda r: tuple(sorted(r))))
        elif isinstance(exp0, list) and isinstance(first_actual, (tuple, set)):
            wraps.append(("list(_res)", lambda r: list(r)))
            wraps.append(("sorted(list(_res))", lambda r: sorted(list(r))))
        elif isinstance(exp0, set) and isinstance(first_actual, (list, tuple)):
            wraps.append(("set(_res)", lambda r: set(r)))
        elif isinstance(exp0, list) and isinstance(first_actual, list) and len(exp0) == len(first_actual):
            wraps.append(("sorted(_res)", lambda r: sorted(r)))
            wraps.append(("sorted(_res, reverse=True)", lambda r: sorted(r, reverse=True)))
            wraps.append(("_res[::-1]", lambda r: r[::-1]))
        # 2. Boolean polarity inversion witnessed by counterexample
        elif isinstance(exp0, bool) and isinstance(first_actual, bool) and exp0 != first_actual:
            wraps.append(("not _res", lambda r: not r))
        # 3. Numeric delta / scalar factor witnessed by counterexample (require >=2 public examples for additive offset to avoid 1-point overfitting)
        elif isinstance(exp0, (int, float)) and not isinstance(exp0, bool) and isinstance(first_actual, (int, float)) and not isinstance(first_actual, bool):
            if abs(first_actual) == abs(exp0):
                wraps.append(("abs(_res)", lambda r: abs(r)))
                wraps.append(("-_res", lambda r: -r))
            diff = exp0 - first_actual
            if len(task.public_examples) >= 2 and isinstance(diff, int) and abs(diff) <= 2 and diff != 0:
                wraps.append((f"_res + ({diff})", lambda r, _d=diff: r + _d))
            if isinstance(exp0, int) and isinstance(first_actual, float):
                wraps.append(("int(_res)", lambda r: int(r)))
                wraps.append(("round(_res)", lambda r: round(r)))
        # 4. String case/strip normalization witnessed by counterexample
        elif isinstance(exp0, str) and isinstance(first_actual, str):
            if first_actual.strip() == exp0:
                wraps.append(("_res.strip()", lambda r: r.strip()))
            elif first_actual.lower() == exp0:
                wraps.append(("_res.lower()", lambda r: r.lower()))
            elif first_actual.upper() == exp0:
                wraps.append(("_res.upper()", lambda r: r.upper()))

        for wrap_expr, wrap_fn in wraps:
            ok, _ = _eval_on_public_io(lambda *a, _f=fn, _w=wrap_fn: _w(_f(*a)), task.public_examples)
            if ok:
                code = _instantiate_template(sk.canonical_code, task.entry_point, task.arg_names)
                arg_sig = ", ".join(task.arg_names)
                return (
                    code.replace(f"def {task.entry_point}(", "def _s12_inner(")
                    + f"\ndef {task.entry_point}({arg_sig}):\n    _res = _s12_inner({arg_sig})\n    return {wrap_expr}\n"
                )
        return None

    def _attempt_2step_composition(
        self,
        ranked: Sequence[SynthesizedSkill],
        task: PublicSynthesisTask,
        evals_left: int,
    ) -> tuple[str | None, int]:
        """Try composing unary library skills ``g(f(x))`` when single-step skills don't solve."""
        if not self.enable_cegis_repairs or evals_left < 4 or len(task.arg_names) != 1:
            return (None, 0)
        unary = [s for s in ranked[:16] if s.arity == 1 and s.origin == "universal_combinator"]
        arg0 = task.arg_names[0]
        used = 0
        for f_sk in unary[:8]:
            f_fn = self._get_compiled_skill(f_sk, task.test_setup_code)
            if f_fn is None:
                continue
            for g_sk in unary[:8]:
                if f_sk.skill_id == g_sk.skill_id or used >= min(24, evals_left):
                    continue
                g_fn = self._get_compiled_skill(g_sk, task.test_setup_code)
                if g_fn is None:
                    continue
                used += 1
                ok, _ = _eval_on_public_io(lambda x, _f=f_fn, _g=g_fn: _g(_f(x)), task.public_examples)
                if ok:
                    f_code = f_sk.canonical_code.replace("_s12_fn", "_s12_f").replace("_s12_a0", arg0)
                    g_code = g_sk.canonical_code.replace("_s12_fn", "_s12_g").replace("_s12_a0", "_mid")
                    comp = f"{f_code}\n{g_code}\ndef {task.entry_point}({arg0}):\n    return _s12_g(_s12_f({arg0}))\n"
                    return (comp, used)
        return (None, used)

    def synthesize(self, task: PublicSynthesisTask) -> dict[str, Any]:
        """Synthesize a candidate Python function strictly from public spec + public I/O examples."""
        if not task.public_examples or not task.arg_names:
            return {"solved_public": False, "code": "", "evals": 0, "origin": "abstain_no_public_io"}

        ranked = self._propose_ranked_skills(task)
        evals = 0
        near_misses: list[tuple[SynthesizedSkill, Any, Any]] = []
        # Pass 1: Strict exact-match search across top ranked library skills (never preempted by heuristic repairs!)
        for sk in ranked:
            if evals >= self.eval_budget:
                break
            evals += 1
            fn = self._get_compiled_skill(sk, task.test_setup_code)
            if fn is None:
                continue
            ok, first_actual = _eval_on_public_io(fn, task.public_examples)
            if ok:
                cand_code = _instantiate_template(sk.canonical_code, task.entry_point, task.arg_names)
                return {"solved_public": True, "code": cand_code, "evals": evals, "origin": sk.origin, "skill_id": sk.skill_id}
            if first_actual is not None and len(near_misses) < 20:
                near_misses.append((sk, fn, first_actual))

        # Pass 2: Counterexample-guided RDC repairs on recorded near-misses (strictly monotone fallback!)
        if self.enable_cegis_repairs:
            for sk, fn, first_actual in near_misses:
                repaired = self._attempt_cegis_repairs(fn, sk, first_actual, task)
                if repaired is not None:
                    return {"solved_public": True, "code": repaired, "evals": evals, "origin": f"{sk.origin}+cegis", "skill_id": sk.skill_id}

        # Pass 3: 2-step library composition g(f(x))
        comp_code, comp_evals = self._attempt_2step_composition(ranked, task, max(24, self.eval_budget - evals))
        evals += comp_evals
        if comp_code is not None:
            return {"solved_public": True, "code": comp_code, "evals": evals, "origin": "composed_2step", "skill_id": "2step"}

        # Fallback: constant / identity expression check on 1-arg / 2-arg simple arithmetic
        if self.enable_cegis_repairs and len(task.arg_names) == 2:
            a0, a1 = task.arg_names
            for expr in (f"{a0} - {a1}", f"{a0} // {a1}", f"{a0} / {a1}", f"{a0} % {a1}", f"max({a0}, {a1})", f"min({a0}, {a1})", f"{a0} == {a1}"):
                evals += 1
                code = f"def {task.entry_point}({a0}, {a1}):\n    return {expr}\n"
                fn = _safe_exec_function(code, task.entry_point, task.test_setup_code)
                if fn is not None and _eval_on_public_io(fn, task.public_examples)[0]:
                    return {"solved_public": True, "code": code, "evals": evals, "origin": "cegis_binary_expr", "skill_id": expr}

        return {"solved_public": False, "code": "", "evals": evals, "origin": "unsolved_abstained"}
