"""General public specification & I/O example parser for Python docstrings & assert statements.

STRICT ZERO-LEAKAGE:
- Extracts public I/O examples strictly from public specifications (MBPP ``test_list[0]``, plus
  ``test_list[1]`` ONLY when ``test_list[0]`` is boolean/ambiguous and >= 3 tests exist; and
  HumanEval public docstring examples ONLY — NEVER hidden tests or canonical solutions).
- Uses pure AST constant evaluation (ZERO ``eval`` calls!).
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Sequence
import warnings

from research.synthesis_v2_s18.contracts import PublicIOExample

_AMBIGUOUS_SINGLE_OUTPUTS: frozenset[Any] = frozenset(
    {
        0,
        1,
        -1,
        None,
        "",
        "Found a match!",
        "Not matched!",
        "Yes",
        "No",
        "YES",
        "NO",
        "yes",
        "no",
    }
)


def safe_const_eval(node: ast.AST) -> Any:
    """Safely evaluate a pure Python literal/constant AST node (supports set(), tuple(), -x, float('inf'), 1/2)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [safe_const_eval(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(safe_const_eval(e) for e in node.elts)
    if isinstance(node, ast.Set):
        return {safe_const_eval(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise ValueError("Dict unpack unsupported")
            out[safe_const_eval(k)] = safe_const_eval(v)
        return out
    if isinstance(node, ast.UnaryOp):
        v = safe_const_eval(node.operand)
        if isinstance(node.op, ast.USub) and isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v
        if isinstance(node.op, ast.UAdd) and isinstance(v, (int, float)) and not isinstance(v, bool):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        lv = safe_const_eval(node.left)
        rv = safe_const_eval(node.right)
        if isinstance(lv, (int, float)) and isinstance(rv, (int, float)) and not isinstance(lv, bool) and not isinstance(rv, bool):
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div) and rv != 0:
                return lv / rv
            if isinstance(node.op, ast.FloorDiv) and rv != 0:
                return lv // rv
            if isinstance(node.op, ast.Pow) and abs(rv) <= 20:
                return lv ** rv
        raise ValueError("Unsupported binop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fname = node.func.id
        args = [safe_const_eval(a) for a in node.args]
        if fname == "set":
            return set() if not args else set(args[0])
        if fname == "tuple":
            return tuple() if not args else tuple(args[0])
        if fname == "list":
            return list() if not args else list(args[0])
        if fname == "dict" and not args:
            return {}
        if fname == "frozenset":
            return frozenset() if not args else frozenset(args[0])
        if fname == "float" and len(args) == 1 and isinstance(args[0], (int, float, str)):
            return float(args[0])
        if fname == "int" and len(args) == 1 and isinstance(args[0], (int, float, str)):
            return int(args[0])
        if fname == "complex" and 1 <= len(args) <= 2:
            return complex(*args)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
        if node.attr == "pi":
            return math.pi
        if node.attr == "e":
            return math.e
        if node.attr == "inf":
            return math.inf
    raise ValueError(f"Unsupported AST literal node: {type(node).__name__}")


def extract_entry_point_from_assert(assert_str: str) -> str | None:
    """Extract the public function name called inside an MBPP ``assert`` statement."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(assert_str.strip())
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test
    cand_node: ast.AST = test
    if isinstance(test, ast.Compare):
        cand_node = test.left
    elif isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == "isclose" and test.args:
        cand_node = test.args[0]
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        cand_node = test.operand
    # Unwrap simple wrapper calls like int(fn(...)), set(fn(...)), sorted(fn(...)), round(fn(...), k)
    if isinstance(cand_node, ast.Call) and isinstance(cand_node.func, ast.Name):
        if cand_node.func.id in {"int", "float", "set", "list", "tuple", "sorted", "round"} and cand_node.args:
            inner = cand_node.args[0]
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                return inner.func.id
        return cand_node.func.id
    return None


def parse_assert_to_io(assert_str: str, expected_fn: str) -> PublicIOExample | None:
    """Safely parse ``assert fn(...) == out`` / ``assert math.isclose(fn(...), out)`` / ``assert set(fn(...)) == ...``."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(assert_str.strip())
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test

    def _match_fn_call(node: ast.AST) -> tuple[Any, ...] | None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == expected_fn and not node.keywords:
            return tuple(safe_const_eval(a) for a in node.args)
        # Unwrap simple cast wrappers like int(fn(...)) or round(fn(...), k)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"int", "float", "round"}
            and node.args
        ):
            inner = node.args[0]
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == expected_fn and not inner.keywords:
                return tuple(safe_const_eval(a) for a in inner.args)
        return None

    # Case 1: assert fn(...) == expected  (or `is True` / `is False` / `is None`)
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            try:
                args = _match_fn_call(left)
                if args is not None:
                    return PublicIOExample(args=args, expected=safe_const_eval(right))
                args_r = _match_fn_call(right)
                if args_r is not None:
                    return PublicIOExample(args=args_r, expected=safe_const_eval(left))
            except Exception:
                return None

    # Case 2: assert math.isclose(fn(...), expected, ...)
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == "isclose":
        if len(test.args) >= 2:
            try:
                args = _match_fn_call(test.args[0])
                if args is not None:
                    return PublicIOExample(args=args, expected=safe_const_eval(test.args[1]))
            except Exception:
                return None

    # Case 3: assert fn(...)  (bare boolean True) or assert not fn(...)
    try:
        args = _match_fn_call(test)
        if args is not None:
            return PublicIOExample(args=args, expected=True)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            args_n = _match_fn_call(test.operand)
            if args_n is not None:
                return PublicIOExample(args=args_n, expected=False)
    except Exception:
        return None
    return None


def is_public_example_ambiguous(ex: PublicIOExample) -> bool:
    """Transparent criterion for when a 2nd public MBPP example may be exposed (requires >= 3 tests)."""
    exp = ex.expected
    if isinstance(exp, bool):
        return True
    if isinstance(exp, (list, tuple, set, dict)) and len(exp) == 0:
        return True
    try:
        if exp in _AMBIGUOUS_SINGLE_OUTPUTS:
            return True
    except TypeError:
        pass
    # Identity coincidence (e.g. f(x) == x on single example) makes trivial `return x` indistinguishable
    if len(ex.args) == 1 and type(ex.args[0]) is type(exp) and ex.args[0] == exp:
        return True
    return False


def select_mbpp_public_examples(tests: Sequence[str], entry_point: str) -> tuple[tuple[PublicIOExample, ...], str]:
    """Select strictly public MBPP examples: test_list[0], plus test_list[1] ONLY if boolean/ambiguous & >=3 tests."""
    if not tests:
        return ((), "none")
    io0 = parse_assert_to_io(tests[0], entry_point)
    if io0 is None:
        return ((), "unparseable_first")
    out = [io0]
    policy = "first_only"
    if len(tests) >= 3 and is_public_example_ambiguous(io0):
        io1 = parse_assert_to_io(tests[1], entry_point)
        if io1 is not None:
            out.append(io1)
            policy = "first_two_ambiguous_or_bool"
    return (tuple(out), policy)


def _annotation_to_type(ann: ast.AST | None) -> str:
    """Convert Python type annotation AST into S18 canonical type tag."""
    if ann is None:
        return "any"
    if isinstance(ann, ast.Name):
        m = {
            "int": "int",
            "float": "float",
            "str": "str",
            "bool": "bool",
            "list": "list",
            "List": "list",
            "tuple": "tuple",
            "Tuple": "tuple",
            "set": "set",
            "Set": "set",
            "dict": "dict",
            "Dict": "dict",
            "Any": "any",
        }
        return m.get(ann.id, "any")
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
        outer = ann.value.id
        inner = _annotation_to_type(ann.slice)
        if outer in {"List", "list"}:
            if inner == "int":
                return "list_int"
            if inner == "float":
                return "list_num"
            if inner == "str":
                return "list_str"
            if inner == "bool":
                return "list_bool"
            if inner.startswith("list"):
                return "list_list"
            if inner.startswith("tuple"):
                return "list_tuple"
            return "list"
        if outer in {"Tuple", "tuple"}:
            return "tuple"
        if outer in {"Dict", "dict"}:
            return "dict"
        if outer in {"Set", "set"}:
            return "set"
        if outer == "Optional":
            return inner
    return "any"


def extract_entry_and_signature(code: str, preferred_entry: str | None = None) -> tuple[str, tuple[str, ...], tuple[str, ...], str] | None:
    """Extract ``(entry_point, arg_names, declared_arg_types, declared_ret_type)`` from Python code/prompt."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    fn = None
    if preferred_entry:
        for cand in fns:
            if cand.name == preferred_entry:
                fn = cand
                break
    if fn is None:
        fn = fns[-1]
    arg_names = tuple(a.arg for a in fn.args.args)
    arg_types = tuple(_annotation_to_type(a.annotation) for a in fn.args.args)
    ret_type = _annotation_to_type(fn.returns)
    return (fn.name, arg_names, arg_types, ret_type)


def _extract_balanced_call(text: str, start_idx: int) -> tuple[str, int] | None:
    """Starting at the '(' of a call, return ``(call_substr_including_parens, end_idx)``."""
    if start_idx >= len(text) or text[start_idx] != "(":
        return None
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in {"'", '"'}:
            in_str = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return (text[start_idx : idx + 1], idx + 1)
    return None


def _try_parse_call_and_rhs(entry_point: str, call_args_str: str, rhs_str: str) -> PublicIOExample | None:
    rhs = rhs_str.strip()
    if not rhs:
        return None
    # Strip trailing explanatory comments or punctuation like trailing period/comma
    for sep in ("  #", " #", " //", " (because", " because", " since"):
        pos = rhs.find(sep)
        if pos > 0:
            rhs = rhs[:pos].strip()
    if rhs.endswith(".") and not re.search(r"\d\.$", rhs):
        rhs = rhs[:-1].strip()
    if rhs.endswith(","):
        rhs = rhs[:-1].strip()
    # Normalize lowercase boolean/null prose tokens if standalone
    if rhs == "true":
        rhs = "True"
    elif rhs == "false":
        rhs = "False"
    expr = f"assert {entry_point}{call_args_str} == {rhs}"
    return parse_assert_to_io(expr, entry_point)


def extract_docstring_public_examples(prompt: str, entry_point: str, *, max_examples: int = 4) -> tuple[PublicIOExample, ...]:
    """General Python docstring public I/O example parser (supports >>>, ==, =>, ->, returns, assert)."""
    # Extract docstring portion after the function def header if present
    doc_text = prompt
    m_def = re.search(rf"def\s+{re.escape(entry_point)}\s*\([^)]*\).*?:", prompt, flags=re.DOTALL)
    if m_def:
        doc_text = prompt[m_def.end() :]

    lines = doc_text.splitlines()
    found: list[PublicIOExample] = []
    seen_reprs: set[str] = set()

    def _add(ex: PublicIOExample | None) -> None:
        if ex is None or len(found) >= max_examples:
            return
        key = repr((ex.args, ex.expected))
        if key not in seen_reprs:
            seen_reprs.add(key)
            found.append(ex)

    # Pass 1: Standard Python doctest lines (`>>> entry_point(...)` followed by output line)
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>"):
            body = s[3:].strip()
            # Handle inline `>>> entry_point(...) == out`
            m_call = re.match(rf"^{re.escape(entry_point)}\s*(?=\()", body)
            if not m_call:
                continue
            bal = _extract_balanced_call(body, m_call.end())
            if bal is None:
                continue
            call_str, end_pos = bal
            rest = body[end_pos:].strip()
            if rest:
                m_op = re.match(r"^(?:==|=>|->|is\b)\s*(.+)$", rest)
                if m_op:
                    _add(_try_parse_call_and_rhs(entry_point, call_str, m_op.group(1)))
                    continue
            # Look at next non-empty line for doctest result
            for j in range(i + 1, min(i + 3, len(lines))):
                nxt = lines[j].strip()
                if not nxt:
                    continue
                if nxt.startswith(">>>") or nxt.startswith('"""') or nxt.startswith("'''"):
                    break
                _add(_try_parse_call_and_rhs(entry_point, call_str, nxt))
                break

    # Pass 2: General inline docstring examples (`entry_point(...) == / => / -> / returns / # returns / assert`)
    call_pat = re.compile(rf"\b{re.escape(entry_point)}\s*(?=\()")
    for i, line in enumerate(lines):
        if len(found) >= max_examples:
            break
        s = line.strip()
        if not s or s.startswith("def ") or s.startswith(">>>"):
            continue
        # Strip leading `assert ` or bullet `- ` or `* `
        s_clean = re.sub(r"^(?:[-*•]\s*)?(?:assert\s+)?", "", s)
        m = call_pat.search(s_clean)
        if not m:
            continue
        bal = _extract_balanced_call(s_clean, m.end())
        if bal is None:
            continue
        call_str, end_pos = bal
        rest = s_clean[end_pos:].strip()
        if not rest:
            # Check if output is on the next line starting with => / -> / returns
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                m_nxt = re.match(r"^(?:==|=>|->|returns?:?|output:?)\s*(.+)$", nxt, flags=re.IGNORECASE)
                if m_nxt:
                    _add(_try_parse_call_and_rhs(entry_point, call_str, m_nxt.group(1)))
            continue
        # Match connectors: ==, =>, ->, =, # =>, # returns, returns, should return, is
        m_conn = re.match(
            r"^(?:==|=>|->|(?:#\s*(?:=>|->|returns?:?|output:?))|returns?|should\s+return|gives?|outputs?|is|=)\s*:?\s*(.+)$",
            rest,
            flags=re.IGNORECASE,
        )
        if m_conn:
            _add(_try_parse_call_and_rhs(entry_point, call_str, m_conn.group(1)))

    return tuple(found)


def extract_task_constants(task_prompt: str, public_examples: Sequence[PublicIOExample]) -> dict[str, tuple[Any, ...]]:
    """Extract small task-specific constants strictly from the public prompt text and public I/O examples."""
    int_consts: list[int] = [0, 1, 2, -1, 3]
    str_consts: list[str] = ["", " ", ",", ".", "_", "-", "aeiou", "aeiouAEIOU"]
    float_consts: list[float] = [0.0, 0.5, 1.0, 2.0]

    seen_i = set(int_consts)
    seen_s = set(str_consts)
    seen_f = set(float_consts)

    # 1. Numbers mentioned in prompt (outside code def/doctest)
    for m in re.finditer(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", task_prompt):
        tok = m.group(1)
        if "." in tok:
            try:
                fv = float(tok)
                if abs(fv) <= 10000 and fv not in seen_f and len(float_consts) < 12:
                    float_consts.append(fv)
                    seen_f.add(fv)
            except ValueError:
                pass
        else:
            try:
                iv = int(tok)
                if abs(iv) <= 10000 and iv not in seen_i and len(int_consts) < 16:
                    int_consts.append(iv)
                    seen_i.add(iv)
            except ValueError:
                pass

    # 2. Quoted short string literals mentioned in prompt (e.g. 'a', 'z', ':', 'Found a match!')
    for m in re.finditer(r"""(?:'([^'\n]{1,24})'|"([^"\n]{1,24})")""", task_prompt):
        sv = m.group(1) if m.group(1) is not None else m.group(2)
        if sv and sv not in seen_s and len(str_consts) < 18:
            str_consts.append(sv)
            seen_s.add(sv)

    # 3. Expected scalar/delimiter hints strictly from public I/O examples
    for ex in public_examples:
        exp = ex.expected
        if isinstance(exp, str):
            # Extract delimiter chars present in output string but not args
            for delim in (" ", ",", ".", ":", "-", "_", "/", "\n", "|"):
                if delim in exp and delim not in seen_s:
                    str_consts.append(delim)
                    seen_s.add(delim)
            if len(exp) <= 24 and exp not in seen_s and len(str_consts) < 22:
                str_consts.append(exp)
                seen_s.add(exp)
        elif isinstance(exp, int) and not isinstance(exp, bool):
            # Note small differences with inputs (e.g. off-by-1)
            for a in ex.args:
                if isinstance(a, int) and not isinstance(a, bool):
                    d = exp - a
                    if abs(d) <= 10 and d not in seen_i and len(int_consts) < 20:
                        int_consts.append(d)
                        seen_i.add(d)

    return {
        "int": tuple(int_consts),
        "str": tuple(str_consts),
        "float": tuple(float_consts),
    }
