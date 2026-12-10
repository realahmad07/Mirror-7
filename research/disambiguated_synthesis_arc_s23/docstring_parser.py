"""Universal Docstring & Public-Assert Specification Parser for Stage S23 (Part A).

STRICT ZERO-LEAKAGE INVARIANTS:
- MBPP held-out test (`11..510`): parses strictly `test_list[0]` ONLY (`0` access to `test_list[1:]`,
  `challenge_test_list`, or `row["code"]`!).
- HumanEval-164: parses strictly from `row["prompt"]` (`0` access to `canonical_solution` or `test`!).
- Pure AST literal evaluation (`safe_const_eval_s23`) — ZERO `eval()` calls!
- Covers doctests (`>>>`), wrapped doctests (`>>> round(fn(...), k)`), inline arrow forms
  (`==>`, `=>`, `->`, `==`, `➞`, `→`, `⇒`, `returns`, `# =>`), step-chain arithmetic RHS
  (`fn(...) -> 19 - 5 - 6 = 8`), `For x = ..., y = ... the output/result should be ...`,
  `Input: ... Output: ...` blocks, docstring alias typos when arity matches, and executable
  `encode_*` helper inverse induction when `prompt` itself defines an encoder above `decode_*`.
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Sequence
import warnings

from research.synthesis_v2_s18.contracts import PublicIOExample
from research.synthesis_v2_s18.sandbox import safe_exec_function

_SAFE_TYPE_CONSTS: dict[str, type] = {
    "int": int,
    "str": str,
    "float": float,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "complex": complex,
}


def safe_const_eval_s23(node: ast.AST) -> Any:
    """Pure AST literal evaluator supporting Python literals, container constructors, and builtin type tokens."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _SAFE_TYPE_CONSTS:
            return _SAFE_TYPE_CONSTS[node.id]
        if node.id == "true":
            return True
        if node.id == "false":
            return False
        if node.id in {"null", "nil"}:
            return None
        raise ValueError(f"Unsupported Name literal: {node.id}")
    if isinstance(node, ast.List):
        return [safe_const_eval_s23(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(safe_const_eval_s23(e) for e in node.elts)
    if isinstance(node, ast.Set):
        return {safe_const_eval_s23(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise ValueError("Dict unpack unsupported")
            out[safe_const_eval_s23(k)] = safe_const_eval_s23(v)
        return out
    if isinstance(node, ast.UnaryOp):
        v = safe_const_eval_s23(node.operand)
        if isinstance(node.op, ast.USub) and isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v
        if isinstance(node.op, ast.UAdd) and isinstance(v, (int, float)) and not isinstance(v, bool):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        lv = safe_const_eval_s23(node.left)
        rv = safe_const_eval_s23(node.right)
        if isinstance(lv, str) and isinstance(rv, str) and isinstance(node.op, ast.Add) and len(lv) + len(rv) <= 500:
            return lv + rv
        if (
            isinstance(lv, (int, float))
            and isinstance(rv, (int, float))
            and not isinstance(lv, bool)
            and not isinstance(rv, bool)
        ):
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
            if isinstance(node.op, ast.Mod) and rv != 0:
                return lv % rv
            if isinstance(node.op, ast.Pow) and abs(rv) <= 20:
                return lv ** rv
        raise ValueError("Unsupported binop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fname = node.func.id
        args = [safe_const_eval_s23(a) for a in node.args]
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


def _parse_literal_text(raw_text: str) -> tuple[bool, Any]:
    """Try to parse `raw_text` as a pure constant AST literal. Returns `(ok, value)`."""
    s = raw_text.strip()
    if not s:
        return (False, None)
    # Strip trailing comments / explanations
    for sep in ("  #", " #", " //", " (because", " because", " since", " where "):
        pos = s.find(sep)
        if pos > 0:
            # Ensure '#' is not inside quotes by attempting parse first
            cand = s[:pos].strip()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    node = ast.parse(cand, mode="eval").body
                return (True, safe_const_eval_s23(node))
            except Exception:
                pass
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].strip()
    if s.endswith(","):
        s = s[:-1].strip()
    if s == "true":
        s = "True"
    elif s == "false":
        s = "False"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            node = ast.parse(s, mode="eval").body
        return (True, safe_const_eval_s23(node))
    except Exception:
        pass
    # Handle step-chain RHS like `19 - 5 - 6 = 8` -> take final segment after `=`
    if "=" in s and "==" not in s:
        rhs_tail = s.rsplit("=", 1)[-1].strip()
        if rhs_tail and rhs_tail != s:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    node = ast.parse(rhs_tail, mode="eval").body
                return (True, safe_const_eval_s23(node))
            except Exception:
                pass
    return (False, None)


def parse_single_public_mbpp_assert(assert_str: str, expected_fn: str) -> tuple[PublicIOExample | None, float]:
    """Strictly parse `test_list[0]` ONLY into `(PublicIOExample | None, float_tol)`.

    Preserves `rel_tol` / `abs_tol` when `math.isclose(..., rel_tol=0.001)` is used in `test_list[0]`,
    and supports builtin type constants like `int`/`str` in `test_list[0]`.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(assert_str.strip())
    except SyntaxError:
        return (None, 1e-5)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return (None, 1e-5)
    test = tree.body[0].test

    def _match_call(node: ast.AST) -> tuple[tuple[Any, ...] | None, float]:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == expected_fn and not node.keywords:
            return (tuple(safe_const_eval_s23(a) for a in node.args), 1e-5)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"int", "float", "round"}
            and node.args
        ):
            inner = node.args[0]
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == expected_fn and not inner.keywords:
                tol = 1e-5
                if node.func.id == "round":
                    nd = 0
                    if len(node.args) >= 2:
                        try:
                            nd = int(safe_const_eval_s23(node.args[1]))
                        except Exception:
                            nd = 2
                    tol = max(1e-5, 0.51 * (10.0 ** (-nd)))
                return (tuple(safe_const_eval_s23(a) for a in inner.args), tol)
        return (None, 1e-5)

    # Case 1: assert fn(...) == expected
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            try:
                args, tol = _match_call(left)
                if args is not None:
                    return (PublicIOExample(args=args, expected=safe_const_eval_s23(right)), tol)
                args_r, tol_r = _match_call(right)
                if args_r is not None:
                    return (PublicIOExample(args=args_r, expected=safe_const_eval_s23(left)), tol_r)
            except Exception:
                return (None, 1e-5)

    # Case 2: assert math.isclose(fn(...), expected, rel_tol=..., abs_tol=...)
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == "isclose":
        if len(test.args) >= 2:
            try:
                args, tol = _match_call(test.args[0])
                if args is not None:
                    tol_val = max(tol, 1e-4)
                    for kw in test.keywords:
                        if kw.arg in {"rel_tol", "abs_tol"}:
                            kv = float(safe_const_eval_s23(kw.value))
                            tol_val = max(tol_val, kv)
                    return (PublicIOExample(args=args, expected=safe_const_eval_s23(test.args[1])), tol_val)
            except Exception:
                return (None, 1e-5)

    # Case 3: bare assert fn(...) or assert not fn(...)
    try:
        args, tol = _match_call(test)
        if args is not None:
            return (PublicIOExample(args=args, expected=True), tol)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            args_n, tol_n = _match_call(test.operand)
            if args_n is not None:
                return (PublicIOExample(args=args_n, expected=False), tol_n)
    except Exception:
        return (None, 1e-5)
    return (None, 1e-5)


def _extract_balanced_parens(text: str, start_idx: int) -> tuple[str, int] | None:
    """Starting at '(' at `start_idx`, return `(substr_with_parens, end_idx)`."""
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


def _split_top_level_commas(text: str) -> list[str]:
    """Split a comma-separated sequence at top-level (outside brackets/parens/braces/quotes)."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str: str | None = None
    escaped = False
    for ch in text:
        if in_str is not None:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in {"'", '"'}:
            in_str = ch
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_call_args(
    call_parens: str,
    arity: int | None,
    declared_arg_types: Sequence[str],
    prompt_expects_str0: bool,
) -> tuple[Any, ...] | None:
    """Parse `(arg0, arg1, ...)` into a tuple of constant values without `eval()`."""
    inner = call_parens[1:-1].strip()
    if not inner:
        return () if (arity in (None, 0)) else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            dummy_call = ast.parse(f"_f({inner})", mode="eval").body
        if isinstance(dummy_call, ast.Call) and not dummy_call.keywords:
            vals = tuple(safe_const_eval_s23(a) for a in dummy_call.args)
            if arity is None or len(vals) == arity:
                return vals
    except Exception:
        pass

    # Fallback for unquoted single-word string token in prose docstring (e.g. `is_happy(abcd) => True`)
    if (arity in (None, 1)) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", inner):
        if (declared_arg_types and declared_arg_types[0] == "str") or prompt_expects_str0:
            if inner not in {"True", "False", "None"}:
                return (inner,)
    return None


def _coerce_doc_expected(val: Any, declared_ret_type: str, doc_text: str) -> Any:
    """Fix common prose docstring notation where a 1-tuple `("Venus")` was written without trailing comma."""
    if isinstance(val, str) and (declared_ret_type.startswith("tuple") or "return a tuple" in doc_text.lower() or "return an empty tuple" in doc_text.lower()):
        # Only coerce when the RHS literally had outer parentheses around a string literal
        return (val,)
    return val


_ARROW_CONNECTOR_RE = re.compile(
    r"^(?:==>|=>|->|==|\u279e|\u2192|\u21d2|"
    r"(?:#\s*(?:==>|=>|->|\u279e|returns?:?|output:?))|"
    r"returns?|should\s+return|gives?|outputs?|is|=)\s*:?\s*(.+)$",
    flags=re.IGNORECASE,
)


def _extract_examples_for_fn_name(
    doc_text: str,
    fn_name: str,
    arity: int | None,
    declared_arg_types: Sequence[str],
    declared_ret_type: str,
    prompt_expects_str0: bool,
    max_examples: int,
) -> list[PublicIOExample]:
    lines = doc_text.splitlines()
    found: list[PublicIOExample] = []
    seen: set[str] = set()

    def _add(args: tuple[Any, ...] | None, rhs_raw: str) -> None:
        if args is None or len(found) >= max_examples:
            return
        ok, exp = _parse_literal_text(rhs_raw)
        if not ok:
            return
        r_strip = rhs_raw.strip()
        if (
            isinstance(exp, str)
            and r_strip.startswith("(")
            and r_strip.endswith(")")
            and "," not in r_strip
            and (declared_ret_type.startswith("tuple") or "tuple" in doc_text.lower())
        ):
            exp = (exp,)
        ex = PublicIOExample(args=args, expected=exp)
        key = repr((ex.args, ex.expected))
        if key not in seen:
            seen.add(key)
            found.append(ex)

    # Pass 1: Doctest lines `>>> fn(...)` OR wrapped `>>> round(fn(...), k)`
    i = 0
    while i < len(lines) and len(found) < max_examples:
        s = lines[i].strip()
        if s.startswith(">>>"):
            body = s[3:].strip()
            # Handle multi-line doctest `>>> fn(\n ...`
            k = i + 1
            while body.count("(") > body.count(")") and k < min(i + 6, len(lines)):
                nxt_l = lines[k].strip()
                if nxt_l.startswith("..."):
                    nxt_l = nxt_l[3:].strip()
                body += " " + nxt_l
                k += 1
            # Strip trailing `# comment` outside parens
            m_call = re.search(rf"\b{re.escape(fn_name)}\s*(?=\()", body)
            if m_call:
                bal = _extract_balanced_parens(body, m_call.end())
                if bal is not None:
                    call_str, end_pos = bal
                    args = _parse_call_args(call_str, arity, declared_arg_types, prompt_expects_str0)
                    # Check if inline `== ...` or `-> ...` exists when not wrapped by `round(...)`
                    is_wrapped = m_call.start() > 0 and body[: m_call.start()].strip().endswith("(")
                    rest = body[end_pos:].strip()
                    added_inline = False
                    if rest and not is_wrapped:
                        m_op = _ARROW_CONNECTOR_RE.match(rest)
                        if m_op:
                            _add(args, m_op.group(1))
                            added_inline = True
                    if not added_inline:
                        for j in range(k, min(k + 3, len(lines))):
                            nxt = lines[j].strip()
                            if not nxt:
                                continue
                            if nxt.startswith(">>>") or nxt.startswith('"""') or nxt.startswith("'''"):
                                break
                            _add(args, nxt)
                            break
            i = k
            continue
        i += 1

    # Pass 2: Inline / bullet / assert calls `fn(...) ==> out` / `fn(...) ➞ out` / `fn(...) -> expr = out`
    call_pat = re.compile(rf"\b{re.escape(fn_name)}\s*(?=\()")
    for idx, line in enumerate(lines):
        if len(found) >= max_examples:
            break
        s = line.strip()
        if not s or s.startswith("def ") or s.startswith(">>>"):
            continue
        s_clean = re.sub(r"^(?:[-*•]\s*)?(?:assert\s+)?", "", s)
        m = call_pat.search(s_clean)
        if not m:
            continue
        # Join continuation lines if call parens span multiple lines
        joined = s_clean
        k = idx + 1
        while joined[m.end() :].count("(") > joined[m.end() :].count(")") and k < min(idx + 5, len(lines)):
            joined += " " + lines[k].strip()
            k += 1
        bal = _extract_balanced_parens(joined, m.end())
        if bal is None:
            continue
        call_str, end_pos = bal
        args = _parse_call_args(call_str, arity, declared_arg_types, prompt_expects_str0)
        if args is None:
            continue
        rest = joined[end_pos:].strip()
        if not rest:
            if k < len(lines):
                nxt = lines[k].strip()
                m_nxt = _ARROW_CONNECTOR_RE.match(nxt)
                if m_nxt:
                    _add(args, m_nxt.group(1))
            continue
        m_conn = _ARROW_CONNECTOR_RE.match(rest)
        if m_conn:
            _add(args, m_conn.group(1))

    return found


def _parse_assign_bindings(
    assign_text: str,
    arg_names: Sequence[str],
) -> tuple[Any, ...] | None:
    """Parse `x = [1, 2], k = 3` or `grid : [[0]], cap : 5` or bare `[5, 0, 3]` into ordered args tuple."""
    s = assign_text.strip()
    if not s:
        return None
    arity = len(arg_names)

    # Case A: Single bare literal for 1-arg function (e.g. `Input: [5, 0, 3, 0, 4, 2]` or `Input: 12`)
    if arity == 1:
        ok, val = _parse_literal_text(s)
        if ok:
            return (val,)

    # Case B: Named assignments separated by top-level commas or newlines (`a = ..., b = ...` or `a : ...`)
    chunks: list[str] = []
    for raw_line in s.splitlines():
        line_s = raw_line.strip().rstrip(",")
        if not line_s:
            continue
        chunks.extend(_split_top_level_commas(line_s))

    named_vals: dict[str, Any] = {}
    ordered_vals: list[Any] = []
    for ch in chunks:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|:)\s*(.+)$", ch)
        if m:
            vname, vrhs = m.group(1), m.group(2)
            ok, val = _parse_literal_text(vrhs)
            if not ok:
                return None
            named_vals[vname] = val
            ordered_vals.append(val)
        else:
            ok, val = _parse_literal_text(ch)
            if not ok:
                return None
            ordered_vals.append(val)

    if arity > 0:
        if all(a in named_vals for a in arg_names):
            return tuple(named_vals[a] for a in arg_names)
        if len(ordered_vals) == arity:
            return tuple(ordered_vals)
    return None


def _extract_prose_io_examples(
    doc_text: str,
    arg_names: Sequence[str],
    max_examples: int,
) -> list[PublicIOExample]:
    """Parse `For x = ... the output/result should be ...` and `Input: ... Output: ...` blocks."""
    found: list[PublicIOExample] = []
    seen: set[str] = set()
    lines = doc_text.splitlines()

    def _record(args: tuple[Any, ...] | None, rhs_str: str) -> None:
        if args is None or len(found) >= max_examples:
            return
        ok, exp = _parse_literal_text(rhs_str)
        if not ok:
            return
        ex = PublicIOExample(args=args, expected=exp)
        key = repr((ex.args, ex.expected))
        if key not in seen:
            seen.add(key)
            found.append(ex)

    # Pattern 1: `For <assignments>[,] [the sum ... will be ...] the (output|result) (should|will) be <val>`
    for line in lines:
        if len(found) >= max_examples:
            break
        s = line.strip()
        m_for = re.match(
            r"^For\s+(.+?)\s+the\s+(?:output|result)\s+(?:should|will)\s+be\s+(.+)$",
            s,
            flags=re.IGNORECASE,
        )
        if m_for:
            lhs_raw = m_for.group(1).strip().rstrip(",")
            rhs_raw = m_for.group(2).strip()
            # Strip intermediate narrative clause if present (e.g. `For N = 150, the sum of digits will be 6`)
            lhs_parts = _split_top_level_commas(lhs_raw)
            keep_parts = [
                p for p in lhs_parts if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", p.strip())
            ]
            if keep_parts:
                args = _parse_assign_bindings(", ".join(keep_parts), arg_names)
                _record(args, rhs_raw)

    # Pattern 2: `Input: ... Output: ...` (single-line or multi-line blocks)
    i = 0
    while i < len(lines) and len(found) < max_examples:
        s = lines[i].strip()
        m_in = re.match(r"^Input\s*:\s*(.*)$", s, flags=re.IGNORECASE)
        if m_in:
            in_lines: list[str] = []
            if m_in.group(1).strip():
                in_lines.append(m_in.group(1).strip())
            j = i + 1
            out_rhs: str | None = None
            while j < min(i + 10, len(lines)):
                sj = lines[j].strip()
                m_out = re.match(r"^(?:Output|Result)\s*:\s*(.+)$", sj, flags=re.IGNORECASE)
                if m_out:
                    out_rhs = m_out.group(1).strip()
                    break
                if re.match(r"^(?:Example|Explanation|Note|Constraints)\b", sj, flags=re.IGNORECASE):
                    break
                if sj:
                    in_lines.append(sj)
                j += 1
            if out_rhs is not None and in_lines:
                args = _parse_assign_bindings("\n".join(in_lines), arg_names)
                _record(args, out_rhs)
                i = j + 1
                continue
        i += 1

    # Pattern 3: Explicit variable block followed by `=> result = <val>` or `return = <val>`
    assign_buf: list[str] = []
    for line in lines:
        if len(found) >= max_examples:
            break
        s = line.strip()
        if re.match(r"^(?:=>\s*)?(?:result|return|output)\s*=\s*(.+)$", s, flags=re.IGNORECASE):
            m_res = re.match(r"^(?:=>\s*)?(?:result|return|output)\s*=\s*(.+)$", s, flags=re.IGNORECASE)
            if m_res and assign_buf:
                ok_r, _ = _parse_literal_text(m_res.group(1))
                if ok_r:
                    args = _parse_assign_bindings("\n".join(assign_buf[-len(arg_names) :]), arg_names)
                    _record(args, m_res.group(1))
                    assign_buf = []
                    continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=\s*[\[\(\{'\"0-9-]", s) and not re.match(
            r"^(?:result|return|output)\s*=", s, flags=re.IGNORECASE
        ):
            assign_buf.append(s)
        elif not s:
            assign_buf = []

    return found


def _induce_inverse_encoder_examples(
    prompt: str,
    entry_point: str,
    arg_names: Sequence[str],
) -> list[PublicIOExample]:
    """If `prompt` defines a concrete `encode_<X>(s)` helper above `def decode_<X>(s):`,
    execute `encode_<X>` safely on canonical probe inputs to induce exact public `(encoded, plain)` I/O pairs
    strictly from `prompt` (ZERO hidden test access!).
    """
    if not entry_point.startswith("decode_") or len(arg_names) != 1:
        return []
    enc_name = "encode_" + entry_point[len("decode_") :]
    if f"def {enc_name}(" not in prompt:
        return []
    safe_src = prompt.rstrip() + "\n    pass\n"
    enc_fn = safe_exec_function(safe_src, enc_name, max_steps=1000)
    if enc_fn is None:
        return []
    probes = ("abc", "abcdef", "hello", "xyzab")
    induced: list[PublicIOExample] = []
    for p in probes:
        try:
            enc_out = enc_fn(p)
        except Exception:
            continue
        if isinstance(enc_out, str):
            induced.append(PublicIOExample(args=(enc_out,), expected=p))
    return induced


def extract_universal_docstring_examples(
    prompt: str,
    entry_point: str,
    *,
    arg_names: Sequence[str] = (),
    declared_arg_types: Sequence[str] = (),
    declared_ret_type: str = "any",
    max_examples: int = 5,
) -> tuple[PublicIOExample, ...]:
    """Universal Python docstring public I/O example parser strictly over `prompt`."""
    doc_text = prompt
    m_def = re.search(rf"def\s+{re.escape(entry_point)}\s*\([^)]*\).*?:", prompt, flags=re.DOTALL)
    if m_def:
        doc_text = prompt[m_def.end() :]

    arity = len(arg_names) if arg_names else None
    low_doc = doc_text.lower()
    prompt_expects_str0 = ("string" in low_doc) and not ("list" in low_doc or "array" in low_doc)

    # 1. Primary calls matching `entry_point(...)`
    found = _extract_examples_for_fn_name(
        doc_text,
        entry_point,
        arity,
        declared_arg_types,
        declared_ret_type,
        prompt_expects_str0,
        max_examples,
    )

    # 2. Structured prose examples (`For x = ... the output should be ...` / `Input: ... Output: ...`)
    if len(found) < max_examples and arg_names:
        for ex in _extract_prose_io_examples(doc_text, arg_names, max_examples - len(found)):
            if repr((ex.args, ex.expected)) not in {repr((e.args, e.expected)) for e in found}:
                found.append(ex)

    # 3. Docstring alias typo fallback (e.g. `grade_equation(...)` inside `def numerical_letter_grade(grades):`)
    if not found and arity is not None and arity >= 1:
        alias_cands = re.findall(
            r"(?:^|\s|assert\s+)([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
            doc_text,
        )
        skip_names = {
            entry_point, "range", "len", "sum", "max", "min", "abs", "int", "float", "str",
            "list", "tuple", "set", "dict", "sorted", "round", "print", "enumerate", "zip",
        }
        for alias in dict.fromkeys(alias_cands):
            if alias in skip_names:
                continue
            alias_hits = _extract_examples_for_fn_name(
                doc_text,
                alias,
                arity,
                declared_arg_types,
                declared_ret_type,
                prompt_expects_str0,
                max_examples,
            )
            if alias_hits:
                found.extend(alias_hits)
                break

    # 4. Executable `encode_*` helper inverse induction strictly from `prompt`
    if not found:
        found.extend(_induce_inverse_encoder_examples(prompt, entry_point, arg_names)[:max_examples])

    return tuple(found[:max_examples])
