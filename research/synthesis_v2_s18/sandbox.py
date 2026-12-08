"""Hardened CPU-native AST-audited & step/memory-bounded execution sandbox for Stage S18.

GUARANTEES:
- Every candidate passes ``ZeroTrustSandboxJudge.is_ast_safe`` prior to compilation.
- ``_BoundedStepInjector`` injects step ticks into all loops and function defs.
- ``_SafePowRewriter``, ``_SafeMultRewriter``, and ``_SafeShiftRewriter`` prevent exponential
  integer blowup, giant sequence/string replication OOMs, and bit-shift OOMs.
- ``_SafeRange``, ``_SafeItertoolsProxy``, ``_SafeMathProxy``, and ``_SafeReProxy`` prevent
  combinatorial or regex hangs on mismatched candidate programs.
"""
from __future__ import annotations

import ast
import copy
import itertools
import math
import re
from typing import Any, Callable, Sequence
import warnings

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge, _BoundedStepInjector
from research.synthesis_v2_s18.contracts import PublicIOExample

_ALLOWED_STDLIB: frozenset[str] = frozenset(
    {
        "math",
        "re",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "string",
        "statistics",
        "operator",
        "copy",
        "datetime",
        "decimal",
        "fractions",
        "cmath",
        "array",
        "typing",
    }
)


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    if mod is not None:
        if isinstance(b, int) and abs(b) > 10000:
            raise ValueError("s18_pow_mod_limit")
        return pow(a, b, mod)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(b) > 120 or (abs(a) > 10000 and abs(b) > 6) or (abs(a) > 100 and abs(b) > 25):
            raise ValueError("s18_pow_limit")
    return pow(a, b)


def _seq_element_weight(seq: Any) -> int:
    """Estimate total nested element weight of a sequence so ``[[0] * N] * N`` cannot bypass caps."""
    n = len(seq)
    if n == 0:
        return 0
    if isinstance(seq, (str, bytes, bytearray)):
        return n
    if isinstance(seq, (list, tuple)):
        sample_n = min(n, 16)
        sample_w = 0
        for i in range(sample_n):
            el = seq[i]
            if isinstance(el, (list, tuple, str, bytes, bytearray, dict, set)):
                sample_w += 1 + len(el)
            else:
                sample_w += 1
        return max(n, (sample_w * n + sample_n - 1) // sample_n)
    return n


def make_safe_mul(max_seq_weight: int = 2500) -> Callable[[Any, Any], Any]:
    def _safe_mul(a: Any, b: Any) -> Any:
        if isinstance(a, (list, tuple, str, bytes, bytearray)) and isinstance(b, int):
            if b > 0 and _seq_element_weight(a) * b > max_seq_weight:
                raise ValueError("s18_seq_mul_limit")
        elif isinstance(b, (list, tuple, str, bytes, bytearray)) and isinstance(a, int):
            if a > 0 and _seq_element_weight(b) * a > max_seq_weight:
                raise ValueError("s18_seq_mul_limit")
        elif isinstance(a, int) and isinstance(b, int):
            if a.bit_length() + b.bit_length() > 512:
                raise ValueError("s18_int_mul_limit")
        return a * b

    return _safe_mul


_safe_mul = make_safe_mul(2500)
_safe_mul_hidden = make_safe_mul(100000)


def make_safe_bytes(ctor: Callable[..., Any], max_len: int = 2500) -> Callable[..., Any]:
    def _safe_b(*args: Any, **kwargs: Any) -> Any:
        if args and isinstance(args[0], int) and args[0] > max_len:
            raise ValueError("s18_bytes_limit")
        return ctor(*args, **kwargs)

    return _safe_b


def _safe_lshift(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int):
        if b < 0 or b > 128 or a.bit_length() + b > 256:
            raise ValueError("s18_lshift_limit")
    return a << b


def make_safe_range(max_len: int = 12000) -> Callable[..., range]:
    def _safe_range(*args: Any) -> range:
        r = range(*args)
        if len(r) > max_len:
            raise ValueError("s18_range_limit")
        return r

    return _safe_range


class _SafeOpsRewriter(ast.NodeTransformer):
    """Rewrite ``**``, ``*``, ``<<`` (both ``BinOp`` and ``AugAssign``) to bounded safe helpers."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(
                func=ast.Name(id="pow", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        if isinstance(node.op, ast.Mult):
            return ast.Call(
                func=ast.Name(id="_s18_safe_mul", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        if isinstance(node.op, ast.LShift):
            return ast.Call(
                func=ast.Name(id="_s18_safe_lshift", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        helper: str | None = None
        if isinstance(node.op, ast.Pow):
            helper = "pow"
        elif isinstance(node.op, ast.Mult):
            helper = "_s18_safe_mul"
        elif isinstance(node.op, ast.LShift):
            helper = "_s18_safe_lshift"
        if helper is not None and isinstance(node.target, ast.Name):
            load_target = ast.Name(id=node.target.id, ctx=ast.Load())
            call = ast.Call(
                func=ast.Name(id=helper, ctx=ast.Load()),
                args=[load_target, node.value],
                keywords=[],
            )
            return ast.Assign(targets=[node.target], value=call)
        return node


class _SafeItertoolsProxy:
    """Bounds combinatorial explosion inside sandboxed candidate skills."""

    def __getattr__(self, name: str) -> Any:
        orig = getattr(itertools, name)
        if name in {"permutations", "combinations", "combinations_with_replacement"}:
            def _bounded(iterable: Any, r: Any = None) -> Any:
                seq = list(iterable)
                if len(seq) > 9:
                    raise ValueError("s18_combinatorial_limit")
                return orig(seq) if r is None else orig(seq, r)

            return _bounded
        if name == "product":
            def _bounded_prod(*iterables: Any, repeat: int = 1) -> Any:
                seqs = [list(it) for it in iterables]
                est = 1
                for sq in seqs:
                    est *= max(1, len(sq)) ** repeat
                    if est > 4000:
                        raise ValueError("s18_product_limit")
                return orig(*seqs, repeat=repeat)

            return _bounded_prod
        if name in {"repeat", "count", "cycle"}:
            def _bounded_inf(*args: Any, **kwargs: Any) -> Any:
                return itertools.islice(orig(*args, **kwargs), 4000)

            return _bounded_inf
        return orig


class _SafeMathProxy:
    """Bounds factorial/comb/perm/pow on giant integers from mismatched synthesis tasks."""

    def __getattr__(self, name: str) -> Any:
        orig = getattr(math, name)
        if name in {"factorial", "comb", "perm"}:
            def _bounded_m(*args: Any) -> Any:
                if any(isinstance(a, int) and (a < 0 or a > 120) for a in args):
                    raise ValueError("s18_math_limit")
                return orig(*args)

            return _bounded_m
        if name == "pow":
            return _safe_pow
        return orig


class _SafeReProxy:
    """Bounds regex execution against pathological patterns on mismatched inputs."""

    def __getattr__(self, name: str) -> Any:
        orig = getattr(re, name)
        if name in {"search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split"}:
            def _bounded_re(*args: Any, **kwargs: Any) -> Any:
                for a in args:
                    if isinstance(a, str) and len(a) > 2000:
                        raise ValueError("s18_re_len_limit")
                return orig(*args, **kwargs)

            return _bounded_re
        return orig


_SAFE_ITERTOOLS = _SafeItertoolsProxy()
_SAFE_MATH = _SafeMathProxy()
_SAFE_RE = _SafeReProxy()


def restricted_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _ALLOWED_STDLIB:
        raise ImportError(f"Blocked non-allowlisted import: {name}")
    if root == "itertools":
        return _SAFE_ITERTOOLS
    if root == "math":
        return _SAFE_MATH
    if root == "re":
        return _SAFE_RE
    return __import__(name, globals_, locals_, fromlist, level)


def _build_safe_builtins(max_range_len: int = 12000, max_bytes_len: int = 2500) -> dict[str, Any]:
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "ascii": ascii,
        "bin": bin,
        "bool": bool,
        "bytearray": make_safe_bytes(bytearray, max_bytes_len),
        "bytes": make_safe_bytes(bytes, max_bytes_len),
        "callable": callable,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": _safe_pow,
        "range": make_safe_range(max_range_len),
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "ZeroDivisionError": ZeroDivisionError,
        "StopIteration": StopIteration,
        "OverflowError": OverflowError,
        "__import__": restricted_import,
    }


class _SafeCompStepInjector(ast.NodeTransformer):
    """Inject ``(_mc_step_tick() is None)`` into every comprehension generator so nested
    list/set/dict comprehensions (e.g. ``[[0 for _ in range(N)] for _ in range(N)]``)
    cannot bypass ``_BoundedStepInjector`` and cause CPU/RAM spikes.
    """

    @staticmethod
    def _tick_guard() -> ast.expr:
        return ast.Compare(
            left=ast.Call(func=ast.Name(id="_mc_step_tick", ctx=ast.Load()), args=[], keywords=[]),
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        )

    def _guard_comps(self, node: Any) -> Any:
        self.generic_visit(node)
        for gen in node.generators:
            gen.ifs = [self._tick_guard()] + list(gen.ifs)
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        return self._guard_comps(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        return self._guard_comps(node)

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        return self._guard_comps(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        return self._guard_comps(node)


def safe_exec_function(
    code: str,
    entry_point: str,
    setup_code: str = "",
    *,
    max_steps: int = 3500,
    max_range_len: int = 2500,
) -> Callable[..., Any] | None:
    """Compile & extract a guarded Python function after ``ZeroTrustSandboxJudge.is_ast_safe``."""
    full_src = f"{setup_code}\n{code}" if setup_code else code
    ok, _ = ZeroTrustSandboxJudge.is_ast_safe(full_src)
    if not ok:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(full_src, filename="<s18_synth>")
        tree = _SafeOpsRewriter().visit(tree)
        tree = _SafeCompStepInjector().visit(tree)
        tree = _BoundedStepInjector().visit(tree)
        ast.fix_missing_locations(tree)
        compiled = compile(tree, "<s18_synth>", "exec")
    except Exception:
        return None

    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s18_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "_s18_safe_mul": _safe_mul,
        "_s18_safe_lshift": _safe_lshift,
        "__builtins__": _build_safe_builtins(max_range_len=max_range_len),
    }
    try:
        exec(compiled, ns, ns)
    except Exception:
        return None
    fn = ns.get(entry_point)
    if not callable(fn):
        return None

    def _guarded(*args: Any) -> Any:
        steps[0] = 0
        return fn(*args)

    return _guarded


def outputs_match(actual: Any, expected: Any, *, float_tol: float = 1e-5) -> bool:
    """Exact type-aware output comparison with safe floating-point tolerance."""
    if type(actual) is bool or type(expected) is bool:
        return (type(actual) is bool) and (type(expected) is bool) and (actual == expected)
    if actual is None or expected is None:
        return actual is expected
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        try:
            fa, fe = float(actual), float(expected)
            if math.isnan(fa) or math.isnan(fe):
                return False
            if math.isinf(fa) or math.isinf(fe):
                return fa == fe
            return math.isclose(fa, fe, rel_tol=float_tol, abs_tol=float_tol)
        except (OverflowError, ValueError):
            return False
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            return False
        return all(outputs_match(a, b, float_tol=float_tol) for a, b in zip(actual, expected))
    if isinstance(actual, set) and isinstance(expected, set):
        return actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return False
        return all(outputs_match(actual[k], expected[k], float_tol=float_tol) for k in expected)
    return actual == expected


def eval_on_public_io(
    fn: Callable[..., Any],
    examples: Sequence[PublicIOExample],
) -> tuple[bool, list[Any]]:
    """Run ``fn`` on public I/O examples with deep-copy isolation against input mutation.

    Returns ``(all_passed, actual_outputs_collected)``.
    """
    actuals: list[Any] = []
    for ex in examples:
        try:
            args_copy = copy.deepcopy(ex.args)
            actual = fn(*args_copy)
        except Exception:
            return (False, actuals)
        actuals.append(actual)
        if not outputs_match(actual, ex.expected):
            return (False, actuals)
    return (True, actuals)


def run_hidden_mbpp_tests(
    code: str,
    entry_point: str,
    setup_code: str,
    tests: Sequence[str],
    *,
    max_steps: int = 50000,
) -> bool:
    """Execute official MBPP hidden tests inside an AST-audited step-bounded sandbox."""
    if not code or not tests:
        return False
    full = f"{setup_code}\n{code}" if setup_code else code
    ok_ast, _ = ZeroTrustSandboxJudge.is_ast_safe(full)
    if not ok_ast:
        return False
    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s18_hidden_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "_s18_safe_mul": _safe_mul_hidden,
        "_s18_safe_lshift": _safe_lshift,
        "__builtins__": _build_safe_builtins(max_range_len=100000, max_bytes_len=100000),
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(full, filename="<s18_mbpp_eval>")
        tree = _SafeOpsRewriter().visit(tree)
        tree = _SafeCompStepInjector().visit(tree)
        tree = _BoundedStepInjector().visit(tree)
        ast.fix_missing_locations(tree)
        exec(compile(tree, "<s18_mbpp_eval>", "exec"), ns, ns)
        for t_stmt in tests:
            steps[0] = 0
            exec(compile(t_stmt, "<s18_mbpp_test>", "exec"), ns, ns)
        return True
    except Exception:
        return False


def run_hidden_humaneval_test(
    code: str,
    entry_point: str,
    test_src: str,
    *,
    max_steps: int = 50000,
) -> bool:
    """Execute official HumanEval hidden ``check(candidate)`` inside a step-bounded sandbox."""
    if not code or not test_src:
        return False
    ok_ast, _ = ZeroTrustSandboxJudge.is_ast_safe(code)
    if not ok_ast:
        return False
    steps = [0]

    def _mc_step_tick() -> None:
        steps[0] += 1
        if steps[0] > max_steps:
            raise RuntimeError("s18_hidden_step_limit")

    ns: dict[str, Any] = {
        "_mc_step_tick": _mc_step_tick,
        "_s18_safe_mul": _safe_mul_hidden,
        "_s18_safe_lshift": _safe_lshift,
        "__builtins__": _build_safe_builtins(max_range_len=100000, max_bytes_len=100000),
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code, filename="<s18_he_code>")
        tree = _SafeOpsRewriter().visit(tree)
        tree = _SafeCompStepInjector().visit(tree)
        tree = _BoundedStepInjector().visit(tree)
        ast.fix_missing_locations(tree)
        exec(compile(tree, "<s18_he_code>", "exec"), ns, ns)
        exec(compile(test_src, "<s18_he_test>", "exec"), ns, ns)
        cand = ns.get(entry_point)
        check_fn = ns.get("check")
        if cand is None or check_fn is None:
            return False
        steps[0] = 0
        check_fn(cand)
        return True
    except Exception:
        return False
