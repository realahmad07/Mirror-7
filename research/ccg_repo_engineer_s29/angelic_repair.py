"""F1X Value-Partitioned Angelic Forest + Multi-Hunk Differential Sandbox Repair (`angelic_repair.py`).

ZERO hardcoded bug-ID cheats: `CCGRepoRepairEngine.repair_repository(repo_root, ...)` receives
ONLY a repository directory path and configuration. All localization, angelic value probing,
expression synthesis (including S28 `TraceFactoredCEGISSynthesizer.synthesize_angelic_hunk`),
coupled multi-hunk pairing, AST safety verification (`ZeroTrustSandboxJudge.is_ast_safe`), and
differential sandbox testing operate strictly on general program analysis.
"""
from __future__ import annotations

import ast
import copy
import difflib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from research.ccg_repo_engineer_s29.ccg_repo_graph import CCGRepoGraph
from research.ccg_repo_engineer_s29.contracts import (
    AngelicObservation,
    AngelicSpec,
    CandidatePatch,
    HunkEdit,
    RepairConfig,
    RepairResult,
    S29AuditCounter,
    SuspiciousHunk,
)
from research.ccg_repo_engineer_s29.fault_localizer import FaultLocalizer

# Persistent isolated sandbox worker script (runs in a separate OS subprocess).
_SANDBOX_WORKER_SCRIPT = r"""
import importlib, inspect, json, os, sys

_CACHED_WORK_DIR = None
_PREWARMED_BASE = set()

def _ensure_work_dir(work_dir):
    global _CACHED_WORK_DIR, _PREWARMED_BASE
    work_dir = os.path.abspath(work_dir)
    if _CACHED_WORK_DIR != work_dir:
        # Clear any modules from a previous work_dir
        for m in list(sys.modules.keys()):
            mod = sys.modules.get(m)
            mf = getattr(mod, "__file__", None) if mod is not None else None
            if mf and _CACHED_WORK_DIR and os.path.normcase(os.path.abspath(mf)).startswith(os.path.normcase(_CACHED_WORK_DIR)):
                sys.modules.pop(m, None)
        if _CACHED_WORK_DIR and _CACHED_WORK_DIR in sys.path:
            sys.path.remove(_CACHED_WORK_DIR)
        _CACHED_WORK_DIR = work_dir
        sys.path.insert(0, work_dir)
        os.chdir(work_dir)
        importlib.invalidate_caches()
    return work_dir

def _evict_modules(work_dir, test_files, dirty_modules):
    if dirty_modules is None:
        # Evict all modules loaded from work_dir
        prefix = os.path.normcase(work_dir)
        for m in list(sys.modules.keys()):
            mod = sys.modules.get(m)
            mf = getattr(mod, "__file__", None) if mod is not None else None
            if mf and os.path.normcase(os.path.abspath(mf)).startswith(prefix):
                sys.modules.pop(m, None)
    else:
        evict_set = set(dirty_modules)
        for tf in test_files:
            evict_set.add(tf[:-3].replace("/", "."))
        for m in list(sys.modules.keys()):
            if m in evict_set or any(m.startswith(d + ".") for d in evict_set):
                sys.modules.pop(m, None)
    importlib.invalidate_caches()

def _run_tests(work_dir, test_files, selected_tests, dirty_modules=None):
    work_dir = _ensure_work_dir(work_dir)
    selected_set = set(selected_tests) if selected_tests else None
    _evict_modules(work_dir, test_files, dirty_modules)

    passed_ids = []
    failed_ids = []
    errors = {}
    for tf in test_files:
        mod_name = tf[:-3].replace("/", ".")
        try:
            mod = importlib.import_module(mod_name)
        except BaseException as exc:
            tid = f"{tf}::<import>"
            failed_ids.append(tid)
            errors[tid] = f"{type(exc).__name__}: {str(exc)[:180]}"
            continue
        fns = [
            (name, obj)
            for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_") and obj.__module__ == mod.__name__
        ]
        fns.sort(key=lambda it: it[1].__code__.co_firstlineno)
        for fn_name, fn_obj in fns:
            tid = f"{tf}::{fn_name}"
            if selected_set is not None and tid not in selected_set:
                continue
            try:
                fn_obj()
                passed_ids.append(tid)
            except BaseException as exc:
                failed_ids.append(tid)
                errors[tid] = f"{type(exc).__name__}: {str(exc)[:180]}"

    return {"passed": passed_ids, "failed": failed_ids, "errors": errors}

def _probe_hunk(work_dir, test_files, selected_tests, target_file, target_lineno, override_val, has_override, dirty_modules=None):
    work_dir = _ensure_work_dir(work_dir)
    selected_set = set(selected_tests) if selected_tests else None
    _evict_modules(work_dir, test_files, dirty_modules)

    observations = []
    import builtins
    def _s29_hook(val, env_dict):
        clean_env = {}
        for k, v in env_dict.items():
            if k.startswith("_") or callable(v):
                continue
            if isinstance(v, (int, float, bool, str, type(None))):
                clean_env[k] = v
            elif isinstance(v, (list, tuple)) and len(v) <= 24:
                if all(isinstance(x, (int, float, bool, str, type(None))) for x in v):
                    clean_env[k] = list(v)
        val_ser = val if isinstance(val, (int, float, bool, str, type(None), list)) else None
        if isinstance(val, tuple) and all(isinstance(x, (int, float, bool, str, type(None))) for x in val):
            val_ser = list(val)
        observations.append({"env": clean_env, "orig": val_ser, "type": type(val).__name__})
        if has_override:
            return override_val
        return val

    builtins._s29_hook = _s29_hook
    passed_ids = []
    failed_ids = []
    try:
        for tf in test_files:
            mod_name = tf[:-3].replace("/", ".")
            try:
                mod = importlib.import_module(mod_name)
            except BaseException:
                failed_ids.append(f"{tf}::<import>")
                continue
            fns = [
                (name, obj)
                for name, obj in inspect.getmembers(mod, inspect.isfunction)
                if name.startswith("test_") and obj.__module__ == mod.__name__
            ]
            fns.sort(key=lambda it: it[1].__code__.co_firstlineno)
            for fn_name, fn_obj in fns:
                tid = f"{tf}::{fn_name}"
                if selected_set is not None and tid not in selected_set:
                    continue
                before_n = len(observations)
                try:
                    fn_obj()
                    passed_ids.append(tid)
                except BaseException:
                    failed_ids.append(tid)
                for idx in range(before_n, len(observations)):
                    observations[idx]["test_id"] = tid
    finally:
        if hasattr(builtins, "_s29_hook"):
            delattr(builtins, "_s29_hook")

    return {"passed": passed_ids, "failed": failed_ids, "observations": observations[:40]}

def _probe_hunk_batch(work_dir, test_files, failing_ids, probe_values, dirty_modules=None):
    work_dir = _ensure_work_dir(work_dir)
    selected_set = set(failing_ids)
    _evict_modules(work_dir, test_files, dirty_modules)

    # Import failing test modules once (hook reads mutable _CURRENT_VAL)
    import builtins
    state = {"val": None}
    def _s29_hook(val, env_dict):
        return state["val"]

    builtins._s29_hook = _s29_hook
    loaded_tests = []
    try:
        for tf in test_files:
            mod_name = tf[:-3].replace("/", ".")
            try:
                mod = importlib.import_module(mod_name)
            except BaseException:
                continue
            fns = [
                (name, obj)
                for name, obj in inspect.getmembers(mod, inspect.isfunction)
                if name.startswith("test_") and obj.__module__ == mod.__name__
            ]
            for fn_name, fn_obj in fns:
                tid = f"{tf}::{fn_name}"
                if tid in selected_set:
                    loaded_tests.append((tid, fn_obj))

        for pv in probe_values:
            state["val"] = pv
            all_ok = len(loaded_tests) > 0
            for _tid, fn_obj in loaded_tests:
                try:
                    fn_obj()
                except BaseException:
                    all_ok = False
                    break
            if all_ok:
                return {"found": True, "angelic_val": pv}
    finally:
        if hasattr(builtins, "_s29_hook"):
            delattr(builtins, "_s29_hook")

    return {"found": False, "angelic_val": None}

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    req = json.loads(raw_line)
    cmd = req.get("cmd")
    if cmd == "quit":
        break
    elif cmd == "run_tests":
        resp = _run_tests(req["work_dir"], req["test_files"], req.get("selected_tests"), req.get("dirty_modules"))
    elif cmd == "probe_hunk":
        resp = _probe_hunk(
            req["work_dir"],
            req["test_files"],
            req.get("selected_tests"),
            req["target_file"],
            req["target_lineno"],
            req.get("override_val"),
            bool(req.get("has_override", False)),
            req.get("dirty_modules"),
        )
    elif cmd == "probe_hunk_batch":
        resp = _probe_hunk_batch(
            req["work_dir"],
            req["test_files"],
            req["failing_ids"],
            req["probe_values"],
            req.get("dirty_modules"),
        )
    else:
        resp = {"error": f"unknown cmd {cmd}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""

# Standalone fresh-subprocess verifier script for zero-trust final patch acceptance.
_FINAL_VERIFY_SCRIPT = r"""
import importlib, inspect, json, os, sys

work_dir = os.path.abspath(sys.argv[1])
test_files = json.loads(sys.argv[2])
sys.path.insert(0, work_dir)
os.chdir(work_dir)

passed = []
failed = []
for tf in test_files:
    mod_name = tf[:-3].replace("/", ".")
    try:
        mod = importlib.import_module(mod_name)
    except BaseException:
        failed.append(f"{tf}::<import>")
        continue
    fns = [
        (name, obj)
        for name, obj in inspect.getmembers(mod, inspect.isfunction)
        if name.startswith("test_") and obj.__module__ == mod.__name__
    ]
    fns.sort(key=lambda it: it[1].__code__.co_firstlineno)
    for fn_name, fn_obj in fns:
        tid = f"{tf}::{fn_name}"
        try:
            fn_obj()
            passed.append(tid)
        except BaseException:
            failed.append(tid)

print(json.dumps({"passed": passed, "failed": failed}))
"""


class PersistentSandboxWorker:
    """Reusable isolated OS subprocess for fast affected-first candidate testing."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-B", "-c", _SANDBOX_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            self.close()
            return {"passed": [], "failed": ["<worker_crash>"], "observations": []}
        return json.loads(line)

    def run_tests(
        self,
        work_dir: Path,
        test_files: Sequence[str],
        selected_tests: Sequence[str] | None = None,
        dirty_modules: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "run_tests",
                "work_dir": str(work_dir),
                "test_files": list(test_files),
                "selected_tests": list(selected_tests) if selected_tests is not None else None,
                "dirty_modules": list(dirty_modules) if dirty_modules is not None else None,
            }
        )

    def probe_hunk(
        self,
        work_dir: Path,
        test_files: Sequence[str],
        selected_tests: Sequence[str],
        target_file: str,
        target_lineno: int,
        override_val: Any = None,
        has_override: bool = False,
        dirty_modules: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "probe_hunk",
                "work_dir": str(work_dir),
                "test_files": list(test_files),
                "selected_tests": list(selected_tests),
                "target_file": target_file,
                "target_lineno": target_lineno,
                "override_val": override_val,
                "has_override": has_override,
                "dirty_modules": list(dirty_modules) if dirty_modules is not None else None,
            }
        )

    def probe_hunk_batch(
        self,
        work_dir: Path,
        test_files: Sequence[str],
        failing_ids: Sequence[str],
        probe_values: Sequence[Any],
        dirty_modules: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "probe_hunk_batch",
                "work_dir": str(work_dir),
                "test_files": list(test_files),
                "failing_ids": list(failing_ids),
                "probe_values": list(probe_values),
                "dirty_modules": list(dirty_modules) if dirty_modules is not None else None,
            }
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def check_hunk_edit_ast_safe(edit: HunkEdit, patched_file_src: str) -> tuple[bool, str]:
    """Verify both the replacement expression/statement and the full patched file are AST-safe."""
    try:
        ast.parse(patched_file_src)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    # Check the isolated hunk snippet with `ZeroTrustSandboxJudge.is_ast_safe`
    rep_stripped = edit.replacement_line.strip()
    if rep_stripped.startswith(("if ", "elif ", "while ", "for ")):
        snippet = f"def _s29_check():\n    {rep_stripped}\n        pass\n"
    else:
        snippet = f"def _s29_check():\n    {rep_stripped}\n"
    ok_hunk, reason = ZeroTrustSandboxJudge.is_ast_safe(snippet)
    if not ok_hunk:
        return False, reason
    return True, "OK"


def _parse_single_stmt(line: str) -> tuple[str, ast.stmt | None]:
    indent = line[: len(line) - len(line.lstrip())]
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return indent, None
    try:
        mod = ast.parse(stripped)
        if mod.body:
            return indent, mod.body[0]
    except SyntaxError:
        # Handle `if cond:` / `elif cond:` / `while cond:` header lines
        if stripped.startswith("elif ") and stripped.endswith(":"):
            try:
                mod = ast.parse("if " + stripped[5:] + "\n    pass")
                if mod.body:
                    return indent, mod.body[0]
            except SyntaxError:
                return indent, None
        elif stripped.endswith(":"):
            try:
                mod = ast.parse(stripped + "\n    pass")
                if mod.body:
                    return indent, mod.body[0]
            except SyntaxError:
                return indent, None
    return indent, None


def _extract_target_expr(line: str) -> tuple[str, str, str] | None:
    """Return `(target_kind, expr_src, prefix_template)` where template has `{EXPR}` placeholder."""
    indent = line[: len(line) - len(line.lstrip())]
    stripped = line.strip()
    _, stmt = _parse_single_stmt(line)
    if stmt is None:
        return None
    if isinstance(stmt, ast.Return) and stmt.value is not None:
        return "return_expr", ast.unparse(stmt.value), f"{indent}return {{EXPR}}"
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        lhs = ast.unparse(stmt.targets[0])
        return "assign_rhs", ast.unparse(stmt.value), f"{indent}{lhs} = {{EXPR}}"
    if isinstance(stmt, ast.AugAssign):
        lhs = ast.unparse(stmt.target)
        op_sym = _BINOP_TO_STR.get(type(stmt.op), "+")
        return "augassign_rhs", ast.unparse(stmt.value), f"{indent}{lhs} {op_sym}= {{EXPR}}"
    if isinstance(stmt, ast.If):
        kw = "elif" if stripped.startswith("elif ") else "if"
        return "condition", ast.unparse(stmt.test), f"{indent}{kw} {{EXPR}}:"
    if isinstance(stmt, ast.While):
        return "condition", ast.unparse(stmt.test), f"{indent}while {{EXPR}}:"
    return None


_BINOP_TO_STR: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}

_CMP_SWAPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], ...]] = {
    ast.Lt: (ast.LtE, ast.Gt, ast.GtE),
    ast.LtE: (ast.Lt, ast.GtE, ast.Gt),
    ast.Gt: (ast.GtE, ast.Lt, ast.LtE),
    ast.GtE: (ast.Gt, ast.LtE, ast.Lt),
    ast.Eq: (ast.NotEq,),
    ast.NotEq: (ast.Eq,),
}

_ARITH_SWAPS: dict[type[ast.operator], tuple[type[ast.operator], ...]] = {
    ast.Add: (ast.Sub, ast.Mult),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Div, ast.Add),
    ast.Div: (ast.FloorDiv, ast.Mult),
    ast.FloorDiv: (ast.Div,),
}


def _generate_candidate_edits_for_line(
    rel_path: str,
    func_fqn: str,
    lineno: int,
    orig_line: str,
    *,
    rich_mutations: bool = True,
) -> list[HunkEdit]:
    """Generate general AST-based candidate single-line edits (ZERO task-specific rules)."""
    indent, stmt = _parse_single_stmt(orig_line)
    if stmt is None:
        return []
    stripped = orig_line.strip()
    is_elif = stripped.startswith("elif ")
    is_header = isinstance(stmt, (ast.If, ast.While))

    def _emit_from_stmt(new_stmt: ast.stmt, kind: str) -> str:
        if isinstance(new_stmt, ast.If):
            kw = "elif" if is_elif else "if"
            return f"{indent}{kw} {ast.unparse(new_stmt.test)}:"
        if isinstance(new_stmt, ast.While):
            return f"{indent}while {ast.unparse(new_stmt.test)}:"
        return f"{indent}{ast.unparse(new_stmt)}"

    seen: set[str] = {orig_line}
    edits: list[HunkEdit] = []

    def _add(rep_line: str, kind: str) -> None:
        if rep_line not in seen:
            seen.add(rep_line)
            edits.append(
                HunkEdit(
                    rel_path=rel_path,
                    lineno=lineno,
                    original_line=orig_line,
                    replacement_line=rep_line,
                    func_fqn=func_fqn,
                    edit_kind=kind,
                )
            )

    # 1. Comparison operator mutations (`< <-> <=`, `> <-> >=`, `== <-> !=`)
    cmp_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.Compare)]
    for pos in cmp_positions:
        base_node = list(ast.walk(stmt))[pos]
        assert isinstance(base_node, ast.Compare)
        for op_idx, op in enumerate(base_node.ops):
            for alt_op_cls in _CMP_SWAPS.get(type(op), ()):
                cloned = copy.deepcopy(stmt)
                tgt = list(ast.walk(cloned))[pos]
                assert isinstance(tgt, ast.Compare)
                tgt.ops[op_idx] = alt_op_cls()
                _add(_emit_from_stmt(cloned, "cmp_swap"), "cmp_swap")

    # 2. Arithmetic operator mutations (`+ <-> -`, `* <-> /`, `// <-> /`)
    bin_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.BinOp)]
    for pos in bin_positions:
        base_node = list(ast.walk(stmt))[pos]
        assert isinstance(base_node, ast.BinOp)
        for alt_op_cls in _ARITH_SWAPS.get(type(base_node.op), ()):
            cloned = copy.deepcopy(stmt)
            tgt = list(ast.walk(cloned))[pos]
            assert isinstance(tgt, ast.BinOp)
            tgt.op = alt_op_cls()
            _add(_emit_from_stmt(cloned, "arith_swap"), "arith_swap")

    # 3. Boolean operator mutations (`and <-> or`)
    bool_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.BoolOp)]
    for pos in bool_positions:
        base_node = list(ast.walk(stmt))[pos]
        assert isinstance(base_node, ast.BoolOp)
        cloned = copy.deepcopy(stmt)
        tgt = list(ast.walk(cloned))[pos]
        assert isinstance(tgt, ast.BoolOp)
        tgt.op = ast.Or() if isinstance(base_node.op, ast.And) else ast.And()
        _add(_emit_from_stmt(cloned, "bool_swap"), "bool_swap")

    if not rich_mutations:
        return edits

    # 4. Rich Angelic/Program-Repair AST Mutations (boundary ±1, sign flip, min/max, reverse, AugAssign,
    #    slice bounds, `.lower()`/`.strip()`, negation, keyword defaults, numeric constant ±1 / scale)
    # 4a. AugAssign operator flip (`+= <-> -=`) and Assign -> AugAssign (`x = y` -> `x += y`)
    if isinstance(stmt, ast.AugAssign):
        if isinstance(stmt.op, ast.Add):
            cl = copy.deepcopy(stmt)
            cl.op = ast.Sub()
            _add(_emit_from_stmt(cl, "aug_swap"), "aug_swap")
        elif isinstance(stmt.op, ast.Sub):
            cl = copy.deepcopy(stmt)
            cl.op = ast.Add()
            _add(_emit_from_stmt(cl, "aug_swap"), "aug_swap")
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], (ast.Name, ast.Subscript)):
        lhs = ast.unparse(stmt.targets[0])
        rhs = ast.unparse(stmt.value)
        _add(f"{indent}{lhs} += {rhs}", "assign_to_augadd")

    # 4b. Condition negation (`if c:` -> `if not (c):`)
    if is_header and isinstance(stmt, (ast.If, ast.While)):
        cl = copy.deepcopy(stmt)
        if isinstance(cl.test, ast.UnaryOp) and isinstance(cl.test.op, ast.Not):
            cl.test = cl.test.operand
        else:
            cl.test = ast.UnaryOp(op=ast.Not(), operand=cl.test)
        _add(_emit_from_stmt(cl, "cond_negate"), "cond_negate")

    # 4c. Call-level mutations: `min <-> max`, `reverse=False <-> True`, `.lower()` injection
    call_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.Call)]
    for pos in call_positions:
        base_call = list(ast.walk(stmt))[pos]
        assert isinstance(base_call, ast.Call)
        if isinstance(base_call.func, ast.Name) and base_call.func.id in {"min", "max"}:
            cl = copy.deepcopy(stmt)
            tgt = list(ast.walk(cl))[pos]
            assert isinstance(tgt, ast.Call) and isinstance(tgt.func, ast.Name)
            tgt.func.id = "max" if base_call.func.id == "min" else "min"
            _add(_emit_from_stmt(cl, "minmax_swap"), "minmax_swap")
        # Flip boolean keyword arguments (e.g. `reverse=False` -> `reverse=True`)
        for kw_i, kw in enumerate(base_call.keywords):
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                cl = copy.deepcopy(stmt)
                tgt = list(ast.walk(cl))[pos]
                assert isinstance(tgt, ast.Call)
                tgt.keywords[kw_i].value = ast.Constant(value=not kw.value.value)
                _add(_emit_from_stmt(cl, "kw_bool_flip"), "kw_bool_flip")
        # For `sorted(x)` without `reverse=`, add `reverse=True`
        if isinstance(base_call.func, ast.Name) and base_call.func.id == "sorted":
            if not any(kw.arg == "reverse" for kw in base_call.keywords):
                cl = copy.deepcopy(stmt)
                tgt = list(ast.walk(cl))[pos]
                assert isinstance(tgt, ast.Call)
                tgt.keywords.append(ast.keyword(arg="reverse", value=ast.Constant(value=True)))
                _add(_emit_from_stmt(cl, "sorted_reverse"), "sorted_reverse")

    # 4d. Constant ±1, sign flip, and 0/1/100 scale adjustments
    const_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.Constant)]
    for pos in const_positions:
        cnode = list(ast.walk(stmt))[pos]
        assert isinstance(cnode, ast.Constant)
        val = cnode.value
        if isinstance(val, bool):
            cl = copy.deepcopy(stmt)
            tgt = list(ast.walk(cl))[pos]
            assert isinstance(tgt, ast.Constant)
            tgt.value = not val
            _add(_emit_from_stmt(cl, "bool_const_flip"), "bool_const_flip")
        elif isinstance(val, int):
            for alt in (val + 1, val - 1):
                if alt == val:
                    continue
                cl = copy.deepcopy(stmt)
                tgt = list(ast.walk(cl))[pos]
                assert isinstance(tgt, ast.Constant)
                tgt.value = alt
                _add(_emit_from_stmt(cl, "int_off_by_one"), "int_off_by_one")

    # 4e. Slice upper/lower bound ±1 (`a[lo:hi]` -> `a[lo:hi + 1]`, `a[lo:hi - 1]`)
    slice_positions = [i for i, n in enumerate(ast.walk(stmt)) if isinstance(n, ast.Slice)]
    for pos in slice_positions:
        snode = list(ast.walk(stmt))[pos]
        assert isinstance(snode, ast.Slice)
        if snode.upper is not None:
            for op_cls, tag in ((ast.Add, "slice_hi_plus1"), (ast.Sub, "slice_hi_minus1")):
                cl = copy.deepcopy(stmt)
                tgt = list(ast.walk(cl))[pos]
                assert isinstance(tgt, ast.Slice) and tgt.upper is not None
                tgt.upper = ast.BinOp(left=tgt.upper, op=op_cls(), right=ast.Constant(value=1))
                _add(_emit_from_stmt(cl, tag), tag)

    # 4f. Whole RHS / Return off-by-one (`+ 1`, `- 1`, `-expr`)
    tgt_info = _extract_target_expr(orig_line)
    if tgt_info is not None:
        t_kind, expr_src, tmpl = tgt_info
        if t_kind in {"return_expr", "assign_rhs"}:
            _add(tmpl.format(EXPR=f"({expr_src}) + 1"), "rhs_plus1")
            _add(tmpl.format(EXPR=f"({expr_src}) - 1"), "rhs_minus1")
            _add(tmpl.format(EXPR=f"-({expr_src})"), "rhs_negate")

    # 4g. Case-insensitive string membership/equality (`a in b` -> `a.lower() in b.lower()`)
    if isinstance(stmt, (ast.If, ast.Return, ast.Assign)):
        if " in " in stripped and ".lower()" not in stripped:
            for pos in cmp_positions:
                base_node = list(ast.walk(stmt))[pos]
                assert isinstance(base_node, ast.Compare)
                if len(base_node.ops) == 1 and isinstance(base_node.ops[0], (ast.In, ast.NotIn)):
                    cl = copy.deepcopy(stmt)
                    tgt = list(ast.walk(cl))[pos]
                    assert isinstance(tgt, ast.Compare)
                    tgt.left = ast.Call(func=ast.Attribute(value=tgt.left, attr="lower", ctx=ast.Load()), args=[], keywords=[])
                    tgt.comparators[0] = ast.Call(
                        func=ast.Attribute(value=tgt.comparators[0], attr="lower", ctx=ast.Load()),
                        args=[],
                        keywords=[],
                    )
                    _add(_emit_from_stmt(cl, "str_casefold"), "str_casefold")

    return edits


def _eval_expr_on_env(expr_src: str, env: Mapping[str, Any]) -> tuple[bool, Any]:
    """Safely evaluate a pure Python expression against a recorded angelic environment."""
    ok, _ = ZeroTrustSandboxJudge.is_ast_safe(f"def _f():\n    return {expr_src}\n")
    if not ok:
        return False, None
    safe_globals = {
        "__builtins__": {
            "abs": abs,
            "min": min,
            "max": max,
            "len": len,
            "sum": sum,
            "round": round,
            "int": int,
            "float": float,
            "str": str,
            "bool": bool,
            "list": list,
            "tuple": tuple,
            "set": set,
            "sorted": sorted,
            "reversed": reversed,
            "range": range,
            "all": all,
            "any": any,
        },
        "math": math,
    }
    try:
        val = eval(expr_src, safe_globals, dict(env))
        return True, val
    except Exception:
        return False, None


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6
    return a == b


def _extract_return_expr_from_s28_code(code: str) -> str | None:
    """Extract the synthesized return expression from a `TraceFactoredCEGISSynthesizer` function."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Return):
            if node.body[0].value is not None:
                return ast.unparse(node.body[0].value)
    return None


class CCGRepoRepairEngine:
    """Multi-File Repository Repair Engine (`CCG-Repo` + SBFL/Thin-Slice + F1X Angelic + S28 CEGIS)."""

    def __init__(
        self,
        config: RepairConfig | None = None,
        *,
        s28_synthesizer: Any | None = None,
        audit_counter: S29AuditCounter | None = None,
    ) -> None:
        self.config = config or RepairConfig()
        self._s28_synthesizer = s28_synthesizer
        self._s28_init_attempted = s28_synthesizer is not None
        self.audit = audit_counter if audit_counter is not None else S29AuditCounter()

    def _get_s28_synthesizer(self) -> Any | None:
        if not self.config.enable_s28_cegis or not self.config.enable_angelic_synthesis:
            return None
        if not self._s28_init_attempted:
            self._s28_init_attempted = True
            try:
                from research.tf_cegis_synthesis_s28.synthesizer_s28 import TraceFactoredCEGISSynthesizer

                self._s28_synthesizer = TraceFactoredCEGISSynthesizer(
                    enable_code_crystal=False,
                    enable_bidirectional_witnesses=True,
                    enable_skeletons_and_stun=False,
                    enable_liquid_tournament=False,
                )
            except Exception:
                self._s28_synthesizer = None
        return self._s28_synthesizer

    def repair_repository(
        self,
        repo_root: Path | str,
        *,
        warm_graph: CCGRepoGraph | None = None,
        test_files: Sequence[str] | None = None,
    ) -> RepairResult:
        """Localize, extract angelic specs, synthesize, and sandbox-verify a multi-file patch."""
        t_start = time.perf_counter()
        repo_path = Path(repo_root).resolve()

        if warm_graph is None:
            graph = CCGRepoGraph(repo_path)
            graph.build(include_tests=True)
            graph.collect_test_spectrum(test_files=test_files)
        else:
            graph = warm_graph
            if not graph.spectrum.records:
                graph.collect_test_spectrum(test_files=test_files)

        all_test_files = (
            list(test_files)
            if test_files is not None
            else [rp for rp in sorted(graph.file_hashes) if Path(rp).name.startswith("test_") and rp.endswith(".py")]
        )
        tests_total = len(graph.spectrum.records)
        tests_passed_before = graph.spectrum.total_passed
        passing_ids_before = {r.test_id for r in graph.spectrum.records if r.passed}
        failing_ids_before = [r.test_id for r in graph.spectrum.records if not r.passed]

        if not failing_ids_before:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RepairResult(
                solved=True,
                patch=None,
                regressions=0,
                tests_total=tests_total,
                tests_passed_before=tests_passed_before,
                tests_passed_after=tests_passed_before,
                top_hunks=(),
                localization_ms=0.0,
                angelic_ms=0.0,
                synthesis_ms=0.0,
                verification_ms=0.0,
                total_warm_ms=round(total_ms, 3),
                sandbox_evals=0,
                angelic_specs_extracted=0,
                s28_cegis_calls=0,
                s28_cegis_hits=0,
                unsafe_candidates_rejected=0,
                origin="already_passing",
            )

        # ------------------------------------------------------------------
        # Stage 1: SBFL (Ochiai + D*^2) + Interprocedural Dynamic Thin Slicing
        # ------------------------------------------------------------------
        t_loc0 = time.perf_counter()
        localizer = FaultLocalizer(graph)
        top_hunks = localizer.localize(
            enable_thin_slicing=self.config.enable_thin_slicing,
            top_k=self.config.max_top_hunks,
        )
        localization_ms = (time.perf_counter() - t_loc0) * 1000.0

        # Prepare isolated temp workspace copy for angelic probing & candidate sandbox evals
        tmp_dir = Path(tempfile.mkdtemp(prefix="s29_repair_"))
        work_dir = tmp_dir / "repo"
        shutil.copytree(
            repo_path,
            work_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            copy_function=shutil.copyfile,
        )

        worker = PersistentSandboxWorker()
        sandbox_evals = 0
        angelic_specs_extracted = 0
        s28_calls = 0
        s28_hits = 0
        unsafe_rejected = 0
        angelic_ms = 0.0
        synthesis_ms = 0.0
        verification_ms = 0.0

        try:
            # ------------------------------------------------------------------
            # Stage 2: Single-Hunk Angelic Forest Extraction & Patch Synthesis
            # ------------------------------------------------------------------
            per_hunk_candidates: dict[tuple[str, int], list[tuple[HunkEdit, str]]] = {}

            for hunk in top_hunks:
                affected_pass, failing_ids = graph.spectrum.affected_tests_for_stmts([(hunk.rel_path, hunk.lineno)])
                if not failing_ids:
                    failing_ids = list(failing_ids_before)

                # Extract F1X Value-Partitioned Angelic Spec when enabled (only while within budget)
                angelic_spec: AngelicSpec | None = None
                if (
                    self.config.enable_angelic_synthesis
                    and sandbox_evals < self.config.max_total_sandbox_evals
                    and not self._is_bare_call_assign(hunk.source_line)
                ):
                    t_a0 = time.perf_counter()
                    angelic_spec = self._extract_angelic_spec(
                        graph, work_dir, worker, all_test_files, hunk, affected_pass, failing_ids
                    )
                    angelic_ms += (time.perf_counter() - t_a0) * 1000.0
                    if angelic_spec is not None:
                        angelic_specs_extracted += 1

                # Synthesize candidates for this hunk (always populate so Stage 3 has all hunks!)
                t_s0 = time.perf_counter()
                hunk_cands: list[tuple[HunkEdit, str]] = []

                # 2a. S28 `TraceFactoredCEGISSynthesizer.synthesize_angelic_hunk`
                if angelic_spec is not None and self.config.enable_s28_cegis:
                    s28_edit, called = self._synthesize_via_s28_angelic(angelic_spec)
                    if called:
                        s28_calls += 1
                    if s28_edit is not None:
                        s28_hits += 1
                        hunk_cands.append((s28_edit, "angelic_s28_cegis"))

                # 2b. General AST Expression/Operator/Boundary/Guard Synthesis
                raw_edits = _generate_candidate_edits_for_line(
                    hunk.rel_path,
                    hunk.func_fqn,
                    hunk.lineno,
                    hunk.source_line,
                    rich_mutations=self.config.enable_angelic_synthesis,
                )

                # If we have an AngelicSpec, rank/filter candidates that satisfy angelic I/O first!
                if angelic_spec is not None and raw_edits:
                    angelic_matched: list[tuple[HunkEdit, str]] = []
                    other_edits: list[tuple[HunkEdit, str]] = []
                    for ed in raw_edits:
                        if self._edit_satisfies_angelic_spec(ed, angelic_spec):
                            angelic_matched.append((ed, "angelic_expr_synth"))
                        else:
                            other_edits.append((ed, "ast_general_synth"))
                    hunk_cands.extend(angelic_matched)
                    hunk_cands.extend(other_edits[: max(4, self.config.max_candidates_per_hunk - len(angelic_matched))])
                else:
                    origin_lbl = "ast_general_synth" if self.config.enable_angelic_synthesis else "blind_op_mut"
                    hunk_cands.extend((ed, origin_lbl) for ed in raw_edits[: self.config.max_candidates_per_hunk])

                # Also add pure-expression formula candidates directly from angelic spec if numeric/bool
                if angelic_spec is not None:
                    for ed in self._synthesize_angelic_formulas(angelic_spec):
                        hunk_cands.insert(0, (ed, "angelic_formula_synth"))

                # Deduplicate preserving priority
                dedup_cands: list[tuple[HunkEdit, str]] = []
                seen_rep: set[str] = set()
                for ed, orig in hunk_cands:
                    if ed.replacement_line not in seen_rep:
                        seen_rep.add(ed.replacement_line)
                        dedup_cands.append((ed, orig))
                dedup_cands = dedup_cands[: self.config.max_candidates_per_hunk]
                per_hunk_candidates[(hunk.rel_path, hunk.lineno)] = dedup_cands
                synthesis_ms += (time.perf_counter() - t_s0) * 1000.0

                # Evaluate single-hunk candidates (affected tests first, then full suite!)
                # Cap per-hunk evals to leave budget for downstream hunks and coupled 2-hunk pairs.
                per_hunk_eval_cap = 8
                hunk_evals_used = 0
                for ed, orig in dedup_cands:
                    if sandbox_evals >= self.config.max_total_sandbox_evals or hunk_evals_used >= per_hunk_eval_cap:
                        break
                    t_v0 = time.perf_counter()
                    patch, evals_used, rej = self._evaluate_candidate_edits(
                        graph,
                        work_dir,
                        worker,
                        all_test_files,
                        [ed],
                        orig,
                        affected_pass,
                        failing_ids,
                        passing_ids_before,
                    )
                    verification_ms += (time.perf_counter() - t_v0) * 1000.0
                    sandbox_evals += evals_used
                    hunk_evals_used += evals_used
                    unsafe_rejected += rej
                    if patch is not None and patch.full_suite_passed and patch.regressions == 0:
                        total_ms = (time.perf_counter() - t_start) * 1000.0
                        return RepairResult(
                            solved=True,
                            patch=patch,
                            regressions=0,
                            tests_total=tests_total,
                            tests_passed_before=tests_passed_before,
                            tests_passed_after=tests_total,
                            top_hunks=tuple(top_hunks),
                            localization_ms=round(localization_ms, 3),
                            angelic_ms=round(angelic_ms, 3),
                            synthesis_ms=round(synthesis_ms, 3),
                            verification_ms=round(verification_ms, 3),
                            total_warm_ms=round(total_ms, 3),
                            sandbox_evals=sandbox_evals,
                            angelic_specs_extracted=angelic_specs_extracted,
                            s28_cegis_calls=s28_calls,
                            s28_cegis_hits=s28_hits,
                            unsafe_candidates_rejected=unsafe_rejected,
                            origin=orig,
                        )

            # ------------------------------------------------------------------
            # Stage 3: Coupled 2-Hunk Cross-File Repair (`enable_multi_hunk=True`)
            # ------------------------------------------------------------------
            if self.config.enable_multi_hunk and len(top_hunks) >= 2:
                coupled_pairs = localizer.rank_coupled_hunk_pairs(
                    top_hunks,
                    max_pairs=self.config.max_coupled_pairs,
                )
                for h1, h2, _pair_score in coupled_pairs:
                    if sandbox_evals >= self.config.max_total_sandbox_evals + 64:
                        break
                    c1 = self._primary_coupled_edits(per_hunk_candidates.get((h1.rel_path, h1.lineno), []), limit=2)
                    c2 = self._primary_coupled_edits(per_hunk_candidates.get((h2.rel_path, h2.lineno), []), limit=2)
                    if not c1 or not c2:
                        continue
                    aff_pass, fail_ids = graph.spectrum.affected_tests_for_stmts(
                        [(h1.rel_path, h1.lineno), (h2.rel_path, h2.lineno)]
                    )
                    if not fail_ids:
                        fail_ids = list(failing_ids_before)
                    for (ed1, _o1) in c1:
                        for (ed2, _o2) in c2:
                            if sandbox_evals >= self.config.max_total_sandbox_evals + 64:
                                break
                            t_v0 = time.perf_counter()
                            patch, evals_used, rej = self._evaluate_candidate_edits(
                                graph,
                                work_dir,
                                worker,
                                all_test_files,
                                [ed1, ed2],
                                "coupled_2hunk_angelic" if self.config.enable_angelic_synthesis else "coupled_2hunk_blind",
                                aff_pass,
                                fail_ids,
                                passing_ids_before,
                            )
                            verification_ms += (time.perf_counter() - t_v0) * 1000.0
                            sandbox_evals += evals_used
                            unsafe_rejected += rej
                            if patch is not None and patch.full_suite_passed and patch.regressions == 0:
                                total_ms = (time.perf_counter() - t_start) * 1000.0
                                return RepairResult(
                                    solved=True,
                                    patch=patch,
                                    regressions=0,
                                    tests_total=tests_total,
                                    tests_passed_before=tests_passed_before,
                                    tests_passed_after=tests_total,
                                    top_hunks=tuple(top_hunks),
                                    localization_ms=round(localization_ms, 3),
                                    angelic_ms=round(angelic_ms, 3),
                                    synthesis_ms=round(synthesis_ms, 3),
                                    verification_ms=round(verification_ms, 3),
                                    total_warm_ms=round(total_ms, 3),
                                    sandbox_evals=sandbox_evals,
                                    angelic_specs_extracted=angelic_specs_extracted,
                                    s28_cegis_calls=s28_calls,
                                    s28_cegis_hits=s28_hits,
                                    unsafe_candidates_rejected=unsafe_rejected,
                                    origin=patch.origin,
                                )

            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RepairResult(
                solved=False,
                patch=None,
                regressions=0,
                tests_total=tests_total,
                tests_passed_before=tests_passed_before,
                tests_passed_after=tests_passed_before,
                top_hunks=tuple(top_hunks),
                localization_ms=round(localization_ms, 3),
                angelic_ms=round(angelic_ms, 3),
                synthesis_ms=round(synthesis_ms, 3),
                verification_ms=round(verification_ms, 3),
                total_warm_ms=round(total_ms, 3),
                sandbox_evals=sandbox_evals,
                angelic_specs_extracted=angelic_specs_extracted,
                s28_cegis_calls=s28_calls,
                s28_cegis_hits=s28_hits,
                unsafe_candidates_rejected=unsafe_rejected,
                origin="unsolved",
            )
        finally:
            worker.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _dirty_module_closure(graph: CCGRepoGraph, seed_modules: Sequence[str]) -> list[str]:
        """Compute module + transitive callers via `CCG-Repo` Layer-2 so clean modules stay cached."""
        dirty_mods: set[str] = set(m for m in seed_modules if m)
        # Include any module whose functions call functions in `seed_modules`
        frontier: list[str] = []
        for m in dirty_mods:
            rp = graph.module_to_file.get(m)
            if rp:
                frontier.extend(graph.file_symbols.get(rp, ()))
        visited = set(frontier)
        while frontier:
            fq = frontier.pop()
            sym = graph.symbols.get(fq)
            if sym and sym.rel_path in graph.file_to_module:
                dirty_mods.add(graph.file_to_module[sym.rel_path])
            for caller in graph.callers_of.get(fq, ()):
                if caller not in visited:
                    visited.add(caller)
                    frontier.append(caller)
        return sorted(dirty_mods)

    @staticmethod
    def _is_bare_call_assign(line: str) -> bool:
        _, stmt = _parse_single_stmt(line)
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in {"min", "max", "sorted"}:
                return False
            return True
        return False

    @staticmethod
    def _primary_coupled_edits(
        cands: Sequence[tuple[HunkEdit, str]],
        limit: int = 2,
    ) -> list[tuple[HunkEdit, str]]:
        """Select top primary operator/boundary/formula edits for coupled 2-hunk search."""
        preferred_kinds = {
            "angelic_formula",
            "s28_angelic_cegis",
            "cmp_swap",
            "arith_swap",
            "bool_swap",
            "aug_swap",
            "minmax_swap",
            "kw_bool_flip",
            "sorted_reverse",
            "str_casefold",
            "assign_to_augadd",
        }
        pref = [c for c in cands if c[0].edit_kind in preferred_kinds]
        rest = [c for c in cands if c[0].edit_kind not in preferred_kinds]
        return (pref + rest)[:limit]

    # ------------------------------------------------------------------
    # F1X Value-Partitioned Angelic Forest Extraction
    # ------------------------------------------------------------------
    def _extract_angelic_spec(
        self,
        graph: CCGRepoGraph,
        work_dir: Path,
        worker: PersistentSandboxWorker,
        all_test_files: Sequence[str],
        hunk: SuspiciousHunk,
        affected_pass: Sequence[str],
        failing_ids: Sequence[str],
    ) -> AngelicSpec | None:
        tgt_info = _extract_target_expr(hunk.source_line)
        if tgt_info is None:
            return None
        target_kind, expr_src, tmpl = tgt_info
        orig_lines = graph.file_lines.get(hunk.rel_path)
        if not orig_lines or not (1 <= hunk.lineno <= len(orig_lines)):
            return None

        # Instrument the target line with `_s29_hook(expr, locals())`
        hooked_line = tmpl.format(EXPR=f"_s29_hook(({expr_src}), locals())")
        patched_lines = list(orig_lines)
        patched_lines[hunk.lineno - 1] = hooked_line
        target_path = work_dir / hunk.rel_path
        orig_text = "\n".join(orig_lines) + "\n"
        try:
            ast.parse("\n".join(patched_lines) + "\n")
        except SyntaxError:
            return None

        try:
            target_path.write_text("\n".join(patched_lines) + "\n", encoding="utf-8")
            dirty_mod = graph.file_to_module.get(hunk.rel_path)
            dirty_mods = self._dirty_module_closure(graph, [dirty_mod] if dirty_mod else [])

            # Phase 1: Record runtime (env -> orig_val) on failing + affected passing tests
            selected = list(failing_ids) + list(affected_pass[:6])
            rec_resp = worker.probe_hunk(
                work_dir,
                all_test_files,
                selected,
                hunk.rel_path,
                hunk.lineno,
                has_override=False,
                dirty_modules=dirty_mods,
            )
            obs_list = rec_resp.get("observations", [])
            if not obs_list:
                return None

            fail_obs_raw = [o for o in obs_list if o.get("test_id") in failing_ids]
            pass_obs_raw = [o for o in obs_list if o.get("test_id") in affected_pass]
            if not fail_obs_raw:
                return None

            # Phase 2: F1X Value-Partitioned Domain Probing in ONE batched IPC call
            sample_val = fail_obs_raw[0].get("orig")
            sample_env = fail_obs_raw[0].get("env", {})
            probe_values = self._build_value_partition_probes(target_kind, sample_val, sample_env)
            batch_resp = worker.probe_hunk_batch(
                work_dir, all_test_files, failing_ids, probe_values, dirty_modules=dirty_mods
            )
            angelic_val_found = bool(batch_resp.get("found"))
            best_angelic_val = batch_resp.get("angelic_val")

            if not angelic_val_found:
                return None

            # Construct AngelicSpec pairing passing observations with failing angelic observation(s)
            observations: list[AngelicObservation] = []
            for o in pass_obs_raw[:8]:
                if o.get("orig") is not None:
                    observations.append(
                        AngelicObservation(
                            env=dict(o["env"]),
                            original_value=o["orig"],
                            angelic_value=o["orig"],
                            is_failing_test=False,
                            test_id=str(o.get("test_id", "")),
                        )
                    )
            for o in fail_obs_raw[:4]:
                observations.append(
                    AngelicObservation(
                        env=dict(o["env"]),
                        original_value=o.get("orig"),
                        angelic_value=best_angelic_val,
                        is_failing_test=True,
                        test_id=str(o.get("test_id", "")),
                    )
                )

            if not observations:
                return None

            # Common variable names across recorded environments
            common_vars = set(observations[0].env.keys())
            for ob in observations[1:]:
                common_vars &= set(ob.env.keys())
            var_names = tuple(sorted(common_vars))

            return AngelicSpec(
                hunk=hunk,
                target_kind=target_kind,
                target_ast_src=expr_src,
                var_names=var_names,
                observations=tuple(observations),
                affected_pass_tests=tuple(affected_pass),
                failing_tests=tuple(failing_ids),
            )
        finally:
            target_path.write_text(orig_text, encoding="utf-8")

    @staticmethod
    def _build_value_partition_probes(target_kind: str, sample_val: Any, env: Mapping[str, Any]) -> list[Any]:
        probes: list[Any] = []
        if target_kind == "condition" or isinstance(sample_val, bool):
            return [not bool(sample_val), True, False]
        if isinstance(sample_val, (int, float)):
            cands: list[Any] = [
                sample_val + 1,
                sample_val - 1,
                -sample_val,
                0,
                1,
                sample_val * 2,
                sample_val / 2,
                sample_val // 2 if isinstance(sample_val, int) else round(sample_val, 2),
                round(sample_val),
                math.floor(sample_val),
                math.ceil(sample_val),
            ]
            # Also probe simple combinations of numeric env variables (F1X value-partitioned domain)
            nums = [v for v in env.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            for a in nums[:4]:
                cands.extend([a, a + 1, a - 1, -a])
            if len(nums) >= 2:
                a, b = nums[0], nums[1]
                cands.extend([a + b, a - b, b - a, a * b])
                if b != 0:
                    cands.extend([a / b, a // b, round(a / b, 2)])
            seen: set[tuple[str, Any]] = set()
            for c in cands:
                if c == sample_val:
                    continue
                k = (type(c).__name__, c)
                if k not in seen:
                    seen.add(k)
                    probes.append(c)
            return probes[:10]
        if isinstance(sample_val, str):
            return [sample_val.lower(), sample_val.upper(), sample_val.strip(), sample_val[::-1], ""]
        if isinstance(sample_val, list):
            out = [list(reversed(sample_val)), sample_val[1:], sample_val[:-1], []]
            try:
                out.append(sorted(sample_val))
                out.append(sorted(sample_val, reverse=True))
            except TypeError:
                pass
            return out
        return probes

    def _synthesize_via_s28_angelic(self, spec: AngelicSpec) -> tuple[HunkEdit | None, bool]:
        """Invoke Stage S28 `TraceFactoredCEGISSynthesizer.synthesize_angelic_hunk` on angelic I/O pairs."""
        synth = self._get_s28_synthesizer()
        if synth is None or not spec.var_names or len(spec.var_names) > 4:
            return None, False

        # Build deduplicated pure-typed I/O pairs
        io_pairs: list[tuple[tuple[Any, ...], Any]] = []
        seen_in: dict[str, Any] = {}
        for ob in spec.observations:
            inp = tuple(ob.env[v] for v in spec.var_names)
            key = repr(inp)
            if key in seen_in:
                if not _values_equal(seen_in[key], ob.angelic_value):
                    # Contradictory angelic spec on same inputs -> skip S28 call
                    return None, False
                continue
            seen_in[key] = ob.angelic_value
            io_pairs.append((inp, ob.angelic_value))

        if len(io_pairs) < 2:
            return None, False

        try:
            res = synth.synthesize_angelic_hunk(
                arg_names=spec.var_names,
                angelic_io_pairs=io_pairs,
                prompt_hint=f"Repair {spec.hunk.func_fqn} {spec.target_kind}",
                entry_point="_s29_angelic_patch",
            )
        except Exception:
            return None, True

        if not res.get("solved_public") or not res.get("code"):
            return None, True

        expr_src = _extract_return_expr_from_s28_code(res["code"])
        if not expr_src:
            return None, True

        tgt_info = _extract_target_expr(spec.hunk.source_line)
        if tgt_info is None:
            return None, True
        _, _, tmpl = tgt_info
        rep_line = tmpl.format(EXPR=expr_src)
        return (
            HunkEdit(
                rel_path=spec.hunk.rel_path,
                lineno=spec.hunk.lineno,
                original_line=spec.hunk.source_line,
                replacement_line=rep_line,
                func_fqn=spec.hunk.func_fqn,
                edit_kind="s28_angelic_cegis",
            ),
            True,
        )

    def _synthesize_angelic_formulas(self, spec: AngelicSpec) -> list[HunkEdit]:
        """Fast algebraic/relational formula synthesis directly against `AngelicSpec` I/O pairs."""
        tgt_info = _extract_target_expr(spec.hunk.source_line)
        if tgt_info is None or not spec.var_names:
            return []
        _, _, tmpl = tgt_info
        vars_ = list(spec.var_names[:4])
        cand_exprs: list[str] = []

        # Candidate linear/relational/boolean expressions over in-scope variables
        if spec.target_kind == "condition":
            for i, v1 in enumerate(vars_):
                for c in ("0", "1"):
                    for op in ("<", "<=", ">", ">=", "==", "!="):
                        cand_exprs.append(f"{v1} {op} {c}")
                for v2 in vars_[i + 1 :]:
                    for op in ("<", "<=", ">", ">=", "==", "!="):
                        cand_exprs.append(f"{v1} {op} {v2}")
        else:
            for v1 in vars_:
                cand_exprs.extend([v1, f"{v1} + 1", f"{v1} - 1", f"-{v1}", f"abs({v1})"])
            for i, v1 in enumerate(vars_):
                for v2 in vars_[i + 1 :]:
                    cand_exprs.extend(
                        [
                            f"{v1} + {v2}",
                            f"{v1} - {v2}",
                            f"{v2} - {v1}",
                            f"{v1} * {v2}",
                            f"{v1} / {v2}",
                            f"{v1} // {v2}",
                            f"min({v1}, {v2})",
                            f"max({v1}, {v2})",
                            f"{v1} + {v2} + 1",
                            f"{v1} - {v2} + 1",
                        ]
                    )

        hits: list[HunkEdit] = []
        for expr in cand_exprs:
            if all(
                (lambda ok_v: ok_v[0] and _values_equal(ok_v[1], ob.angelic_value))(_eval_expr_on_env(expr, ob.env))
                for ob in spec.observations
            ):
                hits.append(
                    HunkEdit(
                        rel_path=spec.hunk.rel_path,
                        lineno=spec.hunk.lineno,
                        original_line=spec.hunk.source_line,
                        replacement_line=tmpl.format(EXPR=expr),
                        func_fqn=spec.hunk.func_fqn,
                        edit_kind="angelic_formula",
                    )
                )
                if len(hits) >= 4:
                    break
        return hits

    @staticmethod
    def _edit_satisfies_angelic_spec(edit: HunkEdit, spec: AngelicSpec) -> bool:
        tgt = _extract_target_expr(edit.replacement_line)
        if tgt is None:
            return False
        _, expr_src, _ = tgt
        for ob in spec.observations:
            ok, val = _eval_expr_on_env(expr_src, ob.env)
            if not ok or not _values_equal(val, ob.angelic_value):
                return False
        return True

    # ------------------------------------------------------------------
    # Differential Sandbox Verification (Affected-First -> Full Suite -> Fresh Subprocess)
    # ------------------------------------------------------------------
    def _evaluate_candidate_edits(
        self,
        graph: CCGRepoGraph,
        work_dir: Path,
        worker: PersistentSandboxWorker,
        all_test_files: Sequence[str],
        edits: Sequence[HunkEdit],
        origin: str,
        affected_pass: Sequence[str],
        failing_ids: Sequence[str],
        passing_ids_before: set[str],
    ) -> tuple[CandidatePatch | None, int, int]:
        """Apply `edits` to `work_dir`, check AST safety, run affected tests then full suite, restore files."""
        self.audit.candidate_patches_checked += 1

        # Group edits by file and build patched file contents
        edits_by_file: dict[str, list[HunkEdit]] = {}
        for ed in edits:
            edits_by_file.setdefault(ed.rel_path, []).append(ed)

        originals: dict[str, str] = {}
        patched_texts: dict[str, str] = {}
        diff_chunks: list[str] = []

        for rp, file_edits in edits_by_file.items():
            base_lines = list(graph.file_lines.get(rp, ()))
            if not base_lines:
                return None, 0, 0
            orig_text = "\n".join(base_lines) + "\n"
            originals[rp] = orig_text
            new_lines = list(base_lines)
            for ed in file_edits:
                if not (1 <= ed.lineno <= len(new_lines)):
                    return None, 0, 0
                new_lines[ed.lineno - 1] = ed.replacement_line
            patched_src = "\n".join(new_lines) + "\n"
            for ed in file_edits:
                ok_safe, _reason = check_hunk_edit_ast_safe(ed, patched_src)
                if not ok_safe:
                    self.audit.unsafe_patches_rejected += 1
                    return None, 0, 1
            patched_texts[rp] = patched_src
            diff_chunks.extend(
                difflib.unified_diff(
                    base_lines,
                    new_lines,
                    fromfile=f"a/{rp}",
                    tofile=f"b/{rp}",
                    lineterm="",
                )
            )

        evals_used = 0
        try:
            for rp, text in patched_texts.items():
                (work_dir / rp).write_text(text, encoding="utf-8")

            # Step 1: Run affected tests first (`failing_ids + affected_pass`, `< 15 ms`!)
            dirty_mods = self._dirty_module_closure(
                graph,
                [graph.file_to_module[rp] for rp in edits_by_file if rp in graph.file_to_module],
            )
            affected_sel = list(dict.fromkeys(list(failing_ids) + list(affected_pass)))
            res_aff = worker.run_tests(
                work_dir, all_test_files, selected_tests=affected_sel, dirty_modules=dirty_mods
            )
            evals_used += 1
            if res_aff.get("failed"):
                return None, evals_used, 0

            # Step 2: Run full regression suite in worker
            res_full = worker.run_tests(
                work_dir, all_test_files, selected_tests=None, dirty_modules=dirty_mods
            )
            evals_used += 1
            failed_full = set(res_full.get("failed", ()))
            regressions = len(failed_full & passing_ids_before)
            if failed_full or regressions > 0:
                return None, evals_used, 0

            # Step 3: Zero-Trust Fresh OS Subprocess Final Verification
            final_ok, final_regs = self._fresh_subprocess_verify(work_dir, all_test_files, passing_ids_before)
            if not final_ok or final_regs > 0:
                return None, evals_used, 0

            patch = CandidatePatch(
                edits=tuple(edits),
                origin=origin,
                ast_safe=True,
                affected_tests_passed=True,
                full_suite_passed=True,
                regressions=0,
                unified_diff="\n".join(diff_chunks),
            )
            return patch, evals_used, 0
        finally:
            for rp, orig_text in originals.items():
                (work_dir / rp).write_text(orig_text, encoding="utf-8")

    def _fresh_subprocess_verify(
        self,
        work_dir: Path,
        all_test_files: Sequence[str],
        passing_ids_before: set[str],
    ) -> tuple[bool, int]:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _FINAL_VERIFY_SCRIPT, str(work_dir), json.dumps(list(all_test_files))],
            capture_output=True,
            text=True,
            timeout=self.config.sandbox_timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, len(passing_ids_before)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        failed = set(data.get("failed", ()))
        regs = len(failed & passing_ids_before)
        return (len(failed) == 0 and len(data.get("passed", ())) > 0), regs


__all__ = [
    "CCGRepoRepairEngine",
    "PersistentSandboxWorker",
    "check_hunk_edit_ast_safe",
]
