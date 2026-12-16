"""Permissive OSS / Python Stdlib + MBPP-Train E-Stitch Code Crystal for Stage S28.

Mines 10,000-65,536+ typed AST expression subtrees, comprehension idioms, higher-order
E-Stitch hole macros, and pure helper functions strictly from:
  1. Python's permissive `sys.base_prefix / "Lib"` standard library `.py` modules (PSF License),
  2. MBPP non-test training split (`task_id 511..974`, CC-BY-4.0).

STRICT ZERO-LEAKAGE & ISOLATION INVARIANTS:
- NEVER touches MBPP test (`11..510`) or HumanEval (`0..163`).
- Every mined template & instantiated program passes `ZeroTrustSandboxJudge.is_ast_safe`.
- Indexed in RAM by bit-packed `32-byte` (`4 x uint64`) `GaloisDescriptor32B` headers and persisted
  to gitignored `.external_eval_cache/s28_code_crystal/` (`s28_galois_headers_32b.bin` + JSON metadata)
  for sub-millisecond type/interval/length/multiset-compatible retrieval.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import warnings

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from research.synthesis_v2_s18.sandbox import safe_exec_function
from research.synthesis_v2_s18.stitch_learner import (
    StitchHoleLearner,
    canonicalize_train_program,
    prompt_tokens,
)
from research.tf_cegis_synthesis_s28.contracts import (
    CodeCrystalEntry,
    CompiledTaskSpec,
    GaloisDescriptor32B,
    T_ANY_MASK,
    T_BOOL,
    T_CONTAINER_MASK,
    T_DICT,
    T_FLOAT,
    T_INT,
    T_LIST,
    T_LIST_INT,
    T_LIST_STR,
    T_NUMERIC_MASK,
    T_SEQ_MASK,
    T_SET,
    T_STR,
    T_TUPLE,
    TrainCodeExample,
    compressed_bits,
    type_tag_to_mask,
    types_compatible,
)

_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "decimal",
        "operator",
        "heapq",
        "collections",
        "bisect",
        "itertools",
        "functools",
        "fractions",
        "statistics",
        "re",
        "json",
        "csv",
        "string",
        "copy",
    }
)

_SAFE_BUILTINS_SET: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytes",
        "bytearray",
        "callable",
        "chr",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hash",
        "hex",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "type",
        "zip",
        "True",
        "False",
        "None",
    }
)

_STDLIB_SYMBOL_TO_QUALIFIED: dict[str, tuple[str, str]] = {
    "Counter": ("collections", "collections.Counter"),
    "defaultdict": ("collections", "collections.defaultdict"),
    "deque": ("collections", "collections.deque"),
    "sqrt": ("math", "math.sqrt"),
    "isqrt": ("math", "math.isqrt"),
    "gcd": ("math", "math.gcd"),
    "lcm": ("math", "math.lcm"),
    "ceil": ("math", "math.ceil"),
    "floor": ("math", "math.floor"),
    "factorial": ("math", "math.factorial"),
    "comb": ("math", "math.comb"),
    "perm": ("math", "math.perm"),
    "prod": ("math", "math.prod"),
    "hypot": ("math", "math.hypot"),
    "log": ("math", "math.log"),
    "log2": ("math", "math.log2"),
    "log10": ("math", "math.log10"),
    "exp": ("math", "math.exp"),
    "sin": ("math", "math.sin"),
    "cos": ("math", "math.cos"),
    "tan": ("math", "math.tan"),
    "atan2": ("math", "math.atan2"),
    "radians": ("math", "math.radians"),
    "degrees": ("math", "math.degrees"),
    "isfinite": ("math", "math.isfinite"),
    "isnan": ("math", "math.isnan"),
    "isinf": ("math", "math.isinf"),
    "pi": ("math", "math.pi"),
    "inf": ("math", "math.inf"),
    "accumulate": ("itertools", "itertools.accumulate"),
    "chain": ("itertools", "itertools.chain"),
    "combinations": ("itertools", "itertools.combinations"),
    "combinations_with_replacement": ("itertools", "itertools.combinations_with_replacement"),
    "permutations": ("itertools", "itertools.permutations"),
    "product": ("itertools", "itertools.product"),
    "groupby": ("itertools", "itertools.groupby"),
    "islice": ("itertools", "itertools.islice"),
    "zip_longest": ("itertools", "itertools.zip_longest"),
    "compress": ("itertools", "itertools.compress"),
    "dropwhile": ("itertools", "itertools.dropwhile"),
    "takewhile": ("itertools", "itertools.takewhile"),
    "filterfalse": ("itertools", "itertools.filterfalse"),
    "starmap": ("itertools", "itertools.starmap"),
    "reduce": ("functools", "functools.reduce"),
    "bisect_left": ("bisect", "bisect.bisect_left"),
    "bisect_right": ("bisect", "bisect.bisect_right"),
    "insort": ("bisect", "bisect.insort"),
    "heappush": ("heapq", "heapq.heappush"),
    "heappop": ("heapq", "heapq.heappop"),
    "heapify": ("heapq", "heapq.heapify"),
    "nlargest": ("heapq", "heapq.nlargest"),
    "nsmallest": ("heapq", "heapq.nsmallest"),
    "mean": ("statistics", "statistics.mean"),
    "median": ("statistics", "statistics.median"),
    "mode": ("statistics", "statistics.mode"),
    "Fraction": ("fractions", "fractions.Fraction"),
    "Decimal": ("decimal", "decimal.Decimal"),
    "ascii_lowercase": ("string", "string.ascii_lowercase"),
    "ascii_uppercase": ("string", "string.ascii_uppercase"),
    "ascii_letters": ("string", "string.ascii_letters"),
    "digits": ("string", "string.digits"),
    "hexdigits": ("string", "string.hexdigits"),
    "punctuation": ("string", "string.punctuation"),
    "whitespace": ("string", "string.whitespace"),
    "itemgetter": ("operator", "operator.itemgetter"),
}

_PRIORITY_STDLIB_MODULES: tuple[str, ...] = (
    "collections",
    "itertools",
    "functools",
    "heapq",
    "bisect",
    "math",
    "statistics",
    "difflib",
    "re",
    "string",
    "calendar",
    "fractions",
    "decimal",
    "graphlib",
    "operator",
    "numbers",
    "textwrap",
    "ipaddress",
    "datetime",
    "random",
    "fnmatch",
    "colorsys",
    "csv",
    "json",
    "html",
    "quopri",
    "base64",
    "binascii",
    " bisect",
    "urllib",
    "pathlib",
    "shlex",
    "configparser",
    "ast",
    "tokenize",
    "keyword",
    "reprlib",
    "pprint",
    "enum",
    "dataclasses",
    "copy",
    "queue",
    "sched",
    " cmd",
    "getopt",
    "optparse",
    "argparse",
    "tarfile",
    "zipfile",
    "gzip",
    "bz2",
    "lzma",
    "hashlib",
    "hmac",
    "secrets",
    "uuid",
)

_SKIP_STDLIB_DIRS: frozenset[str] = frozenset(
    {
        "test",
        "tests",
        "idlelib",
        "tkinter",
        "turtledemo",
        "ctypes",
        "ensurepip",
        "venv",
        "site-packages",
        "__pycache__",
        "lib2to3",
        "distutils",
        "multiprocessing",
        "concurrent",
        "asyncio",
        "curses",
        "msilib",
        "winreg",
    }
)

_IDENT_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def _split_identifier_cues(name: str) -> list[str]:
    out: list[str] = []
    for chunk in name.split("_"):
        if not chunk:
            continue
        for part in _IDENT_SPLIT_RE.findall(chunk):
            w = part.lower()
            if len(w) >= 2 and not w.isdigit():
                out.append(w)
    return out


def _infer_static_expr_galois(node: ast.AST, code_str: str) -> tuple[str, GaloisDescriptor32B]:
    """Fast static return-type & Galois abstract range inference over a normalized AST subtree."""
    ret_tag = "any"
    t_mask = T_ANY_MASK

    if isinstance(node, ast.ListComp) or isinstance(node, ast.List):
        ret_tag = "list"
        t_mask = T_LIST | T_LIST_INT | T_LIST_STR
    elif isinstance(node, ast.SetComp) or isinstance(node, ast.Set):
        ret_tag = "set"
        t_mask = T_SET
    elif isinstance(node, ast.DictComp) or isinstance(node, ast.Dict):
        ret_tag = "dict"
        t_mask = T_DICT
    elif isinstance(node, ast.Tuple):
        ret_tag = "tuple"
        t_mask = T_TUPLE
    elif isinstance(node, (ast.Compare, ast.BoolOp)):
        ret_tag = "bool"
        t_mask = T_BOOL
    elif isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            ret_tag = "bool"
            t_mask = T_BOOL
        elif isinstance(node.op, (ast.USub, ast.UAdd)):
            ret_tag = "num"
            t_mask = T_NUMERIC_MASK
        elif isinstance(node.op, ast.Invert):
            ret_tag = "int"
            t_mask = T_INT
    elif isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            ret_tag = "float"
            t_mask = T_FLOAT
        elif isinstance(node.op, (ast.FloorDiv, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
            ret_tag = "int"
            t_mask = T_INT | T_SET
        elif isinstance(node.op, (ast.Sub, ast.Pow)):
            ret_tag = "num"
            t_mask = T_NUMERIC_MASK | T_SET
        elif isinstance(node.op, (ast.Add, ast.Mult, ast.Mod)):
            ret_tag = "any"
            t_mask = T_NUMERIC_MASK | T_STR | T_LIST | T_TUPLE
    elif isinstance(node, ast.Call):
        fname = ""
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr
        if fname in {"len", "int", "ord", "hash", "bit_length", "count", "find", "rfind", "index", "isqrt", "gcd", "lcm", "factorial", "comb", "perm", "bisect_left", "bisect_right"}:
            ret_tag = "int"
            t_mask = T_INT
        elif fname in {"float", "sqrt", "sin", "cos", "tan", "log", "log2", "log10", "exp", "hypot", "mean"}:
            ret_tag = "float"
            t_mask = T_FLOAT
        elif fname in {"sum", "abs", "round", "prod", "median"}:
            ret_tag = "num"
            t_mask = T_NUMERIC_MASK
        elif fname in {"bool", "any", "all", "isinstance", "startswith", "endswith", "isdigit", "isalpha", "isalnum", "islower", "isupper", "isspace", "issubset", "issuperset", "isdisjoint"}:
            ret_tag = "bool"
            t_mask = T_BOOL
        elif fname in {"str", "chr", "bin", "hex", "oct", "join", "lower", "upper", "strip", "lstrip", "rstrip", "replace", "title", "capitalize", "swapcase", "sub", "zfill"}:
            ret_tag = "str"
            t_mask = T_STR
        elif fname in {"list", "sorted", "split", "splitlines", "findall", "nlargest", "nsmallest"}:
            ret_tag = "list"
            t_mask = T_LIST | T_LIST_INT | T_LIST_STR
        elif fname in {"tuple", "divmod", "span", "groups"}:
            ret_tag = "tuple"
            t_mask = T_TUPLE
        elif fname in {"set", "frozenset"}:
            ret_tag = "set"
            t_mask = T_SET
        elif fname in {"dict", "Counter", "fromkeys"}:
            ret_tag = "dict"
            t_mask = T_DICT

    return (ret_tag, GaloisDescriptor32B.top(t_mask))


def _collect_bound_names_in_expr(node: ast.AST) -> set[str]:
    """Collect variables bound internally by comprehensions, lambdas, or walrus expressions."""
    bound: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.comprehension):
            for t in ast.walk(sub.target):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
        elif isinstance(sub, ast.Lambda):
            for a in sub.args.args:
                bound.add(a.arg)
        elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
            bound.add(sub.target.id)
    return bound


class _ExprDeBruijnNormalizer(ast.NodeTransformer):
    """Normalize an AST expression subtree into a standalone `_s28_a0..` De Bruijn template
    while qualifying allowlisted stdlib calls and rejecting impure/unsupported references.
    """

    def __init__(self, file_import_map: Mapping[str, tuple[str, str]]) -> None:
        self.file_import_map = file_import_map
        self.bound_names: set[str] = set()
        self.param_map: dict[str, str] = {}
        self.param_cues: list[str] = []
        self.required_imports: set[str] = set()
        self.valid: bool = True

    def normalize(self, expr: ast.expr) -> tuple[str, int, tuple[str, ...], tuple[str, ...]] | None:
        self.bound_names = _collect_bound_names_in_expr(expr)
        cloned = copy.deepcopy(expr)
        transformed = self.visit(cloned)
        if not self.valid or not (1 <= len(self.param_map) <= 3):
            return None
        ast.fix_missing_locations(transformed)
        try:
            code = ast.unparse(transformed)
        except Exception:
            return None
        if len(code) > 220 or "\n" in code:
            return None
        # Verify AST safety of wrapped function
        args_sig = ", ".join(f"_s28_a{i}" for i in range(len(self.param_map)))
        imp_prefix = "".join(f"import {m}\n" for m in sorted(self.required_imports))
        wrapped = f"{imp_prefix}def _s28_fn({args_sig}):\n    return {code}\n"
        ok, _ = ZeroTrustSandboxJudge.is_ast_safe(wrapped)
        if not ok:
            return None
        return (code, len(self.param_map), tuple(sorted(self.required_imports)), tuple(dict.fromkeys(self.param_cues)))

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if node.attr.startswith("_"):
            self.valid = False
            return node
        if isinstance(node.value, ast.Name) and node.value.id in _ALLOWED_MODULES:
            self.required_imports.add(node.value.id)
            return node
        node.value = self.visit(node.value)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if any(kw.arg is None for kw in node.keywords):
            self.valid = False
            return node
        if any(isinstance(a, ast.Starred) for a in node.args):
            # Allow only safe zip(*x) or math.gcd(*x) / math.lcm(*x)
            is_zip_star = isinstance(node.func, ast.Name) and node.func.id == "zip" and len(node.args) == 1
            if not is_zip_star:
                self.valid = False
                return node
        self.generic_visit(node)
        return node

    def visit_Yield(self, node: ast.Yield) -> ast.AST:
        self.valid = False
        return node

    def visit_YieldFrom(self, node: ast.YieldFrom) -> ast.AST:
        self.valid = False
        return node

    def visit_Await(self, node: ast.Await) -> ast.AST:
        self.valid = False
        return node

    def visit_NamedExpr(self, node: ast.NamedExpr) -> ast.AST:
        self.valid = False
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        nid = node.id
        if nid.startswith("_") or nid in {"self", "cls", "super"}:
            self.valid = False
            return node
        if nid in self.bound_names or nid in _SAFE_BUILTINS_SET:
            return node
        if nid in _ALLOWED_MODULES:
            self.required_imports.add(nid)
            return node
        if nid in self.file_import_map:
            mod, qual = self.file_import_map[nid]
            self.required_imports.add(mod)
            parts = qual.split(".")
            return ast.Attribute(
                value=ast.Name(id=parts[0], ctx=ast.Load()),
                attr=parts[1],
                ctx=ast.Load(),
            )
        if nid in _STDLIB_SYMBOL_TO_QUALIFIED and nid[0].isupper():
            mod, qual = _STDLIB_SYMBOL_TO_QUALIFIED[nid]
            self.required_imports.add(mod)
            parts = qual.split(".")
            return ast.Attribute(
                value=ast.Name(id=parts[0], ctx=ast.Load()),
                attr=parts[1],
                ctx=ast.Load(),
            )
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.valid = False
            return node
        # Reject ALL-CAPS module constants unless mapped
        if nid.isupper() and len(nid) >= 2:
            self.valid = False
            return node
        if nid not in self.param_map:
            if len(self.param_map) >= 3:
                self.valid = False
                return node
            self.param_map[nid] = f"_s28_a{len(self.param_map)}"
            self.param_cues.extend(_split_identifier_cues(nid))
        return ast.Name(id=self.param_map[nid], ctx=ast.Load())


def _generalize_expr_to_hole_skeleton(code: str) -> tuple[str, tuple[str, ...]] | None:
    """Anti-unify literal constants or comparison operators into typed E-Stitch holes (`_s28_h0`, `_s28_h1`)."""
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        return None

    holes: list[str] = []

    class _HoleLifter(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if len(holes) >= 2:
                return node
            if type(node.value) is int and -100 <= node.value <= 1000 and node.value not in (0, 1):
                h_idx = len(holes)
                holes.append("const_int")
                return ast.Name(id=f"_s28_h{h_idx}", ctx=ast.Load())
            if isinstance(node.value, str) and 1 <= len(node.value) <= 12:
                h_idx = len(holes)
                holes.append("const_str")
                return ast.Name(id=f"_s28_h{h_idx}", ctx=ast.Load())
            return node

    lifted = _HoleLifter().visit(copy.deepcopy(tree))
    if not holes:
        return None
    ast.fix_missing_locations(lifted)
    try:
        tpl = ast.unparse(lifted.body)
    except Exception:
        return None
    return (tpl, tuple(holes))


def _discover_stdlib_files(max_files: int | None = None) -> list[tuple[str, Path]]:
    """Deterministically discover pure-Python permissive PSF-licensed modules under `sys.base_prefix/Lib`."""
    lib_dir = Path(sys.base_prefix) / "Lib"
    if not lib_dir.is_dir():
        return []
    ordered: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    for m_raw in _PRIORITY_STDLIB_MODULES:
        m = m_raw.strip()
        p_file = lib_dir / f"{m}.py"
        p_dir = lib_dir / m
        if p_file.is_file() and p_file not in seen:
            seen.add(p_file)
            ordered.append((m, p_file))
        elif p_dir.is_dir():
            for sub in sorted(p_dir.rglob("*.py")):
                if any(part in _SKIP_STDLIB_DIRS for part in sub.parts):
                    continue
                if sub not in seen:
                    seen.add(sub)
                    ordered.append((f"{m}.{sub.stem}", sub))

    # Add remaining top-level stdlib `.py` modules in sorted order
    for top_py in sorted(lib_dir.glob("*.py")):
        if top_py.name.startswith("_") or top_py in seen:
            continue
        seen.add(top_py)
        ordered.append((top_py.stem, top_py))

    for pkg_name in ("urllib", "xml", "importlib", "zoneinfo", "tomllib", "email", "logging", "unittest"):
        p_dir = lib_dir / pkg_name
        if p_dir.is_dir():
            for sub in sorted(p_dir.rglob("*.py")):
                if any(part in _SKIP_STDLIB_DIRS for part in sub.parts):
                    continue
                if sub not in seen:
                    seen.add(sub)
                    ordered.append((f"{pkg_name}.{sub.stem}", sub))

    if max_files is not None:
        return ordered[:max_files]
    return ordered


_MICRO_PROBE_INPUTS_1: tuple[tuple[str, Any], ...] = (
    ("int", 6),
    ("float", 2.5),
    ("str", "Abc 12"),
    ("list_int", [3, 1, 2, 3]),
    ("list_str", ["ab", "cd", "a"]),
    ("list_list", [[1, 2], [3, 4]]),
    ("dict", {"a": 2, "b": 1}),
    ("set", {1, 2, 3}),
)


class PermissiveCodeCrystal:
    """In-RAM `32-byte` Galois-indexed Code Macro Crystal mined from Python stdlib + MBPP Train (`511..974`)."""

    CACHE_VERSION = "s28-code-crystal-v1"

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        target_min_entries: int = 12000,
        max_entries: int = 32768,
    ) -> None:
        self.cache_dir = cache_dir
        self.target_min_entries = int(target_min_entries)
        self.max_entries = int(max_entries)

        self.entries: list[CodeCrystalEntry] = []
        self._galois_words: list[tuple[int, int, int, int]] = []
        self._by_arity: dict[int, list[int]] = defaultdict(list)
        self._by_kind: dict[str, list[int]] = defaultdict(list)
        self._token_to_ids: dict[str, list[int]] = defaultdict(list)
        self._token_idf: dict[str, float] = {}
        self._compiled_fn_cache: dict[str, Callable[..., Any] | None] = {}
        self.stitch_learner = StitchHoleLearner(max_mined_abstractions=160, min_support=2)
        self.stats: dict[str, Any] = {}
        self._frozen = False

    def freeze(self) -> None:
        self._frozen = True

    def build_or_load(
        self,
        train_examples: Sequence[TrainCodeExample],
        *,
        max_stdlib_files: int | None = None,
        allow_disk_cache: bool = True,
    ) -> dict[str, Any]:
        """Mine or load the Permissive Stdlib + MBPP-Train Code Crystal."""
        if self._frozen:
            raise RuntimeError("PermissiveCodeCrystal is frozen")

        t0 = time.perf_counter()
        train_hash = hashlib.sha256(
            "\n".join(f"{ex.task_id}:{len(ex.code)}" for ex in train_examples).encode("utf-8")
        ).hexdigest()[:16]
        stdlib_files = _discover_stdlib_files(max_files=max_stdlib_files)
        cache_tag = f"{self.CACHE_VERSION}_{train_hash}_sf{len(stdlib_files)}_mx{self.max_entries}"

        # Always fit S18/S23 StitchHoleLearner on `train_examples` (`511..974` only)
        stitch_stats = self.stitch_learner.fit(train_examples)

        if allow_disk_cache and self.cache_dir is not None:
            meta_path = self.cache_dir / f"{cache_tag}.json"
            bin_path = self.cache_dir / f"{cache_tag}_galois32b.bin"
            if meta_path.is_file() and bin_path.is_file():
                if self._load_from_cache(meta_path, bin_path, stitch_stats, time.perf_counter() - t0):
                    return self.stats

        mined_entries = self._mine_all_sources(train_examples, stdlib_files)
        self._index_entries(mined_entries)

        elapsed = round(time.perf_counter() - t0, 3)
        kind_counts = Counter(e.kind for e in self.entries)
        prov_counts = Counter(e.source_provenance.split(":")[0] for e in self.entries)
        total_mdl_gain = sum(max(0, e.mdl_gain_bits) for e in self.entries)

        self.stats = {
            "cache_version": self.CACHE_VERSION,
            "loaded_from_disk_cache": False,
            "stdlib_modules_scanned": len(stdlib_files),
            "mbpp_train_programs_scanned": len(train_examples),
            "total_entries": len(self.entries),
            "kind_breakdown": dict(kind_counts),
            "provenance_breakdown": dict(prov_counts),
            "galois_header_bytes": len(self.entries) * 32,
            "total_mdl_gain_bits": total_mdl_gain + int(stitch_stats.get("total_mdl_gain_bits", 0)),
            "stitch_learner_stats": stitch_stats,
            "build_elapsed_s": elapsed,
        }

        if allow_disk_cache and self.cache_dir is not None:
            self._save_to_cache(
                self.cache_dir / f"{cache_tag}.json",
                self.cache_dir / f"{cache_tag}_galois32b.bin",
            )
        return self.stats

    def _mine_all_sources(
        self,
        train_examples: Sequence[TrainCodeExample],
        stdlib_files: Sequence[tuple[str, Path]],
    ) -> list[CodeCrystalEntry]:
        entries: list[CodeCrystalEntry] = []
        seen_templates: dict[tuple[int, str], int] = {}  # (arity, code_template) -> index in entries
        support_counter: Counter[tuple[int, str]] = Counter()
        hole_skeleton_groups: dict[tuple[int, str, tuple[str, ...], tuple[str, ...]], list[tuple[str, tuple[str, ...]]]] = defaultdict(list)

        def _register_entry(
            *,
            kind: str,
            provenance: str,
            arity: int,
            arg_types: tuple[str, ...],
            ret_type: str,
            code_template: str,
            holes: tuple[str, ...],
            imports: tuple[str, ...],
            cues: Sequence[str],
            ast_size: int,
            galois_out: GaloisDescriptor32B,
            mdl_gain_bits: int = 0,
        ) -> None:
            key = (arity, code_template)
            support_counter[key] += 1
            if key in seen_templates or len(entries) >= self.max_entries:
                return
            seen_templates[key] = len(entries)
            clean_cues = tuple(dict.fromkeys(w for w in cues if 2 <= len(w) <= 24))[:16]
            entries.append(
                CodeCrystalEntry(
                    entry_id=f"cc28_{len(entries):05d}",
                    kind=kind,
                    source_provenance=provenance,
                    arity=arity,
                    arg_types=arg_types,
                    ret_type=ret_type,
                    code_template=code_template,
                    holes=holes,
                    imports=imports,
                    cue_tokens=clean_cues,
                    ast_size=ast_size,
                    support_count=1,
                    mdl_gain_bits=mdl_gain_bits,
                    galois_out=galois_out,
                )
            )

        # ------------------------------------------------------------------
        # Pass A: Mine MBPP Train (`511..974` ONLY) functions, subtrees & holes
        # ------------------------------------------------------------------
        for ex in train_examples:
            cp = canonicalize_train_program(ex)
            if cp is not None:
                code_s28 = cp.canonical_code.replace("_s18_fn", "_s28_fn")
                for i in range(cp.arity):
                    code_s28 = code_s28.replace(f"_s18_a{i}", f"_s28_a{i}")
                g_out = (
                    GaloisDescriptor32B.alpha_values(
                        [io.expected for io in ex.sample_io],
                        [io.args[0] for io in ex.sample_io if io.args] if ex.sample_io else None,
                    )
                    if ex.sample_io
                    else GaloisDescriptor32B.top(type_tag_to_mask(cp.ret_type))
                )
                _register_entry(
                    kind="train_skill",
                    provenance=f"mbpp_train:{ex.task_id.split(':')[-1]}",
                    arity=cp.arity,
                    arg_types=cp.arg_types,
                    ret_type=cp.ret_type,
                    code_template=code_s28,
                    holes=(),
                    imports=cp.imports,
                    cues=list(cp.cue_tokens) + _split_identifier_cues(ex.entry_point),
                    ast_size=cp.ast_size,
                    galois_out=g_out,
                )

            # Also mine expression & comprehension subtrees inside MBPP train programs
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    t_ast = ast.parse(ex.code)
            except SyntaxError:
                continue
            p_cues = list(prompt_tokens(ex.prompt_text))[:10] + _split_identifier_cues(ex.entry_point)
            self._mine_ast_module_expressions(
                t_ast,
                provenance=f"mbpp_train:{ex.task_id.split(':')[-1]}",
                module_cues=p_cues,
                register_fn=_register_entry,
                hole_groups=hole_skeleton_groups,
            )

        # Register learned StitchHoleLearner abstractions into Code Crystal
        for ab in list(self.stitch_learner.learned_abstractions) + list(self.stitch_learner.canonical_families):
            tpl_s28 = ab.template_code.replace("_s18_fn", "_s28_fn")
            for i in range(ab.arity):
                tpl_s28 = tpl_s28.replace(f"_s18_a{i}", f"_s28_a{i}")
            for h_idx, h in enumerate(ab.holes):
                tpl_s28 = tpl_s28.replace(h.hole_name, f"_s28_h{h_idx}")
            _register_entry(
                kind="hole_macro",
                provenance=f"stitch:{ab.origin}",
                arity=ab.arity,
                arg_types=ab.arg_types,
                ret_type=ab.ret_type,
                code_template=tpl_s28,
                holes=tuple(h.hole_kind for h in ab.holes),
                imports=(),
                cues=ab.cue_tokens,
                ast_size=ab.ast_size,
                galois_out=GaloisDescriptor32B.top(type_tag_to_mask(ab.ret_type)),
                mdl_gain_bits=max(0, ab.mdl_gain_bits),
            )

        # ------------------------------------------------------------------
        # Pass B: Mine Permissive Python Standard Library (`sys.base_prefix/Lib`)
        # ------------------------------------------------------------------
        for mod_name, py_path in stdlib_files:
            if len(entries) >= self.max_entries - 512:
                break
            try:
                src = py_path.read_text(encoding="utf-8", errors="ignore")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    mod_tree = ast.parse(src)
            except Exception:
                continue
            mod_cues = _split_identifier_cues(mod_name.replace(".", "_"))
            self._mine_ast_module_expressions(
                mod_tree,
                provenance=f"stdlib:{mod_name}",
                module_cues=mod_cues,
                register_fn=_register_entry,
                hole_groups=hole_skeleton_groups,
                mine_pure_helpers=True,
            )

        # ------------------------------------------------------------------
        # Pass C: E-Stitch Anti-Unification Hole Macro Synthesis across Corpus
        # ------------------------------------------------------------------
        for (arity, tpl, h_kinds, imps), instances in hole_skeleton_groups.items():
            if len(entries) >= self.max_entries:
                break
            distinct_exprs = {inst[0] for inst in instances}
            if len(distinct_exprs) < 2:
                continue
            ast_sz = max(4, len(tpl) // 5)
            mdl_gain = (len(distinct_exprs) - 1) * max(4, ast_sz * 3) - len(h_kinds) * 6
            if mdl_gain <= 0:
                continue
            merged_cues: list[str] = []
            for _, c_list in instances[:6]:
                merged_cues.extend(c_list)
            try:
                t_node = ast.parse(tpl, mode="eval").body
                r_tag, g_out = _infer_static_expr_galois(t_node, tpl)
            except Exception:
                r_tag, g_out = "any", GaloisDescriptor32B.top()
            _register_entry(
                kind="hole_macro",
                provenance="estitch_corpus",
                arity=arity,
                arg_types=tuple("any" for _ in range(arity)),
                ret_type=r_tag,
                code_template=tpl,
                holes=h_kinds,
                imports=imps,
                cues=merged_cues,
                ast_size=ast_sz,
                galois_out=g_out,
                mdl_gain_bits=mdl_gain,
            )

        # Update final support counts & optional empirical 1-arg Galois refinement on top expressions
        refined: list[CodeCrystalEntry] = []
        empirically_probed = 0
        for ent in entries:
            sup = support_counter.get((ent.arity, ent.code_template), 1)
            g_cur = ent.galois_out
            r_cur = ent.ret_type
            a_types = ent.arg_types
            if (
                empirically_probed < 800
                and ent.kind in {"comprehension", "expr"}
                and ent.arity == 1
                and not ent.holes
                and ent.source_provenance.startswith("mbpp_train:")
            ):
                empirically_probed += 1
                inferred = self._empirical_probe_1arg_expr(ent.code_template, ent.imports)
                if inferred is not None:
                    a_types, r_cur, g_cur = inferred
            refined.append(
                CodeCrystalEntry(
                    entry_id=ent.entry_id,
                    kind=ent.kind,
                    source_provenance=ent.source_provenance,
                    arity=ent.arity,
                    arg_types=a_types,
                    ret_type=r_cur,
                    code_template=ent.code_template,
                    holes=ent.holes,
                    imports=ent.imports,
                    cue_tokens=ent.cue_tokens,
                    ast_size=ent.ast_size,
                    support_count=sup,
                    mdl_gain_bits=ent.mdl_gain_bits,
                    galois_out=g_cur,
                )
            )
        return refined

    def _mine_ast_module_expressions(
        self,
        mod_tree: ast.Module,
        *,
        provenance: str,
        module_cues: Sequence[str],
        register_fn: Callable[..., None],
        hole_groups: dict[tuple[int, str, tuple[str, ...], tuple[str, ...]], list[tuple[str, tuple[str, ...]]]],
        mine_pure_helpers: bool = False,
    ) -> None:
        # Build per-file allowlisted symbol import map
        file_imp_map: dict[str, tuple[str, str]] = {}
        for stmt in mod_tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                root_m = stmt.module.split(".")[0]
                if root_m in _ALLOWED_MODULES:
                    for al in stmt.names:
                        local_nm = al.asname or al.name
                        if not al.name.startswith("_"):
                            file_imp_map[local_nm] = (root_m, f"{root_m}.{al.name}")

        for node in mod_tree.body:
            if isinstance(node, ast.FunctionDef):
                self._scan_function_node(
                    node,
                    file_imp_map=file_imp_map,
                    provenance=provenance,
                    base_cues=list(module_cues),
                    register_fn=register_fn,
                    hole_groups=hole_groups,
                    mine_pure_helpers=mine_pure_helpers,
                )
            elif isinstance(node, ast.ClassDef):
                cls_cues = list(module_cues) + _split_identifier_cues(node.name)
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        self._scan_function_node(
                            item,
                            file_imp_map=file_imp_map,
                            provenance=provenance,
                            base_cues=cls_cues,
                            register_fn=register_fn,
                            hole_groups=hole_groups,
                            mine_pure_helpers=False,
                        )

    def _scan_function_node(
        self,
        fn_node: ast.FunctionDef,
        *,
        file_imp_map: Mapping[str, tuple[str, str]],
        provenance: str,
        base_cues: Sequence[str],
        register_fn: Callable[..., None],
        hole_groups: dict[tuple[int, str, tuple[str, ...], tuple[str, ...]], list[tuple[str, tuple[str, ...]]]],
        mine_pure_helpers: bool,
    ) -> None:
        fn_cues = list(base_cues) + _split_identifier_cues(fn_node.name)
        doc = ast.get_docstring(fn_node)
        if doc:
            fn_cues.extend(list(prompt_tokens(doc[:240]))[:8])

        # Optionally extract pure standalone stdlib helper functions (1..3 args, <= 25 AST stmts)
        if (
            mine_pure_helpers
            and not fn_node.name.startswith("_")
            and not fn_node.args.vararg
            and not fn_node.args.kwarg
            and not fn_node.args.kwonlyargs
            and not fn_node.decorator_list
            and 1 <= len(fn_node.args.args) <= 3
        ):
            params = [a.arg for a in fn_node.args.args]
            if params[0] not in {"self", "cls"} and len(fn_node.body) <= 18:
                helper_res = self._try_extract_pure_helper(fn_node, params, file_imp_map)
                if helper_res is not None:
                    h_code, h_imps, h_sz = helper_res
                    register_fn(
                        kind="helper_fn",
                        provenance=provenance,
                        arity=len(params),
                        arg_types=tuple("any" for _ in params),
                        ret_type="any",
                        code_template=h_code,
                        holes=(),
                        imports=h_imps,
                        cues=fn_cues,
                        ast_size=h_sz,
                        galois_out=GaloisDescriptor32B.top(),
                    )

        # Extract typed expression & comprehension subtrees inside the function body
        for sub in ast.walk(fn_node):
            is_comp = isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp))
            is_rich_expr = isinstance(sub, (ast.Call, ast.BinOp, ast.IfExp, ast.Compare, ast.Subscript, ast.BoolOp))
            if not (is_comp or is_rich_expr):
                continue
            sz = sum(1 for _ in ast.walk(sub))
            if sz < 3 or sz > 42:
                continue
            norm = _ExprDeBruijnNormalizer(file_imp_map).normalize(sub)
            if norm is None:
                continue
            expr_code, arity, imps, p_cues = norm
            r_tag, g_out = _infer_static_expr_galois(sub, expr_code)
            cues_all = list(fn_cues) + list(p_cues)
            kind = "comprehension" if is_comp else "expr"
            register_fn(
                kind=kind,
                provenance=provenance,
                arity=arity,
                arg_types=tuple("any" for _ in range(arity)),
                ret_type=r_tag,
                code_template=expr_code,
                holes=(),
                imports=imps,
                cues=cues_all,
                ast_size=sz,
                galois_out=g_out,
            )
            hole_gen = _generalize_expr_to_hole_skeleton(expr_code)
            if hole_gen is not None:
                h_tpl, h_kinds = hole_gen
                hole_groups[(arity, h_tpl, h_kinds, imps)].append((expr_code, tuple(cues_all[:8])))

    def _try_extract_pure_helper(
        self,
        fn_node: ast.FunctionDef,
        params: Sequence[str],
        file_imp_map: Mapping[str, tuple[str, str]],
    ) -> tuple[str, tuple[str, ...], int] | None:
        sz = sum(1 for _ in ast.walk(fn_node))
        if sz < 8 or sz > 140:
            return None
        cloned = copy.deepcopy(fn_node)
        # Strip docstring if present
        if (
            cloned.body
            and isinstance(cloned.body[0], ast.Expr)
            and isinstance(cloned.body[0].value, ast.Constant)
            and isinstance(cloned.body[0].value.value, str)
        ):
            cloned.body = cloned.body[1:]
        if not cloned.body:
            return None

        arg_map = {p: f"_s28_a{i}" for i, p in enumerate(params)}
        local_stores: set[str] = set()
        for sub in ast.walk(cloned):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_stores.add(sub.id)
            elif isinstance(sub, (ast.Global, ast.Nonlocal, ast.Raise, ast.Try, ast.With, ast.AsyncFunctionDef, ast.ClassDef, ast.Yield, ast.YieldFrom)):
                return None
        bound = _collect_bound_names_in_expr(cloned) | local_stores | set(params)
        req_imps: set[str] = set()
        valid = True

        class _FnQual(ast.NodeTransformer):
            def visit_FunctionDef(self, n: ast.FunctionDef) -> ast.AST:
                if n is cloned:
                    n.name = "_s28_fn"
                    for a in n.args.args:
                        a.arg = arg_map.get(a.arg, a.arg)
                else:
                    bound.add(n.name)
                self.generic_visit(n)
                return n

            def visit_Attribute(self, n: ast.Attribute) -> ast.AST:
                nonlocal valid
                if n.attr.startswith("_"):
                    valid = False
                    return n
                if isinstance(n.value, ast.Name) and n.value.id in _ALLOWED_MODULES:
                    req_imps.add(n.value.id)
                    return n
                n.value = self.visit(n.value)
                return n

            def visit_Name(self, n: ast.Name) -> ast.AST:
                nonlocal valid
                if n.id == fn_node.name:
                    return ast.Name(id="_s28_fn", ctx=n.ctx)
                if n.id in arg_map:
                    return ast.Name(id=arg_map[n.id], ctx=n.ctx)
                if n.id.startswith("_"):
                    valid = False
                    return n
                if n.id in bound or n.id in _SAFE_BUILTINS_SET:
                    return n
                if n.id in _ALLOWED_MODULES:
                    req_imps.add(n.id)
                    return n
                if n.id in file_imp_map and isinstance(n.ctx, ast.Load):
                    mod, qual = file_imp_map[n.id]
                    req_imps.add(mod)
                    p0, p1 = qual.split(".")
                    return ast.Attribute(value=ast.Name(id=p0, ctx=ast.Load()), attr=p1, ctx=ast.Load())
                valid = False
                return n

        rewritten = _FnQual().visit(cloned)
        if not valid:
            return None
        imp_stmts: list[ast.stmt] = [ast.Import(names=[ast.alias(name=m, asname=None)]) for m in sorted(req_imps)]
        mod = ast.Module(body=imp_stmts + [rewritten], type_ignores=[])
        ast.fix_missing_locations(mod)
        try:
            full_code = ast.unparse(mod)
        except Exception:
            return None
        ok, _ = ZeroTrustSandboxJudge.is_ast_safe(full_code)
        if not ok:
            return None
        return (full_code, tuple(sorted(req_imps)), sz)

    def _empirical_probe_1arg_expr(
        self,
        expr_code: str,
        imports: Sequence[str],
    ) -> tuple[tuple[str, ...], str, GaloisDescriptor32B] | None:
        imp_block = "".join(f"import {m}\n" for m in imports)
        fn_src = f"{imp_block}def _s28_p(_s28_a0):\n    return {expr_code}\n"
        fn = safe_exec_function(fn_src, "_s28_p", max_steps=400, max_range_len=400)
        if fn is None:
            return None
        accepted_in_tags: list[str] = []
        outs: list[Any] = []
        ins: list[Any] = []
        for in_tag, sample_v in _MICRO_PROBE_INPUTS_1:
            try:
                res = fn(copy.deepcopy(sample_v))
            except Exception:
                continue
            if res is not None or "None" in expr_code:
                accepted_in_tags.append(in_tag)
                outs.append(res)
                ins.append(sample_v)
        if not outs:
            return None
        g = GaloisDescriptor32B.alpha_values(outs, ins)
        in_type = accepted_in_tags[0] if len(accepted_in_tags) == 1 else "any"
        from research.synthesis_v2_s18.contracts import infer_value_type as _ivt

        out_tags = {_ivt(o) for o in outs}
        r_tag = next(iter(out_tags)) if len(out_tags) == 1 else "any"
        return ((in_type,), r_tag, g)

    def _index_entries(self, entries: list[CodeCrystalEntry]) -> None:
        self.entries = entries
        self._galois_words = [e.galois_out.to_words4() for e in entries]
        self._by_arity.clear()
        self._by_kind.clear()
        self._token_to_ids.clear()

        df: Counter[str] = Counter()
        for idx, e in enumerate(entries):
            self._by_arity[e.arity].append(idx)
            self._by_kind[e.kind].append(idx)
            for tok in set(e.cue_tokens):
                self._token_to_ids[tok].append(idx)
                df[tok] += 1

        n_docs = max(1, len(entries))
        self._token_idf = {
            tok: math.log(1.0 + n_docs / (1.0 + cnt)) for tok, cnt in df.items()
        }

    def query_compatible(
        self,
        spec: CompiledTaskSpec,
        *,
        arity: int | None = None,
        kinds: frozenset[str] | None = None,
        top_k: int = 96,
    ) -> list[CodeCrystalEntry]:
        """Sub-millisecond 32-byte Galois meet + inverted-IDF token scan over all mined macros."""
        q_arity = spec.arity if arity is None else arity
        target_g = spec.target_galois
        t_mask_req = target_g.type_mask

        # Fast candidate gather via inverted cue-token posting lists + priority kinds (`train_skill`, `hole_macro`, `comprehension`)
        cand_scores: dict[int, float] = {}
        for tok in spec.lemmas:
            idf = self._token_idf.get(tok, 0.0)
            if idf < 1.1:
                continue
            for idx in self._token_to_ids.get(tok, ()):
                e = self.entries[idx]
                if e.arity == q_arity and (kinds is None or e.kind in kinds):
                    cand_scores[idx] = cand_scores.get(idx, 0.0) + idf

        # Ensure all MBPP train skills, E-Stitch hole macros, and comprehensions of matching arity are Galois-checked
        for prio_kind, base_bonus in (("train_skill", 0.45), ("hole_macro", 0.35), ("comprehension", 0.25), ("helper_fn", 0.15)):
            if kinds is not None and prio_kind not in kinds:
                continue
            for idx in self._by_kind.get(prio_kind, ()):
                if self.entries[idx].arity == q_arity and idx not in cand_scores:
                    cand_scores[idx] = base_bonus

        scored: list[tuple[float, int]] = []
        for idx, lex_score in cand_scores.items():
            ent = self.entries[idx]
            # 32-byte Galois type & interval compatibility filter (`alpha_entry sqcap target_g != bottom`)
            w0 = self._galois_words[idx][0]
            ent_tmask = w0 & 0xFFFFFFFF
            if (ent_tmask & t_mask_req) == 0:
                continue
            if ent.arg_types and len(ent.arg_types) == len(spec.arg_types) and q_arity == spec.arity:
                if any(
                    ea != "any" and sa != "any" and not types_compatible(ea, sa)
                    for ea, sa in zip(ent.arg_types, spec.arg_types)
                ):
                    continue
            kind_prior = (
                0.55 if ent.kind == "train_skill"
                else 0.45 if ent.kind == "hole_macro"
                else 0.35 if ent.kind == "comprehension"
                else 0.20
            )
            mdl_bonus = min(0.35, 0.03 * math.log1p(max(0, ent.mdl_gain_bits) + ent.support_count))
            size_pen = 0.004 * ent.ast_size
            scored.append((lex_score + kind_prior + mdl_bonus - size_pen, idx))

        scored.sort(key=lambda pair: (-pair[0], self.entries[pair[1]].ast_size, pair[1]))
        return [self.entries[idx] for _, idx in scored[:top_k]]

    def compile_entry_callable(
        self,
        entry: CodeCrystalEntry,
        *,
        hole_bindings: Mapping[str, str] | None = None,
        setup_code: str = "",
    ) -> tuple[str, Callable[..., Any] | None]:
        """Instantiate an expression/comprehension/function entry to `_s28_fn` and compile safely."""
        tpl = entry.code_template
        if hole_bindings:
            for h_name, h_val in hole_bindings.items():
                tpl = re.sub(rf"\b{re.escape(h_name)}\b", lambda _m, _v=h_val: _v, tpl)
        if entry.kind in {"train_skill", "helper_fn"} or "def _s28_fn(" in tpl:
            full_code = tpl
        else:
            args_sig = ", ".join(f"_s28_a{i}" for i in range(entry.arity))
            imp_prefix = "".join(f"import {m}\n" for m in entry.imports)
            full_code = f"{imp_prefix}def _s28_fn({args_sig}):\n    return {tpl}\n"

        cache_key = f"{setup_code}::{full_code}"
        if not setup_code and cache_key in self._compiled_fn_cache:
            return (full_code, self._compiled_fn_cache[cache_key])
        fn = safe_exec_function(full_code, "_s28_fn", setup_code, max_steps=3000, max_range_len=2500)
        if not setup_code:
            if len(self._compiled_fn_cache) >= 4096:
                self._compiled_fn_cache.clear()
            self._compiled_fn_cache[cache_key] = fn
        return (full_code, fn)

    def mdl_bits(self) -> int:
        sample = [
            {"id": e.entry_id, "k": e.kind, "t": e.code_template}
            for e in self.entries[:2048]
        ]
        return compressed_bits(sample)

    def _save_to_cache(self, meta_path: Path, bin_path: Path) -> None:
        try:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            header_buf = bytearray(len(self.entries) * 32)
            serial_entries = []
            for idx, e in enumerate(self.entries):
                header_buf[idx * 32 : (idx + 1) * 32] = e.galois_out.to_bytes32()
                serial_entries.append(
                    [
                        e.entry_id,
                        e.kind,
                        e.source_provenance,
                        e.arity,
                        list(e.arg_types),
                        e.ret_type,
                        e.code_template,
                        list(e.holes),
                        list(e.imports),
                        list(e.cue_tokens),
                        e.ast_size,
                        e.support_count,
                        e.mdl_gain_bits,
                    ]
                )
            bin_path.write_bytes(bytes(header_buf))
            payload = {
                "stats": self.stats,
                "galois_bin_sha256": hashlib.sha256(header_buf).hexdigest(),
                "entries": serial_entries,
            }
            meta_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass

    def _load_from_cache(
        self,
        meta_path: Path,
        bin_path: Path,
        stitch_stats: Mapping[str, Any],
        elapsed_so_far: float,
    ) -> bool:
        try:
            raw_bin = bin_path.read_bytes()
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if hashlib.sha256(raw_bin).hexdigest() != payload.get("galois_bin_sha256"):
                return False
            rows = payload["entries"]
            if len(raw_bin) != len(rows) * 32:
                return False
            loaded: list[CodeCrystalEntry] = []
            for idx, r in enumerate(rows):
                g = GaloisDescriptor32B.from_bytes32(raw_bin[idx * 32 : (idx + 1) * 32])
                loaded.append(
                    CodeCrystalEntry(
                        entry_id=r[0],
                        kind=r[1],
                        source_provenance=r[2],
                        arity=int(r[3]),
                        arg_types=tuple(r[4]),
                        ret_type=r[5],
                        code_template=r[6],
                        holes=tuple(r[7]),
                        imports=tuple(r[8]),
                        cue_tokens=tuple(r[9]),
                        ast_size=int(r[10]),
                        support_count=int(r[11]),
                        mdl_gain_bits=int(r[12]),
                        galois_out=g,
                    )
                )
            self._index_entries(loaded)
            st = dict(payload["stats"])
            st["loaded_from_disk_cache"] = True
            st["stitch_learner_stats"] = dict(stitch_stats)
            st["build_elapsed_s"] = round(elapsed_so_far, 3)
            self.stats = st
            return True
        except Exception:
            return False


__all__ = ["PermissiveCodeCrystal"]
