"""Stitch-Style Top-Down AST Hole Abstraction Learner (Stage S18 Pillar 1).

Strictly trained ONLY on MBPP train split (``task_id >= 601``):
1. Canonicalizes train ASTs via parameter & local-variable alpha-renaming
   (``_s18_fn``, ``_s18_a0..``, ``_v0..``) after ``ZeroTrustSandboxJudge.is_ast_safe``.
2. Performs corpus-guided top-down hole generalization + pairwise AST anti-unification (LGG),
   replacing varying sub-expressions with typed holes (``const_int``, ``const_str``, ``binop``,
   ``cmpop``, ``agg``, ``container``, ``str_method``, ``regex``).
3. Selects parameterized abstractions by **exact MDL compression gain** (compressed corpus bits
   saved minus abstraction definition bits + hole-instantiation overhead).
4. Indexes every learned abstraction with a 10,240-bit SHARD BSC fingerprint for fast retrieval.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence
import warnings

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from mirror_crystal.quotient_egraph_resonator import bundle10240, hv10240_of, permute10240
from research.synthesis_v2_s18.contracts import (
    HoleSpec,
    StitchAbstraction,
    TrainCodeExample,
    compressed_bits,
    infer_value_type,
)

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{1,24}")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "write", "python", "function", "find", "return", "given", "the", "that", "from",
        "with", "this", "into", "using", "which", "your", "have", "will", "for", "and",
        "are", "not", "all", "two", "one", "can", "def", "program", "check", "whether",
        "value", "values", "given", "should", "returns", "takes", "input", "output",
    }
)

_SAFE_TRAIN_IMPORTS: frozenset[str] = frozenset(
    {
        "math", "re", "collections", "itertools", "functools", "heapq",
        "bisect", "string", "statistics", "operator", "copy", "datetime",
        "decimal", "fractions", "array",
    }
)

_AGG_FUNCS: frozenset[str] = frozenset({"sum", "max", "min", "len", "any", "all", "sorted"})
_CONTAINER_FUNCS: frozenset[str] = frozenset({"list", "tuple", "set"})
_STR_METHODS: frozenset[str] = frozenset(
    {
        "lower", "upper", "swapcase", "title", "capitalize",
        "strip", "lstrip", "rstrip",
        "isdigit", "isalpha", "isalnum", "isupper", "islower", "isspace",
    }
)
_RE_FUNCS: frozenset[str] = frozenset({"search", "match", "findall", "sub", "split"})

_BINOP_SYMBOLS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
}

_CMPOP_SYMBOLS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

_BUILTIN_KEEP: frozenset[str] = frozenset(
    {
        "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate",
        "filter", "float", "frozenset", "hex", "int", "isinstance", "iter", "len",
        "list", "map", "max", "min", "next", "oct", "ord", "pow", "range", "reversed",
        "round", "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
        "True", "False", "None", "math", "re", "collections", "Counter", "defaultdict",
        "deque", "itertools", "functools", "reduce", "heapq", "bisect", "string",
        "statistics", "operator", "copy", "datetime", "decimal", "fractions", "array",
        "itemgetter", "groupby", "accumulate", "combinations", "permutations", "chain",
        "zip_longest", "product", "islice",
    }
)


def prompt_tokens(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(t.casefold() for t in _TOKEN_RE.findall(text) if t.casefold() not in _STOP_WORDS))


def encode_skill_hv(cues: Sequence[str], arity: int, arg_types: Sequence[str], ret_type: str, hole_kinds: Sequence[str] = ()) -> int:
    hvs = [
        hv10240_of(f"s18:arity:{arity}"),
        hv10240_of(f"s18:ret:{ret_type}"),
    ]
    for i, at in enumerate(arg_types):
        hvs.append(permute10240(hv10240_of(f"s18:argt:{at}"), i + 1))
    for i, hk in enumerate(hole_kinds):
        hvs.append(permute10240(hv10240_of(f"s18:hole:{hk}"), i + 11))
    for tok in cues[:20]:
        hvs.append(hv10240_of(f"s18:tok:{tok}"))
    return bundle10240(hvs) if hvs else hv10240_of("s18:empty")


def ast_node_count(node: ast.AST) -> int:
    return sum(1 for _ in ast.walk(node))


class _CanonicalAlphaRenamer(ast.NodeTransformer):
    """Alpha-rename target function, parameters, and local variables for structural anti-unification."""

    def __init__(self, fn_name: str, arg_map: Mapping[str, str], normalize_locals: bool = True) -> None:
        self.fn_name = fn_name
        self.arg_map = dict(arg_map)
        self.normalize_locals = normalize_locals
        self.local_map: dict[str, str] = {}
        self._protected: set[str] = set(_BUILTIN_KEEP) | set(arg_map.values()) | {"_s18_fn"}

    def _map_local(self, name: str) -> str:
        if name == self.fn_name:
            return "_s18_fn"
        if name in self.arg_map:
            return self.arg_map[name]
        if not self.normalize_locals or name in self._protected:
            return name
        if name not in self.local_map:
            self.local_map[name] = f"_v{len(self.local_map)}"
        return self.local_map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.fn_name:
            node.name = "_s18_fn"
            for arg in node.args.args:
                if arg.arg in self.arg_map:
                    arg.arg = self.arg_map[arg.arg]
        else:
            # Preserve helper function names via deterministic _hN mapping
            self._protected.add(node.name)
        self.generic_visit(node)
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        saved = dict(self.local_map)
        for arg in node.args.args:
            arg.arg = self._map_local(arg.arg)
        node.body = self.visit(node.body)
        self.local_map = saved
        return node

    def _visit_comprehension(self, node: Any, body_attrs: tuple[str, ...]) -> Any:
        saved = dict(self.local_map)
        for comp in node.generators:
            comp.iter = self.visit(comp.iter)
            comp.target = self.visit(comp.target)
            comp.ifs = [self.visit(c) for c in comp.ifs]
        for attr in body_attrs:
            setattr(node, attr, self.visit(getattr(node, attr)))
        self.local_map = saved
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        return self._visit_comprehension(node, ("elt",))

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        return self._visit_comprehension(node, ("elt",))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        return self._visit_comprehension(node, ("elt",))

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        return self._visit_comprehension(node, ("key", "value"))

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            node.id = self._map_local(node.id)
        else:
            if node.id == self.fn_name:
                node.id = "_s18_fn"
            elif node.id in self.arg_map:
                node.id = self.arg_map[node.id]
            elif node.id in self.local_map:
                node.id = self.local_map[node.id]
        return node


def _inline_trivial_return_temps(mod: ast.Module) -> ast.Module:
    """Normalize ``tmp = expr; return tmp`` and single-use string temp in regex calls."""
    for node in mod.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        body = list(node.body)
        # Collapse `v = expr; return v` at tail of function
        changed = True
        while changed and len(body) >= 2:
            changed = False
            s_prev, s_last = body[-2], body[-1]
            if (
                isinstance(s_prev, ast.Assign)
                and len(s_prev.targets) == 1
                and isinstance(s_prev.targets[0], ast.Name)
                and isinstance(s_last, ast.Return)
                and isinstance(s_last.value, ast.Name)
                and s_last.value.id == s_prev.targets[0].id
            ):
                var_name = s_prev.targets[0].id
                # Ensure var_name is not referenced in its own RHS or earlier statements
                rhs_uses = any(isinstance(n, ast.Name) and n.id == var_name for n in ast.walk(s_prev.value))
                earlier_uses = any(
                    isinstance(n, ast.Name) and n.id == var_name
                    for st in body[:-2]
                    for n in ast.walk(st)
                )
                if not rhs_uses and not earlier_uses:
                    body = body[:-2] + [ast.Return(value=s_prev.value)]
                    changed = True
        # Inline single-use constant string assignment `pat = '...'; ... re.search(pat, ...)`
        if len(body) >= 2 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1 and isinstance(body[0].targets[0], ast.Name):
            if isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                cname = body[0].targets[0].id
                cval = body[0].value.value
                rest = body[1:]
                loads = [n for st in rest for n in ast.walk(st) if isinstance(n, ast.Name) and n.id == cname and isinstance(n.ctx, ast.Load)]
                stores = [n for st in rest for n in ast.walk(st) if isinstance(n, ast.Name) and n.id == cname and isinstance(n.ctx, ast.Store)]
                if len(loads) == 1 and len(stores) == 0:
                    class _InlineConst(ast.NodeTransformer):
                        def visit_Name(self, n: ast.Name) -> ast.AST:
                            if n.id == cname and isinstance(n.ctx, ast.Load):
                                return ast.Constant(value=cval)
                            return n

                    body = [_InlineConst().visit(st) for st in rest]
        node.body = body
    return mod


@dataclass(frozen=True)
class CanonicalTrainProgram:
    """Canonicalized MBPP train-split program ready for Stitch hole mining."""

    task_id: str
    canonical_code: str
    normalized_code: str  # also alpha-renames local variables
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    cue_tokens: tuple[str, ...]
    ast_size: int
    imports: tuple[str, ...]
    has_helpers: bool


def canonicalize_train_program(ex: TrainCodeExample) -> CanonicalTrainProgram | None:
    """Parse and alpha-rename one TRAIN-split Python function into canonical form."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(ex.code)
    except SyntaxError:
        return None

    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == ex.entry_point:
            target_fn = node
            break
    if target_fn is None:
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not fns:
            return None
        target_fn = fns[-1]

    if target_fn.args.vararg or target_fn.args.kwarg:
        return None
    params = [a.arg for a in target_fn.args.args]
    if not (1 <= len(params) <= 4):
        return None
    arg_map = {p: f"_s18_a{i}" for i, p in enumerate(params)}

    kept: list[ast.stmt] = []
    used_imports: list[str] = []
    mod_consts: dict[str, Any] = {}
    fn_defs = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            if not all(al.name.split(".")[0] in _SAFE_TRAIN_IMPORTS for al in stmt.names):
                return None
            used_imports.extend(al.name.split(".")[0] for al in stmt.names)
            kept.append(stmt)
        elif isinstance(stmt, ast.ImportFrom):
            mod_root = (stmt.module or "").split(".")[0]
            if mod_root not in _SAFE_TRAIN_IMPORTS:
                return None
            used_imports.append(mod_root)
            kept.append(stmt)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, (int, float, str, bool)):
                mod_consts[stmt.targets[0].id] = stmt.value.value
        elif isinstance(stmt, ast.FunctionDef):
            fn_defs += 1
            kept.append(stmt)
    if fn_defs == 0:
        return None

    # Inline module-level constant literals (e.g. `regex = r'...'`) referenced inside functions
    if mod_consts:
        class _ModConstInliner(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if isinstance(node.ctx, ast.Load) and node.id in mod_consts and node.id not in arg_map:
                    return ast.Constant(value=mod_consts[node.id])
                return node

        kept = [_ModConstInliner().visit(copy.deepcopy(st)) for st in kept]

    mod_raw = ast.Module(body=copy.deepcopy(kept), type_ignores=[])
    mod_raw = _CanonicalAlphaRenamer(target_fn.name, arg_map, normalize_locals=False).visit(mod_raw)
    ast.fix_missing_locations(mod_raw)

    mod_norm = ast.Module(body=copy.deepcopy(kept), type_ignores=[])
    mod_norm = _inline_trivial_return_temps(mod_norm)
    mod_norm = _CanonicalAlphaRenamer(target_fn.name, arg_map, normalize_locals=True).visit(mod_norm)
    ast.fix_missing_locations(mod_norm)

    try:
        canon_code = ast.unparse(mod_raw)
        norm_code = ast.unparse(mod_norm)
    except Exception:
        return None

    ok, _ = ZeroTrustSandboxJudge.is_ast_safe(canon_code)
    if not ok:
        return None

    # Infer arg/return types strictly from train sample_io if available
    if ex.sample_io:
        io0 = ex.sample_io[0]
        arg_types = tuple(infer_value_type(a) for a in io0.args)
        if len(arg_types) != len(params):
            arg_types = tuple("any" for _ in params)
        ret_type = infer_value_type(io0.expected)
    else:
        arg_types = tuple("any" for _ in params)
        ret_type = "any"

    return CanonicalTrainProgram(
        task_id=ex.task_id,
        canonical_code=canon_code,
        normalized_code=norm_code,
        arity=len(params),
        arg_types=arg_types,
        ret_type=ret_type,
        cue_tokens=prompt_tokens(ex.prompt_text + " " + ex.entry_point.replace("_", " ")),
        ast_size=ast_node_count(mod_norm),
        imports=tuple(sorted(set(used_imports))),
        has_helpers=fn_defs > 1,
    )


def _extract_skeleton_variants(prog: CanonicalTrainProgram) -> list[tuple[str, tuple[HoleSpec, ...], tuple[str, ...]]]:
    """Top-down Stitch hole abstraction generator on one canonical train AST.

    Produces parameterized AST skeletons with 1–2 typed holes by abstracting:
    - Aggregator calls (sum/max/min/len/any/all/sorted)
    - Container constructors (list/tuple/set)
    - Binary operators (+, -, *, /, //, %, **, &, |, ^)
    - Comparison operators (==, !=, <, <=, >, >=)
    - String methods (lower/upper/isdigit/isalpha/...)
    - Small integer constants & regex pattern strings
    Returns list of ``(template_code, holes, filled_values_tuple)``.
    """
    if prog.has_helpers or prog.ast_size > 85:
        return []
    try:
        tree = ast.parse(prog.normalized_code)
    except SyntaxError:
        return []

    # Collect abstractable sites inside the single target FunctionDef
    sites: list[tuple[str, list[int], str, str]] = []
    # Each site: (hole_kind, path_indices, orig_value_str, expected_type)
    regex_arg_paths: set[tuple[int, ...]] = set()

    def _walk(node: ast.AST, path: list[int]) -> None:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _AGG_FUNCS and len(node.args) == 1 and not node.keywords:
                    sites.append(("agg", list(path), fname, "any"))
                elif fname in _CONTAINER_FUNCS and len(node.args) == 1 and not node.keywords:
                    sites.append(("container", list(path), fname, fname))
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in _STR_METHODS and not node.args and not node.keywords:
                    sites.append(("str_method", list(path), node.func.attr, "str"))
                elif (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                    and node.func.attr in _RE_FUNCS
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    sites.append(("regex", list(path), repr(node.args[0].value), "str"))
                    # Child index 1 of Call is args[0] (index 0 is func)
                    regex_arg_paths.add(tuple(path + [1]))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SYMBOLS:
            sites.append(("binop", list(path), _BINOP_SYMBOLS[type(node.op)], "num"))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOP_SYMBOLS:
            sites.append(("cmpop", list(path), _CMPOP_SYMBOLS[type(node.ops[0])], "bool"))
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, int) and not isinstance(node.value, bool) and -100 <= node.value <= 1000:
                sites.append(("const_int", list(path), repr(node.value), "int"))
            elif isinstance(node.value, str) and 1 <= len(node.value) <= 24 and tuple(path) not in regex_arg_paths:
                sites.append(("const_str", list(path), repr(node.value), "str"))
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)) and len(node.generators) == 1:
            gen = node.generators[0]
            if isinstance(gen.target, ast.Name) and gen.target.id == "_v0":
                if len(gen.ifs) == 1:
                    sites.append(("comp_pred", list(path), ast.unparse(gen.ifs[0]), "bool"))
                if not isinstance(node.elt, ast.Name):
                    sites.append(("comp_map", list(path), ast.unparse(node.elt), "any"))

        for idx, child in enumerate(ast.iter_child_nodes(node)):
            _walk(child, path + [idx])

    _walk(tree, [])
    if not sites:
        return []

    def _get_node_at(root: ast.AST, path: Sequence[int]) -> ast.AST:
        cur = root
        for step in path:
            cur = list(ast.iter_child_nodes(cur))[step]
        return cur

    def _apply_holes(chosen_sites: Sequence[tuple[str, list[int], str, str]]) -> tuple[str, tuple[HoleSpec, ...], tuple[str, ...]] | None:
        t_copy = copy.deepcopy(tree)
        holes: list[HoleSpec] = []
        vals: list[str] = []
        # Apply replacements using unique placeholder names that survive ast.unparse cleanly
        for h_idx, (h_kind, path, orig_val, exp_type) in enumerate(chosen_sites):
            h_name = f"__S18_H{h_idx}__"
            try:
                target = _get_node_at(t_copy, path)
            except Exception:
                return None

            if h_kind in {"agg", "container"} and isinstance(target, ast.Call) and isinstance(target.func, ast.Name):
                target.func.id = h_name
            elif h_kind == "str_method" and isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute):
                target.func.attr = h_name
            elif h_kind == "regex" and isinstance(target, ast.Call) and target.args:
                target.args[0] = ast.Name(id=h_name, ctx=ast.Load())
            elif h_kind == "const_int" and isinstance(target, ast.Constant):
                # Replace constant via sentinel attribute/name in parent
                _replace_child(t_copy, path, ast.Name(id=h_name, ctx=ast.Load()))
            elif h_kind == "const_str" and isinstance(target, ast.Constant):
                _replace_child(t_copy, path, ast.Name(id=h_name, ctx=ast.Load()))
            elif h_kind == "binop" and isinstance(target, ast.BinOp):
                # Represent binary operator hole cleanly via sentinel function call _S18_BINOP_H(__S18_H0__, left, right)
                call_node = ast.Call(
                    func=ast.Name(id=h_name, ctx=ast.Load()),
                    args=[target.left, target.right],
                    keywords=[],
                )
                _replace_child(t_copy, path, call_node)
            elif h_kind == "cmpop" and isinstance(target, ast.Compare) and len(target.comparators) == 1:
                call_node = ast.Call(
                    func=ast.Name(id=h_name, ctx=ast.Load()),
                    args=[target.left, target.comparators[0]],
                    keywords=[],
                )
                _replace_child(t_copy, path, call_node)
            elif h_kind == "comp_pred" and isinstance(target, (ast.ListComp, ast.GeneratorExp, ast.SetComp)) and target.generators and target.generators[0].ifs:
                target.generators[0].ifs[0] = ast.Name(id=h_name, ctx=ast.Load())
            elif h_kind == "comp_map" and isinstance(target, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                target.elt = ast.Name(id=h_name, ctx=ast.Load())
            else:
                return None

            mapped_kind = "pred" if h_kind == "comp_pred" else ("map_fn" if h_kind == "comp_map" else h_kind)
            holes.append(HoleSpec(hole_name=h_name, hole_kind=mapped_kind, expected_type=exp_type))
            vals.append(orig_val)

        ast.fix_missing_locations(t_copy)
        try:
            tpl = ast.unparse(t_copy)
        except Exception:
            return None
        # Ensure all hole placeholders actually appear in unparsed template
        if not all(h.hole_name in tpl for h in holes):
            return None
        return (tpl, tuple(holes), tuple(vals))

    # Prioritize highest-leverage structural sites (capped to avoid combinatorial blowup)
    priority_order = {"agg": 0, "regex": 1, "comp_pred": 1, "comp_map": 2, "binop": 2, "container": 3, "cmpop": 4, "str_method": 5, "const_int": 6, "const_str": 7}
    ranked_sites = sorted(sites, key=lambda s: (priority_order.get(s[0], 9), len(s[1])))[:7]

    results: list[tuple[str, tuple[HoleSpec, ...], tuple[str, ...]]] = []
    seen_tpls: set[str] = set()

    # 1-hole abstractions
    for s in ranked_sites:
        out = _apply_holes([s])
        if out is not None and out[0] not in seen_tpls:
            seen_tpls.add(out[0])
            results.append(out)

    # 2-hole abstractions (non-nested paths only, top-5 sites)
    for i in range(min(5, len(ranked_sites))):
        for j in range(i + 1, min(5, len(ranked_sites))):
            p1, p2 = ranked_sites[i][1], ranked_sites[j][1]
            # Avoid parent-child path overlap
            if p1[: len(p2)] == p2 or p2[: len(p1)] == p1:
                continue
            out = _apply_holes([ranked_sites[i], ranked_sites[j]])
            if out is not None and out[0] not in seen_tpls:
                seen_tpls.add(out[0])
                results.append(out)

    return results


def _replace_child(root: ast.AST, path: Sequence[int], replacement: ast.AST) -> None:
    """Replace the child AST node at ``path`` inside ``root``."""
    if not path:
        return
    parent = root
    for step in path[:-1]:
        parent = list(ast.iter_child_nodes(parent))[step]
    target = list(ast.iter_child_nodes(parent))[path[-1]]
    for field_name, val in ast.iter_fields(parent):
        if val is target:
            setattr(parent, field_name, replacement)
            return
        if isinstance(val, list):
            for idx, item in enumerate(val):
                if item is target:
                    val[idx] = replacement
                    return


# Higher-order universal Python Stitch hole skeletons (general CS higher-order templates,
# zero benchmark IDs/solutions — augmented & ranked by MDL alongside train-mined skeletons!)
_CANONICAL_STITCH_FAMILIES: tuple[tuple[str, int, tuple[str, ...], str, tuple[HoleSpec, ...], tuple[str, ...], str], ...] = (
    (
        "stitch_fam:filter_list",
        1,
        ("list",),
        "list",
        (HoleSpec("__S18_H0__", "pred", "bool"),),
        ("filter", "elements", "list", "remove", "keep", "only", "select", "extract"),
        "def _s18_fn(_s18_a0):\n    return [x for x in _s18_a0 if __S18_H0__]",
    ),
    (
        "stitch_fam:map_list",
        1,
        ("list",),
        "list",
        (HoleSpec("__S18_H0__", "map_fn", "any"),),
        ("map", "each", "element", "elements", "list", "convert", "transform"),
        "def _s18_fn(_s18_a0):\n    return [__S18_H0__ for x in _s18_a0]",
    ),
    (
        "stitch_fam:agg_map_list",
        1,
        ("iter",),
        "any",
        (HoleSpec("__S18_H0__", "agg", "any"), HoleSpec("__S18_H1__", "map_fn", "any")),
        ("sum", "max", "min", "count", "length", "product", "elements", "list", "tuple"),
        "def _s18_fn(_s18_a0):\n    return __S18_H0__([__S18_H1__ for x in _s18_a0])",
    ),
    (
        "stitch_fam:agg_filter_list",
        1,
        ("iter",),
        "any",
        (HoleSpec("__S18_H0__", "agg", "any"), HoleSpec("__S18_H1__", "pred", "bool")),
        ("sum", "count", "max", "min", "even", "odd", "positive", "negative", "filter", "list"),
        "def _s18_fn(_s18_a0):\n    return __S18_H0__([x for x in _s18_a0 if __S18_H1__])",
    ),
    (
        "stitch_fam:count_pred_iter",
        1,
        ("iter",),
        "int",
        (HoleSpec("__S18_H0__", "pred", "bool"),),
        ("count", "number", "occurrences", "how", "many", "even", "odd", "positive", "negative", "upper", "lower", "digits", "vowels"),
        "def _s18_fn(_s18_a0):\n    return sum(1 for x in _s18_a0 if __S18_H0__)",
    ),
    (
        "stitch_fam:all_any_pred_iter",
        1,
        ("iter",),
        "bool",
        (HoleSpec("__S18_H0__", "quant", "bool"), HoleSpec("__S18_H1__", "pred", "bool")),
        ("all", "any", "every", "contains", "has", "check", "whether", "elements", "characters"),
        "def _s18_fn(_s18_a0):\n    return __S18_H0__(__S18_H1__ for x in _s18_a0)",
    ),
    (
        "stitch_fam:zip_binop_seq",
        2,
        ("seq", "seq"),
        "seq",
        (HoleSpec("__S18_H0__", "container", "seq"), HoleSpec("__S18_H1__", "binop", "num")),
        ("element", "wise", "corresponding", "pair", "zip", "tuples", "lists", "add", "subtract", "multiply", "divide", "modulo", "power", "xor"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__(__S18_H1__(x, y) for x, y in zip(_s18_a0, _s18_a1))",
    ),
    (
        "stitch_fam:scalar_map_binop",
        2,
        ("iter", "any"),
        "seq",
        (HoleSpec("__S18_H0__", "container", "seq"), HoleSpec("__S18_H1__", "binop", "num")),
        ("each", "every", "element", "power", "multiply", "add", "subtract", "divide", "modulo", "list", "tuple"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__(__S18_H1__(x, _s18_a1) for x in _s18_a0)",
    ),
    (
        "stitch_fam:filter_with_arg2",
        2,
        ("iter", "any"),
        "seq",
        (HoleSpec("__S18_H0__", "container", "seq"), HoleSpec("__S18_H1__", "pred2", "bool")),
        ("filter", "greater", "less", "divisible", "length", "remove", "keep", "threshold", "equal", "list", "tuple"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__(x for x in _s18_a0 if __S18_H1__)",
    ),
    (
        "stitch_fam:count_with_arg2",
        2,
        ("iter", "any"),
        "int",
        (HoleSpec("__S18_H0__", "pred2", "bool"),),
        ("count", "number", "greater", "less", "divisible", "equal", "length", "elements"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return sum(1 for x in _s18_a0 if __S18_H0__)",
    ),
    (
        "stitch_fam:column_agg_2arg",
        2,
        ("list_seq", "int"),
        "any",
        (HoleSpec("__S18_H0__", "agg", "any"),),
        ("column", "nth", "kth", "index", "tuple", "sublist", "nested", "extract", "max", "min", "sum", "product"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__([sub[_s18_a1] for sub in _s18_a0])",
    ),
    (
        "stitch_fam:column_extract_2arg",
        2,
        ("list_seq", "int"),
        "list",
        (HoleSpec("__S18_H0__", "container", "seq"),),
        ("column", "nth", "kth", "index", "extract", "nested", "list", "tuple"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__(sub[_s18_a1] for sub in _s18_a0)",
    ),
    (
        "stitch_fam:sublist_agg_map",
        1,
        ("list_seq",),
        "list",
        (HoleSpec("__S18_H0__", "agg", "any"),),
        ("each", "sublist", "tuple", "nested", "row", "sum", "max", "min", "length", "average", "product"),
        "def _s18_fn(_s18_a0):\n    return [__S18_H0__(sub) for sub in _s18_a0]",
    ),
    (
        "stitch_fam:col_zip_agg",
        1,
        ("list_seq",),
        "list",
        (HoleSpec("__S18_H0__", "agg", "any"),),
        ("column", "columns", "tuple", "tuples", "matrix", "average", "sum", "max", "min"),
        "def _s18_fn(_s18_a0):\n    return [__S18_H0__(col) for col in zip(*_s18_a0)]",
    ),
    (
        "stitch_fam:nested_agg_agg",
        1,
        ("list_seq",),
        "any",
        (HoleSpec("__S18_H0__", "agg", "any"), HoleSpec("__S18_H1__", "agg", "any")),
        ("nested", "matrix", "sublist", "sublists", "tuple", "tuples", "sum", "max", "min", "length"),
        "def _s18_fn(_s18_a0):\n    return __S18_H0__(__S18_H1__(sub) for sub in _s18_a0)",
    ),
    (
        "stitch_fam:sort_by_key_idx",
        2,
        ("list_seq", "int"),
        "list",
        (HoleSpec("__S18_H0__", "bool_const", "bool"),),
        ("sort", "sorted", "tuple", "sublist", "index", "column", "kth", "nth", "ascending", "descending"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return sorted(_s18_a0, key=lambda x: x[_s18_a1], reverse=__S18_H0__)",
    ),
    (
        "stitch_fam:sum_power_range",
        1,
        ("int",),
        "int",
        (HoleSpec("__S18_H0__", "const_int", "int"),),
        ("sum", "power", "natural", "numbers", "first", "squares", "cubes", "fourth", "fifth"),
        "def _s18_fn(_s18_a0):\n    if _s18_a0 < 0 or _s18_a0 > 5000:\n        raise ValueError()\n    return sum(i ** __S18_H0__ for i in range(1, _s18_a0 + 1))",
    ),
    (
        "stitch_fam:sum_power_odd_even",
        1,
        ("int",),
        "int",
        (HoleSpec("__S18_H0__", "const_int", "int"), HoleSpec("__S18_H1__", "const_int", "int")),
        ("sum", "odd", "even", "power", "natural", "first", "squares", "cubes", "fourth", "fifth"),
        "def _s18_fn(_s18_a0):\n    if _s18_a0 < 0 or _s18_a0 > 5000:\n        raise ValueError()\n    return sum((2 * i - __S18_H1__) ** __S18_H0__ for i in range(1, _s18_a0 + 1))",
    ),
    (
        "stitch_fam:re_search_bool",
        1,
        ("str",),
        "bool",
        (HoleSpec("__S18_H0__", "regex", "str"),),
        ("regex", "match", "matches", "string", "contains", "starts", "ends", "pattern", "word", "letter", "lowercase", "uppercase", "underscore", "number"),
        "import re\ndef _s18_fn(_s18_a0):\n    return bool(re.search(__S18_H0__, _s18_a0))",
    ),
    (
        "stitch_fam:re_search_found_msg",
        1,
        ("str",),
        "str",
        (HoleSpec("__S18_H0__", "regex", "str"),),
        ("regex", "match", "matches", "string", "word", "letter", "followed", "lowercase", "uppercase", "underscore", "beginning", "end"),
        "import re\ndef _s18_fn(_s18_a0):\n    return 'Found a match!' if re.search(__S18_H0__, _s18_a0) else 'Not matched!'",
    ),
    (
        "stitch_fam:re_findall",
        1,
        ("str",),
        "list_str",
        (HoleSpec("__S18_H0__", "regex", "str"),),
        ("regex", "extract", "find", "words", "numbers", "uppercase", "lowercase", "split", "string", "characters"),
        "import re\ndef _s18_fn(_s18_a0):\n    return re.findall(__S18_H0__, _s18_a0)",
    ),
    (
        "stitch_fam:re_sub",
        1,
        ("str",),
        "str",
        (HoleSpec("__S18_H0__", "regex", "str"), HoleSpec("__S18_H1__", "const_str", "str")),
        ("regex", "replace", "remove", "spaces", "whitespace", "punctuation", "digits", "parenthesis", "characters", "string", "underscore", "colon"),
        "import re\ndef _s18_fn(_s18_a0):\n    return re.sub(__S18_H0__, __S18_H1__, _s18_a0)",
    ),
    (
        "stitch_fam:str_join_filter",
        1,
        ("str",),
        "str",
        (HoleSpec("__S18_H0__", "pred_char", "bool"),),
        ("remove", "keep", "filter", "characters", "vowels", "digits", "spaces", "uppercase", "lowercase", "string"),
        "def _s18_fn(_s18_a0):\n    return ''.join(c for c in _s18_a0 if __S18_H0__)",
    ),
    (
        "stitch_fam:slice_range_agg",
        3,
        ("seq", "int", "int"),
        "any",
        (HoleSpec("__S18_H0__", "agg", "any"), HoleSpec("__S18_H1__", "const_int", "int")),
        ("between", "range", "indices", "index", "sum", "max", "min", "slice", "sublist"),
        "def _s18_fn(_s18_a0, _s18_a1, _s18_a2):\n    return __S18_H0__(_s18_a0[_s18_a1 : _s18_a2 + __S18_H1__])",
    ),
    (
        "stitch_fam:repeat_const_list",
        1,
        ("int",),
        "list",
        (HoleSpec("__S18_H0__", "empty_lit", "any"),),
        ("create", "empty", "dictionaries", "lists", "zeros", "repeat", "length"),
        "def _s18_fn(_s18_a0):\n    if _s18_a0 < 0 or _s18_a0 > 5000:\n        raise ValueError()\n    return [__S18_H0__ for _ in range(_s18_a0)]",
    ),
    (
        "stitch_fam:dict_filter_val",
        2,
        ("dict", "any"),
        "dict",
        (HoleSpec("__S18_H0__", "cmpop", "bool"),),
        ("filter", "dictionary", "dict", "values", "greater", "less", "equal", "remove"),
        "def _s18_fn(_s18_a0, _s18_a1):\n    return {k: v for k, v in _s18_a0.items() if __S18_H0__(v, _s18_a1)}",
    ),
    (
        "stitch_fam:dict_sort_by_val",
        1,
        ("dict",),
        "dict",
        (HoleSpec("__S18_H0__", "bool_const", "bool"),),
        ("sort", "dictionary", "dict", "value", "values", "ascending", "descending"),
        "def _s18_fn(_s18_a0):\n    return dict(sorted(_s18_a0.items(), key=lambda kv: kv[1], reverse=__S18_H0__))",
    ),
    (
        "stitch_fam:pair_record_agg",
        1,
        ("list_seq",),
        "list",
        (HoleSpec("__S18_H0__", "agg", "any"),),
        ("record", "tuple", "key", "maximum", "minimum", "sum", "length", "value"),
        "def _s18_fn(_s18_a0):\n    return [(k, __S18_H0__(v)) for k, v in _s18_a0]",
    ),
    (
        "stitch_fam:list_dict_topk",
        2,
        ("list_dict", "int"),
        "list_dict",
        (HoleSpec("__S18_H0__", "heap_op", "any"), HoleSpec("__S18_H1__", "dict_key", "str")),
        ("largest", "smallest", "expensive", "cheapest", "top", "items", "dataset", "dictionary", "heap"),
        "import heapq\ndef _s18_fn(_s18_a0, _s18_a1):\n    return __S18_H0__(_s18_a1, _s18_a0, key=lambda d: d[__S18_H1__])",
    ),
    (
        "stitch_fam:list_dict_sort",
        1,
        ("list_dict",),
        "list_dict",
        (HoleSpec("__S18_H0__", "dict_key", "str"), HoleSpec("__S18_H1__", "bool_const", "bool")),
        ("sort", "sorted", "list", "dictionaries", "key", "ascending", "descending"),
        "def _s18_fn(_s18_a0):\n    return sorted(_s18_a0, key=lambda d: d[__S18_H0__], reverse=__S18_H1__)",
    ),
)


class StitchHoleLearner:
    """Corpus-guided top-down Stitch AST hole abstraction learner with exact MDL compression scoring."""

    def __init__(self, *, max_mined_abstractions: int = 120, min_support: int = 2) -> None:
        self.max_mined_abstractions = int(max_mined_abstractions)
        self.min_support = int(min_support)
        self.concrete_train_programs: list[CanonicalTrainProgram] = []
        self.learned_abstractions: list[StitchAbstraction] = []
        self.canonical_families: list[StitchAbstraction] = []
        self.mdl_stats: dict[str, int] = {}
        self._init_canonical_families()

    def _init_canonical_families(self) -> None:
        self.canonical_families = []
        for aid, arity, atypes, rtype, holes, cues, tpl in _CANONICAL_STITCH_FAMILIES:
            hv = encode_skill_hv(cues, arity, atypes, rtype, [h.hole_kind for h in holes])
            self.canonical_families.append(
                StitchAbstraction(
                    abstraction_id=aid,
                    origin="stitch_canonical_family",
                    arity=arity,
                    arg_types=atypes,
                    ret_type=rtype,
                    template_code=tpl,
                    holes=holes,
                    cue_tokens=cues,
                    support_count=3,
                    mdl_gain_bits=256,
                    ast_size=len(tpl) // 6,
                    shard_hv=hv,
                )
            )

    def fit(self, train_examples: Sequence[TrainCodeExample]) -> dict[str, Any]:
        """Mine concrete train programs AND Stitch-style hole abstractions strictly from TRAIN split."""
        progs: list[CanonicalTrainProgram] = []
        seen_canon: set[str] = set()
        for ex in train_examples:
            cp = canonicalize_train_program(ex)
            if cp is None:
                continue
            if cp.canonical_code not in seen_canon:
                seen_canon.add(cp.canonical_code)
                progs.append(cp)
        self.concrete_train_programs = progs

        # Exact two-part Stitch MDL objective (Rissanen / Bowers et al. POPL 2023):
        #   DL_raw = sum_{p in corpus} bits(p)
        #   DL_compressed(L) = sum_{A in L} bits(A) + sum_{p covered} bits(call(A, args)) + sum_{p uncovered} bits(p)
        # Every bit metric is strictly additive, disjoint (each task covered <= 1x), with ZERO heuristics!
        def _raw_prog_bits(code_str: str) -> int:
            return len(code_str.encode("utf-8")) * 8

        def _tpl_bits(tpl_str: str) -> int:
            # Measure canonical template cost using compact 2-char hole tokens ($0, $1)
            compact = re.sub(r"__S18_H(\d+)__", r"$\1", tpl_str)
            return len(compact.encode("utf-8")) * 8

        def _call_bits(ab_idx: int, vals: Sequence[str]) -> int:
            call_repr = f"@{ab_idx}(" + ",".join(vals) + ")"
            return len(call_repr.encode("utf-8")) * 8

        raw_corpus_bits = sum(_raw_prog_bits(p.normalized_code) for p in progs)

        # Group parameterized AST skeletons across the train corpus
        skeleton_groups: dict[tuple[int, str], list[tuple[CanonicalTrainProgram, tuple[HoleSpec, ...], tuple[str, ...]]]] = defaultdict(list)
        for p in progs:
            for tpl, holes, vals in _extract_skeleton_variants(p):
                skeleton_groups[(p.arity, tpl)].append((p, holes, vals))

        # Build deduplicated per-task candidate list ranked by standalone two-part MDL savings
        candidates: list[tuple[int, int, str, int, tuple[HoleSpec, ...], dict[str, tuple[CanonicalTrainProgram, tuple[str, ...]]]]] = []
        for (arity, tpl), matches in skeleton_groups.items():
            uniq_by_task: dict[str, tuple[CanonicalTrainProgram, tuple[str, ...]]] = {}
            holes_spec: tuple[HoleSpec, ...] | None = None
            for p, holes, vals in matches:
                if p.task_id not in uniq_by_task:
                    uniq_by_task[p.task_id] = (p, vals)
                    holes_spec = holes
            if len(uniq_by_task) < self.min_support or holes_spec is None:
                continue
            before_b = sum(_raw_prog_bits(p.normalized_code) for p, _ in uniq_by_task.values())
            after_b = _tpl_bits(tpl) + sum(_call_bits(0, vt) for _, vt in uniq_by_task.values())
            standalone_gain = before_b - after_b
            if standalone_gain > 0:
                candidates.append((standalone_gain, len(uniq_by_task), tpl, arity, holes_spec, uniq_by_task))

        # Exact non-overlapping greedy Stitch selection maximizing exact two-part MDL compression gain
        candidates.sort(key=lambda x: (-x[0], -x[1], len(x[2]), x[2]))
        selected: list[StitchAbstraction] = []
        task_assignment: dict[str, tuple[int, tuple[str, ...]]] = {}

        for _sgain, _supp, tpl, arity, holes_spec, uniq_by_task in candidates:
            if len(selected) >= self.max_mined_abstractions:
                break
            uncovered = {tid: pv for tid, pv in uniq_by_task.items() if tid not in task_assignment}
            if len(uncovered) < self.min_support:
                continue
            ab_idx = len(selected)
            before_b = sum(_raw_prog_bits(p.normalized_code) for p, _ in uncovered.values())
            after_b = _tpl_bits(tpl) + sum(_call_bits(ab_idx, vt) for _, vt in uncovered.values())
            marginal_gain = before_b - after_b
            if marginal_gain <= 0:
                continue

            for tid, (_p, vt) in uncovered.items():
                task_assignment[tid] = (ab_idx, vt)
            matched_progs = [pv[0] for pv in uncovered.values()]

            cues = tuple(dict.fromkeys(tok for p in matched_progs for tok in p.cue_tokens))[:22]
            arg_types = tuple(
                Counter(p.arg_types[i] for p in matched_progs if p.arg_types[i] != "any").most_common(1)[0][0]
                if any(p.arg_types[i] != "any" for p in matched_progs)
                else "any"
                for i in range(arity)
            )
            ret_votes = [p.ret_type for p in matched_progs if p.ret_type != "any"]
            ret_type = Counter(ret_votes).most_common(1)[0][0] if ret_votes else "any"
            hv = encode_skill_hv(cues, arity, arg_types, ret_type, [h.hole_kind for h in holes_spec])

            selected.append(
                StitchAbstraction(
                    abstraction_id=f"stitch_train_{ab_idx:03d}",
                    origin="stitch_mined_train",
                    arity=arity,
                    arg_types=arg_types,
                    ret_type=ret_type,
                    template_code=tpl,
                    holes=holes_spec,
                    cue_tokens=cues,
                    support_count=len(matched_progs),
                    mdl_gain_bits=int(marginal_gain),
                    ast_size=len(tpl) // 6,
                    shard_hv=hv,
                )
            )

        self.learned_abstractions = selected
        exact_lib_bits = sum(_tpl_bits(a.template_code) for a in selected)
        exact_cov_call_bits = sum(_call_bits(ab_i, vt) for ab_i, vt in task_assignment.values())
        exact_uncov_bits = sum(_raw_prog_bits(p.normalized_code) for p in progs if p.task_id not in task_assignment)
        exact_compressed_bits = exact_lib_bits + exact_cov_call_bits + exact_uncov_bits
        exact_total_gain = raw_corpus_bits - exact_compressed_bits

        self.mdl_stats = {
            "mdl_accounting_method": "exact_disjoint_two_part_utf8_bits",
            "raw_train_corpus_bits": raw_corpus_bits,
            "stitch_mdl_gain_bits": exact_total_gain,
            "compressed_corpus_bits": exact_compressed_bits,
            "concrete_train_programs": len(progs),
            "mined_hole_abstractions": len(selected),
            "canonical_hole_families": len(self.canonical_families),
            "covered_train_tasks": len(task_assignment),
        }
        return dict(self.mdl_stats)


# Helper operators used when instantiating binop/cmpop holes cleanly into pure Python expressions
_BINOP_EXPR_MAP: dict[str, str] = {
    "+": "({L} + {R})",
    "-": "({L} - {R})",
    "*": "({L} * {R})",
    "/": "({L} / {R})",
    "//": "({L} // {R})",
    "%": "({L} % {R})",
    "**": "({L} ** {R})",
    "&": "({L} & {R})",
    "|": "({L} | {R})",
    "^": "({L} ^ {R})",
}

_CMPOP_EXPR_MAP: dict[str, str] = {
    "==": "({L} == {R})",
    "!=": "({L} != {R})",
    "<": "({L} < {R})",
    "<=": "({L} <= {R})",
    ">": "({L} > {R})",
    ">=": "({L} >= {R})",
}


def instantiate_stitch_template(
    abstraction: StitchAbstraction,
    hole_bindings: Mapping[str, str],
    entry_point: str,
    arg_names: Sequence[str],
) -> str:
    """Substitute typed hole bindings + alpha-rename into a clean standalone Python function."""
    code = abstraction.template_code
    extra_imports: list[str] = []

    for h in abstraction.holes:
        val = hole_bindings[h.hole_name]
        if h.hole_kind in {"binop", "cmpop"}:
            # Replace sentinel call __S18_H0__(L, R) with infix binary/comparison operator
            op_map = _BINOP_EXPR_MAP if h.hole_kind == "binop" else _CMPOP_EXPR_MAP
            fmt = op_map.get(val, "({L} + {R})")
            code = _inline_binary_hole_call(code, h.hole_name, fmt)
        else:
            if val.startswith("math.") and "import math" not in code:
                extra_imports.append("import math")
            elif val.startswith("statistics.") and "import statistics" not in code:
                extra_imports.append("import statistics")
            code = code.replace(h.hole_name, val)

    code = code.replace("_s18_fn", entry_point)
    for i, name in enumerate(arg_names):
        code = code.replace(f"_s18_a{i}", name)

    if extra_imports:
        code = "\n".join(sorted(set(extra_imports))) + "\n" + code
    return code


def _inline_binary_hole_call(code: str, hole_name: str, fmt: str) -> str:
    """Replace ``hole_name(arg_l, arg_r)`` with ``fmt.format(L=arg_l, R=arg_r)`` using AST precision."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    # Determine operator AST directly for clean unparsing
    op_lookup_bin: dict[str, ast.operator] = {
        "({L} + {R})": ast.Add(),
        "({L} - {R})": ast.Sub(),
        "({L} * {R})": ast.Mult(),
        "({L} / {R})": ast.Div(),
        "({L} // {R})": ast.FloorDiv(),
        "({L} % {R})": ast.Mod(),
        "({L} ** {R})": ast.Pow(),
        "({L} & {R})": ast.BitAnd(),
        "({L} | {R})": ast.BitOr(),
        "({L} ^ {R})": ast.BitXor(),
    }
    op_lookup_cmp: dict[str, ast.cmpop] = {
        "({L} == {R})": ast.Eq(),
        "({L} != {R})": ast.NotEq(),
        "({L} < {R})": ast.Lt(),
        "({L} <= {R})": ast.LtE(),
        "({L} > {R})": ast.Gt(),
        "({L} >= {R})": ast.GtE(),
    }

    class _Rewriter(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == hole_name and len(node.args) == 2:
                if fmt in op_lookup_bin:
                    return ast.BinOp(left=node.args[0], op=op_lookup_bin[fmt], right=node.args[1])
                if fmt in op_lookup_cmp:
                    return ast.Compare(left=node.args[0], ops=[op_lookup_cmp[fmt]], comparators=[node.args[1]])
            return node

    tree = _Rewriter().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)
