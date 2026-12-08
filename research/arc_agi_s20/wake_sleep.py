"""Wake-Sleep Abstraction Invention (Stitch-Style Hole Abstractions + MDL Compression).

Learns reusable multi-step macro-operators and 1-hole abstractions strictly from solved
ARC-AGI `training` programs, compresses the program corpus via exact MDL bit-gain,
bundles 10,240-bit BSC prototype HVs per operator/macro, and freezes immutably prior
to zero-shot evaluation.

Pure Python 3.11+ stdlib + Mirror 7 10,240-bit BSC organs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    bind10240,
    hv10240_of,
)
from research.arc_agi_s20.contracts import Grid
from research.arc_agi_s20.dsl import (
    PRIMITIVE_BINARY_BY_NAME,
    PRIMITIVE_UNARY_BY_NAME,
    UnaryOpSpec,
)
from research.arc_agi_s20.perception import RESONATOR_CODEBOOKS

HOLE_TOKEN = "?hole"
INPUT_VAR = "x"

# Operators that are pure grid->grid composable AST primitives (safe to compile into macros)
COMPOSABLE_UNARY_NAMES: frozenset[str] = frozenset(PRIMITIVE_UNARY_BY_NAME.keys())
COMPOSABLE_BINARY_NAMES: frozenset[str] = frozenset(PRIMITIVE_BINARY_BY_NAME.keys())
ITL_WRAPPER_NAMES: frozenset[str] = frozenset({"itl_color_map", "itl_delta_paint"})


def is_composable_ast(expr: Any, *, allow_itl_wrappers: bool = False) -> bool:
    """Return True if an S-expression consists purely of composable DSL primitives and 'x'."""
    if expr == INPUT_VAR or expr == HOLE_TOKEN:
        return True
    if not isinstance(expr, tuple) or not expr:
        return False
    op = expr[0]
    if op in COMPOSABLE_UNARY_NAMES and len(expr) == 2:
        return is_composable_ast(expr[1], allow_itl_wrappers=allow_itl_wrappers)
    if allow_itl_wrappers and op in ITL_WRAPPER_NAMES and len(expr) == 2:
        return is_composable_ast(expr[1], allow_itl_wrappers=allow_itl_wrappers)
    if op in COMPOSABLE_BINARY_NAMES and len(expr) == 3:
        return is_composable_ast(expr[1], allow_itl_wrappers=allow_itl_wrappers) and is_composable_ast(
            expr[2], allow_itl_wrappers=allow_itl_wrappers
        )
    return False


def ast_size(expr: Any) -> int:
    """Node count of an S-expression AST."""
    if isinstance(expr, tuple) and expr:
        return 1 + sum(ast_size(ch) for ch in expr[1:])
    return 1


def ast_mdl_bits(expr: Any, *, bits_per_node: int = 8) -> int:
    """Exact Shannon-style MDL code length in bits for an S-expression AST.

    A primitive in the ~120-op base DSL requires ceil(log2(120)) + 1 tag bit = 8..10 bits,
    whereas a learned Wake-Sleep library reference in a <=16-macro table costs 4 bits!
    """
    if isinstance(expr, tuple) and expr:
        op = str(expr[0])
        if op in PRIMITIVE_UNARY_BY_NAME:
            head = max(8, PRIMITIVE_UNARY_BY_NAME[op].mdl_bits + 1)
        elif op in PRIMITIVE_BINARY_BY_NAME:
            head = max(10, PRIMITIVE_BINARY_BY_NAME[op].mdl_bits + 1)
        elif op in ITL_WRAPPER_NAMES:
            head = 9
        elif op.startswith("macro_") or op.startswith("hole_"):
            head = 4  # compact library index in <=16-entry Wake-Sleep table!
        else:
            head = bits_per_node
        return head + sum(ast_mdl_bits(ch, bits_per_node=bits_per_node) for ch in expr[1:])
    return 2  # variable 'x' or atomic token


def eval_composable_ast(expr: Any, grid: Grid) -> Grid | None:
    """Execute any pure composable DSL AST on an input Grid."""
    if expr == INPUT_VAR:
        return grid
    if not isinstance(expr, tuple) or not expr:
        return None
    op = expr[0]
    if op in PRIMITIVE_UNARY_BY_NAME and len(expr) == 2:
        mid = eval_composable_ast(expr[1], grid)
        if mid is None:
            return None
        return PRIMITIVE_UNARY_BY_NAME[op].fn(mid)
    if op in PRIMITIVE_BINARY_BY_NAME and len(expr) == 3:
        left = eval_composable_ast(expr[1], grid)
        if left is None:
            return None
        right = eval_composable_ast(expr[2], grid)
        if right is None:
            return None
        return PRIMITIVE_BINARY_BY_NAME[op].fn(left, right)
    return None


def substitute_hole(template: Any, filler: Any) -> Any:
    """Plug `filler` into every `?hole` occurrence inside a Stitch hole template."""
    if template == HOLE_TOKEN:
        return filler
    if isinstance(template, tuple):
        return tuple(substitute_hole(ch, filler) for ch in template)
    return template


def _contains_hole(expr: Any) -> bool:
    if expr == HOLE_TOKEN:
        return True
    if isinstance(expr, tuple):
        return any(_contains_hole(ch) for ch in expr)
    return False


def _count_holes(expr: Any) -> int:
    if expr == HOLE_TOKEN:
        return 1
    if isinstance(expr, tuple):
        return sum(_count_holes(ch) for ch in expr)
    return 0


def _match_hole_template(template: Any, expr: Any) -> tuple[bool, Any]:
    """Match a 1-hole template against `expr`, returning (matched, bound_filler)."""
    if template == HOLE_TOKEN:
        return True, expr
    if not isinstance(template, tuple) or not isinstance(expr, tuple):
        return (template == expr), None
    if len(template) != len(expr) or template[0] != expr[0]:
        return False, None
    bound: Any = None
    has_bound = False
    for tch, ech in zip(template[1:], expr[1:]):
        ok, sub = _match_hole_template(tch, ech)
        if not ok:
            return False, None
        if sub is not None:
            if not has_bound:
                bound = sub
                has_bound = True
            elif bound != sub:
                return False, None
    return True, bound


def _rewrite_closed(expr: Any, target_sub: Any, macro_name: str) -> Any:
    if expr == target_sub:
        return (macro_name, INPUT_VAR)
    if isinstance(expr, tuple) and expr:
        return (expr[0],) + tuple(_rewrite_closed(ch, target_sub, macro_name) for ch in expr[1:])
    return expr


def _rewrite_hole(expr: Any, template: Any, macro_name: str) -> Any:
    ok, bound = _match_hole_template(template, expr)
    if ok and bound is not None and bound != INPUT_VAR:
        return (macro_name, _rewrite_hole(bound, template, macro_name))
    if isinstance(expr, tuple) and expr:
        return (expr[0],) + tuple(_rewrite_hole(ch, template, macro_name) for ch in expr[1:])
    return expr


def _collect_subtrees(expr: Any) -> list[Any]:
    out: list[Any] = [expr]
    if isinstance(expr, tuple) and expr:
        for ch in expr[1:]:
            out.extend(_collect_subtrees(ch))
    return out


def _anti_unify_pair(a: Any, b: Any) -> Any:
    """Least-general generalization (Stitch/ITL anti-unification) of two ASTs into a 1-hole skeleton."""
    if a == b:
        return a
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a[0] == b[0]:
        return (a[0],) + tuple(_anti_unify_pair(ca, cb) for ca, cb in zip(a[1:], b[1:]))
    return HOLE_TOKEN


def _infer_template_factors(body: Any) -> tuple[str, str, str]:
    """Infer Resonator (size, color, spatial) factors from the outermost primitive of an AST."""
    if isinstance(body, tuple) and body:
        op = str(body[0])
        if op in PRIMITIVE_UNARY_BY_NAME:
            spec = PRIMITIVE_UNARY_BY_NAME[op]
            return spec.size_factor, spec.color_factor, spec.spatial_factor
        if op in PRIMITIVE_BINARY_BY_NAME:
            spec_b = PRIMITIVE_BINARY_BY_NAME[op]
            return spec_b.size_factor, spec_b.color_factor, spec_b.spatial_factor
    return ("same_shape", "color_preserved", "geometric_d4")


@dataclass(frozen=True)
class LearnedMacro:
    """A Wake-Sleep invented abstraction: either closed multi-step pipeline or 1-hole abstraction."""

    name: str
    kind: str  # "closed_pipeline" | "stitch_hole"
    body: Any  # S-expression (uses 'x' for closed_pipeline, '?hole' for stitch_hole)
    support_count: int
    mdl_gain_bits: int
    mdl_cost_bits: int
    size_factor: str
    color_factor: str
    spatial_factor: str
    prototype_hv: int

    def instantiate_expr(self, arg_expr: Any = INPUT_VAR) -> Any:
        if self.kind == "closed_pipeline":
            return substitute_hole(self.body, arg_expr) if _contains_hole(self.body) else self.body
        return substitute_hole(self.body, arg_expr)

    def compile_closed(self) -> Callable[[Grid], Grid | None]:
        body = self.body

        def _fn(g: Grid) -> Grid | None:
            return eval_composable_ast(body, g)

        return _fn

    def compile_with_inner(self, inner_op: UnaryOpSpec) -> tuple[Any, Callable[[Grid], Grid | None]]:
        """Instantiate a Stitch 1-hole abstraction with an inner unary primitive."""
        inner_expr = (inner_op.name, INPUT_VAR)
        full_expr = substitute_hole(self.body, inner_expr)

        def _fn(g: Grid, _ex=full_expr) -> Grid | None:
            return eval_composable_ast(_ex, g)

        return full_expr, _fn


class WakeSleepLibrary:
    """Learns and freezes Stitch-style hole abstractions & BSC operator prototypes strictly from training."""

    def __init__(self) -> None:
        self._frozen: bool = False
        self.macros: list[LearnedMacro] = []
        self._op_bundles: dict[str, BitSlicedBundle10240] = {}
        self._op_prototypes: dict[str, int] = {}
        self._op_solve_counts: Counter[str] = Counter()
        self._solved_records: list[tuple[str, Any, int]] = []  # (task_id, expr, task_delta_hv)
        self.before_mdl_bits: int = 0
        self.after_mdl_bits: int = 0
        self.compression_ratio: float = 1.0
        self._init_prior_prototypes()

    def _init_prior_prototypes(self) -> None:
        """Initialize semantic prior 10,240-bit BSC prototypes for all base primitives."""
        for spec in PRIMITIVE_UNARY_BY_NAME.values():
            bd = BitSlicedBundle10240()
            bd.add(RESONATOR_CODEBOOKS["size"][spec.size_factor], 2)
            bd.add(RESONATOR_CODEBOOKS["color"][spec.color_factor], 2)
            bd.add(RESONATOR_CODEBOOKS["spatial"][spec.spatial_factor], 2)
            bd.add(hv10240_of(f"s20_op_prior:{spec.name}"), 1)
            self._op_bundles[spec.name] = bd
            self._op_prototypes[spec.name] = bd.binary()

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def _guard_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("WakeSleepLibrary is frozen: zero updates permitted during evaluation.")

    def freeze(self) -> None:
        """Permanently freeze library before zero-shot evaluation."""
        for op_name, bd in self._op_bundles.items():
            self._op_prototypes[op_name] = bd.binary()
        self._frozen = True

    def get_op_prototype_hv(self, op_name: str) -> int:
        hv = self._op_prototypes.get(op_name)
        if hv is not None:
            return hv
        return hv10240_of(f"s20_op_prior:{op_name}")

    def get_op_prior_bonus(self, op_name: str) -> int:
        """Empirical Recognition-Sleep MDL prior boost strictly learned from training solves."""
        cnt = self._op_solve_counts.get(op_name, 0)
        if cnt <= 0:
            return 0
        return min(10_000, 2_500 * cnt)

    def record_training_solve(self, task_id: str, expr: Any, task_delta_hv: int) -> None:
        """Record a verified training solve during Wake phase to feed Sleep abstraction & BSC learning."""
        self._guard_mutable()
        self._solved_records.append((task_id, expr, task_delta_hv))
        # Update BSC prototypes & empirical frequency prior of every primitive in this verified solution
        for sub in _collect_subtrees(expr):
            if isinstance(sub, tuple) and sub:
                head = str(sub[0])
                if head in self._op_bundles:
                    self._op_bundles[head].add(task_delta_hv, 3)
                    self._op_prototypes[head] = self._op_bundles[head].binary()
                    self._op_solve_counts[head] += 1

    def sleep_compress(self, *, max_macros: int = 24, min_support: int = 2) -> dict[str, Any]:
        """Sleep Phase: Stitch-style top-down abstraction discovery & greedy MDL compression."""
        self._guard_mutable()

        # Keep ALL composable solved ASTs (including ITL color/delta wrappers around pure sub-ASTs!)
        corpus: list[tuple[Any, int]] = []
        for _tid, expr, dhv in self._solved_records:
            if is_composable_ast(expr, allow_itl_wrappers=True) and ast_size(expr) >= 2:
                corpus.append((expr, dhv))
            elif isinstance(expr, tuple) and len(expr) == 3 and expr[0] == "itl_binary_role_color":
                if is_composable_ast(expr[2], allow_itl_wrappers=False) and ast_size(expr[2]) >= 2:
                    corpus.append((("itl_color_map", expr[2]), dhv))

        if not corpus:
            self.before_mdl_bits = 0
            self.after_mdl_bits = 0
            self.compression_ratio = 1.0
            return {
                "corpus_programs": 0,
                "invented_macros": 0,
                "closed_macros": 0,
                "stitch_hole_macros": 0,
                "before_mdl_bits": 0,
                "after_mdl_bits": 0,
                "compression_ratio": 1.0,
            }

        before_bits = sum(ast_mdl_bits(e) for e, _ in corpus)
        working = list(corpus)
        # Re-compress globally from scratch over the full Wake corpus so MDL accounting is exact & monotone!
        self.macros = []
        seen_bodies: set[Any] = set()
        macro_idx = 0

        for _step in range(max_macros):
            # 1. Enumerate closed multi-step subtrees (size >= 3, i.e., >= 2 ops!)
            closed_support: dict[Any, list[int]] = defaultdict(list)
            for idx, (prog, _dhv) in enumerate(working):
                seen_in_prog: set[Any] = set()
                for sub in _collect_subtrees(prog):
                    if is_composable_ast(sub, allow_itl_wrappers=True) and ast_size(sub) >= 3 and sub not in seen_bodies:
                        if sub not in seen_in_prog:
                            closed_support[sub].append(idx)
                            seen_in_prog.add(sub)

            # 2. Enumerate Stitch-style 1-hole abstractions via pairwise anti-unification & outer-peeling
            hole_support: dict[Any, list[int]] = defaultdict(list)
            unique_progs = list({p for p, _ in working})
            cand_holes: set[Any] = set()
            capped = unique_progs[:100]
            for i in range(len(capped)):
                for j in range(i + 1, len(capped)):
                    au = _anti_unify_pair(capped[i], capped[j])
                    if (
                        isinstance(au, tuple)
                        and _count_holes(au) == 1
                        and ast_size(au) >= 2
                        and au != (HOLE_TOKEN,)
                        and is_composable_ast(au, allow_itl_wrappers=True)
                        and au not in seen_bodies
                    ):
                        if any(ch != HOLE_TOKEN for ch in au):
                            cand_holes.add(au)
            for prog, _dhv in working:
                if (
                    isinstance(prog, tuple)
                    and len(prog) == 2
                    and isinstance(prog[1], tuple)
                    and (prog[0] in COMPOSABLE_UNARY_NAMES or prog[0] in ITL_WRAPPER_NAMES)
                ):
                    tpl = (prog[0], HOLE_TOKEN)
                    if tpl not in seen_bodies:
                        cand_holes.add(tpl)
                elif isinstance(prog, tuple) and len(prog) == 3 and prog[0] in COMPOSABLE_BINARY_NAMES:
                    if prog[2] == INPUT_VAR and isinstance(prog[1], tuple):
                        tpl = (prog[0], HOLE_TOKEN, INPUT_VAR)
                        if tpl not in seen_bodies:
                            cand_holes.add(tpl)
                    elif prog[1] == INPUT_VAR and isinstance(prog[2], tuple):
                        tpl = (prog[0], INPUT_VAR, HOLE_TOKEN)
                        if tpl not in seen_bodies:
                            cand_holes.add(tpl)

            for tpl in cand_holes:
                for idx, (prog, _dhv) in enumerate(working):
                    ok, bound = _match_hole_template(tpl, prog)
                    if ok and bound is not None and bound != INPUT_VAR:
                        hole_support[tpl].append(idx)

            # Score all candidates by exact MDL bit-gain = before_cur - (def_bits + after_rewrite)
            cur_bits = sum(ast_mdl_bits(p) for p, _ in working)
            best_cand: tuple[int, str, Any, list[int]] | None = None  # (gain, kind, body, idxs)

            for sub, idxs in closed_support.items():
                if len(idxs) < min_support:
                    continue
                mname = f"macro_{macro_idx}"
                def_bits = ast_mdl_bits(sub)
                rewritten_bits = sum(ast_mdl_bits(_rewrite_closed(p, sub, mname)) for p, _ in working)
                gain = cur_bits - (def_bits + rewritten_bits)
                if gain > 0:
                    # Slight tie-break preference for concrete multi-step closed pipelines
                    if best_cand is None or (gain + 2, len(idxs), repr(sub)) > (best_cand[0], len(best_cand[3]), repr(best_cand[2])):
                        best_cand = (gain, "closed_pipeline", sub, idxs)

            for tpl, idxs in hole_support.items():
                if len(idxs) < min_support:
                    continue
                mname = f"hole_{macro_idx}"
                def_bits = ast_mdl_bits(tpl)
                rewritten_bits = sum(ast_mdl_bits(_rewrite_hole(p, tpl, mname)) for p, _ in working)
                gain = cur_bits - (def_bits + rewritten_bits)
                if gain > 0:
                    if best_cand is None or (gain, len(idxs), repr(tpl)) > (best_cand[0], len(best_cand[3]), repr(best_cand[2])):
                        best_cand = (gain, "stitch_hole", tpl, idxs)

            if best_cand is None:
                break

            gain, kind, body, idxs = best_cand
            mname = f"macro_{macro_idx}" if kind == "closed_pipeline" else f"hole_{macro_idx}"
            macro_idx += 1
            seen_bodies.add(body)

            sf, cf, spf = _infer_template_factors(body)
            bd = BitSlicedBundle10240()
            bd.add(RESONATOR_CODEBOOKS["size"][sf], 2)
            bd.add(RESONATOR_CODEBOOKS["color"][cf], 2)
            bd.add(RESONATOR_CODEBOOKS["spatial"][spf], 2)
            for idx in idxs:
                bd.add(working[idx][1], 3)
            proto_hv = bd.binary()

            macro = LearnedMacro(
                name=mname,
                kind=kind,
                body=body,
                support_count=len(idxs),
                mdl_gain_bits=gain,
                mdl_cost_bits=max(4, ast_mdl_bits(body) - 4),
                size_factor=sf,
                color_factor=cf,
                spatial_factor=spf,
                prototype_hv=proto_hv,
            )
            self.macros.append(macro)

            if kind == "closed_pipeline":
                working = [(_rewrite_closed(p, body, mname), dhv) for p, dhv in working]
            else:
                working = [(_rewrite_hole(p, body, mname), dhv) for p, dhv in working]

        def_total = sum(ast_mdl_bits(m.body) for m in self.macros)
        after_bits = def_total + sum(ast_mdl_bits(p) for p, _ in working)
        if not self.macros:
            after_bits = before_bits

        self.before_mdl_bits = before_bits
        self.after_mdl_bits = after_bits
        self.compression_ratio = round(after_bits / max(1, before_bits), 4)

        return {
            "corpus_programs": len(corpus),
            "invented_macros": len(self.macros),
            "closed_macros": sum(1 for m in self.macros if m.kind == "closed_pipeline"),
            "stitch_hole_macros": sum(1 for m in self.macros if m.kind == "stitch_hole"),
            "before_mdl_bits": before_bits,
            "after_mdl_bits": after_bits,
            "compression_ratio": self.compression_ratio,
        }

    def summary_dict(self) -> dict[str, Any]:
        return {
            "frozen": self._frozen,
            "total_training_solves_recorded": len(self._solved_records),
            "invented_macros": len(self.macros),
            "closed_macros": sum(1 for m in self.macros if m.kind == "closed_pipeline"),
            "stitch_hole_macros": sum(1 for m in self.macros if m.kind == "stitch_hole"),
            "before_mdl_bits": self.before_mdl_bits,
            "after_mdl_bits": self.after_mdl_bits,
            "compression_ratio": self.compression_ratio,
            "top_macros": [
                {
                    "name": m.name,
                    "kind": m.kind,
                    "body": repr(m.body),
                    "support_count": m.support_count,
                    "mdl_gain_bits": m.mdl_gain_bits,
                }
                for m in sorted(self.macros, key=lambda x: (-x.mdl_gain_bits, -x.support_count, x.name))[:12]
            ],
        }
