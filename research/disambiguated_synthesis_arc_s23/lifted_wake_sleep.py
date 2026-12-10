"""Stage S23 Part B3 — Argument-Lifted Wake-Sleep Macro Library (`LiftedArcMacro`).

Solves Stage S20's `0.00pp` Wake-Sleep evaluation lift bottleneck by:
1. Lifting concrete colors (`1..9`) in solved training ASTs to relational color roles
   (`#color_role` in `{bg, most_fg, least_fg, second_fg, sep_color, hole_fill_color}`),
   cardinal directions/orientations to `#dir`, and object selectors to `#selector`.
2. Inducing executable argument-lifted macros `LiftedArcMacro(#color_role, #dir, #selector)`
   strictly on the **400 ARC-AGI-1 training tasks** via exact MDL bit-compression gain.
3. Recording zero-leakage empirical `train_demos -> train_test_pair` generalization precision
   per combinator family & lifted macro strictly within the 400 training tasks.
4. Permanently freezing (`freeze()`) before a single ARC-AGI-1 evaluation task is touched.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    hv10240_of,
    sim_q16_10240,
)
from research.arc_agi_s20.contracts import Grid
from research.arc_agi_s20.dsl import PRIMITIVE_BINARY_BY_NAME, PRIMITIVE_UNARY_BY_NAME
from research.arc_agi_s20.perception import RESONATOR_CODEBOOKS
from research.arc_agi_s20.wake_sleep import ast_mdl_bits, eval_composable_ast, is_composable_ast
from research.disambiguated_synthesis_arc_s23.arc_subpanels_and_canvas import infer_color_role_for_constant
from research.disambiguated_synthesis_arc_s23.arc_visual_engines import S23_COMPOSABLE_UNARY_OPS

_S23_UNARY_BY_NAME: dict[str, Callable[[Grid], Grid | None]] = {
    spec.name: spec.fn for spec in S23_COMPOSABLE_UNARY_OPS
}

COLOR_HOLE = "#color_role"
DIR_HOLE = "#dir"
SEL_HOLE = "#selector"

_DIR_OP_FAMILIES: dict[str, tuple[str, str]] = {
    "rot90": ("d4_rot", "rot90"),
    "rot180": ("d4_rot", "rot180"),
    "rot270": ("d4_rot", "rot270"),
    "flip_h": ("d4_flip", "flip_h"),
    "flip_v": ("d4_flip", "flip_v"),
    "transpose": ("d4_flip", "transpose"),
    "anti_transpose": ("d4_flip", "anti_transpose"),
    "gravity_down": ("gravity_px", "down"),
    "gravity_up": ("gravity_px", "up"),
    "gravity_left": ("gravity_px", "left"),
    "gravity_right": ("gravity_px", "right"),
    "gravity_obj_down": ("gravity_obj", "down"),
    "gravity_obj_up": ("gravity_obj", "up"),
    "gravity_obj_left": ("gravity_obj", "left"),
    "gravity_obj_right": ("gravity_obj", "right"),
    "mirror_overlay_h": ("mirror_ov", "h"),
    "mirror_overlay_v": ("mirror_ov", "v"),
    "mirror_overlay_hv": ("mirror_ov", "hv"),
    "mirror_overlay_rot180": ("mirror_ov", "rot180"),
    "half_top": ("half_cut", "top"),
    "half_bottom": ("half_cut", "bottom"),
    "half_left": ("half_cut", "left"),
    "half_right": ("half_cut", "right"),
}

_DIR_FAMILY_INSTANCES: dict[str, tuple[str, ...]] = {
    "d4_rot": ("rot90", "rot180", "rot270"),
    "d4_flip": ("flip_h", "flip_v", "transpose"),
    "gravity_px": ("gravity_down", "gravity_up", "gravity_left", "gravity_right"),
    "gravity_obj": ("gravity_obj_down", "gravity_obj_up", "gravity_obj_left", "gravity_obj_right"),
    "mirror_ov": ("mirror_overlay_h", "mirror_overlay_v", "mirror_overlay_hv", "mirror_overlay_rot180"),
    "half_cut": ("half_top", "half_bottom", "half_left", "half_right"),
}

_CROP_SEL_OPS: dict[str, str] = {
    "crop_fg": "all_fg",
    "crop_nonzero": "nonzero",
    "crop_largest_obj_4": "largest_4",
    "crop_largest_obj_fg": "largest_fg",
    "crop_smallest_obj_4": "smallest_4",
    "crop_unique_shape_obj": "unique_1wl_shape",
    "crop_unique_color_obj": "unique_color",
    "crop_most_colorful_obj": "most_colorful",
    "crop_frame_interior": "frame_interior",
    "crop_rarest_color_bbox": "least_fg_bbox",
}

_SEL_TO_CROP_OP: dict[str, str] = {v: k for k, v in _CROP_SEL_OPS.items()}

_COLOR_ROLES_ENUM: tuple[str, ...] = ("most_fg", "least_fg", "second_fg", "bg")
_OBJ_SELECTORS_ENUM: tuple[str, ...] = (
    "largest",
    "smallest",
    "has_hole",
    "no_hole",
    "unique_1wl_shape",
    "unique_color",
    "touches_border",
    "interior_only",
    "square_or_rect",
    "is_single_dot",
)
_DIRS_ENUM: tuple[str, ...] = ("down", "up", "left", "right")


def lift_program_ast(expr: Any, train_inputs: Sequence[Grid]) -> tuple[Any, dict[str, str]]:
    """Lift concrete colors, directional ops, and object selectors in `expr` into a general lifted skeleton."""
    bindings: dict[str, str] = {}

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            # Lift `const_<c>` or `c<digit>` concrete color arguments to relational color roles!
            if node.startswith("const_") and node[6:].isdigit():
                col = int(node[6:])
                role, _ = infer_color_role_for_constant(train_inputs, [col] * len(train_inputs))
                bindings[COLOR_HOLE] = role if (role and not role.startswith("const_")) else node
                return COLOR_HOLE
            if len(node) == 2 and node[0] == "c" and node[1].isdigit():
                col = int(node[1])
                role, _ = infer_color_role_for_constant(train_inputs, [col] * len(train_inputs))
                bindings[COLOR_HOLE] = role if (role and not role.startswith("const_")) else f"const_{col}"
                return COLOR_HOLE
            if node in ("most_fg", "least_fg", "second_fg", "bg", "sep_color", "hole_fill_color"):
                bindings[COLOR_HOLE] = node
                return COLOR_HOLE
            if node in ("up", "down", "left", "right", "h", "v", "hv", "rot90", "rot180", "rot270"):
                bindings[DIR_HOLE] = node
                return DIR_HOLE
            if node in _OBJ_SELECTORS_ENUM or node == "all_fg":
                bindings[SEL_HOLE] = node
                return SEL_HOLE
            return node

        if isinstance(node, tuple) and node:
            head = str(node[0])
            if head in _DIR_OP_FAMILIES and len(node) == 2:
                fam, dval = _DIR_OP_FAMILIES[head]
                bindings[f"{DIR_HOLE}:{fam}"] = head
                return (f"LIFT_DIR:{fam}", _walk(node[1]))
            if head in _CROP_SEL_OPS and len(node) == 2:
                sval = _CROP_SEL_OPS[head]
                bindings[f"{SEL_HOLE}:crop"] = head
                return ("LIFT_SEL:crop", _walk(node[1]))
            return (head,) + tuple(_walk(ch) for ch in node[1:])
        return node

    lifted = _walk(expr)
    return (lifted, bindings)


def s23_ast_mdl_bits(expr: Any) -> int:
    """Realistic Shannon bit-length accounting for symbolic & parameterized ARC ASTs."""
    if isinstance(expr, str):
        if expr == "x":
            return 2
        if expr in (COLOR_HOLE, DIR_HOLE, SEL_HOLE):
            return 3
        return 5
    if isinstance(expr, tuple) and expr:
        head = str(expr[0])
        head_bits = 7 if head.startswith(("LIFT_DIR:", "LIFT_SEL:")) else 9
        return head_bits + sum(s23_ast_mdl_bits(ch) for ch in expr[1:])
    return 4


def _count_lifted_holes(skeleton: Any) -> int:
    if isinstance(skeleton, str):
        if skeleton in (COLOR_HOLE, DIR_HOLE, SEL_HOLE) or skeleton.startswith(("LIFT_DIR:", "LIFT_SEL:")):
            return 1
        return 0
    if isinstance(skeleton, tuple) and skeleton:
        head_hole = 1 if str(skeleton[0]).startswith(("LIFT_DIR:", "LIFT_SEL:")) else 0
        return head_hole + sum(_count_lifted_holes(ch) for ch in skeleton[1:])
    return 0


def _skeleton_depth(skeleton: Any) -> int:
    if isinstance(skeleton, tuple) and skeleton:
        return 1 + max((_skeleton_depth(ch) for ch in skeleton[1:]), default=0)
    return 0


def _is_s23_composable_ast(expr: Any) -> bool:
    if expr == "x":
        return True
    if not isinstance(expr, tuple) or not expr:
        return False
    op = str(expr[0])
    if len(expr) == 2 and (op in PRIMITIVE_UNARY_BY_NAME or op in _S23_UNARY_BY_NAME):
        return _is_s23_composable_ast(expr[1])
    if len(expr) == 3 and op in PRIMITIVE_BINARY_BY_NAME:
        return _is_s23_composable_ast(expr[1]) and _is_s23_composable_ast(expr[2])
    return False


def expand_lifted_dsl_skeleton(skeleton: Any, max_instances: int = 12) -> list[Any]:
    """Expand a lifted composable DSL skeleton (`LIFT_DIR:*`, `LIFT_SEL:crop`) into concrete executable DSL ASTs."""
    def _expand(node: Any) -> list[Any]:
        if not isinstance(node, tuple) or not node:
            return [node]
        head = str(node[0])
        child_lists = [_expand(ch) for ch in node[1:]]
        # Cartesian product capped
        combos: list[tuple[Any, ...]] = [()]
        for cl in child_lists:
            combos = [prev + (item,) for prev in combos for item in cl[:4]][:max_instances]

        out: list[Any] = []
        if head.startswith("LIFT_DIR:"):
            fam = head.split(":", 1)[1]
            ops = _DIR_FAMILY_INSTANCES.get(fam, ())
            for op in ops:
                for cb in combos:
                    out.append((op,) + cb)
        elif head == "LIFT_SEL:crop":
            for op in ("crop_fg", "crop_largest_obj_4", "crop_smallest_obj_4", "crop_unique_shape_obj", "crop_unique_color_obj", "crop_frame_interior"):
                for cb in combos:
                    out.append((op,) + cb)
        else:
            for cb in combos:
                out.append((head,) + cb)
        return out[:max_instances]

    cands = _expand(skeleton)
    return [c for c in cands if _is_s23_composable_ast(c)]


@dataclass(frozen=True)
class LiftedArcMacro:
    """An argument-lifted macro `LiftedArcMacro(#color_role, #dir, #selector)` induced strictly on ARC train."""

    name: str
    skeleton: Any
    hole_tags: tuple[str, ...]
    executable_dsl_instances: tuple[Any, ...]
    observed_bindings: tuple[tuple[tuple[str, str], ...], ...]
    support_count: int
    mdl_gain_bits: int
    mdl_cost_bits: int
    train_gen_precision: float
    size_factor: str
    spatial_factor: str
    prototype_hv: int


class ArgumentLiftedWakeSleepLibrary:
    """Argument-Lifted Wake-Sleep Macro Learner & Generalization-Calibrated Prior Store."""

    def __init__(self) -> None:
        self._frozen: bool = False
        self.macros: list[LiftedArcMacro] = []
        self._records: list[tuple[str, Any, Any, dict[str, str], str, int, bool]] = []
        # (task_id, raw_expr, lifted_skeleton, bindings, family, delta_hv, gen_ok)
        self._family_trials: Counter[str] = Counter()
        self._family_successes: Counter[str] = Counter()
        self._skeleton_gen_hits: Counter[Any] = Counter()
        self._skeleton_gen_total: Counter[Any] = Counter()
        self._op_bundles: dict[str, BitSlicedBundle10240] = {}
        self._op_prototypes: dict[str, int] = {}
        self._op_counts: Counter[str] = Counter()
        self.before_mdl_bits: int = 0
        self.after_mdl_bits: int = 0
        self.compression_ratio: float = 1.0
        self._init_op_priors()

    def _init_op_priors(self) -> None:
        for spec in PRIMITIVE_UNARY_BY_NAME.values():
            bd = BitSlicedBundle10240()
            bd.add(RESONATOR_CODEBOOKS["size"][spec.size_factor], 2)
            bd.add(RESONATOR_CODEBOOKS["color"][spec.color_factor], 2)
            bd.add(RESONATOR_CODEBOOKS["spatial"][spec.spatial_factor], 2)
            bd.add(hv10240_of(f"s23_op:{spec.name}"), 1)
            self._op_bundles[spec.name] = bd
            self._op_prototypes[spec.name] = bd.binary()

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Immutably lock the library prior to zero-shot evaluation."""
        for name, bd in self._op_bundles.items():
            self._op_prototypes[name] = bd.binary()
        self._frozen = True

    def _guard_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("ArgumentLiftedWakeSleepLibrary is frozen: zero eval updates allowed!")

    def record_training_solve(
        self,
        task_id: str,
        expr: Any,
        family: str,
        train_inputs: Sequence[Grid],
        task_delta_hv: int,
        generalized_on_train_test: bool,
    ) -> None:
        """Record a 0-train-error solved program strictly from the 400-task ARC training split."""
        self._guard_mutable()
        skeleton, bindings = lift_program_ast(expr, train_inputs)
        self._records.append((task_id, expr, skeleton, bindings, family, task_delta_hv, generalized_on_train_test))
        self._family_trials[family] += 1
        if generalized_on_train_test:
            self._family_successes[family] += 1
            self._skeleton_gen_hits[skeleton] += 1
        self._skeleton_gen_total[skeleton] += 1

        # Update BSC operator prototypes for base primitives appearing inside verified training programs
        stack = [expr]
        while stack:
            cur = stack.pop()
            if isinstance(cur, tuple) and cur:
                op = str(cur[0])
                if op in self._op_bundles and generalized_on_train_test:
                    self._op_bundles[op].add(task_delta_hv, 3)
                    self._op_counts[op] += 1
                stack.extend(cur[1:])

    def get_family_mdl_adjustment(self, family: str) -> float:
        """Return Sleep-calibrated MDL bit bonus/penalty learned strictly from training generalization."""
        trials = self._family_trials.get(family, 0)
        if trials < 2:
            return 0.0
        succ = self._family_successes.get(family, 0)
        # Laplace-smoothed empirical generalization precision on training split
        prec = (succ + 1.0) / (trials + 2.0)
        # Reward high-precision relational families by up to -2.5 MDL bits, penalize brittle ones by +2.0 bits
        return round((0.75 - prec) * 4.0, 3)

    def get_skeleton_bonus(self, expr: Any, train_inputs: Sequence[Grid]) -> float:
        """Reward candidate expressions whose argument-lifted skeleton generalized across multiple train tasks."""
        skel, _ = lift_program_ast(expr, train_inputs)
        hits = self._skeleton_gen_hits.get(skel, 0)
        if hits <= 0:
            return 0.0
        return min(2.5, 0.75 * hits)

    def rank_macros_for_task(
        self,
        task_delta_hv: int,
        size_relation: str,
        spatial_hint: str,
    ) -> list[LiftedArcMacro]:
        scored: list[tuple[int, LiftedArcMacro]] = []
        for m in self.macros:
            bonus = 0
            if m.size_factor == size_relation:
                bonus += 15_000
            if m.spatial_factor == spatial_hint:
                bonus += 12_000
            sim = sim_q16_10240(task_delta_hv, m.prototype_hv)
            gen_b = int(m.train_gen_precision * 6_000)
            scored.append((bonus + sim + gen_b + m.mdl_gain_bits * 200, m))
        scored.sort(key=lambda x: (-x[0], x[1].name))
        return [m for _, m in scored]

    def sleep_compress(self, *, max_macros: int = 24, min_support: int = 2) -> dict[str, Any]:
        """Induce `LiftedArcMacro(#color_role, #dir, #selector)` schemas by exact MDL compression gain."""
        self._guard_mutable()
        if not self._records:
            self.before_mdl_bits = 0
            self.after_mdl_bits = 0
            self.compression_ratio = 1.0
            return {
                "recorded_solves": 0,
                "invented_lifted_macros": 0,
                "executable_dsl_macros": 0,
                "object_or_panel_lifted_macros": 0,
                "before_mdl_bits": 0,
                "after_mdl_bits": 0,
                "compression_ratio": 1.0,
            }

        before_bits = sum(max(10, s23_ast_mdl_bits(rec[1])) for rec in self._records)
        by_skeleton: dict[Any, list[int]] = defaultdict(list)
        for idx, (_tid, _raw, skel, _bind, _fam, _hv, _gok) in enumerate(self._records):
            # Keep multi-step lifted pipelines (depth >= 2) or parameterized object/panel lifted rules with >= 1 hole
            if _skeleton_depth(skel) >= 2 or _count_lifted_holes(skel) >= 1:
                # Exclude single-step identity/trivial wrappers without holes
                if skel not in ("x", ("LIFT_DIR:d4_rot", "x"), ("LIFT_DIR:d4_flip", "x")):
                    by_skeleton[skel].append(idx)

        candidates: list[tuple[int, Any, list[int]]] = []
        for skel, idxs in by_skeleton.items():
            # Count distinct training tasks supporting this lifted skeleton
            distinct_tids = {self._records[i][0] for i in idxs}
            if len(distinct_tids) < min_support:
                continue
            raw_sum = sum(max(10, s23_ast_mdl_bits(self._records[i][1])) for i in idxs)
            def_bits = max(10, s23_ast_mdl_bits(skel) - 2)
            hole_n = _count_lifted_holes(skel)
            # Calling a 24-macro table entry costs 4 bits + 2 bits per lifted hole argument
            call_cost = 4 + 2 * min(3, hole_n)
            after_sum = def_bits + len(idxs) * call_cost
            gain = raw_sum - after_sum
            if gain > 0:
                candidates.append((gain, skel, idxs))

        candidates.sort(key=lambda x: (-x[0], -len(x[2]), repr(x[1])))
        self.macros = []
        used_record_idxs: set[int] = set()
        total_saved = 0

        for m_idx, (_raw_gain, skel, idxs) in enumerate(candidates):
            if len(self.macros) >= max_macros:
                break
            active_idxs = [i for i in idxs if i not in used_record_idxs]
            distinct_tids = {self._records[i][0] for i in active_idxs}
            if len(distinct_tids) < min_support:
                continue
            raw_sum = sum(max(10, s23_ast_mdl_bits(self._records[i][1])) for i in active_idxs)
            def_bits = max(10, s23_ast_mdl_bits(skel) - 2)
            hole_n = _count_lifted_holes(skel)
            call_cost = 4 + 2 * min(3, hole_n)
            gain = raw_sum - (def_bits + len(active_idxs) * call_cost)
            if gain <= 0:
                continue

            used_record_idxs.update(active_idxs)
            total_saved += gain

            # Extract hole tags, bindings, prototype HV, and empirical train generalization precision
            hole_tags: list[str] = []
            s_repr = repr(skel)
            if COLOR_HOLE in s_repr:
                hole_tags.append(COLOR_HOLE)
            if DIR_HOLE in s_repr or "LIFT_DIR:" in s_repr:
                hole_tags.append(DIR_HOLE)
            if SEL_HOLE in s_repr or "LIFT_SEL:" in s_repr:
                hole_tags.append(SEL_HOLE)

            obs_binds = tuple(
                dict.fromkeys(
                    tuple(sorted(self._records[i][3].items())) for i in active_idxs if self._records[i][3]
                )
            )[:12]
            gen_ok_cnt = sum(1 for i in active_idxs if self._records[i][6])
            gen_prec = round(gen_ok_cnt / max(1, len(active_idxs)), 4)

            # Unwrap outer color wrapper if present to obtain executable composable DSL instances
            core_skel = skel
            if isinstance(core_skel, tuple) and core_skel and core_skel[0] in ("itl_color_map", "itl_delta_paint"):
                core_skel = core_skel[1]
            exec_insts = tuple(expand_lifted_dsl_skeleton(core_skel, max_instances=10))

            sf, spf = _infer_lifted_factors(skel)
            bd = BitSlicedBundle10240()
            bd.add(RESONATOR_CODEBOOKS["size"].get(sf, hv10240_of(f"sf:{sf}")), 2)
            bd.add(RESONATOR_CODEBOOKS["spatial"].get(spf, hv10240_of(f"spf:{spf}")), 2)
            for i in active_idxs:
                bd.add(self._records[i][5], 3)

            self.macros.append(
                LiftedArcMacro(
                    name=f"lifted_macro_{m_idx:02d}",
                    skeleton=skel,
                    hole_tags=tuple(hole_tags),
                    executable_dsl_instances=exec_insts,
                    observed_bindings=obs_binds,
                    support_count=len(distinct_tids),
                    mdl_gain_bits=gain,
                    mdl_cost_bits=call_cost,
                    train_gen_precision=gen_prec,
                    size_factor=sf,
                    spatial_factor=spf,
                    prototype_hv=bd.binary(),
                )
            )

        self.before_mdl_bits = before_bits
        self.after_mdl_bits = max(1, before_bits - total_saved)
        self.compression_ratio = round(self.after_mdl_bits / max(1, self.before_mdl_bits), 4)

        return {
            "recorded_solves": len(self._records),
            "invented_lifted_macros": len(self.macros),
            "executable_dsl_macros": sum(1 for m in self.macros if m.executable_dsl_instances),
            "object_or_panel_lifted_macros": sum(1 for m in self.macros if not m.executable_dsl_instances),
            "before_mdl_bits": self.before_mdl_bits,
            "after_mdl_bits": self.after_mdl_bits,
            "compression_ratio": self.compression_ratio,
        }

    def summary_dict(self) -> dict[str, Any]:
        return {
            "frozen": self._frozen,
            "recorded_training_solves": len(self._records),
            "invented_lifted_macros": len(self.macros),
            "executable_dsl_macros": sum(1 for m in self.macros if m.executable_dsl_instances),
            "object_or_panel_lifted_macros": sum(1 for m in self.macros if not m.executable_dsl_instances),
            "before_mdl_bits": self.before_mdl_bits,
            "after_mdl_bits": self.after_mdl_bits,
            "compression_ratio": self.compression_ratio,
            "family_generalization_priors": {
                fam: {
                    "trials": self._family_trials[fam],
                    "generalized": self._family_successes[fam],
                    "mdl_adj_bits": self.get_family_mdl_adjustment(fam),
                }
                for fam in sorted(self._family_trials.keys())
            },
            "top_lifted_macros": [
                {
                    "name": m.name,
                    "skeleton": repr(m.skeleton),
                    "holes": list(m.hole_tags),
                    "support_count": m.support_count,
                    "mdl_gain_bits": m.mdl_gain_bits,
                    "train_gen_precision": m.train_gen_precision,
                    "exec_instances": len(m.executable_dsl_instances),
                }
                for m in self.macros[:14]
            ],
        }


def _infer_lifted_factors(skel: Any) -> tuple[str, str]:
    s = repr(skel)
    if "panel" in s or "split" in s:
        return ("crop_smaller", "panel_partition")
    if "canvas" in s or "crop" in s or "LIFT_SEL:crop" in s:
        return ("crop_smaller", "object_filter_crop")
    if "gravity" in s or "slide" in s:
        return ("same_shape", "object_motion_gravity")
    if "sym" in s or "mirror" in s:
        return ("same_shape", "symmetry_complete")
    if "ray" in s or "bridge" in s or "extrude" in s:
        return ("same_shape", "cellular_line_fill")
    if "obj_" in s or "hole" in s:
        return ("same_shape", "object_recolor_topo")
    return ("same_shape", "geometric_d4")


def eval_dsl_instance_fast(expr: Any, g: Grid) -> Grid | None:
    if expr == "x":
        return g
    if not isinstance(expr, tuple) or not expr:
        return None
    op = str(expr[0])
    if len(expr) == 2:
        sub = eval_dsl_instance_fast(expr[1], g)
        if sub is None:
            return None
        if op in _S23_UNARY_BY_NAME:
            return _S23_UNARY_BY_NAME[op](sub)
        spec = PRIMITIVE_UNARY_BY_NAME.get(op)
        return spec.fn(sub) if spec is not None else None
    if len(expr) == 3:
        a = eval_dsl_instance_fast(expr[1], g)
        b = eval_dsl_instance_fast(expr[2], g)
        if a is None or b is None:
            return None
        bspec = PRIMITIVE_BINARY_BY_NAME.get(op)
        return bspec.fn(a, b) if bspec is not None else None
    return eval_composable_ast(expr, g)
