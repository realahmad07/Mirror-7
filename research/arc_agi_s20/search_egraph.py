"""Bottom-Up + Resonator-Guided Compositional Search with Quotient E-Graph Observational Equivalence.

Directly integrates Mirror 7's CPU-native organs (`mirror_crystal.quotient_egraph_resonator`):
- `QuotientEGraph`: interns candidate S-expressions, unions observationally equivalent programs
  (identical output tuples across ALL training demos) into 1 canonical shortest-MDL e-class, and
  computes canonical QE-HDC projections (`project_eclass_hv`).
- `BitSlicedStochasticResonator`: factorizes the task's 10,240-bit bound delta composite into
  `(size_factor, color_factor, spatial_factor)` to prioritize relevant DSL operators and macros.
- `sim_q16_10240`: integer fixed-point BSC similarity ranking against learned operator/macro prototypes.
- Strict RDC 0-pixel-error refutation across 100% of training demonstrations + Pass@1 / Pass@2 selection.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedStochasticResonator,
    QuotientEGraph,
    sim_q16_10240,
)
from research.arc_agi_s20.contracts import (
    ArcTask,
    Grid,
    TaskPrediction,
    grid_key,
    grid_shape,
    is_valid_grid,
    pixel_accuracy,
)
from research.arc_agi_s20.dsl import (
    PRIMITIVE_BINARY_OPS,
    PRIMITIVE_UNARY_OPS,
    InducedProgram,
    UnaryOpSpec,
    induce_color_postprocess,
    op_identity,
    run_all_itl_inducers,
    verify_zero_error,
)
from research.arc_agi_s20.perception import (
    RESONATOR_CODEBOOKS,
    TaskVisualProfile,
    profile_arc_task,
)
from research.arc_agi_s20.wake_sleep import (
    INPUT_VAR,
    LearnedMacro,
    WakeSleepLibrary,
    ast_mdl_bits,
)


@dataclass(frozen=True)
class SolverConfig:
    """Controlled configuration enabling exact ablation toggles under identical budgets."""

    name: str = "full"
    use_oe_egraph: bool = True
    use_wake_sleep_library: bool = True
    use_resonator_ranking: bool = True
    use_itl_inducers: bool = True
    use_binary_combinators: bool = True
    max_depth: int = 3
    max_evals: int = 480
    depth2_frontier_cap: int = 18
    depth2_op_cap: int = 20
    depth3_frontier_cap: int = 8
    depth3_op_cap: int = 12
    post_solve_extra_evals: int = 64
    max_verified_solutions: int = 6


@dataclass
class _FrontierNode:
    expr: Any
    fn: Callable[[Grid], Grid | None]
    outputs: tuple[Grid, ...]
    obs_signature: tuple[bytes, ...]
    eclass_id: int
    mdl_bits: int
    depth: int
    score: int
    used_macro: bool = False


def _fast_valid_grid(g: Grid | None) -> bool:
    if g is None or not g:
        return False
    h = len(g)
    if h > 30:
        return False
    w = len(g[0])
    return 0 < w <= 30


def _eval_on_train(fn: Callable[[Grid], Grid | None], inputs: Sequence[Grid]) -> tuple[Grid, ...] | None:
    outs: list[Grid] = []
    for g in inputs:
        try:
            res = fn(g)
        except Exception:
            return None
        if not _fast_valid_grid(res):
            return None
        assert res is not None
        outs.append(res)
    return tuple(outs)


def _residual_shape_relation(cur_outs: Sequence[Grid], targets: Sequence[Grid]) -> str:
    """Determine residual shape transition needed from intermediate node outputs to target outputs."""
    c_shapes = [grid_shape(g) for g in cur_outs]
    t_shapes = [grid_shape(g) for g in targets]
    if all(a == b for a, b in zip(c_shapes, t_shapes)):
        return "same_shape"
    if all(ch == tw and cw == th for (ch, cw), (th, tw) in zip(c_shapes, t_shapes)):
        return "transposed"
    if all(th % ch == 0 and tw % cw == 0 and (th > ch or tw > cw) for (ch, cw), (th, tw) in zip(c_shapes, t_shapes)):
        return "scale_up"
    if all(ch % th == 0 and cw % tw == 0 and (ch > th or cw > tw) for (ch, cw), (th, tw) in zip(c_shapes, t_shapes)):
        return "scale_down"
    if all(th <= ch and tw <= cw for (ch, cw), (th, tw) in zip(c_shapes, t_shapes)):
        return "crop_smaller"
    if all(th >= ch and tw >= cw for (ch, cw), (th, tw) in zip(c_shapes, t_shapes)):
        return "expand_larger"
    return "other"


def _select_stage2_ops(
    node_outs: Sequence[Grid],
    targets: Sequence[Grid],
    ranked_ops: Sequence[tuple[int, UnaryOpSpec]],
    cap: int,
    *,
    use_resonator: bool,
) -> list[UnaryOpSpec]:
    """Goal-directed residual routing: pick Depth-2 ops matching the residual shape transition."""
    if not use_resonator:
        return [op for _, op in ranked_ops[:cap]]
    rel = _residual_shape_relation(node_outs, targets)
    preferred: list[UnaryOpSpec] = []
    rest: list[UnaryOpSpec] = []
    for _sc, op in ranked_ops:
        if rel == "transposed" and op.name in ("rot90", "rot270", "transpose", "anti_transpose"):
            preferred.append(op)
        elif rel == "same_shape" and op.size_factor == "same_shape":
            preferred.append(op)
        elif rel == "scale_up" and op.size_factor in ("scale_up", "expand_larger"):
            preferred.append(op)
        elif rel == "scale_down" and op.size_factor in ("scale_down", "crop_smaller"):
            preferred.append(op)
        elif rel == "crop_smaller" and op.size_factor in ("crop_smaller", "scale_down", "const_out"):
            preferred.append(op)
        elif rel == "expand_larger" and op.size_factor in ("scale_up", "expand_larger"):
            preferred.append(op)
        else:
            rest.append(op)
    return (preferred + rest)[:cap]


def _obs_sig(grids: Sequence[Grid]) -> tuple[bytes, ...]:
    return tuple(grid_key(g) for g in grids)


def _rank_unary_ops(
    ops: Sequence[UnaryOpSpec],
    profile: TaskVisualProfile,
    library: WakeSleepLibrary | None,
    *,
    use_resonator: bool,
    use_learned_protos: bool,
    resonator_factors: tuple[str, ...],
) -> list[tuple[int, UnaryOpSpec]]:
    """Rank DSL unary primitives via BitSlicedStochasticResonator factors + 10,240-bit BSC similarity."""
    if not use_resonator:
        # Unguided deterministic alphabetical order (clean ablation baseline!)
        ordered = sorted(ops, key=lambda o: o.name)
        return [(0, op) for op in ordered]

    res_size = resonator_factors[0] if len(resonator_factors) > 0 else profile.size_relation
    res_color = resonator_factors[1] if len(resonator_factors) > 1 else profile.color_relation
    res_spatial = resonator_factors[2] if len(resonator_factors) > 2 else profile.spatial_hint

    scored: list[tuple[int, UnaryOpSpec]] = []
    for op in ops:
        bonus = 0
        if op.size_factor == res_size:
            bonus += 18_000
        elif res_size == "const_out" and op.size_factor in ("crop_smaller", "scale_down"):
            bonus += 10_000
        elif res_size == "scale_down" and op.size_factor == "crop_smaller":
            bonus += 8_000

        if op.color_factor == res_color:
            bonus += 7_000
        if op.spatial_factor == res_spatial:
            bonus += 16_000

        # Learned 10,240-bit BSC prototype similarity + empirical Wake-Sleep recognition prior
        if library is not None and use_learned_protos:
            proto_hv = library.get_op_prototype_hv(op.name)
            bonus += library.get_op_prior_bonus(op.name)
        else:
            proto_hv = (
                RESONATOR_CODEBOOKS["size"][op.size_factor]
                ^ RESONATOR_CODEBOOKS["color"][op.color_factor]
                ^ RESONATOR_CODEBOOKS["spatial"][op.spatial_factor]
            )
        bsc_sim = sim_q16_10240(profile.task_delta_hv, proto_hv)
        total = bonus + bsc_sim - op.mdl_bits * 200
        scored.append((total, op))

    scored.sort(key=lambda item: (-item[0], item[1].mdl_bits, item[1].name))
    return scored


def _rank_macros(
    macros: Sequence[LearnedMacro],
    profile: TaskVisualProfile,
    *,
    use_resonator: bool,
    resonator_factors: tuple[str, ...],
) -> list[tuple[int, LearnedMacro]]:
    if not use_resonator:
        return [(0, m) for m in sorted(macros, key=lambda x: x.name)]
    res_size = resonator_factors[0] if len(resonator_factors) > 0 else profile.size_relation
    res_spatial = resonator_factors[2] if len(resonator_factors) > 2 else profile.spatial_hint
    scored: list[tuple[int, LearnedMacro]] = []
    for m in macros:
        bonus = 0
        if m.size_factor == res_size:
            bonus += 14_000
        if m.spatial_factor == res_spatial:
            bonus += 14_000
        bsc_sim = sim_q16_10240(profile.task_delta_hv, m.prototype_hv)
        total = bonus + bsc_sim + m.mdl_gain_bits * 400 + m.support_count * 300
        scored.append((total, m))
    scored.sort(key=lambda item: (-item[0], item[1].name))
    return scored


def _candidate_closeness(outs: Sequence[Grid], targets: Sequence[Grid]) -> int:
    """Fast integer heuristic score for Depth-2 frontier prioritization (zero target leakage!)."""
    score = 0
    for o, t in zip(outs, targets):
        oh, ow = grid_shape(o)
        th, tw = grid_shape(t)
        if (oh, ow) == (th, tw):
            score += 2000 + int(pixel_accuracy(o, t) * 4000)
        elif oh >= th and ow >= tw:
            score += 400
    return score // max(1, len(outs))


class QuotientResonantArcSolver:
    """Mirror 7 Stage S20 Non-Neural ARC-AGI-1 Visual Learner."""

    def __init__(
        self,
        config: SolverConfig | None = None,
        library: WakeSleepLibrary | None = None,
    ) -> None:
        self.config = config or SolverConfig()
        self.library = library
        self._resonator = BitSlicedStochasticResonator(RESONATOR_CODEBOOKS, seed=7)

    def solve_task(
        self,
        task: ArcTask,
        *,
        record_for_wake_sleep: bool = False,
    ) -> TaskPrediction:
        """Synthesize & RDC-verify programs on training pairs, then predict unseen test pairs."""
        t0 = time.perf_counter()
        cfg = self.config
        train_inputs = tuple(p.input for p in task.train)
        train_targets = tuple(p.output for p in task.train if p.output is not None)
        target_sig = _obs_sig(train_targets)

        profile, pair_scenes = profile_arc_task(task)

        # 1. Resonator factorization of bound 10,240-bit task factor composite
        if cfg.use_resonator_ranking:
            rf = self._resonator.factorize(
                profile.factor_composite_hv,
                max_iters=16,
                restarts=2,
                accept_q16=32_000,
            )
            resonator_factors = rf.factors if rf.converged else (
                profile.size_relation,
                profile.color_relation,
                profile.spatial_hint,
            )
        else:
            resonator_factors = ()

        # 2. Initialize Quotient E-Graph for Observational Equivalence (QE-OE)
        egraph = QuotientEGraph()
        obs_to_eclass: dict[tuple[bytes, ...], int] = {}
        obs_to_node: dict[tuple[bytes, ...], _FrontierNode] = {}
        eclasses_merged = 0
        evals_used = 0

        root_eid = egraph.add_expr(INPUT_VAR)
        root_sig = _obs_sig(train_inputs)
        root_node = _FrontierNode(
            expr=INPUT_VAR,
            fn=op_identity,
            outputs=train_inputs,
            obs_signature=root_sig,
            eclass_id=root_eid,
            mdl_bits=2,
            depth=0,
            score=1000,
        )
        if cfg.use_oe_egraph:
            obs_to_eclass[root_sig] = root_eid
            obs_to_node[root_sig] = root_node

        verified: list[InducedProgram] = []
        seen_exprs: set[str] = set()
        distinct_test_sigs: set[tuple[bytes, ...]] = set()
        valid_candidates: list[tuple[InducedProgram, tuple[Grid, ...], tuple[bytes, ...]]] = []
        first_solve_eval: int | None = None

        def _add_verified(prog: InducedProgram) -> None:
            nonlocal first_solve_eval
            r = repr(prog.expr)
            if r in seen_exprs:
                return
            seen_exprs.add(r)
            verified.append(prog)
            t_outs: list[Grid] = []
            for tp in task.test:
                try:
                    out = prog.fn(tp.input)
                except Exception:
                    return
                if out is None or not is_valid_grid(out):
                    return
                t_outs.append(out)
            t_tuple = tuple(t_outs)
            tsig = _obs_sig(t_tuple)
            distinct_test_sigs.add(tsig)
            valid_candidates.append((prog, t_tuple, tsig))
            if first_solve_eval is None:
                first_solve_eval = evals_used

        def _distinct_test_predictions() -> int:
            return len(distinct_test_sigs)

        def _should_stop_search() -> bool:
            if evals_used >= cfg.max_evals:
                return True
            if _distinct_test_predictions() >= 2 and len(verified) >= 2:
                return True
            if first_solve_eval is not None and (evals_used - first_solve_eval) >= cfg.post_solve_extra_evals:
                return True
            return False

        def _register_candidate(
            expr: Any,
            fn: Callable[[Grid], Grid | None],
            mdl_bits: int,
            depth: int,
            prior_score: int,
            *,
            used_macro: bool = False,
            allow_color_itl: bool = True,
            precomputed_outs: tuple[Grid, ...] | None = None,
        ) -> _FrontierNode | None:
            nonlocal evals_used, eclasses_merged
            if evals_used >= cfg.max_evals:
                return None
            evals_used += 1
            outs = precomputed_outs if precomputed_outs is not None else _eval_on_train(fn, train_inputs)
            if outs is None:
                return None
            sig = _obs_sig(outs)

            # Exact 0-pixel-error RDC match!
            if sig == target_sig:
                _add_verified(
                    InducedProgram(
                        expr=expr,
                        fn=fn,
                        mdl_bits=mdl_bits,
                        family="qe_oe_dsl",
                        used_macro=used_macro,
                    )
                )
            elif allow_color_itl and cfg.use_itl_inducers:
                # ITL color-map / dynamic color-role / delta-paint post-processor
                for cp in induce_color_postprocess(
                    expr,
                    fn,
                    outs,
                    task,
                    mdl_bits,
                    used_macro=used_macro,
                ):
                    _add_verified(cp)

            # Quotient E-Graph Observational Equivalence (QE-OE) merging & pruning
            eid = egraph.add_expr(expr)
            if cfg.use_oe_egraph:
                existing_eid = obs_to_eclass.get(sig)
                if existing_eid is not None:
                    egraph.union(eid, existing_eid)
                    eclasses_merged += 1
                    prev_node = obs_to_node[sig]
                    if mdl_bits < prev_node.mdl_bits:
                        # Update canonical representative IN-PLACE so frontier always expands shortest-MDL expr!
                        prev_node.expr = expr
                        prev_node.fn = fn
                        prev_node.mdl_bits = mdl_bits
                        prev_node.eclass_id = egraph.find(existing_eid)
                        prev_node.score = max(prior_score, prev_node.score)
                        prev_node.used_macro = used_macro
                    return None  # Pruned: observationally equivalent to an existing e-class!
                obs_to_eclass[sig] = eid
                closeness = _candidate_closeness(outs, train_targets)
                node = _FrontierNode(
                    expr=expr,
                    fn=fn,
                    outputs=outs,
                    obs_signature=sig,
                    eclass_id=eid,
                    mdl_bits=mdl_bits,
                    depth=depth,
                    score=prior_score + closeness,
                    used_macro=used_macro,
                )
                obs_to_node[sig] = node
                return node
            else:
                closeness = _candidate_closeness(outs, train_targets) if cfg.use_resonator_ranking else 0
                return _FrontierNode(
                    expr=expr,
                    fn=fn,
                    outputs=outs,
                    obs_signature=sig,
                    eclass_id=eid,
                    mdl_bits=mdl_bits,
                    depth=depth,
                    score=prior_score + closeness,
                    used_macro=used_macro,
                )

        # Check identity + ITL color map on raw input first
        if root_sig == target_sig:
            _add_verified(InducedProgram(INPUT_VAR, op_identity, 2, "identity"))
        elif cfg.use_itl_inducers:
            for cp in induce_color_postprocess(INPUT_VAR, op_identity, train_inputs, task, 2):
                _add_verified(cp)

        # 3. Rank base unary ops via Resonator + BSC prototypes
        ranked_ops = _rank_unary_ops(
            PRIMITIVE_UNARY_OPS,
            profile,
            self.library,
            use_resonator=cfg.use_resonator_ranking,
            use_learned_protos=cfg.use_wake_sleep_library,
            resonator_factors=resonator_factors,
        )

        depth1_frontier: list[_FrontierNode] = []

        # 4. Wake-Sleep Learned Macros (evaluated early as compressed depth-1 primitives!)
        if cfg.use_wake_sleep_library and self.library is not None and self.library.macros:
            ranked_macros = _rank_macros(
                self.library.macros,
                profile,
                use_resonator=cfg.use_resonator_ranking,
                resonator_factors=resonator_factors,
            )
            top_inner_ops = [op for _, op in ranked_ops[:12]]
            for m_score, macro in ranked_macros:
                if evals_used >= cfg.max_evals or len(verified) >= cfg.max_verified_solutions:
                    break
                # Unwrap outer ITL color/delta wrapper if macro was mined around one
                exec_body = macro.body
                if isinstance(exec_body, tuple) and exec_body and exec_body[0] in ("itl_color_map", "itl_delta_paint"):
                    exec_body = exec_body[1]
                if macro.kind == "closed_pipeline":
                    if not isinstance(exec_body, tuple):
                        continue
                    from research.arc_agi_s20.wake_sleep import eval_composable_ast as _eval_ast, is_composable_ast as _is_comp
                    if not _is_comp(exec_body):
                        continue

                    def _m_fn(g: Grid, _b=exec_body) -> Grid | None:
                        return _eval_ast(_b, g)

                    node = _register_candidate(
                        exec_body,
                        _m_fn,
                        macro.mdl_cost_bits,
                        depth=1,
                        prior_score=m_score,
                        used_macro=True,
                    )
                    if node is not None:
                        depth1_frontier.append(node)
                elif macro.kind == "stitch_hole":
                    from research.arc_agi_s20.wake_sleep import (
                        HOLE_TOKEN as _HT,
                        eval_composable_ast as _eval_ast,
                        is_composable_ast as _is_comp,
                        substitute_hole as _sub_hole,
                    )
                    if exec_body == _HT or not _is_comp(exec_body):
                        continue
                    for inner_op in top_inner_ops[:8]:
                        if evals_used >= cfg.max_evals or len(verified) >= cfg.max_verified_solutions:
                            break
                        full_expr = _sub_hole(exec_body, (inner_op.name, INPUT_VAR))

                        def _h_fn(g: Grid, _ex=full_expr) -> Grid | None:
                            return _eval_ast(_ex, g)

                        node = _register_candidate(
                            full_expr,
                            _h_fn,
                            macro.mdl_cost_bits + inner_op.mdl_bits,
                            depth=1,
                            prior_score=m_score,
                            used_macro=True,
                        )
                        if node is not None:
                            depth1_frontier.append(node)

        # 5. Depth-1 Base Primitive Evaluation
        for op_score, spec in ranked_ops:
            if _should_stop_search():
                break
            node = _register_candidate(
                (spec.name, INPUT_VAR),
                spec.fn,
                spec.mdl_bits + 2,
                depth=1,
                prior_score=op_score,
            )
            if node is not None:
                depth1_frontier.append(node)

        # 6. ITL Anti-Unification Parameterized Rule Inducers (Symmetry, Periodic, Object/1-WL/SSP, Cellular/Ray)
        if cfg.use_itl_inducers and not _should_stop_search():
            for itl_prog in run_all_itl_inducers(task, profile, pair_scenes):
                _add_verified(itl_prog)

        # 7. Depth-2 & Depth-3 Bottom-Up Compositional QE-OE Search
        depth2_frontier: list[_FrontierNode] = []
        if cfg.max_depth >= 2 and not _should_stop_search():
            if cfg.use_resonator_ranking:
                depth1_frontier.sort(key=lambda n: (-n.score, n.mdl_bits, repr(n.expr)))
                must_keep = [
                    n for n in depth1_frontier
                    if isinstance(n.expr, tuple) and n.expr[0] in ("crop_fg", "crop_nonzero", "crop_largest_obj_4", "panels_overlay")
                ]
                seen_ids = {id(n) for n in must_keep}
                rest_f = [n for n in depth1_frontier if id(n) not in seen_ids]
                active_frontier = (must_keep + rest_f)[: cfg.depth2_frontier_cap]
            else:
                active_frontier = depth1_frontier[: cfg.depth2_frontier_cap]

            # 7a. Binary combinators: (node, 'x') AND same-shape pairs (node_a, node_b)
            if cfg.use_binary_combinators:
                for node in active_frontier[:8]:
                    if _should_stop_search():
                        break
                    for bspec in PRIMITIVE_BINARY_OPS:
                        if _should_stop_search():
                            break
                        pre_b: list[Grid] = []
                        ok_b = True
                        for a_out, x_in in zip(node.outputs, train_inputs):
                            res = bspec.fn(a_out, x_in)
                            if not _fast_valid_grid(res):
                                ok_b = False
                                break
                            assert res is not None
                            pre_b.append(res)
                        if not ok_b:
                            evals_used += 1
                            continue
                        b_expr = (bspec.name, node.expr, INPUT_VAR)

                        def _make_bin(bfn=bspec.fn, nfn=node.fn) -> Callable[[Grid], Grid | None]:
                            def _f(g: Grid) -> Grid | None:
                                a = nfn(g)
                                return bfn(a, g) if a is not None else None
                            return _f

                        bnode = _register_candidate(
                            b_expr,
                            _make_bin(),
                            node.mdl_bits + bspec.mdl_bits,
                            depth=2,
                            prior_score=node.score,
                            used_macro=node.used_macro,
                            precomputed_outs=tuple(pre_b),
                        )
                        if bnode is not None:
                            depth2_frontier.append(bnode)

                # Same-shape frontier pairs
                pair_pool = active_frontier[:5]
                for i in range(len(pair_pool)):
                    if _should_stop_search():
                        break
                    na = pair_pool[i]
                    a_shapes = tuple(grid_shape(g) for g in na.outputs)
                    for j in range(i + 1, len(pair_pool)):
                        if _should_stop_search():
                            break
                        nb = pair_pool[j]
                        if tuple(grid_shape(g) for g in nb.outputs) != a_shapes:
                            continue
                        for bspec in PRIMITIVE_BINARY_OPS[:4]:
                            if _should_stop_search():
                                break
                            pre_p: list[Grid] = []
                            ok_p = True
                            for ga, gb in zip(na.outputs, nb.outputs):
                                res = bspec.fn(ga, gb)
                                if not _fast_valid_grid(res):
                                    ok_p = False
                                    break
                                assert res is not None
                                pre_p.append(res)
                            if not ok_p:
                                evals_used += 1
                                continue
                            p_expr = (bspec.name, na.expr, nb.expr)

                            def _make_pair_bin(bfn=bspec.fn, fa=na.fn, fb=nb.fn) -> Callable[[Grid], Grid | None]:
                                def _f(g: Grid) -> Grid | None:
                                    va, vb = fa(g), fb(g)
                                    return bfn(va, vb) if (va is not None and vb is not None) else None
                                return _f

                            pnode = _register_candidate(
                                p_expr,
                                _make_pair_bin(),
                                na.mdl_bits + nb.mdl_bits + bspec.mdl_bits,
                                depth=2,
                                prior_score=(na.score + nb.score) // 2,
                                used_macro=na.used_macro or nb.used_macro,
                                precomputed_outs=tuple(pre_p),
                            )
                            if pnode is not None:
                                depth2_frontier.append(pnode)

            # 7b. Depth-2 Unary Compositions: op2(node(x)) with residual goal-directed routing
            for node in active_frontier:
                if _should_stop_search():
                    break
                stage2_ops = _select_stage2_ops(
                    node.outputs,
                    train_targets,
                    ranked_ops,
                    cfg.depth2_op_cap,
                    use_resonator=cfg.use_resonator_ranking,
                )
                for spec in stage2_ops:
                    if _should_stop_search():
                        break
                    pre_u: list[Grid] = []
                    ok_u = True
                    for mid in node.outputs:
                        res = spec.fn(mid)
                        if not _fast_valid_grid(res):
                            ok_u = False
                            break
                        assert res is not None
                        pre_u.append(res)
                    if not ok_u:
                        evals_used += 1
                        continue
                    comp_expr = (spec.name, node.expr)

                    def _make_comp(sfn=spec.fn, nfn=node.fn) -> Callable[[Grid], Grid | None]:
                        def _f(g: Grid) -> Grid | None:
                            mid = nfn(g)
                            return sfn(mid) if mid is not None else None
                        return _f

                    cnode = _register_candidate(
                        comp_expr,
                        _make_comp(),
                        node.mdl_bits + spec.mdl_bits,
                        depth=2,
                        prior_score=node.score,
                        used_macro=node.used_macro,
                        precomputed_outs=tuple(pre_u),
                    )
                    if cnode is not None:
                        depth2_frontier.append(cnode)

        # 7c. Depth-3 QE-OE Compositional Expansion (unlocked cleanly when QE-OE prunes duplicates!)
        if cfg.max_depth >= 3 and depth2_frontier and not _should_stop_search():
            if cfg.use_resonator_ranking:
                depth2_frontier.sort(key=lambda n: (-n.score, n.mdl_bits, repr(n.expr)))
            for node2 in depth2_frontier[: cfg.depth3_frontier_cap]:
                if _should_stop_search():
                    break
                stage3_ops = _select_stage2_ops(
                    node2.outputs,
                    train_targets,
                    ranked_ops,
                    cfg.depth3_op_cap,
                    use_resonator=cfg.use_resonator_ranking,
                )
                for spec in stage3_ops:
                    if _should_stop_search():
                        break
                    pre_3: list[Grid] = []
                    ok_3 = True
                    for mid in node2.outputs:
                        res = spec.fn(mid)
                        if not _fast_valid_grid(res):
                            ok_3 = False
                            break
                        assert res is not None
                        pre_3.append(res)
                    if not ok_3:
                        evals_used += 1
                        continue
                    comp3_expr = (spec.name, node2.expr)

                    def _make_comp3(sfn=spec.fn, nfn=node2.fn) -> Callable[[Grid], Grid | None]:
                        def _f(g: Grid) -> Grid | None:
                            mid = nfn(g)
                            return sfn(mid) if mid is not None else None
                        return _f

                    _register_candidate(
                        comp3_expr,
                        _make_comp3(),
                        node2.mdl_bits + spec.mdl_bits,
                        depth=3,
                        prior_score=node2.score,
                        used_macro=node2.used_macro,
                        precomputed_outs=tuple(pre_3),
                    )

        # Finalize Quotient E-Graph congruence closure if any merges occurred
        if cfg.use_oe_egraph and eclasses_merged > 0:
            egraph.rebuild()

        # 8. Rank verified 0-pixel-error solutions by MDL and extract diverse Pass@1 & Pass@2 predictions
        valid_candidates.sort(key=lambda item: (item[0].mdl_bits, ast_mdl_bits(item[0].expr), repr(item[0].expr)))

        prog1: InducedProgram | None = None
        prog2: InducedProgram | None = None
        att1: tuple[Grid | None, ...] = tuple(None for _ in task.test)
        att2: tuple[Grid | None, ...] = tuple(None for _ in task.test)

        if valid_candidates:
            prog1, att1_grids, sig1 = valid_candidates[0]
            att1 = att1_grids
            # Choose lowest-MDL verified program producing a DISTINCT test prediction for Pass@2!
            for cand_prog, cand_grids, cand_sig in valid_candidates[1:]:
                if cand_sig != sig1:
                    prog2 = cand_prog
                    att2 = cand_grids
                    break
            if prog2 is None:
                prog2 = prog1
                att2 = att1

            # Wake-phase recording strictly during training (refused if library is frozen!)
            if record_for_wake_sleep and self.library is not None and not self.library.is_frozen:
                self.library.record_training_solve(task.task_id, prog1.expr, profile.task_delta_hv)

        # 9. Grade against ground truth test outputs (when available)
        n_test = len(task.test)
        exact_pairs_1 = 0
        exact_pairs_2 = 0
        for idx, tp in enumerate(task.test):
            if tp.output is None:
                continue
            p1_ok = att1[idx] is not None and att1[idx] == tp.output
            p2_ok = p1_ok or (att2[idx] is not None and att2[idx] == tp.output)
            if p1_ok:
                exact_pairs_1 += 1
            if p2_ok:
                exact_pairs_2 += 1

        has_truth = n_test > 0 and all(tp.output is not None for tp in task.test)
        pass_at_1 = has_truth and (exact_pairs_1 == n_test)
        pass_at_2 = has_truth and (exact_pairs_2 == n_test)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TaskPrediction(
            task_id=task.task_id,
            attempt_1=att1,
            attempt_2=att2,
            program_1_repr=repr(prog1.expr) if prog1 is not None else "ABSTAIN",
            program_2_repr=repr(prog2.expr) if prog2 is not None else "ABSTAIN",
            program_1_mdl=prog1.mdl_bits if prog1 is not None else -1,
            program_2_mdl=prog2.mdl_bits if prog2 is not None else -1,
            train_exact_1=prog1 is not None,
            train_exact_2=prog2 is not None,
            pass_at_1=pass_at_1,
            pass_at_2=pass_at_2,
            pair_acc_at_1=(exact_pairs_1 / n_test) if has_truth else 0.0,
            pair_acc_at_2=(exact_pairs_2 / n_test) if has_truth else 0.0,
            evals_used=evals_used,
            eclasses_merged=eclasses_merged,
            used_macro=bool((prog1 and prog1.used_macro) or (prog2 and prog2.used_macro)),
            elapsed_ms=round(elapsed_ms, 3),
        )
