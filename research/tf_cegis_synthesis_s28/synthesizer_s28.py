"""Unified Trace-Factored Bidirectional `egglog` CEGIS Synthesizer (`synthesizer_s28.py`).

Unifies all four Stage S28 organs behind `TraceFactoredCEGISSynthesizer`:
  1. `PermissiveCodeCrystal` (`12,000-32,768+` mined Python stdlib + MBPP-train `511..974`
     AST subtrees, comprehensions, E-Stitch hole macros, and pure helper functions indexed
     by `32-byte` `GaloisDescriptor32B` headers),
  2. `compile_liquid_spec` (Liquid Preconditions `phi_pre(x)`, `phi_pre`-valid inline probes,
     prose edge-case contracts, and postcondition modifiers),
  3. `ProbeAugmentedEgglogEGraph` + `bidirectional_witness_join` (`(obs_m, probe_4)` E-graph
     with `>180` algebraic rewrite prunings + Meet-in-the-Middle hash-joins + Forward-Pinned
     `[g(u) for u in L if p(u)]` comprehension witnesses),
  4. `synthesize_from_12_skeletons` + `stun_branch_unify` (12 prefix-contracted higher-order
     algorithmic skeletons + STUN branch set-cover unification),
  5. Precondition-Guarded Disagreement Tournament & Semantic Operator Grounding (eliminating
     S23's `-2` HumanEval precondition regression and cutting 1-example MBPP false positives).

Exposes `TraceFactoredCEGISSynthesizer.synthesize(spec)` and `.synthesize_angelic_hunk(...)`
for direct reuse by Stage S29 Multi-File Repo Repair.
"""
from __future__ import annotations

import ast
from collections import Counter
import copy
import itertools
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import (
    CandidateProbeReport,
    DisagreementGuidedSynthesizer,
    ProbeCase,
    _GENERIC_CUE_WORDS,
    _is_sorted_seq,
    _regex_prompt_alignment,
    _s23_code_concept_tokens,
    _type_family_compatible,
    _unprompted_magic_constant_penalty,
    generate_probe_inputs,
    parse_prompt_postconditions,
    s15_normalized_lemmas,
)
from research.disambiguated_synthesis_arc_s23.synthesis_schemas import extra_hole_fillers
from research.disambiguated_synthesis_arc_s23.synthesis_sketch_engine import (
    generate_compositional_sketches,
)
from research.synthesis_v2_s18.bottom_up_oe import (
    QuotientEGraphBottomUpEnumerator,
    wrap_expr_as_function,
)
from research.synthesis_v2_s18.property_signatures import (
    PropertySignature,
    compute_property_signature,
    score_passing_candidate,
)
from research.synthesis_v2_s18.sandbox import outputs_match, safe_exec_function
from research.synthesis_v2_s18.synthesizer import _hole_value_candidates
from research.tf_cegis_synthesis_s28.code_crystal import PermissiveCodeCrystal
from research.tf_cegis_synthesis_s28.contracts import (
    CodeCrystalEntry,
    CompiledTaskSpec,
    PublicIOExample,
    PublicSynthesisTask,
    SynthesizedCandidate,
    TrainCodeExample,
    ZeroLeakageAuditCounter,
    compressed_bits,
)
from research.tf_cegis_synthesis_s28.skeletons_stun import (
    stun_branch_unify,
    synthesize_from_12_skeletons,
)
from research.tf_cegis_synthesis_s28.spec_compiler import compile_liquid_spec
from research.tf_cegis_synthesis_s28.tf_cegis import (
    BidirectionalSynthesisHit,
    ProbeAugmentedEgglogEGraph,
    bidirectional_witness_join,
)


def _s28_semantic_operator_penalty(code: str, prompt_lemmas: frozenset[str]) -> float:
    """Penalize candidates that invoke specialized domain operators completely ungrounded in `prompt_lemmas`."""
    pen = 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 2.0

    has_bitxor = any(isinstance(n, ast.BitXor) for n in ast.walk(tree))
    has_shift = any(isinstance(n, (ast.LShift, ast.RShift, ast.Invert)) for n in ast.walk(tree))
    has_bitand_or = any(isinstance(n, (ast.BitAnd, ast.BitOr)) for n in ast.walk(tree))

    if has_bitxor and not bool(
        prompt_lemmas
        & {"xor", "bit", "bits", "bitwise", "toggle", "hamming", "dissimilar", "symmetric", "difference", "differ", "odd", "occurring", "once"}
    ):
        pen += 1.15

    if has_shift and not bool(
        prompt_lemmas & {"bit", "bits", "bitwise", "binary", "shift", "power", "two", "set", "toggle", "clear", "unset", "range"}
    ):
        pen += 1.25

    if has_bitand_or and "set(" not in code and not bool(
        prompt_lemmas
        & {"bit", "bits", "bitwise", "binary", "and", "or", "power", "two", "even", "odd", "set", "clear", "unset", "common", "union", "intersection"}
    ):
        pen += 0.95

    if ("math.lcm" in code or "math.gcd" in code) and not bool(
        prompt_lemmas
        & {"lcm", "gcd", "multiple", "multiples", "divisor", "divisors", "factor", "factors", "common", "coprime", "fraction", "divisible", "smallest", "greatest"}
    ):
        pen += 1.20

    if ("[::-1]" in code and "reversed(" not in code) and not bool(
        prompt_lemmas
        & {
            "reverse", "reversed", "palindrome", "palindromic", "backward", "invert",
            "mirror", "rotation", "rotations", "cyclic", "symmetry", "symmetric",
            "order", "descending", "decreasing", "last", "right", "clockwise", "anticlockwise", "spiral",
        }
    ):
        pen += 0.85

    if (".islower()" in code or ".isupper()" in code) and not bool(
        prompt_lemmas
        & {"lower", "lowercase", "upper", "uppercase", "case", "capital", "camel", "snake", "letter", "letters", "alphabet", "alpha", "password", "valid"}
    ):
        pen += 1.05

    if "% 10" in code and not bool(
        prompt_lemmas & {"digit", "digits", "last", "unit", "10", "decimal", "palindrome", "reverse", "armstrong", "harshad"}
    ):
        pen += 0.90

    if ("% 2 == 0" in code or "% 2 != 0" in code or "% 2" in code) and not bool(
        prompt_lemmas
        & {
            "even", "odd", "parity", "divisible", "2", "half", "alternate", "alternating",
            "bisect", "binary", "bit", "prime", "factor", "divisor", "median", "palindrome", "collatz",
        }
    ):
        pen += 0.75

    if ".count('1')" in code and "bin(" in code and not bool(
        prompt_lemmas & {"bit", "bits", "binary", "set", "one", "ones", "1", "hamming", "weight", "parity"}
    ):
        pen += 1.00

    if ("[::2]" in code or "[1::2]" in code) and not bool(
        prompt_lemmas & {"index", "indices", "position", "positions", "alternate", "alternating", "every", "second", "step"}
    ):
        pen += 0.90

    return pen


def _generate_liquid_guarded_probes(
    spec: CompiledTaskSpec,
    max_probes: int = 24,
) -> list[ProbeCase]:
    """Generate rich distinguishing probes strictly filtered by Liquid Precondition `spec.accepts_args`!

    Adds prefix-vs-suffix element sensitivity probes (defeating `a0[-1]` / `a0[0]` single-element
    shortcuts on `m=1` sequence tasks) and positive 2-arg string rotation/concatenation probes.
    """
    raw_probes = generate_probe_inputs(spec.task, spec.redundant_len_idx, max_probes=max_probes)
    valid: list[ProbeCase] = []
    seen: set[str] = {repr(ex.args) for ex in spec.task.public_examples}

    def _keep(pr: ProbeCase) -> None:
        if not pr.is_boundary and not spec.accepts_args(pr.args):
            return
        if pr.is_boundary and not spec.accepts_args(pr.args):
            # Drop out-of-precondition empty/zero boundary probes (fixes S23's -2 HumanEval regression!)
            return
        k = repr(pr.args)
        if k not in seen and len(valid) < max_probes:
            seen.add(k)
            valid.append(pr)

    # 1. Inject inline `phi_pre`-valid probes first
    for idx_in, p_args in enumerate(spec.inline_probes):
        _keep(ProbeCase(role=f"inline_pre_{idx_in}", args=p_args, pert_idx=0) if False else ProbeCase(
            role=f"inline_pre_{idx_in}",
            args=p_args,
            is_boundary=False,
            perturbed_arg_idx=0 if spec.arity >= 1 else None,
        ))

    # 2. Sequence prefix-only mutation probe (keeps `a0[-1]` identical while mutating `a0[0]`,
    #    catching `min(a0[-1])` / `a0[-1]` shortcuts on whole-sequence tasks!)
    if spec.task.public_examples and spec.arity >= 1:
        base_args = list(spec.task.public_examples[0].args)
        a0 = base_args[0]
        if isinstance(a0, (list, tuple)) and len(a0) >= 2:
            ctor = tuple if isinstance(a0, tuple) else list
            mod_seq = list(copy.deepcopy(a0))
            el0 = mod_seq[0]
            if isinstance(el0, (int, float)) and not isinstance(el0, bool):
                mod_seq[0] = el0 + 7
            elif isinstance(el0, tuple) and len(el0) >= 2 and all(isinstance(x, (int, float)) for x in el0):
                mod_seq[0] = (el0[0], el0[0])
            elif isinstance(el0, list) and len(el0) >= 2 and all(isinstance(x, (int, float)) for x in el0):
                mod_seq[0] = [el0[0], el0[0]]
            elif isinstance(el0, str):
                mod_seq[0] = el0 + "q"
            p_pref = copy.deepcopy(base_args)
            p_pref[0] = ctor(mod_seq)
            _keep(ProbeCase(role="seq_prefix_only", args=tuple(p_pref), perturbed_arg_idx=0))

        # 3. 2-arg string positive rotation & periodic concatenation probes (`mbpp:871`, `mbpp:874`)
        if spec.arity == 2 and isinstance(a0, str) and isinstance(base_args[1], str):
            s_base = a0 if len(a0) >= 3 else "abcd"
            _keep(ProbeCase(role="str_pos_rotation", args=(s_base, s_base[1:] + s_base[:1])))
            _keep(ProbeCase(role="str_pos_concat", args=("ab" * 3, "ab")))
            _keep(ProbeCase(role="str_neg_concat", args=("ababa", "ab")))

    for pr in raw_probes:
        _keep(pr)

    return valid


def run_liquid_guarded_tournament(
    candidates: Sequence[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]],
    spec: CompiledTaskSpec,
    prop_sig: PropertySignature,
    token_idf: Mapping[str, float] | None = None,
) -> tuple[list[CandidateProbeReport], dict[str, Any]]:
    """Rank public-passing candidates via Liquid-Precondition-Guarded Disagreement Probing."""
    if not candidates:
        return ([], {"probes_generated": 0, "distinguishing_probes": 0, "equivalence_classes": 0})
    if len(candidates) == 1:
        c0, fn0, cues0 = candidates[0]
        return (
            [CandidateProbeReport(candidate=c0, fn=fn0, cues=cues0, final_tournament_score=c0.combined_score)],
            {"probes_generated": 0, "distinguishing_probes": 0, "equivalence_classes": 1},
        )

    task = spec.task
    post = parse_prompt_postconditions(task, prop_sig)
    probes = _generate_liquid_guarded_probes(spec, max_probes=24)
    ex0 = task.public_examples[0]
    ex0_out_repr = repr(ex0.expected)
    m_pub = len(task.public_examples)
    multi_ex_scale = 0.55 if m_pub >= 2 else 1.0

    reports = [CandidateProbeReport(candidate=c, fn=fn, cues=cues) for c, fn, cues in candidates]
    idf_map = token_idf or {}
    q_lems = spec.lemmas

    for rep in reports:
        code_concepts = _s23_code_concept_tokens(rep.candidate.code)
        if rep.candidate.origin.startswith(("mbpp_train_mined", "s28_crystal:train_skill")):
            rare_cues = ((set(s15_normalized_lemmas(" ".join(rep.cues))) | set(rep.cues)) - _GENERIC_CUE_WORDS)
            cand_lems = rare_cues | code_concepts
        else:
            cand_lems = set(s15_normalized_lemmas(" ".join(rep.cues))) | set(rep.cues) | code_concepts
        matched = q_lems & cand_lems
        high_idf_sum = sum(idf_map.get(tok, 1.8) for tok in matched if idf_map.get(tok, 1.8) >= 1.9)
        direct_code_hits = (q_lems & code_concepts) - _GENERIC_CUE_WORDS
        code_hit_bonus = min(0.75, 0.34 * len(direct_code_hits))
        rep.idf_alignment_bonus = (
            min(2.00, 0.25 * high_idf_sum)
            + code_hit_bonus
            + _regex_prompt_alignment(rep.candidate.code, task.prompt_text, q_lems)
        )
        rep.exotic_op_penalty = multi_ex_scale * (
            _s28_semantic_operator_penalty(rep.candidate.code, q_lems)
            + _unprompted_magic_constant_penalty(
                rep.candidate.code,
                "oe_bottom_up" if rep.candidate.origin.startswith(("oe_bottom_up", "tf_")) else rep.candidate.origin,
                task.prompt_text,
                q_lems,
            )
        )

    same_len_indices = [idx for idx, pr in enumerate(probes) if pr.is_same_len_content and pr.args != ex0.args]
    prefix_only_idx = next((idx for idx, pr in enumerate(probes) if pr.role == "seq_prefix_only"), None)
    wants_single_endpoint = bool(q_lems & {"last", "first", "nth", "kth", "index", "second", "third", "tail", "head"})

    single_endpoint_flags: list[bool] = [False] * len(reports)

    for r_i, rep in enumerate(reports):
        core_total = 0
        core_crashes = 0
        type_errs = 0
        ok_outputs: list[str] = [ex0_out_repr]
        echo_matches = 0
        ok_core_count = 0

        for pr in probes:
            if not pr.is_boundary:
                core_total += 1
            try:
                val = rep.fn(*copy.deepcopy(pr.args))
                if not _type_family_compatible(prop_sig.ret_type, val, rep.candidate.code):
                    rep.probe_outputs.append(("type_err", val, f"<TYPE_ERR:{type(val).__name__}>"))
                    if not pr.is_boundary:
                        type_errs += 1
                else:
                    r_str = repr(val)[:300]
                    rep.probe_outputs.append(("ok", val, r_str))
                    if not pr.is_boundary:
                        ok_core_count += 1
                        ok_outputs.append(r_str)
                        if any(type(val) is type(a) and val == a for a in pr.args):
                            echo_matches += 1
            except Exception:
                rep.probe_outputs.append(("err", None, "<ERR>"))
                if not pr.is_boundary:
                    core_crashes += 1

        rep.core_crash_rate = core_crashes / max(1, core_total)
        rep.type_mismatch_rate = type_errs / max(1, core_total)
        if m_pub == 1 and ok_core_count >= 2:
            rep.is_constant_collapse = len(set(ok_outputs)) <= 1
        if ok_core_count >= 3 and echo_matches == ok_core_count and prop_sig.arity == 1:
            rep.is_input_echo = True

        if m_pub == 1 and same_len_indices and not post.expects_pure_container_len and prop_sig.ret_type != "bool":
            sl_ok = [rep.probe_outputs[i][2] for i in same_len_indices if rep.probe_outputs[i][0] == "ok"]
            if len(sl_ok) == len(same_len_indices) and all(r == ex0_out_repr for r in sl_ok):
                rep.is_len_only_shortcut = True

        # Detect single-endpoint indexing shortcut (`a0[-1]` ignoring `a0[0]`!)
        if (
            m_pub == 1
            and prefix_only_idx is not None
            and not wants_single_endpoint
            and ("[-1]" in rep.candidate.code or "[0]" in rep.candidate.code)
            and "for " not in rep.candidate.code
        ):
            st_p, _vp, rp = rep.probe_outputs[prefix_only_idx]
            if st_p == "ok" and rp == ex0_out_repr:
                single_endpoint_flags[r_i] = True

        req_indices = [j for j in range(len(ex0.args)) if spec.redundant_len_idx is None or j != spec.redundant_len_idx]
        if len(req_indices) >= 2:
            sens = 0
            for j in req_indices:
                j_probes = [idx_p for idx_p, pr in enumerate(probes) if pr.perturbed_arg_idx == j]
                if not j_probes or any(
                    rep.probe_outputs[idx_p][0] == "ok" and rep.probe_outputs[idx_p][2] != ex0_out_repr
                    for idx_p in j_probes
                ):
                    sens += 1
            rep.empirical_arg_sensitivity = sens / len(req_indices)
        else:
            rep.empirical_arg_sensitivity = 1.0

    any_non_len_shortcut = any(not rep.is_len_only_shortcut for rep in reports)
    any_non_const = any(not rep.is_constant_collapse for rep in reports)
    any_non_endpoint = any(not f for f in single_endpoint_flags)
    any_static_full_args = any(rep.candidate.arg_usage_ratio >= 0.99 for rep in reports)
    any_core_clean = any(rep.core_crash_rate == 0.0 and rep.type_mismatch_rate == 0.0 for rep in reports)
    any_full_arg_sens = any(rep.empirical_arg_sensitivity >= 0.99 for rep in reports)

    distinguishing_indices = [
        p_idx
        for p_idx in range(len(probes))
        if len({rep.probe_outputs[p_idx][2] for rep in reports if rep.probe_outputs[p_idx][0] == "ok"}) > 1
        or ("ok" in {rep.probe_outputs[p_idx][0] for rep in reports} and len({rep.probe_outputs[p_idx][0] for rep in reports}) > 1)
    ]
    eq_classes = {tuple(o[2] for o in rep.probe_outputs) for rep in reports}
    probe_by_role: dict[str, int] = {pr.role: idx for idx, pr in enumerate(probes)}

    # Dynamic Postcondition Verification across `phi_pre`-valid probes
    for rep in reports:
        pscore = 0.0
        if "scale_10x" in probe_by_role:
            st, _sv, sr = rep.probe_outputs[probe_by_role["scale_10x"]]
            if st == "ok":
                changed = sr != ex0_out_repr
                if post.expects_value_or_agg:
                    pscore += 0.55 if changed else -0.75
                elif post.expects_count_or_index:
                    pscore += 0.45 if not changed else -0.45

        if post.expects_elem_of_input:
            e_chk = e_hit = 0
            for idx_p, pr in enumerate(probes):
                if pr.is_boundary or not isinstance(pr.args[0], (list, tuple)) or not pr.args[0]:
                    continue
                st, val, _ = rep.probe_outputs[idx_p]
                if st == "ok":
                    e_chk += 1
                    if val in pr.args[0]:
                        e_hit += 1
            if e_chk > 0:
                ratio = e_hit / e_chk
                pscore += 0.70 * ratio - 0.70 * (1.0 - ratio)

        if (post.expects_sorted_asc or post.expects_sorted_desc) and "reverse_unsorted" in probe_by_role:
            st, uv, _ = rep.probe_outputs[probe_by_role["reverse_unsorted"]]
            if st == "ok" and isinstance(uv, (list, tuple)) and len(uv) >= 2:
                pscore += 0.65 if _is_sorted_seq(uv, reverse=post.expects_sorted_desc) else -0.80

        if post.expects_unique_dedup and "inject_dup" in probe_by_role:
            st, dv, _ = rep.probe_outputs[probe_by_role["inject_dup"]]
            if st == "ok" and isinstance(dv, (list, tuple)):
                try:
                    pscore += 0.65 if len(dv) == len(set(dv)) else -0.85
                except TypeError:
                    pass

        if prop_sig.ret_type == "bool":
            def _bp(rname: str) -> bool | None:
                ib = probe_by_role.get(rname)
                if ib is None:
                    return None
                stb, vb, _ = rep.probe_outputs[ib]
                return vb if (stb == "ok" and isinstance(vb, bool)) else None

            if ("rotation" in q_lems or "rotations" in q_lems) and spec.arity == 2:
                vr = _bp("str_pos_rotation")
                if vr is not None:
                    pscore += 0.95 if vr is True else -1.10
            if "concatenation" in q_lems and spec.arity == 2:
                vc_pos = _bp("str_pos_concat")
                vc_neg = _bp("str_neg_concat")
                if vc_pos is not None:
                    pscore += 0.75 if vc_pos is True else -0.85
                if vc_neg is not None:
                    pscore += 0.75 if vc_neg is False else -0.85
            if bool(q_lems & {"sorted", "sort", "increasing", "ascending"}) and not bool(q_lems & {"decreasing", "descending"}):
                va, vu = _bp("bool_sorted_asc"), _bp("bool_unsorted")
                if va is not None:
                    pscore += 0.85 if va is True else -0.95
                if vu is not None:
                    pscore += 0.85 if vu is False else -0.95
            elif bool(q_lems & {"decreasing", "descending"}) and not bool(q_lems & {"increasing", "ascending"}):
                vd, vu = _bp("bool_sorted_desc"), _bp("bool_unsorted")
                if vd is not None:
                    pscore += 0.85 if vd is True else -0.95
                if vu is not None:
                    pscore += 0.85 if vu is False else -0.95
            if "palindrome" in q_lems:
                vp, vn = _bp("bool_pal"), _bp("bool_nonpal")
                if vp is not None:
                    pscore += 0.80 if vp is True else -0.90
                if vn is not None:
                    pscore += 0.80 if vn is False else -0.90

        if post.expects_nonneg:
            if any(
                not pr.is_boundary
                and rep.probe_outputs[idx_p][0] == "ok"
                and isinstance(rep.probe_outputs[idx_p][1], (int, float))
                and not isinstance(rep.probe_outputs[idx_p][1], bool)
                and rep.probe_outputs[idx_p][1] < 0
                for idx_p, pr in enumerate(probes)
            ):
                pscore -= 0.70

        rep.postcondition_score = pscore

    # Pairwise tournament dominance across valid distinguishing probes
    n_cands = len(reports)
    for i in range(n_cands):
        ri = reports[i]
        wins = 0.0
        for j in range(n_cands):
            if i == j:
                continue
            rj = reports[j]
            adv = 0.0
            for p_idx in distinguishing_indices:
                if probes[p_idx].is_boundary:
                    continue
                sti, _vi, _rsi = ri.probe_outputs[p_idx]
                stj, _vj, _rsj = rj.probe_outputs[p_idx]
                if sti == "ok" and stj != "ok":
                    adv += 1.0
                elif stj == "ok" and sti != "ok":
                    adv -= 1.0
            if adv > 0:
                wins += 1.0
            elif adv == 0 and ri.postcondition_score > rj.postcondition_score:
                wins += 0.5
        ri.tournament_wins = wins / max(1, n_cands - 1)

    for r_i, rep in enumerate(reports):
        c = rep.candidate
        hard_rob_pen = 0.0
        soft_rob_pen = 0.0
        if any_core_clean:
            hard_rob_pen += 3.00 * rep.core_crash_rate + 2.50 * rep.type_mismatch_rate
        if any_full_arg_sens and rep.empirical_arg_sensitivity < 0.99:
            hard_rob_pen += 1.65 * (1.0 - rep.empirical_arg_sensitivity)
        if spec.redundant_len_idx is None and prop_sig.arity >= 2 and any_static_full_args and c.arg_usage_ratio < 0.99:
            hard_rob_pen += 2.40 * (1.0 - c.arg_usage_ratio)
        if any_non_const and rep.is_constant_collapse:
            soft_rob_pen += 2.20
        if rep.is_input_echo:
            soft_rob_pen += 1.50
        if any_non_len_shortcut and rep.is_len_only_shortcut:
            soft_rob_pen += 2.15
        if any_non_endpoint and single_endpoint_flags[r_i]:
            soft_rob_pen += 1.65

        origin_prior = 0.0
        if c.origin.startswith("s28_skeleton"):
            origin_prior = 0.45 if rep.idf_alignment_bonus >= 0.55 else 0.15
        elif c.origin.startswith("stun_"):
            origin_prior = 0.32
        elif c.origin.startswith("tf_"):
            origin_prior = 0.26 if rep.idf_alignment_bonus >= 0.35 else (-0.12 * multi_ex_scale)
        elif c.origin.startswith("s28_crystal"):
            origin_prior = 0.32 if rep.idf_alignment_bonus >= 0.50 else 0.10
        elif c.origin.startswith("s23_sketch"):
            origin_prior = 0.35 if rep.idf_alignment_bonus >= 0.45 else 0.15
        elif c.origin.startswith("s23_alg") or c.origin == "universal_combinator":
            origin_prior = 0.42 if rep.idf_alignment_bonus >= 0.65 else (-0.20 * multi_ex_scale)
        elif c.origin.startswith(("s23_stitch", "stitch")):
            origin_prior = 0.18
        elif "+cegis" in c.origin and "+cegis_guard" not in c.origin:
            origin_prior = -0.40 * multi_ex_scale

        mdl_bonus = 0.22 * max(0.0, 1.0 - (c.ast_size / 180.0))
        rep.final_tournament_score = (
            c.combined_score
            + (multi_ex_scale * rep.idf_alignment_bonus)
            + (multi_ex_scale * rep.postcondition_score)
            + (0.42 * multi_ex_scale * rep.tournament_wins)
            + (multi_ex_scale * origin_prior)
            + mdl_bonus
            - hard_rob_pen
            - (multi_ex_scale * soft_rob_pen)
            - rep.exotic_op_penalty
        )

    reports.sort(key=lambda r: (-round(r.final_tournament_score, 6), r.candidate.ast_size, r.candidate.code))
    return (
        reports,
        {
            "probes_generated": len(probes),
            "distinguishing_probes": len(distinguishing_indices),
            "equivalence_classes": len(eq_classes),
        },
    )


def _instantiate_crystal_code_to_entry(
    code_tpl: str,
    entry_point: str,
    arg_names: Sequence[str],
    *,
    is_expr_only: bool,
    imports: Sequence[str] = (),
    swap_args: bool = False,
    drop_len_idx: int | None = None,
) -> str:
    """Alpha-rename a `_s28_fn(_s28_a0..)` or raw `_s28_a0..` expression to `entry_point(arg_names)`."""
    if is_expr_only:
        imp_prefix = "".join(f"import {m}\n" for m in dict.fromkeys(imports))
        base_arity = len(arg_names) - (1 if drop_len_idx is not None else 0)
        p_sig = ", ".join(f"_s28_a{i}" for i in range(base_arity))
        code_tpl = f"{imp_prefix}def _s28_fn({p_sig}):\n    return {code_tpl}\n"

    if drop_len_idx is not None:
        kept = [nm for i, nm in enumerate(arg_names) if i != drop_len_idx]
        inner = re.sub(r"\bdef\s+_s28_fn\b", "def _s28_inner", code_tpl)
        inner = re.sub(r"\b_s28_fn\b", "_s28_inner", inner)
        sig = ", ".join(arg_names)
        call = ", ".join(kept)
        return f"{inner.rstrip()}\ndef {entry_point}({sig}):\n    return _s28_inner({call})\n"

    if swap_args and len(arg_names) == 2:
        inner = re.sub(r"\bdef\s+_s28_fn\b", "def _s28_inner", code_tpl)
        inner = re.sub(r"\b_s28_fn\b", "_s28_inner", inner)
        sig = ", ".join(arg_names)
        return f"{inner.rstrip()}\ndef {entry_point}({sig}):\n    return _s28_inner({arg_names[1]}, {arg_names[0]})\n"

    out = re.sub(r"\b_s28_fn\b", entry_point, code_tpl)
    for i, nm in enumerate(arg_names):
        out = re.sub(rf"\b_s28_a{i}\b", nm, out)
    return out if out.endswith("\n") else (out + "\n")


class TraceFactoredCEGISSynthesizer:
    """Stage S28 Trace-Factored Bidirectional `egglog` CEGIS Synthesizer."""

    def __init__(
        self,
        *,
        enable_code_crystal: bool = True,
        enable_bidirectional_witnesses: bool = True,
        enable_skeletons_and_stun: bool = True,
        enable_liquid_tournament: bool = True,
        crystal_cache_dir: Path | None = None,
        shared_crystal: PermissiveCodeCrystal | None = None,
        max_pool_k: int = 48,
        audit_counter: ZeroLeakageAuditCounter | None = None,
    ) -> None:
        self.enable_code_crystal = bool(enable_code_crystal)
        self.enable_bidirectional_witnesses = bool(enable_bidirectional_witnesses)
        self.enable_skeletons_and_stun = bool(enable_skeletons_and_stun)
        self.enable_liquid_tournament = bool(enable_liquid_tournament)
        self.max_pool_k = max(8, int(max_pool_k))
        self.audit_counter = audit_counter if audit_counter is not None else ZeroLeakageAuditCounter()

        self._shared_crystal = shared_crystal is not None
        self.code_crystal = shared_crystal if shared_crystal is not None else PermissiveCodeCrystal(cache_dir=crystal_cache_dir)
        self.base_s23 = DisagreementGuidedSynthesizer(
            enable_disagreement_tournament=True,
            enable_expanded_schemas=True,
            max_pool_k=24,
        )
        self._legacy_oe = QuotientEGraphBottomUpEnumerator(
            max_depth=2,
            max_eclasses=400,
            max_evals=1800,
            max_solutions=12,
        )
        self._frozen = False

    def fit_train_library(
        self,
        train_examples: Sequence[TrainCodeExample],
        *,
        max_stdlib_files: int | None = None,
        allow_disk_cache: bool = True,
    ) -> dict[str, Any]:
        """Mine `PermissiveCodeCrystal` (Python stdlib `Lib/` + MBPP train `511..974`) and S23 base skills."""
        if self._frozen:
            raise RuntimeError("TraceFactoredCEGISSynthesizer is frozen")

        # When `enable_code_crystal` is ablated False, do NOT load mined train/stdlib Code Crystal!
        s23_stats = self.base_s23.fit_train_library(train_examples if self.enable_code_crystal else ())
        if self.enable_code_crystal:
            if self._shared_crystal and self.code_crystal.entries:
                cc_stats = {"reused_shared_crystal": True, "total_entries": len(self.code_crystal.entries)}
            else:
                cc_stats = self.code_crystal.build_or_load(
                    train_examples,
                    max_stdlib_files=max_stdlib_files,
                    allow_disk_cache=allow_disk_cache,
                )
        else:
            cc_stats = {"total_entries": 0, "stdlib_modules_scanned": 0, "total_mdl_gain_bits": 0}
        return {
            "code_crystal": cc_stats,
            "s23_base": s23_stats,
            "mdl_bits": self.mdl_bits(),
        }

    def freeze(self) -> None:
        self._frozen = True
        if not self._shared_crystal:
            self.code_crystal.freeze()
        self.base_s23.freeze()

    def mdl_bits(self) -> int:
        base_b = self.base_s23.mdl_bits()
        cc_b = self.code_crystal.mdl_bits() if self.enable_code_crystal else 0
        return base_b + cc_b

    def _eval_public(
        self,
        fn: Callable[..., Any],
        examples: Sequence[PublicIOExample],
        float_tol: float,
    ) -> tuple[bool, list[Any]]:
        actuals: list[Any] = []
        for ex in examples:
            try:
                actual = fn(*copy.deepcopy(ex.args))
            except Exception:
                return (False, actuals)
            actuals.append(actual)
            if type(ex.expected) is int and type(actual) is not int:
                return (False, actuals)
            if type(ex.expected) is bool and type(actual) is not bool:
                return (False, actuals)
            if not outputs_match(actual, ex.expected, float_tol=float_tol):
                return (False, actuals)
        return (True, actuals)

    def synthesize(
        self,
        spec_or_task: CompiledTaskSpec | PublicSynthesisTask,
        *,
        public_float_tol: float = 1e-5,
    ) -> dict[str, Any]:
        """Synthesize a verified Pass@1 Python function strictly from public spec + public examples."""
        spec = spec_or_task if isinstance(spec_or_task, CompiledTaskSpec) else compile_liquid_spec(spec_or_task)
        task = spec.task

        if not task.public_examples or not task.arg_names:
            return {
                "solved_public": False,
                "code": "",
                "evals": 0,
                "oe_merges": 0,
                "oe_eclasses": 0,
                "algebraic_rewrites_pruned": 0,
                "origin": "abstain_no_public_io",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }

        prop_sig = compute_property_signature(task, enable_properties=True)
        pool: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]] = []
        partial_fns: list[tuple[str, Callable[..., Any], frozenset[str], str]] = []
        seen_codes: set[str] = set()
        evals = 0
        oe_merges = 0
        oe_eclasses = 0
        alg_pruned = 0

        def _register_candidate(
            code: str,
            exec_fn: Callable[..., Any] | None,
            *,
            origin: str,
            skill_id: str,
            cues: Sequence[str] = (),
        ) -> None:
            if not code or code in seen_codes:
                return
            ok_ast, _ = ZeroTrustSandboxJudge.is_ast_safe(code)
            if not ok_ast:
                return
            fn_t = exec_fn if exec_fn is not None else safe_exec_function(code, task.entry_point, task.test_setup_code)
            if fn_t is None:
                return
            ok_pub, actuals = self._eval_public(fn_t, task.public_examples, public_float_tol)
            if not ok_pub:
                if actuals and len(partial_fns) < 16:
                    partial_fns.append((code, fn_t, frozenset(), origin))
                return
            seen_codes.add(code)
            try:
                ast_sz = sum(1 for _ in ast.walk(ast.parse(code)))
            except SyntaxError:
                return
            comb, p_align, p_score, a_ratio, non_deg = score_passing_candidate(
                code,
                fn_t,
                task,
                prop_sig,
                skill_cues=cues,
                origin=origin,
                enable_properties=True,
            )
            pool.append(
                (
                    SynthesizedCandidate(
                        code=code,
                        origin=origin,
                        skill_id=skill_id,
                        ast_size=ast_sz,
                        prompt_alignment=p_align,
                        property_score=p_score,
                        arg_usage_ratio=a_ratio,
                        non_degenerate=non_deg,
                        combined_score=comb,
                    ),
                    fn_t,
                    tuple(cues),
                )
            )

        # =====================================================================
        # PILLAR 1: Permissive Stdlib + MBPP-Train Code Crystal Retrieval
        # =====================================================================
        if self.enable_code_crystal and self.code_crystal.entries:
            evals += self._search_code_crystal_channel(spec, prop_sig, public_float_tol, _register_candidate, partial_fns)

        # =====================================================================
        # PILLAR 2: Trace-Factored Bidirectional `egglog` E-Graph + Witnesses
        # =====================================================================
        g_fwd: ProbeAugmentedEgglogEGraph | None = None
        if self.enable_bidirectional_witnesses:
            g_fwd = ProbeAugmentedEgglogEGraph(
                spec,
                max_eclasses=1200,
                max_evals=3600,
                max_depth=2,
            )
            g_fwd.build_forward_layers(crystal=self.code_crystal if self.enable_code_crystal else None)
            evals += g_fwd.evals_used
            oe_merges += g_fwd.oe_merges
            oe_eclasses += len(g_fwd.full_sig_to_term)
            alg_pruned += g_fwd.algebraic_rewrites_pruned

            bwd_hits, w_ev = bidirectional_witness_join(
                spec,
                g_fwd,
                float_tol=public_float_tol,
                max_bwd_depth=2,
                max_hits=18,
            )
            evals += w_ev
            for hit in bwd_hits:
                cand_src = (
                    hit.code
                    if hit.is_full_function
                    else wrap_expr_as_function(hit.code, hit.imports, task.entry_point, task.arg_names)
                )
                cues_h = tuple(_s23_code_concept_tokens(cand_src))
                _register_candidate(cand_src, None, origin=hit.origin, skill_id=hit.code[:56], cues=cues_h)
        else:
            # Ablated fallback: S18/S23 forward-only unprobed `QuotientEGraphBottomUpEnumerator`
            oe_res = self._legacy_oe.search(task, prop_sig, enable_property_guidance=True)
            evals += oe_res.evaluated_candidates
            oe_merges += oe_res.oe_merges
            oe_eclasses += oe_res.unique_eclasses
            for expr_code, imps, _cost in oe_res.solutions:
                cand_src = wrap_expr_as_function(expr_code, imps, task.entry_point, task.arg_names)
                _register_candidate(
                    cand_src,
                    None,
                    origin="oe_bottom_up_legacy",
                    skill_id=expr_code[:48],
                    cues=tuple(_s23_code_concept_tokens(cand_src)),
                )

        # =====================================================================
        # PILLAR 3: 12 Higher-Order Algorithmic Skeletons & STUN Unification
        # =====================================================================
        if self.enable_skeletons_and_stun:
            skel_hits, sk_ev = synthesize_from_12_skeletons(spec, float_tol=public_float_tol, max_hits=16)
            evals += sk_ev
            for sh in skel_hits:
                _register_candidate(sh.code, None, origin=sh.origin, skill_id=sh.origin, cues=sh.cues)

            # Also run 12 Skeletons on C-style redundant-length stripped sub-task (`(arr, n)` -> `(arr,)`)
            if spec.redundant_len_idx is not None and spec.arity >= 2:
                sub_spec = self._build_dropped_len_subspec(spec)
                sub_hits, sub_ev = synthesize_from_12_skeletons(sub_spec, float_tol=public_float_tol, max_hits=10)
                evals += sub_ev
                sig_full = ", ".join(task.arg_names)
                kept_call = ", ".join(sub_spec.task.arg_names)
                for sh in sub_hits:
                    wrapped = f"{sh.code.rstrip()}\ndef {task.entry_point}({sig_full}):\n    return _s28_sub_entry({kept_call})\n"
                    _register_candidate(
                        wrapped,
                        None,
                        origin=f"{sh.origin}+len_adapter",
                        skill_id=f"{sh.origin}:len",
                        cues=sh.cues,
                    )

        # =====================================================================
        # PILLAR 4: Base Compositional Sketches, Universal Schemas & Stitch
        # =====================================================================
        evals += self._harvest_s23_complementary_channels(spec, prop_sig, public_float_tol, _register_candidate, partial_fns)

        # Run STUN Multi-Branch Unification AFTER gathering partial functions & `G_fwd`!
        if self.enable_skeletons_and_stun and g_fwd is not None and (len(task.public_examples) >= 2 or spec.edge_contracts):
            stun_hits, st_ev = stun_branch_unify(
                spec,
                g_fwd,
                partial_functions=partial_fns,
                float_tol=public_float_tol,
                max_results=8,
            )
            evals += st_ev
            for sth in stun_hits:
                _register_candidate(
                    sth.code,
                    None,
                    origin=sth.origin,
                    skill_id=sth.origin,
                    cues=tuple(_s23_code_concept_tokens(sth.code)),
                )

        if not pool:
            return {
                "solved_public": False,
                "code": "",
                "evals": evals,
                "oe_merges": oe_merges,
                "oe_eclasses": oe_eclasses,
                "algebraic_rewrites_pruned": alg_pruned,
                "origin": "unsolved_abstained",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }

        capped_pool = self._select_diverse_pool(pool, self.max_pool_k, spec)
        if self.enable_liquid_tournament:
            ranked_reps, dis_meta = run_liquid_guarded_tournament(
                capped_pool,
                spec,
                prop_sig,
                token_idf=self.code_crystal._token_idf or self.base_s23._token_idf,
            )
            best_cand = ranked_reps[0].candidate
            best_score = ranked_reps[0].final_tournament_score
        else:
            capped_pool.sort(key=lambda it: (-it[0].combined_score, it[0].ast_size, it[0].code))
            best_cand = capped_pool[0][0]
            best_score = best_cand.combined_score
            dis_meta = {"probes_generated": 0, "distinguishing_probes": 0, "equivalence_classes": len(capped_pool)}

        # Mandatory `G3_zero_broken_or_unsafe_emissions` pre-emission verification
        self.audit_counter.emitted_programs_checked += 1
        try:
            ast.parse(best_cand.code)
        except SyntaxError:
            self.audit_counter.syntax_error_emissions += 1
            return {
                "solved_public": False,
                "code": "",
                "evals": evals,
                "oe_merges": oe_merges,
                "oe_eclasses": oe_eclasses,
                "algebraic_rewrites_pruned": alg_pruned,
                "origin": "abstain_syntax_guard",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }
        ok_safe, _ = ZeroTrustSandboxJudge.is_ast_safe(best_cand.code)
        if not ok_safe:
            self.audit_counter.ast_unsafe_emissions += 1
            return {
                "solved_public": False,
                "code": "",
                "evals": evals,
                "oe_merges": oe_merges,
                "oe_eclasses": oe_eclasses,
                "algebraic_rewrites_pruned": alg_pruned,
                "origin": "abstain_ast_safety_guard",
                "skill_id": "",
                "candidate_pool_size": 0,
                "distinguishing_probes": 0,
                "equivalence_classes": 0,
            }

        return {
            "solved_public": True,
            "code": best_cand.code,
            "evals": evals,
            "oe_merges": oe_merges,
            "oe_eclasses": oe_eclasses,
            "algebraic_rewrites_pruned": alg_pruned,
            "origin": best_cand.origin,
            "skill_id": best_cand.skill_id,
            "candidate_pool_size": len(capped_pool),
            "combined_score": round(best_score, 4),
            "distinguishing_probes": dis_meta["distinguishing_probes"],
            "equivalence_classes": dis_meta["equivalence_classes"],
        }

    def synthesize_angelic_hunk(
        self,
        arg_names: Sequence[str],
        angelic_io_pairs: Sequence[tuple[tuple[Any, ...], Any]],
        *,
        prompt_hint: str = "",
        entry_point: str = "_s28_angelic_patch",
        setup_code: str = "",
    ) -> dict[str, Any]:
        """Clean helper entrypoint for Stage S29 Multi-File Angelic Forest Program Repair."""
        pub_ios = tuple(PublicIOExample(args=tuple(inp), expected=out) for inp, out in angelic_io_pairs)
        task = PublicSynthesisTask(
            task_id="angelic_hunk",
            benchmark_id="repo_repair",
            prompt_text=prompt_hint or f"Synthesize pure patch function {entry_point}",
            entry_point=entry_point,
            arg_names=tuple(arg_names),
            public_examples=pub_ios,
            test_setup_code=setup_code,
        )
        return self.synthesize(task)

    def _build_dropped_len_subspec(self, spec: CompiledTaskSpec) -> CompiledTaskSpec:
        d_idx = spec.redundant_len_idx
        assert d_idx is not None
        task = spec.task
        kept_names = tuple(nm for i, nm in enumerate(task.arg_names) if i != d_idx)
        kept_exs = tuple(
            PublicIOExample(
                args=tuple(a for i, a in enumerate(ex.args) if i != d_idx),
                expected=ex.expected,
            )
            for ex in task.public_examples
        )
        sub_task = PublicSynthesisTask(
            task_id=task.task_id,
            benchmark_id=task.benchmark_id,
            prompt_text=task.prompt_text,
            entry_point="_s28_sub_entry",
            arg_names=kept_names,
            public_examples=kept_exs,
            test_setup_code=task.test_setup_code,
        )
        return compile_liquid_spec(sub_task)

    def _search_code_crystal_channel(
        self,
        spec: CompiledTaskSpec,
        prop_sig: PropertySignature,
        float_tol: float,
        register_fn: Callable[..., None],
        partial_fns: list[tuple[str, Callable[..., Any], frozenset[str], str]],
    ) -> int:
        evals = 0
        task = spec.task
        top_entries = self.code_crystal.query_compatible(spec, arity=spec.arity, top_k=64)

        for ent in top_entries:
            is_expr = ent.kind in {"expr", "comprehension"} or (ent.kind == "hole_macro" and "def _s28_fn(" not in ent.code_template)
            if not ent.holes:
                _src, fn = self.code_crystal.compile_entry_callable(ent, setup_code=task.test_setup_code)
                if fn is None:
                    continue
                evals += 1
                ok, actuals = self._eval_public(fn, task.public_examples, float_tol)
                if ok:
                    inst_code = _instantiate_crystal_code_to_entry(
                        ent.code_template,
                        task.entry_point,
                        task.arg_names,
                        is_expr_only=is_expr,
                        imports=ent.imports,
                    )
                    register_fn(
                        inst_code,
                        None,
                        origin=f"s28_crystal:{ent.kind}",
                        skill_id=ent.entry_id,
                        cues=ent.cue_tokens,
                    )
                elif actuals and len(partial_fns) < 16:
                    inst_code = _instantiate_crystal_code_to_entry(
                        ent.code_template,
                        task.entry_point,
                        task.arg_names,
                        is_expr_only=is_expr,
                        imports=ent.imports,
                    )
                    partial_fns.append((inst_code, fn, frozenset(ent.imports), f"s28_crystal:{ent.kind}"))

                if spec.arity == 2 and not ok:
                    evals += 1
                    sw_fn = lambda a, b, _f=fn: _f(b, a)
                    if self._eval_public(sw_fn, task.public_examples, float_tol)[0]:
                        inst_sw = _instantiate_crystal_code_to_entry(
                            ent.code_template,
                            task.entry_point,
                            task.arg_names,
                            is_expr_only=is_expr,
                            imports=ent.imports,
                            swap_args=True,
                        )
                        register_fn(
                            inst_sw,
                            None,
                            origin=f"s28_crystal:{ent.kind}+argswap",
                            skill_id=f"{ent.entry_id}:swap",
                            cues=ent.cue_tokens,
                        )
            else:
                # Instantiate E-Stitch holes (`_s28_h0`, `_s28_h1`) using task-extracted constants & operators
                hole_Options: list[list[str]] = []
                for hk in ent.holes:
                    ext = extra_hole_fillers(hk, task, prop_sig)
                    vals = ext if ext is not None else _hole_value_candidates(hk, task, prop_sig)
                    cap = 10 if len(ent.holes) == 1 else 5
                    hole_Options.append(vals[:cap])
                for combo in itertools.product(*hole_Options):
                    if evals >= 220:
                        break
                    bindings = {f"_s28_h{i}": v for i, v in enumerate(combo)}
                    raw_inst, fn = self.code_crystal.compile_entry_callable(
                        ent,
                        hole_bindings=bindings,
                        setup_code=task.test_setup_code,
                    )
                    if fn is None:
                        continue
                    evals += 1
                    if self._eval_public(fn, task.public_examples, float_tol)[0]:
                        inst_code = _instantiate_crystal_code_to_entry(
                            raw_inst,
                            task.entry_point,
                            task.arg_names,
                            is_expr_only=False,
                        )
                        register_fn(
                            inst_code,
                            None,
                            origin="s28_crystal:hole_macro",
                            skill_id=f"{ent.entry_id}{combo}",
                            cues=ent.cue_tokens,
                        )
                        break

        # Redundant length argument query (`(arr, n)` -> `(arr,)`) against Code Crystal!
        if spec.redundant_len_idx is not None and spec.arity >= 2:
            sub_spec = self._build_dropped_len_subspec(spec)
            red_entries = self.code_crystal.query_compatible(sub_spec, arity=spec.arity - 1, top_k=32)
            for ent in red_entries:
                if ent.holes:
                    continue
                is_expr = ent.kind in {"expr", "comprehension"}
                _src, fn = self.code_crystal.compile_entry_callable(ent, setup_code=task.test_setup_code)
                if fn is None:
                    continue
                evals += 1
                adapted_fn = lambda *args, _f=fn, _d=spec.redundant_len_idx: _f(*(a for i, a in enumerate(args) if i != _d))
                if self._eval_public(adapted_fn, task.public_examples, float_tol)[0]:
                    inst_code = _instantiate_crystal_code_to_entry(
                        ent.code_template,
                        task.entry_point,
                        task.arg_names,
                        is_expr_only=is_expr,
                        imports=ent.imports,
                        drop_len_idx=spec.redundant_len_idx,
                    )
                    register_fn(
                        inst_code,
                        None,
                        origin=f"s28_crystal:{ent.kind}+len_adapter",
                        skill_id=f"{ent.entry_id}:len",
                        cues=ent.cue_tokens,
                    )

        return evals

    def _harvest_s23_complementary_channels(
        self,
        spec: CompiledTaskSpec,
        prop_sig: PropertySignature,
        float_tol: float,
        register_fn: Callable[..., None],
        partial_fns: list[tuple[str, Callable[..., Any], frozenset[str], str]],
    ) -> int:
        """Evaluate complementary universal combinators, schemas, Stitch templates, and sketches."""
        evals = 0
        task = spec.task
        s23 = self.base_s23

        # 1. Ranked Universal & Expanded Algorithmic Schemas (skip train_mined if Code Crystal is disabled!)
        ranked_sk = s23._rank_skills(task, prop_sig, prop_sig.arity, prop_sig.arg_types)
        for sk, fn_tok, arg_pref in ranked_sk[:220]:
            if not self.enable_code_crystal and sk.origin == "mbpp_train_mined":
                continue
            fn = s23._get_compiled(sk.skill_id, sk.canonical_code, fn_tok, task.test_setup_code)
            if fn is None:
                continue
            evals += 1
            ok, actuals = self._eval_public(fn, task.public_examples, float_tol)
            if ok:
                from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import _instantiate_s23_skill

                c_code = _instantiate_s23_skill(sk.canonical_code, fn_tok, arg_pref, task.entry_point, task.arg_names)
                register_fn(c_code, None, origin=sk.origin, skill_id=sk.skill_id, cues=sk.cue_tokens)
            elif actuals and len(partial_fns) < 16:
                from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import _instantiate_s23_skill

                c_code = _instantiate_s23_skill(sk.canonical_code, fn_tok, arg_pref, task.entry_point, task.arg_names)
                partial_fns.append((c_code, fn, frozenset(), sk.origin))

            if prop_sig.arity == 2 and not ok:
                evals += 1
                sw_fn = lambda a, b, _f=fn: _f(b, a)
                if self._eval_public(sw_fn, task.public_examples, float_tol)[0]:
                    from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import _instantiate_s23_skill

                    c_code = _instantiate_s23_skill(
                        sk.canonical_code, fn_tok, arg_pref, task.entry_point, task.arg_names, swap_args=True
                    )
                    register_fn(c_code, None, origin=f"{sk.origin}+argswap", skill_id=f"{sk.skill_id}:swap", cues=sk.cue_tokens)

        if spec.redundant_len_idx is not None and prop_sig.arity >= 2:
            red_types = tuple(t for i, t in enumerate(prop_sig.arg_types) if i != spec.redundant_len_idx)
            for sk, fn_tok, arg_pref in s23._rank_skills(task, prop_sig, prop_sig.arity - 1, red_types)[:45]:
                if not self.enable_code_crystal and sk.origin == "mbpp_train_mined":
                    continue
                fn = s23._get_compiled(sk.skill_id, sk.canonical_code, fn_tok, task.test_setup_code)
                if fn is None:
                    continue
                evals += 1
                ad_fn = lambda *args, _f=fn, _d=spec.redundant_len_idx: _f(*(a for i, a in enumerate(args) if i != _d))
                if self._eval_public(ad_fn, task.public_examples, float_tol)[0]:
                    from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import _instantiate_s23_skill

                    c_code = _instantiate_s23_skill(
                        sk.canonical_code,
                        fn_tok,
                        arg_pref,
                        task.entry_point,
                        task.arg_names,
                        drop_len_idx=spec.redundant_len_idx,
                    )
                    register_fn(c_code, None, origin=f"{sk.origin}+len_adapter", skill_id=f"{sk.skill_id}:len", cues=sk.cue_tokens)

        # 2. Fast Prompt-Guided Compositional Sketches (plus len_adapter & argswap)
        sk_hits, sk_ev = generate_compositional_sketches(
            task,
            prop_sig,
            spec.lemmas,
            lambda f: self._eval_public(f, task.public_examples, float_tol)[0],
            max_candidates=16,
        )
        evals += sk_ev
        for sk_code, sk_fn, sk_id, sk_cues in sk_hits:
            register_fn(sk_code, sk_fn, origin="s23_sketch", skill_id=sk_id, cues=sk_cues)

        if spec.redundant_len_idx is not None and prop_sig.arity >= 2:
            sub_spec = self._build_dropped_len_subspec(spec)
            sub_ps = compute_property_signature(sub_spec.task, enable_properties=True)
            sk_r, ev_r = generate_compositional_sketches(
                sub_spec.task,
                sub_ps,
                spec.lemmas,
                lambda f, _exs=sub_spec.task.public_examples: self._eval_public(f, _exs, float_tol)[0],
                max_candidates=8,
            )
            evals += ev_r
            sig_full = ", ".join(task.arg_names)
            kept_call = ", ".join(sub_spec.task.arg_names)
            for sk_code, _fn, sk_id, sk_cues in sk_r:
                wrapped = f"{sk_code.rstrip()}\ndef {task.entry_point}({sig_full}):\n    return _s28_sub_entry({kept_call})\n"
                register_fn(wrapped, None, origin="s23_sketch+len_adapter", skill_id=f"{sk_id}:len", cues=sk_cues)

        # 3. Canonical Stitch Hole Families
        from research.synthesis_v2_s18.stitch_learner import instantiate_stitch_template

        canon_args = tuple(f"_s18_a{i}" for i in range(prop_sig.arity))
        st_evals = 0
        for ab in s23._rank_stitch(task, prop_sig)[:32]:
            if not self.enable_code_crystal and ab.origin == "stitch_mined_train":
                continue
            if st_evals >= 260:
                break
            h_lists: list[list[str]] = []
            for h in ab.holes:
                ext = extra_hole_fillers(h.hole_kind, task, prop_sig)
                h_lists.append((ext if ext is not None else _hole_value_candidates(h.hole_kind, task, prop_sig))[: (14 if len(ab.holes) == 1 else 6)])
            for combo in itertools.product(*h_lists):
                if st_evals >= 260:
                    break
                bindings = {h.hole_name: val for h, val in zip(ab.holes, combo)}
                ck = f"stitch28:{ab.abstraction_id}:{combo}"
                c_src = instantiate_stitch_template(ab, bindings, "_s18_fn", canon_args)
                fn = s23._get_compiled(ck, c_src, "_s18_fn", task.test_setup_code)
                if fn is None:
                    continue
                st_evals += 1
                evals += 1
                if self._eval_public(fn, task.public_examples, float_tol)[0]:
                    inst = instantiate_stitch_template(ab, bindings, task.entry_point, task.arg_names)
                    register_fn(inst, None, origin=ab.origin, skill_id=f"{ab.abstraction_id}{combo}", cues=ab.cue_tokens)

        return evals

    def _select_diverse_pool(
        self,
        pool: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]],
        k: int,
        spec: CompiledTaskSpec,
    ) -> list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]]:
        if len(pool) <= k:
            return list(pool)
        idf_tbl = self.code_crystal._token_idf or self.base_s23._token_idf
        q_lems = spec.lemmas

        def _pre(item: tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]) -> float:
            c, _f, cues = item
            sc = c.combined_score
            c_lems = set(s15_normalized_lemmas(" ".join(cues))) | set(cues)
            ov = q_lems & c_lems
            sc += min(1.60, 0.22 * sum(idf_tbl.get(t, 1.5) for t in ov if idf_tbl.get(t, 1.5) >= 2.0))
            if c.origin.startswith(("s28_skeleton", "tf_", "stun_")):
                sc += 0.35
            return sc

        ordered = sorted(pool, key=lambda p: (-_pre(p), p[0].ast_size, p[0].code))
        selected: list[tuple[SynthesizedCandidate, Callable[..., Any], tuple[str, ...]]] = []
        used: set[str] = set()
        buckets: Counter[str] = Counter()

        for cand, fn, cues in ordered:
            b = cand.origin.split(":")[0].split("+")[0]
            if buckets[b] < 10 and len(selected) < k:
                selected.append((cand, fn, cues))
                used.add(cand.code)
                buckets[b] += 1
        for cand, fn, cues in ordered:
            if len(selected) >= k:
                break
            if cand.code not in used:
                selected.append((cand, fn, cues))
                used.add(cand.code)
        return selected


__all__ = [
    "TraceFactoredCEGISSynthesizer",
    "run_liquid_guarded_tournament",
]
