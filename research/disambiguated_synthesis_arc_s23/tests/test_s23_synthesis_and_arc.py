"""Unit & integration test suite for Stage S23 (`research/disambiguated_synthesis_arc_s23/`)."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from research.arc_agi_s20.contracts import ArcPair, ArcTask, to_grid
from research.arc_agi_s20.perception import profile_arc_task
from research.disambiguated_synthesis_arc_s23.arc_subpanels_and_canvas import (
    induce_subpanel_algebra_programs,
    induce_symbolic_output_canvas_programs,
)
from research.disambiguated_synthesis_arc_s23.arc_visual_engines import (
    induce_row_col_property_transforms,
    induce_voronoi_and_color_anchor_motion,
)
from research.disambiguated_synthesis_arc_s23.synthesis_sketch_engine import (
    generate_compositional_sketches,
)
from research.disambiguated_synthesis_arc_s23.contracts import (
    audit_s23_isolation,
    get_process_peak_rss_mb,
    verify_dcrystal_untouched,
)
from research.disambiguated_synthesis_arc_s23.docstring_parser import (
    extract_universal_docstring_examples,
    parse_single_public_mbpp_assert,
)
from research.disambiguated_synthesis_arc_s23.evaluation.run_s23_experiment import (
    REPO_ROOT,
    run_s23_experiment,
)
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import (
    ArgumentLiftedWakeSleepLibrary,
    lift_program_ast,
)
from research.disambiguated_synthesis_arc_s23.object_arc_solver import (
    ObjectArcConfig,
    ObjectCentricArcSolver,
)
from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import (
    DisagreementGuidedSynthesizer,
    generate_probe_inputs,
    run_disagreement_tournament,
)
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    SynthesizedCandidate,
)
from research.synthesis_v2_s18.property_signatures import compute_property_signature
from research.synthesis_v2_s18.sandbox import safe_exec_function


def test_ast_isolation_and_dcrystal_integrity() -> None:
    audit = audit_s23_isolation()
    assert audit["passed"] is True, f"AST isolation violations: {audit['violations']}"
    assert audit["scanned_files"] >= 8

    dc = verify_dcrystal_untouched(REPO_ROOT)
    assert dc["verified"] is True, f".dcrystal integrity failed: {dc}"


def test_universal_docstring_parser_non_doctest_formats() -> None:
    # 1. `==>` and Unicode arrow `➞`
    p_arrow = '''
def check_cube(n: int) -> bool:
    """Return True if integer n is a perfect cube.
    Examples:
    check_cube(64) ==> True
    check_cube(-1) ➞ True
    check_cube(2) ==> False
    """
'''
    exs1 = extract_universal_docstring_examples(
        p_arrow, "check_cube", arg_names=("n",), declared_arg_types=("int",), declared_ret_type="bool"
    )
    assert len(exs1) == 3
    assert exs1[0] == PublicIOExample(args=(64,), expected=True)
    assert exs1[1] == PublicIOExample(args=(-1,), expected=True)
    assert exs1[2] == PublicIOExample(args=(2,), expected=False)

    # 2. Step-chain RHS `-> 19 - 5 - 6 = 8`
    p_chain = '''
def rem_items(s, total):
    """For example:
    rem_items("5 a and 6 b", 19) -> 19 - 5 - 6 = 8
    """
'''
    exs2 = extract_universal_docstring_examples(p_chain, "rem_items", arg_names=("s", "total"))
    assert exs2 == (PublicIOExample(args=("5 a and 6 b", 19), expected=8),)

    # 3. `For x = ... the output should be ...` & `Input: ... Output: ...`
    p_prose = '''
def solve_bin(N):
    """
    For N = 150, the sum of digits will be 6 the output should be "110".
    Example 2:
        Input: N = 147
        Output: "1100"
    """
'''
    exs3 = extract_universal_docstring_examples(p_prose, "solve_bin", arg_names=("N",))
    assert len(exs3) == 2
    assert exs3[0] == PublicIOExample(args=(150,), expected="110")
    assert exs3[1] == PublicIOExample(args=(147,), expected="1100")

    # 4. Executable `encode_*` helper inverse induction strictly from `prompt`
    p_inv = '''
def encode_shift3(s: str):
    return "".join(chr(((ord(ch) + 3 - ord("a")) % 26) + ord("a")) for ch in s)

def decode_shift3(s: str):
    """Takes string encoded with encode_shift3 and returns decoded string."""
'''
    exs4 = extract_universal_docstring_examples(p_inv, "decode_shift3", arg_names=("s",))
    assert len(exs4) >= 2
    assert exs4[0] == PublicIOExample(args=("def",), expected="abc")


def test_single_public_mbpp_assert_parser() -> None:
    io_type, _ = parse_single_public_mbpp_assert("assert filter_types((1, 'a', 2), int) == ['a']", "filter_types")
    assert io_type is not None
    assert io_type.args == ((1, "a", 2), int)
    assert io_type.expected == ["a"]

    io_close, tol = parse_single_public_mbpp_assert(
        "assert math.isclose(vol_tet(10), 117.85, rel_tol=0.001)", "vol_tet"
    )
    assert io_close == PublicIOExample(args=(10,), expected=117.85)
    assert tol >= 0.001


def test_active_disagreement_prober_breaks_1example_ambiguity() -> None:
    # Classic 1-example ambiguity: on `[1, 2, 3, 4, -1] -> 4`, BOTH `len(pos)` and `max(pos)` return 4!
    task = PublicSynthesisTask(
        task_id="unit_ambig_max_vs_len",
        benchmark_id="mbpp",
        prompt_text="Write a python function to find the largest positive number from the given list.",
        entry_point="largest_pos",
        arg_names=("a0",),
        public_examples=(PublicIOExample(args=([1, 2, 3, 4, -1],), expected=4),),
    )
    prop_sig = compute_property_signature(task)
    probes = generate_probe_inputs(task, None)
    assert len(probes) >= 5

    c_len = "def largest_pos(a0):\n    return len([x for x in a0 if x > 0])\n"
    c_max = "def largest_pos(a0):\n    return max([x for x in a0 if x > 0])\n"
    fn_len = safe_exec_function(c_len, "largest_pos")
    fn_max = safe_exec_function(c_max, "largest_pos")
    assert fn_len is not None and fn_max is not None

    cand_len = SynthesizedCandidate(c_len, "stitch", "len_pos", 18, 0.5, 0.5, 1.0, True, 1.2)
    cand_max = SynthesizedCandidate(c_max, "stitch", "max_pos", 18, 0.5, 0.5, 1.0, True, 1.2)
    ranked, meta = run_disagreement_tournament(
        [(cand_len, fn_len, ()), (cand_max, fn_max, ())],
        task,
        prop_sig,
        None,
    )
    assert meta["distinguishing_probes"] >= 1
    assert ranked[0].candidate.skill_id == "max_pos"


def test_subpanel_algebra_and_symbolic_canvas() -> None:
    # Subpanel XOR mapped to relational color `most_fg`
    t_panel = ArcTask(
        task_id="unit_panel_xor",
        split="training",
        train=(
            ArcPair(
                to_grid([[2, 0, 5, 2, 2], [0, 2, 5, 0, 2]]),
                to_grid([[0, 2], [0, 0]]),
            ),
            ArcPair(
                to_grid([[3, 3, 5, 0, 3], [0, 0, 5, 3, 0]]),
                to_grid([[3, 0], [3, 0]]),
            ),
        ),
        test=(
            ArcPair(
                to_grid([[4, 0, 5, 0, 4], [4, 4, 5, 4, 0]]),
                to_grid([[4, 4], [0, 4]]),
            ),
        ),
    )
    prof, scenes = profile_arc_task(t_panel)
    progs = induce_subpanel_algebra_programs(t_panel, prof)
    assert progs, "Expected subpanel XOR algebra program to be induced"
    assert progs[0].fn(t_panel.test[0].input) == t_panel.test[0].output

    # Symbolic Output-Canvas progress bar counting 2x2 squares
    t_bar = ArcTask(
        task_id="unit_count_bar",
        split="training",
        train=(
            ArcPair(
                to_grid([[1, 1, 0, 0], [1, 1, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0]]),
                to_grid([[1, 0, 0]]),
            ),
            ArcPair(
                to_grid([[1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [0, 0, 0, 0, 0]]),
                to_grid([[1, 1, 0]]),
            ),
        ),
        test=(
            ArcPair(
                to_grid(
                    [
                        [1, 1, 0, 1, 1],
                        [1, 1, 0, 1, 1],
                        [0, 0, 0, 0, 0],
                        [0, 1, 1, 0, 0],
                        [0, 1, 1, 0, 0],
                    ]
                ),
                to_grid([[1, 1, 1]]),
            ),
        ),
    )
    prof_b, scenes_b = profile_arc_task(t_bar)
    c_progs = induce_symbolic_output_canvas_programs(t_bar, prof_b, scenes_b)
    assert any(p.fn(t_bar.test[0].input) == t_bar.test[0].output for p in c_progs)


def test_per_object_combinators_and_lifted_wake_sleep() -> None:
    # Recolor only the smallest object to the dominant foreground color (`most_fg`)
    t_obj = ArcTask(
        task_id="unit_recolor_smallest",
        split="training",
        train=(
            ArcPair(
                to_grid([[2, 2, 0, 0], [2, 2, 0, 4], [0, 0, 0, 0]]),
                to_grid([[2, 2, 0, 0], [2, 2, 0, 2], [0, 0, 0, 0]]),
            ),
            ArcPair(
                to_grid([[7, 7, 7, 0], [7, 7, 7, 0], [0, 0, 3, 0]]),
                to_grid([[7, 7, 7, 0], [7, 7, 7, 0], [0, 0, 7, 0]]),
            ),
        ),
        test=(
            ArcPair(
                to_grid([[8, 8, 0, 0], [8, 8, 0, 0], [0, 0, 0, 6]]),
                to_grid([[8, 8, 0, 0], [8, 8, 0, 0], [0, 0, 0, 8]]),
            ),
        ),
    )
    lib = ArgumentLiftedWakeSleepLibrary()
    solver = ObjectCentricArcSolver(ObjectArcConfig(), lib)
    pred1 = solver.solve_task(t_obj, record_for_wake_sleep=True)
    assert pred1.pass_at_1 is True

    # Record a second task sharing the lifted skeleton (`s23_obj_recolor`, ..., `#color_role`)
    t_obj2 = ArcTask(
        task_id="unit_recolor_smallest_2",
        split="training",
        train=t_obj.train,
        test=t_obj.test,
    )
    solver.solve_task(t_obj2, record_for_wake_sleep=True)
    sleep_res = lib.sleep_compress(max_macros=10, min_support=2)
    assert sleep_res["invented_lifted_macros"] >= 1
    assert sleep_res["after_mdl_bits"] < sleep_res["before_mdl_bits"]
    lib.freeze()
    assert lib.is_frozen is True
    with pytest.raises(RuntimeError):
        lib.record_training_solve("post_freeze", ("x",), "id", (t_obj.train[0].input,), 0, True)


def test_offline_smoke_end_to_end_and_memory_ceiling(tmp_path: Path) -> None:
    res = run_s23_experiment(reports_dir=tmp_path, offline_smoke=True, verbose=False)
    assert res["isolation_audit"]["passed"] is True
    assert 0.0 < res["peak_tracemalloc_mb"] < 256.0
    assert 0.0 < get_process_peak_rss_mb() < 256.0

    json_file = tmp_path / "s23_summary.json"
    md_file = tmp_path / "s23_research_report.md"
    assert json_file.is_file()
    assert md_file.is_file()
    loaded = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded["stage"] == "S23"
    assert str(loaded["verdict"]) in md_file.read_text(encoding="utf-8")


def test_compositional_sketches_and_orthogonal_visual_engines() -> None:
    # Part A: Compositional Sketch Engine synthesizes elementwise tuple XOR cleanly
    t_zip = PublicSynthesisTask(
        task_id="unit_tuple_xor",
        benchmark_id="unit",
        prompt_text="Write a function to perform elementwise bitwise xor on two tuples.",
        entry_point="tuple_xor",
        arg_names=("a0", "a1"),
        public_examples=(PublicIOExample(args=((10, 4, 6), (5, 2, 3)), expected=(15, 6, 5)),),
    )
    ps = compute_property_signature(t_zip, enable_properties=True)
    hits, _ev = generate_compositional_sketches(
        t_zip,
        ps,
        frozenset({"elementwise", "bitwise", "xor", "tuple"}),
        lambda f: f((10, 4, 6), (5, 2, 3)) == (15, 6, 5),
    )
    assert any(fn((7, 1, 8), (3, 5, 2)) == (4, 4, 10) for _c, fn, _sid, _cues in hits)

    # Part B: Row-uniformity predicate masking & Voronoi nearest-anchor recoloring
    t_rc = ArcTask(
        task_id="unit_row_uniform",
        split="training",
        train=(
            ArcPair(
                to_grid([[4, 4, 4], [2, 3, 2], [1, 2, 1]]),
                to_grid([[5, 5, 5], [0, 0, 0], [0, 0, 0]]),
            ),
            ArcPair(
                to_grid([[7, 3, 3], [6, 6, 6], [3, 7, 7]]),
                to_grid([[0, 0, 0], [5, 5, 5], [0, 0, 0]]),
            ),
        ),
        test=(
            ArcPair(
                to_grid([[1, 2, 1], [3, 4, 3], [8, 8, 8]]),
                to_grid([[0, 0, 0], [0, 0, 0], [5, 5, 5]]),
            ),
        ),
    )
    prof_rc, _ = profile_arc_task(t_rc)
    rc_progs = induce_row_col_property_transforms(t_rc, prof_rc)
    assert any(p.fn(t_rc.test[0].input) == t_rc.test[0].output for p in rc_progs)

    t_vor = ArcTask(
        task_id="unit_voronoi",
        split="training",
        train=(
            ArcPair(
                to_grid([[1, 0, 0, 0, 2], [1, 3, 0, 0, 2], [1, 0, 0, 3, 2]]),
                to_grid([[1, 0, 0, 0, 2], [1, 1, 0, 0, 2], [1, 0, 0, 2, 2]]),
            ),
            ArcPair(
                to_grid([[4, 0, 0, 0, 7], [4, 0, 0, 3, 7], [4, 3, 0, 0, 7]]),
                to_grid([[4, 0, 0, 0, 7], [4, 0, 0, 7, 7], [4, 4, 0, 0, 7]]),
            ),
        ),
        test=(
            ArcPair(
                to_grid([[6, 0, 0, 0, 9], [6, 3, 0, 3, 9], [6, 0, 0, 0, 9]]),
                to_grid([[6, 0, 0, 0, 9], [6, 6, 0, 9, 9], [6, 0, 0, 0, 9]]),
            ),
        ),
    )
    prof_v, sc_v = profile_arc_task(t_vor)
    v_progs = induce_voronoi_and_color_anchor_motion(t_vor, prof_v, sc_v)
    assert any(p.fn(t_vor.test[0].input) == t_vor.test[0].output for p in v_progs)
