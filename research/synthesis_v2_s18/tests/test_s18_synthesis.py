"""Comprehensive automated pytest suite for Stage S18 Program Synthesis 2.0."""
from __future__ import annotations

from pathlib import Path

from research.synthesis_v2_s18.bottom_up_oe import QuotientEGraphBottomUpEnumerator, wrap_expr_as_function
from research.synthesis_v2_s18.contracts import (
    PublicIOExample,
    PublicSynthesisTask,
    TrainCodeExample,
    audit_s18_isolation,
)
from research.synthesis_v2_s18.evaluation.run_s18_synthesis_eval import run_s18_evaluation
from research.synthesis_v2_s18.io_parser import (
    extract_docstring_public_examples,
    extract_entry_point_from_assert,
    parse_assert_to_io,
    select_mbpp_public_examples,
)
from research.synthesis_v2_s18.property_signatures import (
    compute_property_signature,
    score_passing_candidate,
)
from research.synthesis_v2_s18.sandbox import (
    eval_on_public_io,
    safe_exec_function,
)
from research.synthesis_v2_s18.stitch_learner import StitchHoleLearner, instantiate_stitch_template
from research.synthesis_v2_s18.synthesizer import ProgramSynthesizerV2


def test_s18_ast_isolation_and_python311_compat():
    audit = audit_s18_isolation()
    assert audit["passed"] is True, audit["violations"]
    assert audit["scanned_files"] >= 6


def test_sandbox_blocks_unsafe_ast_and_bounded_resource_bombs():
    # Blocked imports / calls / dunders
    assert safe_exec_function("import os\ndef f(x):\n    return os.getcwd()", "f") is None
    assert safe_exec_function("def f(x):\n    return eval(x)", "f") is None
    assert safe_exec_function("def f(x):\n    return x.__class__.__bases__", "f") is None

    # Infinite while loop halted by _BoundedStepInjector
    fn_loop = safe_exec_function("def f(x):\n    while True:\n        x += 1\n    return x", "f", max_steps=200)
    assert fn_loop is not None
    ok, _ = eval_on_public_io(fn_loop, [PublicIOExample((1,), 2)])
    assert ok is False

    # Nested list comprehension OOM bomb halted by _SafeCompStepInjector
    fn_comp = safe_exec_function(
        "def f(n):\n    return [[0 for _ in range(n)] for _ in range(n)]",
        "f",
        max_steps=300,
    )
    assert fn_comp is not None
    ok_c, _ = eval_on_public_io(fn_comp, [PublicIOExample((500,), [])])
    assert ok_c is False

    # Giant exponent, sequence replication, and bit-shift halted by _SafeOpsRewriter
    fn_pow = safe_exec_function("def f(a, b):\n    return a ** b", "f")
    assert fn_pow is not None
    assert eval_on_public_io(fn_pow, [PublicIOExample((9, 9999), 0)])[0] is False

    fn_mul = safe_exec_function("def f(s, n):\n    return s * n", "f")
    assert fn_mul is not None
    assert eval_on_public_io(fn_mul, [PublicIOExample(("abcd", 100000), "")])[0] is False

    fn_sh = safe_exec_function("def f(a, b):\n    return a << b", "f")
    assert fn_sh is not None
    assert eval_on_public_io(fn_sh, [PublicIOExample((1, 50000), 0)])[0] is False

    # Nested 2D matrix multiply OOM bomb (`[[0] * n] * n` cloned via row[:]) blocked by _seq_element_weight
    fn_mat = safe_exec_function(
        "def f(n):\n    return [row[:] for row in [[0] * n] * n]",
        "f",
    )
    assert fn_mat is not None
    assert eval_on_public_io(fn_mat, [PublicIOExample((12345,), [])])[0] is False
    assert eval_on_public_io(fn_mat, [PublicIOExample((100,), [])])[0] is False

    # AugAssign bypasses (*=, **=, <<=) and bytearray(n) blocked cleanly
    fn_aug_mul = safe_exec_function("def f(s, n):\n    s *= n\n    return s", "f")
    assert fn_aug_mul is not None and eval_on_public_io(fn_aug_mul, [PublicIOExample(("abcd", 10000), "")])[0] is False

    fn_aug_pow = safe_exec_function("def f(a, b):\n    a **= b\n    return a", "f")
    assert fn_aug_pow is not None and eval_on_public_io(fn_aug_pow, [PublicIOExample((9, 9999), 0)])[0] is False

    fn_aug_sh = safe_exec_function("def f(a, b):\n    a <<= b\n    return a", "f")
    assert fn_aug_sh is not None and eval_on_public_io(fn_aug_sh, [PublicIOExample((1, 50000), 0)])[0] is False

    fn_ba = safe_exec_function("def f(n):\n    return bytearray(n)", "f")
    assert fn_ba is not None and eval_on_public_io(fn_ba, [PublicIOExample((100000,), bytearray())])[0] is False


def test_public_io_parser_handles_asserts_and_docstring_styles():
    assert extract_entry_point_from_assert("assert int(my_fn(5, 3)) == 8") == "my_fn"
    io1 = parse_assert_to_io("assert math.isclose(area(2), 12.566, rel_tol=1e-2)", "area")
    assert io1 is not None and io1.args == (2,) and abs(io1.expected - 12.566) < 1e-6

    # Policy exposes 1 example for non-ambiguous outputs, 2 ONLY for boolean/ambiguous (>=3 tests)
    ios_num, pol_num = select_mbpp_public_examples(
        ["assert foo([1, 2, 3]) == 6", "assert foo([4, 5]) == 9", "assert foo([0]) == 0"],
        "foo",
    )
    assert len(ios_num) == 1 and pol_num == "first_only"

    ios_bool, pol_bool = select_mbpp_public_examples(
        ["assert is_ok(2) == True", "assert is_ok(3) == False", "assert is_ok(4) == True"],
        "is_ok",
    )
    assert len(ios_bool) == 2 and pol_bool == "first_two_ambiguous_or_bool"

    doc = '''def demo(xs):
    """Demo function.
    >>> demo([1, 2, 3])
    6
    demo([4, 5]) => 9
    demo([10]) -> 10
    demo([2, 2]) == 4
    """
'''
    parsed = extract_docstring_public_examples(doc, "demo", max_examples=4)
    assert len(parsed) == 4
    assert parsed[0] == PublicIOExample(([1, 2, 3],), 6)
    assert parsed[1] == PublicIOExample(([4, 5],), 9)


def test_stitch_hole_learner_mines_mdl_abstractions():
    train = [
        TrainCodeExample("t1", "add two lists", "def f1(a, b):\n    return list(map(lambda x, y: x + y, a, b))", "f1", ("a", "b")),
        TrainCodeExample("t2", "multiply two lists", "def f2(u, v):\n    return list(map(lambda p, q: p * q, u, v))", "f2", ("u", "v")),
        TrainCodeExample("t3", "subtract two lists", "def f3(m, n):\n    return list(map(lambda i, j: i - j, m, n))", "f3", ("m", "n")),
    ]
    learner = StitchHoleLearner(min_support=2)
    stats = learner.fit(train)
    assert stats["mined_hole_abstractions"] >= 1
    assert stats["stitch_mdl_gain_bits"] > 0
    assert stats["raw_train_corpus_bits"] - stats["compressed_corpus_bits"] == stats["stitch_mdl_gain_bits"]
    assert sum(a.mdl_gain_bits for a in learner.learned_abstractions) == stats["stitch_mdl_gain_bits"]
    assert sum(a.support_count for a in learner.learned_abstractions) == stats["covered_train_tasks"]
    binop_abs = [a for a in learner.learned_abstractions if any(h.hole_kind == "binop" for h in a.holes)]
    assert binop_abs, "Expected Stitch to mine a binop hole abstraction from element-wise map train tasks"

    # Instantiate mined abstraction with an UNSEEN operator (`%`)!
    ab = binop_abs[0]
    bindings = {h.hole_name: ("%" if h.hole_kind == "binop" else "list") for h in ab.holes}
    code = instantiate_stitch_template(ab, bindings, "mod_lists", ("xs", "ys"))
    fn = safe_exec_function(code, "mod_lists")
    assert fn is not None
    assert fn([10, 7, 9], [3, 4, 5]) == [1, 3, 4]


def test_qe_oe_bottom_up_merges_equivalents_and_composes():
    # Unseen composition: len(str(a + b))
    task = PublicSynthesisTask(
        "unit_len_sum",
        "mbpp",
        "Return number of digits in sum of two integers",
        "digit_len_sum",
        ("a", "b"),
        (PublicIOExample((9875, 10), 4), PublicIOExample((50, 60), 3)),
    )
    ps = compute_property_signature(task)
    enum = QuotientEGraphBottomUpEnumerator(max_depth=2, max_eclasses=340, max_evals=1600)
    res = enum.search(task, ps)
    assert res.oe_merges > 20, "Expected Quotient E-Graph OE to collapse equivalent sub-expressions"
    assert len(res.solutions) >= 1
    found_generalizing = False
    for expr_code, imps, _ in res.solutions:
        code = wrap_expr_as_function(expr_code, imps, task.entry_point, task.arg_names)
        fn = safe_exec_function(code, task.entry_point)
        if fn is not None and fn(999, 1) == 4 and fn(10, 90) == 3:
            found_generalizing = True
            break
    assert found_generalizing, f"Expected generalizing composition in {[s[0] for s in res.solutions]}"

    # O(k) tuple lookup composition: (min(xs), max(xs))
    tup_task = PublicSynthesisTask(
        "unit_minmax",
        "mbpp",
        "Return tuple of minimum and maximum elements",
        "mm",
        ("xs",),
        (PublicIOExample(([4, 1, 9, 2],), (1, 9)),),
    )
    ps2 = compute_property_signature(tup_task)
    res2 = enum.search(tup_task, ps2)
    assert res2.solutions, "Expected O(k) QE-OE tuple lookup to synthesize (min(xs), max(xs))"


def test_property_signatures_resonator_and_anti_overfitting_reranker():
    task = PublicSynthesisTask(
        "unit_even",
        "mbpp",
        "Check whether the given integer is even",
        "check_even",
        ("n",),
        (PublicIOExample((1,), False), PublicIOExample((2,), True)),
    )
    ps = compute_property_signature(task)
    assert "out_bool" in ps.active_properties
    assert len(ps.resonator_factors) == 3

    code_even = "def check_even(n):\n    return n % 2 == 0\n"
    code_prime = "def check_even(n):\n    return n >= 2 and all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))\n"
    fn_e = safe_exec_function(code_even, "check_even")
    fn_p = safe_exec_function(code_prime, "check_even")
    assert fn_e is not None and fn_p is not None
    sc_e = score_passing_candidate(code_even, fn_e, task, ps, origin="oe_bottom_up")[0]
    sc_p = score_passing_candidate(code_prime, fn_p, task, ps, origin="universal_combinator")[0]
    assert sc_e > sc_p, f"Expected is_even ({sc_e}) to outrank spurious is_prime ({sc_p}) on even prompt"


def test_cegis_monotone_repair_and_edge_guard():
    # Multi-example task where empty input returns None, non-empty returns max(xs)
    task = PublicSynthesisTask(
        "unit_safe_max",
        "humaneval",
        "Return maximum element in list, or None if list is empty",
        "safe_max",
        ("xs",),
        (PublicIOExample(([1, 5, 2],), 5), PublicIOExample(([],), None)),
        ("list_int",),
        "int",
    )
    synth = ProgramSynthesizerV2(enable_cegis=True)
    synth.freeze()
    res = synth.synthesize(task)
    assert res["solved_public"] is True
    fn = safe_exec_function(res["code"], "safe_max")
    assert fn is not None
    assert fn([10, 3, 7]) == 10 and fn([]) is None


def test_s18_offline_smoke_full_pipeline_and_ablations(tmp_path: Path):
    res = run_s18_evaluation(reports_dir=tmp_path, offline_smoke=True)
    assert res["all_gates_passed"] is True, res["gates"]
    assert 0.0 < res["peak_tracemalloc_mb"] < 256.0
    assert 0.0 < res["peak_process_rss_mb"] < 256.0
    assert (tmp_path / "s18_summary.json").is_file()
    assert (tmp_path / "s18_research_report.md").is_file()
    for vid in ("s18_full", "no_stitch_holes", "no_oe_bottom_up", "no_property_signatures", "no_cegis"):
        assert vid in res["variants"]
        assert "mbpp_pass_at_1_ci95" in res["variants"][vid]
        assert "humaneval_pass_at_1_ci95" in res["variants"][vid]
