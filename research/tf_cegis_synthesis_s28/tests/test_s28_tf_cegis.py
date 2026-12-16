"""Unit & integration tests for Stage S28 Trace-Factored Bidirectional `egglog` CEGIS & Code Crystal."""
from __future__ import annotations

from pathlib import Path
import tempfile

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from research.synthesis_v2_s18.sandbox import safe_exec_function
from research.tf_cegis_synthesis_s28.code_crystal import PermissiveCodeCrystal
from research.tf_cegis_synthesis_s28.contracts import (
    GaloisDescriptor32B,
    PublicIOExample,
    PublicSynthesisTask,
    T_INT,
    T_STR,
    TrainCodeExample,
    audit_s28_isolation,
    verify_dcrystal_untouched,
)
from research.tf_cegis_synthesis_s28.evaluation.run_s28_experiment import (
    REPO_ROOT,
    _ZeroLeakageRowGuard,
    run_experiment,
)
from research.tf_cegis_synthesis_s28.skeletons_stun import (
    stun_branch_unify,
    synthesize_from_12_skeletons,
)
from research.tf_cegis_synthesis_s28.spec_compiler import compile_liquid_spec
from research.tf_cegis_synthesis_s28.synthesizer_s28 import TraceFactoredCEGISSynthesizer
from research.tf_cegis_synthesis_s28.tf_cegis import (
    ProbeAugmentedEgglogEGraph,
    bidirectional_witness_join,
)


def test_s28_ast_isolation_and_dcrystal_vault() -> None:
    iso = audit_s28_isolation()
    assert iso["passed"] is True, f"AST isolation violations: {iso['violations']}"
    assert iso["scanned_files"] >= 7

    dc = verify_dcrystal_untouched(REPO_ROOT)
    assert dc["exists"] is True
    assert dc["verified"] is True


def test_galois_descriptor_32b_lattice_laws_and_serialization() -> None:
    g1 = GaloisDescriptor32B.alpha_values([2, 4, 8])
    g2 = GaloisDescriptor32B.alpha_values([4, 6, 10])
    assert len(g1.to_bytes32()) == 32
    assert GaloisDescriptor32B.from_bytes32(g1.to_bytes32()) == g1

    meet12 = g1.meet(g2)
    assert not meet12.is_bottom
    assert meet12.num_lo == 4
    assert meet12.num_hi == 8

    g_str = GaloisDescriptor32B.alpha_values(["abc", "def"])
    assert (g1.meet(g_str).type_mask & (T_INT | T_STR)) == 0
    assert g1.meet(g_str).is_bottom


def test_permissive_code_crystal_mining_and_32b_cache_roundtrip() -> None:
    sample_train = [
        TrainCodeExample(
            task_id="mbpp:611",
            prompt_text="Write a function to find sum of squares of even numbers in a list.",
            code="def sum_even_sq(nums):\n    return sum(x * x for x in nums if x % 2 == 0)\n",
            entry_point="sum_even_sq",
            arg_names=("nums",),
            sample_io=(PublicIOExample(args=([1, 2, 3, 4],), expected=20),),
        ),
        TrainCodeExample(
            task_id="mbpp:612",
            prompt_text="Write a function to find sum of cubes of even numbers in a list.",
            code="def sum_even_cb(nums):\n    return sum(x ** 3 for x in nums if x % 2 == 0)\n",
            entry_point="sum_even_cb",
            arg_names=("nums",),
            sample_io=(PublicIOExample(args=([1, 2, 3],), expected=8),),
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        c1 = PermissiveCodeCrystal(cache_dir=Path(tmp), target_min_entries=50, max_entries=2000)
        st1 = c1.build_or_load(sample_train, max_stdlib_files=6, allow_disk_cache=True)
        assert st1["total_entries"] >= 100
        assert st1["loaded_from_disk_cache"] is False

        c2 = PermissiveCodeCrystal(cache_dir=Path(tmp), target_min_entries=50, max_entries=2000)
        st2 = c2.build_or_load(sample_train, max_stdlib_files=6, allow_disk_cache=True)
        assert st2["loaded_from_disk_cache"] is True
        assert st2["total_entries"] == st1["total_entries"]


def test_liquid_precondition_blocks_invalid_negative_and_empty_probes() -> None:
    task = PublicSynthesisTask(
        task_id="unit:pos_max",
        benchmark_id="unit",
        prompt_text="Given a non-empty list of positive integers, return the maximum value.",
        entry_point="max_pos",
        arg_names=("xs",),
        public_examples=(PublicIOExample(args=([3, 7, 2],), expected=7),),
    )
    spec = compile_liquid_spec(task)
    assert spec.arg_preconditions[0].non_empty is True
    assert spec.arg_preconditions[0].strictly_positive is True
    assert not spec.accepts_args(([],))
    assert not spec.accepts_args(([-3, 0, 5],))
    assert len(spec.inline_probes) == 4
    for pr in spec.inline_probes:
        assert spec.accepts_args(pr)


def test_probe_augmented_egglog_prevents_1example_collision_and_deduces_comprehension() -> None:
    # Single-example MBPP ambiguity: `(10, 20) -> 400` where `a1 * a1 == 400` AND `2 * (a0 * a1) == 400`!
    task_arith = PublicSynthesisTask(
        task_id="unit: area2",
        benchmark_id="unit",
        prompt_text="Calculate twice the product of base and height.",
        entry_point="twice_prod",
        arg_names=("b", "h"),
        public_examples=(PublicIOExample(args=(10, 20), expected=400),),
    )
    spec_a = compile_liquid_spec(task_arith)
    g_a = ProbeAugmentedEgglogEGraph(spec_a)
    g_a.build_forward_layers()
    hits_a, _ = bidirectional_witness_join(spec_a, g_a)
    exprs_a = [h.code for h in hits_a]
    assert any("b" in e and "h" in e for e in exprs_a)

    # Comprehension witness deduction from 1 list example: `[1, 2, 3, 4] -> [5, 7]` (`2*x + 1` for `x > 1` or odd/even!)
    task_comp = PublicSynthesisTask(
        task_id="unit:filt_map",
        benchmark_id="unit",
        prompt_text="Return squares of all even integers in the list.",
        entry_point="even_squares",
        arg_names=("nums",),
        public_examples=(PublicIOExample(args=([1, 2, 3, 4, 5, 6],), expected=[4, 16, 36]),),
    )
    spec_c = compile_liquid_spec(task_comp)
    g_c = ProbeAugmentedEgglogEGraph(spec_c)
    g_c.build_forward_layers()
    hits_c, _ = bidirectional_witness_join(spec_c, g_c)
    assert any(h.origin == "tf_bwd_comprehension_witness" for h in hits_c)
    synth_c = TraceFactoredCEGISSynthesizer(enable_code_crystal=False)
    res_c = synth_c.synthesize(task_comp)
    assert res_c["solved_public"] is True
    fn = safe_exec_function(res_c["code"], "even_squares")
    assert fn is not None
    assert fn([2, 3, 8, 9, 10]) == [4, 64, 100]


def test_12_skeletons_and_stun_unification() -> None:
    # Skeleton 6 Masked-Position Lens Traversal: sort only indices divisible by 3
    task_lens = PublicSynthesisTask(
        task_id="unit:lens3",
        benchmark_id="unit",
        prompt_text="Sort elements at indices divisible by three while keeping all other indices unchanged.",
        entry_point="sort_div3_idx",
        arg_names=("arr",),
        public_examples=(
            PublicIOExample(args=([9, 2, 3, 1, 5, 6, 4],), expected=[1, 2, 3, 4, 5, 6, 9]),
        ),
    )
    spec_l = compile_liquid_spec(task_lens)
    sk_hits, _ = synthesize_from_12_skeletons(spec_l)
    assert sk_hits
    fn_l = safe_exec_function(sk_hits[0].code, "sort_div3_idx")
    assert fn_l is not None
    assert fn_l([30, 7, 8, 10, 9, 2, 20]) == [10, 7, 8, 20, 9, 2, 30]

    # STUN 2-branch unification: empty list returns -1, otherwise sum of elements
    task_stun = PublicSynthesisTask(
        task_id="unit:stun",
        benchmark_id="unit",
        prompt_text="Return -1 if xs is empty, otherwise return sum of xs.",
        entry_point="sum_or_neg1",
        arg_names=("xs",),
        public_examples=(
            PublicIOExample(args=([],), expected=-1),
            PublicIOExample(args=([4, 5, 6],), expected=15),
        ),
    )
    spec_s = compile_liquid_spec(task_stun)
    g_s = ProbeAugmentedEgglogEGraph(spec_s)
    g_s.build_forward_layers()
    st_hits, _ = stun_branch_unify(spec_s, g_s)
    assert st_hits
    fn_s = safe_exec_function(st_hits[0].code, "sum_or_neg1")
    assert fn_s is not None
    assert fn_s([]) == -1
    assert fn_s([10, 20]) == 30


def test_synthesizer_angelic_hunk_api_and_zero_leakage_guard() -> None:
    leaked = []
    guard = _ZeroLeakageRowGuard(
        {"prompt": "def f(x): pass", "code": "SECRET"},
        frozenset({"code"}),
        lambda k: leaked.append(k),
    )
    assert guard["prompt"] == "def f(x): pass"
    try:
        _ = guard["code"]
        raise AssertionError("Expected PermissionError")
    except PermissionError:
        pass
    assert leaked == ["code"]

    synth = TraceFactoredCEGISSynthesizer(enable_code_crystal=False)
    res = synth.synthesize_angelic_hunk(
        arg_names=("x", "y"),
        angelic_io_pairs=[((3, 4), 25), ((5, 12), 169)],
        prompt_hint="Return sum of squares of x and y",
    )
    assert res["solved_public"] is True
    ok_safe, _ = ZeroTrustSandboxJudge.is_ast_safe(res["code"])
    assert ok_safe is True
    fn = safe_exec_function(res["code"], "_s28_angelic_patch")
    assert fn is not None
    assert fn(6, 8) == 100


def test_s28_offline_smoke_end_to_end() -> None:
    summary = run_experiment(offline_smoke=True, write_reports=False)
    assert summary["mode"] == "offline_smoke"
    assert summary["gates"]["G3_zero_broken_or_unsafe_emissions"] is True
    assert summary["gates"]["G5_zero_leakage_and_integrity"] is True
    assert summary["code_crystal"]["total_entries"] > 0
