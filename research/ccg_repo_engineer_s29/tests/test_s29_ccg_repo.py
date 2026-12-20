"""Unit and integration tests for Stage S29 (`CCG-Repo` Multi-File Repository Engineer)."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

from research.ccg_repo_engineer_s29.angelic_repair import CCGRepoRepairEngine, check_hunk_edit_ast_safe
from research.ccg_repo_engineer_s29.benchmark_repos import (
    build_100_file_scale_repo,
    build_s29_benchmark_tasks,
    materialize_repo_task,
)
from research.ccg_repo_engineer_s29.ccg_repo_graph import CCGRepoGraph
from research.ccg_repo_engineer_s29.contracts import (
    HunkEdit,
    RepairConfig,
    audit_s29_isolation,
    verify_dcrystal_untouched,
)
from research.ccg_repo_engineer_s29.fault_localizer import FaultLocalizer

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]


def test_ccg_repo_four_layers_and_incremental_100_files() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="test_s29_100_"))
    try:
        meta = build_100_file_scale_repo(tmp, num_modules=100)
        g = CCGRepoGraph(tmp)
        stats = g.build(include_tests=True)
        assert stats["files_indexed"] == 100
        assert stats["total_loc"] >= 10_000
        assert stats["l1_symbols"] >= 1_000
        assert stats["l1_classes"] >= 98
        assert stats["l2_dataflow_edges"] > 0
        assert stats["l2_call_edges"] > 0
        assert stats["l3_type_signatures"] >= 1_000

        # Verify C3 MRO across 3-level hierarchy
        mro = g.class_mro.get("scale100.mod_042.Worker_042", ())
        assert "scale100.base_models.ScaledNode" in mro
        assert "scale100.base_models.BaseNode" in mro

        # Incremental single-file dirty update must be <= 10 ms (median of 3 warm edits)
        dirty = tmp / str(meta["dirty_target_file"])
        base_txt = dirty.read_text(encoding="utf-8")
        times_ms: list[float] = []
        for idx in range(3):
            new_bytes = (base_txt + f"\n# dirty_touch_{idx}\n").encode("utf-8")
            dirty.write_bytes(new_bytes)
            upd = g.update_file(str(meta["dirty_target_file"]), source_bytes=new_bytes)
            assert upd["changed"] is True
            times_ms.append(float(upd["elapsed_ms"]))
        assert sorted(times_ms)[1] <= 10.0

        # No-op hash check
        noop = g.update_file(str(meta["dirty_target_file"]), source_bytes=new_bytes)
        assert noop["changed"] is False

        # Layer-4 spectrum collection
        spec = g.collect_test_spectrum(test_files=[str(meta["test_file"])])
        assert spec.total_passed == 3
        assert spec.total_failed == 1
        assert len(spec.idx_to_stmt) > 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_thin_slicing_beats_pure_sbfl_on_distractors() -> None:
    tasks = {t.task_id: t for t in build_s29_benchmark_tasks()}
    task = tasks["repo_23_pipeline_distractors"]
    tmp = Path(tempfile.mkdtemp(prefix="test_s29_ts_"))
    try:
        materialize_repo_task(task, tmp)
        g = CCGRepoGraph(tmp)
        g.build(include_tests=True)
        g.collect_test_spectrum()
        loc = FaultLocalizer(g)

        ranked_ts = loc.localize(enable_thin_slicing=True, top_k=10)
        ranked_no_ts = loc.localize(enable_thin_slicing=False, top_k=10)

        idx_ts = next((i for i, h in enumerate(ranked_ts) if h.rel_path == "pipe/transform.py"), 999)
        idx_no_ts = next((i for i, h in enumerate(ranked_no_ts) if h.rel_path == "pipe/transform.py"), 999)
        assert idx_ts <= 2
        assert idx_ts < idx_no_ts
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_angelic_repair_single_and_coupled_two_hunk() -> None:
    tasks = {t.task_id: t for t in build_s29_benchmark_tasks()}
    engine = CCGRepoRepairEngine(config=RepairConfig(enable_s28_cegis=True))

    # Single-hunk angelic formula task
    tmp1 = Path(tempfile.mkdtemp(prefix="test_s29_ang_"))
    try:
        materialize_repo_task(tasks["repo_13_units_convert"], tmp1)
        res1 = engine.repair_repository(tmp1)
        assert res1.solved is True
        assert res1.regressions == 0
        assert res1.patch is not None
        assert res1.patch.ast_safe is True
    finally:
        shutil.rmtree(tmp1, ignore_errors=True)

    # Coupled 2-hunk cross-file task
    tmp2 = Path(tempfile.mkdtemp(prefix="test_s29_2h_"))
    try:
        materialize_repo_task(tasks["repo_18_order_2hunk"], tmp2)
        res2 = engine.repair_repository(tmp2)
        assert res2.solved is True
        assert res2.regressions == 0
        assert res2.patch is not None
        assert len(res2.patch.edits) == 2
        assert len({e.rel_path for e in res2.patch.edits}) == 2
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)


def test_ast_safety_rejects_unsafe_hunks() -> None:
    bad_edit = HunkEdit(
        rel_path="mod.py",
        lineno=2,
        original_line="    return x + 1",
        replacement_line="    return eval('x + 1')",
    )
    ok, reason = check_hunk_edit_ast_safe(bad_edit, "def f(x):\n    return eval('x + 1')\n")
    assert ok is False
    assert "Blocked" in reason


def test_isolation_and_dcrystal_integrity() -> None:
    iso = audit_s29_isolation(PKG_ROOT)
    assert iso["passed"] is True
    assert iso["violations"] == []

    dc = verify_dcrystal_untouched(REPO_ROOT)
    assert dc["matches"] is True
