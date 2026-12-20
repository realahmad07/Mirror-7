"""Stage S29 — Multi-File Repository Engineer (`CCG-Repo`).

Implements:
  1. Incremental 4-Layer Crystal Codebase Graph (`ccg_repo_graph.py`),
  2. Spectrum Fault Localization (Ochiai + D*^2) + Interprocedural Dynamic Thin Slicing (`fault_localizer.py`),
  3. F1X Value-Partitioned Angelic Forest + Multi-Hunk Sandbox Repair (`angelic_repair.py`),
  4. Realistic Multi-File Repo Repair Benchmark & 100-File Scale Stress Suite (`benchmark_repos.py`).
"""
from research.ccg_repo_engineer_s29.contracts import (
    AngelicSpec,
    CandidatePatch,
    HunkEdit,
    RepairConfig,
    RepairResult,
    RepoBugTask,
    S29AuditCounter,
    SuspiciousHunk,
    audit_s29_isolation,
    bootstrap_rate_ci95,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)

__all__ = [
    "AngelicSpec",
    "CandidatePatch",
    "HunkEdit",
    "RepairConfig",
    "RepairResult",
    "RepoBugTask",
    "S29AuditCounter",
    "SuspiciousHunk",
    "audit_s29_isolation",
    "bootstrap_rate_ci95",
    "get_process_peak_rss_mb",
    "paired_bootstrap_diff_ci95",
    "verify_dcrystal_untouched",
]
