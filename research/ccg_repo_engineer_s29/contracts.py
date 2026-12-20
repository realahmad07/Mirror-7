"""Contracts, telemetry, statistical helpers, and integrity audits for Stage S29 (`CCG-Repo`).

100% pure Python stdlib (0 neural libs, 0 numpy/scipy/sklearn, 0 external APIs).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence


EXPECTED_DCRYSTAL_SHA256 = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"

FORBIDDEN_NON_NEURAL_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "transformers",
        "sentence_transformers",
        "openai",
        "anthropic",
        "google",
        "numpy",
        "scipy",
        "sklearn",
        "scikit_learn",
        "lightgbm",
        "xgboost",
        "catboost",
        "onnxruntime",
        "vllm",
        "llama_cpp",
        "cv2",
        "PIL",
    }
)


@dataclass(frozen=True)
class SymbolInfo:
    """Layer-1 symbol definition entry in `CCG-Repo`."""

    fqn: str
    kind: str  # "module" | "class" | "function" | "method"
    rel_path: str
    name: str
    lineno: int
    end_lineno: int
    params: tuple[str, ...] = ()
    defaults: tuple[str, ...] = ()
    param_annotations: tuple[tuple[str, str], ...] = ()
    return_annotation: str = ""
    bases: tuple[str, ...] = ()
    mro: tuple[str, ...] = ()
    tokens: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DataflowEdge:
    """Layer-2 interprocedural call or SSA def-use edge."""

    kind: str  # "ssa_def_use" | "call_arg" | "call_ret" | "attr_def_use" | "call"
    src_file: str
    src_func: str
    src_line: int
    src_var: str
    dst_file: str
    dst_func: str
    dst_line: int
    dst_var: str


@dataclass(frozen=True)
class TypeSignatureInfo:
    """Layer-3 flow-sensitive inferred type & exception signature for a callable."""

    fqn: str
    param_types: dict[str, str] = field(default_factory=dict)
    return_type: str = "Any"
    may_return_none: bool = False
    raised_exceptions: frozenset[str] = frozenset()
    arity: int = 0


@dataclass(frozen=True)
class TestExecutionRecord:
    """Layer-4 per-test execution outcome and bit-packed statement coverage."""

    test_id: str
    passed: bool
    covered_bitmask: int
    covered_func_bitmask: int
    duration_ms: float
    failure_file: str = ""
    failure_line: int = 0
    failure_expr_vars: tuple[str, ...] = ()
    failure_called_funcs: tuple[str, ...] = ()
    error_type: str = ""
    error_message: str = ""


@dataclass(frozen=True)
class SuspiciousHunk:
    """Ranked suspicious statement/expression target from SBFL + Dynamic Thin Slicing."""

    rel_path: str
    func_fqn: str
    lineno: int
    source_line: str
    ochiai: float
    dstar2: float
    dstar2_norm: float
    thin_slice_dist: int  # 0..N if on backward thin slice; 999 if off-slice
    combined_score: float
    ef: int
    ep: int
    nf: int
    np: int
    stmt_index: int = -1


@dataclass(frozen=True)
class AngelicObservation:
    """Single runtime environment -> angelic target value observation."""

    env: dict[str, Any]
    original_value: Any
    angelic_value: Any
    is_failing_test: bool
    test_id: str


@dataclass(frozen=True)
class AngelicSpec:
    """F1X value-partitioned angelic I/O specification for a suspicious hunk."""

    hunk: SuspiciousHunk
    target_kind: str  # "return_expr" | "assign_rhs" | "condition" | "augassign_rhs" | "default_arg" | "call_arg"
    target_ast_src: str
    var_names: tuple[str, ...]
    observations: tuple[AngelicObservation, ...]
    affected_pass_tests: tuple[str, ...]
    failing_tests: tuple[str, ...]


@dataclass(frozen=True)
class HunkEdit:
    """Single localized AST/line edit inside one repository file."""

    rel_path: str
    lineno: int
    original_line: str
    replacement_line: str
    func_fqn: str = ""
    edit_kind: str = ""


@dataclass(frozen=True)
class CandidatePatch:
    """Single-hunk or coupled multi-hunk repository patch."""

    edits: tuple[HunkEdit, ...]
    origin: str  # e.g. "angelic_s28_cegis", "angelic_expr_synth", "coupled_2hunk_angelic", "blind_op_mut"
    ast_safe: bool = True
    affected_tests_passed: bool = False
    full_suite_passed: bool = False
    regressions: int = 0
    unified_diff: str = ""


@dataclass(frozen=True)
class RepairConfig:
    """Configuration toggles for Stage S29 and controlled ablations."""

    enable_thin_slicing: bool = True
    enable_angelic_synthesis: bool = True
    enable_multi_hunk: bool = True
    enable_s28_cegis: bool = True
    max_top_hunks: int = 10
    max_coupled_pairs: int = 12
    max_candidates_per_hunk: int = 24
    max_total_sandbox_evals: int = 64
    sandbox_timeout_s: float = 4.0


@dataclass(frozen=True)
class RepairResult:
    """Structured outcome of `CCGRepoRepairEngine.repair_repository`."""

    solved: bool
    patch: CandidatePatch | None
    regressions: int
    tests_total: int
    tests_passed_before: int
    tests_passed_after: int
    top_hunks: tuple[SuspiciousHunk, ...]
    localization_ms: float
    angelic_ms: float
    synthesis_ms: float
    verification_ms: float
    total_warm_ms: float
    sandbox_evals: int
    angelic_specs_extracted: int
    s28_cegis_calls: int
    s28_cegis_hits: int
    unsafe_candidates_rejected: int
    origin: str


@dataclass(frozen=True)
class RepoBugTask:
    """Benchmark repository bug-fix task (solver NEVER sees `task_id` or `category`)."""

    task_id: str
    category: str
    expected_hunks: int
    files: Mapping[str, str]
    test_files: Mapping[str, str]
    description: str


@dataclass
class S29AuditCounter:
    """Runtime integrity & safety counters audited in `G4_zero_unsafe_and_integrity`."""

    candidate_patches_checked: int = 0
    unsafe_patches_rejected: int = 0
    unsafe_patches_emitted: int = 0
    syntax_error_patches_emitted: int = 0
    total_regressions_emitted: int = 0


def get_process_peak_rss_mb() -> float:
    """Return honest 64-bit OS peak working set / RSS in MB (Windows & POSIX)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(usage / (1024.0 * 1024.0), 3)
        return round(usage / 1024.0, 3)
    except Exception:
        return 0.0


def verify_dcrystal_untouched(repo_root: Path) -> dict[str, Any]:
    """Verify frozen v1 `.dcrystal` artifact SHA-256 is byte-for-byte unchanged."""
    path = repo_root / "restorevalutecrytaled" / "mirror_crystal_all_datasets.dcrystal"
    if not path.exists():
        return {"exists": False, "sha256": "", "expected_sha256": EXPECTED_DCRYSTAL_SHA256, "matches": False}
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    return {
        "exists": True,
        "sha256": digest,
        "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
        "matches": digest == EXPECTED_DCRYSTAL_SHA256,
    }


def audit_s29_isolation(pkg_root: Path) -> dict[str, Any]:
    """AST-audit all Python files under `research/ccg_repo_engineer_s29/` for forbidden neural/ML imports."""
    violations: list[dict[str, Any]] = []
    files_scanned = 0
    for py_file in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        files_scanned += 1
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_NON_NEURAL_IMPORTS:
                        violations.append(
                            {"file": str(py_file.relative_to(pkg_root)), "line": node.lineno, "import": alias.name}
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_NON_NEURAL_IMPORTS:
                    violations.append(
                        {"file": str(py_file.relative_to(pkg_root)), "line": node.lineno, "import": node.module}
                    )
    return {
        "files_scanned": files_scanned,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def bootstrap_rate_ci95(outcomes: Sequence[int], n_resamples: int = 2000, seed: int = 2901) -> dict[str, float]:
    """Deterministic percentile bootstrap 95% CI for a binary outcome vector."""
    n = len(outcomes)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean = sum(outcomes) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        s = sum(outcomes[rng.randrange(n)] for _ in range(n))
        samples.append(s / n)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def paired_bootstrap_diff_ci95(
    a_outcomes: Sequence[int],
    b_outcomes: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 2902,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for `mean(a) - mean(b)`."""
    n = min(len(a_outcomes), len(b_outcomes))
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_le_zero": 1.0}
    diffs = [a_outcomes[i] - b_outcomes[i] for i in range(n)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    le_zero = 0
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
        if s <= 0.0:
            le_zero += 1
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {
        "delta": round(mean_diff, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "p_le_zero": round(le_zero / n_resamples, 4),
    }


def normalize_rel_path(path: Path | str, root: Path) -> str:
    """Return forward-slash relative path string."""
    p = Path(path)
    if p.is_absolute():
        try:
            p = p.relative_to(root)
        except ValueError:
            pass
    return p.as_posix()


def blake2b_128_hex(data: bytes) -> str:
    """Compute 128-bit BLAKE2b content hash (16 bytes -> 32 hex chars)."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


__all__ = [
    "AngelicObservation",
    "AngelicSpec",
    "CandidatePatch",
    "DataflowEdge",
    "EXPECTED_DCRYSTAL_SHA256",
    "FORBIDDEN_NON_NEURAL_IMPORTS",
    "HunkEdit",
    "RepairConfig",
    "RepairResult",
    "RepoBugTask",
    "S29AuditCounter",
    "SuspiciousHunk",
    "SymbolInfo",
    "TestExecutionRecord",
    "TypeSignatureInfo",
    "audit_s29_isolation",
    "blake2b_128_hex",
    "bootstrap_rate_ci95",
    "get_process_peak_rss_mb",
    "normalize_rel_path",
    "paired_bootstrap_diff_ci95",
    "verify_dcrystal_untouched",
]
