"""Stage S25 Contracts, Memory Telemetry, AST Isolation & Vault Integrity Audits.

Pure Python 3.11+ stdlib only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Sequence

S25_STAGE_ID: str = "S25"
S25_PROTOCOL_VERSION: str = "s25-production-unification-v1"
MEMORY_CEILING_MB: float = 256.0
EXPECTED_DCRYSTAL_SHA256: str = (
    "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"
)
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DCRYSTAL_REL_PATH: Path = Path("restorevalutecrytaled") / "mirror_crystal_all_datasets.dcrystal"

BANNED_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "transformers",
        "diffusers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "openai",
        "anthropic",
        "cohere",
        "mistralai",
        "google.generativeai",
        "google.genai",
        "litellm",
        "langchain",
        "vllm",
        "llama_cpp",
        "ollama",
        "onnxruntime",
        "cupy",
        "triton",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "numpy",
        "scipy",
        "pandas",
        "spacy",
        "nltk",
        "gensim",
    }
)

PY312_PLUS_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("itertools", "batched"),
        ("math", "sumprod"),
        ("datetime", "UTC"),
    }
)

S15_TO_S25_PACKAGE_DIRS: tuple[str, ...] = (
    "research/semantic_logic_s15",
    "research/event_commonsense_s16",
    "research/suffix_lm_s17",
    "research/synthesis_v2_s18",
    "research/structured_memory_s19",
    "research/arc_agi_s20",
    "research/unified_agent_s21",
    "research/cross_organ_fusion_s22",
    "research/disambiguated_synthesis_arc_s23",
    "research/continual_wake_sleep_s24",
    "research/production_capstone_s25",
)


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _query_windows_memory_counters() -> tuple[float, float, float]:
    """Return (current_rss_mb, peak_rss_mb, peak_commit_mb) via 64-bit Windows API."""
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return (0.0, 0.0, 0.0)
    mb = 1024.0 * 1024.0
    return (
        round(counters.WorkingSetSize / mb, 3),
        round(counters.PeakWorkingSetSize / mb, 3),
        round(counters.PeakPagefileUsage / mb, 3),
    )


def get_process_rss_mb() -> float:
    """Return current process working-set RSS in MiB."""
    if sys.platform == "win32":
        cur, _, _ = _query_windows_memory_counters()
        return cur
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(usage / (1024.0 * 1024.0), 3)
        return round(usage / 1024.0, 3)
    except Exception:
        return 0.0


def get_peak_process_rss_mb() -> float:
    """Return peak process working-set RSS in MiB."""
    if sys.platform == "win32":
        _, peak, _ = _query_windows_memory_counters()
        return peak
    return get_process_rss_mb()


def get_memory_snapshot() -> dict[str, float]:
    """Return current RSS, peak RSS, and peak private commit in MiB."""
    if sys.platform == "win32":
        cur, peak, commit = _query_windows_memory_counters()
        return {
            "current_rss_mb": cur,
            "peak_process_rss_mb": peak,
            "peak_private_commit_mb": commit,
        }
    rss = get_process_rss_mb()
    return {
        "current_rss_mb": rss,
        "peak_process_rss_mb": rss,
        "peak_private_commit_mb": rss,
    }


def verify_dcrystal_integrity(repo_root: Path | None = None) -> dict[str, Any]:
    """Verify frozen production .dcrystal vault SHA-256 without mutating it."""
    root = repo_root or REPO_ROOT
    vault_path = root / DCRYSTAL_REL_PATH
    if not vault_path.exists():
        return {
            "exists": False,
            "path": DCRYSTAL_REL_PATH.as_posix(),
            "sha256": None,
            "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
            "verified": False,
        }
    h = hashlib.sha256()
    with vault_path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    return {
        "exists": True,
        "path": DCRYSTAL_REL_PATH.as_posix(),
        "sha256": digest,
        "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
        "verified": digest == EXPECTED_DCRYSTAL_SHA256,
    }


def _check_single_py_file(py_path: Path, repo_root: Path) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    rel = py_path.relative_to(repo_root).as_posix()
    try:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
    except SyntaxError as exc:
        violations.append({"file": rel, "kind": "syntax_error", "detail": str(exc)})
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if alias.name in BANNED_IMPORTS or root_mod in BANNED_IMPORTS:
                    violations.append(
                        {
                            "file": rel,
                            "line": getattr(node, "lineno", 0),
                            "kind": "banned_import",
                            "detail": alias.name,
                        }
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if mod in BANNED_IMPORTS or root_mod in BANNED_IMPORTS:
                violations.append(
                    {
                        "file": rel,
                        "line": getattr(node, "lineno", 0),
                        "kind": "banned_import_from",
                        "detail": mod,
                    }
                )
            for alias in node.names:
                if (mod, alias.name) in PY312_PLUS_ATTRS:
                    violations.append(
                        {
                            "file": rel,
                            "line": getattr(node, "lineno", 0),
                            "kind": "py312_only_api",
                            "detail": f"{mod}.{alias.name}",
                        }
                    )
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if (node.value.id, node.attr) in PY312_PLUS_ATTRS:
                violations.append(
                    {
                        "file": rel,
                        "line": getattr(node, "lineno", 0),
                        "kind": "py312_only_attr",
                        "detail": f"{node.value.id}.{node.attr}",
                    }
                )
    return violations


def audit_ast_isolation(
    package_dirs: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Scan Python modules for zero banned ML/LLM/GPU/API imports & Py3.11 syntax."""
    root = repo_root or REPO_ROOT
    dirs = tuple(package_dirs) if package_dirs is not None else S15_TO_S25_PACKAGE_DIRS
    py_files: list[Path] = []
    for rel_dir in dirs:
        d = root / rel_dir
        if not d.exists():
            continue
        for cur_root, subdirs, files in os.walk(d):
            subdirs[:] = sorted(s for s in subdirs if s != "__pycache__")
            for fname in sorted(files):
                if fname.endswith(".py"):
                    py_files.append(Path(cur_root) / fname)

    all_violations: list[dict[str, Any]] = []
    for p in py_files:
        all_violations.extend(_check_single_py_file(p, root))
    return {
        "passed": len(all_violations) == 0,
        "packages_scanned": len(dirs),
        "files_scanned": len(py_files),
        "violation_count": len(all_violations),
        "violations": all_violations,
    }
