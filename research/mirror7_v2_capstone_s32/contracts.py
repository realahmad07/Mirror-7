"""Stage S32: Mirror 7 v2 Capstone Contracts, Memory Telemetry & Integrity Audits.

Pure Python 3.11+ stdlib only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import sys
import tracemalloc
from typing import Any, Sequence

S32_STAGE_ID = "S32"
S32_PROTOCOL_VERSION = "s32-mirror7-v2-capstone-v1"

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent.parent
REPORTS_DIR = PKG_ROOT / "reports"
SUMMARY_JSON_PATH = REPORTS_DIR / "s32_summary.json"
RESEARCH_REPORT_PATH = REPORTS_DIR / "s32_research_report.md"
DOCS_REPORT_PATH = (
    REPO_ROOT / "docs" / "76-stage-s32-mirror7-v2-unified-assistant-and-final-verdict.md"
)

DCRYSTAL_PATH = REPO_ROOT / "restorevalutecrytaled" / "mirror_crystal_all_datasets.dcrystal"
EXPECTED_DCRYSTAL_SHA256 = (
    "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"
)
LONGMEM_S_PATH = (
    REPO_ROOT / ".external_eval_cache" / "s11_2_scale" / "longmemeval_s_cleaned.json"
)
FROZEN_LONGMEM_DIR = (
    REPO_ROOT / ".external_eval_cache" / "s11_open_world" / "longmemeval"
)

REQUIRED_S32_VARIANTS: tuple[str, ...] = (
    "s32_mem_full",
    "no_allen_intervals",
    "no_dq_alias_bridge",
    "s19_baseline",
)

FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "torch", "tensorflow", "tf", "keras", "jax", "flax", "mxnet", "onnxruntime",
    "transformers", "diffusers", "accelerate", "peft", "bitsandbytes", "vllm",
    "openai", "anthropic", "google.generativeai", "genai", "cohere", "mistralai",
    "langchain", "llama_cpp", "ctransformers", "ollama", "sentence_transformers",
    "sklearn.neural_network", "gensim", "spacy", "timm",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_dcrystal_integrity() -> dict[str, Any]:
    exists = DCRYSTAL_PATH.is_file()
    actual = sha256_file(DCRYSTAL_PATH) if exists else None
    return {
        "path": str(DCRYSTAL_PATH.relative_to(REPO_ROOT)),
        "exists": exists,
        "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
        "actual_sha256": actual,
        "matches": actual == EXPECTED_DCRYSTAL_SHA256,
    }


def _windows_peak_rss_bytes() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes.wintypes as wt

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wt.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except Exception:
        return None
    return None


def get_process_peak_rss_mb() -> float:
    win_b = _windows_peak_rss_bytes()
    if win_b is not None:
        return round(win_b / (1024.0 * 1024.0), 4)
    try:
        import resource  # type: ignore

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux returns KiB; macOS returns bytes.
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(float(ru) / divisor, 4)
    except Exception:
        return 0.0


def get_memory_snapshot() -> dict[str, float]:
    rss_mb = get_process_peak_rss_mb()
    tm_cur_mb = 0.0
    tm_peak_mb = 0.0
    if tracemalloc.is_tracing():
        cur_b, peak_b = tracemalloc.get_traced_memory()
        tm_cur_mb = round(cur_b / (1024.0 * 1024.0), 4)
        tm_peak_mb = round(peak_b / (1024.0 * 1024.0), 4)
    return {
        "peak_process_rss_mb": rss_mb,
        "tracemalloc_current_mb": tm_cur_mb,
        "tracemalloc_peak_mb": tm_peak_mb,
    }


def scan_ast_isolation(
    *,
    stage_range: range = range(15, 33),
) -> dict[str, Any]:
    root = REPO_ROOT / "research"
    violations: list[dict[str, Any]] = []
    files_scanned = 0
    for pkg in sorted(root.iterdir()):
        if not pkg.is_dir() or not any(pkg.name.endswith(f"_s{i}") for i in stage_range):
            continue
        for py in sorted(pkg.rglob("*.py")):
            files_scanned += 1
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for m in mods:
                    top = m.split(".")[0]
                    if m in FORBIDDEN_IMPORTS or top in FORBIDDEN_IMPORTS:
                        violations.append({
                            "file": str(py.relative_to(REPO_ROOT)),
                            "line": int(node.lineno),
                            "module": m,
                        })
    return {
        "files_scanned": files_scanned,
        "violations_count": len(violations),
        "violations": violations,
        "clean": len(violations) == 0,
    }


def audit_s32_isolation() -> dict[str, Any]:
    return scan_ast_isolation(stage_range=range(32, 33))


def bootstrap_ci95(
    values: Sequence[float],
    *,
    seed: int = 101,
    n_boot: int = 500,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_v = sum(values) / n
    if n == 1:
        return {
            "mean": round(mean_v, 6),
            "ci95_low": round(mean_v, 6),
            "ci95_high": round(mean_v, 6),
        }
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(math.floor(0.025 * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil(0.975 * n_boot)) - 1)
    return {
        "mean": round(mean_v, 6),
        "ci95_low": round(means[lo_idx], 6),
        "ci95_high": round(means[hi_idx], 6),
    }


def paired_bootstrap_delta_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    seed: int = 101,
    n_boot: int = 500,
) -> dict[str, float]:
    n = min(len(a), len(b))
    if n == 0:
        return {"delta_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [float(a[i]) - float(b[i]) for i in range(n)]
    res = bootstrap_ci95(diffs, seed=seed, n_boot=n_boot)
    return {
        "delta_mean": res["mean"],
        "ci95_low": res["ci95_low"],
        "ci95_high": res["ci95_high"],
    }


@dataclass(frozen=True)
class S32AblationConfig:
    variant: str = "s32_mem_full"
    use_allen_intervals: bool = True
    use_dq_alias_bridge: bool = True
    use_tropical_jtms: bool = True
    top_k_sessions: int = 8

    @classmethod
    def for_variant(cls, variant: str) -> "S32AblationConfig":
        if variant == "s32_mem_full":
            return cls(variant="s32_mem_full", use_allen_intervals=True, use_dq_alias_bridge=True, use_tropical_jtms=True)
        if variant == "no_allen_intervals":
            return cls(variant="no_allen_intervals", use_allen_intervals=False, use_dq_alias_bridge=True, use_tropical_jtms=True)
        if variant == "no_dq_alias_bridge":
            return cls(variant="no_dq_alias_bridge", use_allen_intervals=True, use_dq_alias_bridge=False, use_tropical_jtms=True)
        if variant == "s19_baseline":
            return cls(variant="s19_baseline", use_allen_intervals=False, use_dq_alias_bridge=False, use_tropical_jtms=False)
        raise ValueError(f"Unknown S32 variant: {variant}")
