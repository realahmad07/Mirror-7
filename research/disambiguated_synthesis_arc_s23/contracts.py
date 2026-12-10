"""Immutable contracts, AST isolation audit, memory ceiling telemetry, and bootstrap CI utilities for Stage S23.

STRICT ISOLATION & GOVERNANCE INVARIANTS:
- Pure Python 3.11+ standard library ONLY (zero Python 3.12+ stdlib APIs, zero third-party packages).
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training/backpropagation.
- ZERO hardcoded MBPP, HumanEval, or 8-hex ARC-AGI-1 task IDs in any learner/solver module.
- ZERO modification to existing packages or the frozen `.dcrystal` archive.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Sequence
import zlib

DCRYSTAL_EXPECTED_SHA256 = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"
PEAK_RAM_CEILING_MB = 256.0

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "transformers",
        "openai",
        "anthropic",
        "google",
        "genai",
        "litellm",
        "ollama",
        "vllm",
        "cohere",
        "mistralai",
        "groq",
        "huggingface_hub",
        "sklearn",
        "xgboost",
        "lightgbm",
        "numpy",
        "scipy",
        "pandas",
        "cv2",
        "PIL",
        "requests",
        "httpx",
        "aiohttp",
    }
)

_PY312_PLUS_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("itertools", "batched"),
        ("math", "sumprod"),
        ("datetime", "UTC"),
    }
)

_HARDCODED_SYNTH_ID_RE = re.compile(r"\b(?:HumanEval/\d+|MBPP[_:/-]\d+|mbpp:\d+)\b")
_ARC_HEX_ID_RE = re.compile(r"^[0-9a-f]{8}$")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compressed_bits(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    return len(zlib.compress(raw, level=9)) * 8 if raw else 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_dcrystal_untouched(repo_root: Path) -> dict[str, Any]:
    """Verify the frozen `.dcrystal` vault exists and matches its pinned SHA-256."""
    dc_path = repo_root / "restorevalutecrytaled" / "mirror_crystal_all_datasets.dcrystal"
    if not dc_path.is_file():
        return {
            "exists": False,
            "sha256": "",
            "expected_sha256": DCRYSTAL_EXPECTED_SHA256,
            "verified": False,
        }
    actual = sha256_file(dc_path)
    return {
        "exists": True,
        "sha256": actual,
        "expected_sha256": DCRYSTAL_EXPECTED_SHA256,
        "verified": actual == DCRYSTAL_EXPECTED_SHA256,
    }


def get_process_peak_rss_mb() -> float:
    """Return true 64-bit Windows / POSIX OS-level process peak working set (RSS) in MiB."""
    if sys.platform == "win32":
        class _PMC(ctypes.Structure):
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
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(usage / div, 3)
    except Exception:
        return 0.0


def bootstrap_rate_ci95(outcomes: Sequence[int], *, n_boot: int = 2000, seed: int = 23) -> dict[str, float]:
    """Deterministic percentile bootstrap 95% CI for a binary outcome vector."""
    n = len(outcomes)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = sum(outcomes) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += outcomes[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(mean, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def paired_bootstrap_diff_ci95(
    full_outcomes: Sequence[int],
    abl_outcomes: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 123,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for ``full - ablation`` pass-rate difference."""
    n = min(len(full_outcomes), len(abl_outcomes))
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [full_outcomes[i] - abl_outcomes[i] for i in range(n)]
    delta = sum(diffs) / n
    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_deltas.append(s / n)
    boot_deltas.sort()
    lo = boot_deltas[int(0.025 * n_boot)]
    hi = boot_deltas[min(n_boot - 1, int(0.975 * n_boot))]
    return {"delta": round(delta, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def clear_organ_caches() -> None:
    """Clear bounded perception & 10,240-bit BSC caches so peak RSS & tracemalloc stay well below 256 MB."""
    from mirror_crystal.quotient_egraph_resonator import _HV10240_CACHE
    from research.arc_agi_s20.perception import (
        _SSP_POINT_CACHE,
        detect_background_color,
        detect_grid_separators,
        parse_scene_graph,
    )

    _HV10240_CACHE.clear()
    _SSP_POINT_CACHE.clear()
    parse_scene_graph.cache_clear()
    detect_grid_separators.cache_clear()
    detect_background_color.cache_clear()
    re.purge()


def audit_s23_isolation(pkg_root: Path | None = None) -> dict[str, Any]:
    """Static AST audit enforcing zero LLM/GPU/3rd-party imports, Py3.11 compat, and zero hardcoded task IDs."""
    root = pkg_root or Path(__file__).resolve().parent
    violations: list[str] = []
    scanned = 0
    for py in sorted(root.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(py))
        except SyntaxError as exc:
            violations.append(f"{py.name}: SyntaxError {exc}")
            continue
        rel = py.relative_to(root).as_posix()
        is_learner_file = not (rel.startswith("tests/") or rel.startswith("evaluation/"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    if parts & FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                if parts & FORBIDDEN_IMPORTS:
                    violations.append(f"{rel}: forbidden from-import {node.module}")
                if node.module == "itertools" and any(a.name == "batched" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ itertools.batched")
                if node.module == "math" and any(a.name == "sumprod" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ math.sumprod")
                if node.module == "datetime" and any(a.name == "UTC" for a in node.names):
                    violations.append(f"{rel}: Python 3.12+ datetime.UTC")
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and (node.value.id, node.attr) in _PY312_PLUS_ATTRS:
                    violations.append(f"{rel}: Python 3.12+ attribute {node.value.id}.{node.attr}")
                if node.attr == "walk" and isinstance(node.value, ast.Name) and "path" in node.value.id.lower():
                    violations.append(f"{rel}: potential Python 3.12+ Path.walk")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _ARC_HEX_ID_RE.match(node.value):
                    violations.append(f"{rel}: hardcoded 8-hex string literal {node.value!r}")
                if is_learner_file and _HARDCODED_SYNTH_ID_RE.search(node.value):
                    violations.append(f"{rel}: hardcoded benchmark ID literal {node.value!r}")

    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}
