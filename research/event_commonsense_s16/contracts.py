"""Contracts, pinned open-KB manifest, bootstrap CI helpers, and AST isolation audit for Stage S16.

Stage S16: Quotient Event-State Commonsense KB + Contrastive Latent-Fluent ITL +
Joint Mirrored Prior-Debiased Scoring + Emami-Style Local Knowledge Hunting.

GOVERNANCE & ISOLATION INVARIANTS:
- Pure Python 3.11+ standard library + Mirror 7's 10,240-bit BSC & QuotientEGraph
  (``mirror_crystal.quotient_egraph_resonator``).
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- ZERO third-party ML/array/NLP libraries; ZERO Python 3.12+ stdlib-only APIs.
- ZERO raw external datasets or compiled SQLite indexes committed to git (all live strictly
  inside gitignored ``.external_eval_cache/s16_commonsense/``).
- ZERO edits to tracked S11/S17 modules, ``README.md``, or ``.dcrystal`` vaults.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
REPORTS_DIR: Path = PKG_ROOT / "reports"

DEFAULT_S16_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s16_commonsense"
DEFAULT_RAW_DIR: Path = DEFAULT_S16_CACHE_DIR / "raw"
DEFAULT_KB_SQLITE_PATH: Path = DEFAULT_S16_CACHE_DIR / "event_kb_v1.sqlite"
DEFAULT_S11_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s11_open_world"
DEFAULT_S11_2_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s11_2_scale"
DEFAULT_S17_INDEX_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s17_suffix_lm" / "index_v1"

S16_STAGE_ID: str = "S16"
S16_PROTOCOL_VERSION: str = "s16-quotient-event-commonsense-v1"

# Pinned license-verified open commonsense KB resources (strictly stored in gitignored cache)
PINNED_S16_KBS: tuple[dict[str, Any], ...] = (
    {
        "resource_id": "atomic_2020",
        "filename": "atomic2020_data-feb2021.zip",
        "url": "https://drive.usercontent.google.com/download?id=1uuY0Y_s8dhxdsoOe8OHRgsqf-9qJIai7&export=download&confirm=t",
        "expected_size_bytes": 12_580_048,
        "sha256": "47c5f362ab4a3ea58c4962eebfdfd1c5420d3780e74cd3fe09efeef64f941c2b",
        "license": "CC-BY-4.0",
        "attribution": "Hwang et al. (AAAI 2021), Allen Institute for AI — ATOMIC-2020 Commonsense KG",
        "role": "if_then_causal_social_event_tuples_and_person_x_y_role_asymmetry",
    },
    {
        "resource_id": "conceptnet_5_7",
        "filename": "conceptnet-assertions-5.7.0.csv.gz",
        "url": "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz",
        "expected_size_bytes": 497_963_447,
        "sha256": "accd65fe94038584295574ddc26e1500c1919c8c4532bf771811cafd0948af7e",
        "license": "CC-BY-SA-4.0",
        "attribution": "Speer, Chin, Havasi (AAAI 2017) — ConceptNet 5.7 English Commonsense Graph (CC-BY-SA-4.0)",
        "role": "english_causal_property_affordance_antonym_synonym_edges",
    },
)

PINNED_WINOGRANDE: dict[str, Any] = {
    "dataset_id": "winogrande_1_1",
    "filename": "winogrande_1.1.zip",
    "license": "Apache-2.0",
    "sha256": "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318",
}

# Forbidden third-party ML/LLM/array/NLP imports
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "openai",
        "anthropic",
        "litellm",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "numpy",
        "scipy",
        "sklearn",
        "huggingface_hub",
        "datasets",
        "sentencepiece",
        "tiktoken",
        "kenlm",
        "spacy",
        "nltk",
        "vllm",
        "llama_cpp",
        "mlx",
        "cupy",
        "pandas",
        "pyarrow",
        "requests",
    }
)

_FORBIDDEN_SUBMODULE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("google", "genai"),
        ("google", "generativeai"),
    }
)

_FORBIDDEN_MANUAL_SCHEMA_IMPORTS: frozenset[str] = frozenset(
    {
        "research.cpu_learning.env",
        "research.cpu_learning.domains",
        "mirror_crystal.blueprint_runtime",
        "mirror_crystal.seed_rules",
    }
)

_FORBIDDEN_DATASET_HACK_LITERALS: tuple[str, ...] = (
    "no known case",
    "there is no known case",
    "postcards",
    "router|playlist",
    "bcopa_te_",
)

# Python 3.12+ stdlib-only attributes/functions banned for strict Python 3.11+ compatibility
_PY312_ONLY_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("math", "sumprod"),
        ("itertools", "batched"),
        ("datetime", "UTC"),
        ("sys", "monitoring"),
        ("os", "listdrives"),
    }
)

# Learner modules that must NEVER import evaluator/hidden_eval/oracle/loader
_LEARNER_MODULES: frozenset[str] = frozenset(
    {
        "quotient_bsc.py",
        "kb_builder.py",
        "event_kb.py",
        "latent_fluents.py",
        "copa_solver.py",
        "winogrande_solver.py",
    }
)

_LEAKY_IMPORTS: frozenset[str] = frozenset(
    {
        "research.open_world.evaluator",
        "research.open_world.evaluator.hidden_eval",
        "research.open_world.evaluator.oracle",
        "research.open_world.datasets.loader",
    }
)


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and deterministic 95% percentile bootstrap confidence interval."""

    mean: float
    ci95_low: float
    ci95_high: float
    n_items: int
    n_resamples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 6),
            "ci95_low": round(self.ci95_low, 6),
            "ci95_high": round(self.ci95_high, 6),
            "n_items": self.n_items,
            "n_resamples": self.n_resamples,
        }


def bootstrap_ci95(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 1601,
) -> BootstrapCI:
    """Deterministic percentile bootstrap 95% CI (pure Python stdlib)."""
    n = len(values)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples)
    point = sum(float(v) for v in values) / n
    if n == 1:
        return BootstrapCI(point, point, point, 1, n_resamples)
    rng = random.Random(seed)
    vals = [float(v) for v in values]
    samples: list[float] = []
    for _ in range(n_resamples):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return BootstrapCI(
        mean=point,
        ci95_low=samples[lo_idx],
        ci95_high=samples[hi_idx],
        n_items=n,
        n_resamples=n_resamples,
    )


def paired_bootstrap_delta_ci(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 1607,
) -> BootstrapCI:
    """Paired bootstrap 95% CI of mean(a - b) across identical items."""
    if len(a_values) != len(b_values):
        raise ValueError("a_values and b_values must have equal length")
    deltas = [float(a) - float(b) for a, b in zip(a_values, b_values)]
    return bootstrap_ci95(deltas, n_resamples=n_resamples, seed=seed)


def sha256_file_streaming(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest without loading large files into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def measure_os_memory_mb() -> dict[str, float]:
    """Measure current & peak OS process RSS and private commit in MB (pure stdlib)."""
    if sys.platform == "win32":
        try:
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

            counters = _PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            proc = k32.GetCurrentProcess()
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            fn.restype = ctypes.c_int
            ok = fn(proc, ctypes.byref(counters), counters.cb)
            if ok:
                mb = 1024.0 * 1024.0
                return {
                    "rss_mb": round(counters.WorkingSetSize / mb, 3),
                    "peak_rss_mb": round(counters.PeakWorkingSetSize / mb, 3),
                    "private_commit_mb": round(counters.PrivateUsage / mb, 3),
                    "peak_private_commit_mb": round(counters.PeakPagefileUsage / mb, 3),
                }
        except Exception:
            pass
    else:
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF)
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            peak = round(ru.ru_maxrss / divisor, 3)
            return {
                "rss_mb": peak,
                "peak_rss_mb": peak,
                "private_commit_mb": peak,
                "peak_private_commit_mb": peak,
            }
        except Exception:
            pass
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_commit_mb": 0.0, "peak_private_commit_mb": 0.0}


def audit_s16_isolation(pkg_root: Path = PKG_ROOT) -> dict[str, Any]:
    """Static AST + filesystem audit verifying S16 pure Python 3.11+ stdlib & zero-leakage rules."""
    violations: list[str] = []
    scanned_files = 0
    binary_files_in_pkg: list[str] = []

    allowed_ext = {".py", ".md", ".json", ".csv", ".txt", ""}
    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix.lower() not in allowed_ext:
            binary_files_in_pkg.append(p.relative_to(pkg_root).as_posix())
        if p.suffix != ".py":
            continue
        scanned_files += 1
        rel = p.relative_to(pkg_root).as_posix()
        src = p.read_text(encoding="utf-8")
        low = src.casefold()

        if p.name in _LEARNER_MODULES:
            for bad_lit in _FORBIDDEN_DATASET_HACK_LITERALS:
                if bad_lit in low:
                    violations.append(f"{rel}: forbidden dataset literal {bad_lit!r}")

        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] in _FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import {alias.name!r}")
                    if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                        violations.append(f"{rel}: forbidden import {alias.name!r}")
                    for forb in _FORBIDDEN_MANUAL_SCHEMA_IMPORTS:
                        if alias.name == forb or alias.name.startswith(forb + "."):
                            violations.append(f"{rel}: forbidden schema import {alias.name!r}")
                    if p.name in _LEARNER_MODULES:
                        for lk in _LEAKY_IMPORTS:
                            if alias.name == lk or alias.name.startswith(lk + "."):
                                violations.append(f"{rel}: leaky evaluator import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] in _FORBIDDEN_IMPORTS:
                    violations.append(f"{rel}: forbidden import from {node.module!r}")
                if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                    violations.append(f"{rel}: forbidden import from {node.module!r}")
                for forb in _FORBIDDEN_MANUAL_SCHEMA_IMPORTS:
                    if node.module == forb or node.module.startswith(forb + "."):
                        violations.append(f"{rel}: forbidden schema import from {node.module!r}")
                if p.name in _LEARNER_MODULES:
                    for lk in _LEAKY_IMPORTS:
                        if node.module == lk or node.module.startswith(lk + "."):
                            violations.append(f"{rel}: leaky evaluator import from {node.module!r}")
                for alias in node.names:
                    if (parts[0], alias.name) in _PY312_ONLY_ATTRS:
                        violations.append(f"{rel}: Py3.12-only import {parts[0]}.{alias.name}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (node.value.id, node.attr) in _PY312_ONLY_ATTRS:
                    violations.append(f"{rel}: Py3.12-only attribute {node.value.id}.{node.attr}")
            elif type(node).__name__ == "TypeAlias":
                violations.append(f"{rel}: Py3.12-only TypeAlias statement")

    if binary_files_in_pkg:
        violations.append(f"non-text/binary files in package: {binary_files_in_pkg}")

    return {
        "passed": len(violations) == 0,
        "scanned_python_files": scanned_files,
        "binary_files_in_pkg": binary_files_in_pkg,
        "violations": violations,
    }


def verify_dcrystal_vaults_sha256(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Return SHA-256 digests of all tracked .dcrystal vault files to prove zero mutation."""
    out: dict[str, str] = {}
    for p in sorted(repo_root.rglob("*.dcrystal")):
        if ".external_eval_cache" in p.parts or ".git" in p.parts:
            continue
        out[p.relative_to(repo_root).as_posix()] = sha256_file_streaming(p)
    return out
