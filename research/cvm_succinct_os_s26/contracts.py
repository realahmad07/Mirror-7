"""Stage S26 Contracts, Memory Telemetry, Bootstrap CIs, AST Isolation & Vault Audits.

Stage S26: Multi-GB In-RAM Succinct Wavelet Infini-Gram (`sr-index`), Cognitive Virtual
Memory (`.cvm2` + `CLOCKProPagePool`), Multi-Scale BWT-Kneser-Ney + Deep LOUDS-CTW v2 LM,
and Sub-Millisecond `H-MIH` 10,240-Bit Dual-Fiber Hypervector Search Engine.

GOVERNANCE & ISOLATION INVARIANTS:
- Pure Python 3.11+ standard library + read-only Mirror 7 organs ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training/backprop.
- ZERO third-party ML/array/NLP packages; ZERO Python 3.12+ stdlib-only APIs.
- ZERO raw corpus or `.cvm2` binary artifacts inside git-tracked directories (all compiled
  index artifacts live strictly inside gitignored ``.external_eval_cache/s26_cvm/``).
- ZERO edits to existing ``research/*`` packages, ``README.md``, or frozen ``.dcrystal``
  vaults (SHA-256 ``fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc``).
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import re
import sys
import tracemalloc
from typing import Any, Sequence

S26_STAGE_ID: str = "S26"
S26_PROTOCOL_VERSION: str = "s26-cvm2-succinct-infinigram-hmih-v2"

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
REPORTS_DIR: Path = PKG_ROOT / "reports"

DEFAULT_S11_CORPORA_DIR: Path = (
    REPO_ROOT / ".external_eval_cache" / "s11_open_world" / "open_corpora"
)
DEFAULT_S16_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s16_commonsense"
DEFAULT_S17_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s17_suffix_lm"
DEFAULT_S26_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s26_cvm"
DEFAULT_CVM2_PATH: Path = DEFAULT_S26_CACHE_DIR / "mirror7_s26.cvm2"

DCRYSTAL_REL_PATH: Path = Path("restorevalutecrytaled") / "mirror_crystal_all_datasets.dcrystal"
EXPECTED_DCRYSTAL_SHA256: str = (
    "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"
)

# Dual-Fiber 10,240-Bit Hypervector Geometry: H_syn^(7168) (+) H_pol^(3072)
D_UNIFIED: int = 10_240
D_SYN: int = 7_168
D_POL: int = 3_072
BLOCK_WIDTH: int = 64
NUM_BLOCKS: int = 160
SYN_BLOCKS: int = 112
POL_BLOCKS: int = 48
HV_BYTE_LEN: int = 1_280
SYN_BYTE_LEN: int = 896
POL_BYTE_LEN: int = 384
SYN_MASK: int = (1 << D_SYN) - 1
POL_MASK: int = (1 << D_POL) - 1
UNIFIED_MASK: int = (1 << D_UNIFIED) - 1

# Preregistered Stage S26 Falsifiable Gate Thresholds (ZERO WEAKENING)
GATE_G1_HELDOUT_BPB_MAX: float = 1.48
GATE_G2_SR_COUNT_COLD_P95_MS: float = 0.30
GATE_G2_SR_COUNT_WARM_P95_MS: float = 0.05
GATE_G3_HMIH_P95_MS: float = 0.50
GATE_G3_HMIH_TARGET_P95_MS: float = 0.20
GATE_G3_HMIH_RECALL_MIN: float = 0.99
GATE_G3_HMIH_SPEEDUP_MIN: float = 50.0
GATE_G4_STRESS_QUERIES_MIN: int = 100_000
GATE_G4_POST_WARMUP_RSS_DRIFT_MAX_MB: float = 1.0
RSS_HARD_CEILING_MB: float = 2500.0

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "openai",
        "anthropic",
        "cohere",
        "mistralai",
        "litellm",
        "langchain",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "numpy",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "pandas",
        "pyarrow",
        "huggingface_hub",
        "datasets",
        "sentencepiece",
        "tiktoken",
        "kenlm",
        "spacy",
        "nltk",
        "gensim",
        "vllm",
        "llama_cpp",
        "ollama",
        "onnxruntime",
        "mlx",
        "cupy",
        "triton",
    }
)

_FORBIDDEN_SUBMODULE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("google", "genai"),
        ("google", "generativeai"),
    }
)

_PY312_ONLY_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("math", "sumprod"),
        ("itertools", "batched"),
        ("datetime", "UTC"),
        ("sys", "monitoring"),
        ("os", "listdrives"),
    }
)

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]", re.ASCII)


def tokenize_words(text: str) -> list[str]:
    """Deterministic case-folded word & punctuation tokenizer (100% parity with Stage S17)."""
    if not text:
        return []
    return _WORD_TOKEN_RE.findall(text.casefold())


@dataclass(frozen=True)
class CorpusDocument:
    """One source-tagged UTF-8 document yielded during multi-corpus streaming."""

    source_id: str
    doc_id: str
    text: str
    license_id: str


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


def weighted_bootstrap_ci(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
    *,
    n_resamples: int = 1000,
    seed: int = 2601,
) -> BootstrapCI:
    """Compute deterministic weighted-mean 95% bootstrap CI across document-level scores."""
    n = len(values)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples)
    w = [1.0] * n if weights is None else [max(1e-9, float(x)) for x in weights]
    tot_w = sum(w)
    point = sum(float(v) * wi for v, wi in zip(values, w)) / tot_w
    if n == 1:
        return BootstrapCI(point, point, point, 1, n_resamples)

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        num = 0.0
        den = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            wi = w[idx]
            num += float(values[idx]) * wi
            den += wi
        samples.append(num / den)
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
    weights: Sequence[float] | None = None,
    *,
    n_resamples: int = 1000,
    seed: int = 2607,
) -> BootstrapCI:
    """Compute paired bootstrap 95% CI of weighted mean(a - b) across identical documents."""
    if len(a_values) != len(b_values):
        raise ValueError("a_values and b_values must have equal length")
    deltas = [float(a) - float(b) for a, b in zip(a_values, b_values)]
    return weighted_bootstrap_ci(deltas, weights=weights, n_resamples=n_resamples, seed=seed)


def percentile_ms(samples_ms: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated percentile over latency samples in milliseconds."""
    if not samples_ms:
        return 0.0
    xs = sorted(float(x) for x in samples_ms)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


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


def _query_windows_memory_counters() -> tuple[float, float, float, float]:
    """Return (current_rss_mb, peak_rss_mb, private_commit_mb, peak_commit_mb) via 64-bit Win32 API."""
    try:
        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess()
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), ctypes.c_ulong]
        fn.restype = ctypes.c_int
        ok = fn(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return (0.0, 0.0, 0.0, 0.0)
        mb = 1024.0 * 1024.0
        return (
            round(counters.WorkingSetSize / mb, 3),
            round(counters.PeakWorkingSetSize / mb, 3),
            round(counters.PrivateUsage / mb, 3),
            round(counters.PeakPagefileUsage / mb, 3),
        )
    except Exception:
        return (0.0, 0.0, 0.0, 0.0)


def get_memory_snapshot() -> dict[str, float]:
    """Return honest 64-bit OS RSS, Private Commit, and Python tracemalloc telemetry in MiB."""
    trace_cur_mb = 0.0
    trace_peak_mb = 0.0
    if tracemalloc.is_tracing():
        cur_b, peak_b = tracemalloc.get_traced_memory()
        trace_cur_mb = round(cur_b / (1024.0 * 1024.0), 3)
        trace_peak_mb = round(peak_b / (1024.0 * 1024.0), 3)

    if sys.platform == "win32":
        cur_rss, peak_rss, cur_commit, peak_commit = _query_windows_memory_counters()
        return {
            "current_rss_mb": cur_rss,
            "peak_process_rss_mb": peak_rss,
            "current_private_commit_mb": cur_commit,
            "peak_private_commit_mb": peak_commit,
            "current_tracemalloc_mb": trace_cur_mb,
            "peak_tracemalloc_mb": trace_peak_mb,
        }
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        rss = round(usage / div, 3)
    except Exception:
        rss = 0.0
    return {
        "current_rss_mb": rss,
        "peak_process_rss_mb": rss,
        "current_private_commit_mb": rss,
        "peak_private_commit_mb": rss,
        "current_tracemalloc_mb": trace_cur_mb,
        "peak_tracemalloc_mb": trace_peak_mb,
    }


def sha256_file_streaming(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute streaming SHA-256 hex digest using a fixed buffer."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_dcrystal_integrity(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify frozen production .dcrystal vault SHA-256 without mutating it."""
    vault_path = repo_root / DCRYSTAL_REL_PATH
    if not vault_path.is_file():
        return {
            "exists": False,
            "path": DCRYSTAL_REL_PATH.as_posix(),
            "sha256": None,
            "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
            "verified": False,
        }
    digest = sha256_file_streaming(vault_path)
    return {
        "exists": True,
        "path": DCRYSTAL_REL_PATH.as_posix(),
        "sha256": digest,
        "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
        "verified": digest == EXPECTED_DCRYSTAL_SHA256,
    }


def audit_s26_isolation(pkg_root: Path = PKG_ROOT) -> dict[str, Any]:
    """Static AST + filesystem audit verifying S26 pure Python 3.11+ stdlib & zero-leakage rules."""
    violations: list[str] = []
    scanned_files = 0
    binary_files_in_pkg: list[str] = []

    forbidden_binary_ext = {
        ".bin",
        ".cvm2",
        ".sqlite",
        ".db",
        ".zip",
        ".gz",
        ".dcrystal",
        ".pt",
        ".safetensors",
        ".onnx",
        ".dll",
        ".so",
    }

    for cur_root, subdirs, files in os.walk(pkg_root):
        subdirs[:] = sorted(s for s in subdirs if s not in {"__pycache__", ".pytest_cache"})
        for fname in sorted(files):
            p = Path(cur_root) / fname
            rel = p.relative_to(pkg_root).as_posix()
            if p.suffix.lower() in forbidden_binary_ext:
                binary_files_in_pkg.append(rel)
                violations.append(f"Forbidden raw/binary artifact inside git package: {rel}")
                continue
            if p.suffix != ".py":
                continue

            scanned_files += 1
            src = p.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=rel)
            except SyntaxError as exc:
                violations.append(f"{rel}: syntax error: {exc}")
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if set(parts) & _FORBIDDEN_IMPORTS or alias.name in _FORBIDDEN_IMPORTS:
                            violations.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                        if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                            violations.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if set(parts) & _FORBIDDEN_IMPORTS or node.module in _FORBIDDEN_IMPORTS:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden from-import '{node.module}'"
                        )
                    if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden from-import '{node.module}'"
                        )
                    for alias in node.names:
                        if (parts[0], alias.name) in _PY312_ONLY_ATTRS:
                            violations.append(
                                f"{rel}:{node.lineno}: Python 3.12+-only API '{parts[0]}.{alias.name}'"
                            )
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if (node.value.id, node.attr) in _PY312_ONLY_ATTRS:
                        violations.append(
                            f"{rel}:{node.lineno}: Python 3.12+-only API '{node.value.id}.{node.attr}'"
                        )
                elif type(node).__name__ == "TypeAlias":
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)}: Python 3.12+ TypeAlias")

    return {
        "passed": len(violations) == 0,
        "scanned_py_files": scanned_files,
        "binary_files_in_pkg": binary_files_in_pkg,
        "violations": violations,
    }
