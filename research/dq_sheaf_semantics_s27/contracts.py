"""Stage S27 Governance Contracts, Dual-Fiber Parameters, WeightedMinHash64 & AST/Memory Audits.

GOVERNANCE & SCIENTIFIC INTEGRITY INVARIANTS:
- 100% CPU-Native & Non-Neural: 0 GPU, 0 pretrained LLMs, 0 external AI APIs, 0 neural training/backprop,
  0 numpy/scipy/sklearn/torch/transformers.
- Pure Python 3.11+ standard library + Mirror 7 read-only organs (`mirror_crystal`,
  `research.cvm_succinct_os_s26`, `research.cross_organ_fusion_s22`, `research.semantic_logic_s15`,
  `research.event_commonsense_s16`, `research.suffix_lm_s17`, `research.open_world`).
- Honest 64-bit Windows `GetProcessMemoryInfo` Peak OS RSS + `tracemalloc` reporting.
- Exact SHA-256 verification for frozen `.dcrystal` vault, WinoGrande-1267 archive, and S11.0 splits.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any, Mapping, Sequence

from research.cvm_succinct_os_s26.contracts import (
    D_POL,
    D_SYN,
    D_UNIFIED,
    HV_BYTE_LEN,
    POL_BLOCKS,
    POL_MASK,
    SYN_BLOCKS,
    SYN_MASK,
    UNIFIED_MASK,
)

EXPECTED_VAULT_REL: str = "restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal"
EXPECTED_VAULT_SHA256: str = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
REPORTS_DIR: Path = PKG_ROOT / "reports"
DOCS_REPORT_PATH: Path = REPO_ROOT / "docs" / "71-stage-s27-distributional-quotient-and-sheaf-semantics.md"

DEFAULT_S11_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s11_open_world"
DEFAULT_S11_CORPORA_DIR: Path = DEFAULT_S11_CACHE_DIR / "open_corpora"
DEFAULT_S15_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s15_semantics"
DEFAULT_S16_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s16_commonsense"
DEFAULT_S16_KB_SQLITE: Path = DEFAULT_S16_CACHE_DIR / "event_kb_v1.sqlite"
DEFAULT_S17_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s17_suffix_lm"
DEFAULT_S26_CVM2_PATH: Path = REPO_ROOT / ".external_eval_cache" / "s26_cvm" / "mirror7_s26.cvm2"
DEFAULT_S27_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s27_dq_sheaf"
DEFAULT_S27_INDEX_PATH: Path = DEFAULT_S27_CACHE_DIR / "s27_dq_index.bin"

PINNED_WINOGRANDE_SHA256: str = "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318"

S27_STAGE_ID: str = "S27"
S27_PROTOCOL_VERSION: str = "s27-dq-rsb-sheaf-v1"

# Pillar I Law 1 + AUD-03 Mathematical Thresholds
TAU_SYN: int = 2100          # <= 0.293 * 7,168 bits
TAU_POL: int = 921           # <= 0.300 * 3,072 bits
K_EFF_MIN: float = 32.0      # AUD-03 Minimum Renyi-2 context diversity for distributional merges
Q_MOD_MAX: float = 0.35      # AUD-03 Bimodal sense-split modularity ceiling
THETA_EQ_INC: float = 0.55   # Mutual directional inclusion threshold for equivalence
THETA_SUB_INC: float = 0.65  # Asymmetric directional inclusion threshold for NatLog entailment
DELTA_SUB_GAP: float = 0.12  # Asymmetry margin for strict entailment (p1 < p2)
SHIFT_KAPPA_0: float = math.log2(5.0)  # Shifted-PPMI shift log2(5)
SMOOTH_BETA: float = 0.75    # Context distribution smoothing exponent

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "numpy",
        "scipy",
        "sklearn",
        "scikit_learn",
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "transformers",
        "sentence_transformers",
        "spacy",
        "gensim",
        "openai",
        "anthropic",
        "google",
        "litellm",
        "ollama",
        "vllm",
        "llama_cpp",
        "xgboost",
        "lightgbm",
        "catboost",
        "faiss",
        "annoy",
        "hnswlib",
        "requests",
        "httpx",
        "aiohttp",
    }
)


@dataclass(frozen=True)
class S27AblationConfig:
    """Controlled ablation matrix for Stage S27 DQ-RSB & Cellular Discourse Sheaf."""

    enable_dual_fiber_quotient: bool = True
    enable_antonym_repulsion: bool = True
    enable_discourse_sheaf: bool = True
    s22_baseline_only: bool = False

    def variant_id(self) -> str:
        if self.s22_baseline_only:
            return "s22_baseline"
        off: list[str] = []
        if not self.enable_dual_fiber_quotient:
            off.append("no_dual_fiber_quotient")
        if not self.enable_antonym_repulsion:
            off.append("no_antonym_repulsion")
        if not self.enable_discourse_sheaf:
            off.append("no_discourse_sheaf")
        return "s27_full" if not off else "+".join(off)


REQUIRED_S27_VARIANTS: tuple[tuple[str, S27AblationConfig], ...] = (
    ("s27_full", S27AblationConfig()),
    ("no_dual_fiber_quotient", S27AblationConfig(enable_dual_fiber_quotient=False)),
    ("no_antonym_repulsion", S27AblationConfig(enable_antonym_repulsion=False)),
    ("no_discourse_sheaf", S27AblationConfig(enable_discourse_sheaf=False)),
    ("s22_baseline", S27AblationConfig(
        enable_dual_fiber_quotient=False,
        enable_antonym_repulsion=False,
        enable_discourse_sheaf=False,
        s22_baseline_only=True,
    )),
)


# ---------------------------------------------------------------------------
# 64-Byte Weighted MinHash Sketch for O(1) Directional Inclusion Inc(p1 <= p2)
# ---------------------------------------------------------------------------

_WMH_K: int = 16  # 16 x uint32 = 64 bytes exact!
_WMH_HASH_SEEDS: tuple[int, ...] = tuple(
    int.from_bytes(hashlib.blake2b(f"wmh64:{i}".encode("ascii"), digest_size=8).digest(), "little")
    for i in range(_WMH_K)
)
_MASK64: int = 0xFFFFFFFFFFFFFFFF
_INV_2_64: float = 1.0 / float(1 << 64)


class WeightedMinHash64:
    """Exact 64-byte (`16 x uint32`) ICWS-style Weighted MinHash sketch for `Inc(p1 <= p2)`.

    Computes `O(1)` weighted Jaccard similarity `J_w(p1, p2)` from two 64-byte digests and
    derives directional context inclusion using stored quantized L1 norms `||w(p1)||_1`, `||w(p2)||_1`:

        J_w = ||w1 /\\ w2||_1 / ||w1 \\/ w2||_1
        ||w1 /\\ w2||_1 = (J_w / (1 + J_w)) * (||w1||_1 + ||w2||_1)
        Inc(p1 <= p2) = clamp(||w1 /\\ w2||_1 / ||w1||_1, 0.0, 1.0)
    """

    NUM_SLOTS: int = _WMH_K
    BYTE_LEN: int = _WMH_K * 4  # 64 bytes

    def __init__(self) -> None:
        self._min_a: list[float] = [math.inf] * _WMH_K
        self._best_sig: list[int] = [0] * _WMH_K
        self.l1_mass: int = 0

    def update(self, feat_key: int, weight: int) -> None:
        if weight <= 0:
            return
        self.l1_mass += int(weight)
        inv_w = 1.0 / float(weight)
        fk = int(feat_key) & _MASK64
        min_a = self._min_a
        best_sig = self._best_sig
        seeds = _WMH_HASH_SEEDS
        log_fn = math.log
        for j in range(_WMH_K):
            x = (fk ^ seeds[j]) & _MASK64
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
            x = (x ^ (x >> 31)) & _MASK64
            u = (x + 1) * _INV_2_64
            score = -log_fn(u) * inv_w
            if score < min_a[j]:
                min_a[j] = score
                best_sig[j] = (x >> 32) & 0xFFFFFFFF

    def digest(self) -> bytes:
        return struct.pack(f"<{_WMH_K}I", *self._best_sig)

    @staticmethod
    def weighted_jaccard(digest_a: bytes, digest_b: bytes) -> float:
        if len(digest_a) != WeightedMinHash64.BYTE_LEN or len(digest_b) != WeightedMinHash64.BYTE_LEN:
            return 0.0
        a = struct.unpack(f"<{_WMH_K}I", digest_a)
        b = struct.unpack(f"<{_WMH_K}I", digest_b)
        matches = 0
        for x, y in zip(a, b):
            if x == y and x != 0:
                matches += 1
        return float(matches) / float(_WMH_K)

    @staticmethod
    def directional_inclusion(
        digest_a: bytes,
        l1_a: int,
        digest_b: bytes,
        l1_b: int,
    ) -> tuple[float, float]:
        """Return `(Inc(a <= b), Inc(b <= a))` in `[0.0, 1.0]`."""
        if l1_a <= 0 or l1_b <= 0:
            return (0.0, 0.0)
        jw = WeightedMinHash64.weighted_jaccard(digest_a, digest_b)
        if jw <= 0.0:
            return (0.0, 0.0)
        inter_mass = (jw / (1.0 + jw)) * float(l1_a + l1_b)
        inc_ab = min(1.0, max(0.0, inter_mass / float(l1_a)))
        inc_ba = min(1.0, max(0.0, inter_mass / float(l1_b)))
        return (inc_ab, inc_ba)


# ---------------------------------------------------------------------------
# OS Memory Telemetry, SHA-256, Bootstrap CIs & AST Isolation Audit
# ---------------------------------------------------------------------------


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


def measure_os_memory_mb() -> dict[str, float]:
    """Measure true 64-bit OS RSS (`WorkingSetSize`, `PeakWorkingSetSize`, `PrivateUsage`) in MB."""
    if sys.platform == "win32":
        try:
            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            hproc = kernel32.GetCurrentProcess()
            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            ok = psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb)
            if ok:
                mb = 1024.0 * 1024.0
                return {
                    "current_rss_mb": round(pmc.WorkingSetSize / mb, 3),
                    "peak_process_rss_mb": round(pmc.PeakWorkingSetSize / mb, 3),
                    "current_private_mb": round(pmc.PrivateUsage / mb, 3),
                    "peak_private_commit_mb": round(pmc.PeakPagefileUsage / mb, 3),
                }
        except Exception:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        peak_mb = float(ru.ru_maxrss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
        return {
            "current_rss_mb": round(peak_mb, 3),
            "peak_process_rss_mb": round(peak_mb, 3),
            "current_private_mb": round(peak_mb, 3),
            "peak_private_commit_mb": round(peak_mb, 3),
        }
    except Exception:
        return {
            "current_rss_mb": 0.0,
            "peak_process_rss_mb": 0.0,
            "current_private_mb": 0.0,
            "peak_private_commit_mb": 0.0,
        }


def sha256_file_streaming(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_vault_sha256(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    vault_path = Path(repo_root) / EXPECTED_VAULT_REL
    if not vault_path.exists():
        return {
            "exists": False,
            "verified": False,
            "expected_sha256": EXPECTED_VAULT_SHA256,
            "observed_sha256": "",
            "path": str(vault_path),
        }
    obs = sha256_file_streaming(vault_path)
    return {
        "exists": True,
        "verified": obs.casefold() == EXPECTED_VAULT_SHA256.casefold(),
        "expected_sha256": EXPECTED_VAULT_SHA256,
        "observed_sha256": obs,
        "path": str(vault_path),
    }


def bootstrap_ci95(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20260427,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    vals = [float(v) for v in values]
    mean_v = sum(vals) / float(n)
    if n == 1:
        return {"mean": round(mean_v, 6), "ci95_low": round(mean_v, 6), "ci95_high": round(mean_v, 6)}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _j in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / float(n))
    means.sort()
    lo = means[max(0, int(0.025 * n_resamples))]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {
        "mean": round(mean_v, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def paired_bootstrap_delta_ci(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20260427,
) -> dict[str, float]:
    n = min(len(a_values), len(b_values))
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [float(a_values[i]) - float(b_values[i]) for i in range(n)]
    res = bootstrap_ci95(diffs, n_resamples=n_resamples, seed=seed)
    return {
        "delta": res["mean"],
        "ci95_low": res["ci95_low"],
        "ci95_high": res["ci95_high"],
    }


def audit_s27_isolation(pkg_root: Path = PKG_ROOT) -> dict[str, Any]:
    """AST-audit all Python files under `research/dq_sheaf_semantics_s27/` for forbidden imports."""
    py_files = sorted(Path(pkg_root).rglob("*.py"))
    violations: list[dict[str, Any]] = []
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        violations.append({"file": str(pf), "line": node.lineno, "import": alias.name})
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        violations.append({"file": str(pf), "line": node.lineno, "import": node.module})
    return {
        "files_scanned": len(py_files),
        "violation_count": len(violations),
        "violations": violations,
        "passed": len(violations) == 0,
    }
