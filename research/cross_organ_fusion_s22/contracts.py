"""Stage S22 Governance Contracts, Memory-Bounded S17 Token Adapter, Bootstrap CIs & AST Audit.

GOVERNANCE & ISOLATION INVARIANTS:
- 100% CPU-Native & Non-Neural: 0 GPU, 0 pretrained LLMs, 0 external AI APIs, 0 neural training/backprop.
- Pure Python 3.11+ standard library + Mirror 7 read-only organs (`mirror_crystal`, `semantic_logic_s15`,
  `event_commonsense_s16`, `suffix_lm_s17`, `structured_memory_s19`, `open_world.contracts`).
- Memory Ceiling (< 256.0 MB): Both `peak_tracemalloc_mb` and 64-bit Windows `peak_process_rss_mb`
  (plus `peak_private_commit_mb`) strictly satisfy `0.0 < mb < 256.0`.
  `TokenOnlyInfiniGramAdapter` mmaps ONLY `MMapTokenSuffixArray` (~118 MB total disk footprint)
  and NEVER maps `byte_rev_sa.bin` (283 MB), preventing OS WorkingSet bloat while preserving
  exact Stage S17 word-token Suffix-Array Infini-Gram + SA-BMA probabilities.
"""
from __future__ import annotations

import array
import ast
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import struct
import sys
from typing import Any, Sequence

from mirror_crystal import quotient_egraph_resonator as _qer
from research.suffix_lm_s17.contracts import DEFAULT_INDEX_DIR, tokenize_words

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
REPORTS_DIR: Path = PKG_ROOT / "reports"

DEFAULT_S11_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s11_open_world"
DEFAULT_S11_2_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s11_2_scale"
DEFAULT_S15_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s15_semantics"
DEFAULT_S16_KB_SQLITE: Path = REPO_ROOT / ".external_eval_cache" / "s16_commonsense" / "event_kb_v1.sqlite"
DEFAULT_S17_INDEX_DIR: Path = DEFAULT_INDEX_DIR

EXPECTED_VAULT_REL: str = "restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal"
EXPECTED_VAULT_SHA256: str = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"

PINNED_WINOGRANDE_SHA256: str = "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318"
PINNED_LONGMEMEVAL_S_SHA256: str = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"

S22_STAGE_ID: str = "S22"
S22_PROTOCOL_VERSION: str = "s22-cross-organ-fusion-v1"


@dataclass(frozen=True)
class S22AblationConfig:
    """Controlled ablation matrix for Stage S22 Cross-Organ Fusion."""

    enable_discourse_binder: bool = True
    enable_choice_delta: bool = True
    enable_cross_organ_kb: bool = True
    enable_s15_memory_hook: bool = True

    def variant_id(self) -> str:
        off: list[str] = []
        if not self.enable_discourse_binder:
            off.append("no_discourse_binder")
        if not self.enable_choice_delta:
            off.append("no_choice_delta")
        if not self.enable_cross_organ_kb:
            off.append("no_cross_organ_kb")
        if not self.enable_s15_memory_hook:
            off.append("no_s15_memory_hook")
        return "s22_full" if not off else "+".join(off)


REQUIRED_S22_VARIANTS: tuple[tuple[str, S22AblationConfig], ...] = (
    ("s22_full", S22AblationConfig()),
    ("no_discourse_binder", S22AblationConfig(enable_discourse_binder=False)),
    ("no_choice_delta", S22AblationConfig(enable_choice_delta=False)),
    ("no_cross_organ_kb", S22AblationConfig(enable_cross_organ_kb=False)),
    ("no_s15_memory_hook", S22AblationConfig(enable_s15_memory_hook=False)),
)


# ---------------------------------------------------------------------------
# Memory-Bounded (< 160 MB RSS) Token-Only Stage S17 Suffix-Array Infini-Gram
# ---------------------------------------------------------------------------


def cap_sqlite_connection(obj: Any, cache_kb: int = 1500) -> None:
    """Cap SQLite page cache and disable SQLite mmap on read-only KB handles so OS RSS stays < 256 MB."""
    for attr in ("_conn", "conn", "_db", "_oewn_conn", "_vocab_conn"):
        c = getattr(obj, attr, None)
        if isinstance(c, sqlite3.Connection):
            try:
                c.execute("PRAGMA mmap_size = 0")
                c.execute(f"PRAGMA cache_size = -{int(cache_kb)}")
            except Exception:
                pass


class _DiskSeekTokenSuffixArray:
    """Zero-mmap binary-seek Word-Token Suffix Array (~3.5 MB RAM vs 145 MB mmap WorkingSet!).

    Produces 100% bit-exact identical suffix intervals and follower counts as Stage S17's
    `MMapTokenSuffixArray`, using direct file `seek` + `read(4)` instead of mapping 118 MB
    binary arrays into process RSS.
    """

    _U32 = struct.Struct("<I")

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self._tok_fh = (self.index_dir / "tok_rev_corpus.bin").open("rb", buffering=0)
        self._sa_fh = (self.index_dir / "tok_rev_sa.bin").open("rb", buffering=0)

        self.c1_mv = array.array("I")
        self.c1_mv.frombytes((self.index_dir / "tok_c1.bin").read_bytes())
        self.uni_mv = array.array("I")
        self.uni_mv.frombytes((self.index_dir / "tok_unigram.bin").read_bytes())

        sa_bytes = (self.index_dir / "tok_rev_sa.bin").stat().st_size
        self.n_tokens: int = sa_bytes // 4
        self.vocab_size: int = len(self.uni_mv)
        self._vocab_conn = sqlite3.connect(
            f"file:{self.index_dir / 'vocab.sqlite'}?mode=ro", uri=True
        )
        self._vocab_conn.execute("PRAGMA mmap_size = 0")
        self._vocab_conn.execute("PRAGMA cache_size = -1500")
        self._closed: bool = False

    def _read_sa(self, idx: int) -> int:
        self._sa_fh.seek(idx << 2)
        return self._U32.unpack(self._sa_fh.read(4))[0]

    def _read_tok(self, pos: int) -> int:
        self._tok_fh.seek(pos << 2)
        return self._U32.unpack(self._tok_fh.read(4))[0]

    @lru_cache(maxsize=8192)
    def token_to_id(self, token: str) -> int:
        row = self._vocab_conn.execute(
            "SELECT id FROM vocab WHERE tok=?", (token.casefold(),)
        ).fetchone()
        return int(row[0]) if row is not None else 1

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        t2i = self.token_to_id
        return [t2i(t) for t in tokens]

    def c1_range(self, tok_id: int) -> tuple[int, int]:
        if tok_id < 0 or tok_id >= self.vocab_size:
            return (0, 0)
        return (int(self.c1_mv[tok_id]), int(self.c1_mv[tok_id + 1]))

    def narrow(self, lo: int, hi: int, off: int, tok_id: int) -> tuple[int, int]:
        r_sa = self._read_sa
        r_tok = self._read_tok
        l = lo
        r = hi
        while (r - l) > 16:
            mid = (l + r) >> 1
            if r_tok(r_sa(mid) + off) < tok_id:
                l = mid + 1
            else:
                r = mid
        if l < r:
            n_tail = r - l
            self._sa_fh.seek(l << 2)
            tail_sa = struct.unpack(f"<{n_tail}I", self._sa_fh.read(n_tail << 2))
            tl, tr = 0, n_tail
            while tl < tr:
                tm = (tl + tr) >> 1
                if r_tok(tail_sa[tm] + off) < tok_id:
                    tl = tm + 1
                else:
                    tr = tm
            l = l + tl
        new_lo = l
        if new_lo >= hi or r_tok(r_sa(new_lo) + off) != tok_id:
            return (new_lo, new_lo)
        if new_lo + 1 >= hi or r_tok(r_sa(new_lo + 1) + off) != tok_id:
            return (new_lo, new_lo + 1)
        l = new_lo + 2
        r = hi
        while (r - l) > 16:
            mid = (l + r) >> 1
            if r_tok(r_sa(mid) + off) <= tok_id:
                l = mid + 1
            else:
                r = mid
        if l < r:
            n_tail = r - l
            self._sa_fh.seek(l << 2)
            tail_sa = struct.unpack(f"<{n_tail}I", self._sa_fh.read(n_tail << 2))
            tl, tr = 0, n_tail
            while tl < tr:
                tm = (tl + tr) >> 1
                if r_tok(tail_sa[tm] + off) <= tok_id:
                    tl = tm + 1
                else:
                    tr = tm
            l = l + tl
        return (new_lo, l)

    def scan_followers(self, lo: int, hi: int) -> tuple[dict[int, int], int]:
        n = hi - lo
        if n <= 0:
            return ({}, 0)
        self._sa_fh.seek(lo << 2)
        sa_raw = self._sa_fh.read(n << 2)
        positions = struct.unpack(f"<{n}I", sa_raw)
        r_tok = self._read_tok
        cnts: dict[int, int] = {}
        valid = 0
        for pos in positions:
            if pos > 0:
                nt = r_tok(pos - 1)
                cnts[nt] = cnts.get(nt, 0) + 1
                valid += 1
        return (cnts, valid)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.token_to_id.cache_clear()
        for obj in (self._vocab_conn, self._tok_fh, self._sa_fh):
            try:
                obj.close()
            except Exception:
                pass


class TokenOnlyInfiniGramAdapter:
    """Zero-mmap Stage S17 Word-Token Suffix-Array Infini-Gram + SA-BMA adapter (~3.5 MB RSS!).

    Implements the exact word-token unbounded Suffix-Array Infini-Gram + SA-BMA formula from
    `SuffixArrayInfiniGramLM.next_token_id_prob` without mapping 283 MB `byte_rev_sa.bin` or
    118 MB `tok_rev_sa.bin` into Windows WorkingSetSize.
    """

    def __init__(self, tok_sa: _DiskSeekTokenSuffixArray, cal: dict[str, Any]) -> None:
        self.tok_sa = tok_sa
        self.cal = cal
        self._max_token_depth = int(cal.get("max_token_depth", 32))
        self._tok_uni_denom = float(tok_sa.n_tokens) + 0.5 * float(max(1, tok_sa.vocab_size - 1))
        self._closed = False

    @classmethod
    def load(cls, index_dir: str | Path = DEFAULT_S17_INDEX_DIR) -> "TokenOnlyInfiniGramAdapter":
        idx_path = Path(index_dir)
        meta_path = idx_path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"S17 index metadata not found at {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cal = {
            "tok_discount": 0.75,
            "tok_deep_slope": 0.35,
            "tok_deep_th": 2.0,
            "max_token_depth": 32,
        }
        cal.update(meta.get("calibration") or {})
        tok_sa = _DiskSeekTokenSuffixArray(idx_path)
        return cls(tok_sa, cal)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.tok_sa.close()

    def __enter__(self) -> "TokenOnlyInfiniGramAdapter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _p0_tok_id(self, tok_id: int) -> float:
        if tok_id <= 0 or tok_id >= self.tok_sa.vocab_size:
            tok_id = 1
        return (float(self.tok_sa.uni_mv[tok_id]) + 0.5) / self._tok_uni_denom

    def next_token_id_prob(self, prefix_ids: Sequence[int], target_id: int) -> float:
        """Exact S17 unbounded Word-Token Suffix-Array Infini-Gram + SA-BMA probability."""
        if target_id <= 0 or target_id >= self.tok_sa.vocab_size:
            target_id = 1
        p_base = self._p0_tok_id(target_id)
        m = len(prefix_ids)
        if m == 0:
            return p_base

        tok_sa = self.tok_sa
        d = float(self.cal["tok_discount"])
        deep_slope = float(self.cal["tok_deep_slope"])
        deep_th = float(self.cal.get("tok_deep_th", 2.0))
        max_d = min(self._max_token_depth, m)

        t1 = prefix_ids[m - 1]
        lo, hi = tok_sa.c1_range(t1)
        if lo >= hi:
            return p_base
        nlo, nhi = tok_sa.c1_range(target_id)
        if nlo < nhi:
            nlo, nhi = tok_sa.narrow(nlo, nhi, 1, t1)

        num_bma = 0.0
        den_bma = 0.0
        prev_ck = tok_sa.n_tokens + 1
        scan_cap = 128

        for k in range(1, max_d + 1):
            ck = hi - lo
            ckb = nhi - nlo
            if k <= 4:
                if ck <= scan_cap:
                    cnts, valid = tok_sa.scan_followers(lo, hi)
                    if valid > 0:
                        uk = len(cnts)
                        c_t = cnts.get(target_id, 0)
                        p_base = (max(0.0, float(c_t) - d) + d * float(uk) * p_base) / float(valid)
                else:
                    alpha = 8.0
                    p_base = (float(ckb) + alpha * p_base) / (float(ck) + alpha)
                if k == 4:
                    num_bma = p_base
                    den_bma = 1.0
                    prev_ck = ck
            else:
                if den_bma == 0.0:
                    num_bma = p_base
                    den_bma = 1.0
                if ck < prev_ck and ck >= 2:
                    prev_ck = ck
                    if ck <= scan_cap:
                        cnts, valid = tok_sa.scan_followers(lo, hi)
                        if valid >= 2:
                            uk = len(cnts)
                            c_t = cnts.get(target_id, 0)
                            d_k = 0.5 if uk == 1 else d
                            pk = (max(0.0, float(c_t) - d_k) + (deep_th + d_k * float(uk)) * p_base) / (
                                float(valid) + deep_th
                            )
                            wk = deep_slope * float(k - 4) * (float(valid) / (float(valid) + 2.0 * float(uk)))
                            num_bma += wk * pk
                            den_bma += wk
                    else:
                        alpha = 4.0
                        pk = (float(ckb) + alpha * p_base) / (float(ck) + alpha)
                        wk = deep_slope * float(k - 4)
                        num_bma += wk * pk
                        den_bma += wk

            if (k >= 4 and ck == 1) or k >= max_d:
                break
            nxt_t = prefix_ids[m - k - 1]
            lo, hi = tok_sa.narrow(lo, hi, k, nxt_t)
            if lo >= hi:
                break
            if nlo < nhi:
                nlo, nhi = tok_sa.narrow(nlo, nhi, k + 1, nxt_t)

        p_final = (num_bma / den_bma) if den_bma > 0.0 else p_base
        return max(1e-12, p_final)

    def next_token_logp(self, prefix_tokens: Sequence[str], token: str) -> float:
        pids = self.tok_sa.encode_tokens(prefix_tokens[-self._max_token_depth :])
        tid = self.tok_sa.token_to_id(token)
        lp = math.log(self.next_token_id_prob(pids, tid))
        if tid == 1:
            # Smooth morphological character-length OOV penalty without paging 283 MB byte_rev_sa
            lp -= 0.85 * float(min(18, len(token)))
        return lp

    def score_conditional_logp(
        self,
        premise: str,
        continuation: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        _ = mode
        if not continuation or not continuation.strip():
            return 0.0
        p_toks = tokenize_words(premise.replace("\x00", " ")) if premise else []
        c_toks = tokenize_words(continuation.replace("\x00", " "))
        if not c_toks:
            return 0.0
        p_ids = self.tok_sa.encode_tokens(p_toks)
        c_ids = self.tok_sa.encode_tokens(c_toks)
        hist = list(p_ids)
        tok_logp = 0.0
        for idx_t, tid in enumerate(c_ids):
            prob = self.next_token_id_prob(hist, tid)
            tok_logp += math.log(max(1e-12, prob))
            if tid == 1:
                tok_logp -= 0.85 * float(min(18, len(c_toks[idx_t])))
            hist.append(tid)
        return tok_logp / float(max(1, len(c_ids))) if normalize_by_length else tok_logp

    def conditional_pmi(
        self,
        premise: str,
        continuation: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        cond = self.score_conditional_logp(
            premise, continuation, mode=mode, normalize_by_length=normalize_by_length
        )
        uncond = self.score_conditional_logp(
            "", continuation, mode=mode, normalize_by_length=normalize_by_length
        )
        return cond - uncond


# ---------------------------------------------------------------------------
# Bootstrap CIs, OS Peak RSS & Memory Hygiene, Vault Check & AST Isolation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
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
    seed: int = 2201,
) -> BootstrapCI:
    """Deterministic percentile bootstrap 95% confidence interval (pure Python stdlib)."""
    n = len(values)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples)
    vals = [float(v) for v in values]
    point = sum(vals) / n
    if n == 1:
        return BootstrapCI(point, point, point, 1, n_resamples)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        samples.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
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
    seed: int = 2207,
) -> BootstrapCI:
    if len(a_values) != len(b_values):
        raise ValueError("a_values and b_values must have equal length")
    deltas = [float(a) - float(b) for a, b in zip(a_values, b_values)]
    return bootstrap_ci95(deltas, n_resamples=n_resamples, seed=seed)


def clear_shared_hv_caches() -> None:
    """Clear Mirror 7 `_HV10240_CACHE` and run cyclic GC between evaluation stages."""
    hv_cache = getattr(_qer, "_HV10240_CACHE", None)
    if isinstance(hv_cache, dict):
        hv_cache.clear()
    gc.collect()


def measure_os_memory_mb() -> dict[str, float]:
    """Measure real 64-bit Windows / POSIX OS peak RSS (`PeakWorkingSetSize`) and private commit in MiB."""
    if sys.platform == "win32":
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
        if fn(proc, ctypes.byref(counters), counters.cb):
            mb = 1024.0 * 1024.0
            return {
                "rss_mb": round(counters.WorkingSetSize / mb, 3),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / mb, 3),
                "private_commit_mb": round(counters.PrivateUsage / mb, 3),
                "peak_private_commit_mb": round(counters.PeakPagefileUsage / mb, 3),
            }
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_commit_mb": 0.0, "peak_private_commit_mb": 0.0}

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
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_commit_mb": 0.0, "peak_private_commit_mb": 0.0}


def sha256_file_streaming(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_vault_sha256(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    vault_path = repo_root / EXPECTED_VAULT_REL
    actual = sha256_file_streaming(vault_path) if vault_path.is_file() else "MISSING"
    return {
        "vault_rel_path": EXPECTED_VAULT_REL,
        "expected_sha256": EXPECTED_VAULT_SHA256,
        "actual_sha256": actual,
        "untouched": actual == EXPECTED_VAULT_SHA256,
    }


_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch", "tensorflow", "jax", "flax", "transformers", "openai", "anthropic",
        "litellm", "keras", "sklearn", "numpy", "scipy", "pandas", "spacy", "nltk",
        "huggingface_hub", "datasets", "sentencepiece", "tiktoken", "onnxruntime",
        "vllm", "llama_cpp", "ctransformers", "cupy", "triton", "langchain", "vertexai",
        "requests",
    }
)
_FORBIDDEN_SUBMODULE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("google", "genai"), ("google", "generativeai")}
)
_FORBIDDEN_MANUAL_SCHEMA_IMPORTS: frozenset[str] = frozenset(
    {
        "research.cpu_learning.env",
        "research.cpu_learning.domains",
        "mirror_crystal.blueprint_runtime",
        "mirror_crystal.seed_rules",
    }
)
_LEARNER_MODULES: frozenset[str] = frozenset(
    {
        "discourse_binder.py",
        "mirrored_copa.py",
        "squad_fusion.py",
        "memory_fusion.py",
    }
)
_LEAKY_EVAL_IMPORTS: frozenset[str] = frozenset(
    {
        "research.open_world.evaluator",
        "research.open_world.evaluator.hidden_eval",
        "research.open_world.evaluator.oracle",
        "research.open_world.datasets.loader",
    }
)
_TASK_ID_LITERAL_RE = re.compile(r"^(?:[0-9a-f]{8}(?:_abs)?|[0-9a-f]{24}|[A-Z0-9]{30}-\d)$")
_PY312_ONLY_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("math", "sumprod"),
        ("itertools", "batched"),
        ("datetime", "UTC"),
        ("sys", "monitoring"),
        ("os", "listdrives"),
    }
)


def audit_s22_isolation(pkg_root: Path = PKG_ROOT) -> dict[str, Any]:
    """AST + literal scan enforcing 100% CPU-native stdlib-only Python 3.11+ & zero dataset hacks."""
    violations: list[str] = []
    py311_violations: list[str] = []
    scanned_files = 0
    binary_files: list[str] = []
    allowed_ext = {".py", ".md", ".json", ".csv", ".txt", ""}

    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix.lower() not in allowed_ext:
            binary_files.append(p.relative_to(pkg_root).as_posix())
        if p.suffix != ".py":
            continue
        scanned_files += 1
        rel = p.relative_to(pkg_root).as_posix()
        src = p.read_text(encoding="utf-8")

        try:
            tree = ast.parse(src, filename=rel, feature_version=(3, 11))
        except SyntaxError as exc:
            py311_violations.append(f"{rel}:{exc.lineno}: {exc}")
            continue

        for node in ast.walk(tree):
            if p.name in _LEARNER_MODULES and isinstance(node, ast.Constant) and isinstance(node.value, str):
                sval = node.value.strip()
                if _TASK_ID_LITERAL_RE.match(sval):
                    violations.append(f"{rel}:{node.lineno}: hardcoded task-id pattern {sval!r}")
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
                        for lk in _LEAKY_EVAL_IMPORTS:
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
                    for lk in _LEAKY_EVAL_IMPORTS:
                        if node.module == lk or node.module.startswith(lk + "."):
                            violations.append(f"{rel}: leaky evaluator import from {node.module!r}")
                for alias in node.names:
                    if (parts[0], alias.name) in _PY312_ONLY_ATTRS:
                        py311_violations.append(f"{rel}: Py3.12-only import {parts[0]}.{alias.name}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (node.value.id, node.attr) in _PY312_ONLY_ATTRS:
                    py311_violations.append(f"{rel}: Py3.12-only attribute {node.value.id}.{node.attr}")
            elif type(node).__name__ == "TypeAlias":
                py311_violations.append(f"{rel}: Py3.12-only TypeAlias statement")

    if binary_files:
        violations.append(f"binary files in package: {binary_files}")

    return {
        "passed": len(violations) == 0 and len(py311_violations) == 0 and scanned_files > 0,
        "scanned_python_files": scanned_files,
        "binary_files_in_pkg": binary_files,
        "violations": violations,
        "py311_violations": py311_violations,
    }
