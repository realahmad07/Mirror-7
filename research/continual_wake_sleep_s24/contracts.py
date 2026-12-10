"""Immutable contracts, AST isolation audit, memory telemetry, and bootstrap CI helpers for Stage S24.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ standard library + read-only Mirror 7 organs ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training/backpropagation.
- ZERO hardcoded benchmark answers or task IDs in any learner/solver module.
- ZERO modification to existing packages or the frozen `.dcrystal` archive.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass, field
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
PROTOCOL_VERSION = "s24-continual-cross-modal-wake-sleep-v1"

MODALITIES: tuple[str, ...] = (
    "semantic_qa",
    "bitemporal_memory",
    "program_synthesis",
    "arc_visual",
)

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

_HARDCODED_TASK_ID_RE = re.compile(r"\b(?:HumanEval/\d+|MBPP[_:/-]\d+|mbpp:\d+)\b")
_ARC_HEX_ID_RE = re.compile(r"^[0-9a-f]{8}$")


@dataclass(frozen=True)
class CrossModalTask:
    """Unified immutable task descriptor across all 4 Mirror 7 modalities."""

    task_uid: str
    modality: str
    split: str  # "anchor", "wake_r1", "wake_r2", "wake_r3", "heldout"
    payload: dict[str, Any]
    source_dataset: str


@dataclass(frozen=True)
class WakeOutcome:
    """Result of executing a single CrossModalTask during Wake or Evaluation."""

    task_uid: str
    modality: str
    round_id: int
    solved: bool
    abstained: bool
    counterfactual_defeated: bool
    score: float
    prediction: Any
    trace: dict[str, Any]
    used_skill_ids: tuple[str, ...] = ()
    curiosity_priority: float = 0.0
    curiosity_reason: str = ""


@dataclass(frozen=True)
class CuriosityItem:
    """Unsolved, uncertain, or counterfactual-defeated wake item queued for Sleep."""

    task_uid: str
    modality: str
    round_id: int
    priority: float
    reason: str
    signature: str


@dataclass(frozen=True)
class SleepSkillCandidate:
    """A symbolic non-neural skill induced during a Sleep consolidation cycle."""

    skill_id: str
    round_id: int
    modality: str
    kind: str
    payload: dict[str, Any]
    mdl_before_bits: int
    mdl_after_bits: int
    support_count: int
    status: str = "shadow"  # "shadow" -> "verified" | "quarantined"
    is_poison: bool = False
    poison_label: str = ""

    @property
    def mdl_gain_bits(self) -> int:
        return self.mdl_before_bits - self.mdl_after_bits


@dataclass(frozen=True)
class PromotionAuditRecord:
    """Cryptographically auditable promotion or quarantine decision."""

    audit_id: str
    round_id: int
    batch_id: str
    decision: str  # "promoted" | "quarantined"
    anchor_before_acc: float
    anchor_after_acc: float
    max_forgetting_pp: float
    safety_ok: bool
    mdl_ok: bool
    reason: str
    skill_ids: tuple[str, ...]


@dataclass(frozen=True)
class S24Config:
    """Configuration for Stage S24 Continual Cross-Modal Wake-Sleep runs."""

    offline_smoke: bool = False
    ablation_mode: str = "s24_full"  # s24_full | no_sleep_consolidation | no_promotion_gate | single_modality_only
    single_modality_target: str = "program_synthesis"
    rounds: int = 3
    seed: int = 24
    anchors_per_modality: int = 8
    wake_per_round_per_modality: int = 10
    heldout_per_modality: int = 16
    smoke_anchors_per_modality: int = 4
    smoke_wake_per_round_per_modality: int = 4
    smoke_heldout_per_modality: int = 6
    ledger_path: str = ":memory:"


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def bootstrap_rate_ci95(outcomes: Sequence[int], *, n_boot: int = 2000, seed: int = 24) -> dict[str, float]:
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
    seed: int = 124,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for `full - ablation` accuracy difference."""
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


def audit_s24_isolation(pkg_root: Path) -> dict[str, Any]:
    """AST-audit all Python files under `research/continual_wake_sleep_s24/`."""
    violations: list[dict[str, Any]] = []
    files_scanned = 0
    for py_file in sorted(pkg_root.rglob("*.py")):
        files_scanned += 1
        src = py_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(py_file))
        except SyntaxError as exc:
            violations.append({"file": str(py_file), "kind": "syntax_error", "detail": str(exc)})
            continue
        rel = str(py_file.relative_to(pkg_root)).replace("\\", "/")
        is_test_or_eval = rel.startswith("tests/") or rel.startswith("evaluation/")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        violations.append({"file": rel, "kind": "forbidden_import", "detail": alias.name})
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in FORBIDDEN_IMPORTS:
                    violations.append({"file": rel, "kind": "forbidden_import", "detail": node.module})
                for alias in node.names:
                    if (mod, alias.name) in _PY312_PLUS_ATTRS:
                        violations.append(
                            {"file": rel, "kind": "py312_plus_api", "detail": f"{mod}.{alias.name}"}
                        )
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (node.value.id, node.attr) in _PY312_PLUS_ATTRS:
                    violations.append(
                        {"file": rel, "kind": "py312_plus_api", "detail": f"{node.value.id}.{node.attr}"}
                    )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and not is_test_or_eval:
                val = node.value
                if _HARDCODED_TASK_ID_RE.search(val):
                    violations.append({"file": rel, "kind": "hardcoded_task_id", "detail": val[:60]})
                elif len(val) == 8 and _ARC_HEX_ID_RE.match(val) and any(c.isdigit() for c in val) and any(
                    c in "abcdef" for c in val
                ):
                    violations.append({"file": rel, "kind": "hardcoded_arc_id", "detail": val})
    return {
        "passed": len(violations) == 0,
        "files_scanned": files_scanned,
        "violation_count": len(violations),
        "violations": violations,
    }


def clear_organ_caches() -> None:
    """Clear bounded regex caches to keep peak RAM well below 256 MiB."""
    re.purge()
