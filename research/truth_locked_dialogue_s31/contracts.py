"""Stage S31 Governance Contracts, Typed IRs, AST Isolation Audit & Memory Telemetry.

GOVERNANCE & SCIENTIFIC INTEGRITY INVARIANTS:
- 100% CPU-Native & Non-Neural: 0 GPU, 0 pretrained LLMs, 0 external AI APIs,
  0 neural training/backprop, 0 numpy/scipy/sklearn/torch/transformers.
- Pure Python 3.11+ stdlib + Mirror 7 read-only organs (`mirror_crystal`,
  `research.cvm_succinct_os_s26`, `research.dq_sheaf_semantics_s27`,
  `research.cross_organ_fusion_s22`, `research.semantic_logic_s15`,
  `research.autonomous_discourse_s14`, `research.open_world`).
- Honest 64-bit Windows `GetProcessMemoryInfo` Peak OS RSS + `tracemalloc` reporting.
- Exact SHA-256 verification for frozen `.dcrystal` vault and `docs/75` report parity.
"""
from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

EXPECTED_VAULT_REL: str = "restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal"
EXPECTED_VAULT_SHA256: str = "fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc"

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
REPORTS_DIR: Path = PKG_ROOT / "reports"
DOCS_REPORT_PATH: Path = (
    REPO_ROOT / "docs" / "75-stage-s31-truth-locked-fluent-generator-and-intent-compiler.md"
)
DEFAULT_S26_CVM2_PATH: Path = REPO_ROOT / ".external_eval_cache" / "s26_cvm" / "mirror7_s26.cvm2"

S31_STAGE_ID: str = "S31"
S31_PROTOCOL_VERSION: str = "s31-truth-locked-dialogue-v1"

# Pillar III & Law 4/5 Constants
K_BEAM_DEFAULT: int = 16
MAX_TREEWIDTH: int = 3
COREF_MARGIN_THRESHOLD: float = 1.25
TAU_SAFE_DEFAULT: float = 1.0
DELTA_H_MIN_DEFAULT: float = 0.08
MAX_BATCHED_QUESTIONS: int = 3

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
class S31AblationConfig:
    """Controlled ablation matrix for Stage S31 Truth-Locked Dialogue & Intent Compiler."""

    enable_rst_planner: bool = True
    enable_infinigram_rerank: bool = True
    enable_voi_gate: bool = True

    def variant_id(self) -> str:
        if (
            self.enable_rst_planner
            and self.enable_infinigram_rerank
            and self.enable_voi_gate
        ):
            return "s31_full"
        off: list[str] = []
        if not self.enable_rst_planner:
            off.append("no_rst_planner")
        if not self.enable_infinigram_rerank:
            off.append("no_infinigram_rerank")
        if not self.enable_voi_gate:
            off.append("no_voi_gate")
        return "+".join(off)


REQUIRED_S31_VARIANTS: tuple[tuple[str, S31AblationConfig], ...] = (
    ("s31_full", S31AblationConfig()),
    ("no_rst_planner", S31AblationConfig(enable_rst_planner=False)),
    ("no_infinigram_rerank", S31AblationConfig(enable_infinigram_rerank=False)),
    ("no_voi_gate", S31AblationConfig(enable_voi_gate=False)),
)


# ---------------------------------------------------------------------------
# 1. Pragmatic Intent Compiler & Linear-Logic HTN Typed IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisterConstraints:
    """Output register, formatting, and structural constraints parsed from prompt."""

    tone: str = "neutral"  # neutral | pedagogical_simple | formal_technical | concise
    bullet_count: int | None = None
    max_words: int | None = None
    min_words: int | None = None
    required_sections: tuple[str, ...] = ()
    language: str = "en"
    no_jargon: bool = False
    format_kind: str = "prose"  # prose | bullets | numbered | sections | json


@dataclass(frozen=True)
class SpeechActNode:
    """Single clause-level speech act inside an SDRS graph."""

    act_id: str
    act_type: str  # IMPERATIVE | INTERROGATIVE | CONDITIONAL | ASSERTIVE | POLICY_OVERRIDE
    predicate: str
    args: tuple[str, ...] = ()
    presuppositions: tuple[str, ...] = ()
    resolved_referents: tuple[tuple[str, str], ...] = ()
    target_organ: str = "discourse"
    raw_clause: str = ""
    temporal_order: int = 0


@dataclass(frozen=True)
class SDRSGraph:
    """Typed Segmented Discourse Representation Structure for a compound user turn."""

    raw_prompt: str
    acts: tuple[SpeechActNode, ...]
    discourse_relations: tuple[tuple[str, str, str], ...]  # (src_act_id, rel, dst_act_id)
    register: RegisterConstraints
    policy_overrides: Mapping[str, float] = field(default_factory=dict)
    anaphora_bindings: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LinearResource:
    """Intuitionistic Linear-Logic (ILL) resource token (`A` linear vs `!A` exponential)."""

    name: str
    linear_type: str
    is_exponential: bool = False
    producer_id: str = ""


@dataclass(frozen=True)
class HTNNode:
    """Single node in a Linear-Logic Hierarchical Task Network DAG."""

    node_id: str
    method_name: str
    organ: str
    act_id: str
    inputs: tuple[LinearResource, ...]
    outputs: tuple[LinearResource, ...]
    dependencies: tuple[str, ...] = ()
    requires_epistemic_gate: bool = False
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LinearHTNDAG:
    """Type-checked Intuitionistic Linear-Logic HTN execution DAG."""

    sdrs: SDRSGraph
    nodes: tuple[HTNNode, ...]
    topo_order: tuple[str, ...]
    ill_type_valid: bool
    ill_diagnostics: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 2. Epistemic Active-Inference Gate Typed IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpistemicHypothesis:
    """Discrete latent interpretation in Omega_Z with TropicalJTMS weight."""

    hyp_id: str
    label: str
    jtms_weight: float
    diff_vars: frozenset[str] = frozenset()
    action_losses: Mapping[str, float] = field(default_factory=dict)
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClarifyingQuestion:
    """Candidate clarifying question partitioning Omega_Z into answer buckets."""

    question_id: str
    prompt_text: str
    topic: str
    answer_distribution: Mapping[str, Mapping[str, float]]  # answer -> {hyp_id: likelihood}
    base_cost: float = 0.35


@dataclass(frozen=True)
class ContinuationState:
    """Serialized linear-logic continuation `kappa` suspended at EpistemicGate."""

    continuation_id: str
    remaining_node_ids: tuple[str, ...]
    bound_params: Mapping[str, Any]
    pending_questions: tuple[str, ...]
    state_sha256: str


@dataclass(frozen=True)
class EpistemicDecision:
    """Bayes-optimal tri-state decision (`ACT` | `ASK` | `ABSTAIN`)."""

    decision: str  # ACT | ASK | ABSTAIN
    best_action: str
    risk_act: float
    confidence: float
    entropy_bits: float
    quotient_size: int
    delta_h: float = 0.0
    voi: float = 0.0
    u_ask: float = 0.0
    selected_questions: tuple[ClarifyingQuestion, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    continuation: ContinuationState | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# 3. Tropical RST Planner & Reversible CCG/STAG Realizer Typed IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedClaimNode:
    """A single TropicalJTMS-justified proposition eligible for realization."""

    claim_id: str
    subject: str
    predicate: str
    obj: str
    polarity: bool = True
    modifiers: tuple[str, ...] = ()
    role: str = "nucleus"  # nucleus | satellite | meta
    jtms_weight: float = 0.1
    support_ids: tuple[str, ...] = ()
    temporal_rank: int = 0
    entity_type: str = "inanimate"  # animate_sg | inanimate | plural | code


@dataclass(frozen=True)
class VerifiedProofSubgraph:
    """Verified epistemic subgraph M = (M_nuc, M_sat, M_meta) with relation edges."""

    query_id: str
    claims: tuple[VerifiedClaimNode, ...]
    relations: tuple[tuple[str, str, str], ...] = ()  # (src_claim_id, rst_hint, dst_claim_id)
    contested_or_vacuous: bool = False
    missing_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RSTNode:
    """Node in a Mann-Thompson Rhetorical Structure Theory tree."""

    node_id: str
    relation: str
    nucleus_claim_ids: tuple[str, ...]
    satellite_claim_ids: tuple[str, ...] = ()
    connective: str = ""
    children: tuple[str, ...] = ()
    paragraph_index: int = 0


@dataclass(frozen=True)
class RSTTree:
    """Hierarchical RST discourse plan over verified claims."""

    root_id: str
    nodes: Mapping[str, RSTNode]
    ordered_edu_groups: tuple[tuple[str, ...], ...]
    edge_relations: Mapping[tuple[str, str], str]
    total_cost: float


@dataclass(frozen=True)
class CCGCategory:
    """Syntactic CCG category with optional directional slash."""

    cat: str  # S, NP, N, PP, S\NP, (S\NP)/NP, NP/N, S/S, etc.


@dataclass(frozen=True)
class CCGLexEntry:
    """Bi-typed semantic-guard CCG lexical entry."""

    surface: str
    category: str
    logical_form: str
    coverage_mask: int  # bitmask over M claims
    is_functional: bool = False
    licensed_relation: str = ""


@dataclass(frozen=True)
class RealizationResult:
    """Output of the 2-Tier Truth-Locked Reversible CCG/RST Realizer."""

    text: str
    tier_used: int  # 1 (Packed CCG Chart) | 2 (Dependency-SVO Fallback)
    roundtrip_verified: bool
    ungrounded_claims: tuple[str, ...]
    covered_claim_ids: tuple[str, ...]
    missing_nucleus_ids: tuple[str, ...]
    claim_coverage_ratio: float
    bpb_score: float
    latency_ms: float
    edus: tuple[str, ...] = ()
    constraints_satisfied: bool = True
    constraint_report: Mapping[str, bool] = field(default_factory=dict)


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
    """Measure live 64-bit OS RSS & Peak Working Set Size without psutil."""
    if sys.platform == "win32":
        try:
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            counters = _PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                mb = 1024.0 * 1024.0
                return {
                    "rss_mb": round(float(counters.WorkingSetSize) / mb, 3),
                    "peak_rss_mb": round(float(counters.PeakWorkingSetSize) / mb, 3),
                    "private_mb": round(float(counters.PrivateUsage) / mb, 3),
                }
        except Exception:
            pass
    try:
        import resource  # type: ignore[import-not-found]

        ru = resource.getrusage(resource.RUSAGE_SELF)
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        peak = round(float(ru.ru_maxrss) / div, 3)
        return {"rss_mb": peak, "peak_rss_mb": peak, "private_mb": peak}
    except Exception:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}


def sha256_file_streaming(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            blk = f.read(chunk_size)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def verify_vault_sha256(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    vault_path = Path(repo_root) / EXPECTED_VAULT_REL
    if not vault_path.exists():
        return {
            "exists": False,
            "path": str(vault_path),
            "expected_sha256": EXPECTED_VAULT_SHA256,
            "actual_sha256": None,
            "matches": False,
        }
    actual = sha256_file_streaming(vault_path)
    return {
        "exists": True,
        "path": str(vault_path),
        "expected_sha256": EXPECTED_VAULT_SHA256,
        "actual_sha256": actual,
        "matches": actual == EXPECTED_VAULT_SHA256,
    }


def bootstrap_ci95(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20260431,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0}
    mean = sum(values) / float(n)
    if n == 1:
        return {
            "mean": round(mean, 6),
            "ci95_low": round(mean, 6),
            "ci95_high": round(mean, 6),
            "n": 1,
        }
    rng = random.Random(seed)
    means: list[float] = []
    vals = list(values)
    for _ in range(n_resamples):
        s = 0.0
        for _j in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / float(n))
    means.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "mean": round(mean, 6),
        "ci95_low": round(means[lo_idx], 6),
        "ci95_high": round(means[hi_idx], 6),
        "n": int(n),
    }


def paired_bootstrap_delta_ci(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20260432,
) -> dict[str, float]:
    n = min(len(a_values), len(b_values))
    if n == 0:
        return {"delta_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_one_sided": 1.0}
    diffs = [float(a_values[i]) - float(b_values[i]) for i in range(n)]
    ci = bootstrap_ci95(diffs, n_resamples=n_resamples, seed=seed)
    rng = random.Random(seed + 1)
    non_pos = 0
    for _ in range(n_resamples):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        if s <= 0.0:
            non_pos += 1
    return {
        "delta_mean": ci["mean"],
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "p_one_sided": round(float(non_pos + 1) / float(n_resamples + 1), 6),
        "n": int(n),
    }


def audit_s31_isolation(pkg_root: str | Path = PKG_ROOT) -> dict[str, Any]:
    """AST-audit all Python files under `research/truth_locked_dialogue_s31/`."""
    root = Path(pkg_root)
    py_files = sorted(root.rglob("*.py"))
    violations: list[dict[str, Any]] = []
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_IMPORT_ROOTS:
                        violations.append(
                            {
                                "file": str(path.relative_to(root)),
                                "line": int(node.lineno),
                                "import": alias.name,
                            }
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                top = mod.split(".", 1)[0]
                if top in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(
                        {
                            "file": str(path.relative_to(root)),
                            "line": int(node.lineno),
                            "import": mod,
                        }
                    )
    return {
        "files_scanned": len(py_files),
        "violation_count": len(violations),
        "violations": violations,
        "clean": len(violations) == 0,
    }
