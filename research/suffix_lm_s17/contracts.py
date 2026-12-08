"""Contracts, dataclasses, bootstrap CI helpers, and AST isolation audit for Stage S17.

Stage S17: Corpus-Scale Disk-Backed Memory-Mapped Suffix-Array Infini-Gram + Bayesian CTW
Non-Neural Language Model.

INVARIANTS:
- Pure Python 3.11+ standard library ONLY (zero third-party ML/LLM/array libraries).
- ZERO Python 3.12+ stdlib-only APIs (compatible with Python 3.11+).
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- ZERO raw corpus or binary index files inside git-tracked directories (all live strictly
  inside gitignored ``.external_eval_cache/s17_suffix_lm/``).
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import re
from typing import Any, Sequence

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PKG_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_S11_CORPORA_DIR: Path = (
    REPO_ROOT / ".external_eval_cache" / "s11_open_world" / "open_corpora"
)
DEFAULT_S17_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s17_suffix_lm"
DEFAULT_INDEX_DIR: Path = DEFAULT_S17_CACHE_DIR / "index_v1"
REPORTS_DIR: Path = PKG_ROOT / "reports"

S17_PROTOCOL_VERSION: str = "s17-suffix-array-infinigram-ctw-v1"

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
    }
)

_FORBIDDEN_SUBMODULE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("google", "genai"),
        ("google", "generativeai"),
    }
)

# Python 3.12+ stdlib-only attributes/functions banned for strict Python 3.11 compatibility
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
    """Deterministic, case-folded word & punctuation tokenizer (pure Python stdlib).

    Preserves contractions (``don't``, ``friend's``) and punctuation tokens so sentence and
    clause boundaries remain explicit for conditional plausibility scoring.
    """
    if not text:
        return []
    return _WORD_TOKEN_RE.findall(text.casefold())


@dataclass(frozen=True)
class CorpusDocument:
    """One source-tagged UTF-8 document yielded during corpus streaming."""

    source_id: str
    doc_id: str
    text: str
    license_id: str


@dataclass(frozen=True)
class CorpusResourceStatus:
    """Verification status of one open-license external corpus file."""

    resource_id: str
    filename: str
    license_id: str
    cache_rel_path: str
    present: bool
    size_bytes: int
    sha256: str
    sha_verified: bool
    used_docs: int
    used_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% percentile bootstrap confidence interval."""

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
    seed: int = 1701,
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
    seed: int = 1707,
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


def audit_s17_isolation(pkg_root: Path = PKG_ROOT) -> dict[str, Any]:
    """Static AST + filesystem audit verifying S17 pure Python 3.11 stdlib & zero-leakage rules."""
    violations: list[str] = []
    scanned_files = 0
    binary_files_in_pkg: list[str] = []

    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in {".bin", ".sqlite", ".db", ".zip", ".gz", ".dcrystal", ".pt"}:
            binary_files_in_pkg.append(str(p.relative_to(pkg_root)))
            violations.append(f"Forbidden raw/binary artifact inside git tree: {p.name}")
            continue
        if p.suffix != ".py":
            continue

        scanned_files += 1
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if set(parts) & _FORBIDDEN_IMPORTS:
                        violations.append(f"{p.name}: forbidden import '{alias.name}'")
                    if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                        violations.append(f"{p.name}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if set(parts) & _FORBIDDEN_IMPORTS:
                    violations.append(f"{p.name}: forbidden from-import '{node.module}'")
                if len(parts) >= 2 and (parts[0], parts[1]) in _FORBIDDEN_SUBMODULE_PAIRS:
                    violations.append(f"{p.name}: forbidden from-import '{node.module}'")
                for alias in node.names:
                    if (parts[0], alias.name) in _PY312_ONLY_ATTRS:
                        violations.append(
                            f"{p.name}: Python 3.12+-only API '{parts[0]}.{alias.name}'"
                        )
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (node.value.id, node.attr) in _PY312_ONLY_ATTRS:
                    violations.append(
                        f"{p.name}: Python 3.12+-only API '{node.value.id}.{node.attr}'"
                    )
            elif isinstance(node, ast.Attribute) and node.attr == "walk":
                if isinstance(node.value, ast.Name) and node.value.id != "os" and node.value.id != "ast":
                    # Flag Path.walk (Python 3.12+)
                    if "path" in node.value.id.lower() or "dir" in node.value.id.lower():
                        violations.append(f"{p.name}: possible Python 3.12+ Path.walk usage")

    return {
        "passed": len(violations) == 0,
        "scanned_py_files": scanned_files,
        "binary_files_in_pkg": binary_files_in_pkg,
        "violations": violations,
    }
