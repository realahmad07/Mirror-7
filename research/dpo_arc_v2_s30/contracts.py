"""Immutable contracts, AST isolation audit, memory telemetry, and bootstrap CI utilities for Stage S30.

STRICT GOVERNANCE:
- Pure Python 3.11+ standard library ONLY (zero Python 3.12+ stdlib APIs, zero third-party packages).
- ZERO GPU, ZERO neural networks, ZERO pretrained LLMs, ZERO external APIs.
- ZERO hardcoded 8-hex ARC-AGI-1 task IDs in any module.
- ZERO modification to other packages, README.md, or `.dcrystal`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from research.arc_agi_s20.contracts import Grid, TaskPrediction
from research.disambiguated_synthesis_arc_s23.contracts import (
    DCRYSTAL_EXPECTED_SHA256,
    FORBIDDEN_IMPORTS,
    bootstrap_rate_ci95,
    clear_organ_caches,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)

_PY312_PLUS_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("itertools", "batched"),
        ("math", "sumprod"),
        ("datetime", "UTC"),
    }
)
_ARC_HEX_ID_RE = re.compile(r"^[0-9a-f]{8}$")


@dataclass(frozen=True)
class S30DpoArcConfig:
    """Controlled ablation configuration for Stage S30 Equivariant DPO ARC-AGI v2."""

    name: str = "s30_full"
    use_dpo: bool = True
    use_symmetry_quotient: bool = True
    use_lifted_library: bool = True
    use_s23_fallback: bool = True
    max_dpo_steps: int = 4
    max_vertices: int = 48
    max_search_ms: float = 250.0
    max_dpo_beam: int = 12


@dataclass(frozen=True)
class S30Prediction:
    """Extended per-task prediction telemetry for Stage S30."""

    base: TaskPrediction
    dpo_solved: bool
    dpo_rules_used: tuple[str, ...]
    dpo_h_delta_initial: int
    dpo_h_delta_final: int
    s23_fallback_used: bool
    conservation_laws: tuple[str, ...]
    vertex_count: int


def clear_s30_caches() -> None:
    """Clear Mirror 7 perception & resonator caches between runs."""
    clear_organ_caches()


def audit_s30_isolation(pkg_root: Path | None = None) -> dict[str, Any]:
    """Static AST audit enforcing zero LLM/GPU/3rd-party imports, Py3.11 compat, and zero hardcoded ARC IDs."""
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

    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}


__all__ = [
    "DCRYSTAL_EXPECTED_SHA256",
    "S30DpoArcConfig",
    "S30Prediction",
    "audit_s30_isolation",
    "bootstrap_rate_ci95",
    "clear_s30_caches",
    "get_process_peak_rss_mb",
    "paired_bootstrap_diff_ci95",
    "verify_dcrystal_untouched",
]
