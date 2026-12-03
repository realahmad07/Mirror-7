"""Contracts & AST isolation audit for Stage S14 (Streaming Ingestion + Truth-Locked Discourse)."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PKG_ROOT = Path(__file__).resolve().parent
_FORBIDDEN_IMPORTS = frozenset({"torch", "transformers", "openai", "anthropic", "google.genai", "litellm"})


@dataclass(frozen=True)
class IngestedClaim:
    """One verified relational claim extracted from raw UTF-8 text with bi-temporal provenance."""

    claim_id: str
    subject: str
    relation: str
    obj: str
    evidence_text: str
    source_doc: str
    ingested_step: int
    valid_until_step: int | None
    support_count: int
    shard_hv_hex: str


@dataclass(frozen=True)
class ContradictionRecord:
    """Recorded conflict between an existing active functional claim and a newer observation."""

    subject: str
    relation: str
    old_obj: str
    new_obj: str
    old_claim_id: str
    new_claim_id: str
    detected_step: int


@dataclass(frozen=True)
class GroundedDiscourseResult:
    """Truth-locked multi-sentence discourse response with strict claim provenance."""

    query: str
    discourse_text: str
    sentences: tuple[str, ...]
    cited_claim_ids: tuple[str, ...]
    abstained: bool
    truth_lock_passed: bool
    hallucinated_claim_count: int
    ctw_bits_per_byte: float
    curiosity_gaps: tuple[str, ...]


def audit_s14_isolation() -> dict[str, Any]:
    violations: list[str] = []
    scanned = 0
    for py in sorted(PKG_ROOT.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if set(a.name.split(".")) & _FORBIDDEN_IMPORTS:
                        violations.append(f"{py.name}: forbidden import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if set(node.module.split(".")) & _FORBIDDEN_IMPORTS:
                    violations.append(f"{py.name}: forbidden import {node.module}")
    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}
