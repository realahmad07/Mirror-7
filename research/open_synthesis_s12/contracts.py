"""Strictly public learner-facing contracts for Stage S12 Program Synthesis.

ISOLATION INVARIANT:
- Pure Python 3.11 stdlib ONLY.
- NEVER exposes hidden test suites or canonical solutions inside ``PublicSynthesisTask``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any
import zlib


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compressed_bits(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    return len(zlib.compress(raw, level=9)) * 8 if raw else 0


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PublicIOExample:
    """One public input/output test example available to the synthesizer during CEGIS."""

    args: tuple[Any, ...]
    expected: Any


@dataclass(frozen=True)
class PublicSynthesisTask:
    """Strictly public synthesis specification (ZERO hidden tests, ZERO canonical solution!)."""

    task_id: str
    benchmark_id: str  # "mbpp" | "humaneval"
    prompt_text: str
    entry_point: str
    arg_names: tuple[str, ...]
    public_examples: tuple[PublicIOExample, ...]
    test_setup_code: str = ""


@dataclass(frozen=True)
class TrainCodeExample:
    """Strictly TRAIN-split example used ONLY for AST library & SHARD index learning."""

    task_id: str
    prompt_text: str
    code: str
    entry_point: str
    arg_names: tuple[str, ...]
