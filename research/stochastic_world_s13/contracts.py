"""Strictly public learner-facing contracts for Stage S13 Stochastic Interactive Worlds.

ISOLATION INVARIANT:
- Pure Python 3.11 stdlib ONLY.
- NEVER imports ``simulator`` or ``oracle``.
- Public observations carry noisy facts, explicit ``UNOBSERVED`` occlusions, and tool outputs —
  NEVER true hidden transition probabilities, hidden guards, or latent ground-truth state.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any
import zlib

FactTuple = tuple[str, str, str]  # (subject, predicate, value)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compressed_bits(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    return len(zlib.compress(raw, level=9)) * 8 if raw else 0


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


@dataclass(frozen=True)
class ActionCall:
    """Public grounded action or diagnostic tool invocation."""

    name: str
    args: tuple[str, ...]
    is_tool: bool = False


@dataclass(frozen=True)
class PublicObservation:
    """Public, potentially noisy and partially occluded world observation."""

    observed_facts: frozenset[FactTuple]
    occluded_keys: frozenset[tuple[str, str]]  # (subject, predicate) whose true value is UNOBSERVED
    entities: tuple[str, ...]
    entity_types: tuple[tuple[str, str], ...]
    step_index: int = 0
    tool_result: str = ""


@dataclass(frozen=True)
class StochasticEpisode:
    """One public before/action/after transition observation (NO hidden parameters!)."""

    episode_id: str
    before: PublicObservation
    action: ActionCall
    after: PublicObservation
    action_succeeded_signal: bool  # noisy/observable execution acknowledgment (not hidden rule)
    seed_tag: str = ""
