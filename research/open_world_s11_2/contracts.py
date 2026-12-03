"""Strict learner/evaluator contracts & streaming JSON array reader for Stage S11.2."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class PublicHotpotItem:
    """Learner-visible HotpotQA item (ZERO gold answer or supporting_facts)."""

    item_id: str
    question: str
    paragraphs: tuple[tuple[str, tuple[str, ...]], ...]  # (title, (sent0, sent1, ...))


@dataclass(frozen=True)
class PublicWinoItem:
    """Learner-visible WinoGrande item (ZERO gold answer)."""

    item_id: str
    twin_group_id: str
    sentence: str
    option1: str
    option2: str


@dataclass(frozen=True)
class PublicLongMemSItem:
    """Learner-visible LongMemEval-S item (~40-50 haystack sessions, ZERO gold answer/session IDs)."""

    item_id: str
    question: str
    question_date: str
    question_type: str
    sessions: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...]  # (session_id, date, ((role, content), ...))


def stream_json_array_items(path: Path, max_items: int | None = None, chunk_size: int = 1024 * 1024) -> Iterator[dict[str, Any]]:
    """Incrementally stream objects from a large top-level JSON array without loading the full file into RAM."""
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    started = False
    yielded = 0

    with path.open("r", encoding="utf-8") as fh:
        while True:
            if not started:
                chunk = fh.read(chunk_size)
                if not chunk:
                    return
                buf += chunk
                idx = buf.find("[")
                if idx == -1:
                    buf = ""
                    continue
                buf = buf[idx + 1 :]
                pos = 0
                started = True

            while True:
                n = len(buf)
                while pos < n and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos < n and buf[pos] == "]":
                    return
                if pos >= n:
                    break
                try:
                    obj, end_pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                pos = end_pos
                yield obj
                yielded += 1
                if max_items is not None and yielded >= max_items:
                    return

            # Compact consumed prefix and read next chunk
            buf = buf[pos:]
            pos = 0
            chunk = fh.read(chunk_size)
            if not chunk:
                return
            buf += chunk
