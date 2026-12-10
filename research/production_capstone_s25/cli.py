"""Stage S25: Production Non-Neural Mirror 7 CLI.

Usage:
    python -m research.production_capstone_s25.cli --mode status
    python -m research.production_capstone_s25.cli --mode ask --payload '{"question": "...", "sentences": ["..."]}'
    python -m research.production_capstone_s25.cli --mode demo [--offline]

Pure Python 3.11+ stdlib + Mirror 7 organs only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .runtime_bridge import (
    Mirror7ProductionNonNeuralRuntime,
    get_production_runtime_status,
)


def build_demo_queries() -> list[dict[str, Any]]:
    """Return the 7-modality live production verification suite."""
    return [
        {
            "query_id": "demo_1_extractive_qa",
            "modality": "extractive_qa",
            "question": "Who founded Mirror 7?",
            "sentences": [
                "Mirror 7 is a CPU-native non-neural AI research architecture.",
                "Ahmad Hassan founded Mirror 7 as an open-source research project.",
                "The repository uses Apache-2.0 licensing.",
            ],
        },
        {
            "query_id": "demo_2_unanswerable_abstention",
            "modality": "extractive_qa",
            "question": "What is the boiling point of liquid tungsten on Mars?",
            "sentences": [
                "Mirror 7 runs on commodity CPUs without GPUs or pretrained LLMs.",
                "All verified organs enforce calibrated epistemic abstention.",
            ],
        },
        {
            "query_id": "demo_3_commonsense_choice",
            "modality": "causal_choice",
            "premise": "The student studied hard for the exam.",
            "choices": [
                "The student passed the exam.",
                "The river froze in winter.",
            ],
            "relation_direction": "effect",
        },
        {
            "query_id": "demo_4_bitemporal_memory",
            "modality": "long_memory_qa",
            "question": "Where do I currently live?",
            "question_date": "2026-06-01",
            "sessions": [
                {
                    "session_id": "sess_old",
                    "session_date": "2025-01-10",
                    "turns": [
                        {"role": "user", "content": "I live in Boston right now."},
                    ],
                },
                {
                    "session_id": "sess_new",
                    "session_date": "2026-03-15",
                    "turns": [
                        {"role": "user", "content": "I moved to Seattle last week and I live in Seattle now."},
                    ],
                },
            ],
        },
        {
            "query_id": "demo_5_program_synthesis",
            "modality": "program_synthesis",
            "synthesis_task": {
                "task_id": "demo_double_sum",
                "prompt_text": "Write a function that returns the sum of all elements in a list.",
                "entry_point": "sum_list",
                "arg_names": ["nums"],
                "public_examples": [
                    {"args": [[1, 2, 3]], "expected": 6},
                    {"args": [[10, -2, 5]], "expected": 13},
                    {"args": [[]], "expected": 0},
                ],
            },
        },
        {
            "query_id": "demo_6_arc_visual",
            "modality": "arc_grid",
            "arc_task": {
                "task_id": "demo_arc_flip_h",
                "train": [
                    {"input": [[1, 0, 2], [3, 0, 4]], "output": [[2, 0, 1], [4, 0, 3]]},
                    {"input": [[5, 6, 0], [0, 7, 8]], "output": [[0, 6, 5], [8, 7, 0]]},
                ],
                "test": [
                    {"input": [[9, 1, 0], [2, 0, 3]]},
                ],
            },
        },
        {
            "query_id": "demo_7_continual_status",
            "modality": "continual_status",
            "continual_action": "status",
        },
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m research.production_capstone_s25.cli",
        description="Mirror 7 Stage S25 Production Non-Neural CPU-Native CLI",
    )
    parser.add_argument(
        "--mode",
        choices=("status", "ask", "demo"),
        default="status",
        help="Operation mode: status (zero eager load), ask (single JSON query), or demo (7-modality suite).",
    )
    parser.add_argument(
        "--payload",
        type=str,
        default=None,
        help="JSON string payload for --mode ask.",
    )
    parser.add_argument(
        "--payload-file",
        type=str,
        default=None,
        help="Path to JSON file payload for --mode ask.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline_mode=True (no .external_eval_cache/ reads).",
    )
    parser.add_argument(
        "--skip-vault-hash",
        action="store_true",
        help="Skip SHA-256 hashing of .dcrystal in --mode status for instant check.",
    )
    args = parser.parse_args(argv)

    if args.mode == "status":
        status = get_production_runtime_status(include_vault_hash=not args.skip_vault_hash)
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0

    runtime = Mirror7ProductionNonNeuralRuntime(offline_mode=bool(args.offline))
    try:
        if args.mode == "ask":
            if args.payload_file:
                raw_text = Path(args.payload_file).read_text(encoding="utf-8")
                payload = json.loads(raw_text)
            elif args.payload:
                payload = json.loads(args.payload)
            else:
                if not sys.stdin.isatty():
                    payload = json.loads(sys.stdin.read())
                else:
                    parser.error("--mode ask requires --payload, --payload-file, or JSON on stdin")
                    return 2
            result = runtime.ask(payload)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("ok") else 1

        # --mode demo
        queries = build_demo_queries()
        results = [runtime.ask(q) for q in queries]
        output = {
            "ok": True,
            "mode": "demo",
            "offline_mode": bool(args.offline),
            "modalities_executed": len(results),
            "loaded_organs": list(runtime.loaded_organs),
            "results": results,
            "status": runtime.status(include_vault_hash=False),
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
