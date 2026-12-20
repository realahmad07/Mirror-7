"""Stage S32: Mirror 7 v2 Unified Assistant CLI.

Usage:
    python -m research.mirror7_v2_capstone_s32.cli --mode status
    python -m research.mirror7_v2_capstone_s32.cli --mode ask --payload '{"question": "..."}'
    python -m research.mirror7_v2_capstone_s32.cli --mode demo
    python -m research.mirror7_v2_capstone_s32.cli --mode repl

Pure Python 3.11+ stdlib + Mirror 7 organs only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .v2_assistant import Mirror7V2Assistant


def build_v2_demo_queries() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "v2_demo_1_dialogue_crystal",
            "modality": "dialogue",
            "question": "Where does Ahmad live?",
        },
        {
            "query_id": "v2_demo_2_ungrounded_abstention",
            "modality": "dialogue",
            "question": "What is the boiling point of liquid tungsten on Mars?",
        },
        {
            "query_id": "v2_demo_3_bitemporal_memory",
            "modality": "long_memory_qa",
            "question": "Where do I currently live?",
            "question_date": "2026-06-01",
            "question_type": "knowledge-update",
            "sessions": [
                {
                    "session_id": "sess_old",
                    "session_date": "2025-01-10",
                    "turns": [{"role": "user", "content": "I live in Boston right now."}],
                },
                {
                    "session_id": "sess_new",
                    "session_date": "2026-03-15",
                    "turns": [{"role": "user", "content": "I moved to Seattle last week and I live in Seattle now."}],
                },
            ],
        },
        {
            "query_id": "v2_demo_4_arc_visual",
            "modality": "arc_grid",
            "arc_task": {
                "task_id": "demo_arc_flip_h",
                "train": [
                    {"input": [[1, 0, 2], [3, 0, 4]], "output": [[2, 0, 1], [4, 0, 3]]},
                ],
                "test": [{"input": [[5, 0, 6], [7, 0, 8]]}],
            },
        },
    ]


def run_demo(assistant: Mirror7V2Assistant) -> dict[str, Any]:
    l1 = assistant.learn("Ahmad", "live", "Seattle", t_val_start=100, raw_text="Ahmad lives in Seattle.")
    l2 = assistant.learn("Mirror7", "architecture", "non-neural CPU-native", t_val_start=101, derived_from=(l1["claim_id"],))
    results = [assistant.ask(q) for q in build_v2_demo_queries()]
    retract_res = assistant.retract(l1["claim_id"])
    return {
        "ok": True,
        "mode": "demo",
        "learned": [l1, l2],
        "queries": results,
        "surgical_unlearning": retract_res,
        "status": assistant.status(include_vault_hash=False),
    }


def run_repl(assistant: Mirror7V2Assistant) -> int:
    print("Mirror 7 v2 Assistant REPL (type 'exit' or 'quit' to stop)")
    print("Commands: /learn <subj> <attr> <val> | /retract <claim_id> | /status | <question>")
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit", "/quit", "/exit"}:
            break
        if text == "/status":
            print(json.dumps(assistant.status(include_vault_hash=False), indent=2))
        elif text.startswith("/learn "):
            parts = text.split(maxsplit=3)
            if len(parts) < 4:
                print(json.dumps({"ok": False, "error": "Usage: /learn <subj> <attr> <val>"}))
            else:
                print(json.dumps(assistant.learn(parts[1], parts[2], parts[3]), indent=2))
        elif text.startswith("/retract "):
            cid = text.split(maxsplit=1)[1].strip()
            print(json.dumps(assistant.retract(cid), indent=2))
        else:
            print(json.dumps(assistant.chat(text), indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mirror 7 v2 Unified Assistant CLI")
    parser.add_argument("--mode", choices=("status", "ask", "demo", "repl"), default="status")
    parser.add_argument("--payload", type=str, default="", help="JSON payload for --mode ask")
    parser.add_argument("--include-vault-hash", action="store_true")
    args = parser.parse_args(argv)

    assistant = Mirror7V2Assistant()
    if args.mode == "status":
        print(json.dumps(assistant.status(include_vault_hash=args.include_vault_hash), indent=2))
        return 0
    if args.mode == "ask":
        if not args.payload:
            print(json.dumps({"ok": False, "error": "--payload JSON is required for --mode ask"}))
            return 2
        payload = json.loads(args.payload)
        print(json.dumps(assistant.ask(payload), indent=2))
        return 0
    if args.mode == "demo":
        print(json.dumps(run_demo(assistant), indent=2))
        return 0
    if args.mode == "repl":
        return run_repl(assistant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
