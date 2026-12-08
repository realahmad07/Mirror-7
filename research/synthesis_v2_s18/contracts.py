"""Strictly public learner-facing contracts & AST isolation audit for Stage S18 Program Synthesis 2.0.

ISOLATION INVARIANT:
- Pure Python 3.11+ stdlib ONLY (zero Python 3.12+ stdlib APIs).
- NEVER exposes hidden test suites or canonical solutions inside ``PublicSynthesisTask``.
- Enforces automated AST audit against LLM/GPU imports, hardcoded MBPP/HumanEval task IDs,
  and Python 3.12+ stdlib APIs across all package files.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import zlib

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "tensorflow",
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
        "keras",
    }
)

# Disallow Python 3.12+ stdlib attributes so package stays strictly Python 3.11 compatible
_PY312_PLUS_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("itertools", "batched"),
        ("math", "sumprod"),
        ("datetime", "UTC"),
    }
)

# Detect hardcoded benchmark IDs inside synthesizer/learner source (tests & eval harness excluded from task_id regex)
_HARDCODED_BENCH_ID_RE = re.compile(r"\b(?:HumanEval/\d+|MBPP[_:/-]\d+|mbpp:\d+)\b")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compressed_bits(obj: Any) -> int:
    raw = canonical_json_bytes(obj)
    return len(zlib.compress(raw, level=9)) * 8 if raw else 0


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def infer_value_type(val: Any) -> str:
    """Fine-grained runtime value type tag used by Stitch holes, QE-OE, and property signatures."""
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        if not val:
            return "list"
        if all(isinstance(x, bool) for x in val):
            return "list_bool"
        if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            return "list_int"
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return "list_num"
        if all(isinstance(x, str) for x in val):
            return "list_str"
        if all(isinstance(x, dict) for x in val):
            return "list_dict"
        if all(isinstance(x, tuple) for x in val):
            return "list_tuple"
        if all(isinstance(x, list) for x in val):
            return "list_list"
        return "list"
    if isinstance(val, tuple):
        if not val:
            return "tuple"
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return "tuple_num"
        if all(isinstance(x, str) for x in val):
            return "tuple_str"
        if all(isinstance(x, (list, tuple)) for x in val):
            return "tuple_seq"
        return "tuple"
    if isinstance(val, set):
        return "set"
    if isinstance(val, dict):
        return "dict"
    return "any"


def types_compatible(declared: str, observed: str) -> bool:
    """Check whether a declared type tag accepts an observed runtime type tag."""
    if declared == "any" or observed == "any" or declared == observed:
        return True
    if declared == "num" and observed in {"int", "float"}:
        return True
    if declared == "float" and observed == "int":
        return True
    if declared == "list" and observed.startswith("list"):
        return True
    if declared == "list_num" and observed in {"list_int", "list_num", "list"}:
        return True
    if declared == "list_seq" and observed in {"list_list", "list_tuple", "list"}:
        return True
    if declared == "tuple" and observed.startswith("tuple"):
        return True
    if declared == "seq" and (observed.startswith("list") or observed.startswith("tuple") or observed == "str"):
        return True
    if declared == "iter" and (
        observed.startswith("list")
        or observed.startswith("tuple")
        or observed in {"str", "set", "dict"}
    ):
        return True
    return False


@dataclass(frozen=True)
class PublicIOExample:
    """One public input/output test example available to the synthesizer during search & CEGIS."""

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
    declared_arg_types: tuple[str, ...] = ()
    declared_ret_type: str = "any"
    test_setup_code: str = ""
    public_example_policy: str = "first_example"


@dataclass(frozen=True)
class TrainCodeExample:
    """Strictly TRAIN-split example used ONLY for Stitch hole mining & SHARD library learning."""

    task_id: str
    prompt_text: str
    code: str
    entry_point: str
    arg_names: tuple[str, ...]
    sample_io: tuple[PublicIOExample, ...] = ()


@dataclass(frozen=True)
class HoleSpec:
    """Typed hole inside a Stitch-style AST abstraction."""

    hole_name: str  # e.g. "__H0__"
    hole_kind: str  # "agg" | "binop" | "cmpop" | "pred" | "map_fn" | "const_int" | "const_str" | "container" | "str_method" | "regex"
    expected_type: str = "any"


@dataclass(frozen=True)
class StitchAbstraction:
    """Parameterized AST skeleton with typed holes discovered by exact MDL compression gain."""

    abstraction_id: str
    origin: str  # "stitch_mined_train" | "stitch_canonical_family"
    arity: int
    arg_types: tuple[str, ...]
    ret_type: str
    template_code: str  # canonical Python function using _s18_fn, _s18_a0.. and hole placeholders
    holes: tuple[HoleSpec, ...]
    cue_tokens: tuple[str, ...]
    support_count: int
    mdl_gain_bits: int
    ast_size: int
    shard_hv: int = 0


@dataclass(frozen=True)
class SynthesizedCandidate:
    """One candidate program passing public I/O examples, ready for reranking."""

    code: str
    origin: str
    skill_id: str
    ast_size: int
    prompt_alignment: float
    property_score: float
    arg_usage_ratio: float
    non_degenerate: bool
    combined_score: float
    meta: dict[str, Any] = field(default_factory=dict)


def audit_s18_isolation(pkg_root: Path | None = None) -> dict[str, Any]:
    """Static AST audit enforcing zero LLM/GPU/API imports, Python 3.11 compat, and zero hardcoded task IDs."""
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
        is_learner_file = not (rel.startswith("tests/") or rel.startswith("evaluation/"))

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
            elif is_learner_file and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _HARDCODED_BENCH_ID_RE.search(node.value):
                    violations.append(f"{rel}: hardcoded benchmark ID literal {node.value!r}")

    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}
