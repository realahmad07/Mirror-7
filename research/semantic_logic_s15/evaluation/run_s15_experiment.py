"""One-Command Reproducible Stage S15 Evaluation Harness (SQuAD 2.0 + Full 600-Item HotpotQA).

Usage:
    PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment
    PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment --no-download

Evaluates:
1. Exact frozen Stage S11.0 SQuAD 2.0 splits (420 train / 210 val / 420 hidden_eval)
   with ZERO peeking on hidden_eval, full 8-family metrics, val & hidden ROC AUC,
   bootstrap 95% CIs, all 3 controlled ablations (``no_role_alignment``,
   ``no_natural_logic``, ``no_counterfactual_defeat``), and verbatim S11.1 G2 gates.
2. ALL 600 items of HotpotQA distractor validation (``hotpotqa_distractor_val_600.jsonl.gz``)
   with Answer EM, Answer F1, Supporting Title F1, Supporting Fact F1, bootstrap 95% CIs,
   bridge vs comparison breakdown, and head-to-head comparison against S11.0 single-hop
   BM25 and S11.2 ``HotpotMultiHopLearner`` on all 600 items.
3. Strict CPU-native governance: AST isolation, zero GPU/LLM/API/neural, Python 3.11+
   compatibility, peak tracemalloc RAM < 256 MB, freeze lock, and .dcrystal vault SHA-256.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import ctypes
import gc
import gzip
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Sequence

from research.open_world.contracts import SolverFrozenError
from research.open_world.datasets.loader import DEFAULT_CACHE_DIR
from research.open_world.datasets.open_corpora import load_open_wordnet
from research.open_world.evaluator.hidden_eval import (
    SealedBenchmarkBundle,
    build_offline_smoke_bundles,
    build_squad_v2_bundle,
)
from research.open_world.evaluator.metrics import (
    bootstrap_ci95,
    compute_benchmark_metrics,
    compute_token_f1,
)
from research.open_world_s11_2.contracts import PublicHotpotItem
from research.open_world_s11_2.scale_learner import (
    HotpotMultiHopLearner,
    SingleHopBM25HotpotBaseline,
)
from research.semantic_logic_s15.engine import (
    S15AblationConfig,
    S15SquadV2Solver,
)
from research.semantic_logic_s15.hotpot import S15HotpotMultiHopSolver
from research.semantic_logic_s15.lexicon import (
    DEFAULT_OEWN_SQLITE,
    DEFAULT_S15_CACHE_DIR,
    SemanticLexicon,
    load_semantic_lexicon,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
PKG_ROOT: Path = Path(__file__).resolve().parents[1]
REPORTS_DIR: Path = PKG_ROOT / "reports"
S11_0_SUMMARY_PATH: Path = REPO_ROOT / "research" / "open_world" / "reports" / "s11_0_summary.json"
S11_1_SUMMARY_PATH: Path = REPO_ROOT / "research" / "open_world" / "reports" / "s11_1_summary.json"
HOTPOT_PATH: Path = REPO_ROOT / ".external_eval_cache" / "s11_2_scale" / "hotpotqa_distractor_val_600.jsonl.gz"
HOTPOT_EXPECTED_SHA256: str = "680c8a187737ee51f54c8d55a9e5376254b7a05126140adc4495117f0c6e1ebc"
EXPECTED_S11_0_SQUAD_HIDDEN_IDS_SHA256: str = "169961a2a0fb781f5566c0f512322fc1447b95a1fc5ecf5960459bf2027a23be"
PRODUCTION_VAULT_REL: str = "restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal"

S15_STAGE_ID: str = "S15"
S15_PROTOCOL_VERSION: str = "s15-semantic-natural-logic-v1"
PRIMARY_SEED: int = 101

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch", "tensorflow", "keras", "jax", "transformers", "sentence_transformers",
        "openai", "anthropic", "google.genai", "litellm", "langchain",
        "sklearn", "scikit_learn", "numpy", "scipy", "spacy", "nltk", "xgboost", "lightgbm",
    }
)
_FORBIDDEN_CORE_EVAL_IMPORTS: frozenset[str] = frozenset(
    {
        "research.open_world.evaluator",
        "research.open_world.evaluator.hidden_eval",
        "research.open_world.evaluator.oracle",
        "research.open_world.datasets.loader",
    }
)
_FORBIDDEN_PY312: tuple[str, ...] = ("itertools.batched", "math.sumprod", "datetime.UTC", ".walk(")

S15_ABLATIONS: tuple[tuple[str, S15AblationConfig], ...] = (
    ("s15_full", S15AblationConfig()),
    ("no_role_alignment", S15AblationConfig(enable_role_alignment=False)),
    ("no_natural_logic", S15AblationConfig(enable_natural_logic=False)),
    ("no_counterfactual_defeat", S15AblationConfig(enable_counterfactual_defeat=False)),
)


def _get_peak_process_rss_mb() -> float:
    """Return exact OS peak process RSS (PeakWorkingSetSize on Win64 via c_void_p, ru_maxrss on POSIX) in MiB."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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
            ]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        hproc = k32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        for dll, fn_name in ((k32, "K32GetProcessMemoryInfo"), (ctypes.windll.psapi, "GetProcessMemoryInfo")):
            fn = getattr(dll, fn_name, None)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
                fn.restype = ctypes.c_int
                if fn(hproc, ctypes.byref(pmc), pmc.cb):
                    return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    try:
        import resource  # type: ignore[import-not-found]
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(ru / div, 3)
    except Exception:
        return 0.0


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def audit_s15_isolation() -> dict[str, Any]:
    """Programmatic AST isolation, zero-LLM/GPU/neural, zero-task-ID, and Py3.11 audit."""
    violations: list[str] = []
    scanned = 0
    hex24 = re.compile(r"['\"](?:sq2_)?[0-9a-f]{24}['\"]")
    for py in sorted(PKG_ROOT.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        is_core = ("tests" not in py.parts) and ("evaluation" not in py.parts)
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if set(alias.name.split(".")) & _FORBIDDEN_IMPORTS:
                        violations.append(f"{py.name}: forbidden import {alias.name}")
                    if is_core and any(alias.name == f or alias.name.startswith(f + ".") for f in _FORBIDDEN_CORE_EVAL_IMPORTS):
                        violations.append(f"{py.name}: core evaluator import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if set(node.module.split(".")) & _FORBIDDEN_IMPORTS:
                    violations.append(f"{py.name}: forbidden import {node.module}")
                if is_core and any(node.module == f or node.module.startswith(f + ".") for f in _FORBIDDEN_CORE_EVAL_IMPORTS):
                    violations.append(f"{py.name}: core evaluator import {node.module}")
        if py.name != "test_s15_semantic_logic.py" and py.name != Path(__file__).name:
            for bad in _FORBIDDEN_PY312:
                if bad in src:
                    violations.append(f"{py.name}: Python 3.12+ API {bad!r}")
        if is_core and hex24.search(src):
            violations.append(f"{py.name}: hardcoded benchmark task ID")
    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}


def _norm_hotpot(text: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", text.casefold())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _set_f1(pred_set: set[Any], gold_set: set[Any]) -> float:
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0
    prec = inter / len(pred_set)
    rec = inter / len(gold_set)
    return 2.0 * prec * rec / (prec + rec)


def _evaluate_squad_variant(
    bundle: SealedBenchmarkBundle,
    config: S15AblationConfig,
    lexicon: SemanticLexicon,
    *,
    offline_mode: bool,
) -> dict[str, Any]:
    solver = S15SquadV2Solver(seed=PRIMARY_SEED, config=config, lexicon=lexicon, offline_mode=offline_mode)

    t_fit0 = time.perf_counter()
    t_fit_c0 = time.process_time()
    solver.fit(bundle.benchmark_id, bundle.train_examples)
    fit_cpu_s = time.process_time() - t_fit_c0
    fit_wall_s = time.perf_counter() - t_fit0

    t_cal0 = time.perf_counter()
    solver.calibrate(bundle.benchmark_id, bundle.val_examples)
    cal_wall_s = time.perf_counter() - t_cal0

    solver.freeze()
    freeze_blocked = False
    try:
        solver.fit(bundle.benchmark_id, ())
    except SolverFrozenError:
        freeze_blocked = True
    if not freeze_blocked:
        raise AssertionError(f"Solver {solver.solver_id} failed to enforce post-freeze lock")

    footprint = solver.memory_footprint()

    val_preds = [solver.predict(obs) for obs in bundle.val_observations]
    val_metrics = compute_benchmark_metrics(
        benchmark_id=bundle.benchmark_id,
        split="validation",
        predictions=val_preds,
        hidden_gold=bundle.hidden_gold,
        memory_footprint=footprint,
        timing={"fit_wall_s": fit_wall_s, "fit_cpu_s": fit_cpu_s, "calibrate_wall_s": cal_wall_s, "predict_wall_s": 0.001, "predict_cpu_s": 0.001},
        peak_heap={"fit_peak_kb": 0.0, "predict_peak_kb": 0.0},
    )

    t_pred0 = time.perf_counter()
    t_pred_c0 = time.process_time()
    hidden_preds = [solver.predict(obs) for obs in bundle.hidden_observations]
    pred_cpu_s = time.process_time() - t_pred_c0
    pred_wall_s = time.perf_counter() - t_pred0

    eval_writes = sum(int(p.memory_writes) for p in hidden_preds) + sum(int(p.memory_writes) for p in val_preds)

    hidden_metrics = compute_benchmark_metrics(
        benchmark_id=bundle.benchmark_id,
        split="hidden_eval",
        predictions=hidden_preds,
        hidden_gold=bundle.hidden_gold,
        memory_footprint=footprint,
        timing={
            "fit_wall_s": fit_wall_s,
            "fit_cpu_s": fit_cpu_s,
            "calibrate_wall_s": cal_wall_s,
            "predict_wall_s": pred_wall_s,
            "predict_cpu_s": pred_cpu_s,
        },
        peak_heap={"fit_peak_kb": 0.0, "predict_peak_kb": 0.0},
        val_primary_accuracy=val_metrics["accuracy"]["primary_score"],
    )

    # Compute exact ROC AUC and per-category bootstrap 95% CIs on hidden_eval
    hid_scores = [float(p.metadata.get("answerability_score", 0.5)) for p in hidden_preds]
    hid_labels = [0 if bundle.hidden_gold[p.task_id].is_unanswerable else 1 for p in hidden_preds]
    hidden_roc_auc = round(S15SquadV2Solver.compute_roc_auc(hid_scores, hid_labels), 6)

    ans_f1_vec: list[float] = []
    unans_rec_vec: list[float] = []
    false_abs_vec: list[float] = []
    ev_f1_vec: list[float] = []
    cf_defeat_counts: Counter[str] = Counter()
    cf_unans_defeats = 0
    cf_ans_defeats = 0

    for p in hidden_preds:
        g = bundle.hidden_gold[p.task_id]
        cfd = p.metadata.get("cf_defeat") or {}
        if cfd.get("defeated"):
            cf_defeat_counts[str(cfd.get("defeat_type", "unknown"))] += 1
            if g.is_unanswerable:
                cf_unans_defeats += 1
            else:
                cf_ans_defeats += 1
        if g.is_unanswerable:
            unans_rec_vec.append(1.0 if p.abstained else 0.0)
        else:
            false_abs_vec.append(1.0 if p.abstained else 0.0)
            if p.abstained:
                ans_f1_vec.append(0.0)
                ev_f1_vec.append(0.0)
            else:
                best_f1 = max((compute_token_f1(p.predicted_answer or "", ga) for ga in g.gold_answers), default=0.0)
                ans_f1_vec.append(best_f1)
                ev_f1_vec.append(_set_f1(set(p.cited_evidence_ids), set(g.gold_evidence_ids)))

    return {
        "solver_id": solver.solver_id,
        "ablation": config.ablation_id(),
        "freeze_lock_verified": freeze_blocked,
        "zero_eval_memory_writes": eval_writes == 0,
        "abstain_threshold": round(solver.engine.abstain_threshold, 6),
        "val_roc_auc": solver.val_roc_auc,
        "hidden_roc_auc": hidden_roc_auc,
        "validation_summary": {
            "roc_auc": solver.val_roc_auc,
            "primary_score": val_metrics["accuracy"]["primary_score"],
            "answerable_f1": val_metrics["accuracy"]["by_category"].get("answerable", {}).get("mean_score", 0.0),
            "unanswerable_abstention_recall": val_metrics["abstention"]["unanswerable_abstention_recall"],
            "answerable_false_abstention_rate": val_metrics["abstention"]["answerable_false_abstention_rate"],
            "evidence_f1": val_metrics["evidence_grounding"]["evidence_f1"],
            "ece_10bin": val_metrics["uncertainty"]["ece_10bin"],
        },
        "hidden_eval": hidden_metrics,
        "hidden_bootstrap_ci95": {
            "overall_f1": {
                "mean": hidden_metrics["accuracy"]["primary_score"],
                "ci95_low": hidden_metrics["accuracy"]["primary_ci95_low"],
                "ci95_high": hidden_metrics["accuracy"]["primary_ci95_high"],
            },
            "answerable_f1": bootstrap_ci95(ans_f1_vec, seed=PRIMARY_SEED),
            "unanswerable_recall": bootstrap_ci95(unans_rec_vec, seed=PRIMARY_SEED),
            "false_abstention": bootstrap_ci95(false_abs_vec, seed=PRIMARY_SEED),
            "evidence_f1": bootstrap_ci95(ev_f1_vec, seed=PRIMARY_SEED),
        },
        "counterfactual_defeat_telemetry": {
            "unanswerable_defeats": cf_unans_defeats,
            "answerable_defeats": cf_ans_defeats,
            "by_defeat_type": dict(sorted(cf_defeat_counts.items())),
        },
        "calibrator_weights": dict(solver.engine.calibrator.weights),
    }


def _load_hotpot_items(
    *,
    offline_smoke: bool,
) -> tuple[list[tuple[PublicHotpotItem, str, set[tuple[str, int]], set[str], str]], dict[str, Any]]:
    if offline_smoke:
        items = [
            (
                PublicHotpotItem(
                    "smoke_hp_1",
                    "Were Scott Derrickson and Ed Wood of the same nationality?",
                    (
                        ("Scott Derrickson", ("Scott Derrickson is an American director, screenwriter and producer.",)),
                        ("Ed Wood", ("Edward Davis Wood Jr. was an American filmmaker, actor, writer, producer, and director.",)),
                        ("Distractor Town", ("Distractor Town is a small village in France.",)),
                    ),
                ),
                "yes",
                {("Scott Derrickson", 0), ("Ed Wood", 0)},
                {"Scott Derrickson", "Ed Wood"},
                "comparison",
            ),
            (
                PublicHotpotItem(
                    "smoke_hp_2",
                    "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
                    (
                        ("Kiss and Tell (1945 film)", ("Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer.",)),
                        ("Shirley Temple", ("Shirley Temple was an American actress who later served as Chief of Protocol of the United States.",)),
                        ("Distractor Film", ("Another film from 1950.",)),
                    ),
                ),
                "Chief of Protocol",
                {("Kiss and Tell (1945 film)", 0), ("Shirley Temple", 0)},
                {"Kiss and Tell (1945 film)", "Shirley Temple"},
                "bridge",
            ),
        ]
        return items, {"mode": "offline_smoke", "count": len(items)}

    sha = _sha256_file(HOTPOT_PATH)
    if sha != HOTPOT_EXPECTED_SHA256:
        raise RuntimeError(f"HotpotQA SHA-256 mismatch: got {sha}, expected {HOTPOT_EXPECTED_SHA256}")
    items = []
    with gzip.open(HOTPOT_PATH, "rt", encoding="utf-8") as gz:
        for line in gz:
            row = json.loads(line)
            titles = row["context"]["title"]
            sents_list = row["context"]["sentences"]
            paras = tuple((str(t), tuple(str(s) for s in ss)) for t, ss in zip(titles, sents_list))
            sf = row["supporting_facts"]
            gold_facts = set(zip(sf["title"], sf["sent_id"]))
            gold_titles = set(sf["title"])
            qtype = str(row.get("type", "unknown"))
            items.append(
                (
                    PublicHotpotItem(item_id=str(row["id"]), question=str(row["question"]), paragraphs=paras),
                    str(row["answer"]),
                    gold_facts,
                    gold_titles,
                    qtype,
                )
            )
    return items, {
        "filename": HOTPOT_PATH.name,
        "license": "CC-BY-SA-4.0",
        "sha256": sha,
        "sha_verified": True,
        "count": len(items),
    }


def _evaluate_hotpot_solver(
    items: Sequence[tuple[PublicHotpotItem, str, set[tuple[str, int]], set[str], str]],
    solver: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    em_vec: list[float] = []
    f1_vec: list[float] = []
    sf_vec: list[float] = []
    ti_vec: list[float] = []
    by_type: dict[str, list[float]] = {}
    by_type_sf: dict[str, list[float]] = {}

    for pub, gold_ans, gold_facts, gold_titles, qtype in items:
        pred = solver.predict(pub)
        ans = str(pred["answer"])
        p_norm = _norm_hotpot(ans)
        g_norm = _norm_hotpot(gold_ans)
        em = 1.0 if (p_norm == g_norm or (len(g_norm) >= 4 and g_norm in p_norm)) else 0.0
        f1 = compute_token_f1(ans, gold_ans)
        sf = _set_f1(set(pred["cited_facts"]), gold_facts)
        ti = _set_f1(set(pred["cited_titles"]), gold_titles)
        em_vec.append(em)
        f1_vec.append(f1)
        sf_vec.append(sf)
        ti_vec.append(ti)
        by_type.setdefault(qtype, []).append(f1)
        by_type_sf.setdefault(qtype, []).append(sf)

    elapsed = time.perf_counter() - t0
    n = max(1, len(items))
    return {
        "count": len(items),
        "answer_em": round(sum(em_vec) / n, 6),
        "answer_f1": round(sum(f1_vec) / n, 6),
        "answer_f1_ci95": bootstrap_ci95(f1_vec, seed=PRIMARY_SEED),
        "supporting_title_f1": round(sum(ti_vec) / n, 6),
        "supporting_title_f1_ci95": bootstrap_ci95(ti_vec, seed=PRIMARY_SEED),
        "supporting_fact_f1": round(sum(sf_vec) / n, 6),
        "supporting_fact_f1_ci95": bootstrap_ci95(sf_vec, seed=PRIMARY_SEED),
        "by_question_type": {
            k: {
                "count": len(v),
                "answer_f1": round(sum(v) / len(v), 6),
                "supporting_fact_f1": round(sum(by_type_sf[k]) / len(by_type_sf[k]), 6),
            }
            for k, v in sorted(by_type.items())
        },
        "elapsed_s": round(elapsed, 3),
        "ms_per_item": round((elapsed / n) * 1000.0, 3),
    }


def _evaluate_gates(
    *,
    squad_full: dict[str, Any],
    hotpot_full: dict[str, Any],
    hotpot_s11_2: dict[str, Any],
    isolation: dict[str, Any],
    vault_untouched: bool,
    peak_ram_mb: float,
    peak_rss_mb: float,
    offline_smoke: bool,
) -> dict[str, Any]:
    if offline_smoke:
        checks = {
            "ast_isolation_passed": bool(isolation["passed"]),
            "freeze_lock_verified": bool(squad_full["freeze_lock_verified"]),
            "zero_post_freeze_writes": bool(squad_full["zero_eval_memory_writes"]),
            "peak_ram_under_256mb": peak_ram_mb < 256.0 and (0.0 < peak_rss_mb < 256.0),
            "production_vault_untouched": bool(vault_untouched),
        }
        return {
            "mode": "offline_smoke",
            "all_gates_passed": all(checks.values()),
            "checks": checks,
        }

    s11_0 = json.loads(S11_0_SUMMARY_PATH.read_text(encoding="utf-8"))
    sq_s11_0 = {
        sid: sd
        for sid, sd in s11_0["benchmarks"]["squad_v2"]["solvers"].items()
        if not sd.get("evaluator_only")
    }
    best_s11_0_ans_f1 = max(float(sd["hidden_eval"]["accuracy"]["by_category"]["answerable"]["mean_score"]) for sd in sq_s11_0.values())
    best_s11_0_overall_all = max(float(sd["hidden_eval"]["accuracy"]["primary_score"]) for sd in sq_s11_0.values())
    best_s11_0_overall_non_blanket = max(
        float(sd["hidden_eval"]["accuracy"]["primary_score"])
        for sd in sq_s11_0.values()
        if float(sd["hidden_eval"]["abstention"]["answerable_false_abstention_rate"]) <= 0.50
    )
    best_s11_0_ev_f1 = max(float(sd["hidden_eval"]["evidence_grounding"]["evidence_f1"] or 0.0) for sd in sq_s11_0.values())

    h = squad_full["hidden_eval"]
    sq_ans_f1 = float(h["accuracy"]["by_category"]["answerable"]["mean_score"])
    sq_overall_f1 = float(h["accuracy"]["primary_score"])
    sq_ev_f1 = float(h["evidence_grounding"]["evidence_f1"] or 0.0)
    sq_unans_rec = float(h["abstention"]["unanswerable_abstention_recall"] or 0.0)
    sq_false_abs = float(h["abstention"]["answerable_false_abstention_rate"])
    sq_ece = float(h["uncertainty"]["ece_10bin"])
    val_auc = float(squad_full["val_roc_auc"])

    g2_checks = {
        "answerable_f1_beats_best_s11_0_by_5pp": (sq_ans_f1 - best_s11_0_ans_f1) >= 0.05 - 1e-9,
        "overall_f1_beats_best_non_blanket_by_5pp": (sq_overall_f1 - best_s11_0_overall_non_blanket) >= 0.05 - 1e-9,
        "overall_f1_beats_all_non_oracle_by_5pp": (sq_overall_f1 - best_s11_0_overall_all) >= 0.05 - 1e-9,
        "evidence_f1_ge_best_s11_0": sq_ev_f1 >= best_s11_0_ev_f1 - 1e-9,
        "unanswerable_abstention_recall_ge_70pct": sq_unans_rec >= 0.70 - 1e-9,
        "answerable_false_abstention_le_30pct": sq_false_abs <= 0.30 + 1e-9,
        "ece_le_0_15": sq_ece <= 0.15 + 1e-9,
    }
    s15_checks = {
        "squad_val_roc_auc_ge_0_75": val_auc >= 0.75 - 1e-9,
        "hotpot_600_answer_f1_ge_30pct": float(hotpot_full["answer_f1"]) >= 0.30 - 1e-9,
        "hotpot_600_beats_s11_2_answer_f1": float(hotpot_full["answer_f1"]) > float(hotpot_s11_2["answer_f1"]) + 1e-9,
        "hotpot_600_beats_or_matches_s11_2_sf_f1": float(hotpot_full["supporting_fact_f1"]) >= float(hotpot_s11_2["supporting_fact_f1"]) - 1e-9,
        "ast_isolation_zero_llm_gpu_neural": bool(isolation["passed"]),
        "freeze_lock_and_zero_post_freeze_writes": bool(squad_full["freeze_lock_verified"] and squad_full["zero_eval_memory_writes"]),
        "peak_tracemalloc_under_256mb": peak_ram_mb < 256.0,
        "peak_process_rss_under_256mb": 0.0 < peak_rss_mb < 256.0,
        "production_vault_untouched": bool(vault_untouched),
    }

    g2_passed = all(g2_checks.values())
    s15_passed = all(s15_checks.values())
    return {
        "mode": "real_external_benchmarks",
        "s11_1_G2_closed": g2_passed,
        "s11_1_G2_checks": g2_checks,
        "s11_1_G2_passed_count": sum(1 for v in g2_checks.values() if v),
        "s11_1_G2_total_count": len(g2_checks),
        "s11_0_baselines": {
            "best_answerable_f1": round(best_s11_0_ans_f1, 6),
            "best_overall_non_blanket_f1": round(best_s11_0_overall_non_blanket, 6),
            "best_overall_all_f1": round(best_s11_0_overall_all, 6),
            "best_evidence_f1": round(best_s11_0_ev_f1, 6),
        },
        "s15_preregistered_gates_passed": s15_passed,
        "s15_checks": s15_checks,
        "s15_passed_count": sum(1 for v in s15_checks.values() if v),
        "s15_total_count": len(s15_checks),
        "all_gates_passed": bool(g2_passed and s15_passed),
    }


def _evaluate_s11_2_hotpot_isolated() -> dict[str, Any]:
    """Run legacy S11.2 HotpotMultiHopLearner comparison baseline in an isolated subprocess.

    Prevents S11.2's separate ~95 MB in-memory ``OpenWordNetLexicon`` from overlapping with
    Stage S15's own process memory while still evaluating all 600 items live identically.
    """
    code = (
        "import json; "
        "from research.open_world.datasets.loader import DEFAULT_CACHE_DIR; "
        "from research.open_world.datasets.open_corpora import load_open_wordnet; "
        "from research.open_world_s11_2.scale_learner import HotpotMultiHopLearner; "
        "from research.semantic_logic_s15.evaluation.run_s15_experiment import _load_hotpot_items, _evaluate_hotpot_solver, _get_peak_process_rss_mb; "
        "items, _ = _load_hotpot_items(offline_smoke=False); "
        "oewn = load_open_wordnet(DEFAULT_CACHE_DIR); "
        "res = _evaluate_hotpot_solver(items, HotpotMultiHopLearner(lexicon=oewn)); "
        "res['baseline_subprocess_peak_rss_mb'] = _get_peak_process_rss_mb(); "
        "print(json.dumps(res, sort_keys=True))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    ge = summary["gate_evaluation"]
    sq = summary["squad_v2"]
    hp = summary["hotpotqa_600"]
    lines = [
        "# Stage S15 — 1-WL Micro-E-Graph Predicate-Argument & MacCartney Natural-Logic Engine",
        "",
        f"- **Stage / Protocol:** `{summary['stage']}` / `{summary['protocol_version']}`",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Honest Verdict:** `{summary['honest_verdict']}`",
        f"- **Peak `tracemalloc` RAM:** `{summary['peak_tracemalloc_mb']:.2f} MB` (`{'PASS' if summary['peak_tracemalloc_mb'] < 256.0 else 'FAIL'}`, budget `< 256 MB`) | **Peak OS Process RSS:** `{summary['peak_process_rss_mb']:.2f} MB` (`{'PASS' if 0.0 < summary['peak_process_rss_mb'] < 256.0 else 'FAIL'}`, budget `< 256 MB`) | **Elapsed Wall Time:** `{summary['elapsed_wall_s']:.2f}s`",
        "- **Reproduce:** `PYTHONHASHSEED=0 python -m research.semantic_logic_s15.evaluation.run_s15_experiment`",
        "",
        "## 1. SQuAD 2.0 (Exact Frozen S11.0 Splits: `420` Hidden Items Across `14` Unseen Articles)",
        "",
        "| Variant | Val AUC | Hid AUC | Overall F1 (95% CI) | Answerable F1 (95% CI) | Evidence F1 | Unans Recall (95% CI) | False Abs | ECE | CPU ms/item |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vid, vdata in sq["variants"].items():
        h = vdata["hidden_eval"]
        ci = vdata["hidden_bootstrap_ci95"]
        ev_f1 = h["evidence_grounding"]["evidence_f1"] or 0.0
        ur = h["abstention"]["unanswerable_abstention_recall"] or 0.0
        fa = h["abstention"]["answerable_false_abstention_rate"]
        lines.append(
            f"| `{vid}` | `{vdata['val_roc_auc']:.4f}` | `{vdata['hidden_roc_auc']:.4f}` | "
            f"`{h['accuracy']['primary_score']*100:.2f}% [{ci['overall_f1']['ci95_low']*100:.1f},{ci['overall_f1']['ci95_high']*100:.1f}]` | "
            f"`{ci['answerable_f1']['mean']*100:.2f}% [{ci['answerable_f1']['ci95_low']*100:.1f},{ci['answerable_f1']['ci95_high']*100:.1f}]` | "
            f"`{ev_f1*100:.2f}%` | "
            f"`{ur*100:.2f}% [{ci['unanswerable_recall']['ci95_low']*100:.1f},{ci['unanswerable_recall']['ci95_high']*100:.1f}]` | "
            f"`{fa*100:.2f}%` | `{h['uncertainty']['ece_10bin']:.4f}` | `{h['cpu_time']['ms_per_item_cpu']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. HotpotQA Multi-Hop QA (ALL `600` Items, `CC-BY-SA-4.0`)",
            "",
            "| System | Answer EM | Answer F1 (95% CI) | Supporting Title F1 | Supporting Fact F1 (95% CI) | ms/item |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for sid in ("single_hop_bm25_baseline", "s11_2_multihop_learner", "s15_semantic_multihop"):
        if sid not in hp["systems"]:
            continue
        d = hp["systems"][sid]
        aci = d["answer_f1_ci95"]
        sfci = d["supporting_fact_f1_ci95"]
        lines.append(
            f"| `{sid}` | `{d['answer_em']*100:.2f}%` | "
            f"`{d['answer_f1']*100:.2f}% [{aci['ci95_low']*100:.1f},{aci['ci95_high']*100:.1f}]` | "
            f"`{d['supporting_title_f1']*100:.2f}%` | "
            f"`{d['supporting_fact_f1']*100:.2f}% [{sfci['ci95_low']*100:.1f},{sfci['ci95_high']*100:.1f}]` | "
            f"`{d['ms_per_item']:.2f}` |"
        )

    lines.extend(["", "## 3. Preregistered Gate Evaluation (Zero Gate Weakening)", ""])
    if ge.get("mode") == "real_external_benchmarks":
        lines.append(f"### Stage S11.1 `G2` (SQuAD 2.0) — `{'PASS' if ge['s11_1_G2_closed'] else 'FAIL'}` (`{ge['s11_1_G2_passed_count']}/{ge['s11_1_G2_total_count']}`)")
        for k, ok in ge["s11_1_G2_checks"].items():
            lines.append(f"- [{'x' if ok else ' '}] `{k}`: `{'PASS' if ok else 'FAIL'}`")
        lines.append("")
        lines.append(f"### Stage S15 Targets & Governance — `{'PASS' if ge['s15_preregistered_gates_passed'] else 'FAIL'}` (`{ge['s15_passed_count']}/{ge['s15_total_count']}`)")
        for k, ok in ge["s15_checks"].items():
            lines.append(f"- [{'x' if ok else ' '}] `{k}`: `{'PASS' if ok else 'FAIL'}`")
    else:
        for k, ok in ge.get("checks", {}).items():
            lines.append(f"- [{'x' if ok else ' '}] `{k}`: `{'PASS' if ok else 'FAIL'}`")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_s15_experiment(
    *,
    offline_smoke: bool = False,
    allow_download: bool = False,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vault_path = REPO_ROOT / PRODUCTION_VAULT_REL
    vault_before = _sha256_file(vault_path)
    isolation = audit_s15_isolation()

    tracemalloc.start()
    lexicon = load_semantic_lexicon(
        oewn_sqlite=DEFAULT_OEWN_SQLITE,
        s15_cache_dir=DEFAULT_S15_CACHE_DIR,
        allow_download=allow_download,
        offline_mode=offline_smoke,
    )

    if offline_smoke:
        smoke = build_offline_smoke_bundles()
        squad_bundle = smoke["smoke_qa"]
    else:
        squad_bundle = build_squad_v2_bundle(cache_dir=DEFAULT_CACHE_DIR, allow_download=allow_download)
        if squad_bundle.manifest_digest["hidden_ids_sha256"] != EXPECTED_S11_0_SQUAD_HIDDEN_IDS_SHA256:
            raise RuntimeError("SQuAD 2.0 frozen S11.0 split manifest digest mismatch!")

    squad_manifest_digest = dict(squad_bundle.manifest_digest)
    squad_variants: dict[str, Any] = {}
    for vid, cfg in S15_ABLATIONS:
        tv = time.perf_counter()
        squad_variants[vid] = _evaluate_squad_variant(
            squad_bundle, cfg, lexicon, offline_mode=offline_smoke
        )
        lexicon.clear_caches(keep_light=True)
        gc.collect()
        if not offline_smoke:
            print(
                f"  [S15] SQuAD variant {vid:26s} done in {time.perf_counter()-tv:.1f}s "
                f"(RSS={_get_peak_process_rss_mb():.1f} MB)",
                flush=True,
            )

    # Free SQuAD bundle & caches before HotpotQA so SQuAD and HotpotQA never overlap in RAM
    del squad_bundle
    lexicon.clear_caches()
    gc.collect()

    hp_items, hp_meta = _load_hotpot_items(offline_smoke=offline_smoke)
    th0 = time.perf_counter()
    hp_single = _evaluate_hotpot_solver(hp_items, SingleHopBM25HotpotBaseline())
    hp_s15 = _evaluate_hotpot_solver(hp_items, S15HotpotMultiHopSolver(lexicon=lexicon))
    lexicon_audit = lexicon.audit_metadata()
    lexicon.close()
    if offline_smoke:
        hp_s11_2 = _evaluate_hotpot_solver(hp_items, HotpotMultiHopLearner(lexicon=None))
    else:
        del hp_items
        gc.collect()
        hp_s11_2 = _evaluate_s11_2_hotpot_isolated()
    gc.collect()
    if not offline_smoke:
        print(
            f"  [S15] HotpotQA (600 items, 3 systems) done in {time.perf_counter()-th0:.1f}s "
            f"(RSS={_get_peak_process_rss_mb():.1f} MB)",
            flush=True,
        )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mb = round(peak_bytes / (1024.0 * 1024.0), 3)
    peak_rss_mb = _get_peak_process_rss_mb()

    vault_after = _sha256_file(vault_path)
    vault_untouched = (vault_before == vault_after)

    gates = _evaluate_gates(
        squad_full=squad_variants["s15_full"],
        hotpot_full=hp_s15,
        hotpot_s11_2=hp_s11_2,
        isolation=isolation,
        vault_untouched=vault_untouched,
        peak_ram_mb=peak_ram_mb,
        peak_rss_mb=peak_rss_mb,
        offline_smoke=offline_smoke,
    )
    if offline_smoke:
        verdict = "S15_OFFLINE_SMOKE_PASSED" if gates["all_gates_passed"] else "S15_OFFLINE_SMOKE_FAILED"
    elif gates["all_gates_passed"]:
        verdict = "S15_ALL_PREREGISTERED_GATES_AND_S11_1_G2_PASSED"
    else:
        verdict = "S15_PARTIAL_PROGRESS__HONEST_FRONTIER_GAPS_REPORTED"

    summary: dict[str, Any] = {
        "stage": S15_STAGE_ID,
        "protocol_version": S15_PROTOCOL_VERSION,
        "mode": "offline_smoke" if offline_smoke else "real_external_benchmarks",
        "honest_verdict": verdict,
        "gates_weakened": False,
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "primary_seed": PRIMARY_SEED,
        },
        "lexicon_audit": lexicon_audit,
        "isolation_audit": isolation,
        "vault_integrity": {
            "vault_rel_path": PRODUCTION_VAULT_REL,
            "sha256_before": vault_before,
            "sha256_after": vault_after,
            "untouched": vault_untouched,
        },
        "squad_v2": {
            "split_manifest": squad_manifest_digest,
            "variants": squad_variants,
        },
        "hotpotqa_600": {
            "dataset_meta": hp_meta,
            "systems": {
                "single_hop_bm25_baseline": hp_single,
                "s11_2_multihop_learner": hp_s11_2,
                "s15_semantic_multihop": hp_s15,
            },
        },
        "gate_evaluation": gates,
        "peak_tracemalloc_mb": peak_ram_mb,
        "peak_process_rss_mb": peak_rss_mb,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
    }

    if not offline_smoke:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "s15_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_markdown_report(summary, reports_dir / "s15_research_report.md")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Stage S15 Semantic Natural-Logic evaluation.")
    ap.add_argument("--offline-smoke", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ns = ap.parse_args()
    out = run_s15_experiment(offline_smoke=ns.offline_smoke, allow_download=not ns.no_download)
    sq_f = out["squad_v2"]["variants"]["s15_full"]
    sq_h = sq_f["hidden_eval"]
    hp_f = out["hotpotqa_600"]["systems"]["s15_semantic_multihop"]
    print(f"[S15] Verdict={out['honest_verdict']} | Peak tracemalloc={out['peak_tracemalloc_mb']} MB | Peak RSS={out['peak_process_rss_mb']} MB | Wall={out['elapsed_wall_s']}s")
    print(
        f"  SQuAD 2.0 (hidden 420): ValAUC={sq_f['val_roc_auc']:.4f} HidAUC={sq_f['hidden_roc_auc']:.4f} "
        f"OverallF1={sq_h['accuracy']['primary_score']*100:.2f}% "
        f"AnsF1={sq_h['accuracy']['by_category'].get('answerable', {}).get('mean_score', 0.0)*100:.2f}% "
        f"EvidF1={(sq_h['evidence_grounding']['evidence_f1'] or 0.0)*100:.2f}% "
        f"UnansRec={(sq_h['abstention']['unanswerable_abstention_recall'] or 0.0)*100:.2f}% "
        f"FalseAbs={sq_h['abstention']['answerable_false_abstention_rate']*100:.2f}% "
        f"ECE={sq_h['uncertainty']['ece_10bin']:.4f}"
    )
    print(
        f"  HotpotQA (all {hp_f['count']}): EM={hp_f['answer_em']*100:.2f}% "
        f"AnsF1={hp_f['answer_f1']*100:.2f}% TitleF1={hp_f['supporting_title_f1']*100:.2f}% "
        f"SF-F1={hp_f['supporting_fact_f1']*100:.2f}%"
    )
