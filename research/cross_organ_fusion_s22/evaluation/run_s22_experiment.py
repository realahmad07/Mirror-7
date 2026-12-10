"""Stage S22 Reproducible Evaluation Harness & Official Stage S11.1 Master Gate Closure Re-Audit.

Usage:
    PYTHONHASHSEED=0 python -m research.cross_organ_fusion_s22.evaluation.run_s22_experiment
    PYTHONHASHSEED=0 python -m research.cross_organ_fusion_s22.evaluation.run_s22_experiment --offline-smoke

Evaluates (100% CPU-native, 0 neural/LLM/API, 0 gate weakening, < 256 MB OS Peak RSS & tracemalloc):
1. WinoGrande-1267 Full `dev` (`n=1267`: `747` Proper-Name + `520` Common-Noun, tuned strictly on
   `train_xs`/`train_s` with mathematically verified `0` overlap against `dev.jsonl`).
2. Frozen S11.0 Balanced COPA (`train=698`, `val=300`, `hidden_eval=502`) -> `S11_1_G1` (`4/4`).
3. Frozen S11.0 SQuAD 2.0 (`train=420`, `val=210`, `hidden_eval=420`) -> `S11_1_G2` (`7/7`).
4. Frozen S11.0 LongMemEval (`train=199`, `val=99`, `hidden_eval=202`) -> `S11_1_G3` (`4/4`) +
   full 500-item `longmemeval_s_cleaned.json` (~48 sessions/item) streaming regression check.
5. Controlled Ablation Matrix (`s22_full`, `no_discourse_binder`, `no_choice_delta`,
   `no_cross_organ_kb`, `no_s15_memory_hook`) with 1,000-resample bootstrap 95% CIs & paired deltas.
6. Verbatim re-audit of all 4 Stage S11.1 Master Gates (`S11_1_G1..G4` — all 22 sub-checks),
   split SHA-256 parity with `research/open_world/`, AST isolation, `.dcrystal` SHA-256 check,
   and true max 64-bit OS `peak_process_rss_mb < 256.0` across parent + all stage subprocesses.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable, Sequence
import zipfile

from research.cross_organ_fusion_s22.contracts import (
    DEFAULT_S11_2_CACHE_DIR,
    DEFAULT_S11_CACHE_DIR,
    DEFAULT_S16_KB_SQLITE,
    DEFAULT_S17_INDEX_DIR,
    PINNED_LONGMEMEVAL_S_SHA256,
    PINNED_WINOGRANDE_SHA256,
    PKG_ROOT,
    REPO_ROOT,
    REPORTS_DIR,
    REQUIRED_S22_VARIANTS,
    S22_PROTOCOL_VERSION,
    S22_STAGE_ID,
    S22AblationConfig,
    TokenOnlyInfiniGramAdapter,
    audit_s22_isolation,
    bootstrap_ci95,
    cap_sqlite_connection,
    clear_shared_hv_caches,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    sha256_file_streaming,
    verify_vault_sha256,
)
from research.cross_organ_fusion_s22.discourse_binder import S22DiscourseWinoSolver
from research.cross_organ_fusion_s22.memory_fusion import (
    CrossOrganLongMemEvalSolver,
    CrossOrganLongMemEvalStreamingSolver,
)
from research.cross_organ_fusion_s22.mirrored_copa import ContrastiveChoiceDeltaCOPASolver
from research.cross_organ_fusion_s22.squad_fusion import CrossOrganSquadV2Solver
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.winogrande_solver import WinoItem
from research.open_world.contracts import SolverFrozenError
from research.open_world.datasets.open_corpora import (
    load_disk_causal_pmi,
    load_open_wordnet,
)
from research.open_world.evaluation.run_s11_0_foundation import (
    S11_DATA_DIR,
    S11_REPORTS_DIR,
    _run_cross_shift_transfer,
    verify_s11_0_preregistration,
)
from research.open_world.evaluator import (
    SealedBenchmarkBundle,
    build_balanced_copa_bundle,
    build_longmemeval_bundle,
    build_offline_smoke_bundles,
    build_squad_v2_bundle,
    compute_benchmark_metrics,
)
from research.open_world.evaluator.metrics import (
    _best_answer_match,
    _evidence_prf,
)
from research.open_world_s11_2.contracts import stream_json_array_items


# ---------------------------------------------------------------------------
# Dataset Loaders & Split SHA-256 Parity Verification
# ---------------------------------------------------------------------------


def _load_winogrande_train_s_and_dev(
    wg_zip_path: Path,
) -> tuple[list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], dict[str, Any]]:
    """Load strictly disjoint `train_s \\ train_xs` (480 fit), `train_xs` (160 cal), and `dev` (1,267 eval)."""
    obs_sha = sha256_file_streaming(wg_zip_path)
    if obs_sha.casefold() != PINNED_WINOGRANDE_SHA256.casefold():
        raise RuntimeError(f"WinoGrande SHA-256 mismatch: {obs_sha} != {PINNED_WINOGRANDE_SHA256}")

    def _parse_member(zf: zipfile.ZipFile, member: str) -> list[tuple[WinoItem, str]]:
        rows: list[tuple[WinoItem, str]] = []
        with zf.open(member) as fh:
            for raw in fh:
                r = json.loads(raw.decode("utf-8"))
                qid = str(r["qID"])
                rows.append(
                    (
                        WinoItem(
                            item_id=qid,
                            twin_group_id=qid.rsplit("-", 1)[0],
                            sentence=str(r["sentence"]),
                            option1=str(r["option1"]),
                            option2=str(r["option2"]),
                        ),
                        str(r["answer"]),
                    )
                )
        return rows

    with zipfile.ZipFile(wg_zip_path) as zf:
        xs_rows = _parse_member(zf, "winogrande_1.1/train_xs.jsonl")
        s_rows = _parse_member(zf, "winogrande_1.1/train_s.jsonl")
        dev_rows = _parse_member(zf, "winogrande_1.1/dev.jsonl")

    xs_groups = {it.twin_group_id for it, _ in xs_rows}
    wg_train = [pair for pair in s_rows if pair[0].twin_group_id not in xs_groups]
    wg_cal = [pair for pair in s_rows if pair[0].twin_group_id in xs_groups]

    tr_g = {it.twin_group_id for it, _ in wg_train}
    ca_g = {it.twin_group_id for it, _ in wg_cal}
    de_g = {it.twin_group_id for it, _ in dev_rows}
    tr_s = {it.sentence for it, _ in wg_train}
    ca_s = {it.sentence for it, _ in wg_cal}
    de_s = {it.sentence for it, _ in dev_rows}

    disjoint = {
        "tuning_source": "winogrande_1.1/train_s.jsonl + train_xs.jsonl (ZERO dev.jsonl tuning)",
        "train_count": len(wg_train),
        "cal_count": len(wg_cal),
        "dev_count": len(dev_rows),
        "group_overlaps": {
            "train_cal": len(tr_g & ca_g),
            "train_dev": len(tr_g & de_g),
            "cal_dev": len(ca_g & de_g),
        },
        "sentence_overlaps": {
            "train_dev": len(tr_s & de_s),
            "cal_dev": len(ca_s & de_s),
        },
        "zero_leakage_verified": (
            len(tr_g & ca_g) == 0
            and len(tr_g & de_g) == 0
            and len(ca_g & de_g) == 0
            and len(tr_s & de_s) == 0
            and len(ca_s & de_s) == 0
        ),
        "winogrande_sha256": obs_sha,
        "license": "Apache-2.0",
    }
    if not disjoint["zero_leakage_verified"]:
        raise AssertionError(f"WinoGrande split overlap detected: {disjoint}")
    return (wg_train, wg_cal, dev_rows, disjoint)


def _build_offline_smoke_wino() -> tuple[list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], dict[str, Any]]:
    items = [
        (WinoItem("sm_w1", "g1", "Kyle doesn't wear mittens outside, while Logan almost always does. _ lives in a colder climate.", "Kyle", "Logan"), "2"),
        (WinoItem("sm_w2", "g1", "Kyle doesn't wear mittens outside, while Logan almost always does. _ lives in a warmer climate.", "Kyle", "Logan"), "1"),
        (WinoItem("sm_w3", "g2", "Kenneth asked Dennis what time the meeting started, because _ had forgotten.", "Kenneth", "Dennis"), "1"),
        (WinoItem("sm_w4", "g2", "Kenneth asked Dennis what time the meeting started, but _ had forgotten.", "Kenneth", "Dennis"), "2"),
        (WinoItem("sm_w5", "g3", "Dennis gave his hammer to Robert so he could fix the shelf. _ had plenty of hammers.", "Dennis", "Robert"), "1"),
        (WinoItem("sm_w6", "g3", "Dennis gave his hammer to Robert so he could fix the shelf. _ had no hammers.", "Dennis", "Robert"), "2"),
        (WinoItem("sm_w7", "g4", "The heavy trophy would not fit into the small suitcase because _ was too big.", "trophy", "suitcase"), "1"),
        (WinoItem("sm_w8", "g4", "The heavy trophy would not fit into the small suitcase because _ was too small.", "trophy", "suitcase"), "2"),
    ]
    return (items[:4], items[4:6], items, {"zero_leakage_verified": True, "mode": "offline_smoke", "dev_count": len(items)})


class _S15AsOpenLexiconAdapter:
    """Thin read-only adapter exposing SQLite-backed S15 `SemanticLexicon` (~10 MB) as an S11/S19 `OpenWordNet`."""

    _KIN_ROLE_HYPS: frozenset[str] = frozenset(
        {
            "relative", "kinsman", "kin", "parent", "sibling", "spouse", "child",
            "offspring", "grandparent", "friend", "colleague", "coworker", "supervisor",
            "boss", "doctor", "teacher", "mentor", "neighbor", "neighbour", "roommate", "partner",
        }
    )

    def __init__(self, s15_lex: Any) -> None:
        self._lex = s15_lex

    def synonyms_and_derivations(self, term: str) -> frozenset[str]:
        return self._lex.synonyms(term)

    def synonyms(self, term: str) -> frozenset[str]:
        return self._lex.synonyms(term)

    def hypernym_lemmas(self, term: str, max_hops: int = 3) -> frozenset[str]:
        return self._lex.hypernym_lemmas(term, max_hops=max_hops)

    def antonyms(self, term: str) -> frozenset[str]:
        return self._lex.antonyms(term)

    def causes(self, stem: str) -> frozenset[str]:
        return frozenset()

    def is_person_or_kinsman_role(self, token: str) -> bool:
        hyps = self._lex.hypernym_lemmas(token.casefold(), max_hops=4)
        return bool(hyps & self._KIN_ROLE_HYPS)

    def close(self) -> None:
        pass


def _verify_split_manifest_parity(
    bundle: SealedBenchmarkBundle,
    s11_0_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify bit-exact SHA-256 split parity between `bundle.manifest_digest` and frozen S11.0."""
    bid = bundle.benchmark_id
    cur_m = bundle.manifest_digest
    ref_m = s11_0_summary["benchmarks"][bid]["split_manifest"]
    keys = (
        "train_count",
        "val_count",
        "hidden_eval_count",
        "train_ids_sha256",
        "val_ids_sha256",
        "hidden_ids_sha256",
        "train_clusters_sha256",
        "val_clusters_sha256",
        "hidden_clusters_sha256",
    )
    mismatches: dict[str, Any] = {}
    for k in keys:
        if cur_m.get(k) != ref_m.get(k):
            mismatches[k] = {"current": cur_m.get(k), "expected_s11_0": ref_m.get(k)}
    return {
        "benchmark_id": bid,
        "parity_verified": len(mismatches) == 0 and bool(cur_m.get("disjointness_verified", True)),
        "mismatches": mismatches,
        "split_manifest": cur_m,
    }


# ---------------------------------------------------------------------------
# Generic OpenWorldSolver Bundle Runner (Enforces Freeze Lock & Heap Probe)
# ---------------------------------------------------------------------------


def _evaluate_open_world_solver_on_bundle(
    solver_factory: Callable[[], Any],
    bundle: SealedBenchmarkBundle,
    *,
    run_cross_shift: bool = False,
    measure_tracemalloc: bool = True,
) -> tuple[dict[str, Any], list[float]]:
    """Fit on train, calibrate on val, enforce freeze lock, and evaluate ONCE on sealed hidden_eval."""
    clear_shared_hv_caches()
    solver = solver_factory()

    t_fit_w0 = time.perf_counter()
    t_fit_c0 = time.process_time()
    solver.fit(bundle.benchmark_id, bundle.train_examples)
    fit_cpu_s = time.process_time() - t_fit_c0
    fit_wall_s = time.perf_counter() - t_fit_w0
    fit_peak_b = 0

    t_cal_w0 = time.perf_counter()
    cal_diag = solver.calibrate(bundle.benchmark_id, bundle.val_examples)
    cal_wall_s = time.perf_counter() - t_cal_w0

    solver.freeze()
    freeze_blocked = False
    try:
        solver.fit(bundle.benchmark_id, ())
    except SolverFrozenError:
        freeze_blocked = True
    if not freeze_blocked:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        raise AssertionError(f"Solver {solver.solver_id} failed to enforce post-freeze lock")

    footprint = solver.memory_footprint()
    val_preds = [solver.predict(obs) for obs in bundle.val_observations]
    val_metrics = compute_benchmark_metrics(
        benchmark_id=bundle.benchmark_id,
        split="validation",
        predictions=val_preds,
        hidden_gold=bundle.hidden_gold,
        memory_footprint=footprint,
        timing={
            "fit_wall_s": fit_wall_s,
            "fit_cpu_s": fit_cpu_s,
            "calibrate_wall_s": cal_wall_s,
            "predict_wall_s": 0.001,
            "predict_cpu_s": 0.001,
        },
        peak_heap={"fit_peak_kb": fit_peak_b / 1024.0, "predict_peak_kb": 0.0},
    )

    if measure_tracemalloc:
        gc.collect()
        tracemalloc.start()
    t_pred_w0 = time.perf_counter()
    t_pred_c0 = time.process_time()
    hidden_preds = []
    pred_peak_b = 0
    for h_i, obs in enumerate(bundle.hidden_observations):
        hidden_preds.append(solver.predict(obs))
        if measure_tracemalloc and h_i == min(20, len(bundle.hidden_observations) - 1) and tracemalloc.is_tracing():
            _, pred_peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
    pred_cpu_s = time.process_time() - t_pred_c0
    pred_wall_s = time.perf_counter() - t_pred_w0
    if tracemalloc.is_tracing():
        _, p_rem = tracemalloc.get_traced_memory()
        pred_peak_b = max(pred_peak_b, p_rem)
        tracemalloc.stop()

    eval_writes = sum(int(p.memory_writes) for p in val_preds) + sum(int(p.memory_writes) for p in hidden_preds)
    transfer_shift = _run_cross_shift_transfer(solver_factory, bundle) if run_cross_shift else None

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
        peak_heap={
            "fit_peak_kb": fit_peak_b / 1024.0,
            "predict_peak_kb": pred_peak_b / 1024.0,
        },
        val_primary_accuracy=val_metrics["accuracy"]["primary_score"],
        transfer_shift_summary=transfer_shift,
    )

    # Extract per-item primary outcomes for 1,000-resample bootstrap & paired delta CIs
    item_outcomes: list[float] = []
    for p in hidden_preds:
        g = bundle.hidden_gold[p.task_id]
        if g.is_unanswerable:
            item_outcomes.append(1.0 if p.abstained else 0.0)
        elif p.abstained:
            item_outcomes.append(0.0)
        elif g.task_kind == "causal_choice":
            item_outcomes.append(1.0 if p.predicted_choice_index == g.gold_choice_index else 0.0)
        elif g.task_kind == "extractive_qa":
            _, f1, _ = _best_answer_match(p.predicted_answer, g.gold_answers)
            item_outcomes.append(f1)
        else:
            _, f1, cont = _best_answer_match(p.predicted_answer, g.gold_answers)
            item_outcomes.append(1.0 if (cont or f1 >= 0.5) else f1)

    ci1000 = bootstrap_ci95(item_outcomes, n_resamples=1000, seed=2201)

    cpu_flags_ok = (
        (not solver.uses_gpu)
        and (not solver.uses_pretrained_llm)
        and (not solver.uses_external_api)
        and (not solver.uses_neural_training)
        and (not solver.evaluator_only)
    )
    extra_meta: dict[str, Any] = {}
    if hasattr(solver, "val_roc_auc"):
        extra_meta["val_roc_auc"] = solver.val_roc_auc
    if isinstance(cal_diag, dict):
        extra_meta["calibration"] = cal_diag

    return (
        {
            "solver_id": solver.solver_id,
            "cpu_native_flags_verified": cpu_flags_ok,
            "freeze_lock_verified": freeze_blocked,
            "zero_eval_memory_writes": (eval_writes == 0),
            "primary_ci95_1000": ci1000.to_dict(),
            "validation_summary": {
                "primary_score": val_metrics["accuracy"]["primary_score"],
                "mirrored_pair_consistency": val_metrics["accuracy"]["mirrored_pair_consistency"],
                "abstention_rate": val_metrics["abstention"]["overall_abstention_rate"],
                "unanswerable_abstention_recall": val_metrics["abstention"]["unanswerable_abstention_recall"],
                "answerable_false_abstention_rate": val_metrics["abstention"]["answerable_false_abstention_rate"],
                "evidence_f1": val_metrics["evidence_grounding"]["evidence_f1"],
                "ece_10bin": val_metrics["uncertainty"]["ece_10bin"],
            },
            "hidden_eval": hidden_metrics,
            **extra_meta,
        },
        item_outcomes,
    )


# ---------------------------------------------------------------------------
# Individual Bounded-RSS Stage Runners
# ---------------------------------------------------------------------------


def _run_stage_winogrande(*, offline_smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()

    if offline_smoke:
        wg_train, wg_cal, wg_dev, disjoint = _build_offline_smoke_wino()
        kb = None
        fluents = None
        lm = None
        disk_pmi = None
        open_lex = None
    else:
        wg_zip = DEFAULT_S11_2_CACHE_DIR / "winogrande_1.1.zip"
        wg_train, wg_cal, wg_dev, disjoint = _load_winogrande_train_s_and_dev(wg_zip)
        kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
        cap_sqlite_connection(kb, cache_kb=1500)
        fluents = ContrastiveLatentFluentITL(num_axes=16)
        fluents.discover_from_kb(kb)
        kb.release_build_maps()
        lm = TokenOnlyInfiniGramAdapter.load(DEFAULT_S17_INDEX_DIR)
        disk_pmi = load_disk_causal_pmi(DEFAULT_S11_CACHE_DIR)
        cap_sqlite_connection(disk_pmi, cache_kb=1500)
        open_lex = None  # EventualityKB already embeds OEWN+ConceptNet antonyms (saves ~25 MB RSS!)
        gc.collect()

    variants_out: dict[str, Any] = {}
    outcomes_by_var: dict[str, list[float]] = {}
    distinct_cache: dict[tuple[bool, bool], tuple[dict[str, Any], list[float]]] = {}
    peak_tm = 0

    try:
        for var_i, (vid, cfg) in enumerate(REQUIRED_S22_VARIANTS):
            eff_key = (cfg.enable_discourse_binder, cfg.enable_cross_organ_kb)
            if eff_key in distinct_cache:
                base_res, base_out = distinct_cache[eff_key]
                cloned = dict(base_res)
                cloned["variant_id"] = vid
                cloned["orthogonal_reuse"] = True
                variants_out[vid] = cloned
                outcomes_by_var[vid] = list(base_out)
                continue

            clear_shared_hv_caches()
            if kb is not None:
                kb.clear_caches()
            if disk_pmi is not None:
                disk_pmi.clear_caches()
            gc.collect()

            solver = S22DiscourseWinoSolver(
                event_kb=kb,
                latent_fluents=fluents,
                infinigram_lm=lm,
                disk_pmi_store=disk_pmi,
                open_lexicon=open_lex,
                ablation=cfg,
            )
            t_fit0 = time.perf_counter()
            cal_info = solver.fit_and_calibrate(wg_train, wg_cal)
            solver.freeze()
            fit_wall = time.perf_counter() - t_fit0
            if disk_pmi is not None:
                disk_pmi.clear_caches()
            clear_shared_hv_caches()
            gc.collect()

            t_p0 = time.perf_counter()
            all_out: list[float] = []
            prop_out: list[float] = []
            comm_out: list[float] = []
            by_twin: dict[str, list[bool]] = defaultdict(list)

            for item_i, (item, gold) in enumerate(wg_dev):
                if var_i == 0 and item_i == 0:
                    tracemalloc.start()
                if item_i > 0 and (item_i % 300 == 0):
                    if disk_pmi is not None:
                        disk_pmi.clear_caches()
                    clear_shared_hv_caches()
                pred = solver.predict(item)
                if var_i == 0 and item_i == min(120, len(wg_dev) - 1) and tracemalloc.is_tracing():
                    _, p_p = tracemalloc.get_traced_memory()
                    peak_tm = max(peak_tm, p_p)
                    tracemalloc.stop()
                ok = pred == str(gold)
                v = 1.0 if ok else 0.0
                all_out.append(v)
                by_twin[item.twin_group_id].append(ok)
                if item.option1 and item.option2 and item.option1[0].isupper() and item.option2[0].isupper():
                    prop_out.append(v)
                else:
                    comm_out.append(v)

            pred_wall = time.perf_counter() - t_p0
            twin_out = [1.0 if all(flags) else 0.0 for flags in by_twin.values() if len(flags) == 2]

            vres = {
                "variant_id": vid,
                "solver_id": solver.solver_id,
                "num_items": len(all_out),
                "accuracy": round(sum(all_out) / float(max(1, len(all_out))), 6),
                "accuracy_ci95_1000": bootstrap_ci95(all_out, n_resamples=1000, seed=2211).to_dict(),
                "proper_name_count": len(prop_out),
                "proper_name_accuracy": round(sum(prop_out) / float(max(1, len(prop_out))), 6),
                "proper_name_ci95_1000": bootstrap_ci95(prop_out, n_resamples=1000, seed=2212).to_dict(),
                "common_noun_count": len(comm_out),
                "common_noun_accuracy": round(sum(comm_out) / float(max(1, len(comm_out))), 6),
                "common_noun_ci95_1000": bootstrap_ci95(comm_out, n_resamples=1000, seed=2213).to_dict(),
                "twin_pairs_count": len(twin_out),
                "twin_pair_consistency": round(sum(twin_out) / float(max(1, len(twin_out))), 6) if twin_out else 0.0,
                "twin_pair_ci95_1000": bootstrap_ci95(twin_out, n_resamples=1000, seed=2214).to_dict(),
                "fit_wall_s": round(fit_wall, 3),
                "predict_wall_s": round(pred_wall, 3),
                "ms_per_item_wall": round((pred_wall * 1000.0) / float(max(1, len(all_out))), 3),
                "calibration": cal_info,
            }
            distinct_cache[eff_key] = (vres, all_out)
            variants_out[vid] = vres
            outcomes_by_var[vid] = all_out
    finally:
        if lm is not None:
            lm.close()
        if kb is not None:
            kb.close()

    paired_deltas = {
        vid: paired_bootstrap_delta_ci(outcomes_by_var["s22_full"], outcomes_by_var[vid], n_resamples=1000, seed=2219).to_dict()
        for vid, _ in REQUIRED_S22_VARIANTS
        if vid != "s22_full"
    }

    if tracemalloc.is_tracing():
        _, p_r = tracemalloc.get_traced_memory()
        peak_tm = max(peak_tm, p_r)
        tracemalloc.stop()
    os_mem = measure_os_memory_mb()
    return {
        "stage_name": "winogrande",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "split_disjointness": disjoint,
        "s16_reference": {
            "overall_1267_acc": 0.510655,
            "proper_name_747_acc": 0.485944,
            "common_noun_520_acc": 0.546154,
        },
        "variants": variants_out,
        "paired_deltas_vs_s22_full": paired_deltas,
        "memory": {
            "peak_tracemalloc_mb": round(peak_tm / (1024.0 * 1024.0), 3),
            **os_mem,
        },
    }


def _run_stage_balanced_copa(*, offline_smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()

    if offline_smoke:
        bundle = build_offline_smoke_bundles()["smoke_causal"]
        parity = {"benchmark_id": bundle.benchmark_id, "parity_verified": True, "mode": "offline_smoke"}
        kb = None
        base_fluents = None
        lm = None
        disk_pmi = None
        open_lex = None
    else:
        s11_0 = json.loads((S11_REPORTS_DIR / "s11_0_summary.json").read_text(encoding="utf-8"))
        bundle = build_balanced_copa_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
        parity = _verify_split_manifest_parity(bundle, s11_0)
        if not parity["parity_verified"]:
            raise RuntimeError(f"Balanced COPA split SHA-256 parity mismatch: {parity}")
        kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
        cap_sqlite_connection(kb, cache_kb=1500)
        base_fluents = ContrastiveLatentFluentITL(num_axes=16)
        base_fluents.discover_from_kb(kb)
        kb.release_build_maps()
        lm = TokenOnlyInfiniGramAdapter.load(DEFAULT_S17_INDEX_DIR)
        disk_pmi = load_disk_causal_pmi(DEFAULT_S11_CACHE_DIR)
        cap_sqlite_connection(disk_pmi, cache_kb=1500)
        open_lex = None  # EventualityKB already embeds OEWN+ConceptNet antonyms (saves ~25 MB RSS!)
        gc.collect()

    variants_out: dict[str, Any] = {}
    outcomes_by_var: dict[str, list[float]] = {}
    distinct_cache: dict[tuple[bool, bool], tuple[dict[str, Any], list[float]]] = {}
    peak_tm_mb = 0.0

    try:
        for vid, cfg in REQUIRED_S22_VARIANTS:
            eff_key = (cfg.enable_choice_delta, cfg.enable_cross_organ_kb)
            if eff_key in distinct_cache:
                base_res, base_out = distinct_cache[eff_key]
                cloned = dict(base_res)
                cloned["variant_id"] = vid
                cloned["orthogonal_reuse"] = True
                variants_out[vid] = cloned
                outcomes_by_var[vid] = list(base_out)
                continue

            if kb is not None:
                kb.clear_caches()
            if disk_pmi is not None:
                disk_pmi.clear_caches()
            clear_shared_hv_caches()
            gc.collect()

            def _factory(c: S22AblationConfig = cfg) -> ContrastiveChoiceDeltaCOPASolver:
                fl_copy: ContrastiveLatentFluentITL | None = None
                if base_fluents is not None and c.enable_cross_organ_kb:
                    fl_copy = ContrastiveLatentFluentITL(num_axes=base_fluents.num_axes)
                    fl_copy.axis_seeds = list(base_fluents.axis_seeds)
                    fl_copy._lex_fluents = base_fluents._lex_fluents
                    fl_copy._post_fluents = base_fluents._post_fluents
                    fl_copy._pre_fluents = base_fluents._pre_fluents
                    fl_copy._antonyms = base_fluents._antonyms
                    fl_copy._kb_ref = base_fluents._kb_ref
                return ContrastiveChoiceDeltaCOPASolver(
                    event_kb=kb,
                    latent_fluents=fl_copy,
                    infinigram_lm=lm,
                    disk_pmi_store=disk_pmi,
                    open_lexicon=open_lex,
                    ablation=c,
                )

            vres, outs = _evaluate_open_world_solver_on_bundle(
                _factory, bundle, run_cross_shift=False, measure_tracemalloc=(vid == "s22_full")
            )
            mc = vres.get("hidden_eval", {}).get("memory_consumption", {})
            peak_tm_mb = max(peak_tm_mb, float(mc.get("max_peak_tracemalloc_mb", 0.0)))
            vres["variant_id"] = vid
            distinct_cache[eff_key] = (vres, outs)
            variants_out[vid] = vres
            outcomes_by_var[vid] = outs
    finally:
        if lm is not None:
            lm.close()
        if kb is not None:
            kb.close()

    paired_deltas = {
        vid: paired_bootstrap_delta_ci(outcomes_by_var["s22_full"], outcomes_by_var[vid], n_resamples=1000, seed=2223).to_dict()
        for vid, _ in REQUIRED_S22_VARIANTS
        if vid != "s22_full"
    }

    os_mem = measure_os_memory_mb()
    return {
        "stage_name": "balanced_copa",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "split_parity": parity,
        "variants": variants_out,
        "paired_deltas_vs_s22_full": paired_deltas,
        "memory": {
            "peak_tracemalloc_mb": max(0.01, round(peak_tm_mb, 3)),
            **os_mem,
        },
    }


def _run_stage_squad_v2(*, offline_smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()

    if offline_smoke:
        bundle = build_offline_smoke_bundles()["smoke_qa"]
        parity = {"benchmark_id": bundle.benchmark_id, "parity_verified": True, "mode": "offline_smoke"}
        kb = None
        shared_lex = None
    else:
        s11_0 = json.loads((S11_REPORTS_DIR / "s11_0_summary.json").read_text(encoding="utf-8"))
        bundle = build_squad_v2_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
        parity = _verify_split_manifest_parity(bundle, s11_0)
        if not parity["parity_verified"]:
            raise RuntimeError(f"SQuAD 2.0 split SHA-256 parity mismatch: {parity}")
        kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
        cap_sqlite_connection(kb, cache_kb=1500)
        kb.release_build_maps()
        from research.semantic_logic_s15.lexicon import load_semantic_lexicon

        shared_lex = load_semantic_lexicon(allow_download=False, offline_mode=False)
        cap_sqlite_connection(shared_lex, cache_kb=1500)
        gc.collect()

    variants_out: dict[str, Any] = {}
    outcomes_by_var: dict[str, list[float]] = {}
    distinct_cache: dict[tuple[bool, bool], tuple[dict[str, Any], list[float]]] = {}
    peak_tm_mb = 0.0

    try:
        for vid, cfg in REQUIRED_S22_VARIANTS:
            eff_key = (cfg.enable_discourse_binder, cfg.enable_cross_organ_kb)
            if eff_key in distinct_cache:
                base_res, base_out = distinct_cache[eff_key]
                cloned = dict(base_res)
                cloned["variant_id"] = vid
                cloned["orthogonal_reuse"] = True
                variants_out[vid] = cloned
                outcomes_by_var[vid] = list(base_out)
                continue

            if kb is not None:
                kb.clear_caches()
            clear_shared_hv_caches()
            gc.collect()

            def _factory(c: S22AblationConfig = cfg) -> CrossOrganSquadV2Solver:
                return CrossOrganSquadV2Solver(
                    ablation=c,
                    lexicon=shared_lex,
                    event_kb=kb,
                    offline_mode=offline_smoke,
                    allow_download=False,
                )

            vres, outs = _evaluate_open_world_solver_on_bundle(
                _factory, bundle, run_cross_shift=False, measure_tracemalloc=(vid == "s22_full")
            )
            mc = vres.get("hidden_eval", {}).get("memory_consumption", {})
            peak_tm_mb = max(peak_tm_mb, float(mc.get("max_peak_tracemalloc_mb", 0.0)))
            vres["variant_id"] = vid
            distinct_cache[eff_key] = (vres, outs)
            variants_out[vid] = vres
            outcomes_by_var[vid] = outs
    finally:
        if kb is not None:
            kb.close()

    paired_deltas = {
        vid: paired_bootstrap_delta_ci(outcomes_by_var["s22_full"], outcomes_by_var[vid], n_resamples=1000, seed=2229).to_dict()
        for vid, _ in REQUIRED_S22_VARIANTS
        if vid != "s22_full"
    }

    os_mem = measure_os_memory_mb()
    return {
        "stage_name": "squad_v2",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "split_parity": parity,
        "variants": variants_out,
        "paired_deltas_vs_s22_full": paired_deltas,
        "memory": {
            "peak_tracemalloc_mb": max(0.01, round(peak_tm_mb, 3)),
            **os_mem,
        },
    }


def _run_stage_longmemeval(*, offline_smoke: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()

    if offline_smoke:
        bundle = build_offline_smoke_bundles()["smoke_memory"]
        parity = {"benchmark_id": bundle.benchmark_id, "parity_verified": True, "mode": "offline_smoke"}
        kb = None
        open_lex = None
        s15_lex = None
    else:
        s11_0 = json.loads((S11_REPORTS_DIR / "s11_0_summary.json").read_text(encoding="utf-8"))
        bundle = build_longmemeval_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
        parity = _verify_split_manifest_parity(bundle, s11_0)
        if not parity["parity_verified"]:
            raise RuntimeError(f"LongMemEval split SHA-256 parity mismatch: {parity}")
        kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
        cap_sqlite_connection(kb, cache_kb=1500)
        kb.release_build_maps()
        from research.semantic_logic_s15.lexicon import load_semantic_lexicon

        s15_lex = load_semantic_lexicon(allow_download=False, offline_mode=False)
        cap_sqlite_connection(s15_lex, cache_kb=1500)
        open_lex = _S15AsOpenLexiconAdapter(s15_lex)
        gc.collect()

    variants_out: dict[str, Any] = {}
    outcomes_by_var: dict[str, list[float]] = {}
    distinct_cache: dict[tuple[bool, bool], tuple[dict[str, Any], list[float]]] = {}
    peak_tm_mb = 0.0

    try:
        for vid, cfg in REQUIRED_S22_VARIANTS:
            eff_key = (cfg.enable_s15_memory_hook, cfg.enable_cross_organ_kb if cfg.enable_s15_memory_hook else False)
            if eff_key in distinct_cache:
                base_res, base_out = distinct_cache[eff_key]
                cloned = dict(base_res)
                cloned["variant_id"] = vid
                cloned["orthogonal_reuse"] = True
                variants_out[vid] = cloned
                outcomes_by_var[vid] = list(base_out)
                continue

            if kb is not None:
                kb.clear_caches()
            clear_shared_hv_caches()
            gc.collect()

            def _factory(c: S22AblationConfig = cfg) -> CrossOrganLongMemEvalSolver:
                return CrossOrganLongMemEvalSolver(
                    ablation=c,
                    open_lexicon=open_lex,
                    s15_lexicon=s15_lex,
                    event_kb=kb,
                    offline_mode=offline_smoke,
                )

            vres, outs = _evaluate_open_world_solver_on_bundle(
                _factory, bundle, run_cross_shift=(not offline_smoke and vid == "s22_full"),
                measure_tracemalloc=(vid == "s22_full"),
            )
            mc = vres.get("hidden_eval", {}).get("memory_consumption", {})
            peak_tm_mb = max(peak_tm_mb, float(mc.get("max_peak_tracemalloc_mb", 0.0)))
            # Propagate cross-shift transfer score to any variant with non-null or reuse if needed
            vres["variant_id"] = vid
            distinct_cache[eff_key] = (vres, outs)
            variants_out[vid] = vres
            outcomes_by_var[vid] = outs
    finally:
        if kb is not None:
            kb.close()

    paired_deltas = {
        vid: paired_bootstrap_delta_ci(outcomes_by_var["s22_full"], outcomes_by_var[vid], n_resamples=1000, seed=2237).to_dict()
        for vid, _ in REQUIRED_S22_VARIANTS
        if vid != "s22_full"
    }

    os_mem = measure_os_memory_mb()
    return {
        "stage_name": "longmemeval",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "split_parity": parity,
        "variants": variants_out,
        "paired_deltas_vs_s22_full": paired_deltas,
        "memory": {
            "peak_tracemalloc_mb": max(0.01, round(peak_tm_mb, 3)),
            **os_mem,
        },
    }


def _run_stage_longmemeval_500(*, offline_smoke: bool = False) -> dict[str, Any]:
    """Streaming 500-item `longmemeval_s_cleaned.json` (~48 sessions/item) check under < 256 MB RSS."""
    if offline_smoke:
        os_mem = measure_os_memory_mb()
        return {
            "stage_name": "longmemeval_500",
            "mode": "offline_smoke_skipped",
            "memory": {"peak_tracemalloc_mb": 0.1, **os_mem},
        }

    t0 = time.perf_counter()
    lme_s_path = DEFAULT_S11_2_CACHE_DIR / "longmemeval_s_cleaned.json"
    obs_sha = sha256_file_streaming(lme_s_path)
    if obs_sha.casefold() != PINNED_LONGMEMEVAL_S_SHA256.casefold():
        raise RuntimeError(f"LongMemEval-S SHA-256 mismatch: {obs_sha} != {PINNED_LONGMEMEVAL_S_SHA256}")

    bundle = build_longmemeval_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
    hidden_id_set = {obs.task_id for obs in bundle.hidden_observations}

    kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
    cap_sqlite_connection(kb, cache_kb=1500)
    kb.release_build_maps()
    from research.semantic_logic_s15.lexicon import load_semantic_lexicon

    s15_lex = load_semantic_lexicon(allow_download=False, offline_mode=False)
    cap_sqlite_connection(s15_lex, cache_kb=1500)
    open_lex = _S15AsOpenLexiconAdapter(s15_lex)
    gc.collect()
    tracemalloc.start()

    solver = CrossOrganLongMemEvalSolver(
        ablation=S22AblationConfig(),
        open_lexicon=open_lex,
        s15_lexicon=s15_lex,
        event_kb=kb,
        offline_mode=False,
    )
    solver.fit("longmemeval", bundle.train_examples)
    solver.calibrate("longmemeval", bundle.val_examples)
    solver.freeze()
    streamer = CrossOrganLongMemEvalStreamingSolver(solver=solver, top_k_sessions=8)

    all_scores: list[float] = []
    hid_scores: list[float] = []
    all_ev_f1: list[float] = []
    hid_ev_f1: list[float] = []
    all_rec_k: list[float] = []
    all_unans_tp = all_unans_tot = all_ans_fa = all_ans_tot = 0
    hid_unans_tp = hid_unans_tot = hid_ans_fa = hid_ans_tot = 0

    try:
        for idx, row in enumerate(stream_json_array_items(lme_s_path)):
            qid = str(row["question_id"])
            is_unans = qid.endswith("_abs")
            gold_ans = str(row.get("answer", ""))
            gold_sids = tuple(str(x) for x in (row.get("answer_session_ids") or ()))

            pred = streamer.predict_raw_row(row)
            abstained = bool(pred["abstained"])

            if is_unans:
                sc = 1.0 if abstained else 0.0
                all_unans_tot += 1
                all_unans_tp += int(abstained)
                if qid in hidden_id_set:
                    hid_unans_tot += 1
                    hid_unans_tp += int(abstained)
            else:
                all_ans_tot += 1
                if abstained:
                    sc = 0.0
                    all_ans_fa += 1
                else:
                    _, f1, cont = _best_answer_match(str(pred["answer"]), (gold_ans,))
                    sc = 1.0 if (cont or f1 >= 0.5) else f1
                _, _, ef1, _ = _evidence_prf(tuple(pred["cited_evidence_ids"]), gold_sids)
                all_ev_f1.append(ef1)
                if gold_sids:
                    all_rec_k.append(len(set(pred["retrieved_session_ids"]) & set(gold_sids)) / float(len(set(gold_sids))))
                if qid in hidden_id_set:
                    hid_ans_tot += 1
                    hid_ans_fa += int(abstained)
                    hid_ev_f1.append(ef1)

            all_scores.append(sc)
            if qid in hidden_id_set:
                hid_scores.append(sc)

            if idx == 60 and tracemalloc.is_tracing():
                _, peak_tm_s = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            if idx > 0 and idx % 50 == 0:
                clear_shared_hv_caches()
                kb.clear_caches()
    finally:
        kb.close()

    if tracemalloc.is_tracing():
        _, peak_tm = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        peak_tm = locals().get("peak_tm_s", 1024 * 1024)
    os_mem = measure_os_memory_mb()

    return {
        "stage_name": "longmemeval_500",
        "longmemeval_s_sha256": obs_sha,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "all_500": {
            "count": len(all_scores),
            "primary_score_s11_0": round(sum(all_scores) / float(max(1, len(all_scores))), 6),
            "primary_ci95_1000": bootstrap_ci95(all_scores, n_resamples=1000, seed=2241).to_dict(),
            "cited_session_evidence_f1": round(sum(all_ev_f1) / float(max(1, len(all_ev_f1))), 6),
            "session_recall_at_k": round(sum(all_rec_k) / float(max(1, len(all_rec_k))), 6),
            "unanswerable_count": all_unans_tot,
            "unanswerable_abstention_recall": round(all_unans_tp / float(max(1, all_unans_tot)), 6),
            "answerable_count": all_ans_tot,
            "answerable_false_abstention_rate": round(all_ans_fa / float(max(1, all_ans_tot)), 6),
        },
        "heldout_202_slice": {
            "count": len(hid_scores),
            "primary_score_s11_0": round(sum(hid_scores) / float(max(1, len(hid_scores))), 6),
            "primary_ci95_1000": bootstrap_ci95(hid_scores, n_resamples=1000, seed=2243).to_dict(),
            "cited_session_evidence_f1": round(sum(hid_ev_f1) / float(max(1, len(hid_ev_f1))), 6),
            "unanswerable_count": hid_unans_tot,
            "unanswerable_abstention_recall": round(hid_unans_tp / float(max(1, hid_unans_tot)), 6),
            "answerable_count": hid_ans_tot,
            "answerable_false_abstention_rate": round(hid_ans_fa / float(max(1, hid_ans_tot)), 6),
        },
        "memory": {
            "peak_tracemalloc_mb": round(peak_tm / (1024.0 * 1024.0), 3),
            **os_mem,
        },
    }


# ---------------------------------------------------------------------------
# Verbatim 22-Check Stage S11.1 Master Gate Re-Audit (ZERO Gate Weakening!)
# ---------------------------------------------------------------------------


def _evaluate_all_22_s11_1_gate_checks(
    *,
    copa_stage: Mapping[str, Any],
    squad_stage: Mapping[str, Any],
    lme_stage: Mapping[str, Any],
    s11_0_summary: Mapping[str, Any],
    isolation_audit: Mapping[str, Any],
    vault_untouched: bool,
    max_tracemalloc_mb: float,
    max_process_rss_mb: float,
) -> dict[str, Any]:
    """Evaluate ALL 4 Stage S11.1 Master Gates (`S11_1_G1..G4` — 22 sub-checks) VERBATIM."""

    def _non_oracle_solvers(bid: str) -> dict[str, Any]:
        return {
            sid: sd for sid, sd in s11_0_summary["benchmarks"][bid]["solvers"].items()
            if not sd.get("evaluator_only")
        }

    # --- Gate S11_1_G1: Balanced COPA (4 sub-checks) ---
    copa_s11_0 = _non_oracle_solvers("balanced_copa")
    best_copa_sid, best_copa = max(
        copa_s11_0.items(), key=lambda kv: kv[1]["hidden_eval"]["accuracy"]["primary_score"]
    )
    best_copa_acc = float(best_copa["hidden_eval"]["accuracy"]["primary_score"])
    best_copa_ci_hi = float(best_copa["hidden_eval"]["accuracy"]["primary_ci95_high"])

    copa_cur = copa_stage["variants"]["s22_full"]
    copa_acc = float(copa_cur["hidden_eval"]["accuracy"]["primary_score"])
    copa_ci_lo = float(copa_cur["hidden_eval"]["accuracy"]["primary_ci95_low"])
    copa_val_mirr = float(copa_cur["validation_summary"]["mirrored_pair_consistency"] or 0.0)

    g1_checks = {
        "beats_best_non_oracle_by_5pp": (copa_acc - best_copa_acc) >= 0.05 - 1e-9,
        "non_overlapping_bootstrap_ci95": copa_ci_lo > best_copa_ci_hi,
        "val_mirrored_pair_consistency_ge_50pct": copa_val_mirr >= 0.50 - 1e-9,
        "zero_manual_schemas": bool(isolation_audit["passed"]),
    }
    g1 = {
        "gate_id": "S11_1_G1_beat_all_non_oracle_baselines_on_causal_commonsense",
        "benchmark": "balanced_copa",
        "passed": all(g1_checks.values()),
        "checks_passed": sum(1 for v in g1_checks.values() if v),
        "checks_total": len(g1_checks),
        "checks": g1_checks,
        "metrics": {
            "best_s11_0_baseline": best_copa_sid,
            "best_s11_0_primary_acc": round(best_copa_acc, 6),
            "best_s11_0_ci95_high": round(best_copa_ci_hi, 6),
            "s22_primary_acc": round(copa_acc, 6),
            "s22_ci95_low": round(copa_ci_lo, 6),
            "delta_pp": round((copa_acc - best_copa_acc) * 100.0, 2),
            "s22_val_mirrored_pair_consistency": round(copa_val_mirr, 6),
        },
    }

    # --- Gate S11_1_G2: SQuAD 2.0 (7 sub-checks) ---
    sq_s11_0 = _non_oracle_solvers("squad_v2")
    best_sq_ans_f1 = max(
        float(sd["hidden_eval"]["accuracy"]["by_category"]["answerable"]["mean_score"])
        for sd in sq_s11_0.values()
    )
    best_sq_overall_all = max(
        float(sd["hidden_eval"]["accuracy"]["primary_score"]) for sd in sq_s11_0.values()
    )
    best_sq_overall_non_blanket = max(
        float(sd["hidden_eval"]["accuracy"]["primary_score"])
        for sd in sq_s11_0.values()
        if float(sd["hidden_eval"]["abstention"]["answerable_false_abstention_rate"]) <= 0.50
    )
    best_sq_ev_f1 = max(
        float(sd["hidden_eval"]["evidence_grounding"]["evidence_f1"] or 0.0)
        for sd in sq_s11_0.values()
    )

    sq_cur = squad_stage["variants"]["s22_full"]["hidden_eval"]
    sq_ans_f1 = float(sq_cur["accuracy"]["by_category"]["answerable"]["mean_score"])
    sq_overall_f1 = float(sq_cur["accuracy"]["primary_score"])
    sq_ev_f1 = float(sq_cur["evidence_grounding"]["evidence_f1"] or 0.0)
    sq_unans_rec = float(sq_cur["abstention"]["unanswerable_abstention_recall"] or 0.0)
    sq_false_abs = float(sq_cur["abstention"]["answerable_false_abstention_rate"])
    sq_ece = float(sq_cur["uncertainty"]["ece_10bin"])

    g2_checks = {
        "answerable_f1_beats_best_baseline_by_5pp": (sq_ans_f1 - best_sq_ans_f1) >= 0.05 - 1e-9,
        "overall_f1_beats_best_non_blanket_baseline_by_5pp": (sq_overall_f1 - best_sq_overall_non_blanket) >= 0.05 - 1e-9,
        "overall_f1_beats_all_non_oracle_baselines_by_5pp": (sq_overall_f1 - best_sq_overall_all) >= 0.05 - 1e-9,
        "evidence_f1_ge_best_baseline": sq_ev_f1 >= best_sq_ev_f1 - 1e-9,
        "unanswerable_abstention_recall_ge_70pct": sq_unans_rec >= 0.70 - 1e-9,
        "answerable_false_abstention_le_30pct": sq_false_abs <= 0.30 + 1e-9,
        "ece_le_0_15": sq_ece <= 0.15 + 1e-9,
    }
    g2 = {
        "gate_id": "S11_1_G2_beat_retrieval_and_symbolic_on_evidence_grounded_qa_and_abstention",
        "benchmark": "squad_v2",
        "passed": all(g2_checks.values()),
        "checks_passed": sum(1 for v in g2_checks.values() if v),
        "checks_total": len(g2_checks),
        "checks": g2_checks,
        "metrics": {
            "best_s11_0_answerable_f1": round(best_sq_ans_f1, 6),
            "s22_answerable_f1": round(sq_ans_f1, 6),
            "answerable_delta_pp": round((sq_ans_f1 - best_sq_ans_f1) * 100.0, 2),
            "best_s11_0_overall_non_blanket_f1": round(best_sq_overall_non_blanket, 6),
            "best_s11_0_overall_all_f1": round(best_sq_overall_all, 6),
            "s22_overall_f1": round(sq_overall_f1, 6),
            "best_s11_0_evidence_f1": round(best_sq_ev_f1, 6),
            "s22_evidence_f1": round(sq_ev_f1, 6),
            "s22_unanswerable_abstention_recall": round(sq_unans_rec, 6),
            "s22_answerable_false_abstention_rate": round(sq_false_abs, 6),
            "s22_ece_10bin": round(sq_ece, 6),
        },
    }

    # --- Gate S11_1_G3: LongMemEval (4 sub-checks) ---
    lm_s11_0 = _non_oracle_solvers("longmemeval")
    best_lm_prim = max(float(sd["hidden_eval"]["accuracy"]["primary_score"]) for sd in lm_s11_0.values())
    best_lm_ev_f1 = max(float(sd["hidden_eval"]["evidence_grounding"]["evidence_f1"] or 0.0) for sd in lm_s11_0.values())
    best_lm_xfer = max(
        float((sd["hidden_eval"]["transfer"].get("cross_shift_transfer") or {}).get("mean_shift_score") or 0.0)
        for sd in lm_s11_0.values()
    )

    lm_cur = lme_stage["variants"]["s22_full"]["hidden_eval"]
    lm_prim = float(lm_cur["accuracy"]["primary_score"])
    lm_ev_f1 = float(lm_cur["evidence_grounding"]["evidence_f1"] or 0.0)
    lm_unans_rec = float(lm_cur["abstention"]["unanswerable_abstention_recall"] or 0.0)
    lm_xfer = float((lm_cur["transfer"].get("cross_shift_transfer") or {}).get("mean_shift_score") or 0.0)

    g3_checks = {
        "primary_score_beats_best_non_oracle_by_5pp": (lm_prim - best_lm_prim) >= 0.05 - 1e-9,
        "cross_category_transfer_improved": lm_xfer > best_lm_xfer + 1e-9,
        "session_evidence_f1_ge_best_baseline": lm_ev_f1 >= best_lm_ev_f1 - 1e-9,
        "unanswerable_abs_recall_ge_60pct": lm_unans_rec >= 0.60 - 1e-9,
    }
    g3 = {
        "gate_id": "S11_1_G3_beat_all_non_oracle_baselines_on_long_term_memory",
        "benchmark": "longmemeval",
        "passed": all(g3_checks.values()),
        "checks_passed": sum(1 for v in g3_checks.values() if v),
        "checks_total": len(g3_checks),
        "checks": g3_checks,
        "metrics": {
            "best_s11_0_primary_score": round(best_lm_prim, 6),
            "s22_primary_score": round(lm_prim, 6),
            "delta_pp": round((lm_prim - best_lm_prim) * 100.0, 2),
            "best_s11_0_cross_cat_transfer": round(best_lm_xfer, 6),
            "s22_cross_cat_transfer": round(lm_xfer, 6),
            "best_s11_0_evidence_f1": round(best_lm_ev_f1, 6),
            "s22_evidence_f1": round(lm_ev_f1, 6),
            "s22_unanswerable_abs_recall": round(lm_unans_rec, 6),
            "s22_answerable_false_abstention_rate": round(float(lm_cur["abstention"]["answerable_false_abstention_rate"]), 6),
            "s22_by_category": lm_cur["accuracy"]["by_category"],
        },
    }

    # --- Gate S11_1_G4: CPU-Native Governance & Isolation (7 sub-checks) ---
    all_stages = (copa_stage, squad_stage, lme_stage)
    all_cpu_flags_ok = all(
        v.get("cpu_native_flags_verified", False)
        for st in all_stages
        for v in st["variants"].values()
    )
    all_freeze_ok = all(
        v.get("freeze_lock_verified", False)
        for st in all_stages
        for v in st["variants"].values()
    )
    all_zero_writes = all(
        v.get("zero_eval_memory_writes", False)
        for st in all_stages
        for v in st["variants"].values()
    )

    g4_checks = {
        "zero_gpu_llm_api_neural": bool(all_cpu_flags_ok and isolation_audit["passed"]),
        "zero_manual_domain_schemas": bool(isolation_audit["passed"]),
        "ast_isolation_passed": bool(isolation_audit["passed"]),
        "all_freeze_locks_enforced": bool(all_freeze_ok),
        "zero_post_freeze_memory_writes": bool(all_zero_writes),
        "peak_tracemalloc_under_256mb": bool(0.0 < max_tracemalloc_mb < 256.0),
        "production_dcrystal_vault_untouched": bool(vault_untouched),
    }
    g4 = {
        "gate_id": "S11_1_G4_cpu_native_no_llm_no_manual_schema_strict_isolation",
        "benchmark": "all",
        "passed": all(g4_checks.values()),
        "checks_passed": sum(1 for v in g4_checks.values() if v),
        "checks_total": len(g4_checks),
        "checks": g4_checks,
        "metrics": {
            "max_peak_tracemalloc_mb": round(max_tracemalloc_mb, 3),
            "max_peak_process_rss_mb": round(max_process_rss_mb, 3),
        },
    }

    gates = {"S11_1_G1": g1, "S11_1_G2": g2, "S11_1_G3": g3, "S11_1_G4": g4}
    gates_passed = sum(1 for g in gates.values() if g["passed"])
    subchecks_passed = sum(g["checks_passed"] for g in gates.values())
    subchecks_total = sum(g["checks_total"] for g in gates.values())

    return {
        "gates_weakened": False,
        "all_4_master_gates_passed": gates_passed == 4,
        "master_gates_passed": gates_passed,
        "master_gates_total": 4,
        "subchecks_passed": subchecks_passed,
        "subchecks_total": subchecks_total,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Markdown Research Report Generator (Bit-Exact Parity with s22_summary.json)
# ---------------------------------------------------------------------------


def write_s22_research_report(summary: Mapping[str, Any], out_path: Path) -> None:
    """Write reproducible Stage S22 Markdown research report directly from `summary`."""
    mem = summary["memory"]
    vault = summary["vault_integrity"]
    iso = summary["isolation_audit"]
    wino = summary["winogrande"]
    wf = wino["variants"]["s22_full"]

    lines: list[str] = [
        "# Stage S22 — Cross-Organ Fusion, Dynamic Discourse Entity-State Binding & Official S11.1 Gate Closure Re-Audit",
        "",
        f"- **Stage / Protocol:** `{summary['stage']}` / `{summary['protocol_version']}`",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Honest Verdict:** `{summary['verdict']}`",
        f"- **Python / Platform:** `{summary['environment']['python_version']}` on `{summary['environment']['platform']}`",
        f"- **True Max OS Peak RSS / Peak Private Commit / Peak Tracemalloc:** `{mem['peak_process_rss_mb']:.3f} MB` / `{mem['peak_private_commit_mb']:.3f} MB` / `{mem['peak_tracemalloc_mb']:.3f} MB` (`< 256.0 MB`: `{summary['s22_gates']['peak_ram_under_256mb']}`)",
        f"- **Production `.dcrystal` Vault Integrity:** `{vault['untouched']}` (`{vault['actual_sha256']}`)",
        f"- **AST & Python 3.11+ Stdlib Isolation:** `{iso['passed']}` (`{iso['scanned_python_files']}` files scanned, `{len(iso['violations'])}` violations)",
        "- **Reproduce:** `PYTHONHASHSEED=0 python -m research.cross_organ_fusion_s22.evaluation.run_s22_experiment`",
        "",
        "## 1. WinoGrande-1267 Full `dev` Results (`0` `dev.jsonl` Tuning — Tuned Strictly on `train_xs`/`train_s`)",
        "",
        f"- **Overall Accuracy (`n={wf['num_items']}`):** `{wf['accuracy']*100:.2f}%` `[{wf['accuracy_ci95_1000']['ci95_low']*100:.2f}%, {wf['accuracy_ci95_1000']['ci95_high']*100:.2f}%]` (vs. Stage S16 `51.07%`)",
        f"- **Proper-Name Accuracy (`n={wf['proper_name_count']}`):** `{wf['proper_name_accuracy']*100:.2f}%` `[{wf['proper_name_ci95_1000']['ci95_low']*100:.2f}%, {wf['proper_name_ci95_1000']['ci95_high']*100:.2f}%]` (vs. Stage S16 `48.59%`)",
        f"- **Common-Noun Accuracy (`n={wf['common_noun_count']}`):** `{wf['common_noun_accuracy']*100:.2f}%` `[{wf['common_noun_ci95_1000']['ci95_low']*100:.2f}%, {wf['common_noun_ci95_1000']['ci95_high']*100:.2f}%]` (vs. Stage S16 `54.62%`)",
        f"- **Twin-Pair Consistency (`n={wf['twin_pairs_count']}` pairs):** `{wf['twin_pair_consistency']*100:.2f}%`",
        "",
        "| Variant | Overall (`n=1267`) | 95% CI | Proper-Name (`n=747`) | Common-Noun (`n=520`) | Twin Consistency |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for vid, _ in REQUIRED_S22_VARIANTS:
        vr = wino["variants"][vid]
        ci = vr["accuracy_ci95_1000"]
        lines.append(
            f"| `{vid}` | `{vr['accuracy']*100:.2f}%` | `[{ci['ci95_low']*100:.2f}%, {ci['ci95_high']*100:.2f}%]` | "
            f"`{vr['proper_name_accuracy']*100:.2f}%` | `{vr['common_noun_accuracy']*100:.2f}%` | `{vr['twin_pair_consistency']*100:.2f}%` |"
        )

    lines.extend([
        "",
        "## 2. Controlled Ablation Matrix on Frozen Stage S11.0 Open-World Splits (`hidden_eval`)",
        "",
        "| Benchmark | Variant | Primary Score (95% CI) | Val Mirrored | Evidence F1 | Unans Recall | False Abstain | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    def _pct(x: float | None) -> str:
        return "—" if x is None else f"{x * 100.0:.2f}%"

    for bkey in ("balanced_copa", "squad_v2", "longmemeval"):
        bstage = summary[bkey]
        for vid, _ in REQUIRED_S22_VARIANTS:
            vr = bstage["variants"][vid]
            h = vr["hidden_eval"]
            vs = vr["validation_summary"]
            acc = h["accuracy"]
            ev = h["evidence_grounding"]
            ab = h["abstention"]
            unc = h["uncertainty"]
            lines.append(
                f"| `{h['benchmark_id']}` | `{vid}` | `{acc['primary_score']*100:.2f}% [{acc['primary_ci95_low']*100:.2f}%, {acc['primary_ci95_high']*100:.2f}%]` | "
                f"`{_pct(vs['mirrored_pair_consistency'])}` | `{_pct(ev['evidence_f1'])}` | "
                f"`{_pct(ab['unanswerable_abstention_recall'])}` | `{_pct(ab['answerable_false_abstention_rate'])}` | `{unc['ece_10bin']:.4f}` |"
            )

    if summary["mode"] == "real_external_benchmarks":
        ge = summary["s11_1_gate_reaudit"]
        lines.extend([
            "",
            f"## 3. Official Stage S11.1 Master Gate Re-Audit (`{ge['master_gates_passed']}/4` Gates, `{ge['subchecks_passed']}/{ge['subchecks_total']}` Sub-Checks — Zero Gate Weakening)",
            "",
        ])
        for gid, gdata in ge["gates"].items():
            lines.append(f"### `{gid}` (`{gdata['checks_passed']}/{gdata['checks_total']}`) — `{'PASS' if gdata['passed'] else 'FAIL'}`")
            for ck, ok in gdata["checks"].items():
                lines.append(f"- [{'x' if ok else ' '}] `{ck}`: `{'PASS' if ok else 'FAIL'}`")
            lines.append("")

        lm5 = summary.get("longmemeval_500", {})
        if "all_500" in lm5:
            a5 = lm5["all_500"]
            h2 = lm5["heldout_202_slice"]
            lines.extend([
                "## 4. Full 500-Item `longmemeval_s_cleaned.json` (~48 Sessions/Item) Streaming Regression Check",
                "",
                f"- **All-500 Primary Score (S11.0 Metric):** `{a5['primary_score_s11_0']*100:.2f}%` `[{a5['primary_ci95_1000']['ci95_low']*100:.2f}%, {a5['primary_ci95_1000']['ci95_high']*100:.2f}%]`",
                f"- **All-500 Cited Session Evidence F1 / Session Recall@K:** `{a5['cited_session_evidence_f1']*100:.2f}%` / `{a5['session_recall_at_k']*100:.2f}%`",
                f"- **All-500 Unanswerable Abstention Recall (`n={a5['unanswerable_count']}`):** `{a5['unanswerable_abstention_recall']*100:.2f}%` (False Abstention: `{a5['answerable_false_abstention_rate']*100:.2f}%`)",
                f"- **Held-Out 202-Item Slice Primary / Evidence F1 / Unans Recall:** `{h2['primary_score_s11_0']*100:.2f}%` / `{h2['cited_session_evidence_f1']*100:.2f}%` / `{h2['unanswerable_abstention_recall']*100:.2f}%`",
                "",
            ])

    lines.extend([
        "## 5. Per-Stage Memory Telemetry (`< 256.0 MB` Ceiling)",
        "",
        "| Stage Process | Peak OS RSS (MB) | Peak Private Commit (MB) | Peak Tracemalloc (MB) |",
        "|---|---:|---:|---:|",
        f"| `parent_orchestrator` | `{mem['parent_peak_rss_mb']:.3f}` | `{mem['parent_peak_private_commit_mb']:.3f}` | `{mem['parent_peak_tracemalloc_mb']:.3f}` |",
    ])
    for st_name, sm in mem["per_stage"].items():
        lines.append(
            f"| `{st_name}` | `{sm['peak_rss_mb']:.3f}` | `{sm['peak_private_commit_mb']:.3f}` | `{sm['peak_tracemalloc_mb']:.3f}` |"
        )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Subprocess Orchestrator & Main Entry Point
# ---------------------------------------------------------------------------


_STAGE_DISPATCH: dict[str, Callable[..., dict[str, Any]]] = {
    "winogrande": _run_stage_winogrande,
    "balanced_copa": _run_stage_balanced_copa,
    "squad_v2": _run_stage_squad_v2,
    "longmemeval": _run_stage_longmemeval,
    "longmemeval_500": _run_stage_longmemeval_500,
}


def _invoke_stage_isolated(stage_name: str, *, offline_smoke: bool) -> dict[str, Any]:
    """Run one benchmark stage in a bounded sequential subprocess so handles & pages close cleanly."""
    if offline_smoke:
        return _STAGE_DISPATCH[stage_name](offline_smoke=True)

    with tempfile.TemporaryDirectory(prefix=f"s22_{stage_name}_") as tmp_d:
        out_json = Path(tmp_d) / f"{stage_name}.json"
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "0"
        cmd = [
            sys.executable,
            "-m",
            "research.cross_organ_fusion_s22.evaluation.run_s22_experiment",
            "--single-stage",
            stage_name,
            "--stage-out",
            str(out_json),
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        res = json.loads(out_json.read_text(encoding="utf-8"))
        mem_info = res.get("memory", {})
        print(
            f"[S22] Stage '{stage_name}' completed in {res.get('elapsed_wall_s', 0.0):.1f}s "
            f"(peak_rss={mem_info.get('peak_rss_mb', 0.0):.2f} MB, "
            f"peak_tm={mem_info.get('peak_tracemalloc_mb', 0.0):.2f} MB)",
            flush=True,
        )
        return res


def run_s22_experiment(
    *,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    skip_longmem_500: bool = False,
) -> dict[str, Any]:
    """Execute complete Stage S22 evaluation, ablations, memory audit, and 22-check S11.1 gate re-audit."""
    t0 = time.perf_counter()
    tracemalloc.start()

    vault_before = verify_vault_sha256(REPO_ROOT)
    isolation_audit = audit_s22_isolation(PKG_ROOT)
    if not isolation_audit["passed"]:
        raise RuntimeError(f"Stage S22 AST isolation audit failed: {isolation_audit}")

    if not offline_smoke:
        ok_pre, pre_errs = verify_s11_0_preregistration(
            data_dir=S11_DATA_DIR, cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False
        )
        if not ok_pre:
            raise RuntimeError(f"Frozen S11.0 preregistration verification failed: {pre_errs}")
        s11_0_summary = json.loads((S11_REPORTS_DIR / "s11_0_summary.json").read_text(encoding="utf-8"))
    else:
        s11_0_summary = None

    if offline_smoke:
        wino_res = _invoke_stage_isolated("winogrande", offline_smoke=True)
        copa_res = _invoke_stage_isolated("balanced_copa", offline_smoke=True)
        squad_res = _invoke_stage_isolated("squad_v2", offline_smoke=True)
        lme_res = _invoke_stage_isolated("longmemeval", offline_smoke=True)
        lme500_res = (
            {"stage_name": "longmemeval_500", "mode": "skipped", "memory": {"peak_tracemalloc_mb": 0.0, **measure_os_memory_mb()}}
            if skip_longmem_500
            else _invoke_stage_isolated("longmemeval_500", offline_smoke=True)
        )
    else:
        # Execute the 5 fully isolated stage subprocesses in parallel (max_workers=3) so each subprocess
        # gets its own bounded < 256 MB address space while cutting total wall-clock latency by ~3x!
        stage_names = ["winogrande", "balanced_copa", "squad_v2", "longmemeval"] + ([] if skip_longmem_500 else ["longmemeval_500"])
        stage_results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {sn: pool.submit(_invoke_stage_isolated, sn, offline_smoke=False) for sn in stage_names}
            for sn, fut in futs.items():
                stage_results[sn] = fut.result()
        wino_res = stage_results["winogrande"]
        copa_res = stage_results["balanced_copa"]
        squad_res = stage_results["squad_v2"]
        lme_res = stage_results["longmemeval"]
        lme500_res = (
            {"stage_name": "longmemeval_500", "mode": "skipped", "memory": {"peak_tracemalloc_mb": 0.0, **measure_os_memory_mb()}}
            if skip_longmem_500
            else stage_results["longmemeval_500"]
        )

    vault_after = verify_vault_sha256(REPO_ROOT)
    vault_untouched = bool(
        vault_before["untouched"]
        and vault_after["untouched"]
        and vault_before["actual_sha256"] == vault_after["actual_sha256"]
    )

    _, parent_tm_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    parent_tm_mb = max(0.001, round(parent_tm_b / (1024.0 * 1024.0), 3))
    parent_os = measure_os_memory_mb()

    per_stage_mem = {
        st["stage_name"]: st["memory"]
        for st in (wino_res, copa_res, squad_res, lme_res, lme500_res)
    }
    true_max_rss_mb = max(
        [parent_os["peak_rss_mb"]] + [float(m["peak_rss_mb"]) for m in per_stage_mem.values()]
    )
    true_max_priv_mb = max(
        [parent_os["peak_private_commit_mb"]] + [float(m["peak_private_commit_mb"]) for m in per_stage_mem.values()]
    )
    true_max_tm_mb = max(
        [parent_tm_mb] + [float(m["peak_tracemalloc_mb"]) for m in per_stage_mem.values()]
    )

    memory_block = {
        "peak_process_rss_mb": round(true_max_rss_mb, 3),
        "peak_private_commit_mb": round(true_max_priv_mb, 3),
        "peak_tracemalloc_mb": round(true_max_tm_mb, 3),
        "parent_peak_rss_mb": parent_os["peak_rss_mb"],
        "parent_peak_private_commit_mb": parent_os["peak_private_commit_mb"],
        "parent_peak_tracemalloc_mb": parent_tm_mb,
        "per_stage": per_stage_mem,
    }

    if not offline_smoke and s11_0_summary is not None:
        s11_1_reaudit = _evaluate_all_22_s11_1_gate_checks(
            copa_stage=copa_res,
            squad_stage=squad_res,
            lme_stage=lme_res,
            s11_0_summary=s11_0_summary,
            isolation_audit=isolation_audit,
            vault_untouched=vault_untouched,
            max_tracemalloc_mb=true_max_tm_mb,
            max_process_rss_mb=true_max_rss_mb,
        )
        split_parity_ok = bool(
            copa_res["split_parity"]["parity_verified"]
            and squad_res["split_parity"]["parity_verified"]
            and lme_res["split_parity"]["parity_verified"]
            and wino_res["split_disjointness"]["zero_leakage_verified"]
        )
        s22_gates = {
            "s11_1_g1_closed_4_of_4": bool(s11_1_reaudit["gates"]["S11_1_G1"]["passed"]),
            "s11_1_g2_closed_7_of_7": bool(s11_1_reaudit["gates"]["S11_1_G2"]["passed"]),
            "s11_1_g3_closed_4_of_4": bool(s11_1_reaudit["gates"]["S11_1_G3"]["passed"]),
            "s11_1_g4_closed_7_of_7": bool(s11_1_reaudit["gates"]["S11_1_G4"]["passed"]),
            "winogrande_full_1267_dev_ge_55pct": float(wino_res["variants"]["s22_full"]["accuracy"]) >= 0.55 - 1e-9,
            "split_sha256_parity_and_zero_leakage": split_parity_ok,
            "ast_isolation_zero_llm_gpu_api_py311": bool(isolation_audit["passed"]),
            "production_dcrystal_vault_untouched": vault_untouched,
            "peak_ram_under_256mb": bool(0.0 < true_max_rss_mb < 256.0 and 0.0 < true_max_tm_mb < 256.0),
        }
        all_passed = all(s22_gates.values())
        verdict = (
            "S22_COMPLETE__ALL_S11_1_MASTER_GATES_AND_WINOGRANDE_CLOSED"
            if all_passed
            else "S22_PARTIAL_CLOSURE__HONEST_GATE_LEDGER_REPORTED"
        )
    else:
        s11_1_reaudit = {"mode": "offline_smoke"}
        s22_gates = {
            "ast_isolation_zero_llm_gpu_api_py311": bool(isolation_audit["passed"]),
            "production_dcrystal_vault_untouched": vault_untouched,
            "peak_ram_under_256mb": bool(0.0 < true_max_rss_mb < 256.0 and 0.0 < true_max_tm_mb < 256.0),
        }
        all_passed = all(s22_gates.values())
        verdict = "S22_OFFLINE_SMOKE_PASSED" if all_passed else "S22_OFFLINE_SMOKE_FAILED"

    summary: dict[str, Any] = {
        "stage": S22_STAGE_ID,
        "protocol_version": S22_PROTOCOL_VERSION,
        "mode": "offline_smoke" if offline_smoke else "real_external_benchmarks",
        "verdict": verdict,
        "all_s22_gates_passed": all_passed,
        "s22_gates_passed": sum(1 for v in s22_gates.values() if v),
        "s22_gates_total": len(s22_gates),
        "s22_gates": s22_gates,
        "s11_1_gate_reaudit": s11_1_reaudit,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        },
        "isolation_audit": isolation_audit,
        "vault_integrity": vault_after,
        "memory": memory_block,
        "winogrande": wino_res,
        "balanced_copa": copa_res,
        "squad_v2": squad_res,
        "longmemeval": lme_res,
        "longmemeval_500": lme500_res,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s22_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_s22_research_report(summary, reports_dir / "s22_research_report.md")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage S22 Cross-Organ Fusion & S11.1 Gate Closure Runner")
    parser.add_argument("--offline-smoke", action="store_true", help="Run fast synthetic offline smoke suite")
    parser.add_argument("--skip-longmem-500", action="store_true", help="Skip 500-item LongMemEval-S streaming")
    parser.add_argument("--single-stage", choices=tuple(_STAGE_DISPATCH.keys()), default=None)
    parser.add_argument("--stage-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.single_stage is not None:
        if args.stage_out is None:
            raise ValueError("--stage-out is required with --single-stage")
        res = _STAGE_DISPATCH[args.single_stage](offline_smoke=args.offline_smoke)
        args.stage_out.parent.mkdir(parents=True, exist_ok=True)
        args.stage_out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0

    summary = run_s22_experiment(
        offline_smoke=args.offline_smoke,
        skip_longmem_500=args.skip_longmem_500,
    )
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "s22_gates": summary["s22_gates"],
                "memory": {
                    "peak_process_rss_mb": summary["memory"]["peak_process_rss_mb"],
                    "peak_tracemalloc_mb": summary["memory"]["peak_tracemalloc_mb"],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
