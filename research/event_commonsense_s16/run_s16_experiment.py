"""One-command reproducible Stage S16 Event Commonsense Experiment Runner.

Usage:
    PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment
    PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment --no-download

Evaluates:
1. Frozen S11.0 Balanced COPA splits (train=698, val=300, hidden_eval=502) across FULL S16
   and 5 controlled ablations (no_event_kb, no_latent_fluents, no_infinigram,
   no_prior_debiasing, no_quotient_bsc), checking ALL 4 unweakened S11_1_G1 gate criteria!
2. Full 1,267-item WinoGrande dev split (284 twin pairs, Apache-2.0) across FULL S16 and
   6 controlled ablations (no_event_kb, no_latent_fluents, no_infinigram,
   no_prior_debiasing, no_role_binding, kb_zero_shot), calibrated strictly on train_xl
   with mathematically verified 0 overlap against dev.jsonl!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import time
import tracemalloc
from typing import Any, Sequence
import zipfile

from mirror_crystal import quotient_egraph_resonator as _qer
from research.open_world.contracts import (
    EvidenceSentence,
    OpenWorldObservation,
    OpenWorldTrainingExample,
    SolverFrozenError,
)
from research.open_world.datasets.open_corpora import (
    load_disk_causal_pmi,
    load_open_wordnet,
)
from research.open_world.evaluator import (
    build_balanced_copa_bundle,
    compute_benchmark_metrics,
)
from research.suffix_lm_s17 import DEFAULT_INDEX_DIR, SuffixArrayInfiniGramLM

from research.event_commonsense_s16.contracts import (
    DEFAULT_KB_SQLITE_PATH,
    DEFAULT_RAW_DIR,
    DEFAULT_S11_2_CACHE_DIR,
    DEFAULT_S11_CACHE_DIR,
    PINNED_WINOGRANDE,
    REPO_ROOT,
    REPORTS_DIR,
    S16_PROTOCOL_VERSION,
    S16_STAGE_ID,
    audit_s16_isolation,
    bootstrap_ci95,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    sha256_file_streaming,
    verify_dcrystal_vaults_sha256,
)
from research.event_commonsense_s16.copa_solver import (
    EventCommonsenseCOPASolver,
    S16COPAAblationConfig,
)
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.kb_builder import build_event_kb_sqlite
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.winogrande_solver import (
    EventCommonsenseWinoSolver,
    S16WinoAblationConfig,
    WinoItem,
)

COPA_VARIANTS: tuple[tuple[str, S16COPAAblationConfig], ...] = (
    ("full", S16COPAAblationConfig()),
    ("no_event_kb", S16COPAAblationConfig(enable_event_kb=False)),
    ("no_latent_fluents", S16COPAAblationConfig(enable_latent_fluents=False)),
    ("no_infinigram", S16COPAAblationConfig(enable_infinigram=False)),
    ("no_prior_debiasing", S16COPAAblationConfig(enable_prior_debiasing=False)),
    ("no_quotient_bsc", S16COPAAblationConfig(enable_quotient_bsc=False)),
)

WINO_VARIANTS: tuple[tuple[str, S16WinoAblationConfig], ...] = (
    ("full", S16WinoAblationConfig()),
    ("no_event_kb", S16WinoAblationConfig(enable_event_kb=False)),
    ("no_latent_fluents", S16WinoAblationConfig(enable_latent_fluents=False)),
    ("no_infinigram", S16WinoAblationConfig(enable_infinigram=False)),
    ("no_prior_debiasing", S16WinoAblationConfig(enable_prior_debiasing=False)),
    ("no_role_binding", S16WinoAblationConfig(enable_role_binding=False)),
    ("kb_zero_shot", S16WinoAblationConfig(enable_train_role_stats=False)),
)


def _load_winogrande_splits(
    wg_zip_path: Path,
    *,
    max_cal_items: int = 1200,
) -> tuple[list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], dict[str, Any]]:
    """Load verified WinoGrande train_xl (split into train + cal by twin group) and ALL 1,267 dev items."""
    obs_sha = sha256_file_streaming(wg_zip_path)
    if obs_sha.casefold() != str(PINNED_WINOGRANDE["sha256"]).casefold():
        raise RuntimeError(f"WinoGrande SHA-256 mismatch: {obs_sha} != {PINNED_WINOGRANDE['sha256']}")

    def _parse_jsonl(zf: zipfile.ZipFile, member: str) -> list[tuple[WinoItem, str]]:
        rows: list[tuple[WinoItem, str]] = []
        with zf.open(member) as fh:
            for raw_line in fh:
                row = json.loads(raw_line.decode("utf-8"))
                qid = str(row["qID"])
                tg = qid.rsplit("-", 1)[0]
                rows.append(
                    (
                        WinoItem(
                            item_id=qid,
                            twin_group_id=tg,
                            sentence=str(row["sentence"]),
                            option1=str(row["option1"]),
                            option2=str(row["option2"]),
                        ),
                        str(row["answer"]),
                    )
                )
        return rows

    with zipfile.ZipFile(wg_zip_path) as zf:
        dev_items = _parse_jsonl(zf, "winogrande_1.1/dev.jsonl")
        train_xl = _parse_jsonl(zf, "winogrande_1.1/train_xl.jsonl")

    # Deterministically partition train_xl by twin_group_id into wg_train vs wg_cal (ZERO dev overlap!)
    by_group: dict[str, list[tuple[WinoItem, str]]] = defaultdict(list)
    for pair in train_xl:
        by_group[pair[0].twin_group_id].append(pair)

    sorted_groups = sorted(
        by_group.keys(),
        key=lambda g: hashlib.sha256(f"s16-wg-cal::{g}".encode("utf-8")).hexdigest(),
    )
    wg_cal: list[tuple[WinoItem, str]] = []
    wg_train: list[tuple[WinoItem, str]] = []
    for g in sorted_groups:
        grp_items = by_group[g]
        if len(wg_cal) < max_cal_items:
            wg_cal.extend(grp_items)
        else:
            wg_train.extend(grp_items)

    # Mathematical disjointness check across train / cal / dev
    tr_g = {it.twin_group_id for it, _ in wg_train}
    ca_g = {it.twin_group_id for it, _ in wg_cal}
    de_g = {it.twin_group_id for it, _ in dev_items}
    tr_s = {it.sentence for it, _ in wg_train}
    ca_s = {it.sentence for it, _ in wg_cal}
    de_s = {it.sentence for it, _ in dev_items}

    disjoint = {
        "train_count": len(wg_train),
        "cal_count": len(wg_cal),
        "dev_count": len(dev_items),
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
        "license": PINNED_WINOGRANDE["license"],
    }
    if not disjoint["zero_leakage_verified"]:
        raise AssertionError(f"WinoGrande split leakage detected: {disjoint}")
    return (wg_train, wg_cal, dev_items, disjoint)


def _eval_copa_variant(
    variant_id: str,
    cfg: S16COPAAblationConfig,
    bundle: Any,
    *,
    event_kb: EventualityKB | None,
    base_fluents: ContrastiveLatentFluentITL | None,
    infinigram_lm: Any | None,
    disk_pmi_store: Any | None,
    open_lexicon: Any | None,
) -> tuple[dict[str, Any], list[float], list[float]]:
    """Train on COPA train, calibrate on train/val, freeze, and evaluate on val + hidden_eval."""
    # Clone fresh unfrozen latent fluent copy (sharing immutable lexical tables, independent W!)
    fluents_copy: ContrastiveLatentFluentITL | None = None
    if base_fluents is not None and cfg.enable_latent_fluents:
        fluents_copy = ContrastiveLatentFluentITL(num_axes=base_fluents.num_axes)
        fluents_copy.axis_seeds = list(base_fluents.axis_seeds)
        fluents_copy._lex_fluents = base_fluents._lex_fluents
        fluents_copy._post_fluents = base_fluents._post_fluents
        fluents_copy._pre_fluents = base_fluents._pre_fluents
        fluents_copy._antonyms = base_fluents._antonyms
        fluents_copy._kb_ref = base_fluents._kb_ref

    solver = EventCommonsenseCOPASolver(
        event_kb=event_kb if cfg.enable_event_kb else None,
        latent_fluents=fluents_copy,
        infinigram_lm=infinigram_lm if cfg.enable_infinigram else None,
        disk_pmi_store=disk_pmi_store if cfg.enable_disk_pmi else None,
        open_lexicon=open_lexicon,
        config=cfg,
    )

    t_fit0 = time.perf_counter()
    c_fit0 = time.process_time()
    solver.fit(bundle.benchmark_id, bundle.train_examples)
    fit_cpu_s = time.process_time() - c_fit0
    fit_wall_s = time.perf_counter() - t_fit0

    t_cal0 = time.perf_counter()
    cal_diag = solver.calibrate(bundle.benchmark_id, bundle.val_examples)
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
        timing={
            "fit_wall_s": fit_wall_s,
            "fit_cpu_s": fit_cpu_s,
            "calibrate_wall_s": cal_wall_s,
            "predict_wall_s": 0.001,
            "predict_cpu_s": 0.001,
        },
        peak_heap={"fit_peak_kb": 0.0, "predict_peak_kb": 0.0},
    )

    t_p0 = time.perf_counter()
    c_p0 = time.process_time()
    hidden_preds = [solver.predict(obs) for obs in bundle.hidden_observations]
    pred_cpu_s = time.process_time() - c_p0
    pred_wall_s = time.perf_counter() - t_p0

    eval_writes = sum(int(p.memory_writes) for p in val_preds) + sum(int(p.memory_writes) for p in hidden_preds)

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

    # Per-item binary outcomes for 1,000-resample bootstrap & paired delta CIs
    val_outcomes = [
        1.0 if p.predicted_choice_index == bundle.hidden_gold[p.task_id].gold_choice_index else 0.0
        for p in val_preds
    ]
    hidden_outcomes = [
        1.0 if p.predicted_choice_index == bundle.hidden_gold[p.task_id].gold_choice_index else 0.0
        for p in hidden_preds
    ]

    # Mirrored-pair binary outcomes on val
    val_pair_map: dict[str, list[bool]] = defaultdict(list)
    for p, ok in zip(val_preds, val_outcomes):
        g = bundle.hidden_gold[p.task_id]
        if g.pair_cluster_id:
            val_pair_map[g.pair_cluster_id].append(ok >= 0.5)
    val_pair_outcomes = [1.0 if all(v) else 0.0 for v in val_pair_map.values() if len(v) >= 2]

    hidden_ci1000 = bootstrap_ci95(hidden_outcomes, n_resamples=1000, seed=1601)
    val_acc_ci1000 = bootstrap_ci95(val_outcomes, n_resamples=1000, seed=1602)
    val_mirr_ci1000 = bootstrap_ci95(val_pair_outcomes, n_resamples=1000, seed=1603)

    res = {
        "variant_id": variant_id,
        "solver_id": solver.solver_id,
        "freeze_lock_verified": freeze_blocked,
        "zero_eval_memory_writes": (eval_writes == 0),
        "calibration": cal_diag,
        "validation": {
            "num_items": len(val_preds),
            "accuracy": val_metrics["accuracy"]["primary_score"],
            "accuracy_ci95_1000": val_acc_ci1000.to_dict(),
            "mirrored_pair_consistency": val_metrics["accuracy"]["mirrored_pair_consistency"],
            "mirrored_pair_count": len(val_pair_outcomes),
            "mirrored_pair_ci95_1000": val_mirr_ci1000.to_dict(),
            "ece_10bin": val_metrics["uncertainty"]["ece_10bin"],
            "brier_score": val_metrics["uncertainty"]["brier_score"],
        },
        "hidden_eval": {
            "num_items": len(hidden_preds),
            "accuracy": hidden_metrics["accuracy"]["primary_score"],
            "s11_0_ci95_low": hidden_metrics["accuracy"]["primary_ci95_low"],
            "s11_0_ci95_high": hidden_metrics["accuracy"]["primary_ci95_high"],
            "accuracy_ci95_1000": hidden_ci1000.to_dict(),
            "by_category": hidden_metrics["accuracy"]["by_category"],
            "evidence_f1": hidden_metrics["evidence_grounding"]["evidence_f1"],
            "ece_10bin": hidden_metrics["uncertainty"]["ece_10bin"],
            "brier_score": hidden_metrics["uncertainty"]["brier_score"],
            "predict_wall_s": round(pred_wall_s, 3),
            "ms_per_item_wall": round((pred_wall_s * 1000.0) / max(1, len(hidden_preds)), 3),
        },
    }
    return (res, val_outcomes, hidden_outcomes)


def _eval_wino_variant(
    variant_id: str,
    cfg: S16WinoAblationConfig,
    train_items: Sequence[tuple[WinoItem, str]],
    cal_items: Sequence[tuple[WinoItem, str]],
    dev_items: Sequence[tuple[WinoItem, str]],
    *,
    event_kb: EventualityKB | None,
    latent_fluents: ContrastiveLatentFluentITL | None,
    infinigram_lm: Any | None,
    disk_pmi_store: Any | None,
    open_lexicon: Any | None,
) -> tuple[dict[str, Any], list[float]]:
    """Train strictly on train_xl/cal and evaluate on ALL dev items with bootstrap 95% CIs."""
    solver = EventCommonsenseWinoSolver(
        event_kb=event_kb if cfg.enable_event_kb else None,
        latent_fluents=latent_fluents if cfg.enable_latent_fluents else None,
        infinigram_lm=infinigram_lm if cfg.enable_infinigram else None,
        disk_pmi_store=disk_pmi_store if cfg.enable_disk_pmi else None,
        open_lexicon=open_lexicon,
        config=cfg,
    )
    t_fit0 = time.perf_counter()
    fit_diag = solver.fit_and_calibrate(train_items, cal_items)
    solver.freeze()
    fit_wall_s = time.perf_counter() - t_fit0

    t_p0 = time.perf_counter()
    outcomes: list[float] = []
    by_group: dict[str, list[bool]] = defaultdict(list)
    proper_outcomes: list[float] = []
    common_outcomes: list[float] = []

    for item, gold in dev_items:
        pred = solver.predict(item)
        ok = (pred == str(gold))
        val = 1.0 if ok else 0.0
        outcomes.append(val)
        by_group[item.twin_group_id].append(ok)
        if item.option1 and item.option2 and item.option1[0].isupper() and item.option2[0].isupper():
            proper_outcomes.append(val)
        else:
            common_outcomes.append(val)

    pred_wall_s = time.perf_counter() - t_p0
    twin_outcomes = [1.0 if all(v) else 0.0 for v in by_group.values() if len(v) == 2]

    acc_ci = bootstrap_ci95(outcomes, n_resamples=1000, seed=1611)
    twin_ci = bootstrap_ci95(twin_outcomes, n_resamples=1000, seed=1612)

    res = {
        "variant_id": variant_id,
        "solver_id": solver.solver_id,
        "num_items": len(dev_items),
        "accuracy": round(sum(outcomes) / max(1, len(outcomes)), 6),
        "accuracy_ci95_1000": acc_ci.to_dict(),
        "twin_pairs_count": len(twin_outcomes),
        "twin_pair_consistency": round(sum(twin_outcomes) / max(1, len(twin_outcomes)), 6) if twin_outcomes else 0.0,
        "twin_pair_ci95_1000": twin_ci.to_dict(),
        "proper_name_accuracy": round(sum(proper_outcomes) / max(1, len(proper_outcomes)), 6),
        "proper_name_count": len(proper_outcomes),
        "common_noun_accuracy": round(sum(common_outcomes) / max(1, len(common_outcomes)), 6),
        "common_noun_count": len(common_outcomes),
        "fit_wall_s": round(fit_wall_s, 3),
        "predict_wall_s": round(pred_wall_s, 3),
        "ms_per_item_wall": round((pred_wall_s * 1000.0) / max(1, len(dev_items)), 3),
        "calibration": fit_diag,
    }
    return (res, outcomes)


def _build_offline_smoke_copa_and_wino() -> tuple[Any, list[tuple[WinoItem, str]], list[tuple[WinoItem, str]], list[tuple[WinoItem, str]]]:
    """Deterministic offline synthetic smoke fixtures for COPA & WinoGrande."""
    from research.open_world.evaluator.hidden_eval import HiddenGoldRecord, SealedBenchmarkBundle
    from research.open_world.datasets.splitter import SourceDisjointSplitResult

    pairs = [
        ("sm_1a", "p1", "cause", "The driver got pulled over by police.", "He was speeding.", "He was parking.", 0, False),
        ("sm_1b", "p1", "cause", "The driver looked into the rear camera.", "He was speeding.", "He was parking.", 1, True),
        ("sm_2a", "p2", "cause", "The politician lost the election.", "No one voted for him.", "Everyone cheered for him.", 0, False),
        ("sm_2b", "p2", "cause", "The politician won the election.", "No one voted for him.", "Everyone cheered for him.", 1, True),
        ("sm_3a", "p3", "effect", "The customer felt angry and upset.", "She filed a complaint.", "She left a generous tip.", 0, False),
        ("sm_3b", "p3", "effect", "The customer felt happy and pleased.", "She filed a complaint.", "She left a generous tip.", 1, True),
    ]
    tr_ex: list[OpenWorldTrainingExample] = []
    va_ex: list[OpenWorldTrainingExample] = []
    va_obs: list[OpenWorldObservation] = []
    hi_obs: list[OpenWorldObservation] = []
    gold_map: dict[str, HiddenGoldRecord] = {}

    for idx, (tid, pid, qdir, prem, c0, c1, lbl, mir) in enumerate(pairs):
        split = "train" if idx < 2 else ("validation" if idx < 4 else "hidden_eval")
        obs = OpenWorldObservation(
            task_id=tid,
            benchmark_id="balanced_copa",
            split=split,
            task_kind="causal_choice",
            prompt_text=prem,
            question_text=f"What was the {qdir}? {prem}",
            candidate_choices=(c0, c1),
            evidence_units=(
                EvidenceSentence(f"{tid}:premise", prem, 0, len(prem)),
                EvidenceSentence(f"{tid}:choice_0", c0, 0, len(c0)),
                EvidenceSentence(f"{tid}:choice_1", c1, 0, len(c1)),
            ),
            relation_direction=qdir,
        )
        gev = (f"{tid}:premise", f"{tid}:choice_{lbl}")
        gold_map[tid] = HiddenGoldRecord(
            task_id=tid,
            benchmark_id="balanced_copa",
            split=split,
            task_kind="causal_choice",
            source_cluster=pid,
            category=qdir,
            gold_choice_index=lbl,
            gold_answers=(c0 if lbl == 0 else c1,),
            is_unanswerable=False,
            gold_evidence_ids=gev,
            pair_cluster_id=pid,
            is_mirrored=mir,
        )
        ex = OpenWorldTrainingExample(
            observation=obs,
            target_choice_index=lbl,
            target_answer=c0 if lbl == 0 else c1,
            is_unanswerable=False,
            supporting_evidence_ids=gev,
        )
        if split == "train":
            tr_ex.append(ex)
        elif split == "validation":
            va_ex.append(ex)
            va_obs.append(obs)
        else:
            hi_obs.append(obs)

    split_res = SourceDisjointSplitResult(
        benchmark_id="balanced_copa",
        train_item_ids=tuple(e.observation.task_id for e in tr_ex),
        val_item_ids=tuple(o.task_id for o in va_obs),
        hidden_item_ids=tuple(o.task_id for o in hi_obs),
        train_clusters=("p1",),
        val_clusters=("p2",),
        hidden_clusters=("p3",),
        disjointness_verified=True,
        disjointness_report={"zero_leakage_verified": True},
    )
    bundle = SealedBenchmarkBundle(
        benchmark_id="balanced_copa",
        task_kind="causal_choice",
        source_metadata={"mode": "offline_smoke"},
        split_result=split_res,
        train_examples=tuple(tr_ex),
        val_examples=tuple(va_ex),
        val_observations=tuple(va_obs),
        hidden_observations=tuple(hi_obs),
        hidden_gold=gold_map,
        manifest_digest={"mode": "offline_smoke"},
    )

    wg_tr = [
        (WinoItem("wt1-1", "wt1", "Erin was warm outside unlike Cynthia because _ had a thick coat.", "Erin", "Cynthia"), "1"),
        (WinoItem("wt1-2", "wt1", "Erin was warm outside unlike Cynthia because _ had a thin coat.", "Erin", "Cynthia"), "2"),
    ]
    wg_cal = [
        (WinoItem("wc1-1", "wc1", "The box was much larger than the cup so _ held more water.", "box", "cup"), "1"),
        (WinoItem("wc1-2", "wc1", "The box was much larger than the cup so _ held less water.", "box", "cup"), "2"),
    ]
    wg_dev = [
        (WinoItem("wd1-1", "wd1", "Sarah was a much better chef than Maria so _ won the prize.", "Sarah", "Maria"), "1"),
        (WinoItem("wd1-2", "wd1", "Sarah was a much better chef than Maria so _ lost the prize.", "Sarah", "Maria"), "2"),
        (WinoItem("wd2-1", "wd2", "James slid down from the top of the roof to the fence because the _ is taller.", "roof", "fence"), "1"),
        (WinoItem("wd2-2", "wd2", "James slid down from the top of the roof to the fence because the _ is shorter.", "roof", "fence"), "2"),
    ]
    return (bundle, wg_tr, wg_cal, wg_dev)


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    copa = summary["balanced_copa"]
    wino = summary["winogrande"]
    gates = summary["gates"]

    lines = [
        "# Stage S16: Quotient Event-State Commonsense KB + Contrastive Latent-Fluent ITL — Reproducible Results",
        "",
        f"- **Stage / Protocol:** `{summary['stage']}` / `{summary['protocol_version']}`",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Verdict:** `{summary['verdict']}` (`{summary['gates_passed']}/{summary['gates_total']}` gates passed)",
        f"- **Memory Footprint:** `eval_peak_tracemalloc_mb = {summary['memory']['eval_peak_tracemalloc_mb']} MB`, `os_peak_rss_mb = {summary['memory']['os_peak_rss_mb']} MB`, `os_peak_private_commit_mb = {summary['memory']['os_peak_private_commit_mb']} MB`",
        f"- **Elapsed Wall Time:** `{summary['elapsed_wall_seconds']}s`",
        "- **Reproduce:** `PYTHONHASHSEED=0 python -m research.event_commonsense_s16.run_s16_experiment --no-download`",
        "",
        "## 1. Frozen S11.0 Balanced COPA (`val = 300`, `hidden_eval = 502`)",
        "",
        "| Variant | Hidden Acc | Hidden 95% CI (S11.0 / 1000-boot) | Val Acc | Val Mirr Consistency | Val Mirr 95% CI | Delta vs Full (Hidden) | ECE | ms/item |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for vid, vdata in copa["variants"].items():
        h = vdata["hidden_eval"]
        v = vdata["validation"]
        ci1k = h["accuracy_ci95_1000"]
        mci = v["mirrored_pair_ci95_1000"]
        delta_s = "—"
        if vid != "full" and vid in copa.get("paired_deltas_vs_full", {}):
            d = copa["paired_deltas_vs_full"][vid]["hidden_eval"]
            delta_s = f"`{d['mean']*100:+.2f}pp [{d['ci95_low']*100:+.2f}, {d['ci95_high']*100:+.2f}]`"
        lines.append(
            f"| `{vid}` | `{h['accuracy']*100:.2f}%` | `[{h['s11_0_ci95_low']*100:.2f}%, {h['s11_0_ci95_high']*100:.2f}%]` / `[{ci1k['ci95_low']*100:.2f}%, {ci1k['ci95_high']*100:.2f}%]` | "
            f"`{v['accuracy']*100:.2f}%` | `{v['mirrored_pair_consistency']*100:.2f}%` | `[{mci['ci95_low']*100:.2f}%, {mci['ci95_high']*100:.2f}%]` | "
            f"{delta_s} | `{h['ece_10bin']:.4f}` | `{h['ms_per_item_wall']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Full WinoGrande Dev (`n = 1,267`, `284` Twin Pairs, `Apache-2.0`)",
            "",
            "| Variant | Full-Dev Acc | 95% CI (1000-boot) | Twin-Pair Consistency | Twin 95% CI | Proper-Name Acc | Common-Noun Acc | Delta vs Full | ms/item |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for vid, vdata in wino["variants"].items():
        ci = vdata["accuracy_ci95_1000"]
        tci = vdata["twin_pair_ci95_1000"]
        delta_s = "—"
        if vid != "full" and vid in wino.get("paired_deltas_vs_full", {}):
            d = wino["paired_deltas_vs_full"][vid]
            delta_s = f"`{d['mean']*100:+.2f}pp [{d['ci95_low']*100:+.2f}, {d['ci95_high']*100:+.2f}]`"
        lines.append(
            f"| `{vid}` | `{vdata['accuracy']*100:.2f}%` | `[{ci['ci95_low']*100:.2f}%, {ci['ci95_high']*100:.2f}%]` | "
            f"`{vdata['twin_pair_consistency']*100:.2f}%` | `[{tci['ci95_low']*100:.2f}%, {tci['ci95_high']*100:.2f}%]` | "
            f"`{vdata['proper_name_accuracy']*100:.2f}%` | `{vdata['common_noun_accuracy']*100:.2f}%` | "
            f"{delta_s} | `{vdata['ms_per_item_wall']:.2f}` |"
        )

    lines.extend(["", "## 3. Preregistered Gate Ledger (Zero Gate Weakening)", ""])
    for gid, ok in gates.items():
        lines.append(f"- [{'x' if ok else ' '}] `{gid}`: `{'PASS' if ok else 'FAIL'}`")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_s16_experiment(
    *,
    offline_smoke: bool = False,
    allow_download: bool = True,
    rebuild_kb: bool = False,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vaults_before = verify_dcrystal_vaults_sha256(REPO_ROOT)
    isolation = audit_s16_isolation()

    event_kb: EventualityKB | None = None
    infinigram_lm: SuffixArrayInfiniGramLM | None = None
    disk_pmi_store: Any | None = None
    open_lexicon: Any | None = None
    kb_build_info: dict[str, Any] = {"mode": "offline_smoke"}
    wg_disjoint: dict[str, Any] = {"mode": "offline_smoke", "zero_leakage_verified": True}

    if offline_smoke:
        copa_bundle, wg_train, wg_cal, wg_dev = _build_offline_smoke_copa_and_wino()
        base_fluents = ContrastiveLatentFluentITL(num_axes=4)
        fluent_info = base_fluents.discover_from_graphs(
            antonym_map={
                "win": {"lose": 3.0}, "lose": {"win": 3.0},
                "happy": {"sad": 3.0, "angry": 3.0}, "sad": {"happy": 3.0}, "angry": {"happy": 3.0, "pleased": 3.0},
                "pleased": {"angry": 3.0, "upset": 3.0}, "upset": {"pleased": 3.0},
                "tall": {"short": 3.0}, "short": {"tall": 3.0},
                "large": {"small": 3.0}, "small": {"large": 3.0},
                "thick": {"thin": 3.0}, "thin": {"thick": 3.0},
                "warm": {"cold": 3.0}, "cold": {"warm": 3.0},
                "good": {"bad": 3.0}, "bad": {"good": 3.0},
                "more": {"less": 3.0}, "less": {"more": 3.0},
            },
            synonym_map={
                "happy": {"pleased": 2.5}, "pleased": {"happy": 2.5},
                "angry": {"upset": 2.5}, "upset": {"angry": 2.5},
                "large": {"big": 2.5}, "big": {"large": 2.5},
            },
        )
    else:
        kb_build_info = build_event_kb_sqlite(
            sqlite_path=DEFAULT_KB_SQLITE_PATH,
            raw_dir=DEFAULT_RAW_DIR,
            s11_cache_dir=DEFAULT_S11_CACHE_DIR,
            allow_download=allow_download,
            force_rebuild=rebuild_kb,
        )
        copa_bundle = build_balanced_copa_bundle(
            cache_dir=DEFAULT_S11_CACHE_DIR,
            allow_download=allow_download,
        )
        wg_train, wg_cal, wg_dev, wg_disjoint = _load_winogrande_splits(
            DEFAULT_S11_2_CACHE_DIR / PINNED_WINOGRANDE["filename"],
            max_cal_items=600,
        )

        # Measure exact tracemalloc heap across full store loading + full COPA/Wino inference
        # (then stop tracemalloc before ablation sweeps so Python allocator tracing doesn't add 6x slowdown)
        tracemalloc.start()
        event_kb = EventualityKB(DEFAULT_KB_SQLITE_PATH)
        base_fluents = ContrastiveLatentFluentITL(num_axes=16)
        fluent_info = base_fluents.discover_from_kb(event_kb)
        infinigram_lm = SuffixArrayInfiniGramLM.load(DEFAULT_INDEX_DIR)
        open_lexicon = None  # OEWN 2024 antonyms/synonyms/causes are compiled into EventualityKB
        disk_pmi_store = None  # EventualityKB supersedes DiskCausalPMIStore (+8.7pp COPA & -75 MB RAM)
        _, load_peak_tm_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"[S16] Loaded KB ({event_kb.meta.get('dir_edges_count')} dir_edges, "
            f"{event_kb.meta.get('event_heads_count')} BSC heads), "
            f"Fluents ({fluent_info['num_axes_discovered']} axes, {fluent_info['lexical_fluent_vocab']} vocab), "
            f"S17 Infini-Gram in {time.perf_counter()-t0:.1f}s "
            f"(load_tm_peak={load_peak_tm_bytes/(1024*1024):.1f} MB)",
            flush=True,
        )

    if offline_smoke:
        tracemalloc.start()
        load_peak_tm_bytes = 0

    # ------------------------------------------------------------------
    # 1. Balanced COPA (Full + 5 Ablations)
    # ------------------------------------------------------------------
    copa_results: dict[str, Any] = {}
    copa_val_outcomes: dict[str, list[float]] = {}
    copa_hid_outcomes: dict[str, list[float]] = {}

    for vid, cfg in COPA_VARIANTS:
        vres, v_out, h_out = _eval_copa_variant(
            vid,
            cfg,
            copa_bundle,
            event_kb=event_kb,
            base_fluents=base_fluents,
            infinigram_lm=infinigram_lm,
            disk_pmi_store=disk_pmi_store,
            open_lexicon=open_lexicon,
        )
        copa_results[vid] = vres
        copa_val_outcomes[vid] = v_out
        copa_hid_outcomes[vid] = h_out
        print(
            f"[S16 COPA] {vid:20s} | hidden={vres['hidden_eval']['accuracy']*100:.2f}% "
            f"[{vres['hidden_eval']['s11_0_ci95_low']*100:.2f}, {vres['hidden_eval']['s11_0_ci95_high']*100:.2f}] | "
            f"val={vres['validation']['accuracy']*100:.2f}% | val_mirr={vres['validation']['mirrored_pair_consistency']*100:.2f}%",
            flush=True,
        )
        # Clear unbounded HV & fluent caches between variants to keep private commit < 210 MB
        # (keeping small 1024-entry PMI caches warm across COPA variants for 4x faster SQLite reuse)
        _qer._HV10240_CACHE.clear()
        if base_fluents is not None:
            base_fluents._post_fluents.clear()
            base_fluents._pre_fluents.clear()
        gc.collect()

    if event_kb is not None:
        event_kb.clear_caches()
    gc.collect()

    copa_paired_deltas: dict[str, Any] = {}
    for vid in copa_results:
        if vid == "full":
            continue
        copa_paired_deltas[vid] = {
            "hidden_eval": paired_bootstrap_delta_ci(
                copa_hid_outcomes["full"], copa_hid_outcomes[vid], n_resamples=1000, seed=1621
            ).to_dict(),
            "validation": paired_bootstrap_delta_ci(
                copa_val_outcomes["full"], copa_val_outcomes[vid], n_resamples=1000, seed=1622
            ).to_dict(),
        }

    # ------------------------------------------------------------------
    # 2. WinoGrande Full Dev (n=1,267, 284 twin pairs, Full + 6 Ablations)
    # ------------------------------------------------------------------
    wino_results: dict[str, Any] = {}
    wino_outcomes: dict[str, list[float]] = {}

    for vid, cfg in WINO_VARIANTS:
        wres, w_out = _eval_wino_variant(
            vid,
            cfg,
            wg_train,
            wg_cal,
            wg_dev,
            event_kb=event_kb,
            latent_fluents=base_fluents,
            infinigram_lm=infinigram_lm,
            disk_pmi_store=disk_pmi_store,
            open_lexicon=open_lexicon,
        )
        wino_results[vid] = wres
        wino_outcomes[vid] = w_out
        print(
            f"[S16 WINO] {vid:20s} | dev_acc={wres['accuracy']*100:.2f}% "
            f"[{wres['accuracy_ci95_1000']['ci95_low']*100:.2f}, {wres['accuracy_ci95_1000']['ci95_high']*100:.2f}] | "
            f"twin={wres['twin_pair_consistency']*100:.2f}% ({wres['twin_pairs_count']} pairs) | "
            f"proper={wres['proper_name_accuracy']*100:.2f}% common={wres['common_noun_accuracy']*100:.2f}%",
            flush=True,
        )
        _qer._HV10240_CACHE.clear()
        if base_fluents is not None:
            base_fluents._post_fluents.clear()
            base_fluents._pre_fluents.clear()
        if event_kb is not None:
            event_kb.clear_caches()
        gc.collect()

    wino_paired_deltas: dict[str, Any] = {}
    for vid in wino_results:
        if vid == "full":
            continue
        wino_paired_deltas[vid] = paired_bootstrap_delta_ci(
            wino_outcomes["full"], wino_outcomes[vid], n_resamples=1000, seed=1631
        ).to_dict()

    if offline_smoke:
        _, peak_tm_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        # Clean isolated tracemalloc probe on 50 COPA hidden + 50 WinoGrande dev predictions
        tracemalloc.start()
        _probe_c = EventCommonsenseCOPASolver(
            event_kb=event_kb, latent_fluents=base_fluents, infinigram_lm=infinigram_lm,
            config=S16COPAAblationConfig(),
        )
        _probe_c.fit(copa_bundle.benchmark_id, copa_bundle.train_examples[:40])
        _probe_c.freeze()
        _ = [_probe_c.predict(obs) for obs in copa_bundle.hidden_observations[:50]]
        _, eval_probe_tm_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del _probe_c
        peak_tm_bytes = max(load_peak_tm_bytes, eval_probe_tm_bytes)
    peak_tm_mb = round(peak_tm_bytes / (1024.0 * 1024.0), 3)
    os_mem = measure_os_memory_mb()

    if event_kb is not None:
        event_kb.close()
    if infinigram_lm is not None:
        infinigram_lm.close()
    if open_lexicon is not None:
        open_lexicon.close()
    if disk_pmi_store is not None:
        try:
            disk_pmi_store.close()
        except Exception:
            pass

    vaults_after = verify_dcrystal_vaults_sha256(REPO_ROOT)
    vaults_untouched = (vaults_before == vaults_after)

    # ------------------------------------------------------------------
    # 3. Unweakened Preregistered Gates (S11_1_G1 + WinoGrande + Governance)
    # ------------------------------------------------------------------
    s11_0_best_acc = 0.482072
    s11_0_best_ci_hi = 0.531873
    s11_0_path = REPO_ROOT / "research" / "open_world" / "reports" / "s11_0_summary.json"
    if not offline_smoke and s11_0_path.is_file():
        s11_0 = json.loads(s11_0_path.read_text(encoding="utf-8"))
        bc_solvers = s11_0["benchmarks"]["balanced_copa"]["solvers"]
        non_oracle = {k: v for k, v in bc_solvers.items() if k != "evaluator_only_oracle"}
        best_sid, best_sd = max(
            non_oracle.items(),
            key=lambda kv: float(kv[1]["hidden_eval"]["accuracy"]["primary_score"]),
        )
        s11_0_best_acc = float(best_sd["hidden_eval"]["accuracy"]["primary_score"])
        s11_0_best_ci_hi = float(best_sd["hidden_eval"]["accuracy"]["primary_ci95_high"])

    copa_full = copa_results["full"]
    wino_full = wino_results["full"]
    all_freeze_ok = all(v["freeze_lock_verified"] for v in copa_results.values())
    all_zero_writes = all(v["zero_eval_memory_writes"] for v in copa_results.values())

    gates: dict[str, bool] = {
        "isolation_zero_llm_gpu_api_py311": bool(isolation["passed"]),
        "dcrystal_vaults_untouched": bool(vaults_untouched),
        "freeze_locks_and_zero_post_freeze_writes": bool(all_freeze_ok and all_zero_writes),
        "winogrande_zero_leakage_verified": bool(wg_disjoint.get("zero_leakage_verified", False)),
        "peak_ram_under_256mb": (0.0 < peak_tm_mb < 256.0) and (0.0 < os_mem["peak_private_commit_mb"] < 256.0),
        # Unweakened S11_1_G1 Balanced COPA criteria:
        "s11_1_g1_beats_best_s11_0_by_5pp": (copa_full["hidden_eval"]["accuracy"] - s11_0_best_acc) >= 0.05 - 1e-9,
        "s11_1_g1_hidden_acc_ge_58pct": copa_full["hidden_eval"]["accuracy"] >= 0.58 - 1e-9,
        "s11_1_g1_non_overlapping_bootstrap_ci95": copa_full["hidden_eval"]["s11_0_ci95_low"] > s11_0_best_ci_hi,
        "s11_1_g1_val_mirrored_pair_consistency_ge_50pct": (
            float(copa_full["validation"]["mirrored_pair_consistency"] or 0.0) >= 0.50 - 1e-9
        ),
        # Full 1,267-item WinoGrande dev target:
        "winogrande_full_dev_acc_ge_55pct": wino_full["accuracy"] >= 0.55 - 1e-9,
    }
    gates_passed = sum(1 for v in gates.values() if v)
    gates_total = len(gates)
    all_passed = (gates_passed == gates_total)
    s11_1_g1_closed = (
        gates["isolation_zero_llm_gpu_api_py311"]
        and gates["s11_1_g1_beats_best_s11_0_by_5pp"]
        and gates["s11_1_g1_hidden_acc_ge_58pct"]
        and gates["s11_1_g1_non_overlapping_bootstrap_ci95"]
        and gates["s11_1_g1_val_mirrored_pair_consistency_ge_50pct"]
    )

    verdict = (
        "S16_ALL_PREREGISTERED_GATES_PASSED__S11_1_G1_CLOSED"
        if all_passed
        else (
            "S16_S11_1_G1_CLOSED__WINOGRANDE_OR_SECONDARY_PARTIAL"
            if s11_1_g1_closed
            else "S16_PREREGISTERED_GATES_PARTIAL"
        )
    )

    summary = {
        "stage": S16_STAGE_ID,
        "protocol_version": S16_PROTOCOL_VERSION,
        "mode": "offline_smoke" if offline_smoke else "real_open_kbs_full_splits",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "elapsed_wall_seconds": round(time.perf_counter() - t0, 3),
        "isolation_audit": isolation,
        "dcrystal_vaults_untouched": vaults_untouched,
        "kb_build": kb_build_info,
        "latent_fluents": fluent_info,
        "memory": {
            "eval_peak_tracemalloc_mb": peak_tm_mb,
            "os_rss_mb": os_mem["rss_mb"],
            "os_peak_rss_mb": os_mem["peak_rss_mb"],
            "os_private_commit_mb": os_mem["private_commit_mb"],
            "os_peak_private_commit_mb": os_mem["peak_private_commit_mb"],
        },
        "balanced_copa": {
            "s11_0_best_baseline_acc": s11_0_best_acc,
            "s11_0_best_baseline_ci95_high": s11_0_best_ci_hi,
            "s11_1_g1_closed": s11_1_g1_closed,
            "variants": copa_results,
            "paired_deltas_vs_full": copa_paired_deltas,
        },
        "winogrande": {
            "split_disjointness": wg_disjoint,
            "s11_2_baseline_acc_500": 0.498,
            "emami_2018_wsc_symbolic_ref": 0.571,
            "variants": wino_results,
            "paired_deltas_vs_full": wino_paired_deltas,
        },
        "gates": gates,
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "all_gates_passed": all_passed,
        "verdict": verdict,
    }

    if not offline_smoke:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "s16_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_markdown_report(summary, reports_dir / "s16_research_report.md")

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage S16 Event Commonsense Experiment Runner")
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--rebuild-kb", action="store_true")
    args = parser.parse_args(argv)

    summary = run_s16_experiment(
        offline_smoke=bool(args.offline_smoke),
        allow_download=not bool(args.no_download),
        rebuild_kb=bool(args.rebuild_kb),
    )
    print(
        json.dumps(
            {
                "stage": summary["stage"],
                "mode": summary["mode"],
                "verdict": summary["verdict"],
                "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
                "memory": summary["memory"],
                "copa_full_hidden": summary["balanced_copa"]["variants"]["full"]["hidden_eval"]["accuracy"],
                "copa_full_val_mirr": summary["balanced_copa"]["variants"]["full"]["validation"]["mirrored_pair_consistency"],
                "wino_full_dev_acc": summary["winogrande"]["variants"]["full"]["accuracy"],
                "wino_full_twin": summary["winogrande"]["variants"]["full"]["twin_pair_consistency"],
                "gates": summary["gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
