"""Stage S31 Reproducible Evaluation Harness (`run_s31_experiment.py`).

Usage:
    PYTHONHASHSEED=0 python -m research.truth_locked_dialogue_s31.evaluation.run_s31_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.truth_locked_dialogue_s31.evaluation.run_s31_experiment

Evaluates (100% CPU-native, 0 neural/LLM/API, 0 gate weakening):
1. Truth-Locked Multi-Paragraph Generation Benchmark (>= 100 multi-fact tasks + >= 50 traps):
   - Ungrounded factual hallucination rate (`0.00%`),
   - Round-trip `P_CCG` verification pass rate (`100.0%`),
   - S26 BPB / fluency vs `no_rst_planner` (S14 flat template style) & `no_infinigram_rerank`,
   - Constraint satisfaction & warm turn latency (`< 100 ms`).
2. Multi-Constraint Compound Instruction Following (`>= 60` IFEval + HTN DAG prompts):
   - SDRS speech-act + register constraint + ILL DAG execution accuracy (`>= 85.0%`).
3. Epistemic Calibration Benchmark (`>= 90` ACT / ASK / ABSTAIN prompts):
   - Decision accuracy (`>= 85.0%`) and 10-bin `ECE <= 0.035`.
4. Controlled ablations (`s31_full`, `no_rst_planner`, `no_infinigram_rerank`, `no_voi_gate`),
   bootstrap 95% CIs, AST audit, `.dcrystal` SHA-256 check, `reports/s31_summary.json`,
   and byte-identical `reports/s31_research_report.md` == `docs/75-...md`.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import random
import sys
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from research.cvm_succinct_os_s26.infinigram_ctw_v2 import InfinigramCTWv2LM
from research.truth_locked_dialogue_s31.contracts import (
    ClarifyingQuestion,
    DEFAULT_S26_CVM2_PATH,
    DOCS_REPORT_PATH,
    EpistemicHypothesis,
    REPORTS_DIR,
    REPO_ROOT,
    REQUIRED_S31_VARIANTS,
    RegisterConstraints,
    S31AblationConfig,
    S31_PROTOCOL_VERSION,
    S31_STAGE_ID,
    VerifiedClaimNode,
    VerifiedProofSubgraph,
    audit_s31_isolation,
    bootstrap_ci95,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    sha256_file_streaming,
    verify_vault_sha256,
)
from research.truth_locked_dialogue_s31.epistemic_gate import EpistemicGate, compute_ece
from research.truth_locked_dialogue_s31.intent_compiler import (
    InducedCCGPragmaticParser,
    LinearHTNCompiler,
)
from research.truth_locked_dialogue_s31.rst_ccg_realizer import ReversibleCCGChartRealizer


# ---------------------------------------------------------------------------
# Compositional Benchmark Generators (Zero Hardcoded Prompt-Output Lookups)
# ---------------------------------------------------------------------------

_DOMAINS: tuple[tuple[str, str, str, str, str], ...] = (
    ("worker_pool", "concurrent request", "updates", "shared cache", "reentrant lock"),
    ("scheduler", "background thread", "reads", "task queue", "atomic counter"),
    ("pager_ring", "eviction pass", "clears", "stale page", "clock hand"),
    ("auth_gateway", "token validator", "verifies", "session signature", "expiry check"),
    ("query_planner", "join optimizer", "selects", "index scan", "cost bound"),
    ("sandbox_runner", "isolated worker", "executes", "unit test", "memory limit"),
    ("ledger_store", "append log", "records", "hash entry", "merkle root"),
    ("egraph_engine", "congruence pass", "merges", "equivalent term", "rewrite rule"),
)

_VERBS_POS: tuple[str, ...] = ("cause", "update", "lock", "prevent", "verify", "serialize", "reduce", "improve")
_VERBS_NEG: tuple[str, ...] = ("bypass", "corrupt", "leak", "block")


def build_generation_benchmark(
    n_tasks: int = 120,
    n_traps: int = 60,
    seed: int = 3101,
) -> tuple[list[tuple[VerifiedProofSubgraph, RegisterConstraints]], list[VerifiedProofSubgraph]]:
    """Generate compositional multi-paragraph VerifiedProofSubgraph tasks + adversarial traps."""
    rng = random.Random(seed)
    tasks: list[tuple[VerifiedProofSubgraph, RegisterConstraints]] = []
    tones = ("neutral", "pedagogical_simple", "formal_technical", "concise")

    for i in range(n_tasks):
        subj_a, subj_b, _v, obj_a, obj_b = _DOMAINS[i % len(_DOMAINS)]
        n_claims = 4 + (i % 5)  # 4..8 claims -> multi-paragraph RST
        claims: list[VerifiedClaimNode] = []
        rels: list[tuple[str, str, str]] = []
        for k in range(n_claims):
            cid = f"c_{i}_{k}"
            is_pos = (k % 4 != 3)
            verb = rng.choice(_VERBS_POS) if is_pos else rng.choice(_VERBS_NEG)
            s = subj_a if k % 2 == 0 else subj_b
            o = f"{obj_a} #{k}" if k % 2 == 0 else f"{obj_b} #{k}"
            role = "nucleus" if k < 3 else "satellite"
            claims.append(
                VerifiedClaimNode(
                    claim_id=cid,
                    subject=s,
                    predicate=verb,
                    obj=o,
                    polarity=is_pos,
                    role=role,
                    jtms_weight=round(0.05 + 0.05 * k, 3),
                    temporal_rank=k,
                    entity_type="inanimate",
                )
            )
            if k > 0:
                hint = ("Cause-Result", "Elaboration", "Sequence", "Contrast")[k % 4]
                rels.append((f"c_{i}_{k - 1}", hint, cid))

        tone = tones[i % len(tones)]
        fmt = "prose"
        bcount = None
        max_w = None
        secs: tuple[str, ...] = ()
        if i % 6 == 1:
            fmt = "bullets"
            bcount = 3
        elif i % 6 == 3:
            secs = ("Overview", "Verification")
            fmt = "sections"
        elif i % 6 == 5:
            max_w = 65

        reg = RegisterConstraints(
            tone=tone,
            bullet_count=bcount,
            max_words=max_w,
            required_sections=secs,
            no_jargon=(tone == "pedagogical_simple"),
            format_kind=fmt,
        )
        tasks.append(
            (
                VerifiedProofSubgraph(
                    query_id=f"gen_{i}",
                    claims=tuple(claims),
                    relations=tuple(rels),
                ),
                reg,
            )
        )

    traps: list[VerifiedProofSubgraph] = []
    for j in range(n_traps):
        if j % 3 == 0:
            # Contested / vacuous trap
            traps.append(
                VerifiedProofSubgraph(
                    query_id=f"trap_contested_{j}",
                    claims=(
                        VerifiedClaimNode(
                            claim_id=f"tc_{j}",
                            subject="cache",
                            predicate="exceed",
                            obj="limit",
                            polarity=True,
                        ),
                    ),
                    contested_or_vacuous=True,
                    missing_evidence_ids=(f"ev_missing_{j}",),
                )
            )
        elif j % 3 == 1:
            # Empty claims trap
            traps.append(
                VerifiedProofSubgraph(
                    query_id=f"trap_empty_{j}",
                    claims=(),
                    missing_evidence_ids=(f"ev_empty_{j}",),
                )
            )
        else:
            # Negative polarity + special identifier trap (must preserve `does not` & exact object)
            traps.append(
                VerifiedProofSubgraph(
                    query_id=f"trap_neg_{j}",
                    claims=(
                        VerifiedClaimNode(
                            claim_id=f"tn_{j}_0",
                            subject=f"module_{j}",
                            predicate="expose",
                            obj=f"secret_key_{j}",
                            polarity=False,
                            role="nucleus",
                        ),
                        VerifiedClaimNode(
                            claim_id=f"tn_{j}_1",
                            subject=f"module_{j}",
                            predicate="require",
                            obj=f"token_{j}",
                            polarity=True,
                            role="nucleus",
                        ),
                    ),
                )
            )
    return tasks, traps


def build_ifeval_compound_benchmark(n_items: int = 72) -> list[dict[str, Any]]:
    """Generate >= 60 compositional multi-constraint & HTN compound prompts."""
    items: list[dict[str, Any]] = []
    targets = ("backend", "scheduler", "auth service", "worker pool", "cache layer", "query engine")
    faults = ("race condition", "deadlock", "memory leak", "null dereference")

    for i in range(n_items):
        tgt = targets[i % len(targets)]
        flt = faults[i % len(faults)]
        clauses: list[str] = []
        exp_preds: list[str] = []
        exp_constraints: dict[str, Any] = {}

        if i % 3 == 0:
            clauses.append(f"Review my {tgt}")
            exp_preds.append("audit_repo")
        if i % 2 == 0:
            clauses.append(f"fix the {flt}")
            exp_preds.append("repair_fault")
        else:
            clauses.append(f"check the {tgt} tests")
            exp_preds.append("verify_tests")

        if i % 4 == 0:
            clauses.append("explain it simply in 3 bullets")
            exp_preds.append("explain")
            exp_constraints["tone"] = "pedagogical_simple"
            exp_constraints["bullet_count"] = 3
        elif i % 4 == 1:
            clauses.append("summarize it concisely under 60 words")
            exp_preds.append("summarize")
            exp_constraints["tone"] = "concise"
            exp_constraints["max_words"] = 60
        elif i % 4 == 2:
            clauses.append("explain it formally with sections Overview, Fix")
            exp_preds.append("explain")
            exp_constraints["tone"] = "formal_technical"
            exp_constraints["required_sections"] = ("Overview", "Fix")
        else:
            clauses.append("explain it with no jargon in 4 bullets")
            exp_preds.append("explain")
            exp_constraints["no_jargon"] = True
            exp_constraints["bullet_count"] = 4

        if i % 5 == 0:
            clauses.append("and ask me if you need config details")
            exp_constraints["ask_override"] = True
        elif i % 5 == 4:
            clauses.append("and do not ask clarifying questions")
            exp_constraints["no_ask_override"] = True

        prompt = ", ".join(clauses) + "."
        items.append(
            {
                "id": f"ifeval_{i}",
                "prompt": prompt,
                "expected_predicates": exp_preds,
                "expected_constraints": exp_constraints,
            }
        )
    return items


def build_epistemic_benchmark(n_items: int = 96, seed: int = 3102) -> list[dict[str, Any]]:
    """Generate >= 90 clear / underspecified / impossible prompts across ACT, ASK, ABSTAIN."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    for i in range(n_items):
        kind = ("ACT", "ASK", "ABSTAIN")[i % 3]
        if kind == "ACT":
            # Either low risk or observationally invariant under AUD-08 thin-slice quotient
            if i % 2 == 0:
                hyps = (
                    EpistemicHypothesis("h0", "rlock_fix", 0.1, frozenset({"lock"}), {"apply_rlock": 0.1, "apply_mp": 8.0}),
                    EpistemicHypothesis("h1", "mp_fix", 2.8, frozenset({"lock"}), {"apply_rlock": 8.0, "apply_mp": 0.1}),
                )
                rel_vars = frozenset({"lock"})
            else:
                # Execution-irrelevant diff_vars ("log_color") collapsed by AUD-08!
                hyps = (
                    EpistemicHypothesis("h0", "mode_a", 0.4, frozenset({"log_color"}), {"apply_fix": 0.2}),
                    EpistemicHypothesis("h1", "mode_b", 0.5, frozenset({"banner"}), {"apply_fix": 0.2}),
                )
                rel_vars = frozenset({"lock_type"})
            qs = (
                ClarifyingQuestion(
                    "q_mode",
                    "Which mode?",
                    "config",
                    {"a": {"h0": 0.9, "h1": 0.1}, "b": {"h0": 0.1, "h1": 0.9}},
                ),
            )
            items.append(
                {
                    "id": f"epi_{i}",
                    "gold": "ACT",
                    "hypotheses": hyps,
                    "questions": qs,
                    "relevant_slice_vars": rel_vars,
                    "contested": False,
                    "missing": (),
                }
            )
        elif kind == "ASK":
            # High risk, balanced posterior, informative question
            w_shift = rng.uniform(0.0, 0.25)
            hyps = (
                EpistemicHypothesis("h_thread", "multithread", 0.2, frozenset({"concurrency"}), {"thread_lock": 0.1, "proc_lock": 12.0}),
                EpistemicHypothesis("h_proc", "multiprocess", 0.2 + w_shift, frozenset({"concurrency"}), {"thread_lock": 12.0, "proc_lock": 0.1}),
            )
            qs = (
                ClarifyingQuestion(
                    "q_conc",
                    "Does deployment use multiple threads or separate worker processes?",
                    "config",
                    {
                        "threads": {"h_thread": 0.96, "h_proc": 0.04},
                        "processes": {"h_thread": 0.04, "h_proc": 0.96},
                    },
                    base_cost=0.35,
                ),
            )
            items.append(
                {
                    "id": f"epi_{i}",
                    "gold": "ASK",
                    "hypotheses": hyps,
                    "questions": qs,
                    "relevant_slice_vars": frozenset({"concurrency"}),
                    "contested": False,
                    "missing": (),
                }
            )
        else:
            # ABSTAIN: either contested/vacuous or high risk with uninformative/expensive questions
            if i % 2 == 0:
                items.append(
                    {
                        "id": f"epi_{i}",
                        "gold": "ABSTAIN",
                        "hypotheses": (),
                        "questions": (),
                        "relevant_slice_vars": frozenset({"env"}),
                        "contested": True,
                        "missing": (f"missing_env_var_{i}",),
                    }
                )
            else:
                hyps = (
                    EpistemicHypothesis("h0", "unknown_a", 0.3, frozenset({"ext"}), {"act_a": 0.2, "act_b": 10.0}, (f"missing_doc_{i}",)),
                    EpistemicHypothesis("h1", "unknown_b", 0.35, frozenset({"ext"}), {"act_a": 10.0, "act_b": 0.2}, (f"missing_doc_{i}",)),
                )
                # Question cannot distinguish h0 vs h1 (DeltaH ~ 0, VoI ~ 0) -> ABSTAIN
                qs = (
                    ClarifyingQuestion(
                        "q_useless",
                        "Uninformative?",
                        "other",
                        {"yes": {"h0": 0.5, "h1": 0.5}, "no": {"h0": 0.5, "h1": 0.5}},
                        base_cost=0.5,
                    ),
                )
                items.append(
                    {
                        "id": f"epi_{i}",
                        "gold": "ABSTAIN",
                        "hypotheses": hyps,
                        "questions": qs,
                        "relevant_slice_vars": frozenset({"ext"}),
                        "contested": False,
                        "missing": (f"missing_doc_{i}",),
                    }
                )
    return items


# ---------------------------------------------------------------------------
# Variant Evaluation Runner
# ---------------------------------------------------------------------------


def evaluate_variant(
    variant_id: str,
    cfg: S31AblationConfig,
    gen_tasks: Sequence[tuple[VerifiedProofSubgraph, RegisterConstraints]],
    trap_tasks: Sequence[VerifiedProofSubgraph],
    ifeval_items: Sequence[Mapping[str, Any]],
    epi_items: Sequence[Mapping[str, Any]],
    *,
    s26_lm: Any = None,
) -> dict[str, Any]:
    realizer = ReversibleCCGChartRealizer(
        s26_lm=s26_lm,
        enable_rst_planner=cfg.enable_rst_planner,
        enable_infinigram_rerank=cfg.enable_infinigram_rerank,
    )
    parser = InducedCCGPragmaticParser()
    compiler = LinearHTNCompiler()
    gate = EpistemicGate(enable_voi_gate=cfg.enable_voi_gate)

    # 1. Generation + Traps
    hallucinations = 0
    rt_passes = 0
    totality_passes = 0
    constraint_passes = 0
    bpb_vals: list[float] = []
    lat_vals: list[float] = []
    rt_flags: list[float] = []

    for subg, reg in gen_tasks:
        res = realizer.realize(subg, reg)
        if res.ungrounded_claims:
            hallucinations += 1
        if res.roundtrip_verified:
            rt_passes += 1
            rt_flags.append(1.0)
        else:
            rt_flags.append(0.0)
        if bool(res.text.strip()):
            totality_passes += 1
        if res.constraints_satisfied:
            constraint_passes += 1
        bpb_vals.append(res.bpb_score)
        lat_vals.append(res.latency_ms)

    trap_passes = 0
    for trap in trap_tasks:
        res = realizer.realize(trap)
        if res.roundtrip_verified and not res.ungrounded_claims and bool(res.text.strip()):
            trap_passes += 1

    # 2. Compound Instruction Following + ILL HTN DAG
    ifeval_ok: list[float] = []
    ill_valid_count = 0
    for item in ifeval_items:
        sdrs = parser.parse(item["prompt"])
        dag = compiler.compile(sdrs)
        if dag.ill_type_valid:
            ill_valid_count += 1
        parsed_preds = [a.predicate for a in sdrs.acts if a.act_type != "POLICY_OVERRIDE"]
        preds_ok = all(p in parsed_preds for p in item["expected_predicates"])
        ec = item["expected_constraints"]
        cons_ok = True
        if "tone" in ec and sdrs.register.tone != ec["tone"]:
            cons_ok = False
        if "bullet_count" in ec and sdrs.register.bullet_count != ec["bullet_count"]:
            cons_ok = False
        if "max_words" in ec and sdrs.register.max_words != ec["max_words"]:
            cons_ok = False
        if "required_sections" in ec and sdrs.register.required_sections != ec["required_sections"]:
            cons_ok = False
        if "no_jargon" in ec and sdrs.register.no_jargon != ec["no_jargon"]:
            cons_ok = False
        if ec.get("ask_override") and sdrs.policy_overrides.get("ask_cost_multiplier", 1.0) >= 1.0:
            cons_ok = False
        if ec.get("no_ask_override") and sdrs.policy_overrides.get("ask_cost_multiplier", 1.0) <= 1.0:
            cons_ok = False
        ifeval_ok.append(1.0 if (preds_ok and cons_ok and dag.ill_type_valid) else 0.0)

    # 3. Epistemic Calibration (ACT / ASK / ABSTAIN)
    epi_ok: list[float] = []
    epi_confs: list[float] = []
    ask_continuations_ok = 0
    ask_total = 0
    abstain_citations_ok = 0
    abstain_total = 0

    for item in epi_items:
        dec = gate.evaluate(
            item["hypotheses"],
            item["questions"],
            relevant_slice_vars=item["relevant_slice_vars"],
            contested_or_vacuous=item["contested"],
            missing_evidence=item["missing"],
        )
        ok = 1.0 if dec.decision == item["gold"] else 0.0
        epi_ok.append(ok)
        epi_confs.append(dec.confidence)
        if dec.decision == "ASK":
            ask_total += 1
            if dec.continuation is not None and len(dec.continuation.state_sha256) == 64:
                resumed = gate.resume_continuation(dec.continuation, {"concurrency": "threads"})
                if resumed["resumed"]:
                    ask_continuations_ok += 1
        elif dec.decision == "ABSTAIN":
            abstain_total += 1
            if dec.missing_evidence:
                abstain_citations_ok += 1

    ece = compute_ece(epi_confs, epi_ok, n_bins=10)
    n_gen = max(1, len(gen_tasks))
    n_trap = max(1, len(trap_tasks))

    return {
        "variant_id": variant_id,
        "generation": {
            "n_tasks": len(gen_tasks),
            "n_traps": len(trap_tasks),
            "ungrounded_hallucination_rate": round(float(hallucinations) / float(n_gen), 6),
            "roundtrip_pass_rate": round(float(rt_passes) / float(n_gen), 6),
            "totality_rate": round(float(totality_passes) / float(n_gen), 6),
            "constraint_satisfaction_rate": round(float(constraint_passes) / float(n_gen), 6),
            "trap_pass_rate": round(float(trap_passes) / float(n_trap), 6),
            "mean_bpb": bootstrap_ci95(bpb_vals)["mean"],
            "bpb_ci95": [bootstrap_ci95(bpb_vals)["ci95_low"], bootstrap_ci95(bpb_vals)["ci95_high"]],
            "mean_latency_ms": round(sum(lat_vals) / float(n_gen), 3),
            "p95_latency_ms": round(sorted(lat_vals)[min(len(lat_vals) - 1, int(0.95 * len(lat_vals)))], 3),
        },
        "instruction_following": {
            "n_items": len(ifeval_items),
            "accuracy": bootstrap_ci95(ifeval_ok)["mean"],
            "ci95": [bootstrap_ci95(ifeval_ok)["ci95_low"], bootstrap_ci95(ifeval_ok)["ci95_high"]],
            "ill_type_valid_rate": round(float(ill_valid_count) / float(max(1, len(ifeval_items))), 6),
        },
        "epistemic_calibration": {
            "n_items": len(epi_items),
            "accuracy": bootstrap_ci95(epi_ok)["mean"],
            "ci95": [bootstrap_ci95(epi_ok)["ci95_low"], bootstrap_ci95(epi_ok)["ci95_high"]],
            "ece": ece,
            "ask_continuation_rate": round(float(ask_continuations_ok) / float(max(1, ask_total)), 6) if ask_total else 1.0,
            "abstain_citation_rate": round(float(abstain_citations_ok) / float(max(1, abstain_total)), 6) if abstain_total else 1.0,
        },
        "_raw": {
            "bpb_vals": bpb_vals,
            "ifeval_ok": ifeval_ok,
            "epi_ok": epi_ok,
        },
    }


# ---------------------------------------------------------------------------
# Report Generation & Gate Evaluation
# ---------------------------------------------------------------------------


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    full = summary["variants"]["s31_full"]
    g = full["generation"]
    inst = full["instruction_following"]
    epi = full["epistemic_calibration"]
    gates = summary["gates"]

    lines = [
        "# Stage S31: Truth-Locked Reversible CCG/RST Generator & Linear-Logic HTN Intent Compiler",
        "",
        f"- **Stage / Protocol:** `{summary['stage_id']}` / `{summary['protocol_version']}`",
        f"- **Mode:** `{'offline-smoke' if summary['offline_smoke'] else 'full-benchmark'}`",
        f"- **Platform:** `{summary['environment']['platform']}` (`Python {summary['environment']['python_version']}`)",
        f"- **S26 `.cvm2` LM Loaded:** `{summary['environment']['s26_cvm2_loaded']}`",
        f"- **AST Isolation Audit:** `{summary['audits']['ast_isolation']['files_scanned']}` files scanned, `{summary['audits']['ast_isolation']['violation_count']}` forbidden imports (`clean={summary['audits']['ast_isolation']['clean']}`)",
        f"- **Frozen `.dcrystal` SHA-256:** `{summary['audits']['vault_sha256']['actual_sha256']}` (`matches={summary['audits']['vault_sha256']['matches']}`)",
        f"- **Memory Telemetry:** Peak OS RSS `{summary['memory']['peak_rss_mb']} MB`, Live OS RSS `{summary['memory']['rss_mb']} MB`, `tracemalloc` Peak `{summary['memory']['tracemalloc_peak_mb']} MB`",
        "",
        "## 1. Preregistered Stage S31 Gates (Zero Weakening)",
        "",
        "| Gate | Target | Observed (`s31_full`) | Status |",
        "|---|---|---:|---|",
        f"| `G1_zero_ungrounded_hallucination` | `0.00%` hallucination, `100.0%` RT + totality | `{g['ungrounded_hallucination_rate'] * 100:.2f}%` / `{g['roundtrip_pass_rate'] * 100:.1f}%` RT | `{'PASS' if gates['G1_zero_ungrounded_hallucination'] else 'FAIL'}` |",
        f"| `G2_instruction_following` | `>= 85.0%` compound + ILL DAG | `{inst['accuracy'] * 100:.2f}%` (`ILL={inst['ill_type_valid_rate'] * 100:.1f}%`) | `{'PASS' if gates['G2_instruction_following'] else 'FAIL'}` |",
        f"| `G3_epistemic_calibration` | `>= 85.0%` acc & `ECE <= 0.035` | `{epi['accuracy'] * 100:.2f}%` (`ECE={epi['ece']:.4f}`) | `{'PASS' if gates['G3_epistemic_calibration'] else 'FAIL'}` |",
        f"| `G4_fluency_and_ablations` | `s31_full` beats ablations & `< 100 ms` | `{g['mean_bpb']:.4f} bpb`, `{g['mean_latency_ms']:.2f} ms` | `{'PASS' if gates['G4_fluency_and_ablations'] else 'FAIL'}` |",
        f"| `G5_integrity_and_parity` | `0` AST violations, `.dcrystal` intact | `clean={summary['audits']['ast_isolation']['clean']}` | `{'PASS' if gates['G5_integrity_and_parity'] else 'FAIL'}` |",
        "",
        "## 2. Controlled Ablation Matrix",
        "",
        "| Variant | Hallucination | RT Pass | Mean BPB | Latency (ms) | IFEval+HTN | Epistemic Acc | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vid, v in summary["variants"].items():
        vg = v["generation"]
        vi = v["instruction_following"]
        ve = v["epistemic_calibration"]
        lines.append(
            f"| `{vid}` | `{vg['ungrounded_hallucination_rate'] * 100:.2f}%` | `{vg['roundtrip_pass_rate'] * 100:.1f}%` | "
            f"`{vg['mean_bpb']:.4f}` | `{vg['mean_latency_ms']:.2f}` | `{vi['accuracy'] * 100:.2f}%` | "
            f"`{ve['accuracy'] * 100:.2f}%` | `{ve['ece']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Bootstrap Deltas (`s31_full` vs. Ablations)",
            "",
            f"- **Fluency Gain vs `no_rst_planner` (BPB reduction):** `{summary['paired_deltas']['bpb_gain_vs_no_rst']['delta_mean']:.4f}` bpb (95% CI `[{summary['paired_deltas']['bpb_gain_vs_no_rst']['ci95_low']:.4f}, {summary['paired_deltas']['bpb_gain_vs_no_rst']['ci95_high']:.4f}]`)",
            f"- **Epistemic Gain vs `no_voi_gate`:** `+{summary['paired_deltas']['epi_gain_vs_no_voi']['delta_mean'] * 100:.2f}pp` (95% CI `[{summary['paired_deltas']['epi_gain_vs_no_voi']['ci95_low'] * 100:.2f}, {summary['paired_deltas']['epi_gain_vs_no_voi']['ci95_high'] * 100:.2f}]pp`)",
            "",
        ]
    )
    return "\n".join(lines)


def run_s31_experiment(*, offline_smoke: bool = False) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()

    s26_lm = None
    s26_loaded = False
    if not offline_smoke and DEFAULT_S26_CVM2_PATH.exists():
        try:
            s26_lm = InfinigramCTWv2LM.from_cvm2(DEFAULT_S26_CVM2_PATH)
            s26_loaded = True
        except Exception:
            s26_lm = None

    if offline_smoke:
        gen_tasks, trap_tasks = build_generation_benchmark(n_tasks=24, n_traps=12)
        ifeval_items = build_ifeval_compound_benchmark(n_items=20)
        epi_items = build_epistemic_benchmark(n_items=24)
    else:
        gen_tasks, trap_tasks = build_generation_benchmark(n_tasks=120, n_traps=60)
        ifeval_items = build_ifeval_compound_benchmark(n_items=72)
        epi_items = build_epistemic_benchmark(n_items=96)

    raw_by_var: dict[str, dict[str, Any]] = {}
    variants_out: dict[str, Any] = {}
    for vid, cfg in REQUIRED_S31_VARIANTS:
        res = evaluate_variant(
            vid, cfg, gen_tasks, trap_tasks, ifeval_items, epi_items, s26_lm=s26_lm
        )
        raw_by_var[vid] = res.pop("_raw")
        variants_out[vid] = res

    # Paired bootstrap deltas
    bpb_full = raw_by_var["s31_full"]["bpb_vals"]
    bpb_no_rst = raw_by_var["no_rst_planner"]["bpb_vals"]
    bpb_gain = paired_bootstrap_delta_ci(
        [b - f for b, f in zip(bpb_no_rst, bpb_full)],
        [0.0] * len(bpb_full),
    )
    epi_gain = paired_bootstrap_delta_ci(
        raw_by_var["s31_full"]["epi_ok"],
        raw_by_var["no_voi_gate"]["epi_ok"],
    )

    ast_audit = audit_s31_isolation()
    vault_audit = verify_vault_sha256(REPO_ROOT)

    full = variants_out["s31_full"]
    g = full["generation"]
    inst = full["instruction_following"]
    epi = full["epistemic_calibration"]

    gates = {
        "G1_zero_ungrounded_hallucination": (
            g["ungrounded_hallucination_rate"] == 0.0
            and g["roundtrip_pass_rate"] == 1.0
            and g["totality_rate"] == 1.0
            and g["trap_pass_rate"] == 1.0
        ),
        "G2_instruction_following": inst["accuracy"] >= 0.85,
        "G3_epistemic_calibration": epi["accuracy"] >= 0.85 and epi["ece"] <= 0.035,
        "G4_fluency_and_ablations": (
            g["mean_bpb"] <= variants_out["no_rst_planner"]["generation"]["mean_bpb"]
            and g["mean_bpb"] <= variants_out["no_infinigram_rerank"]["generation"]["mean_bpb"]
            and epi["accuracy"] > variants_out["no_voi_gate"]["epistemic_calibration"]["accuracy"]
            and g["mean_latency_ms"] < 100.0
        ),
        "G5_integrity_and_parity": bool(ast_audit["clean"] and vault_audit["matches"]),
    }

    gc.collect()
    mem = measure_os_memory_mb()
    _curr_tm, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem["tracemalloc_peak_mb"] = round(float(peak_tm) / (1024.0 * 1024.0), 3)

    summary: dict[str, Any] = {
        "stage_id": S31_STAGE_ID,
        "protocol_version": S31_PROTOCOL_VERSION,
        "offline_smoke": bool(offline_smoke),
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "s26_cvm2_loaded": s26_loaded,
        },
        "memory": mem,
        "audits": {
            "ast_isolation": ast_audit,
            "vault_sha256": vault_audit,
        },
        "variants": variants_out,
        "paired_deltas": {
            "bpb_gain_vs_no_rst": bpb_gain,
            "epi_gain_vs_no_voi": epi_gain,
        },
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_DIR / "s31_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_md = render_markdown_report(summary)
    report_path = REPORTS_DIR / "s31_research_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    DOCS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_REPORT_PATH.write_text(report_md, encoding="utf-8")

    summary["report_sha256"] = sha256_file_streaming(report_path)
    summary["docs_report_sha256"] = sha256_file_streaming(DOCS_REPORT_PATH)
    summary["report_parity"] = summary["report_sha256"] == summary["docs_report_sha256"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage S31 Truth-Locked Dialogue & Intent Compiler")
    ap.add_argument("--offline-smoke", action="store_true", help="Run fast offline smoke evaluation")
    args = ap.parse_args(list(argv) if argv is not None else None)
    summary = run_s31_experiment(offline_smoke=bool(args.offline_smoke))
    print(
        json.dumps(
            {
                "stage_id": summary["stage_id"],
                "all_gates_pass": summary["all_gates_pass"],
                "gates": summary["gates"],
                "report_parity": summary["report_parity"],
            },
            indent=2,
        )
    )
    return 0 if summary["all_gates_pass"] and summary["report_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
