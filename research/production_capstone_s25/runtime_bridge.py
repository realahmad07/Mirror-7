"""Stage S25: Production Unified Non-Neural CPU-Native Runtime Bridge.

Lazily unites Mirror 7's verified CPU-native organs into a single thread-safe,
memory-bounded (< 256 MB RSS & tracemalloc) production runtime:
  - S15     : SemanticNaturalLogicEngine (grounded extractive QA + abstention)
  - S16/S22 : ContrastiveChoiceDeltaCOPASolver & S22DiscourseWinoSolver
  - S17     : SuffixArrayInfiniGramLM / zero-mmap adapter (+ offline byte LM)
  - S18/S23 : DisagreementGuidedSynthesizer (sandboxed Python synthesis)
  - S19     : StructuredMemoryS19Solver (bi-temporal memory & abstention)
  - S20/S23 : ObjectCentricArcSolver (object-centric ARC-AGI visual solver)
  - S24     : HashChainedExperienceLedger & NonDestructivePromotionGate
  - S21     : Mirror7UnifiedCPUAgent (unified modality router & thresholds)

Pure Python 3.11+ stdlib + read-only Mirror 7 organs only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    EXPECTED_DCRYSTAL_SHA256,
    MEMORY_CEILING_MB,
    REPO_ROOT,
    S25_PROTOCOL_VERSION,
    S25_STAGE_ID,
    get_memory_snapshot,
    verify_dcrystal_integrity,
)

PRODUCTION_MODALITIES: tuple[str, ...] = (
    "extractive_qa",
    "causal_choice",
    "coref",
    "lm_score",
    "long_memory_qa",
    "program_synthesis",
    "arc_grid",
    "continual_status",
)

ORGAN_MANIFEST: tuple[dict[str, Any], ...] = (
    {
        "organ_id": "S15",
        "name": "SemanticNaturalLogicEngine",
        "modality": "extractive_qa",
        "module": "research.semantic_logic_s15.engine",
        "capabilities": ["grounded_extractive_qa", "evidence_citations", "calibrated_abstention"],
    },
    {
        "organ_id": "S16/S22",
        "name": "ContrastiveChoiceDeltaCOPASolver & S22DiscourseWinoSolver",
        "modality": "causal_choice / coref",
        "module": "research.cross_organ_fusion_s22",
        "capabilities": ["commonsense_causal_choice", "discourse_entity_state_coref"],
    },
    {
        "organ_id": "S17",
        "name": "SuffixArrayInfiniGramLM",
        "modality": "lm_score",
        "module": "research.suffix_lm_s17",
        "capabilities": ["infinigram_conditional_logp", "bits_per_byte", "offline_byte_lm_fallback"],
    },
    {
        "organ_id": "S18/S23",
        "name": "DisagreementGuidedSynthesizer",
        "modality": "program_synthesis",
        "module": "research.disambiguated_synthesis_arc_s23.synthesis_disambiguator",
        "capabilities": ["sandboxed_python_synthesis", "disagreement_tournament", "stitch_abstractions"],
    },
    {
        "organ_id": "S19",
        "name": "StructuredMemoryS19Solver",
        "modality": "long_memory_qa",
        "module": "research.structured_memory_s19.solver",
        "capabilities": ["bitemporal_supersession", "multi_session_citations", "calibrated_abstention"],
    },
    {
        "organ_id": "S20/S23",
        "name": "ObjectCentricArcSolver",
        "modality": "arc_grid",
        "module": "research.disambiguated_synthesis_arc_s23.object_arc_solver",
        "capabilities": ["object_centric_grid_transform", "subpanel_algebra", "rdc_zero_pixel_error"],
    },
    {
        "organ_id": "S24",
        "name": "HashChainedExperienceLedger & NonDestructivePromotionGate",
        "modality": "continual_status",
        "module": "research.continual_wake_sleep_s24",
        "capabilities": ["hash_chained_ledger", "zero_forgetting_promotion_gate", "poison_quarantine"],
    },
    {
        "organ_id": "S21",
        "name": "Mirror7UnifiedCPUAgent",
        "modality": "router",
        "module": "research.unified_agent_s21.router",
        "capabilities": ["multi_modal_routing", "global_epistemic_abstention"],
    },
)


def _clamp01(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _format_citations(evidence_ids: tuple[str, ...] | list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in evidence_ids:
        token = str(raw).strip()
        if not token:
            continue
        formatted = token if (token.startswith("[") and token.endswith("]")) else f"[{token}]"
        if formatted not in seen:
            seen.add(formatted)
            out.append(formatted)
    return out


def _compute_replay_hash(
    *,
    query_id: str,
    modality: str,
    organ: str,
    answer: Any,
    abstained: bool,
    abstention_reason: str,
    confidence: float,
    citations: list[str],
) -> str:
    canonical = json.dumps(
        {
            "query_id": query_id,
            "modality": modality,
            "organ": organ,
            "answer": answer,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "confidence": round(confidence, 6),
            "citations": citations,
        },
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProductionAskResponse:
    """Structured JSON-serializable response returned by Mirror 7 S25 runtime."""

    ok: bool
    query_id: str
    modality: str
    organ: str
    answer: Any
    abstained: bool
    abstention_reason: str
    confidence: float
    citations: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    deterministic_replay_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "query_id": self.query_id,
            "modality": self.modality,
            "organ": self.organ,
            "answer": self.answer,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "confidence": round(self.confidence, 6),
            "citations": list(self.citations),
            "latency_ms": round(self.latency_ms, 3),
            "deterministic_replay_hash": self.deterministic_replay_hash,
            "metadata": dict(self.metadata),
        }


def detect_production_modality(payload: Mapping[str, Any]) -> str:
    """Deterministically detect target modality from a JSON request payload."""
    explicit = str(payload.get("modality", "auto") or "auto").strip().lower()
    if explicit and explicit != "auto":
        if explicit in PRODUCTION_MODALITIES:
            return explicit
        return "unknown"
    if payload.get("continual_action") is not None or payload.get("ledger_action") is not None:
        return "continual_status"
    if payload.get("arc_task") is not None:
        return "arc_grid"
    if payload.get("synthesis_task") is not None:
        return "program_synthesis"
    if payload.get("sessions"):
        return "long_memory_qa"
    coref_sentence = str(payload.get("coref_sentence", "") or "")
    choices = payload.get("choices") or ()
    if coref_sentence and "_" in coref_sentence and len(choices) == 2:
        return "coref"
    if payload.get("premise") and len(choices) >= 2:
        return "causal_choice"
    if payload.get("lm_text") or (payload.get("premise") and payload.get("continuation")):
        return "lm_score"
    if (payload.get("question") or payload.get("prompt")) and payload.get("sentences"):
        return "extractive_qa"
    return "unknown"


def _external_cache_probe(repo_root: Path | None = None) -> dict[str, Any]:
    """Check presence of optional gitignored .external_eval_cache without loading it."""
    root = repo_root or REPO_ROOT
    cache_root = root / ".external_eval_cache"
    return {
        "cache_root_exists": cache_root.exists(),
        "s16_kb_exists": (cache_root / "s16_commonsense" / "event_kb_v1.sqlite").exists(),
        "s17_index_exists": (cache_root / "s17_suffix_lm" / "index_v1" / "meta.json").exists(),
    }


def get_production_runtime_status(
    runtime: Mirror7ProductionNonNeuralRuntime | None = None,
    *,
    include_vault_hash: bool = True,
) -> dict[str, Any]:
    """Zero-eager-load status manifest for CLI and GET /api/non_neural/status."""
    mem = get_memory_snapshot()
    trace_cur_mb = 0.0
    trace_peak_mb = 0.0
    if tracemalloc.is_tracing():
        cur_b, peak_b = tracemalloc.get_traced_memory()
        trace_cur_mb = round(cur_b / (1024.0 * 1024.0), 3)
        trace_peak_mb = round(peak_b / (1024.0 * 1024.0), 3)

    vault_info: dict[str, Any]
    if include_vault_hash:
        vault_info = verify_dcrystal_integrity()
    else:
        vp = REPO_ROOT / "restorevalutecrytaled" / "mirror_crystal_all_datasets.dcrystal"
        vault_info = {
            "exists": vp.exists(),
            "path": "restorevalutecrytaled/mirror_crystal_all_datasets.dcrystal",
            "expected_sha256": EXPECTED_DCRYSTAL_SHA256,
            "verified": None,
        }

    return {
        "ok": True,
        "stage": S25_STAGE_ID,
        "protocol_version": S25_PROTOCOL_VERSION,
        "cpu_native": True,
        "zero_gpu": True,
        "zero_pretrained_llm": True,
        "zero_external_ai_api": True,
        "zero_neural_training": True,
        "lazy_loading": True,
        "offline_mode": bool(runtime.offline_mode) if runtime is not None else False,
        "loaded_organs": list(runtime.loaded_organs) if runtime is not None else [],
        "queries_served": int(runtime.queries_served) if runtime is not None else 0,
        "supported_modalities": list(PRODUCTION_MODALITIES),
        "organ_manifest": [dict(m) for m in ORGAN_MANIFEST],
        "external_cache": _external_cache_probe(),
        "vault_integrity": vault_info,
        "memory": {
            "current_rss_mb": mem["current_rss_mb"],
            "peak_process_rss_mb": mem["peak_process_rss_mb"],
            "peak_private_commit_mb": mem["peak_private_commit_mb"],
            "current_tracemalloc_mb": trace_cur_mb,
            "peak_tracemalloc_mb": trace_peak_mb,
            "ceiling_mb": MEMORY_CEILING_MB,
        },
    }


class Mirror7ProductionNonNeuralRuntime:
    """Thread-safe, lazily-loaded production runtime uniting Mirror 7 S15-S24 organs."""

    def __init__(
        self,
        *,
        offline_mode: bool = False,
        ledger_db_path: str = ":memory:",
        s23_synth_oe_max_evals: int = 1200,
        s23_arc_max_evals: int = 320,
    ) -> None:
        self._offline_mode = bool(offline_mode)
        self._ledger_db_path = str(ledger_db_path)
        self._s23_synth_oe_max_evals = int(s23_synth_oe_max_evals)
        self._s23_arc_max_evals = int(s23_arc_max_evals)
        self._lock = threading.RLock()
        self._organs: dict[str, Any] = {}
        self._loaded_order: list[str] = []
        self._queries_served: int = 0

    @property
    def offline_mode(self) -> bool:
        return self._offline_mode

    @property
    def loaded_organs(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._loaded_order)

    @property
    def queries_served(self) -> int:
        with self._lock:
            return self._queries_served

    def _register(self, key: str, obj: Any) -> Any:
        self._organs[key] = obj
        if key not in self._loaded_order:
            self._loaded_order.append(key)
        return obj

    def status(self, *, include_vault_hash: bool = True) -> dict[str, Any]:
        """Return runtime status without eagerly initializing any organ or cache."""
        return get_production_runtime_status(self, include_vault_hash=include_vault_hash)

    def close(self) -> None:
        """Cleanly release all lazily opened SQLite, mmap, or organ handles."""
        with self._lock:
            for key in list(self._organs.keys()):
                obj = self._organs.pop(key)
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            self._loaded_order.clear()

    # ------------------------------------------------------------------
    # Lazy Organ Loaders (strictly on first use)
    # ------------------------------------------------------------------

    def _get_s21_router(self) -> Any:
        if "S21_ROUTER" in self._organs:
            return self._organs["S21_ROUTER"]
        from research.unified_agent_s21.router import Mirror7UnifiedCPUAgent

        router = Mirror7UnifiedCPUAgent(
            offline_mode=self._offline_mode,
            s20_max_evals=self._s23_arc_max_evals,
        )
        return self._register("S21_ROUTER", router)

    def _get_s16_kb(self) -> Any | None:
        if "S16_KB" in self._organs:
            return self._organs["S16_KB"]
        if self._offline_mode:
            return self._register("S16_KB", None)
        from research.event_commonsense_s16.contracts import DEFAULT_KB_SQLITE_PATH
        from research.event_commonsense_s16.event_kb import EventualityKB

        if Path(DEFAULT_KB_SQLITE_PATH).exists():
            kb = EventualityKB(DEFAULT_KB_SQLITE_PATH)
            return self._register("S16_KB", kb)
        return self._register("S16_KB", None)

    def _get_s22_copa(self) -> Any:
        if "S22_COPA" in self._organs:
            return self._organs["S22_COPA"]
        from research.cross_organ_fusion_s22.contracts import S22AblationConfig
        from research.cross_organ_fusion_s22.mirrored_copa import ContrastiveChoiceDeltaCOPASolver

        kb = self._get_s16_kb()
        cfg = S22AblationConfig(
            enable_cross_organ_kb=kb is not None,
            enable_choice_delta=True,
            enable_discourse_binder=True,
            enable_s15_memory_hook=False,
        )
        solver = ContrastiveChoiceDeltaCOPASolver(event_kb=kb, ablation=cfg)
        solver.freeze()
        return self._register("S22_COPA", solver)

    def _get_s22_wino(self) -> Any:
        if "S22_WINO" in self._organs:
            return self._organs["S22_WINO"]
        from research.cross_organ_fusion_s22.contracts import S22AblationConfig
        from research.cross_organ_fusion_s22.discourse_binder import S22DiscourseWinoSolver

        kb = self._get_s16_kb()
        cfg = S22AblationConfig(
            enable_cross_organ_kb=kb is not None,
            enable_choice_delta=True,
            enable_discourse_binder=True,
            enable_s15_memory_hook=False,
        )
        solver = S22DiscourseWinoSolver(event_kb=kb, ablation=cfg)
        solver.freeze()
        return self._register("S22_WINO", solver)

    def _get_s23_synthesizer(self) -> Any:
        if "S23_SYNTH" in self._organs:
            return self._organs["S23_SYNTH"]
        from research.disambiguated_synthesis_arc_s23.synthesis_disambiguator import (
            DisagreementGuidedSynthesizer,
        )

        synth = DisagreementGuidedSynthesizer(
            enable_disagreement_tournament=True,
            enable_expanded_schemas=True,
            max_pool_k=16,
            skill_eval_budget=240,
            stitch_eval_budget=200,
            oe_max_evals=self._s23_synth_oe_max_evals,
        )
        return self._register("S23_SYNTH", synth)

    def _get_s23_arc_solver(self) -> Any:
        if "S23_ARC" in self._organs:
            return self._organs["S23_ARC"]
        from research.disambiguated_synthesis_arc_s23.object_arc_solver import (
            ObjectArcConfig,
            ObjectCentricArcSolver,
        )

        cfg = ObjectArcConfig(
            name="s25_prod_arc",
            use_object_subpanel_combinators=True,
            use_lifted_wake_sleep=False,
            use_oe_egraph=True,
            use_resonator_ranking=True,
            max_depth=2,
            max_evals=self._s23_arc_max_evals,
        )
        solver = ObjectCentricArcSolver(config=cfg)
        return self._register("S23_ARC", solver)

    def _get_s24_ledger(self) -> Any:
        if "S24_LEDGER" in self._organs:
            return self._organs["S24_LEDGER"]
        from research.continual_wake_sleep_s24.experience_ledger import (
            HashChainedExperienceLedger,
        )

        ledger = HashChainedExperienceLedger(db_path=self._ledger_db_path)
        return self._register("S24_LEDGER", ledger)

    # ------------------------------------------------------------------
    # Unified Production Ask API
    # ------------------------------------------------------------------

    def ask(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Dispatch a multi-modal request to the verified CPU-native organ."""
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be a JSON object")
        t0 = time.perf_counter()
        query_id = str(payload.get("query_id") or f"s25_q_{self._queries_served + 1}")
        modality = detect_production_modality(payload)

        with self._lock:
            self._queries_served += 1
            if modality == "extractive_qa":
                resp = self._handle_extractive_qa(query_id, payload, t0)
            elif modality == "causal_choice":
                resp = self._handle_causal_choice(query_id, payload, t0)
            elif modality == "coref":
                resp = self._handle_coref(query_id, payload, t0)
            elif modality == "lm_score":
                resp = self._handle_lm_score(query_id, payload, t0)
            elif modality == "long_memory_qa":
                resp = self._handle_long_memory_qa(query_id, payload, t0)
            elif modality == "program_synthesis":
                resp = self._handle_program_synthesis(query_id, payload, t0)
            elif modality == "arc_grid":
                resp = self._handle_arc_grid(query_id, payload, t0)
            elif modality == "continual_status":
                resp = self._handle_continual_status(query_id, payload, t0)
            else:
                resp = self._build_response(
                    query_id=query_id,
                    modality="unknown",
                    organ="S21",
                    answer=None,
                    abstained=True,
                    abstention_reason="unroutable_or_empty_payload",
                    confidence=0.0,
                    evidence_ids=(),
                    t0=t0,
                    metadata={"supported_modalities": list(PRODUCTION_MODALITIES)},
                )
        return resp.to_dict()

    def _build_response(
        self,
        *,
        query_id: str,
        modality: str,
        organ: str,
        answer: Any,
        abstained: bool,
        abstention_reason: str,
        confidence: float,
        evidence_ids: tuple[str, ...] | list[str],
        t0: float,
        metadata: dict[str, Any] | None = None,
    ) -> ProductionAskResponse:
        conf = _clamp01(confidence)
        citations = _format_citations(evidence_ids)
        replay_hash = _compute_replay_hash(
            query_id=query_id,
            modality=modality,
            organ=organ,
            answer=answer,
            abstained=abstained,
            abstention_reason=abstention_reason,
            confidence=conf,
            citations=citations,
        )
        return ProductionAskResponse(
            ok=True,
            query_id=query_id,
            modality=modality,
            organ=organ,
            answer=answer,
            abstained=abstained,
            abstention_reason=abstention_reason,
            confidence=conf,
            citations=citations,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            deterministic_replay_hash=replay_hash,
            metadata=metadata or {},
        )

    def _handle_extractive_qa(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.unified_agent_s21.router import UnifiedQuery

        question = str(payload.get("question") or payload.get("prompt") or "")
        raw_sents = payload.get("sentences") or ()
        sentences = tuple(str(s) for s in raw_sents)
        threshold = payload.get("abstain_threshold")
        router = self._get_s21_router()
        u_resp = router.route_and_answer(
            UnifiedQuery(
                query_id=query_id,
                modality="extractive_qa",
                question=question,
                sentences=sentences,
                abstain_threshold=float(threshold) if threshold is not None else None,
            )
        )
        return self._build_response(
            query_id=query_id,
            modality="extractive_qa",
            organ="S15",
            answer=u_resp.answer,
            abstained=u_resp.abstained,
            abstention_reason=u_resp.abstention_reason,
            confidence=u_resp.confidence,
            evidence_ids=u_resp.evidence_ids,
            t0=t0,
            metadata=dict(u_resp.organ_metadata),
        )

    def _handle_causal_choice(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.open_world.contracts import OpenWorldObservation

        premise = str(payload.get("premise") or "")
        choices = tuple(str(c) for c in (payload.get("choices") or ()))
        direction = str(payload.get("relation_direction") or "effect").strip().lower()
        if direction not in ("cause", "effect"):
            direction = "effect"
        threshold = float(payload.get("abstain_threshold", 0.505))

        if not premise.strip() or len(choices) < 2:
            return self._build_response(
                query_id=query_id,
                modality="causal_choice",
                organ="S16/S22",
                answer=None,
                abstained=True,
                abstention_reason="insufficient_causal_choices",
                confidence=0.0,
                evidence_ids=(),
                t0=t0,
            )
        if choices[0].strip().lower() == choices[1].strip().lower():
            return self._build_response(
                query_id=query_id,
                modality="causal_choice",
                organ="S16/S22",
                answer=None,
                abstained=True,
                abstention_reason="indistinguishable_choices",
                confidence=0.5,
                evidence_ids=(),
                t0=t0,
            )

        solver = self._get_s22_copa()
        obs = OpenWorldObservation(
            task_id=query_id,
            benchmark_id="s25_prod_copa",
            split="production",
            task_kind="causal_choice",
            prompt_text=premise,
            question_text=f"What was the {direction} of this?",
            candidate_choices=choices,
            relation_direction=direction,
        )
        pred = solver.predict(obs)
        conf = _clamp01(pred.confidence)
        chosen = pred.predicted_answer
        ev_ids = tuple(pred.cited_evidence_ids)
        kb_loaded = self._organs.get("S16_KB") is not None

        # Graceful offline fallback when EventualityKB cache is absent and S22 margin is neutral
        used_offline_lexical = False
        if (not kb_loaded) and (pred.abstained or conf < threshold):
            stops = frozenset(
                {
                    "the", "and", "for", "into", "onto", "with", "from", "that", "this",
                    "was", "were", "his", "her", "she", "him", "off", "out", "over", "under",
                }
            )
            p_toks = {
                t.strip(".,!?;:'\"")
                for t in premise.lower().split()
                if len(t.strip(".,!?;:'\"")) > 2 and t.strip(".,!?;:'\"") not in stops
            }
            scores = [
                len({
                    t.strip(".,!?;:'\"")
                    for t in c.lower().split()
                    if t.strip(".,!?;:'\"") in p_toks
                })
                for c in choices
            ]
            if scores[0] != scores[1]:
                best_idx = 0 if scores[0] > scores[1] else 1
                chosen = choices[best_idx]
                margin = abs(scores[0] - scores[1])
                conf = _clamp01(0.55 + 0.1 * min(4, margin))
                ev_ids = (f"lexical_overlap:choice_{best_idx}",)
                used_offline_lexical = True

        abstained = bool((not used_offline_lexical and pred.abstained) or conf < threshold or not chosen)
        return self._build_response(
            query_id=query_id,
            modality="causal_choice",
            organ="S16/S22",
            answer=None if abstained else chosen,
            abstained=abstained,
            abstention_reason="s22_low_causal_margin" if abstained else "",
            confidence=conf,
            evidence_ids=ev_ids,
            t0=t0,
            metadata={
                "direction": direction,
                "kb_loaded": kb_loaded,
                "offline_lexical_fallback": used_offline_lexical,
            },
        )

    def _handle_coref(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.event_commonsense_s16.winogrande_solver import WinoItem

        sentence = str(payload.get("coref_sentence") or "")
        choices = tuple(str(c) for c in (payload.get("choices") or ()))
        threshold = float(payload.get("abstain_threshold", 0.505))
        if not sentence.strip() or "_" not in sentence or len(choices) != 2:
            return self._build_response(
                query_id=query_id,
                modality="coref",
                organ="S16/S22",
                answer=None,
                abstained=True,
                abstention_reason="malformed_coref_query",
                confidence=0.0,
                evidence_ids=(),
                t0=t0,
            )
        solver = self._get_s22_wino()
        item = WinoItem(
            item_id=query_id,
            twin_group_id=query_id,
            sentence=sentence,
            option1=choices[0],
            option2=choices[1],
        )
        score_diff = float(solver.score_margin(item))
        choice_idx = solver.predict(item)
        conf = _clamp01(1.0 / (1.0 + math.exp(-abs(score_diff))))
        chosen = choices[0] if str(choice_idx) == "1" else choices[1]
        abstained = bool(abs(score_diff) < 1e-6 or conf < threshold)
        return self._build_response(
            query_id=query_id,
            modality="coref",
            organ="S16/S22",
            answer=None if abstained else chosen,
            abstained=abstained,
            abstention_reason="s22_zero_coref_margin" if abstained else "",
            confidence=conf,
            evidence_ids=(f"discourse_binder:opt_{choice_idx}",) if not abstained else (),
            t0=t0,
            metadata={
                "choice_id": str(choice_idx),
                "score_diff": round(score_diff, 6),
                "kb_loaded": self._organs.get("S16_KB") is not None,
            },
        )

    def _handle_lm_score(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.unified_agent_s21.router import UnifiedQuery

        router = self._get_s21_router()
        u_resp = router.route_and_answer(
            UnifiedQuery(
                query_id=query_id,
                modality="lm_score",
                lm_text=str(payload.get("lm_text") or ""),
                premise=str(payload.get("premise") or ""),
                continuation=str(payload.get("continuation") or ""),
                abstain_threshold=(
                    float(payload["abstain_threshold"])
                    if payload.get("abstain_threshold") is not None
                    else None
                ),
            )
        )
        return self._build_response(
            query_id=query_id,
            modality="lm_score",
            organ="S17",
            answer=u_resp.answer,
            abstained=u_resp.abstained,
            abstention_reason=u_resp.abstention_reason,
            confidence=u_resp.confidence,
            evidence_ids=("s17_infinigram_lm",) if not u_resp.abstained else (),
            t0=t0,
            metadata=dict(u_resp.organ_metadata),
        )

    def _handle_long_memory_qa(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.unified_agent_s21.router import UnifiedQuery

        router = self._get_s21_router()
        u_resp = router.route_and_answer(
            UnifiedQuery(
                query_id=query_id,
                modality="long_memory_qa",
                question=str(payload.get("question") or payload.get("prompt") or ""),
                sessions=tuple(payload.get("sessions") or ()),
                question_date=str(payload.get("question_date") or ""),
                abstain_threshold=(
                    float(payload["abstain_threshold"])
                    if payload.get("abstain_threshold") is not None
                    else None
                ),
            )
        )
        return self._build_response(
            query_id=query_id,
            modality="long_memory_qa",
            organ="S19",
            answer=u_resp.answer,
            abstained=u_resp.abstained,
            abstention_reason=u_resp.abstention_reason,
            confidence=u_resp.confidence,
            evidence_ids=u_resp.evidence_ids,
            t0=t0,
            metadata=dict(u_resp.organ_metadata),
        )

    def _handle_program_synthesis(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.synthesis_v2_s18.contracts import PublicIOExample, PublicSynthesisTask

        raw_task = payload.get("synthesis_task")
        task: PublicSynthesisTask | None = None
        if isinstance(raw_task, PublicSynthesisTask):
            task = raw_task
        elif isinstance(raw_task, Mapping):
            examples = tuple(
                ex
                if isinstance(ex, PublicIOExample)
                else PublicIOExample(args=tuple(ex["args"]), expected=ex["expected"])
                for ex in raw_task.get("public_examples", ())
            )
            task = PublicSynthesisTask(
                task_id=str(raw_task.get("task_id", query_id)),
                benchmark_id=str(raw_task.get("benchmark_id", "s25_prod")),
                prompt_text=str(raw_task.get("prompt_text", "")),
                entry_point=str(raw_task.get("entry_point", "solve")),
                arg_names=tuple(str(a) for a in raw_task.get("arg_names", ("x",))),
                public_examples=examples,
            )

        threshold = float(payload.get("abstain_threshold", 0.50))
        if task is None or not task.public_examples:
            return self._build_response(
                query_id=query_id,
                modality="program_synthesis",
                organ="S18/S23",
                answer=None,
                abstained=True,
                abstention_reason="missing_synthesis_spec",
                confidence=0.0,
                evidence_ids=(),
                t0=t0,
            )

        synth = self._get_s23_synthesizer()
        result = synth.synthesize(task)
        solved = bool(result.get("solved_public", False) and result.get("code"))
        conf = 0.95 if solved else 0.0
        abstained = (not solved) or (conf < threshold)
        origin = str(result.get("origin", ""))
        return self._build_response(
            query_id=query_id,
            modality="program_synthesis",
            organ="S18/S23",
            answer=None if abstained else str(result.get("code")),
            abstained=abstained,
            abstention_reason="" if not abstained else "s23_no_verified_program",
            confidence=conf,
            evidence_ids=(f"sandbox_verified:{origin or 's23'}",) if not abstained else (),
            t0=t0,
            metadata={
                "origin": origin,
                "evals": int(result.get("evals", 0)),
                "pool_size": int(result.get("pool_size", 0)),
                "solved": solved,
            },
        )

    def _handle_arc_grid(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        from research.arc_agi_s20.contracts import ArcPair, ArcTask

        raw_task = payload.get("arc_task")
        task: ArcTask | None = None
        if isinstance(raw_task, ArcTask):
            task = raw_task
        elif isinstance(raw_task, Mapping):
            train_pairs = tuple(
                p
                if isinstance(p, ArcPair)
                else ArcPair(
                    input=tuple(tuple(int(c) for c in row) for row in p["input"]),
                    output=tuple(tuple(int(c) for c in row) for row in p["output"]),
                )
                for p in raw_task.get("train", ())
            )
            test_pairs = tuple(
                p
                if isinstance(p, ArcPair)
                else ArcPair(
                    input=tuple(tuple(int(c) for c in row) for row in p["input"]),
                    output=(
                        tuple(tuple(int(c) for c in row) for row in p["output"])
                        if p.get("output") is not None
                        else None
                    ),
                )
                for p in raw_task.get("test", ())
            )
            task = ArcTask(
                task_id=str(raw_task.get("task_id", query_id)),
                split=str(raw_task.get("split", "production")),
                train=train_pairs,
                test=test_pairs,
            )

        threshold = float(payload.get("abstain_threshold", 0.50))
        if task is None or not task.train or not task.test:
            return self._build_response(
                query_id=query_id,
                modality="arc_grid",
                organ="S20/S23",
                answer=None,
                abstained=True,
                abstention_reason="invalid_arc_task",
                confidence=0.0,
                evidence_ids=(),
                t0=t0,
            )

        solver = self._get_s23_arc_solver()
        pred = solver.solve_task(task, record_for_wake_sleep=False)
        solved_train = bool(pred.train_exact_1 and pred.attempt_1)
        conf = 0.95 if solved_train else 0.0
        abstained = (not solved_train) or (conf < threshold)
        top_grid = (
            [list(row) for row in pred.attempt_1[0]]
            if (solved_train and pred.attempt_1)
            else None
        )
        prog_repr = str(pred.program_1_repr)
        return self._build_response(
            query_id=query_id,
            modality="arc_grid",
            organ="S20/S23",
            answer=None if abstained else top_grid,
            abstained=abstained,
            abstention_reason="" if not abstained else "s23_no_train_exact_program",
            confidence=conf,
            evidence_ids=(f"arc_rdc_exact:{prog_repr}",) if not abstained else (),
            t0=t0,
            metadata={
                "program_repr": prog_repr,
                "train_exact": bool(pred.train_exact_1),
                "evals": int(pred.evals_used),
                "eclasses_merged": int(pred.eclasses_merged),
            },
        )

    def _handle_continual_status(
        self, query_id: str, payload: Mapping[str, Any], t0: float
    ) -> ProductionAskResponse:
        ledger = self._get_s24_ledger()
        action = str(payload.get("continual_action") or payload.get("ledger_action") or "status").strip().lower()
        if action == "record_episode":
            ep = payload.get("episode")
            if isinstance(ep, Mapping):
                ledger.record_wake_episode(
                    round_id=int(ep.get("round_id", 1)),
                    modality=str(ep.get("modality", "semantic_qa")),
                    task_id=str(ep.get("task_id", query_id)),
                    solved=bool(ep.get("solved", True)),
                    abstained=bool(ep.get("abstained", False)),
                    confidence=float(ep.get("confidence", 0.9)),
                    detail=dict(ep.get("detail", {})) if isinstance(ep.get("detail"), Mapping) else {},
                )
        integrity = ledger.verify_chain_integrity()
        counts = ledger.summary_counts()
        tip = str(integrity.get("tip_hash") or ledger.tip_hash())
        chain_valid = bool(integrity.get("valid", False))
        answer_obj = {
            "action": action,
            "chain_valid": chain_valid,
            "entries": int(integrity.get("entries", 0)),
            "tip_hash": tip,
            "counts": counts,
            "promotion_gate": "NonDestructivePromotionGate (0.00pp anchor forgetting enforced)",
        }
        return self._build_response(
            query_id=query_id,
            modality="continual_status",
            organ="S24",
            answer=answer_obj,
            abstained=not chain_valid,
            abstention_reason="" if chain_valid else "s24_ledger_integrity_failed",
            confidence=1.0 if chain_valid else 0.0,
            evidence_ids=(f"s24_ledger_tip:{tip[:12]}",),
            t0=t0,
            metadata={"integrity": integrity},
        )
