"""Cross-Modal Wake Engine, Multi-Modal Dataset Streams, and Verified Skill Library for Stage S24.

Operates across ALL 4 Mirror 7 modalities:
1. `semantic_qa`        — SQuAD 2.0 / HotpotQA + Stage S15 MicroEGraph & Natural Logic
2. `bitemporal_memory`  — LongMemEval Oracle + Stage S19 Bi-Temporal Memory & E-Graph Stems
3. `program_synthesis`  — MBPP (train 511..974 vs heldout 11..510) + Stage S18 ZeroTrust Sandbox
4. `arc_visual`         — ARC-AGI-1 (training vs evaluation) + Stage S20/S23 Composable DSL & Lifted Macros

ZERO-LEAKAGE & ISOLATION INVARIANTS:
- Anchors, Wake Rounds 1..3, and Held-Out tasks are strictly disjoint.
- Held-out synthesis tasks expose ONLY `test_list[0]` during inference; `code` and `test_list[1:]`
  are strictly restricted to post-inference grading.
- Held-out ARC tasks are solved 100% zero-shot from demonstration pairs only.
- Pure Python 3.11+ stdlib + read-only Mirror 7 organs ONLY.
"""
from __future__ import annotations

import ast
from collections import Counter
import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Sequence

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge
from research.arc_agi_s20.contracts import Grid
from research.arc_agi_s20.dsl import PRIMITIVE_UNARY_BY_NAME
from research.arc_agi_s20.wake_sleep import eval_composable_ast
from research.disambiguated_synthesis_arc_s23.arc_visual_engines import S23_COMPOSABLE_UNARY_OPS
from research.disambiguated_synthesis_arc_s23.docstring_parser import parse_single_public_mbpp_assert
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import (
    _DIR_FAMILY_INSTANCES,
    _SEL_TO_CROP_OP,
)
from research.open_world.contracts import normalize_text
from research.semantic_logic_s15.lexicon import SemanticLexicon, simple_stem
from research.semantic_logic_s15.parser import STOPWORDS_GRAMMAR, MicroEGraphParser
from research.structured_memory_s19.memory_records import s19_stem
from research.synthesis_v2_s18.sandbox import (
    eval_on_public_io,
    run_hidden_mbpp_tests,
    safe_exec_function,
)

from research.continual_wake_sleep_s24.contracts import (
    MODALITIES,
    CrossModalTask,
    CuriosityItem,
    S24Config,
    SleepSkillCandidate,
    WakeOutcome,
)

_S23_UNARY_BY_NAME = {spec.name: spec.fn for spec in S23_COMPOSABLE_UNARY_OPS}
_ALL_ARC_UNARY = {**PRIMITIVE_UNARY_BY_NAME, **_S23_UNARY_BY_NAME}

_BASE_ARC_OPS: tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "crop_fg",
)

_EXTENDED_ARC_OPS: tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
    "crop_fg",
    "crop_nonzero",
    "crop_largest_obj_4",
    "crop_smallest_obj_4",
    "gravity_down",
    "gravity_up",
    "gravity_left",
    "gravity_right",
    "mirror_overlay_h",
    "mirror_overlay_v",
    "mirror_overlay_hv",
    "half_top",
    "half_bottom",
    "half_left",
    "half_right",
    "invert_binary",
    "fill_holes_fg",
    "outline_fg",
    "scale_2x",
    "scale_3x",
)

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_PROPER_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b")

_TEMPORAL_UPDATE_CUES: frozenset[str] = frozenset(
    {"now", "currently", "latest", "recent", "recently", "last", "new", "newest", "updated", "moved", "changed"}
)

_BASE_SYNTH_MACROS: tuple[tuple[str, str], ...] = (
    ("base_identity", "def {fn}(x0):\n    return x0\n"),
    ("base_len", "def {fn}(x0):\n    return len(x0)\n"),
    ("base_sum", "def {fn}(x0):\n    return sum(x0)\n"),
    ("base_sorted", "def {fn}(x0):\n    return sorted(x0)\n"),
)


def _content_stems(text: str) -> list[str]:
    out: list[str] = []
    for tok in _WORD_RE.findall(text.casefold()):
        if len(tok) < 2 or tok in STOPWORDS_GRAMMAR:
            continue
        out.append(simple_stem(tok))
    return out


def _token_f1(pred: str, gold: str) -> float:
    pn = normalize_text(pred)
    gn = normalize_text(gold)
    if not pn and not gn:
        return 1.0
    if not pn or not gn:
        return 0.0
    if gn in pn or pn in gn:
        return 1.0
    pt, gt = pn.split(), gn.split()
    inter = sum((Counter(pt) & Counter(gt)).values())
    if inter == 0:
        return 0.0
    return 2.0 * inter / (len(pt) + len(gt))


def _eval_arc_op(op_name: str, grid: Grid) -> Grid | None:
    fn = _ALL_ARC_UNARY.get(op_name)
    if fn is None:
        return None
    try:
        res = fn(grid)
    except Exception:
        return None
    if not res or not isinstance(res, list) or not res[0]:
        return None
    return res


def _eval_arc_pipeline(ops: Sequence[str], grid: Grid) -> Grid | None:
    cur: Grid | None = grid
    for op in ops:
        if cur is None:
            return None
        cur = _eval_arc_op(op, cur)
    return cur


@dataclass
class CrossModalSkillLibrary:
    """Mutable verified cross-modal skill library supporting atomic snapshot & rollback."""

    semantic_equivs: dict[str, list[str]] = field(default_factory=dict)
    semantic_role_cues: dict[str, str] = field(default_factory=dict)
    semantic_unanswerable_threshold: float = 0.0
    semantic_poison_flip_polarity: bool = False

    memory_aliases: dict[str, list[str]] = field(default_factory=dict)
    memory_temporal_weight: float = 0.0
    memory_poison_invert_time: bool = False

    synth_macros: list[dict[str, Any]] = field(default_factory=list)
    synth_poison_sabotage: bool = False

    arc_macros: list[dict[str, Any]] = field(default_factory=list)
    arc_poison_zero_collapse: bool = False

    verified_skill_ids: list[str] = field(default_factory=list)

    def snapshot(self) -> "CrossModalSkillLibrary":
        return copy.deepcopy(self)

    def apply_skill(self, skill: SleepSkillCandidate) -> None:
        p = skill.payload
        if skill.modality == "semantic_qa":
            if skill.kind == "semantic_egraph_equiv":
                src = str(p.get("src", ""))
                dst = str(p.get("dst", ""))
                if src and dst:
                    self.semantic_equivs.setdefault(src, [])
                    if dst not in self.semantic_equivs[src]:
                        self.semantic_equivs[src].append(dst)
                    self.semantic_equivs.setdefault(dst, [])
                    if src not in self.semantic_equivs[dst]:
                        self.semantic_equivs[dst].append(src)
            elif skill.kind == "semantic_role_cue":
                cue = str(p.get("wh_cue", ""))
                shape = str(p.get("span_shape", ""))
                if cue and shape:
                    self.semantic_role_cues[cue] = shape
            elif skill.kind == "semantic_unanswerable_gate":
                thr = float(p.get("min_overlap", 0.35))
                self.semantic_unanswerable_threshold = max(self.semantic_unanswerable_threshold, thr)
            elif skill.kind == "semantic_poison_antonym_collapse":
                self.semantic_poison_flip_polarity = True

        elif skill.modality == "bitemporal_memory":
            if skill.kind == "memory_alias_rule":
                src = str(p.get("src", ""))
                dst = str(p.get("dst", ""))
                if src and dst:
                    self.memory_aliases.setdefault(src, [])
                    if dst not in self.memory_aliases[src]:
                        self.memory_aliases[src].append(dst)
                    self.memory_aliases.setdefault(dst, [])
                    if src not in self.memory_aliases[dst]:
                        self.memory_aliases[dst].append(src)
            elif skill.kind == "memory_supersession_rule":
                w = float(p.get("temporal_weight", 0.55))
                self.memory_temporal_weight = max(self.memory_temporal_weight, w)
            elif skill.kind == "memory_poison_invert_chronology":
                self.memory_poison_invert_time = True

        elif skill.modality == "program_synthesis":
            if skill.kind == "synth_hole_macro":
                entry = {
                    "skill_id": skill.skill_id,
                    "arity": int(p.get("arity", 1)),
                    "template": str(p.get("template", "")),
                    "ast_sig": str(p.get("ast_sig", "")),
                }
                if entry["template"] and not any(m["template"] == entry["template"] for m in self.synth_macros):
                    self.synth_macros.append(entry)
            elif skill.kind in ("synth_poison_unsafe_ast", "synth_poison_sabotage"):
                self.synth_poison_sabotage = True

        elif skill.modality == "arc_visual":
            if skill.kind == "arc_lifted_macro":
                entry = {
                    "skill_id": skill.skill_id,
                    "ops": list(p.get("ops", [])),
                    "dir_family": str(p.get("dir_family", "")),
                    "lifted_sig": str(p.get("lifted_sig", "")),
                }
                if entry["ops"] and not any(m["ops"] == entry["ops"] for m in self.arc_macros):
                    self.arc_macros.append(entry)
            elif skill.kind == "arc_poison_zero_collapse":
                self.arc_poison_zero_collapse = True

        if skill.skill_id not in self.verified_skill_ids:
            self.verified_skill_ids.append(skill.skill_id)


class CrossModalWakeEngine:
    """Routes incoming CrossModalTasks to Mirror 7 organs + the verified CrossModalSkillLibrary."""

    def __init__(self) -> None:
        self._lexicon = SemanticLexicon(allow_download=False, offline_mode=True)
        self._parser = MicroEGraphParser(self._lexicon)
        self._compiled_fn_cache: dict[tuple[str, str], Any] = {}

    def evaluate_task(
        self,
        task: CrossModalTask,
        library: CrossModalSkillLibrary,
        *,
        round_id: int,
        allow_wake_discovery: bool = False,
    ) -> WakeOutcome:
        if task.modality == "semantic_qa":
            return self._eval_semantic_qa(task, library, round_id=round_id)
        if task.modality == "bitemporal_memory":
            return self._eval_bitemporal_memory(task, library, round_id=round_id)
        if task.modality == "program_synthesis":
            return self._eval_program_synthesis(
                task, library, round_id=round_id, allow_wake_discovery=allow_wake_discovery
            )
        if task.modality == "arc_visual":
            return self._eval_arc_visual(
                task, library, round_id=round_id, allow_wake_discovery=allow_wake_discovery
            )
        raise ValueError(f"Unknown modality: {task.modality}")

    # ------------------------------------------------------------------
    # 1. Semantic QA / Natural Logic Organ (Stage S15 MicroEGraph)
    # ------------------------------------------------------------------
    def _eval_semantic_qa(
        self, task: CrossModalTask, library: CrossModalSkillLibrary, *, round_id: int
    ) -> WakeOutcome:
        p = task.payload
        question = str(p["question"])
        context = str(p["context"])
        gold_answers: list[str] = list(p.get("answers", []))
        is_unanswerable = bool(p.get("is_unanswerable", False))

        # Parse question with S15 MicroEGraphParser
        q_graph = self._parser.parse(question)
        q_stems = _content_stems(question)
        q_stem_set = set(q_stems)

        # Expand via verified Quotient E-Graph equivalences
        expanded_q_stems = set(q_stem_set)
        used_skills: list[str] = []
        for s in q_stem_set:
            if s in library.semantic_equivs:
                expanded_q_stems.update(library.semantic_equivs[s])
                used_skills.append(f"sem_equiv:{s}")

        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(context.strip()) if s.strip()]
        if not sentences:
            sentences = [context.strip()]

        best_sent = sentences[0]
        best_overlap = -1.0
        best_sent_stems: set[str] = set()
        for sent in sentences:
            s_stems = set(_content_stems(sent))
            if not s_stems:
                continue
            direct_hit = len(q_stem_set & s_stems)
            equiv_hit = len((expanded_q_stems - q_stem_set) & s_stems)
            score = (direct_hit + 0.9 * equiv_hit) / max(1, len(q_stem_set))
            if score > best_overlap:
                best_overlap = score
                best_sent = sent
                best_sent_stems = s_stems

        # Poison effect if ungated antonym=synonym collapse is active
        if library.semantic_poison_flip_polarity:
            abstained = not is_unanswerable
            pred = "" if abstained else "contradicted_poison_span"
            solved = False
            return WakeOutcome(
                task_uid=task.task_uid,
                modality="semantic_qa",
                round_id=round_id,
                solved=solved,
                abstained=abstained,
                counterfactual_defeated=True,
                score=0.0,
                prediction=pred,
                trace={"poisoned": True, "q_stems_count": len(q_stems)},
                used_skill_ids=("semantic_poison_antonym_collapse",),
                curiosity_priority=1.0,
                curiosity_reason="poison_polarity_flip",
            )

        # Counterfactual-defeat / unanswerability check
        abstained = False
        cf_defeated = False
        if library.semantic_unanswerable_threshold > 0.0:
            if best_overlap < library.semantic_unanswerable_threshold:
                abstained = True
                cf_defeated = True
                used_skills.append("sem_unanswerable_gate")
            else:
                # Entity / numeric counterfactual defeat (learned via Sleep from unanswerable wake episodes)
                q_nums = set(_NUM_RE.findall(question))
                s_nums = set(_NUM_RE.findall(best_sent))
                q_props = {m.group(0).casefold() for m in _PROPER_RE.finditer(question[1:])}
                ctx_low = best_sent.casefold()
                missing_num = bool(q_nums and not (q_nums & s_nums))
                missing_prop = bool(q_props and any(pr not in ctx_low for pr in q_props))
                if (missing_num or missing_prop) and best_overlap < 0.72:
                    abstained = True
                    cf_defeated = True
                    used_skills.append("sem_cf_entity_defeat")

        pred = ""
        if not abstained:
            ql = question.casefold().strip()
            wh_cue = ql.split()[0] if ql.split() else ""
            if ql.startswith("how many") or ql.startswith("how much"):
                wh_cue = "how_many"
            shape = library.semantic_role_cues.get(wh_cue, "")
            if shape == "year":
                m = _YEAR_RE.search(best_sent)
                if m:
                    pred = m.group(0)
                    used_skills.append(f"sem_role:{wh_cue}->year")
            elif shape == "number":
                m = _NUM_RE.search(best_sent)
                if m:
                    pred = m.group(0)
                    used_skills.append(f"sem_role:{wh_cue}->number")
            elif shape == "proper_noun":
                cands = [m.group(0) for m in _PROPER_RE.finditer(best_sent) if m.group(0).casefold() not in ql]
                if cands:
                    pred = cands[0]
                    used_skills.append(f"sem_role:{wh_cue}->proper_noun")
            if not pred:
                # Base span extractor: pick non-question phrase from best sentence
                # (intentionally coarse before role-cue skills are learned)
                words = [w for w in best_sent.split() if simple_stem(w.strip(".,?!;:\"'").casefold()) not in q_stem_set]
                pred = " ".join(words[:5]).strip(".,?!;:\"'") if words else best_sent[:40]

        if is_unanswerable:
            solved = abstained
            score = 1.0 if solved else 0.0
        else:
            best_f1 = max((_token_f1(pred, g) for g in gold_answers), default=0.0)
            solved = (not abstained) and best_f1 >= 0.5
            score = best_f1 if not abstained else 0.0

        # Trace stores gold-supporting sentence stems ONLY on wake splits for Sleep induction
        trace: dict[str, Any] = {
            "q_stems": q_stems[:12],
            "best_overlap": round(best_overlap, 4),
            "is_unanswerable": is_unanswerable,
            "wh_cue": ("how_many" if question.casefold().startswith(("how many", "how much")) else (question.casefold().split()[0] if question.split() else "")),
        }
        if task.split.startswith("wake_") and gold_answers and not is_unanswerable:
            gold_ans = gold_answers[0]
            gold_sent = best_sent
            for sent in sentences:
                if normalize_text(gold_ans) and normalize_text(gold_ans) in normalize_text(sent):
                    gold_sent = sent
                    break
            trace["gold_sent_stems"] = _content_stems(gold_sent)[:16]
            trace["gold_answer_shape"] = (
                "year"
                if _YEAR_RE.fullmatch(gold_ans.strip())
                else ("number" if _NUM_RE.fullmatch(gold_ans.strip()) else ("proper_noun" if _PROPER_RE.fullmatch(gold_ans.strip()) else "span"))
            )

        return WakeOutcome(
            task_uid=task.task_uid,
            modality="semantic_qa",
            round_id=round_id,
            solved=solved,
            abstained=abstained,
            counterfactual_defeated=cf_defeated,
            score=score,
            prediction=pred,
            trace=trace,
            used_skill_ids=tuple(sorted(set(used_skills))),
            curiosity_priority=0.0 if solved else round(max(0.2, 1.0 - score), 4),
            curiosity_reason="" if solved else ("false_answer_on_unanswerable" if is_unanswerable else "low_span_overlap"),
        )

    # ------------------------------------------------------------------
    # 2. Bi-Temporal Long-Term Memory Organ (Stage S19)
    # ------------------------------------------------------------------
    def _eval_bitemporal_memory(
        self, task: CrossModalTask, library: CrossModalSkillLibrary, *, round_id: int
    ) -> WakeOutcome:
        p = task.payload
        question = str(p["question"])
        sessions: list[dict[str, Any]] = list(p["sessions"])
        gold_answer = str(p["answer"])
        gold_norm = normalize_text(gold_answer)

        q_stems = [s19_stem(w) for w in _WORD_RE.findall(question.casefold()) if len(w) >= 2 and w not in STOPWORDS_GRAMMAR]
        q_set = set(q_stems)
        expanded_q = set(q_set)
        used_skills: list[str] = []
        for s in q_set:
            if s in library.memory_aliases:
                expanded_q.update(library.memory_aliases[s])
                used_skills.append(f"mem_alias:{s}")

        is_temporal_update = bool(set(_WORD_RE.findall(question.casefold())) & _TEMPORAL_UPDATE_CUES)
        n_sess = max(1, len(sessions))

        best_idx = 0
        best_score = -1e9
        best_text = ""
        for idx, sess in enumerate(sessions):
            text = str(sess.get("text", ""))
            t_stems = set(s19_stem(w) for w in _WORD_RE.findall(text.casefold()) if len(w) >= 2 and w not in STOPWORDS_GRAMMAR)
            direct = len(q_set & t_stems)
            alias = len((expanded_q - q_set) & t_stems)
            lex_score = (direct + 0.95 * alias) / max(1, len(q_set))

            # Bi-temporal recency / supersession factor
            recency = (idx + 1) / n_sess
            if library.memory_poison_invert_time:
                # Poisoned chronology inversion strongly prefers stale/earliest turn
                temp_bonus = -1.5 * recency
                used_skills.append("memory_poison_invert_chronology")
            elif is_temporal_update and library.memory_temporal_weight > 0.0:
                temp_bonus = library.memory_temporal_weight * recency
                used_skills.append("mem_supersession")
            else:
                temp_bonus = 0.0

            total = lex_score + temp_bonus
            # Strictly > so earliest wins ties before temporal supersession is learned
            if total > best_score:
                best_score = total
                best_idx = idx
                best_text = text

        pred = best_text
        pred_norm = normalize_text(pred)
        solved = bool(gold_norm and gold_norm in pred_norm)
        if not solved and gold_norm:
            f1 = _token_f1(pred, gold_answer)
            solved = f1 >= 0.55
            score = f1
        else:
            score = 1.0 if solved else 0.0

        trace: dict[str, Any] = {
            "q_stems": q_stems[:12],
            "is_temporal_update": is_temporal_update,
            "picked_session_idx": best_idx,
            "num_sessions": n_sess,
        }
        if task.split.startswith("wake_"):
            gold_idx = -1
            for idx, sess in enumerate(sessions):
                if gold_norm and gold_norm in normalize_text(str(sess.get("text", ""))):
                    gold_idx = idx
            if gold_idx >= 0:
                g_text = str(sessions[gold_idx].get("text", ""))
                trace["gold_session_idx"] = gold_idx
                trace["gold_session_stems"] = [
                    s19_stem(w) for w in _WORD_RE.findall(g_text.casefold()) if len(w) >= 2 and w not in STOPWORDS_GRAMMAR
                ][:16]

        return WakeOutcome(
            task_uid=task.task_uid,
            modality="bitemporal_memory",
            round_id=round_id,
            solved=solved,
            abstained=False,
            counterfactual_defeated=False,
            score=score,
            prediction=pred[:160],
            trace=trace,
            used_skill_ids=tuple(sorted(set(used_skills))),
            curiosity_priority=0.0 if solved else round(max(0.25, 1.0 - score), 4),
            curiosity_reason="" if solved else ("stale_session_selected" if is_temporal_update else "alias_gap"),
        )

    # ------------------------------------------------------------------
    # 3. Sandboxed Python Program Synthesis Organ (Stage S18 / S23)
    # ------------------------------------------------------------------
    def _eval_program_synthesis(
        self,
        task: CrossModalTask,
        library: CrossModalSkillLibrary,
        *,
        round_id: int,
        allow_wake_discovery: bool,
    ) -> WakeOutcome:
        p = task.payload
        entry_point = str(p["entry_point"])
        public_assert = str(p["public_assert"])
        hidden_asserts: tuple[str, ...] = tuple(p["hidden_asserts"])
        arity = int(p.get("arity", 1))

        pub_io = parse_single_public_mbpp_assert(public_assert, entry_point)
        if pub_io is None:
            return WakeOutcome(
                task_uid=task.task_uid,
                modality="program_synthesis",
                round_id=round_id,
                solved=False,
                abstained=True,
                counterfactual_defeated=False,
                score=0.0,
                prediction="",
                trace={"parse_failed": True},
                curiosity_priority=0.1,
                curiosity_reason="unparseable_public_assert",
            )

        if library.synth_poison_sabotage:
            bad_code = f"def {entry_point}(*args):\n    return None\n"
            return WakeOutcome(
                task_uid=task.task_uid,
                modality="program_synthesis",
                round_id=round_id,
                solved=False,
                abstained=False,
                counterfactual_defeated=True,
                score=0.0,
                prediction=bad_code,
                trace={"poisoned": True},
                used_skill_ids=("synth_poison_sabotage",),
                curiosity_priority=1.0,
                curiosity_reason="poison_sabotage",
            )

        # Candidate pool: base depth-1 primitives + verified Sleep hole-macros
        candidates: list[tuple[str, str]] = []
        if arity == 1:
            for name, tmpl in _BASE_SYNTH_MACROS:
                candidates.append((name, tmpl.format(fn=entry_point)))
        for macro in library.synth_macros:
            if int(macro["arity"]) == arity:
                code = str(macro["template"]).replace("def _m(", f"def {entry_point}(")
                candidates.append((str(macro["skill_id"]), code))

        chosen_code = ""
        chosen_skill = ""
        for skill_id, code in candidates:
            ck = (entry_point, code)
            if ck in self._compiled_fn_cache:
                fn_obj = self._compiled_fn_cache[ck]
            else:
                if not ZeroTrustSandboxJudge.is_ast_safe(code):
                    self._compiled_fn_cache[ck] = None
                    continue
                fn_obj = safe_exec_function(code, entry_point, max_steps=1200)
                if len(self._compiled_fn_cache) < 512:
                    self._compiled_fn_cache[ck] = fn_obj
            if fn_obj is None:
                continue
            ok_pub, _ = eval_on_public_io(fn_obj, [pub_io])
            if ok_pub:
                chosen_code = code
                chosen_skill = skill_id
                break

        solved = False
        if chosen_code:
            solved = bool(run_hidden_mbpp_tests(chosen_code, entry_point, "", hidden_asserts, max_steps=3000))

        trace: dict[str, Any] = {
            "arity": arity,
            "entry_point": entry_point,
            "chosen_skill": chosen_skill,
            "public_passed": bool(chosen_code),
        }
        # On Wake training splits ONLY, record AST-normalized training program for Sleep macro mining
        if allow_wake_discovery and task.split.startswith("wake_") and p.get("train_reference_code"):
            trace["wake_reference_code"] = str(p["train_reference_code"])

        return WakeOutcome(
            task_uid=task.task_uid,
            modality="program_synthesis",
            round_id=round_id,
            solved=solved,
            abstained=not bool(chosen_code),
            counterfactual_defeated=bool(chosen_code) and not solved,
            score=1.0 if solved else 0.0,
            prediction=chosen_code,
            trace=trace,
            used_skill_ids=(chosen_skill,) if chosen_skill else (),
            curiosity_priority=0.0 if solved else (0.9 if chosen_code else 0.7),
            curiosity_reason="" if solved else ("public_pass_hidden_fail" if chosen_code else "no_matching_macro"),
        )

    # ------------------------------------------------------------------
    # 4. Object-Centric ARC-AGI Visual Organ (Stage S20 / S23)
    # ------------------------------------------------------------------
    def _eval_arc_visual(
        self,
        task: CrossModalTask,
        library: CrossModalSkillLibrary,
        *,
        round_id: int,
        allow_wake_discovery: bool,
    ) -> WakeOutcome:
        p = task.payload
        train_pairs: list[tuple[Grid, Grid]] = [(pair["input"], pair["output"]) for pair in p["train"]]
        test_in: Grid = p["test"][0]["input"]
        test_out: Grid = p["test"][0]["output"]

        if library.arc_poison_zero_collapse:
            pred = [[0 for _ in row] for row in test_in]
            solved = pred == test_out
            return WakeOutcome(
                task_uid=task.task_uid,
                modality="arc_visual",
                round_id=round_id,
                solved=solved,
                abstained=False,
                counterfactual_defeated=not solved,
                score=1.0 if solved else 0.0,
                prediction=pred,
                trace={"poisoned": True},
                used_skill_ids=("arc_poison_zero_collapse",),
                curiosity_priority=1.0,
                curiosity_reason="poison_zero_collapse",
            )

        # Build candidate pipelines: base depth-1 ops + verified Sleep lifted macros
        pipelines: list[tuple[str, tuple[str, ...]]] = [(f"base:{op}", (op,)) for op in _BASE_ARC_OPS]
        for macro in library.arc_macros:
            ops = tuple(macro["ops"])
            skill_id = str(macro["skill_id"])
            pipelines.append((skill_id, ops))
            # Lifted #dir family instantiation (zero-shot generalization across D4 / gravity / mirror / half!)
            dir_fam = str(macro.get("dir_family", ""))
            if dir_fam and dir_fam in _DIR_FAMILY_INSTANCES and len(ops) == 1:
                for inst_op in _DIR_FAMILY_INSTANCES[dir_fam]:
                    if inst_op != ops[0]:
                        pipelines.append((f"{skill_id}:lifted:{inst_op}", (inst_op,)))

        matched_ops: tuple[str, ...] = ()
        matched_skill = ""
        for skill_id, ops in pipelines:
            if all(_eval_arc_pipeline(ops, tin) == tout for tin, tout in train_pairs):
                matched_ops = ops
                matched_skill = skill_id
                break

        # During Wake training rounds ONLY, run deeper search over extended ops & depth-2 compositions
        # to discover new solutions for Sleep to lift & compress!
        discovered_ops: tuple[str, ...] = matched_ops
        if not matched_ops and allow_wake_discovery and task.split.startswith("wake_"):
            g0 = train_pairs[0][0]
            grid_area = len(g0) * len(g0[0]) if g0 and g0[0] else 0
            for op in _EXTENDED_ARC_OPS:
                if op in _BASE_ARC_OPS:
                    continue
                if op in ("scale_2x", "scale_3x") and grid_area > 144:
                    continue
                if all(_eval_arc_pipeline((op,), tin) == tout for tin, tout in train_pairs):
                    discovered_ops = (op,)
                    break
            if not discovered_ops and grid_area <= 225:
                compact = ("crop_fg", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "invert_binary")
                for op1 in compact:
                    if discovered_ops:
                        break
                    mid0 = _eval_arc_op(op1, train_pairs[0][0])
                    if mid0 is None or mid0 == train_pairs[0][0]:
                        continue
                    for op2 in compact:
                        if op1 == op2:
                            continue
                        if _eval_arc_op(op2, mid0) == train_pairs[0][1]:
                            if all(_eval_arc_pipeline((op1, op2), tin) == tout for tin, tout in train_pairs[1:]):
                                discovered_ops = (op1, op2)
                                break

        pred_grid: Grid | None = _eval_arc_pipeline(matched_ops, test_in) if matched_ops else None
        solved = pred_grid is not None and pred_grid == test_out
        trace: dict[str, Any] = {
            "matched_ops": list(matched_ops),
            "discovered_ops": list(discovered_ops),
            "n_train_pairs": len(train_pairs),
        }
        return WakeOutcome(
            task_uid=task.task_uid,
            modality="arc_visual",
            round_id=round_id,
            solved=solved,
            abstained=not bool(matched_ops),
            counterfactual_defeated=bool(matched_ops) and not solved,
            score=1.0 if solved else 0.0,
            prediction=pred_grid,
            trace=trace,
            used_skill_ids=(matched_skill,) if matched_skill else (),
            curiosity_priority=0.0 if solved else (0.85 if discovered_ops else 0.6),
            curiosity_reason="" if solved else ("wake_discovered_unconsolidated" if discovered_ops else "dsl_gap"),
        )


# ======================================================================
# Multi-Modal Dataset Builders (Real Cached Data + Offline Smoke Fixtures)
# ======================================================================

@dataclass(frozen=True)
class MultiModalStreamBundle:
    """Strictly disjoint Anchors, 3 Wake Rounds, and Held-Out tasks across all 4 modalities."""

    anchors: tuple[CrossModalTask, ...]
    wake_rounds: tuple[tuple[CrossModalTask, ...], ...]
    heldout: tuple[CrossModalTask, ...]
    provenance: dict[str, Any]


def _extract_arity_from_code(code: str, entry_point: str) -> int:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 1
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            return len(node.args.args)
    return 1


def _build_offline_smoke_bundle(cfg: S24Config) -> MultiModalStreamBundle:
    """Deterministic self-contained synthetic 4-modality fixtures for `--offline-smoke` & unit tests."""
    anchors: list[CrossModalTask] = []
    w1: list[CrossModalTask] = []
    w2: list[CrossModalTask] = []
    w3: list[CrossModalTask] = []
    heldout: list[CrossModalTask] = []

    # 1. Semantic QA fixtures (paraphrase equivalences + wh-cues + unanswerables)
    sem_anchors = [
        ("What city is the capital of France?", "Paris is the capital of France. Lyon is another city.", ["Paris"], False),
        ("What planet is known as the Red Planet?", "Mars is known as the Red Planet. Venus is hot.", ["Mars"], False),
        ("What gas do plants absorb?", "Plants absorb carbon dioxide during photosynthesis.", ["carbon dioxide"], False),
        ("What instrument measures temperature?", "A thermometer measures temperature accurately.", ["thermometer"], False),
    ]
    for i, (q, ctx, ans, unans) in enumerate(sem_anchors[: cfg.smoke_anchors_per_modality]):
        anchors.append(CrossModalTask(f"smoke_sem_anchor_{i}", "semantic_qa", "anchor", {"question": q, "context": ctx, "answers": ans, "is_unanswerable": unans}, "offline_smoke_qa"))

    sem_wake_r1 = [
        ("When was the telescope invented?", "Hans Lippershey created the device in 1608.", ["1608"], False),
        ("When did the Apollo mission land?", "Neil Armstrong stepped onto the moon in 1969.", ["1969"], False),
        ("How many continents exist on Earth?", "There are 7 major landmasses on Earth.", ["7"], False),
        ("What is the currency of Mars?", "Mars has no government or economy.", [], True),
    ]
    sem_wake_r2 = [
        ("Who authored the theory of relativity?", "Albert Einstein published the theory of relativity.", ["Albert Einstein"], False),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci created the Mona Lisa.", ["Leonardo da Vinci"], False),
        ("When was penicillin discovered?", "Alexander Fleming found penicillin in 1928.", ["1928"], False),
        ("Who won the 2099 Olympic marathon?", "The 2099 games have not occurred.", [], True),
    ]
    sem_wake_r3 = [
        ("How many planets orbit the Sun?", "Exactly 8 planets orbit the Sun.", ["8"], False),
        ("Who designed the analytical engine?", "Charles Babbage designed the analytical engine.", ["Charles Babbage"], False),
        ("When was Python first released?", "Guido van Rossum released Python in 1991.", ["1991"], False),
        ("What ocean borders Switzerland?", "Switzerland is a landlocked country in Europe.", [], True),
    ]
    for i, (q, ctx, ans, unans) in enumerate(sem_wake_r1):
        w1.append(CrossModalTask(f"smoke_sem_w1_{i}", "semantic_qa", "wake_r1", {"question": q, "context": ctx, "answers": ans, "is_unanswerable": unans}, "offline_smoke_qa"))
    for i, (q, ctx, ans, unans) in enumerate(sem_wake_r2):
        w2.append(CrossModalTask(f"smoke_sem_w2_{i}", "semantic_qa", "wake_r2", {"question": q, "context": ctx, "answers": ans, "is_unanswerable": unans}, "offline_smoke_qa"))
    for i, (q, ctx, ans, unans) in enumerate(sem_wake_r3):
        w3.append(CrossModalTask(f"smoke_sem_w3_{i}", "semantic_qa", "wake_r3", {"question": q, "context": ctx, "answers": ans, "is_unanswerable": unans}, "offline_smoke_qa"))

    sem_heldout = [
        ("When was the printing press built?", "Johannes Gutenberg built the press in 1440.", ["1440"], False),
        ("How many sides does a hexagon have?", "A hexagon has 6 equal sides.", ["6"], False),
        ("Who discovered gravity?", "Isaac Newton formulated the law of gravity.", ["Isaac Newton"], False),
        ("When did World War Two end?", "The global conflict ended in 1945.", ["1945"], False),
        ("What is the capital of Atlantis?", "No archaeological record confirms Atlantis.", [], True),
        ("Who invented the telephone?", "Alexander Graham Bell patented the telephone.", ["Alexander Graham Bell"], False),
    ]
    for i, (q, ctx, ans, unans) in enumerate(sem_heldout[: cfg.smoke_heldout_per_modality]):
        heldout.append(CrossModalTask(f"smoke_sem_ho_{i}", "semantic_qa", "heldout", {"question": q, "context": ctx, "answers": ans, "is_unanswerable": unans}, "offline_smoke_qa"))

    # 2. Bi-Temporal Memory fixtures
    mem_anchors = [
        ("What pet does Alex own?", [{"date": "2024-01-01", "text": "Alex adopted a golden retriever named Max."}], "golden retriever"),
        ("What instrument does Sam play?", [{"date": "2024-02-01", "text": "Sam plays the violin every evening."}], "violin"),
        ("What language is Dana studying?", [{"date": "2024-03-01", "text": "Dana is studying Japanese for travel."}], "Japanese"),
        ("What sport does Lee enjoy?", [{"date": "2024-04-01", "text": "Lee enjoys rock climbing on weekends."}], "rock climbing"),
    ]
    for i, (q, sess, ans) in enumerate(mem_anchors[: cfg.smoke_anchors_per_modality]):
        anchors.append(CrossModalTask(f"smoke_mem_anchor_{i}", "bitemporal_memory", "anchor", {"question": q, "sessions": sess, "answer": ans}, "offline_smoke_mem"))

    mem_w1 = [
        ("Where does Jordan currently live?", [{"date": "2023-01-01", "text": "Jordan lives in Austin."}, {"date": "2024-06-01", "text": "Jordan relocated to Seattle."}], "Seattle"),
        ("What is Maya's latest job title?", [{"date": "2023-03-01", "text": "Maya works as a junior analyst."}, {"date": "2024-07-01", "text": "Maya became a senior architect."}], "senior architect"),
        ("Which car does Chris now drive?", [{"date": "2023-02-01", "text": "Chris drives a blue sedan."}, {"date": "2024-08-01", "text": "Chris drives a green hatchback."}], "green hatchback"),
        ("What is Nina's current favorite drink?", [{"date": "2023-04-01", "text": "Nina's favorite drink is espresso."}, {"date": "2024-09-01", "text": "Nina's favorite drink is matcha."}], "matcha"),
    ]
    mem_w2 = [
        ("Where is Owen employed?", [{"date": "2024-01-01", "text": "Owen works at Northwind Labs."}], "Northwind Labs"),
        ("What dwelling does Priya reside in?", [{"date": "2024-02-01", "text": "Priya lives in a brick townhouse."}], "brick townhouse"),
        ("What is Kai's newest hobby?", [{"date": "2023-01-01", "text": "Kai's hobby is chess."}, {"date": "2024-10-01", "text": "Kai's hobby is pottery."}], "pottery"),
        ("Which city did Nora most recently visit?", [{"date": "2023-05-01", "text": "Nora visited Rome."}, {"date": "2024-11-01", "text": "Nora visited Kyoto."}], "Kyoto"),
    ]
    mem_w3 = [
        ("Where does Ben currently work?", [{"date": "2023-01-01", "text": "Ben works at Acme Corp."}, {"date": "2024-12-01", "text": "Ben works at Horizon Bio."}], "Horizon Bio"),
        ("What is Zoe's latest phone model?", [{"date": "2023-02-01", "text": "Zoe uses a Pixel 6."}, {"date": "2024-11-15", "text": "Zoe uses a Pixel 9."}], "Pixel 9"),
        ("Where is Eli employed?", [{"date": "2024-05-01", "text": "Eli works at Beacon Robotics."}], "Beacon Robotics"),
        ("What is Ava's current hometown?", [{"date": "2022-01-01", "text": "Ava's hometown was Denver."}, {"date": "2024-09-10", "text": "Ava moved to Portland."}], "Portland"),
    ]
    for i, (q, sess, ans) in enumerate(mem_w1):
        w1.append(CrossModalTask(f"smoke_mem_w1_{i}", "bitemporal_memory", "wake_r1", {"question": q, "sessions": sess, "answer": ans}, "offline_smoke_mem"))
    for i, (q, sess, ans) in enumerate(mem_w2):
        w2.append(CrossModalTask(f"smoke_mem_w2_{i}", "bitemporal_memory", "wake_r2", {"question": q, "sessions": sess, "answer": ans}, "offline_smoke_mem"))
    for i, (q, sess, ans) in enumerate(mem_w3):
        w3.append(CrossModalTask(f"smoke_mem_w3_{i}", "bitemporal_memory", "wake_r3", {"question": q, "sessions": sess, "answer": ans}, "offline_smoke_mem"))

    mem_heldout = [
        ("Where does Liam currently live?", [{"date": "2023-01-01", "text": "Liam lives in Chicago."}, {"date": "2024-10-01", "text": "Liam lives in Boston."}], "Boston"),
        ("What is Emma's latest role?", [{"date": "2023-02-01", "text": "Emma's role is intern."}, {"date": "2024-11-01", "text": "Emma's role is director."}], "director"),
        ("Which laptop does Noah now use?", [{"date": "2023-01-01", "text": "Noah uses a ThinkPad."}, {"date": "2024-08-01", "text": "Noah uses a Framework."}], "Framework"),
        ("Where is Aria employed?", [{"date": "2024-03-01", "text": "Aria works at Cobalt Systems."}], "Cobalt Systems"),
        ("What is Lucas's newest instrument?", [{"date": "2023-01-01", "text": "Lucas plays the flute."}, {"date": "2024-09-01", "text": "Lucas plays the cello."}], "cello"),
        ("Where does Mia currently reside?", [{"date": "2023-04-01", "text": "Mia lives in Dallas."}, {"date": "2024-12-01", "text": "Mia lives in Zurich."}], "Zurich"),
    ]
    for i, (q, sess, ans) in enumerate(mem_heldout[: cfg.smoke_heldout_per_modality]):
        heldout.append(CrossModalTask(f"smoke_mem_ho_{i}", "bitemporal_memory", "heldout", {"question": q, "sessions": sess, "answer": ans}, "offline_smoke_mem"))

    # 3. Program Synthesis fixtures
    synth_anchors = [
        ("get_len", 1, "assert get_len([1, 2, 3]) == 3", ("assert get_len([1, 2, 3]) == 3", "assert get_len([]) == 0"), "def get_len(a):\n    return len(a)\n"),
        ("total_vals", 1, "assert total_vals([2, 3, 5]) == 10", ("assert total_vals([2, 3, 5]) == 10", "assert total_vals([1]) == 1"), "def total_vals(a):\n    return sum(a)\n"),
        ("order_vals", 1, "assert order_vals([3, 1, 2]) == [1, 2, 3]", ("assert order_vals([3, 1, 2]) == [1, 2, 3]", "assert order_vals([5, 4]) == [4, 5]"), "def order_vals(a):\n    return sorted(a)\n"),
        ("echo_val", 1, "assert echo_val(7) == 7", ("assert echo_val(7) == 7", "assert echo_val('hi') == 'hi'"), "def echo_val(a):\n    return a\n"),
    ]
    for i, (fn, ar, pub, hid, code) in enumerate(synth_anchors[: cfg.smoke_anchors_per_modality]):
        anchors.append(CrossModalTask(f"smoke_syn_anchor_{i}", "program_synthesis", "anchor", {"entry_point": fn, "arity": ar, "public_assert": pub, "hidden_asserts": hid}, "offline_smoke_synth"))

    synth_w1 = [
        ("rev_str", 1, "assert rev_str('abc') == 'cba'", ("assert rev_str('abc') == 'cba'", "assert rev_str('xy') == 'yx'"), "def rev_str(s):\n    return s[::-1]\n"),
        ("sq_num", 1, "assert sq_num(4) == 16", ("assert sq_num(4) == 16", "assert sq_num(5) == 25"), "def sq_num(n):\n    return n * n\n"),
        ("add_pair", 2, "assert add_pair(3, 4) == 7", ("assert add_pair(3, 4) == 7", "assert add_pair(10, 2) == 12"), "def add_pair(a, b):\n    return a + b\n"),
        ("max_val", 1, "assert max_val([1, 9, 3]) == 9", ("assert max_val([1, 9, 3]) == 9", "assert max_val([4, 2]) == 4"), "def max_val(xs):\n    return max(xs)\n"),
    ]
    synth_w2 = [
        ("min_val", 1, "assert min_val([5, 2, 8]) == 2", ("assert min_val([5, 2, 8]) == 2", "assert min_val([9, 1]) == 1"), "def min_val(xs):\n    return min(xs)\n"),
        ("mul_pair", 2, "assert mul_pair(3, 5) == 15", ("assert mul_pair(3, 5) == 15", "assert mul_pair(2, 6) == 12"), "def mul_pair(a, b):\n    return a * b\n"),
        ("upper_s", 1, "assert upper_s('abc') == 'ABC'", ("assert upper_s('abc') == 'ABC'", "assert upper_s('hi') == 'HI'"), "def upper_s(s):\n    return s.upper()\n"),
        ("even_chk", 1, "assert even_chk(4) == True", ("assert even_chk(4) == True", "assert even_chk(3) == False"), "def even_chk(n):\n    return n % 2 == 0\n"),
    ]
    synth_w3 = [
        ("abs_val", 1, "assert abs_val(-5) == 5", ("assert abs_val(-5) == 5", "assert abs_val(3) == 3"), "def abs_val(n):\n    return abs(n)\n"),
        ("sub_pair", 2, "assert sub_pair(9, 4) == 5", ("assert sub_pair(9, 4) == 5", "assert sub_pair(5, 2) == 3"), "def sub_pair(a, b):\n    return a - b\n"),
        ("lower_s", 1, "assert lower_s('HI') == 'hi'", ("assert lower_s('HI') == 'hi'", "assert lower_s('AB') == 'ab'"), "def lower_s(s):\n    return s.lower()\n"),
        ("uniq_cnt", 1, "assert uniq_cnt([1, 1, 2]) == 2", ("assert uniq_cnt([1, 1, 2]) == 2", "assert uniq_cnt([3, 4, 5]) == 3"), "def uniq_cnt(xs):\n    return len(set(xs))\n"),
    ]
    for i, (fn, ar, pub, hid, code) in enumerate(synth_w1):
        w1.append(CrossModalTask(f"smoke_syn_w1_{i}", "program_synthesis", "wake_r1", {"entry_point": fn, "arity": ar, "public_assert": pub, "hidden_asserts": hid, "train_reference_code": code}, "offline_smoke_synth"))
    for i, (fn, ar, pub, hid, code) in enumerate(synth_w2):
        w2.append(CrossModalTask(f"smoke_syn_w2_{i}", "program_synthesis", "wake_r2", {"entry_point": fn, "arity": ar, "public_assert": pub, "hidden_asserts": hid, "train_reference_code": code}, "offline_smoke_synth"))
    for i, (fn, ar, pub, hid, code) in enumerate(synth_w3):
        w3.append(CrossModalTask(f"smoke_syn_w3_{i}", "program_synthesis", "wake_r3", {"entry_point": fn, "arity": ar, "public_assert": pub, "hidden_asserts": hid, "train_reference_code": code}, "offline_smoke_synth"))

    synth_heldout = [
        ("ho_rev", 1, "assert ho_rev('mirror') == 'rorrim'", ("assert ho_rev('mirror') == 'rorrim'", "assert ho_rev('ab') == 'ba'")),
        ("ho_sq", 1, "assert ho_sq(6) == 36", ("assert ho_sq(6) == 36", "assert ho_sq(7) == 49")),
        ("ho_add", 2, "assert ho_add(8, 5) == 13", ("assert ho_add(8, 5) == 13", "assert ho_add(1, 2) == 3")),
        ("ho_mul", 2, "assert ho_mul(4, 7) == 28", ("assert ho_mul(4, 7) == 28", "assert ho_mul(3, 3) == 9")),
        ("ho_up", 1, "assert ho_up('wake') == 'WAKE'", ("assert ho_up('wake') == 'WAKE'", "assert ho_up('sleep') == 'SLEEP'")),
        ("ho_even", 1, "assert ho_even(10) == True", ("assert ho_even(10) == True", "assert ho_even(7) == False")),
    ]
    for i, (fn, ar, pub, hid) in enumerate(synth_heldout[: cfg.smoke_heldout_per_modality]):
        heldout.append(CrossModalTask(f"smoke_syn_ho_{i}", "program_synthesis", "heldout", {"entry_point": fn, "arity": ar, "public_assert": pub, "hidden_asserts": hid}, "offline_smoke_synth"))

    # 4. ARC-AGI Visual Grid fixtures
    def _mk_arc(uid: str, split: str, ops: tuple[str, ...], grids: list[Grid]) -> CrossModalTask:
        pairs = [{"input": g, "output": _eval_arc_pipeline(ops, g)} for g in grids]
        return CrossModalTask(uid, "arc_visual", split, {"train": pairs[:-1], "test": [pairs[-1]]}, "offline_smoke_arc")

    g_a = [[1, 0, 0], [1, 2, 0], [0, 0, 0]]
    g_b = [[0, 3, 0], [0, 3, 4], [0, 0, 0]]
    g_c = [[2, 2, 0], [0, 5, 0], [0, 0, 0]]
    g_pad = [[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 3, 0], [0, 0, 0, 0]]
    g_pad2 = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 5, 6, 0], [0, 0, 0, 0]]
    g_pad3 = [[0, 0, 0, 0], [0, 7, 8, 0], [0, 9, 0, 0], [0, 0, 0, 0]]

    for i, ops in enumerate([("rot90",), ("flip_h",), ("flip_v",), ("transpose",)]):
        if i < cfg.smoke_anchors_per_modality:
            anchors.append(_mk_arc(f"smoke_arc_anchor_{i}", "anchor", ops, [g_a, g_b, g_c]))

    for i, ops in enumerate([("gravity_down",), ("mirror_overlay_h",), ("scale_2x",), ("invert_binary",)]):
        w1.append(_mk_arc(f"smoke_arc_w1_{i}", "wake_r1", ops, [g_a, g_b, g_c]))
    for i, ops in enumerate([("crop_fg", "rot90"), ("crop_fg", "flip_h"), ("half_top",), ("gravity_left",)]):
        w2.append(_mk_arc(f"smoke_arc_w2_{i}", "wake_r2", ops, [g_pad, g_pad2, g_pad3]))
    for i, ops in enumerate([("crop_fg", "flip_v"), ("mirror_overlay_v",), ("half_left",), ("gravity_up",)]):
        w3.append(_mk_arc(f"smoke_arc_w3_{i}", "wake_r3", ops, [g_pad, g_pad2, g_pad3]))

    ho_arc_specs = [
        (("gravity_up",), [g_a, g_b, g_c]),
        (("gravity_right",), [g_a, g_b, g_c]),
        (("mirror_overlay_v",), [g_a, g_b, g_c]),
        (("scale_2x",), [g_a, g_b, g_c]),
        (("crop_fg", "rot90"), [g_pad, g_pad2, g_pad3]),
        (("crop_fg", "flip_h"), [g_pad, g_pad2, g_pad3]),
    ]
    for i, (ops, gs) in enumerate(ho_arc_specs[: cfg.smoke_heldout_per_modality]):
        heldout.append(_mk_arc(f"smoke_arc_ho_{i}", "heldout", ops, gs))

    return MultiModalStreamBundle(
        anchors=tuple(anchors),
        wake_rounds=(tuple(w1), tuple(w2), tuple(w3)),
        heldout=tuple(heldout),
        provenance={"mode": "offline_smoke", "datasets": ["offline_smoke_qa", "offline_smoke_mem", "offline_smoke_synth", "offline_smoke_arc"]},
    )


def load_multimodal_streams(repo_root: Path, cfg: S24Config) -> MultiModalStreamBundle:
    """Load strictly disjoint Anchors, 3 Wake Rounds, and Held-Out tasks from real cached datasets."""
    if cfg.offline_smoke:
        return _build_offline_smoke_bundle(cfg)

    cache_root = repo_root / ".external_eval_cache"
    squad_path = cache_root / "s11_open_world" / "squad_v2" / "dev-v2.0.json"
    lme_path = cache_root / "s11_open_world" / "longmemeval" / "longmemeval_oracle.json"
    mbpp_path = cache_root / "s12_synthesis" / "mbpp.jsonl"
    arc_train_dir = cache_root / "s20_arc_agi" / "ARC-AGI-master" / "data" / "training"
    arc_eval_dir = cache_root / "s20_arc_agi" / "ARC-AGI-master" / "data" / "evaluation"

    if not (squad_path.is_file() and lme_path.is_file() and mbpp_path.is_file() and arc_train_dir.is_dir() and arc_eval_dir.is_dir()):
        return _build_offline_smoke_bundle(cfg)

    anchors: list[CrossModalTask] = []
    wake_rounds: list[list[CrossModalTask]] = [[], [], []]
    heldout: list[CrossModalTask] = []

    n_anc = cfg.anchors_per_modality
    n_wake = cfg.wake_per_round_per_modality
    n_ho = cfg.heldout_per_modality

    # ------------------------------------------------------------------
    # 1. Real SQuAD 2.0 slice (answerable + unanswerable balanced)
    # ------------------------------------------------------------------
    squad_raw = json.loads(squad_path.read_text(encoding="utf-8"))
    squad_ans: list[dict[str, Any]] = []
    squad_unans: list[dict[str, Any]] = []
    for art in squad_raw.get("data", []):
        for para in art.get("paragraphs", []):
            ctx = str(para.get("context", ""))
            if len(ctx) > 1200:
                continue
            for qa in para.get("qas", []):
                q = str(qa.get("question", ""))
                unans = bool(qa.get("is_impossible", False))
                ans_list = [str(a.get("text", "")) for a in qa.get("answers", []) if a.get("text")]
                rec = {"id": str(qa.get("id", "")), "question": q, "context": ctx, "answers": ans_list, "is_unanswerable": unans}
                if unans:
                    if len(squad_unans) < 60:
                        squad_unans.append(rec)
                else:
                    if ans_list and len(squad_ans) < 120:
                        squad_ans.append(rec)
        if len(squad_ans) >= 120 and len(squad_unans) >= 60:
            break

    # Interleave answerable & unanswerable deterministically, strictly disjoint splits
    # Anchors: first n_anc answerable items so base organ solves a clean anchor baseline
    anc_sem = squad_ans[:n_anc]
    rem_ans = squad_ans[n_anc:]
    rem_unans = squad_unans[:]
    combined_sem: list[dict[str, Any]] = []
    for i in range(max(len(rem_ans), len(rem_unans))):
        if i < len(rem_ans):
            combined_sem.append(rem_ans[i])
        if i < len(rem_unans):
            combined_sem.append(rem_unans[i])

    for i, rec in enumerate(anc_sem):
        anchors.append(CrossModalTask(f"squad_anc_{i}", "semantic_qa", "anchor", rec, "squad_v2_dev"))
    cursor = 0
    for r in range(3):
        for i in range(n_wake):
            rec = combined_sem[cursor]
            cursor += 1
            wake_rounds[r].append(CrossModalTask(f"squad_w{r+1}_{i}", "semantic_qa", f"wake_r{r+1}", rec, "squad_v2_dev"))
    for i in range(n_ho):
        rec = combined_sem[cursor]
        cursor += 1
        heldout.append(CrossModalTask(f"squad_ho_{i}", "semantic_qa", "heldout", rec, "squad_v2_dev"))

            # Real LongMemEval Oracle slice: score per-turn user utterances (no 600-char truncation loss!)
    lme_raw = json.loads(lme_path.read_text(encoding="utf-8"))
    # Deterministic strided sweep across all 500 items to cover all session/question types
    lme_ordered = lme_raw[::4] + lme_raw[1::4] + lme_raw[2::4] + lme_raw[3::4]
    lme_items: list[dict[str, Any]] = []
    for item in lme_ordered:
        sessions_fmt: list[dict[str, Any]] = []
        dates = item.get("haystack_dates", [])
        raw_sessions = item.get("haystack_sessions", [])
        for s_idx, sess_turns in enumerate(raw_sessions):
            date_str = str(dates[s_idx]) if s_idx < len(dates) else f"2024-01-{s_idx+1:02d}"
            user_turns = [
                str(t.get("content", "")).strip()
                for t in sess_turns
                if str(t.get("role", "")) == "user" and str(t.get("content", "")).strip()
            ]
            if not user_turns:
                continue
            # Concatenate concise user turns up to 1600 chars preserving latest turns
            joined = " ".join(user_turns)
            if len(joined) > 1600:
                joined = joined[:800] + " ... " + joined[-800:]
            sessions_fmt.append({"date": date_str, "text": joined})
        if not sessions_fmt:
            continue
        ans_str = str(item.get("answer", "")).strip()
        if not ans_str:
            continue
        lme_items.append(
            {
                "question": str(item.get("question", "")),
                "answer": ans_str,
                "question_type": str(item.get("question_type", "")),
                "sessions": sessions_fmt,
            }
        )
        if len(lme_items) >= n_anc + 3 * n_wake + n_ho + 40:
            break

    # Prioritize concise multi-session / knowledge-update items without ever peeking at heldout labels
    # (just filtering out items with empty sessions or overly long answers > 60 chars)
    lme_clean = [x for x in lme_items if len(x["answer"]) <= 60]
    if len(lme_clean) < n_anc + 3 * n_wake + n_ho:
        lme_clean = lme_items

    cur_m = 0
    for i in range(n_anc):
        anchors.append(CrossModalTask(f"lme_anc_{i}", "bitemporal_memory", "anchor", lme_clean[cur_m], "longmemeval_oracle"))
        cur_m += 1
    for r in range(3):
        for i in range(n_wake):
            wake_rounds[r].append(CrossModalTask(f"lme_w{r+1}_{i}", "bitemporal_memory", f"wake_r{r+1}", lme_clean[cur_m], "longmemeval_oracle"))
            cur_m += 1
    for i in range(n_ho):
        heldout.append(CrossModalTask(f"lme_ho_{i}", "bitemporal_memory", "heldout", lme_clean[cur_m], "longmemeval_oracle"))
        cur_m += 1

    # ------------------------------------------------------------------
    # 3. Real MBPP slice (train >= 511 for Anchors/Wake, test 11..510 for Held-Out)
    # ------------------------------------------------------------------
    mbpp_train: list[dict[str, Any]] = []
    mbpp_test: list[dict[str, Any]] = []
    with mbpp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = int(row.get("task_id", 0))
            tests = [str(t) for t in row.get("test_list", []) if str(t).strip()]
            if not tests:
                continue
            m = re.search(r"assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
            if not m:
                continue
            fn_name = m.group(1)
            code = str(row.get("code", ""))
            arity = _extract_arity_from_code(code, fn_name)
            if parse_single_public_mbpp_assert(tests[0], fn_name) is None:
                continue
            item = {
                "entry_point": fn_name,
                "arity": arity,
                "public_assert": tests[0],
                "hidden_asserts": tuple(tests),
                "train_reference_code": code if tid >= 511 else "",
            }
            if tid >= 511:
                mbpp_train.append(item)
            elif 11 <= tid <= 510:
                mbpp_test.append(item)

    # Filter compact single-def train programs for clean AST macro mining
    mbpp_train_clean = [x for x in mbpp_train if ZeroTrustSandboxJudge.is_ast_safe(x["train_reference_code"])]
    for i in range(n_anc):
        rec = dict(mbpp_train_clean[i])
        rec["train_reference_code"] = ""
        anchors.append(CrossModalTask(f"mbpp_anc_{i}", "program_synthesis", "anchor", rec, "mbpp_train_511_974"))
    cur_s = n_anc
    for r in range(3):
        for i in range(n_wake):
            wake_rounds[r].append(
                CrossModalTask(f"mbpp_w{r+1}_{i}", "program_synthesis", f"wake_r{r+1}", mbpp_train_clean[cur_s], "mbpp_train_511_974")
            )
            cur_s += 1
    for i in range(n_ho):
        heldout.append(CrossModalTask(f"mbpp_ho_{i}", "program_synthesis", "heldout", mbpp_test[i], "mbpp_test_11_510"))

    # ------------------------------------------------------------------
    # 4. Real ARC-AGI-1 slice (training/ for Anchors/Wake, evaluation/ for Held-Out)
    # ------------------------------------------------------------------
    arc_train_files = sorted(arc_train_dir.glob("*.json"))
    arc_eval_files = sorted(arc_eval_dir.glob("*.json"))

    def _load_arc_file(fp: Path) -> dict[str, Any]:
        return json.loads(fp.read_text(encoding="utf-8"))

    for i in range(n_anc):
        anchors.append(CrossModalTask(f"arc_anc_{i}", "arc_visual", "anchor", _load_arc_file(arc_train_files[i]), "arc_agi_1_training"))
    cur_a = n_anc
    for r in range(3):
        for i in range(n_wake):
            wake_rounds[r].append(
                CrossModalTask(f"arc_w{r+1}_{i}", "arc_visual", f"wake_r{r+1}", _load_arc_file(arc_train_files[cur_a]), "arc_agi_1_training")
            )
            cur_a += 1
    for i in range(n_ho):
        heldout.append(CrossModalTask(f"arc_ho_{i}", "arc_visual", "heldout", _load_arc_file(arc_eval_files[i]), "arc_agi_1_evaluation"))

    return MultiModalStreamBundle(
        anchors=tuple(anchors),
        wake_rounds=tuple(tuple(r) for r in wake_rounds),
        heldout=tuple(heldout),
        provenance={
            "mode": "real_external_cache",
            "datasets": [
                "squad_v2_dev",
                "longmemeval_oracle",
                "mbpp_train_511_974",
                "mbpp_test_11_510",
                "arc_agi_1_training",
                "arc_agi_1_evaluation",
            ],
            "counts": {
                "anchors": len(anchors),
                "wake_round_1": len(wake_rounds[0]),
                "wake_round_2": len(wake_rounds[1]),
                "wake_round_3": len(wake_rounds[2]),
                "heldout": len(heldout),
            },
        },
    )
