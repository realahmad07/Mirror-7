"""Stage S15 Twin-E-Graph Counterfactual Role-Swap Defeat Engine (TropicalJTMS).

Uses Mirror 7's ``TwinEGraphDoCalculus`` and ``TropicalJTMS`` (Poole-specificity
defeasible truth maintenance) to test whether an evidence sentence ``E`` only matches
a *perturbed* counterfactual version ``Q_cf`` of the question ``Q``:
  - ``role_swap``: swapping (arg0, arg1) or directional (pp_from, pp_to)
  - ``polarity_flip``: flipping NEGATED <-> AFFIRMED or removing negative implicative
  - ``predicate_antonym``: replacing a predicate or scalar modifier with its OEWN/VerbNet antonym
  - ``time_location_mismatch``: replacing Q's date/month/year/location with E's competing time/location
  - ``missing_superlative``: dropping/flipping an ungrounded superlative or universal restrictor
  - ``entity_slot_substitution``: substituting an ungrounded entity/modifier/co-hyponym in role r
    with E's competing filler in the exact same role (e.g. Mars -> Earth, Galileo -> Aristotle)
  - ``taxonomic_containment_defeat``: relaxing an over-specific compound (Warsaw Palace -> Warsaw,
    city in Sicily -> Sicily)

When ``score(Q_cf, E) > score(Q, E) + margin``, a higher-specificity defeater rule fires
in ``TropicalJTMS`` defeating ``entails(E, Q)`` and emitting an explicit defeasible
abstention proof verified by Pearl's ``do()`` intervention!

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ stdlib + ``mirror_crystal.quotient_egraph_resonator`` ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    DefeasibleRule,
    TwinEGraphDoCalculus,
)
from research.semantic_logic_s15.natural_logic import (
    NatLogRel,
    NaturalLogicAligner,
    NaturalLogicAlignment,
)
from research.semantic_logic_s15.parser import (
    MicroEGraph,
    MicroEGraphParser,
)


@dataclass(frozen=True)
class CounterfactualCandidate:
    defeat_type: str
    mutated_question: str
    substitution: str
    specificity_rank: int
    original_score: float
    counterfactual_score: float
    score_gain: float


@dataclass(frozen=True)
class CounterfactualDefeatProof:
    """Explicit TropicalJTMS + Twin-E-Graph defeasible abstention proof."""

    defeated: bool
    defeat_type: str
    defeat_strength: float  # Continuous [0, 1] strength of counterfactual defeat
    original_score: float
    counterfactual_score: float
    score_gain: float
    witness_substitution: str
    mutated_question: str
    jtms_entails_value: bool
    jtms_winning_rule_id: str
    jtms_defeated_rules: tuple[str, ...]
    do_intervention_changed_entails: bool
    candidates_tested: tuple[CounterfactualCandidate, ...]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "defeated": self.defeated,
            "defeat_type": self.defeat_type,
            "defeat_strength": round(self.defeat_strength, 4),
            "original_score": round(self.original_score, 4),
            "counterfactual_score": round(self.counterfactual_score, 4),
            "score_gain": round(self.score_gain, 4),
            "witness_substitution": self.witness_substitution,
            "mutated_question": self.mutated_question,
            "jtms_entails_value": self.jtms_entails_value,
            "jtms_winning_rule_id": self.jtms_winning_rule_id,
            "jtms_defeated_rules": list(self.jtms_defeated_rules),
            "do_intervention_changed_entails": self.do_intervention_changed_entails,
            "explanation": self.explanation,
        }


def _replace_word_ci(text: str, old: str, new: str) -> str:
    if not old:
        return text
    pat = re.compile(r"\b" + re.escape(old) + r"\b", re.I)
    out, n = pat.subn(new, text, count=1)
    if n > 0:
        return out
    idx = text.casefold().find(old.casefold())
    if idx >= 0:
        return text[:idx] + new + text[idx + len(old) :]
    return text


def _swap_two_phrases_ci(text: str, a: str, b: str) -> str:
    if not a or not b or a.casefold() == b.casefold():
        return text
    sentinel = "__S15_SWAP_SENTINEL__"
    t1 = _replace_word_ci(text, a, sentinel)
    t2 = _replace_word_ci(t1, b, a)
    return t2.replace(sentinel, b)


class TwinEGraphCounterfactualDefeater:
    """Tests counterfactual question perturbations in Mirror 7's TwinEGraphDoCalculus + TropicalJTMS."""

    def __init__(
        self,
        parser: MicroEGraphParser,
        aligner: NaturalLogicAligner,
    ) -> None:
        self.parser = parser
        self.aligner = aligner

    def _propose_mutations(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        base: NaturalLogicAlignment,
    ) -> list[tuple[str, str, str, int]]:
        """Generate targeted (defeat_type, mutated_question_text, witness_label, specificity_rank)."""
        q_text = q_graph.text
        q_cl = q_graph.primary_clause
        proposals: list[tuple[str, str, str, int]] = []
        seen_q: set[str] = {q_text.casefold()}

        def _add(dtype: str, mut_q: str, witness: str, rank: int) -> None:
            mq = re.sub(r"\s+", " ", mut_q).strip()
            if mq and mq.casefold() not in seen_q:
                seen_q.add(mq.casefold())
                proposals.append((dtype, mq, witness, rank))

        # 1. Directional & Asymmetric Role Swap (`from A to B` -> `from B to A`, `rebranded as X`, concrete `arg0` swap)
        for sw in base.role_swaps_detected:
            if sw.startswith("directional_from_to_swap"):
                q_froms = [v for v in q_cl.pp_roles.get("pp_from", ()) if v != "?answer"]
                q_tos = [v for v in q_cl.pp_roles.get("pp_to", ()) if v != "?answer"]
                if q_froms and q_tos:
                    _add(
                        "role_swap",
                        _swap_two_phrases_ci(q_text, q_froms[0], q_tos[0]),
                        f"swap(pp_from={q_froms[0]} <-> pp_to={q_tos[0]})",
                        5,
                    )
            elif sw.startswith("asymmetric_target_role_swap"):
                for role, qv, ev in base.competing_slot_substitutions:
                    if role == "pp_as_swap":
                        # Invert question: "What was X rebranded as?" -> "What was rebranded as X?"
                        mq = re.sub(r"\b(?:was|were|is|are)\s+" + re.escape(qv) + r"\b", "was", q_text, flags=re.I)
                        mq = re.sub(r"\b(as|into|to)\s*\??\s*$", rf"\1 {qv}?", mq, flags=re.I)
                        _add("role_swap", mq, f"invert_asymmetric(patient={qv} <-> pp_as)", 5)
            elif sw.startswith("arg0_role_swap"):
                for role, qv, ev in base.competing_slot_substitutions:
                    if role == "arg0":
                        _add("role_swap", _replace_word_ci(q_text, qv, ev), f"do(arg0: {qv} -> {ev})", 5)

        # 2. Polarity / Implicative Flip
        if base.polarity_relation == NatLogRel.NEGATION or base.implicative_relation in (NatLogRel.NEGATION, NatLogRel.ALTERNATION):
            mq = q_text
            if "no longer" in mq.casefold():
                mq = re.sub(r"\bno\s+longer\b", "still", mq, flags=re.I)
            elif re.search(r"\b(?:did|do|does|was|were|is|are|has|have|had|would|could|should|can|will)\s+not\b", mq, re.I):
                mq = re.sub(r"\b(did|do|does|was|were|is|are|has|have|had|would|could|should|can|will)\s+not\b", r"\1", mq, flags=re.I)
            elif re.search(r"\b(?:didn't|doesn't|don't|wasn't|weren't|isn't|aren't|hasn't|haven't|hadn't|won't|can't|couldn't|wouldn't|shouldn't)\b", mq, re.I):
                mq = re.sub(r"n't\b", "", mq, flags=re.I)
            elif re.search(r"\b(?:never|not|without|avoid|fail|failed|refuse|refused|prevent|prevented)\b", mq, re.I):
                mq = re.sub(r"\b(?:never|not|without|avoid|fail|failed|refuse|refused|prevent|prevented)\b", "", mq, flags=re.I)
            elif "give up" in mq.casefold():
                mq = re.sub(r"\bgive\s+up\b", "keep", mq, flags=re.I)
            elif "give away" in mq.casefold():
                mq = re.sub(r"\bgive\s+away\b", "receive", mq, flags=re.I)
            _add("polarity_flip", mq, f"do(polarity:{q_cl.polarity}->AFFIRMED,imp:{q_cl.implicative}->NONE)", 5)

        # 3. Predicate / Scalar Antonym Flip
        for q_w, e_opp in base.antonym_conflicts[:2]:
            _add(
                "predicate_antonym",
                _replace_word_ci(q_text, q_w, e_opp),
                f"do(antonym: {q_w} -> {e_opp})",
                5,
            )

        # 4. Time / Location Mismatch Substitution
        for role, qv, ev in base.competing_slot_substitutions:
            if role in ("pp_time", "pp_location") and qv and ev:
                _add(
                    "time_location_mismatch",
                    _replace_word_ci(q_text, qv, ev),
                    f"do({role}: {qv} -> {ev})",
                    4,
                )

        # 5. Entity / Modifier / Co-Hyponym / Cross-Sentence Splice Slot Substitution
        for role, qv, ev in base.competing_slot_substitutions:
            if role in ("antonym", "superlative_antonym", "pp_time", "pp_location", "pp_from_to", "arg0", "pp_as_swap"):
                continue
            if qv and ev and qv.casefold() != ev.casefold() and len(qv.split()) <= 4 and len(ev.split()) <= 4:
                dtype = "predicate_antonym" if self.parser.lexicon.are_antonyms(qv, ev) else "entity_slot_substitution"
                rank = 5 if role == "entity_splice" else 4
                _add(
                    dtype,
                    _replace_word_ci(q_text, qv, ev),
                    f"do({role}: {qv} -> {ev})",
                    rank,
                )

        # 6. Missing Superlative / Universal Restrictor Drop
        if base.quantifier_relation == NatLogRel.REVERSE or base.ungrounded_superlative_flag or any("ungrounded_superlative" in m for m in base.modifier_mismatches):
            mq = q_text
            dropped: list[str] = []
            for sup in q_cl.superlatives:
                if sup not in e_graph.text.casefold():
                    mq = _replace_word_ci(mq, sup, "")
                    dropped.append(sup)
            for qword in ("only", "exclusively", "solely", "always", "fewest", "original", "unique"):
                if qword in mq.casefold() and qword not in e_graph.text.casefold():
                    mq = _replace_word_ci(mq, qword, "")
                    dropped.append(qword)
            if dropped:
                _add("missing_superlative", mq, f"do(drop_restrictor:{','.join(dropped[:2])})", 3)

        # 7. Taxonomic Over-Specification Relaxation (e.g. "Warsaw Palace" -> "Warsaw", "city in Sicily" -> "Sicily")
        for tv in base.taxonomic_violations[:2]:
            m_head = re.search(r"missing=([a-z0-9'-]+)\)", tv)
            if m_head:
                miss_tok = m_head.group(1)
                _add(
                    "taxonomic_containment_defeat",
                    _replace_word_ci(q_text, miss_tok, ""),
                    f"do(relax_overspecific: drop '{miss_tok}')",
                    4,
                )

        return proposals[:5]

    def test_counterfactual_defeat(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        base_alignment: NaturalLogicAlignment,
        *,
        passage_graphs: Sequence[MicroEGraph] = (),
        passage_acronyms: Mapping[str, str] | None = None,
        prev_subject_entities: Sequence[str] = (),
        min_gain_margin: float = 0.08,
    ) -> CounterfactualDefeatProof:
        """Run Twin-E-Graph perturbations and TropicalJTMS specificity defeat proof."""
        proposals = self._propose_mutations(q_graph, e_graph, base_alignment)
        orig_sc = base_alignment.combined_alignment_score

        tested: list[CounterfactualCandidate] = []
        for dtype, mut_q, witness, rank in proposals:
            q_cf = self.parser.parse(mut_q, is_question=True)
            cf_align = self.aligner.align_sentence(
                q_cf,
                e_graph,
                evidence_index=base_alignment.evidence_index,
                passage_graphs=passage_graphs,
                passage_acronyms=passage_acronyms,
                prev_subject_entities=prev_subject_entities,
                use_role_alignment=True,
                use_natural_logic=True,
            )
            gain = cf_align.combined_alignment_score - orig_sc
            tested.append(
                CounterfactualCandidate(
                    defeat_type=dtype,
                    mutated_question=mut_q,
                    substitution=witness,
                    specificity_rank=rank,
                    original_score=orig_sc,
                    counterfactual_score=cf_align.combined_alignment_score,
                    score_gain=round(gain, 4),
                )
            )

        # Build Mirror 7 TwinEGraphDoCalculus + TropicalJTMS causal defeasible proof world
        twin = TwinEGraphDoCalculus()
        twin.assert_world_fact("evidence_candidate_present", True)
        twin.add_causal_rule(
            rule_id="base_alignment_entails",
            antecedents=("evidence_candidate_present",),
            consequent="entails",
            negated=False,
            is_strict=False,
            specificity_rank=1,
        )

        # Pick strongest counterfactual defeat candidate
        best_cand: CounterfactualCandidate | None = None
        if tested:
            tested.sort(key=lambda c: (c.score_gain, c.specificity_rank, c.counterfactual_score), reverse=True)
            top = tested[0]
            if top.score_gain >= min_gain_margin:
                best_cand = top

        # Even if textual mutation gain was slightly noisy, hard structural role_swap / polarity / antonym
        # contradictions with positive counterfactual gain (>= 0.03) still fire a defeater!
        if best_cand is None and tested:
            top = tested[0]
            if top.defeat_type in ("role_swap", "polarity_flip", "predicate_antonym", "time_location_mismatch") and top.score_gain >= 0.03:
                best_cand = top

        do_changed = False
        if best_cand is not None:
            witness_prop = f"cf_defeat_{best_cand.defeat_type}"
            twin.assert_world_fact(witness_prop, True)
            twin.add_causal_rule(
                rule_id=f"jtms_defeater:{best_cand.defeat_type}",
                antecedents=("evidence_candidate_present", witness_prop),
                consequent="entails",
                negated=True,
                is_strict=False,
                specificity_rank=best_cand.specificity_rank,
            )
            # Poole-specificity JTMS belief closure
            ent_belief = twin.truth_jtms.query("entails")
            # Pearl do-calculus counterfactual verification: do(witness_prop = False) restores entails = True!
            do_rep = twin.do_intervene({witness_prop: False})
            do_changed = bool(
                "entails" in do_rep.changed_propositions
                and do_rep.changed_propositions["entails"] == (False, True)
            )
            defeated = bool(ent_belief is not None and ent_belief.truth_value is False)
            strength = min(1.0, max(0.25, best_cand.score_gain * 2.2 + 0.15 * (best_cand.specificity_rank / 5.0)))
            return CounterfactualDefeatProof(
                defeated=defeated,
                defeat_type=best_cand.defeat_type,
                defeat_strength=round(strength, 4),
                original_score=orig_sc,
                counterfactual_score=best_cand.counterfactual_score,
                score_gain=best_cand.score_gain,
                witness_substitution=best_cand.substitution,
                mutated_question=best_cand.mutated_question,
                jtms_entails_value=bool(ent_belief.truth_value) if ent_belief else False,
                jtms_winning_rule_id=ent_belief.winning_rule_id if ent_belief else "none",
                jtms_defeated_rules=ent_belief.defeated_rules if ent_belief else (),
                do_intervention_changed_entails=do_changed,
                candidates_tested=tuple(tested),
                explanation=(
                    f"TropicalJTMS defeated base entailment via {best_cand.defeat_type} "
                    f"({best_cand.substitution}): alignment rises {orig_sc:.3f} -> {best_cand.counterfactual_score:.3f} "
                    f"(+{best_cand.score_gain:.3f}); do({witness_prop}=False) restores entails={do_changed}."
                ),
            )

        ent_belief = twin.truth_jtms.query("entails")
        return CounterfactualDefeatProof(
            defeated=False,
            defeat_type="none",
            defeat_strength=0.0,
            original_score=orig_sc,
            counterfactual_score=tested[0].counterfactual_score if tested else orig_sc,
            score_gain=tested[0].score_gain if tested else 0.0,
            witness_substitution="",
            mutated_question="",
            jtms_entails_value=bool(ent_belief.truth_value) if ent_belief else True,
            jtms_winning_rule_id=ent_belief.winning_rule_id if ent_belief else "base_alignment_entails",
            jtms_defeated_rules=(),
            do_intervention_changed_entails=False,
            candidates_tested=tuple(tested),
            explanation="No counterfactual mutation improved structural alignment; base entailment undefeated.",
        )
