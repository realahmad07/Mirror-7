"""Comprehensive pytest suite for Stage S19 Structured Bi-Temporal Memory & Operator Router.

Covers:
1. Per-session typed memory record extraction + BiTemporalDateResolver (ISO, partial M/D,
   month-day without year, holidays, relative offsets, "Nth of last month").
2. QuotientEGraph attribute equivalence normalization (`stored == moved`, `bought == purchased`,
   e-class invariant 10,240-bit QE-HDC hypervectors).
3. Non-destructive TropicalJTMS bi-temporal supersession (`SUPERSEDES`, `CONTESTED`, `CORROBORATES`)
   verifying both `LATEST_VALUE` ("currently") and `HISTORICAL_VALUE` ("initially") plus
   simultaneous contradiction abstention.
4. All 7 Executable Memory Operators (`LATEST_VALUE`, `HISTORICAL_VALUE`, `MULTI_SESSION_COUNT`,
   `NUMERIC_SUM_DIFF`, `CALENDAR_DATE_DIFF`, `ENTITY_LIST`, `USER_PREFERENCE_PROFILE`).
5. Principled structural abstention (missing entity, multi-word role title integrity,
   missing possessive role, missing coordinate operand, missing quantity qualifier,
   prospective/uncompleted event conflict, pluggable semantic_verifier_hook).
6. Freeze lock (`SolverFrozenError`), zero post-freeze memory writes, AST zero-LLM/zero-leakage
   audit, and offline-smoke evaluation harness.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

import pytest

from research.open_world.contracts import (
    ConversationSession,
    ConversationTurn,
    OpenWorldObservation,
    OpenWorldTrainingExample,
    SolverFrozenError,
)
from research.structured_memory_s19.evaluation.run_s19_evaluation import (
    audit_s19_isolation_and_constraints,
    run_s19_evaluation,
)
from research.structured_memory_s19.memory_records import (
    AttributeEGraphNormalizer,
    BiTemporalDateResolver,
    BiTemporalMemoryStore,
    S19Config,
    extract_quantities,
)
from research.structured_memory_s19.solver import (
    LongMemEvalS19StreamingSolver,
    StructuredMemoryS19Solver,
)


def _mk_sess(sid: str, sdate: str, turns: list[tuple[str, str]]) -> ConversationSession:
    return ConversationSession(
        session_id=sid,
        session_date=sdate,
        turns=tuple(
            ConversationTurn(f"{sid}::t{i}", sid, i, role, text)
            for i, (role, text) in enumerate(turns)
        ),
    )


def _mk_obs(qid: str, question: str, qdate: str, sessions: Sequence[ConversationSession]) -> OpenWorldObservation:
    return OpenWorldObservation(
        task_id=qid,
        benchmark_id="longmemeval",
        split="hidden_eval",
        task_kind="long_memory_qa",
        prompt_text=f"Question date: {qdate}",
        question_text=question,
        sessions=tuple(sessions),
        question_date=qdate,
    )


def test_bitemporal_date_resolver_full_partial_relative_and_holidays() -> None:
    obs_ts = "2023/03/26 (Sun) 10:07"
    dt_md, mo_md, exp_md = BiTemporalDateResolver.resolve_event_date(
        "I attended the Holi celebration on February 26th.", obs_ts
    )
    assert exp_md is True and dt_md == date(2023, 2, 26) and mo_md == 2

    dt_slash, _, exp_sl = BiTemporalDateResolver.resolve_event_date(
        "I saw a house I loved on 3/1.", "2022/03/02 (Wed) 04:59"
    )
    assert exp_sl is True and dt_slash == date(2022, 3, 1)

    dt_yest, _, _ = BiTemporalDateResolver.resolve_event_date(
        "I finished restoring the kayak yesterday.", "2024/05/01 (Wed) 08:00"
    )
    assert dt_yest == date(2024, 4, 30)

    dt_nth, _, _ = BiTemporalDateResolver.resolve_event_date(
        "I got a silver necklace on the 15th of last month.", "2023/05/23 (Tue) 18:55"
    )
    assert dt_nth == date(2023, 4, 15)

    dt_val, _, _ = BiTemporalDateResolver.resolve_event_date(
        "What airline did I fly on Valentine's Day?", "2023/04/01 (Sat) 09:00", is_query=True
    )
    assert dt_val == date(2023, 2, 14)


def test_quantity_extractor_compound_time_currency_and_units() -> None:
    qtys = extract_quantities("It took an hour and a half and cost $140 with a 20% discount.")
    classes = {q.unit_class: q.value for q in qtys}
    assert classes["time_min"] == pytest.approx(90.0)
    assert classes["currency"] == pytest.approx(140.0)
    assert classes["percent"] == pytest.approx(20.0)


def test_quotient_egraph_attribute_equivalence_and_hv_invariance() -> None:
    norm = AttributeEGraphNormalizer(enable_egraph=True)
    assert norm.normalize("stored") == norm.normalize("moved") == norm.normalize("kept")
    assert norm.normalize("bought") == norm.normalize("purchased")
    assert norm.normalize("started") == norm.normalize("began")
    assert norm.normalize("finished") == norm.normalize("completed")
    # QE-HDC invariant: equivalent attributes share identical 10,240-bit HV!
    hv1 = norm.eclass_hv(norm.normalize("stored"))
    hv2 = norm.eclass_hv(norm.normalize("relocated"))
    assert hv1 == hv2 and hv1 != 0


def test_tropical_jtms_supersession_latest_and_historical() -> None:
    sessions = [
        _mk_sess("s1", "2024/01/10 (Wed) 09:00", [("user", "I initially stored my astronomy telescope in the garage.")]),
        _mk_sess("s2", "2024/03/15 (Fri) 14:30", [("user", "Actually I moved my astronomy telescope to the attic last week.")]),
        _mk_sess("s3", "2024/05/01 (Wed) 11:00", [("user", "I cooked vegetable curry for dinner today.")]),
    ]
    store = BiTemporalMemoryStore(config=S19Config())
    store.ingest_sessions(sessions)
    st = store.stats()
    assert st["num_supersedes_edges"] >= 1
    assert st["jtms_defeated_records"] >= 1

    solver = StructuredMemoryS19Solver()
    solver.freeze()
    p_cur = solver.predict(_mk_obs("t_cur", "Where do I currently keep my astronomy telescope?", "2024/06/01", sessions))
    p_init = solver.predict(_mk_obs("t_init", "Where did I initially keep my astronomy telescope?", "2024/06/01", sessions))
    assert not p_cur.abstained and "attic" in (p_cur.predicted_answer or "").casefold()
    assert not p_init.abstained and "garage" in (p_init.predicted_answer or "").casefold()
    assert set(p_cur.cited_evidence_ids) == {"s1", "s2"}
    assert p_cur.memory_writes == 0 and p_init.memory_writes == 0


def test_tropical_jtms_contested_same_day_contradiction_abstains() -> None:
    sessions = [
        _mk_sess("c1", "2024/04/01 (Mon) 10:00", [("user", "My studio locker code is 4821.")]),
        _mk_sess("c2", "2024/04/01 (Mon) 10:00", [("user", "My studio locker code is 9934.")]),
    ]
    solver = StructuredMemoryS19Solver()
    solver.freeze()
    pred = solver.predict(_mk_obs("t_conf", "What is my studio locker code?", "2024/04/05", sessions))
    assert pred.abstained is True
    assert pred.abstain_reason == "unresolved_contested_slot"
    assert pred.cited_evidence_ids == ()
    assert set(pred.metadata["inspected_session_ids"]) >= {"c1", "c2"}


def test_executable_operators_date_diff_numeric_sum_diff_count_and_preference() -> None:
    solver = StructuredMemoryS19Solver()
    solver.freeze()

    # 1. CALENDAR_DATE_DIFF (2 events with partial month-day dates!)
    s_date = [
        _mk_sess("d1", "2023/03/26 (Sun) 10:00", [("user", "I attended the spring lantern festival on February 26th.")]),
        _mk_sess("d2", "2023/03/26 (Sun) 22:00", [("user", "I attended the harbor concert on March 19th.")]),
    ]
    p_dd = solver.predict(_mk_obs("op_dd", "How many days had passed between the spring lantern festival and the harbor concert?", "2023/04/01", s_date))
    assert not p_dd.abstained and p_dd.metadata["operator"] == "CALENDAR_DATE_DIFF"
    assert "21" in (p_dd.predicted_answer or "")

    # 2. NUMERIC_SUM_DIFF (coordinated sum + unit conversion)
    s_sum = [
        _mk_sess("n1", "2023/05/01 (Mon) 09:00", [("user", "I bought a car cover for $85 yesterday.")]),
        _mk_sess("n2", "2023/05/05 (Fri) 12:00", [("user", "I also purchased detailing spray for $55 today.")]),
    ]
    p_sum = solver.predict(_mk_obs("op_sum", "What is the total cost of the car cover and detailing spray I purchased?", "2023/05/10", s_sum))
    assert not p_sum.abstained and p_sum.metadata["operator"] == "NUMERIC_SUM_DIFF"
    assert "140" in (p_sum.predicted_answer or "")

    # 3. MULTI_SESSION_COUNT (with exclusion filter!)
    s_cnt = [
        _mk_sess("m1", "2023/05/01 (Mon) 09:00", [("user", "I have been working on my solar greenhouse project this spring.")]),
        _mk_sess("m2", "2023/05/04 (Thu) 09:00", [("user", "I am also working on my thesis project about robotics.")]),
        _mk_sess("m3", "2023/05/08 (Mon) 09:00", [("user", "My ceramic pottery project is keeping me busy every evening.")]),
    ]
    p_cnt = solver.predict(_mk_obs("op_cnt", "How many projects have I been working on simultaneously, excluding my thesis?", "2023/05/15", s_cnt))
    assert not p_cnt.abstained and p_cnt.metadata["operator"] == "MULTI_SESSION_COUNT"
    assert p_cnt.predicted_answer == "2"

    # 4. USER_PREFERENCE_PROFILE (never falsely abstains!)
    s_pref = [
        _mk_sess("pr1", "2023/05/20 (Sat) 10:00", [("user", "I love cooking with homegrown cherry tomatoes, fresh basil, and mint from my balcony garden.")]),
        _mk_sess("pr2", "2023/05/21 (Sun) 10:00", [("user", "I renewed my driver license at the DMV today.")]),
    ]
    p_pref = solver.predict(_mk_obs("op_pref", "What should I serve for dinner this weekend with my homegrown ingredients?", "2023/05/24", s_pref))
    assert not p_pref.abstained and p_pref.metadata["operator"] == "USER_PREFERENCE_PROFILE"
    assert "cherry tomatoes" in (p_pref.predicted_answer or "").casefold()
    assert p_pref.cited_evidence_ids == ("pr1",)


def test_principled_structural_abstention_and_pluggable_hook() -> None:
    sessions = [
        _mk_sess("a1", "2023/05/20 (Sat) 09:00", [("user", "I received a stand mixer as a birthday gift from my sister.")]),
        _mk_sess("a2", "2023/05/22 (Mon) 11:00", [("user", "I lead a team of 4 engineers in my new role as Senior Software Engineer. My manager Rachel helps.")]),
        _mk_sess("a3", "2023/05/24 (Wed) 12:00", [("user", "I have a 20-gallon aquarium tank with neon tetras.")]),
        _mk_sess("a4", "2023/05/26 (Fri) 14:00", [("user", "I'm considering pursuing a Master's degree in Computer Science next year.")]),
    ]
    solver = StructuredMemoryS19Solver()
    solver.freeze()

    # Missing possessive role ("dad" vs "sister")
    p1 = solver.predict(_mk_obs("abs1", "What did my dad give me as a birthday gift?", "2023/05/30", sessions))
    assert p1.abstained and "missing_possessive_role" in p1.abstain_reason

    # Multi-word proper title integrity ("Software Engineer Manager" vs "Senior Software Engineer ... manager Rachel")
    p2 = solver.predict(_mk_obs("abs2", "How many engineers do I lead in my new role as Software Engineer Manager?", "2023/05/30", sessions))
    assert p2.abstained and "missing_proper_entity" in p2.abstain_reason

    # Missing explicit numeric qualifier ("30-gallon" vs "20-gallon")
    p3 = solver.predict(_mk_obs("abs3", "How many fish are in my 30-gallon tank?", "2023/05/30", sessions))
    assert p3.abstained and "missing_question_quantity" in p3.abstain_reason

    # Prospective / uncompleted event conflict ("completion of my Master's degree" vs "considering pursuing")
    p4 = solver.predict(_mk_obs("abs4", "How many years did I spend up to the completion of my Master's degree?", "2023/05/30", sessions))
    assert p4.abstained and "uncompleted_prospective_event" in p4.abstain_reason

    # Missing required typed slot value ("what time" when session mentions gift without a clock time)
    p4b = solver.predict(_mk_obs("abs4b", "What time did my sister give me my birthday gift?", "2023/05/30", sessions))
    assert p4b.abstained and "missing_required_slot_value:clock_time" in p4b.abstain_reason

    # Pluggable semantic_verifier_hook (ready for Stage S15 integration!)
    hook_solver = StructuredMemoryS19Solver(
        semantic_verifier_hook=lambda q, op, st: {"abstain": True, "reason": "s15_role_conflict"}
    )
    hook_solver.freeze()
    p5 = hook_solver.predict(_mk_obs("abs5", "What did my sister give me?", "2023/05/30", sessions))
    assert p5.abstained and p5.abstain_reason == "s15_role_conflict"


def test_freeze_lock_streaming_solver_and_offline_smoke_governance() -> None:
    solver = StructuredMemoryS19Solver()
    s1 = _mk_sess("fs1", "2023/05/01 (Mon) 10:00", [("user", "My favorite city is Kyoto.")])
    ex = OpenWorldTrainingExample(
        observation=_mk_obs("tr1", "What is my favorite city?", "2023/05/05", [s1]),
        target_answer="Kyoto",
        supporting_evidence_ids=("fs1",),
    )
    solver.fit("longmemeval", [ex])
    solver.freeze()
    with pytest.raises(SolverFrozenError):
        solver.fit("longmemeval", [ex])

    # Streaming solver over synthetic 45-session haystack
    streamer = LongMemEvalS19StreamingSolver(s19_solver=solver, top_k_sessions=6)
    raw_row = {
        "question_id": "stream_test_1",
        "question": "What degree did I graduate with?",
        "question_date": "2023/05/30 (Tue) 10:00",
        "haystack_session_ids": [f"dist_{i}" for i in range(44)] + ["gold_s"],
        "haystack_dates": [f"2023/04/{(i % 28) + 1:02d} (Mon) 10:00" for i in range(44)] + ["2023/05/20 (Sat) 10:00"],
        "haystack_sessions": [[{"role": "user", "content": f"Gardening log number {i}."}] for i in range(44)]
        + [[{"role": "user", "content": "I graduated with a degree in Mechanical Engineering last year."}]],
    }
    res = streamer.predict_raw_row(raw_row)
    assert not res["abstained"]
    assert "mechanical engineering" in res["answer"].casefold()
    assert "gold_s" in res["retrieved_session_ids"]

    # AST zero-LLM / zero-leakage / Py3.11+ audit + offline-smoke end-to-end harness
    audit = audit_s19_isolation_and_constraints()
    assert audit["passed"] is True, f"Isolation audit failed: {audit}"

    smoke = run_s19_evaluation(offline_smoke=True)
    assert smoke["verdict"] == "S19_OFFLINE_SMOKE_PASSED"
    assert smoke["governance"]["passed"] is True
    assert 0.0 < smoke["governance"]["overall_peak_tracemalloc_mb"] < 256.0
    assert 0.0 < smoke["governance"]["peak_process_rss_mb"] < 256.0
    assert smoke["unseen_probes"]["passed"] is True
