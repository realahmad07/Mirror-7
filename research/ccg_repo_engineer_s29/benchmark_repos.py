"""Realistic Multi-File Python Repository Bug-Fix Benchmark (`28` Tasks) & `100`-File Scale Repo.

Every task is a multi-file Python package (`4-12` files) with passing regression tests and
failing bug-reproducing tests. The solver (`CCGRepoRepairEngine`) NEVER receives `task_id`,
`category`, or `expected_hunks` — only the materialized repository directory on disk.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from research.ccg_repo_engineer_s29.contracts import RepoBugTask


def materialize_repo_task(task: RepoBugTask, dest_dir: Path) -> Path:
    """Write all source and test files of `task` cleanly into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in task.files.items():
        p = dest_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.lstrip("\n"), encoding="utf-8")
    for rel, content in task.test_files.items():
        p = dest_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.lstrip("\n"), encoding="utf-8")
    return dest_dir


def _distractor_middleware_files(pkg: str) -> dict[str, str]:
    """Generate realistic multi-file audit/telemetry/tracing distractors executed on failing paths."""
    return {
        f"{pkg}/audit.py": f"""
class AuditTrail:
    def __init__(self) -> None:
        self.events: list[str] = []

    def record(self, tag: str, detail: str) -> int:
        entry = f"{{tag}}:{{detail}}"
        self.events.append(entry)
        count = len(self.events)
        return count

def log_event(trail: AuditTrail, tag: str, detail: str) -> int:
    clean_tag = tag.strip()
    clean_detail = detail.strip()
    return trail.record(clean_tag, clean_detail)
""",
        f"{pkg}/telemetry.py": f"""
from {pkg}.audit import AuditTrail, log_event

def emit_trace(trail: AuditTrail, stage: str, code: int) -> dict[str, int]:
    seq = log_event(trail, stage, str(code))
    status = code + 0
    bucket = seq * 1
    return {{"seq": seq, "status": status, "bucket": bucket}}
""",
        f"{pkg}/headers.py": """
def normalize_headers(raw: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in raw.items():
        nk = k.strip()
        nv = v.strip()
        out[nk] = nv
    return out
""",
        f"{pkg}/context.py": f"""
from {pkg}.audit import AuditTrail
from {pkg}.telemetry import emit_trace
from {pkg}.headers import normalize_headers

def prepare_context(req_id: str, headers: dict[str, str]) -> dict[str, object]:
    trail = AuditTrail()
    norm = normalize_headers(headers)
    t1 = emit_trace(trail, "init", 100)
    t2 = emit_trace(trail, "auth", 200)
    t3 = emit_trace(trail, "route", 201)
    summary = t1["seq"] + t2["seq"] + t3["seq"]
    return {{"req_id": req_id, "headers": norm, "summary": summary, "events": len(trail.events)}}
""",
    }


def build_s29_benchmark_tasks() -> list[RepoBugTask]:
    """Return 28 diverse multi-file Python repository bug-fix tasks."""
    tasks: list[RepoBugTask] = []

    # =========================================================================
    # GROUP A: Single-Hunk Operator / Boundary / Sign / Guard Bugs (8 tasks)
    # =========================================================================
    tasks.append(
        RepoBugTask(
            task_id="repo_01_ledger_bounds",
            category="boundary_single_hunk",
            expected_hunks=1,
            description="Inclusive date range filter uses `<` instead of `<=` across ledger package.",
            files={
                "ledger/__init__.py": "",
                "ledger/models.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class Entry:
    day: int
    amount: int
""",
                "ledger/filters.py": """
from ledger.models import Entry

def in_date_window(entry: Entry, start_day: int, end_day: int) -> bool:
    if entry.day >= start_day and entry.day < end_day:
        return True
    return False
""",
                "ledger/service.py": """
from ledger.models import Entry
from ledger.filters import in_date_window

def total_in_window(entries: list[Entry], start_day: int, end_day: int) -> int:
    total = 0
    for e in entries:
        if in_date_window(e, start_day, end_day):
            total += e.amount
    return total
""",
                "ledger/formatters.py": """
def format_cents(cents: int) -> str:
    return f"${cents / 100:.2f}"
""",
            },
            test_files={
                "test_ledger.py": """
from ledger.models import Entry
from ledger.service import total_in_window
from ledger.formatters import format_cents

def test_interior_entries():
    items = [Entry(2, 100), Entry(5, 250), Entry(9, 400)]
    assert total_in_window(items, 1, 10) == 750

def test_start_boundary_included():
    items = [Entry(1, 50), Entry(3, 75)]
    assert total_in_window(items, 1, 5) == 125

def test_outside_excluded():
    items = [Entry(0, 99), Entry(11, 88)]
    assert total_in_window(items, 1, 10) == 0

def test_empty_ledger():
    assert total_in_window([], 1, 10) == 0

def test_format_cents():
    assert format_cents(1250) == "$12.50"

def test_end_boundary_inclusive():
    items = [Entry(5, 100), Entry(10, 300)]
    assert total_in_window(items, 5, 10) == 400
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_02_billing_discount",
            category="arithmetic_single_hunk",
            expected_hunks=1,
            description="Discount application adds discount instead of subtracting it.",
            files={
                "billing/__init__.py": "",
                "billing/models.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class LineItem:
    price: float
    qty: int
""",
                "billing/discount.py": """
def apply_discount(subtotal: float, discount_amount: float) -> float:
    return subtotal + discount_amount
""",
                "billing/tax.py": """
def add_tax(amount: float, rate: float) -> float:
    return round(amount * (1.0 + rate), 2)
""",
                "billing/invoice.py": """
from billing.models import LineItem
from billing.discount import apply_discount
from billing.tax import add_tax

def compute_invoice(items: list[LineItem], discount: float, tax_rate: float) -> float:
    sub = sum(it.price * it.qty for it in items)
    discounted = apply_discount(sub, discount)
    return add_tax(discounted, tax_rate)
""",
            },
            test_files={
                "test_billing.py": """
from billing.models import LineItem
from billing.invoice import compute_invoice
from billing.tax import add_tax

def test_zero_discount():
    items = [LineItem(50.0, 2)]
    assert compute_invoice(items, 0.0, 0.1) == 110.0

def test_tax_only():
    assert add_tax(200.0, 0.05) == 210.0

def test_empty_invoice():
    assert compute_invoice([], 0.0, 0.1) == 0.0

def test_multi_items_no_discount():
    items = [LineItem(20.0, 3), LineItem(10.0, 4)]
    assert compute_invoice(items, 0.0, 0.0) == 100.0

def test_discount_reduces_invoice():
    items = [LineItem(50.0, 2)]
    assert compute_invoice(items, 20.0, 0.1) == 88.0
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_03_rbac_policy",
            category="guard_single_hunk",
            expected_hunks=1,
            description="Admin permission check uses `or` instead of `and` across auth/policy modules.",
            files={
                "rbac/__init__.py": "",
                "rbac/roles.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class User:
    name: str
    is_active: bool
    is_admin: bool
""",
                "rbac/policy.py": """
from rbac.roles import User

def can_delete_resource(user: User) -> bool:
    return user.is_active or user.is_admin
""",
                "rbac/guard.py": """
from rbac.roles import User
from rbac.policy import can_delete_resource

def authorize_delete(user: User, resource_id: str) -> str:
    if can_delete_resource(user):
        return f"ALLOW:{resource_id}"
    return f"DENY:{resource_id}"
""",
                "rbac/logger.py": """
def format_audit(user_name: str, action: str) -> str:
    return f"{user_name}:{action}"
""",
            },
            test_files={
                "test_rbac.py": """
from rbac.roles import User
from rbac.guard import authorize_delete
from rbac.logger import format_audit

def test_active_admin_allowed():
    u = User("alice", True, True)
    assert authorize_delete(u, "doc1") == "ALLOW:doc1"

def test_inactive_guest_denied():
    u = User("bob", False, False)
    assert authorize_delete(u, "doc1") == "DENY:doc1"

def test_audit_format():
    assert format_audit("alice", "del") == "alice:del"

def test_active_non_admin_denied():
    u = User("carol", True, False)
    assert authorize_delete(u, "doc2") == "DENY:doc2"

def test_inactive_admin_denied():
    u = User("dave", False, True)
    assert authorize_delete(u, "doc3") == "DENY:doc3"
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_04_session_ttl",
            category="state_single_hunk",
            expected_hunks=1,
            description="Session TTL expiration treats exact expiry timestamp as still valid (`>` vs `>=`).",
            files={
                "session/__init__.py": "",
                "session/clock.py": """
def elapsed(now: int, created_at: int) -> int:
    return now - created_at
""",
                "session/store.py": """
from session.clock import elapsed

def is_expired(created_at: int, now: int, ttl: int) -> bool:
    age = elapsed(now, created_at)
    return age > ttl
""",
                "session/manager.py": """
from session.store import is_expired

def get_active_token(tokens: dict[str, int], token_id: str, now: int, ttl: int) -> str | None:
    if token_id not in tokens:
        return None
    if is_expired(tokens[token_id], now, ttl):
        return None
    return token_id
""",
                "session/metrics.py": """
def count_tokens(tokens: dict[str, int]) -> int:
    return len(tokens)
""",
            },
            test_files={
                "test_session.py": """
from session.manager import get_active_token
from session.metrics import count_tokens

def test_fresh_token_valid():
    assert get_active_token({"t1": 100}, "t1", 120, 60) == "t1"

def test_old_token_expired():
    assert get_active_token({"t1": 100}, "t1", 200, 60) is None

def test_missing_token():
    assert get_active_token({"t1": 100}, "t2", 120, 60) is None

def test_count_tokens():
    assert count_tokens({"a": 1, "b": 2}) == 2

def test_exact_ttl_boundary_expired():
    assert get_active_token({"t1": 100}, "t1", 160, 60) is None
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_05_metrics_ratio",
            category="arithmetic_single_hunk",
            expected_hunks=1,
            description="Precision ratio uses integer floor division `//` instead of true float division `/`.",
            files={
                "metrics/__init__.py": "",
                "metrics/counts.py": """
def total_predicted_positive(tp: int, fp: int) -> int:
    return tp + fp
""",
                "metrics/scorer.py": """
from metrics.counts import total_predicted_positive

def precision(tp: int, fp: int) -> float:
    denom = total_predicted_positive(tp, fp)
    if denom == 0:
        return 0.0
    return tp // denom
""",
                "metrics/report.py": """
from metrics.scorer import precision

def format_precision(tp: int, fp: int) -> str:
    p = precision(tp, fp)
    return f"P={p:.2f}"
""",
                "metrics/utils.py": """
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))
""",
            },
            test_files={
                "test_metrics.py": """
from metrics.report import format_precision
from metrics.scorer import precision
from metrics.utils import clamp01

def test_perfect_precision():
    assert precision(5, 0) == 1.0

def test_zero_denominator():
    assert precision(0, 0) == 0.0

def test_zero_tp():
    assert precision(0, 4) == 0.0

def test_clamp():
    assert clamp01(1.5) == 1.0

def test_fractional_precision():
    assert format_precision(3, 1) == "P=0.75"
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_06_scheduler_prio",
            category="guard_single_hunk",
            expected_hunks=1,
            description="Higher priority selection uses `<` instead of `>`.",
            files={
                "sched/__init__.py": "",
                "sched/task.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    job_id: str
    priority: int
""",
                "sched/selector.py": """
from sched.task import Job

def is_higher_priority(a: Job, b: Job) -> bool:
    return a.priority < b.priority
""",
                "sched/dispatcher.py": """
from sched.task import Job
from sched.selector import is_higher_priority

def pick_next(jobs: list[Job]) -> Job | None:
    if not jobs:
        return None
    best = jobs[0]
    for j in jobs[1:]:
        if is_higher_priority(j, best):
            best = j
    return best
""",
                "sched/audit.py": """
def job_label(job_id: str) -> str:
    return f"job:{job_id}"
""",
            },
            test_files={
                "test_sched.py": """
from sched.task import Job
from sched.dispatcher import pick_next
from sched.audit import job_label

def test_empty_queue():
    assert pick_next([]) is None

def test_single_job():
    j = Job("a", 5)
    assert pick_next([j]) == j

def test_equal_priority_keeps_first():
    j1, j2 = Job("a", 5), Job("b", 5)
    assert pick_next([j1, j2]) == j1

def test_label():
    assert job_label("x") == "job:x"

def test_picks_highest_priority():
    jobs = [Job("low", 1), Job("high", 10), Job("mid", 5)]
    assert pick_next(jobs).job_id == "high"
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_07_rate_bucket",
            category="state_single_hunk",
            expected_hunks=1,
            description="Token bucket refill uses `max(capacity, ...)` instead of `min(capacity, ...)`.",
            files={
                "ratelimit/__init__.py": "",
                "ratelimit/clock.py": """
def delta_tokens(elapsed_s: int, rate_per_s: int) -> int:
    return elapsed_s * rate_per_s
""",
                "ratelimit/bucket.py": """
from ratelimit.clock import delta_tokens

def refill(current: int, capacity: int, elapsed_s: int, rate_per_s: int) -> int:
    added = delta_tokens(elapsed_s, rate_per_s)
    return max(capacity, current + added)
""",
                "ratelimit/limiter.py": """
from ratelimit.bucket import refill

def available_after(current: int, capacity: int, elapsed_s: int, rate_per_s: int) -> int:
    return refill(current, capacity, elapsed_s, rate_per_s)
""",
                "ratelimit/stats.py": """
def utilization(used: int, cap: int) -> float:
    return used / cap if cap else 0.0
""",
            },
            test_files={
                "test_ratelimit.py": """
from ratelimit.limiter import available_after
from ratelimit.stats import utilization

def test_exact_full_bucket():
    assert available_after(5, 10, 5, 1) == 10

def test_utilization():
    assert utilization(5, 10) == 0.5

def test_partial_refill_below_capacity():
    assert available_after(2, 10, 3, 1) == 5

def test_overflow_clamped_to_capacity():
    assert available_after(8, 10, 5, 2) == 10
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_08_paginator_slice",
            category="boundary_single_hunk",
            expected_hunks=1,
            description="Paginator slice upper bound drops last element (`end = start + page_size - 1`).",
            files={
                "paging/__init__.py": "",
                "paging/models.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class Page:
    items: list[int]
    page_num: int
""",
                "paging/slicer.py": """
def slice_page(items: list[int], page_num: int, page_size: int) -> list[int]:
    start = (page_num - 1) * page_size
    end = start + page_size - 1
    return items[start:end]
""",
                "paging/api.py": """
from paging.models import Page
from paging.slicer import slice_page

def get_page(items: list[int], page_num: int, page_size: int) -> Page:
    chunk = slice_page(items, page_num, page_size)
    return Page(items=chunk, page_num=page_num)
""",
                "paging/logger.py": """
def page_summary(page_num: int, count: int) -> str:
    return f"p{page_num}:{count}"
""",
            },
            test_files={
                "test_paging.py": """
from paging.api import get_page
from paging.logger import page_summary

def test_empty_items():
    assert get_page([], 1, 3).items == []

def test_summary():
    assert page_summary(2, 5) == "p2:5"

def test_out_of_range_page():
    assert get_page([1, 2], 5, 3).items == []

def test_first_page_full():
    assert get_page([10, 20, 30, 40, 50], 1, 3).items == [10, 20, 30]

def test_second_page_partial():
    assert get_page([10, 20, 30, 40, 50], 2, 3).items == [40, 50]
"""
            },
        )
    )

    # =========================================================================
    # GROUP B: Angelic Expression / Formula / Method / State Bugs (8 tasks)
    # (Require F1X Angelic Forest + Rich AST / S28 CEGIS synthesis; blind op flips fail!)
    # =========================================================================
    tasks.append(
        RepoBugTask(
            task_id="repo_09_window_count",
            category="angelic_formula",
            expected_hunks=1,
            description="Sliding window count returns `n - k` instead of `n - k + 1`.",
            files={
                "window/__init__.py": "",
                "window/spec.py": """
def validate_window(n: int, k: int) -> bool:
    return k > 0 and n >= k
""",
                "window/calc.py": """
from window.spec import validate_window

def count_windows(n: int, k: int) -> int:
    if not validate_window(n, k):
        return 0
    return n - k
""",
                "window/runner.py": """
from window.calc import count_windows

def window_plan(seq: list[int], k: int) -> int:
    return count_windows(len(seq), k)
""",
                "window/audit.py": """
def describe(n: int, k: int) -> str:
    return f"{n}/{k}"
""",
            },
            test_files={
                "test_window.py": """
from window.runner import window_plan
from window.audit import describe

def test_invalid_too_large():
    assert window_plan([1, 2], 5) == 0

def test_invalid_zero_k():
    assert window_plan([1, 2, 3], 0) == 0

def test_describe():
    assert describe(5, 2) == "5/2"

def test_exact_match_window():
    assert window_plan([1, 2, 3], 3) == 1

def test_multiple_windows():
    assert window_plan([1, 2, 3, 4, 5], 3) == 3
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_10_catalog_sort",
            category="angelic_sort",
            expected_hunks=1,
            description="Top-rated catalog sort omits `reverse=True`.",
            files={
                "catalog/__init__.py": "",
                "catalog/item.py": """
def score_of(rec: tuple[str, int]) -> int:
    return rec[1]
""",
                "catalog/sorter.py": """
def sort_by_score_desc(scores: list[int]) -> list[int]:
    return sorted(scores)
""",
                "catalog/query.py": """
from catalog.sorter import sort_by_score_desc

def top_k_scores(scores: list[int], k: int) -> list[int]:
    ordered = sort_by_score_desc(scores)
    return ordered[:k]
""",
                "catalog/logger.py": """
def format_top(vals: list[int]) -> str:
    return ",".join(str(v) for v in vals)
""",
            },
            test_files={
                "test_catalog.py": """
from catalog.query import top_k_scores
from catalog.logger import format_top

def test_empty_catalog():
    assert top_k_scores([], 3) == []

def test_single_item():
    assert top_k_scores([42], 1) == [42]

def test_format_top():
    assert format_top([9, 5]) == "9,5"

def test_top_two_descending():
    assert top_k_scores([3, 10, 7, 1], 2) == [10, 7]
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_11_search_case",
            category="angelic_string",
            expected_hunks=1,
            description="Case-insensitive document search forgets `.lower()` on query/text check.",
            files={
                "search/__init__.py": "",
                "search/doc.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class Doc:
    doc_id: str
    body: str
""",
                "search/matcher.py": """
def matches_query(query: str, text: str) -> bool:
    return query in text
""",
                "search/engine.py": """
from search.doc import Doc
from search.matcher import matches_query

def find_docs(docs: list[Doc], query: str) -> list[str]:
    return [d.doc_id for d in docs if matches_query(query, d.body)]
""",
                "search/stats.py": """
def doc_count(docs: list[object]) -> int:
    return len(docs)
""",
            },
            test_files={
                "test_search.py": """
from search.doc import Doc
from search.engine import find_docs
from search.stats import doc_count

def test_exact_case_match():
    docs = [Doc("1", "python compiler"), Doc("2", "rust borrow")]
    assert find_docs(docs, "python") == ["1"]

def test_no_match():
    docs = [Doc("1", "hello world")]
    assert find_docs(docs, "missing") == []

def test_doc_count():
    assert doc_count([1, 2, 3]) == 3

def test_case_insensitive_match():
    docs = [Doc("1", "Crystal Graph Engine"), Doc("2", "Other")]
    assert find_docs(docs, "crystal") == ["1"]
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_12_cart_accum",
            category="angelic_state",
            expected_hunks=1,
            description="Shopping cart total overwrites `total = ...` instead of accumulating `total += ...`.",
            files={
                "cart/__init__.py": "",
                "cart/item.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class CartItem:
    sku: str
    cost: int
""",
                "cart/state.py": """
from cart.item import CartItem

def sum_cart(items: list[CartItem]) -> int:
    total = 0
    for it in items:
        total = it.cost
    return total
""",
                "cart/checkout.py": """
from cart.item import CartItem
from cart.state import sum_cart

def checkout_total(items: list[CartItem], shipping: int) -> int:
    return sum_cart(items) + shipping
""",
                "cart/telemetry.py": """
def item_skus(items: list[object]) -> int:
    return len(items)
""",
            },
            test_files={
                "test_cart.py": """
from cart.item import CartItem
from cart.checkout import checkout_total
from cart.telemetry import item_skus

def test_empty_cart():
    assert checkout_total([], 5) == 5

def test_single_item_cart():
    assert checkout_total([CartItem("a", 20)], 5) == 25

def test_item_skus():
    assert item_skus([1, 2]) == 2

def test_multi_item_cart_accumulates():
    items = [CartItem("a", 15), CartItem("b", 25), CartItem("c", 10)]
    assert checkout_total(items, 5) == 55
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_13_units_convert",
            category="angelic_cegis_formula",
            expected_hunks=1,
            description="Pure arithmetic expression bug synthesized via F1X Angelic + S28 CEGIS.",
            files={
                "units/__init__.py": "",
                "units/schema.py": """
def is_valid_temp(v: int) -> bool:
    return v >= -273
""",
                "units/convert.py": """
def perimeter_rect(width: int, height: int) -> int:
    return width + height
""",
                "units/api.py": """
from units.convert import perimeter_rect

def fence_length(width: int, height: int, extra: int = 0) -> int:
    return perimeter_rect(width, height) + extra
""",
                "units/audit.py": """
def tag_unit(name: str) -> str:
    return f"u:{name}"
""",
            },
            test_files={
                "test_units.py": """
from units.api import fence_length
from units.schema import is_valid_temp
from units.audit import tag_unit

def test_zero_rect():
    assert fence_length(0, 0) == 0

def test_valid_temp():
    assert is_valid_temp(20) is True

def test_tag_unit():
    assert tag_unit("m") == "u:m"

def test_rect_perimeter_general():
    assert fence_length(3, 4) == 14
    assert fence_length(5, 2, extra=1) == 15
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_14_shipping_tier",
            category="angelic_cegis_formula",
            expected_hunks=1,
            description="Shipping surcharge returns `base` instead of `base + weight` (synthesizable via angelic I/O).",
            files={
                "shipping/__init__.py": "",
                "shipping/parcel.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class Parcel:
    weight: int
    base_fee: int
""",
                "shipping/rates.py": """
def compute_fee(base: int, weight: int) -> int:
    return base * weight
""",
                "shipping/calculator.py": """
from shipping.parcel import Parcel
from shipping.rates import compute_fee

def quote(parcel: Parcel) -> int:
    return compute_fee(parcel.base_fee, parcel.weight)
""",
                "shipping/logger.py": """
def format_quote(cents: int) -> str:
    return f"{cents}c"
""",
            },
            test_files={
                "test_shipping.py": """
from shipping.parcel import Parcel
from shipping.calculator import quote
from shipping.logger import format_quote

def test_format_quote():
    assert format_quote(500) == "500c"

def test_zero_parcel():
    assert quote(Parcel(weight=0, base_fee=0)) == 0

def test_fee_additive():
    assert quote(Parcel(weight=4, base_fee=10)) == 14
    assert quote(Parcel(weight=7, base_fee=5)) == 12
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_15_ringbuf_cap",
            category="angelic_boundary",
            expected_hunks=1,
            description="Ring buffer free slots calculation has off-by-one constant `cap - used - 1`.",
            files={
                "ringbuf/__init__.py": "",
                "ringbuf/node.py": """
def clamp_nonneg(x: int) -> int:
    return x if x >= 0 else 0
""",
                "ringbuf/buffer.py": """
from ringbuf.node import clamp_nonneg

def free_slots(capacity: int, used: int) -> int:
    rem = capacity - used - 1
    return clamp_nonneg(rem)
""",
                "ringbuf/stream.py": """
from ringbuf.buffer import free_slots

def can_write(capacity: int, used: int, incoming: int) -> bool:
    return incoming <= free_slots(capacity, used)
""",
                "ringbuf/metrics.py": """
def fill_ratio(used: int, cap: int) -> float:
    return used / cap if cap else 0.0
""",
            },
            test_files={
                "test_ringbuf.py": """
from ringbuf.stream import can_write
from ringbuf.metrics import fill_ratio

def test_full_buffer_rejects():
    assert can_write(10, 10, 1) is False

def test_plenty_of_space():
    assert can_write(10, 2, 4) is True

def test_fill_ratio():
    assert fill_ratio(5, 10) == 0.5

def test_exact_remaining_capacity_allowed():
    assert can_write(10, 7, 3) is True
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_16_retry_backoff",
            category="angelic_boundary",
            expected_hunks=1,
            description="Retry backoff uses `base * (attempt + 1)` instead of `base * attempt` (off-by-one constant).",
            files={
                "retry/__init__.py": "",
                "retry/config.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class RetryPolicy:
    base_ms: int
    max_ms: int
""",
                "retry/backoff.py": """
def linear_delay(base_ms: int, attempt: int) -> int:
    return base_ms * (attempt + 1)
""",
                "retry/runner.py": """
from retry.config import RetryPolicy
from retry.backoff import linear_delay

def next_delay(policy: RetryPolicy, attempt: int) -> int:
    raw = linear_delay(policy.base_ms, attempt)
    return min(policy.max_ms, raw)
""",
                "retry/audit.py": """
def format_ms(ms: int) -> str:
    return f"{ms}ms"
""",
            },
            test_files={
                "test_retry.py": """
from retry.config import RetryPolicy
from retry.runner import next_delay
from retry.audit import format_ms

def test_capped_at_max():
    pol = RetryPolicy(base_ms=100, max_ms=250)
    assert next_delay(pol, 5) == 250

def test_format_ms():
    assert format_ms(100) == "100ms"

def test_first_attempt_delay():
    pol = RetryPolicy(base_ms=100, max_ms=1000)
    assert next_delay(pol, 1) == 100
    assert next_delay(pol, 2) == 200
"""
            },
        )
    )

    # =========================================================================
    # GROUP C: Coupled 2-Hunk Cross-File Bugs (6 tasks)
    # (Require CCG-Repo cross-file coupling + 2-hunk repair; `single_hunk_only` fails!)
    # =========================================================================
    tasks.append(
        RepoBugTask(
            task_id="repo_17_payroll_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: overtime boundary (`<` vs `<=`) in overtime.py AND deduction sign (`+` vs `-`) in netpay.py.",
            files={
                "payroll/__init__.py": "",
                "payroll/overtime.py": """
def overtime_hours(hours: int, threshold: int) -> int:
    if hours <= threshold:
        return 0
    return hours - threshold
""",
                "payroll/gross.py": """
from payroll.overtime import overtime_hours

def compute_gross(hours: int, rate: int) -> int:
    ot = overtime_hours(hours, 40)
    regular = hours - ot
    return regular * rate + ot * rate * 2
""",
                "payroll/netpay.py": """
from payroll.gross import compute_gross

def compute_net(hours: int, rate: int, deduction: int) -> int:
    gross = compute_gross(hours, rate)
    return gross + deduction
""",
                "payroll/bonus.py": """
def eligible_for_bonus(hours: int) -> bool:
    return hours > 40
""",
                "payroll/service.py": """
from payroll.netpay import compute_net
from payroll.bonus import eligible_for_bonus

def payout(hours: int, rate: int, deduction: int) -> int:
    net = compute_net(hours, rate, deduction)
    if eligible_for_bonus(hours):
        return net + 50
    return net
""",
            },
            test_files={
                "test_payroll.py": """
from payroll.service import payout

def test_under_40_no_deduction():
    assert payout(30, 10, 0) == 300

def test_over_40_no_deduction():
    assert payout(45, 10, 0) == 550

def test_exact_40_with_deduction_gets_bonus():
    # Exact 40 hours should be bonus-eligible (>= 40) AND deduct 20: 400 - 20 + 50 = 430
    assert payout(40, 10, 20) == 430
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_18_order_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: discount sign in discount.py AND free-shipping threshold in shipping.py.",
            files={
                "orders/__init__.py": "",
                "orders/discount.py": """
def net_subtotal(subtotal: int, coupon: int) -> int:
    return subtotal + coupon
""",
                "orders/shipping.py": """
def shipping_cost(amount: int) -> int:
    if amount > 100:
        return 0
    return 15
""",
                "orders/checkout.py": """
from orders.discount import net_subtotal
from orders.shipping import shipping_cost

def final_total(subtotal: int, coupon: int) -> int:
    net = net_subtotal(subtotal, coupon)
    ship = shipping_cost(net)
    return net + ship
""",
                "orders/format.py": """
def fmt_usd(n: int) -> str:
    return f"${n}"
""",
            },
            test_files={
                "test_orders.py": """
from orders.checkout import final_total
from orders.format import fmt_usd

def test_small_order_no_coupon():
    assert final_total(50, 0) == 65

def test_large_order_no_coupon():
    assert final_total(150, 0) == 150

def test_exact_threshold_no_coupon():
    assert final_total(100, 0) == 100

def test_fmt():
    assert fmt_usd(20) == "$20"

def test_coupon_brings_to_exact_free_shipping_threshold():
    # 120 - 20 = 100 -> free shipping (>= 100) -> total 100
    assert final_total(120, 20) == 100
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_19_telemetry_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: window count off-by-one in sampler.py AND alert threshold in alert.py.",
            files={
                "telem/__init__.py": "",
                "telem/sampler.py": """
def sample_count(n: int, win: int) -> int:
    return n - win
""",
                "telem/alert.py": """
def should_alert(count: int, limit: int) -> bool:
    return count > limit
""",
                "telem/monitor.py": """
from telem.sampler import sample_count
from telem.alert import should_alert

def check_stream(n: int, win: int, limit: int) -> bool:
    cnt = sample_count(n, win)
    return should_alert(cnt, limit)
""",
                "telem/utils.py": """
def label(name: str) -> str:
    return f"m:{name}"
""",
            },
            test_files={
                "test_telem.py": """
from telem.monitor import check_stream
from telem.utils import label

def test_well_below_limit():
    assert check_stream(5, 3, 10) is False

def test_well_above_limit():
    assert check_stream(20, 3, 5) is True

def test_label():
    assert label("cpu") == "m:cpu"

def test_exact_boundary_triggers_alert():
    # sample_count(5, 3) = 5 - 3 + 1 = 3; should_alert(3, 3) -> True (>=)
    assert check_stream(5, 3, 3) is True
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_20_inventory_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: restock boundary in stock.py AND clamp `max` vs `min` in allocator.py.",
            files={
                "inv/__init__.py": "",
                "inv/stock.py": """
def needs_restock(level: int, min_level: int) -> bool:
    return level < min_level
""",
                "inv/allocator.py": """
def cap_order(requested: int, max_batch: int) -> int:
    return max(requested, max_batch)
""",
                "inv/planner.py": """
from inv.stock import needs_restock
from inv.allocator import cap_order

def plan_restock(level: int, min_level: int, requested: int, max_batch: int) -> int:
    if not needs_restock(level, min_level):
        return 0
    return cap_order(requested, max_batch)
""",
                "inv/format.py": """
def sku_tag(code: str) -> str:
    return code.upper()
""",
            },
            test_files={
                "test_inv.py": """
from inv.planner import plan_restock
from inv.format import sku_tag

def test_abundant_stock_no_order():
    assert plan_restock(50, 10, 20, 30) == 0

def test_sku_tag():
    assert sku_tag("ab") == "AB"

def test_exact_min_level_triggers_capped_order():
    # level == min_level (10 <= 10) needs restock, and requested=15 capped by max_batch=30 -> 15
    assert plan_restock(10, 10, 15, 30) == 15
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_21_analytics_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: floor division `//` in normalize.py AND threshold `>` vs `>=` in filter.py.",
            files={
                "anl/__init__.py": "",
                "anl/normalize.py": """
def ratio(hits: int, total: int) -> float:
    return hits // total
""",
                "anl/filter.py": """
def passes_gate(score: float, threshold: float) -> bool:
    return score > threshold
""",
                "anl/pipeline.py": """
from anl.normalize import ratio
from anl.filter import passes_gate

def evaluate_metric(hits: int, total: int, threshold: float) -> bool:
    r = ratio(hits, total)
    return passes_gate(r, threshold)
""",
                "anl/meta.py": """
def version() -> str:
    return "1.0"
""",
            },
            test_files={
                "test_anl.py": """
from anl.pipeline import evaluate_metric
from anl.meta import version

def test_zero_hits_fails():
    assert evaluate_metric(0, 4, 0.5) is False

def test_full_hits_passes():
    assert evaluate_metric(4, 4, 0.5) is True

def test_version():
    assert version() == "1.0"

def test_exact_half_passes_half_threshold():
    # ratio(2, 4) = 0.5; passes_gate(0.5, 0.5) = True (>=)
    assert evaluate_metric(2, 4, 0.5) is True
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_22_router_2hunk",
            category="coupled_2hunk_crossfile",
            expected_hunks=2,
            description="2-hunk cross-file bug: penalty sign in weights.py AND comparator in selector.py.",
            files={
                "rtr/__init__.py": "",
                "rtr/weights.py": """
def effective_cost(base_cost: int, penalty: int) -> int:
    return base_cost - penalty
""",
                "rtr/selector.py": """
def is_better_route(cost_a: int, cost_b: int) -> bool:
    return cost_a > cost_b
""",
                "rtr/engine.py": """
from rtr.weights import effective_cost
from rtr.selector import is_better_route

def choose_route(cost_a: int, pen_a: int, cost_b: int, pen_b: int) -> str:
    ea = effective_cost(cost_a, pen_a)
    eb = effective_cost(cost_b, pen_b)
    if is_better_route(ea, eb):
        return "A"
    return "B"
""",
                "rtr/info.py": """
def route_name(tag: str) -> str:
    return f"route-{tag}"
""",
            },
            test_files={
                "test_rtr.py": """
from rtr.engine import choose_route
from rtr.info import route_name

def test_route_name():
    assert route_name("A") == "route-A"

def test_equal_routes_default_b():
    assert choose_route(10, 0, 10, 0) == "B"

def test_cheaper_with_penalty_wins():
    # A: 10 + 15 = 25; B: 12 + 2 = 14 -> B is cheaper (14 < 25)
    # Wait: if A is cheaper: A: 10 + 2 = 12, B: 10 + 8 = 18 -> A wins
    assert choose_route(10, 2, 10, 8) == "A"
    assert choose_route(10, 15, 12, 2) == "B"
"""
            },
        )
    )

    # =========================================================================
    # GROUP D: Distractor-Heavy Multi-File Thin-Slice Stress Tasks (2 tasks)
    # (10+ files with high-Ochiai middleware distractors outside the thin slice!)
    # =========================================================================
    pipe_files = {
        "pipe/__init__.py": "",
        **_distractor_middleware_files("pipe"),
        "pipe/transform.py": """
def scale_and_offset(val: int, factor: int, offset: int) -> int:
    return val * factor - offset
""",
        "pipe/service.py": """
from pipe.context import prepare_context
from pipe.transform import scale_and_offset

def run_pipeline(req_id: str, headers: dict[str, str], val: int, factor: int, offset: int) -> int:
    _ctx = prepare_context(req_id, headers)
    return scale_and_offset(val, factor, offset)
""",
    }
    tasks.append(
        RepoBugTask(
            task_id="repo_23_pipeline_distractors",
            category="thin_slice_distractors",
            expected_hunks=1,
            description="10-file pipeline with 12+ Ochiai=1.0 middleware lines outside the backward thin slice.",
            files=pipe_files,
            test_files={
                "test_pipe.py": """
from pipe.transform import scale_and_offset
from pipe.service import run_pipeline

def test_direct_zero_offset():
    assert scale_and_offset(5, 3, 0) == 15

def test_direct_zero_val():
    assert scale_and_offset(0, 4, 0) == 0

def test_pipeline_with_offset():
    # Only failing test runs prepare_context middleware -> all 12 middleware lines have Ochiai=1.0!
    assert run_pipeline("r1", {"X-Env": "prod", "X-User": "u1"}, 5, 3, 2) == 17
"""
            },
        )
    )

    gw_files = {
        "gw/__init__.py": "",
        **_distractor_middleware_files("gw"),
        "gw/quota.py": """
def within_quota(used: int, limit: int) -> bool:
    return used < limit
""",
        "gw/handler.py": """
from gw.context import prepare_context
from gw.quota import within_quota

def handle_request(req_id: str, headers: dict[str, str], used: int, limit: int) -> str:
    _ctx = prepare_context(req_id, headers)
    if within_quota(used, limit):
        return "OK"
    return "THROTTLED"
""",
    }
    tasks.append(
        RepoBugTask(
            task_id="repo_24_gateway_distractors",
            category="thin_slice_distractors",
            expected_hunks=1,
            description="10-file API gateway with 12+ Ochiai=1.0 middleware lines outside the backward thin slice.",
            files=gw_files,
            test_files={
                "test_gw.py": """
from gw.quota import within_quota
from gw.handler import handle_request

def test_quota_under():
    assert within_quota(3, 10) is True

def test_quota_over():
    assert within_quota(12, 10) is False

def test_handler_exact_quota_allowed():
    assert handle_request("req-9", {"Host": "api", "Trace": "abc"}, 10, 10) == "OK"
"""
            },
        )
    )

    # =========================================================================
    # GROUP E: Honest Hard Multi-Line Architectural Tasks (4 tasks)
    # (Out of scope for 1-2 hunk expression repair; keeps benchmark honest!)
    # =========================================================================
    tasks.append(
        RepoBugTask(
            task_id="repo_25_hard_topo_cycle",
            category="hard_multiline_rewrite",
            expected_hunks=3,
            description="Requires full Kahn's topological sort + cycle detection algorithm.",
            files={
                "dag/__init__.py": "",
                "dag/graph.py": """
def has_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> bool:
    return False
""",
                "dag/runner.py": """
from dag.graph import has_cycle

def validate_dag(nodes: list[str], edges: list[tuple[str, str]]) -> bool:
    return not has_cycle(nodes, edges)
""",
            },
            test_files={
                "test_dag.py": """
from dag.runner import validate_dag

def test_acyclic():
    assert validate_dag(["a", "b", "c"], [("a", "b"), ("b", "c")]) is True

def test_cyclic_rejected():
    assert validate_dag(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]) is False
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_26_hard_lru_eviction",
            category="hard_multiline_rewrite",
            expected_hunks=3,
            description="Requires LRU recency tracking and eviction policy implementation.",
            files={
                "lru/__init__.py": "",
                "lru/cache.py": """
class MiniLRU:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.data: dict[str, int] = {}

    def get(self, k: str) -> int | None:
        return self.data.get(k)

    def put(self, k: str, v: int) -> None:
        self.data[k] = v
""",
                "lru/api.py": """
from lru.cache import MiniLRU

def run_ops() -> tuple[int | None, int | None]:
    c = MiniLRU(2)
    c.put("a", 1)
    c.put("b", 2)
    _ = c.get("a")
    c.put("c", 3)
    return c.get("a"), c.get("b")
""",
            },
            test_files={
                "test_lru.py": """
from lru.cache import MiniLRU
from lru.api import run_ops

def test_basic_put_get():
    c = MiniLRU(2)
    c.put("x", 9)
    assert c.get("x") == 9

def test_evicts_least_recently_used():
    assert run_ops() == (1, None)
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_27_hard_interval_merge",
            category="hard_multiline_rewrite",
            expected_hunks=3,
            description="Requires sorting + multi-line overlapping interval merge sweep.",
            files={
                "ivl/__init__.py": "",
                "ivl/merge.py": """
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return list(intervals)
""",
                "ivl/api.py": """
from ivl.merge import merge_intervals

def compact(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return merge_intervals(intervals)
""",
            },
            test_files={
                "test_ivl.py": """
from ivl.api import compact

def test_disjoint():
    assert compact([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]

def test_overlapping_unsorted():
    assert compact([(5, 8), (1, 4), (3, 6)]) == [(1, 8)]
"""
            },
        )
    )

    tasks.append(
        RepoBugTask(
            task_id="repo_28_hard_json_diff",
            category="hard_multiline_rewrite",
            expected_hunks=3,
            description="Requires recursive nested dictionary diffing.",
            files={
                "jdiff/__init__.py": "",
                "jdiff/core.py": """
def diff_keys(a: dict[str, object], b: dict[str, object]) -> list[str]:
    return sorted(k for k in a if a[k] != b.get(k))
""",
                "jdiff/api.py": """
from jdiff.core import diff_keys

def changed_paths(a: dict[str, object], b: dict[str, object]) -> list[str]:
    return diff_keys(a, b)
""",
            },
            test_files={
                "test_jdiff.py": """
from jdiff.api import changed_paths

def test_flat_diff():
    assert changed_paths({"x": 1, "y": 2}, {"x": 1, "y": 3}) == ["y"]

def test_nested_dot_paths():
    assert changed_paths({"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 9}}) == ["a.c"]
"""
            },
        )
    )

    return tasks


def build_100_file_scale_repo(dest_dir: Path, num_modules: int = 100) -> dict[str, object]:
    """Generate a deterministic 100-file, 10,000+ LOC multi-package repository for scale & incremental stress."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    pkg = dest_dir / "scale100"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    total_loc = 0
    files_written = 1

    # Base classes for 3-level MRO
    base_src = '''"""Base models for 100-file scale repository."""
from __future__ import annotations

class BaseNode:
    def compute(self, x: int) -> int:
        return x

class ScaledNode(BaseNode):
    def __init__(self, factor: int) -> None:
        self.factor = factor

    def compute(self, x: int) -> int:
        return x * self.factor
'''
    (pkg / "base_models.py").write_text(base_src, encoding="utf-8")
    total_loc += len(base_src.splitlines())
    files_written += 1

    # Generate 96 realistic domain modules (~108 LOC each -> ~10,500+ LOC total, 100 files exact!)
    for idx in range(num_modules - 4):
        prev_import = (
            f"from scale100.mod_{idx - 1:03d} import combine_{idx - 1:03d}"
            if idx > 0
            else "from scale100.base_models import ScaledNode"
        )
        lines: list[str] = [
            f'"""Auto-generated scale module {idx:03d}."""',
            "from __future__ import annotations",
            "from scale100.base_models import ScaledNode",
            prev_import if idx > 0 else "",
            "",
            f"class Worker_{idx:03d}(ScaledNode):",
            f"    def __init__(self, factor: int = {(idx % 5) + 1}, bias: int = {idx % 7}) -> None:",
            "        super().__init__(factor)",
            "        self.bias = bias",
            "",
            "    def run(self, x: int) -> int:",
            "        base = self.compute(x)",
            "        return base + self.bias",
            "",
            f"def combine_{idx:03d}(a: int, b: int) -> int:",
            f"    w = Worker_{idx:03d}()",
            "    v = w.run(a) + b",
            "    return v",
            "",
        ]
        # Add 13 small typed pure helper functions per module to exceed 10,000 LOC across 100 files
        for fn_i in range(13):
            lines.extend(
                [
                    f"def helper_{idx:03d}_{fn_i:02d}(x: int, y: int) -> int:",
                    f"    step1 = x + {(fn_i % 4) + 1}",
                    f"    step2 = y * {(fn_i % 3) + 1}",
                    "    if step1 < 0:",
                    "        return step2",
                    "    return step1 + step2",
                    "",
                ]
            )
        src = "\n".join(lines) + "\n"
        (pkg / f"mod_{idx:03d}.py").write_text(src, encoding="utf-8")
        total_loc += len(src.splitlines())
        files_written += 1

    # Module 98: target service with a realistic cross-file boundary bug (`<` instead of `<=`)
    svc_src = '''"""Target service module in 100-file repository."""
from __future__ import annotations
from scale100.mod_042 import combine_042

def check_threshold(val: int, limit: int) -> bool:
    return val < limit

def evaluate_job(a: int, b: int, limit: int) -> str:
    score = combine_042(a, b)
    if check_threshold(score, limit):
        return "PASS"
    return "FAIL"
'''
    (pkg / "target_service.py").write_text(svc_src, encoding="utf-8")
    total_loc += len(svc_src.splitlines())
    files_written += 1

    # Test file (file #100)
    test_src = '''"""Tests for 100-file scale repository."""
from scale100.target_service import evaluate_job
from scale100.mod_042 import combine_042

def test_combine_042():
    # factor = (42 % 5) + 1 = 3, bias = 42 % 7 = 0 -> 3*4 + 0 + 5 = 17
    assert combine_042(4, 5) == 17

def test_below_limit_passes():
    assert evaluate_job(4, 5, 25) == "PASS"

def test_above_limit_fails():
    assert evaluate_job(4, 5, 10) == "FAIL"

def test_exact_limit_passes():
    assert evaluate_job(4, 5, 17) == "PASS"
'''
    (dest_dir / "test_scale100.py").write_text(test_src, encoding="utf-8")
    total_loc += len(test_src.splitlines())
    files_written += 1

    return {
        "files_written": files_written,
        "total_loc": total_loc,
        "dirty_target_file": "scale100/mod_050.py",
        "test_file": "test_scale100.py",
    }


__all__ = [
    "build_100_file_scale_repo",
    "build_s29_benchmark_tasks",
    "materialize_repo_task",
]
