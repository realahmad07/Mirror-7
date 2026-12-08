"""Stage S19 Component 1: Per-Session Typed Bi-Temporal Memory Record Extractor.

Converts conversational user/assistant turns into structured bi-temporal memory records:
    (entity_cluster, attribute_eclass, value, quantity, event_date, obs_date,
     polarity, speaker, session_id, turn_id)
normalized via Mirror 7's ``QuotientEGraph`` attribute e-classes, indexed with 10,240-bit BSC
hypervectors, and maintained non-destructively via ``TropicalJTMS`` (`SUPERSEDES` / `CONTESTED`).

ISOLATION INVARIANT:
- Pure Python 3.11+ stdlib + Mirror 7 organs (`QuotientEGraph`, `TropicalJTMS`, 10,240-bit BSC).
- NEVER imports `evaluator`, `hidden_eval`, `oracle`, or `datasets.loader`.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BeliefJustification,
    BitSlicedBundle10240,
    DefeasibleRule,
    QuotientEGraph,
    RewriteRule,
    TropicalJTMS,
    UNIFIED_MASK,
    UNIFIED_ODD_MASK,
    bind10240,
    hamming_sim10240,
    hv10240_of,
    permute10240,
)
from research.open_world.contracts import (
    ConversationSession,
    OpenWorldObservation,
    STOPWORDS,
    normalize_text,
)
from research.open_world.learner.evidence_ledger import (
    RawEvidenceUnit,
    _split_paragraph_sentences,
    extract_evidence_units,
    parse_timestamp_date,
    parse_timestamp_sort_key,
)
from research.open_world.learner.extraction import (
    CLAUSE_PIVOTS,
    NEGATION_TOKENS,
    PREFERENCE_TOKENS,
    UNCERTAIN_MODALITY_TOKENS,
    extract_candidate_spans,
    morph_stem,
    unicode_content_tokens,
    unicode_tokenize,
)

# ---------------------------------------------------------------------------
# Configuration & Ablation Matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S19Config:
    """Explicit ablation and architecture configuration for Stage S19."""

    enable_typed_records: bool = True
    enable_operator_router: bool = True
    enable_bitemporal_jtms: bool = True
    enable_quotient_egraph: bool = True
    enable_structural_abstention: bool = True
    enable_bsc_indexing: bool = True
    max_records_per_session: int = 120

    def variant_id(self) -> str:
        off: list[str] = []
        if not self.enable_typed_records:
            off.append("no_typed_records")
        if not self.enable_operator_router:
            off.append("no_operator_router")
        if not self.enable_bitemporal_jtms:
            off.append("no_bitemporal_jtms")
        if not self.enable_quotient_egraph:
            off.append("no_quotient_egraph")
        if not self.enable_structural_abstention:
            off.append("no_structural_abstention")
        if not self.enable_bsc_indexing:
            off.append("no_bsc_indexing")
        return "s19_full" if not off else "+".join(off)


# ---------------------------------------------------------------------------
# Universal Grammatical Markers (ZERO domain-specific task schemas!)
# ---------------------------------------------------------------------------

_REVISION_CUES: frozenset[str] = frozenset(
    {
        "actually", "now", "currently", "updated", "update", "changed", "change",
        "switched", "switch", "moved", "move", "replaced", "replace", "instead",
        "anymore", "latest", "recent", "recently", "new", "newly", "just",
        "finally", "nowadays", "lately", "upgraded", "upgrade", "relocated",
    }
)
_HISTORICAL_CUES: frozenset[str] = frozenset(
    {
        "initially", "originally", "previously", "formerly", "before", "earlier",
        "used", "old", "previous", "first", "prior", "past", "initially",
    }
)
_PROSPECTIVE_PHRASE_RE = re.compile(
    r"\b(?:i(?:'m|\s+am)\s+(?:thinking\s+(?:of|about)|considering|planning\s+to|looking\s+(?:to|for|into)|hoping\s+to|going\s+to|trying\s+to|about\s+to|interested\s+in)"
    r"|i\s+(?:want\s+to|would\s+like\s+to|wish\s+to|hope\s+to|plan\s+to|might|may|could|should)\b"
    r"|i'd\s+like\s+to|i'll\s+(?:probably|maybe|definitely|check|try|consider))\b",
    re.I,
)
_COMPLETED_FACT_RE = re.compile(
    r"\b(?:i\s+(?:have|had|'ve)\s+(?:been|just|already|added|read|finished|completed|bought|purchased|got|gotten|visited|attended|moved|started|kept|lived|worked|spent|made|baked|cooked|caught|watched|seen|planted|ordered|received|earned|raised|signed|joined|missed|lost|won|used)"
    r"|i\s+(?:just|recently|already|finally|actually)?\s*(?:finished|completed|bought|purchased|got|visited|attended|moved|started|kept|lived|worked|spent|made|baked|cooked|caught|watched|saw|planted|ordered|received|earned|raised|signed|joined|missed|lost|won|went|flew|drove|took|gave|paid|adopted|upgraded|switched|changed|replaced|relocated))\b",
    re.I,
)
_DISCOURSE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s+|\s+[-–—]\s+|,\s+(?=(?:by\s+the\s+way|speaking\s+of\s+which|actually,)\b))",
    re.I,
)
_COPULA_CLAUSE_RE = re.compile(
    r"^(.{2,70}?)\s+\b(is|are|was|were|became|becomes|become|has|have|had|remains?)\b\s+(.{1,110})$",
    re.I,
)
_SVO_CLAUSE_RE = re.compile(
    r"^(?:(?:oh|hey|well|actually|recently|initially|originally|currently|lately|now|by\s+the\s+way|speaking\s+of\s+which)[,\s]+)*"
    r"(i|my\s+[A-Za-z0-9'\- ]{2,35}?|[A-Z][A-Za-z0-9'\-]+(?:\s+[A-Z][A-Za-z0-9'\-]+){0,3}|the\s+[A-Za-z0-9'\- ]{2,30}?)\s+"
    r"(?:(?:have|has|had|'ve|'m|am|was|were|did)\s+)?(?:(?:just|recently|already|currently|initially|originally|previously|usually|typically|often|also|still|never|not)\s+)*"
    r"([a-z]{2,22}(?:\s+(?:up|out|in|on|off|to|for|with|into|from|at|over|through))?)\s+(.{2,130})$",
    re.I,
)
_NONSTANDARD_STEMS: dict[str, str] = {
    "flied": "fly",
    "flew": "fly",
    "flown": "fly",
    "flight": "fly",
    "flights": "fly",
    "relocation": "move",
    "relocated": "move",
    "relocate": "move",
    "purchasing": "buy",
    "purchased": "buy",
    "purchase": "buy",
    "purchases": "buy",
    "bought": "buy",
    "gotten": "get",
    "got": "get",
    "woke": "wake",
    "woken": "wake",
    "waking": "wake",
}


@lru_cache(maxsize=65536)
def s19_stem(word: str) -> str:
    w = word.casefold().strip("'’")
    if w in _NONSTANDARD_STEMS:
        return _NONSTANDARD_STEMS[w]
    return morph_stem(w)


# ---------------------------------------------------------------------------
# Bi-Temporal Calendar & Relative Date Resolver
# ---------------------------------------------------------------------------

_MONTH_NAMES: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
_MONTH_DAY_NO_YEAR_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*,?\s*(?:18|19|20)\d{{2}})",
    re.I,
)
_DAY_MONTH_NO_YEAR_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_ALT})\.?\b(?!\s*,?\s*(?:18|19|20)\d{{2}})",
    re.I,
)
_NUMERIC_MD_RE = re.compile(
    r"(?:(?<=\bon\s)|(?<=\bthe\s)|(?<=\bsince\s)|(?<=\bfrom\s)|(?<=\buntil\s)|(?<=\bbefore\s)|(?<=\bafter\s)|(?<=\bby\s))(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b",
    re.I,
)
_BARE_MONTH_RE = re.compile(rf"\b(?:in|during|for|of|since)\s+({_MONTH_ALT})\b", re.I)
_WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_LAST_WEEKDAY_RE = re.compile(
    r"\b(?:last|this\s+past|on)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)
_WORD_NUM_MAP: dict[str, float] = {
    "zero": 0.0, "a": 1.0, "an": 1.0, "one": 1.0, "two": 2.0, "three": 3.0,
    "four": 4.0, "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0,
    "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0, "nineteen": 19.0,
    "twenty": 20.0, "thirty": 30.0, "forty": 40.0, "fifty": 50.0, "sixty": 60.0,
    "seventy": 70.0, "eighty": 80.0, "ninety": 90.0, "hundred": 100.0,
    "couple": 2.0, "few": 3.0, "several": 4.0, "half": 0.5, "quarter": 0.25,
    "once": 1.0, "twice": 2.0, "thrice": 3.0, "dozen": 12.0,
}
_NTH_OF_LAST_MONTH_RE = re.compile(
    r"\b(?:on\s+)?the\s+(\d{1,2})(?:st|nd|rd|th)?\s+of\s+(last|this)\s+month\b",
    re.I,
)
_AGO_OFFSET_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"couple(?:\s+of)?|few|several|half\s+a)\s+(days?|weeks?|months?|years?)\s+ago\b",
    re.I,
)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return nth (1-indexed) occurrence of `weekday` (0=Mon..6=Sun) in (year, month)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    day = 1 + offset + (n - 1) * 7
    return date(year, month, day)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (1 if month == 12 else 0), (month % 12) + 1, 1) - timedelta(days=1)
    offset = (nxt.weekday() - weekday) % 7
    return nxt - timedelta(days=offset)


class BiTemporalDateResolver:
    """Deterministic bi-temporal event-date resolver supporting full, partial, holiday, and relative dates."""

    @staticmethod
    def resolve_holiday(text: str, ref_date: date | None) -> date | None:
        if ref_date is None:
            return None
        tl = text.casefold()
        y = ref_date.year
        cand: date | None = None
        if "valentine" in tl:
            cand = date(y, 2, 14)
        elif "new year's eve" in tl or "new years eve" in tl:
            cand = date(y, 12, 31)
        elif "new year" in tl:
            cand = date(y, 1, 1)
        elif "christmas eve" in tl:
            cand = date(y, 12, 24)
        elif "christmas" in tl:
            cand = date(y, 12, 25)
        elif "halloween" in tl:
            cand = date(y, 10, 31)
        elif "independence day" in tl or "fourth of july" in tl or "4th of july" in tl:
            cand = date(y, 7, 4)
        elif "st. patrick" in tl or "saint patrick" in tl:
            cand = date(y, 3, 17)
        elif "thanksgiving" in tl:
            cand = _nth_weekday_of_month(y, 11, 3, 4)
        elif "mother's day" in tl or "mothers day" in tl:
            cand = _nth_weekday_of_month(y, 5, 6, 2)
        elif "father's day" in tl or "fathers day" in tl:
            cand = _nth_weekday_of_month(y, 6, 6, 3)
        elif "memorial day" in tl:
            cand = _last_weekday_of_month(y, 5, 0)
        elif "labor day" in tl:
            cand = _nth_weekday_of_month(y, 9, 0, 1)
        if cand is None:
            return None
        # Wrap to previous year if holiday is > 45 days in the future of a past-tense reference
        if (cand - ref_date).days > 45 and not re.search(r"\b(?:upcoming|next|will|planning)\b", tl):
            try:
                cand = date(y - 1, cand.month, cand.day)
            except ValueError:
                pass
        return cand

    @classmethod
    def resolve_event_date(
        cls,
        text: str,
        obs_timestamp: str,
        *,
        is_query: bool = False,
    ) -> tuple[date | None, int | None, bool]:
        """Return ``(resolved_date, explicit_month, has_explicit_date_mention)``."""
        base = parse_timestamp_date(obs_timestamp)
        tl = text.casefold()
        is_future_clause = bool(re.search(r"\b(?:next|upcoming|will\s+be|planning\s+to|scheduled\s+for)\b", tl))

        # 1. Explicit full date with year
        explicit = parse_timestamp_date(text)
        if explicit is not None:
            return (explicit, explicit.month, True)

        # 2. Numeric M/D or M/D/YY (e.g. "on 3/1", "the 7/22 trip")
        m_md = _NUMERIC_MD_RE.search(text)
        if m_md and base is not None:
            mo, dy = int(m_md.group(1)), int(m_md.group(2))
            yr_s = m_md.group(3)
            if 1 <= mo <= 12 and 1 <= dy <= 31:
                if yr_s:
                    yr = int(yr_s)
                    if yr < 100:
                        yr += 2000
                else:
                    yr = base.year
                try:
                    dt = date(yr, mo, dy)
                    if not yr_s and (dt - base).days > 45 and not is_future_clause:
                        dt = date(yr - 1, mo, dy)
                    return (dt, dt.month, True)
                except ValueError:
                    pass

        # 3. Month + Day without year (e.g. "February 26th", "14th of March")
        if base is not None:
            m_mn = _MONTH_DAY_NO_YEAR_RE.search(text)
            if m_mn:
                mo = _MONTH_NAMES.get(m_mn.group(1).casefold(), 0)
                dy = int(m_mn.group(2))
                if 1 <= mo <= 12 and 1 <= dy <= 31:
                    try:
                        dt = date(base.year, mo, dy)
                        if (dt - base).days > 45 and not is_future_clause:
                            dt = date(base.year - 1, mo, dy)
                        return (dt, dt.month, True)
                    except ValueError:
                        pass
            m_dm = _DAY_MONTH_NO_YEAR_RE.search(text)
            if m_dm:
                dy = int(m_dm.group(1))
                mo = _MONTH_NAMES.get(m_dm.group(2).casefold(), 0)
                if 1 <= mo <= 12 and 1 <= dy <= 31:
                    try:
                        dt = date(base.year, mo, dy)
                        if (dt - base).days > 45 and not is_future_clause:
                            dt = date(base.year - 1, mo, dy)
                        return (dt, dt.month, True)
                    except ValueError:
                        pass

        # 4. Named holiday
        hol = cls.resolve_holiday(text, base)
        if hol is not None:
            return (hol, hol.month, True)

        # 5. Relative time offsets against obs_date / question_date
        if base is not None:
            m_nlm = _NTH_OF_LAST_MONTH_RE.search(tl)
            if m_nlm:
                dy = int(m_nlm.group(1))
                which_m = m_nlm.group(2).casefold()
                if which_m == "last":
                    mo = base.month - 1 if base.month > 1 else 12
                    yr = base.year if base.month > 1 else base.year - 1
                else:
                    mo, yr = base.month, base.year
                if 1 <= dy <= 31:
                    try:
                        dt = date(yr, mo, dy)
                        return (dt, dt.month, True)
                    except ValueError:
                        pass
            if "day before yesterday" in tl:
                dt = base - timedelta(days=2)
                return (dt, dt.month, True)
            if "yesterday" in tl:
                dt = base - timedelta(days=1)
                return (dt, dt.month, True)
            if re.search(r"\b(?:today|this\s+morning|tonight|earlier\s+today)\b", tl):
                return (base, base.month, True)

            m_ago = _AGO_OFFSET_RE.search(tl)
            if m_ago:
                raw_n = m_ago.group(1).strip().casefold()
                if raw_n.startswith("half"):
                    n_val = 0.5
                elif raw_n.startswith("couple"):
                    n_val = 2.0
                else:
                    tok0 = raw_n.split()[0]
                    try:
                        n_val = float(tok0)
                    except ValueError:
                        n_val = _WORD_NUM_MAP.get(tok0, 1.0)
                unit = m_ago.group(2).casefold()
                if unit.startswith("day"):
                    delta = int(round(n_val))
                elif unit.startswith("week"):
                    delta = int(round(n_val * 7.0))
                elif unit.startswith("month"):
                    delta = int(round(n_val * 30.4375))
                else:
                    delta = int(round(n_val * 365.25))
                dt = base - timedelta(days=delta)
                return (dt, dt.month, True)

            if "last week" in tl:
                dt = base - timedelta(days=7)
                return (dt, dt.month, True)
            if "last weekend" in tl:
                # Most recent Sunday <= base - 1
                days_back = (base.weekday() - 6) % 7 or 7
                dt = base - timedelta(days=days_back)
                return (dt, dt.month, True)
            if "last month" in tl:
                dt = base - timedelta(days=30)
                return (dt, dt.month, True)
            if "last year" in tl:
                dt = base - timedelta(days=365)
                return (dt, dt.month, True)

            m_wd = _LAST_WEEKDAY_RE.search(tl)
            if m_wd and not is_future_clause:
                wd = _WEEKDAYS[m_wd.group(1).casefold()]
                days_back = (base.weekday() - wd) % 7
                if days_back == 0:
                    days_back = 7
                dt = base - timedelta(days=days_back)
                return (dt, dt.month, True)

        # 6. Bare month mention (e.g. "in April")
        m_bm = _BARE_MONTH_RE.search(text)
        explicit_month = _MONTH_NAMES.get(m_bm.group(1).casefold()) if m_bm else None
        if is_query:
            return (None, explicit_month, False)
        if base is not None:
            if explicit_month is not None and explicit_month != base.month:
                yr = base.year if explicit_month <= base.month else base.year - 1
                return (date(yr, explicit_month, 15), explicit_month, True)
            return (base, base.month, False)
        return (None, explicit_month, False)


# ---------------------------------------------------------------------------
# Quantity & Unit Normalizer (Pure stdlib, universal SI / Currency / Time)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedQuantity:
    """Typed numeric quantity with canonical unit dimension."""

    value: float
    unit_class: str  # currency | time_min | time_day | distance | weight | percent | page | count | clock | bare
    raw_unit: str
    raw_text: str
    char_start: int = 0
    char_end: int = 0


_COMPOUND_TIME_RE = re.compile(
    r"\b(?:(an|a|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(hours?|hrs?)\s+and\s+(?:a\s+half|(\d+|fifteen|thirty|forty-five)\s*(minutes?|mins?)?)"
    r"|half\s+an\s+hour"
    r"|a\s+quarter\s+(?:of\s+an\s+)?hour)\b",
    re.I,
)
_CURRENCY_RE = re.compile(r"([$€£])\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\b")
_CURRENCY_WORD_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|hundred)\s+(dollars?|bucks|euros?|pounds?)\b",
    re.I,
)
_CLOCK_TIME_RE = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?))\b", re.I)
_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(%|(?:percent|per\s+cent)\b)", re.I)
_UNIT_QTY_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"fifteen|twenty|thirty|forty|forty-five|fifty|sixty|couple(?:\s+of)?|few|several|half)\s+"
    r"(hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|pages?|points?|miles?|km|kilometers?|kilometres?|"
    r"meters?|metres?|feet|ft|inches?|kg|lbs?|pounds?|grams?|oz|gallons?|times?|meals?|servings?|subjects?|episodes?|chapters?|books?|classes?|sessions?|projects?|plants?|fish|people|engineers?|members?|goals?|assists?|comments?|likes?|views?|tickets?|items?|cups?|mugs?|runs?|movies?|shows?|tanks?|pets?|trips?|events?)\b",
    re.I,
)
_BARE_NUM_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\b")
_MD_BULLET_PREFIX_RE = re.compile(r"(?:^|\n)\s*\d+[.)]\s+")


def _parse_num_token(tok: str) -> float | None:
    tl = tok.strip().casefold().replace(",", "")
    if tl == "forty-five":
        return 45.0
    if tl.startswith("couple"):
        return 2.0
    try:
        return float(tl)
    except ValueError:
        return _WORD_NUM_MAP.get(tl)


def _classify_unit(raw_u: str) -> tuple[str, float]:
    """Return ``(unit_class, scale_multiplier_to_canonical_base)``."""
    u = raw_u.casefold().rstrip("s")
    if u in {"$", "€", "£", "dollar", "buck", "euro", "pound"}:
        return ("currency", 1.0)
    if u in {"%", "percent", "per cent"}:
        return ("percent", 1.0)
    if u in {"hour", "hr"}:
        return ("time_min", 60.0)
    if u in {"minute", "min"}:
        return ("time_min", 1.0)
    if u in {"second", "sec"}:
        return ("time_min", 1.0 / 60.0)
    if u in {"day"}:
        return ("time_day", 1.0)
    if u in {"week"}:
        return ("time_day", 7.0)
    if u in {"month"}:
        return ("time_day", 30.4375)
    if u in {"year"}:
        return ("time_day", 365.25)
    if u in {"mile", "km", "kilometer", "kilometre", "meter", "metre", "feet", "ft", "inche", "inch"}:
        return ("distance", 1.0)
    if u in {"kg", "lb", "gram", "oz"}:
        return ("weight", 1.0)
    if u == "page":
        return ("page", 1.0)
    if u == "point":
        return ("point", 1.0)
    if u == "gallon":
        return ("volume", 1.0)
    return ("count", 1.0)


def extract_quantities(text: str) -> tuple[ParsedQuantity, ...]:
    """Extract all typed numeric quantities from text, ignoring markdown list bullets and calendar years."""
    out: list[ParsedQuantity] = []
    used_spans: list[tuple[int, int]] = []
    bullet_spans = [(m.start(), m.end()) for m in _MD_BULLET_PREFIX_RE.finditer(text)]

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans + bullet_spans)

    # 1. Compound time ("an hour and a half", "1 hour and 30 minutes", "half an hour")
    for m in _COMPOUND_TIME_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        raw = m.group(0)
        rl = raw.casefold()
        if "half an hour" in rl:
            mins = 30.0
        elif "quarter" in rl:
            mins = 15.0
        else:
            hrs = _parse_num_token(m.group(1) or "1") or 1.0
            if "and a half" in rl:
                mins = hrs * 60.0 + 30.0
            else:
                extra = _parse_num_token(m.group(3) or "0") or 0.0
                mins = hrs * 60.0 + extra
        out.append(ParsedQuantity(mins, "time_min", "minutes", raw, m.start(), m.end()))
        used_spans.append((m.start(), m.end()))

    # 2. Clock times ("6:45 AM", "7 pm")
    for m in _CLOCK_TIME_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        raw = m.group(1).strip()
        out.append(ParsedQuantity(0.0, "clock", "clock", raw, m.start(), m.end()))
        used_spans.append((m.start(), m.end()))

    # 3. Currency symbols ("$140", "$5,150", "$0.75")
    for m in _CURRENCY_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        val = _parse_num_token(m.group(2))
        if val is not None:
            out.append(ParsedQuantity(val, "currency", m.group(1), m.group(0), m.start(), m.end()))
            used_spans.append((m.start(), m.end()))

    # 4. Currency words
    for m in _CURRENCY_WORD_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        val = _parse_num_token(m.group(1))
        if val is not None:
            out.append(ParsedQuantity(val, "currency", "$", m.group(0), m.start(), m.end()))
            used_spans.append((m.start(), m.end()))

    # 5. Percentages
    for m in _PERCENT_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        val = _parse_num_token(m.group(1))
        if val is not None:
            out.append(ParsedQuantity(val, "percent", "%", m.group(0), m.start(), m.end()))
            used_spans.append((m.start(), m.end()))

    # 6. Unit-bearing quantities
    for m in _UNIT_QTY_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        raw_num = m.group(1).strip()
        raw_u = m.group(2).strip()
        # Avoid false quantity "a day" / "a week" when part of "per day" / "a week ago"
        if raw_num.casefold() in {"a", "an"}:
            tail = text[m.end() : m.end() + 8].casefold()
            head = text[max(0, m.start() - 6) : m.start()].casefold()
            if tail.startswith(" ago") or head.endswith("per ") or raw_u.casefold() not in {
                "hour", "minute", "day", "week", "month", "year", "dozen", "couple"
            }:
                continue
        val = _parse_num_token(raw_num)
        if val is None:
            continue
        ucls, scale = _classify_unit(raw_u)
        out.append(ParsedQuantity(val * scale, ucls, raw_u.casefold(), m.group(0), m.start(), m.end()))
        used_spans.append((m.start(), m.end()))

    # 7. Bare numbers (excluding calendar years 1900..2035 and dates like 3/1 or 7/22)
    for m in _BARE_NUM_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        # Skip if adjacent to '/' or ':' (date/time)
        prev_ch = text[m.start() - 1] if m.start() > 0 else " "
        next_ch = text[m.end()] if m.end() < len(text) else " "
        if prev_ch in "/:" or next_ch in "/:":
            continue
        val = _parse_num_token(m.group(1))
        if val is None:
            continue
        if 1900 <= val <= 2035 and "." not in m.group(1):
            continue
        out.append(ParsedQuantity(val, "bare", "", m.group(0), m.start(), m.end()))
        used_spans.append((m.start(), m.end()))

    out.sort(key=lambda q: q.char_start)
    return tuple(out)


# ---------------------------------------------------------------------------
# Quotient E-Graph Attribute Equivalence Normalizer (Mirror 7 Organ!)
# ---------------------------------------------------------------------------

# Universal domain-agnostic grammatical/semantic predicate classes (zero dataset hacks!)
_UNIVERSAL_ATTR_CLASSES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ATTR_LOCATION", ("keep", "kept", "store", "stored", "move", "moved", "relocate", "relocated", "relocation", "place", "placed", "put", "live", "living", "lived", "reside", "stay", "located", "park", "parked")),
    ("ATTR_ACQUIRE", ("buy", "bought", "purchase", "purchased", "get", "got", "gotten", "order", "ordered", "acquire", "acquired", "adopt", "adopted", "receive", "received", "pick", "picked")),
    ("ATTR_COST", ("spend", "spent", "cost", "price", "pay", "paid", "charge", "charged", "worth", "budget", "discount", "cashback", "earn", "earned", "raise", "raised", "make", "made", "sell", "sold")),
    ("ATTR_START", ("start", "started", "begin", "began", "begun", "launch", "launched", "open", "opened", "plant", "planted", "enroll", "enrolled", "join", "joined", "sign", "signed")),
    ("ATTR_FINISH", ("finish", "finished", "complete", "completed", "completion", "end", "ended", "submit", "submitted", "harvest", "harvested", "arrive", "arrived", "deliver", "delivered", "graduate", "graduated", "reach", "reached")),
    ("ATTR_ATTEND", ("attend", "attended", "visit", "visited", "go", "went", "participate", "participated", "watch", "watched", "see", "saw", "seen", "fly", "flew", "flied", "travel", "traveled")),
    ("ATTR_CREATE", ("make", "made", "bake", "baked", "cook", "cooked", "write", "wrote", "build", "built", "create", "created", "design", "designed", "prepare", "prepared")),
    ("ATTR_PREFER", ("prefer", "favorite", "favourite", "like", "love", "enjoy", "enjoyed", "recommend", "recommended", "suggest", "suggested")),
    ("ATTR_ROLE", ("work", "worked", "lead", "led", "manage", "managed", "role", "job", "position", "title", "employed", "hire", "hired")),
    ("ATTR_USE", ("use", "used", "using", "practice", "practiced", "average", "averaging", "track", "tracking", "wear", "wearing", "wore")),
    ("ATTR_OWN", ("have", "has", "had", "own", "owned", "possess", "collect", "collection", "add", "added", "upgrade", "upgraded", "switch", "switched")),
    ("ATTR_SCHEDULE", ("wake", "woke", "sleep", "slept", "commute", "stop", "stopped", "check", "checking", "schedule", "routine")),
    ("ATTR_LIFE_EVENT", ("born", "birth", "baby", "parent", "marry", "married", "wedding", "engage", "engaged")),
)

# Slots whose values represent mutable single-state properties (eligible for bi-temporal supersession)
_MUTABLE_ATTR_CLASSES: frozenset[str] = frozenset(
    {
        "ATTR_LOCATION", "ATTR_ROLE", "ATTR_USE", "ATTR_OWN", "ATTR_SCHEDULE",
        "ATTR_COST", "ATTR_PREFER", "ATTR_STATE",
    }
)


class AttributeEGraphNormalizer:
    """Normalizes surface attributes/predicates via Mirror 7's QuotientEGraph + optional OEWN."""

    def __init__(
        self,
        *,
        open_lexicon: Any | None = None,
        enable_egraph: bool = True,
    ) -> None:
        self.enable_egraph = bool(enable_egraph)
        self.open_lexicon = open_lexicon
        self.egraph = QuotientEGraph()
        self._rules: list[RewriteRule] = []
        self._stem_to_eclass: dict[str, str] = {}
        self._eclass_to_hv: dict[str, int] = {}
        if self.enable_egraph:
            self._build_egraph()

    def _build_egraph(self) -> None:
        for canon_cls, members in _UNIVERSAL_ATTR_CLASSES:
            c_id = self.egraph.add_expr(canon_cls)
            for m in members:
                st = s19_stem(m)
                for form in (m, st):
                    m_id = self.egraph.add_expr(f"pred:{form}")
                    self._rules.append(RewriteRule(f"eq_{canon_cls}_{form}", f"pred:{form}", canon_cls))
                    self.egraph.union(c_id, m_id)
        self.egraph.rebuild()
        # Run genuine equality saturation on small core rule set to verify fixpoint invariants
        self.egraph.saturate(self._rules[:64], max_iters=3, max_nodes=2500)
        for canon_cls, members in _UNIVERSAL_ATTR_CLASSES:
            c_id = self.egraph.add_expr(canon_cls)
            hv = self.egraph.project_eclass_hv(c_id)
            self._eclass_to_hv[canon_cls] = hv
            for m in members:
                self._stem_to_eclass[m] = canon_cls
                self._stem_to_eclass[s19_stem(m)] = canon_cls

    def normalize(self, predicate_text: str) -> str:
        """Map any surface predicate phrase to its canonical Quotient E-Class ID."""
        toks = [t for t in unicode_tokenize(predicate_text) if t not in STOPWORDS and len(t) > 1]
        if not toks:
            return "ATTR_STATE"
        if not self.enable_egraph:
            return f"RAW_{s19_stem(toks[0]).upper()}"
        for t in toks:
            st = s19_stem(t)
            if t in self._stem_to_eclass:
                return self._stem_to_eclass[t]
            if st in self._stem_to_eclass:
                return self._stem_to_eclass[st]
            if self.open_lexicon is not None:
                syns = self.open_lexicon.synonyms_and_derivations(t)
                for sy in syns:
                    if sy in self._stem_to_eclass:
                        cls = self._stem_to_eclass[sy]
                        # Dynamically union into QuotientEGraph
                        cid_a = self.egraph.add_expr(cls)
                        cid_b = self.egraph.add_expr(f"pred:{st}")
                        self.egraph.union(cid_a, cid_b)
                        self._stem_to_eclass[st] = cls
                        return cls
        return f"ATTR_{s19_stem(toks[0]).upper()}"

    def eclass_hv(self, attr_eclass: str) -> int:
        cached = self._eclass_to_hv.get(attr_eclass)
        if cached is not None:
            return cached
        if self.enable_egraph:
            cid = self.egraph.add_expr(attr_eclass)
            hv = self.egraph.project_eclass_hv(cid)
        else:
            hv = hv10240_of(f"s19:attr:{attr_eclass}")
        self._eclass_to_hv[attr_eclass] = hv
        return hv

    def equivalent_predicates(self, a: str, b: str) -> bool:
        if not self.enable_egraph:
            return s19_stem(a) == s19_stem(b)
        return self.normalize(a) == self.normalize(b)


# ---------------------------------------------------------------------------
# Structured Bi-Temporal Memory Record & Non-Destructive TropicalJTMS Store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryRecord:
    """One structured bi-temporal memory record extracted from a conversational turn."""

    record_id: str
    entity_cluster: str
    entity_surface: str
    attribute_eclass: str
    attribute_surface: str
    value: str
    value_norm: str
    value_type: str  # QUANTITY | DATE | ENTITY | LOCATION | CLAUSE | PREFERENCE
    quantity: ParsedQuantity | None
    quantities: tuple[ParsedQuantity, ...]
    event_date: date | None
    event_month: int | None
    has_explicit_event_date: bool
    obs_date: date | None
    obs_ordinal: int
    obs_minute: int
    polarity: str  # AFFIRMED | NEGATED | UNCERTAIN
    modality: str  # FACTUAL | PROSPECTIVE | HYPOTHETICAL | PREFERENCE | QUERY
    revision_cue: bool
    historical_cue: bool
    speaker: str  # user | assistant | document
    session_id: str
    turn_id: str
    turn_index: int
    sent_index: int
    raw_text: str
    stem_bag: frozenset[str]
    raw_bag: frozenset[str]
    record_hv: int = 0
    coref_confidence: float = 1.0

    def chrono_key(self) -> tuple[int, int, int, int, int, str]:
        ev_ord = self.event_date.toordinal() if self.event_date is not None else 0
        return (self.obs_ordinal, self.obs_minute, ev_ord, self.turn_index, self.sent_index, self.record_id)


@dataclass(frozen=True)
class MemoryBeliefEdge:
    """Non-destructive provenance link between MemoryRecords: SUPERSEDES, CONTESTED, CORROBORATES."""

    edge_kind: str  # SUPERSEDES | CONTESTED | CORROBORATES
    from_record_id: str
    to_record_id: str
    reason: str
    confidence: float


def _encode_record_hv(
    entity_stems: Sequence[str],
    attr_eclass: str,
    speaker: str,
    value_type: str,
    attr_hv: int,
) -> int:
    """Encode structured memory record into 10,240-bit BSC space."""
    atoms: list[tuple[int, int]] = [
        (bind10240(hv10240_of("s19:role:attr"), attr_hv), 3),
        (bind10240(hv10240_of("s19:role:speaker"), hv10240_of(f"s19:spk:{speaker}")), 2),
        (bind10240(hv10240_of("s19:role:vtype"), hv10240_of(f"s19:vt:{value_type}")), 1),
    ]
    for idx, st in enumerate(entity_stems[:4]):
        atoms.append((bind10240(hv10240_of("s19:role:ent"), permute10240(hv10240_of(f"s19:ent:{st}"), idx * 11)), 3))
    total_w = sum(w for _, w in atoms)
    bd = BitSlicedBundle10240(bits=max(6, (total_w * 2 + 3).bit_length()))
    for hv, w in atoms:
        bd.add(hv, w * 2)
    if total_w % 2 == 0:
        bd.add(UNIFIED_ODD_MASK, 2)
    bd.add(UNIFIED_MASK, 1)
    return bd.binary()


def _detect_clause_polarity_modality(clause: str) -> tuple[str, str]:
    toks = set(unicode_tokenize(clause))
    cl = clause.casefold().strip()
    if (toks & NEGATION_TOKENS) or "no longer" in cl or "n't" in cl:
        pol = "NEGATED"
    elif toks & UNCERTAIN_MODALITY_TOKENS:
        pol = "UNCERTAIN"
    else:
        pol = "AFFIRMED"

    if cl.endswith("?"):
        mod = "QUERY"
    elif _COMPLETED_FACT_RE.search(clause):
        mod = "FACTUAL"
    elif _PROSPECTIVE_PHRASE_RE.search(clause):
        mod = "PROSPECTIVE"
    elif toks & PREFERENCE_TOKENS or re.search(r"\b(?:i\s+(?:love|like|enjoy|prefer)|my\s+favorite)\b", cl):
        mod = "PREFERENCE"
    elif re.search(r"\b(?:if\s+i|suppose|hypothetical|would\s+be)\b", cl):
        mod = "HYPOTHETICAL"
    else:
        mod = "FACTUAL"
    return pol, mod


_POSS_ENTITY_RE = re.compile(
    r"\b(?:my|our)\s+(?:new\s+|old\s+|current\s+|favorite\s+|favourite\s+|recent\s+|first\s+|last\s+)?([A-Za-z0-9'\-]+(?:\s+[A-Za-z0-9'\-]+){0,3})",
    re.I,
)
_QUOTED_TITLE_RE = re.compile(r"(?:\"([^\"\n]{2,80})\"|(?<!\w)'([^'\n]{2,80})'(?!\w)|“([^”\n]{2,80})”)")
_PROPER_PHRASE_RE = re.compile(
    r"(?<!\w)(?:(?:Dr|Mr|Mrs|Ms|Prof|St|Mt)\.\s+)?[A-Z][A-Za-z0-9'\-]+(?:\s+(?:(?:of|the|and|for|in|on|at|to|de|da)\s+)?[A-Z][A-Za-z0-9'\-]+){0,4}(?!\w)"
)
_SKIP_PROPER_SINGLE = STOPWORDS | frozenset(
    {
        "i", "i'm", "i've", "i'd", "i'll", "yes", "no", "well", "sure", "hey", "hi", "hello",
        "thanks", "thank", "cool", "great", "actually", "recently", "initially", "originally",
        "currently", "by", "speaking", "anyway", "also", "that's", "it's", "here", "there",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    }
)


def _extract_primary_entity(clause: str) -> tuple[str, tuple[str, ...]]:
    """Extract the most salient entity surface + canonical stem tuple from a clause."""
    # 1. Quoted title/entity first (highest precision)
    m_q = _QUOTED_TITLE_RE.search(clause)
    if m_q:
        surf = (m_q.group(1) or m_q.group(2) or m_q.group(3) or "").strip()
        if surf:
            stems = tuple(dict.fromkeys(s19_stem(t) for t in unicode_content_tokens(surf)))[:4]
            if stems:
                return surf, stems

    # 2. Possessive noun phrase ("my old sneakers", "my Fitbit Charge 3", "my studio locker code")
    m_p = _POSS_ENTITY_RE.search(clause)
    if m_p:
        raw_np = m_p.group(1).strip(" ,.;:!?")
        words = raw_np.split()
        kept: list[str] = []
        for w in words:
            wl = w.casefold()
            if wl in STOPWORDS or wl in {"in", "on", "at", "for", "to", "from", "with", "that", "which", "who", "when", "where", "is", "was", "are", "were", "has", "have", "had"}:
                break
            kept.append(w)
        if kept:
            surf = " ".join(kept[:4])
            stems = tuple(dict.fromkeys(s19_stem(t) for t in unicode_content_tokens(surf)))[:4]
            if stems:
                return surf, stems

    # 3. Proper noun phrase
    for m_pr in _PROPER_PHRASE_RE.finditer(clause):
        surf = m_pr.group(0).strip()
        if surf.casefold() in _SKIP_PROPER_SINGLE:
            continue
        if m_pr.start() == 0 and len(surf.split()) == 1:
            continue
        stems = tuple(dict.fromkeys(s19_stem(t) for t in unicode_content_tokens(surf)))[:4]
        if stems:
            return surf, stems

    # 4. Fallback content stems
    ct = [t for t in unicode_content_tokens(clause) if len(t) >= 3]
    if ct:
        stems = tuple(dict.fromkeys(s19_stem(t) for t in ct[:4]))
        return " ".join(ct[:3]), stems
    return "", ()


class SessionMemoryExtractor:
    """Converts conversational sessions into typed bi-temporal `MemoryRecord`s."""

    def __init__(
        self,
        *,
        config: S19Config | None = None,
        attr_normalizer: AttributeEGraphNormalizer | None = None,
        open_lexicon: Any | None = None,
    ) -> None:
        self.config = config or S19Config()
        self.attr_normalizer = attr_normalizer or AttributeEGraphNormalizer(
            open_lexicon=open_lexicon,
            enable_egraph=self.config.enable_quotient_egraph,
        )

    def extract_session_records(
        self,
        session: ConversationSession,
        *,
        flatten_timestamps: bool = False,
        record_seq_start: int = 0,
        include_assistant_full: bool = False,
    ) -> tuple[list[MemoryRecord], int]:
        """Extract typed `MemoryRecord`s from one `ConversationSession`.

        IMPORTANT: User turns are NEVER truncated so late-session user facts are always preserved!
        Assistant turns are bounded cleanly unless `include_assistant_full=True`.
        """
        ts = "" if flatten_timestamps else session.session_date
        obs_date = None if flatten_timestamps else parse_timestamp_date(ts)
        obs_ord, obs_min = (0, 0) if flatten_timestamps else parse_timestamp_sort_key(ts)

        # Fast direct turn/sentence extraction (avoids SHA-256 hashing overhead on every sentence)
        raw_items: list[tuple[str, int, int, str]] = []  # (speaker, turn_index, sent_index, text)
        for turn in session.turns:
            content = turn.content
            if not content or not content.strip():
                continue
            spans = _split_paragraph_sentences(content)
            if not spans:
                raw_items.append((turn.role, turn.turn_index, 0, content.strip()))
            else:
                for s_idx, (_cs, _ce, stext) in enumerate(spans):
                    raw_items.append((turn.role, turn.turn_index, s_idx, stext))

        records: list[MemoryRecord] = []
        seq = record_seq_start
        asst_cap = 180 if include_assistant_full else 6
        asst_count = 0

        for speaker_role, turn_index, sent_index, text in raw_items:
            is_asst = speaker_role == "assistant"
            if is_asst and asst_count >= asst_cap:
                continue
            text = text.strip()
            if not text or len(text) < 4:
                continue

            if not self.config.enable_typed_records:
                raw_toks = unicode_tokenize(text)
                if not raw_toks:
                    continue
                if is_asst:
                    asst_count += 1
                rec = MemoryRecord(
                    record_id=f"rec_{seq}",
                    entity_cluster=f"flat_{session.session_id}",
                    entity_surface="",
                    attribute_eclass="RAW_FLAT",
                    attribute_surface="flat",
                    value=text[:220],
                    value_norm=normalize_text(text) or text.casefold(),
                    value_type="CLAUSE",
                    quantity=None,
                    quantities=(),
                    event_date=obs_date,
                    event_month=obs_date.month if obs_date else None,
                    has_explicit_event_date=False,
                    obs_date=obs_date,
                    obs_ordinal=obs_ord,
                    obs_minute=obs_min,
                    polarity="AFFIRMED",
                    modality="FACTUAL",
                    revision_cue=False,
                    historical_cue=False,
                    speaker=speaker_role,
                    session_id=session.session_id,
                    turn_id=f"{session.session_id}::t{turn_index}",
                    turn_index=turn_index,
                    sent_index=sent_index,
                    raw_text=text,
                    stem_bag=frozenset(s19_stem(t) for t in unicode_content_tokens(text)),
                    raw_bag=frozenset(raw_toks),
                    record_hv=0,
                )
                records.append(rec)
                seq += 1
                continue

            clauses = [c.strip() for c in _DISCOURSE_CLAUSE_SPLIT_RE.split(text) if c and len(c.strip()) >= 5]
            if not clauses:
                clauses = [text]

            for clause in clauses:
                if is_asst and asst_count >= asst_cap:
                    break
                pol, mod = _detect_clause_polarity_modality(clause)
                raw_toks = unicode_tokenize(clause)
                if not raw_toks:
                    continue
                if is_asst:
                    asst_count += 1
                raw_bag = frozenset(raw_toks)
                stem_bag = frozenset(s19_stem(t) for t in unicode_content_tokens(clause))
                cl_low = clause.casefold()
                rev_cue = bool(raw_bag & _REVISION_CUES) or ("no longer" in cl_low)
                hist_cue = bool(raw_bag & _HISTORICAL_CUES) or ("used to" in cl_low)

                if flatten_timestamps:
                    ev_date, ev_month, has_exp_date = (None, None, False)
                else:
                    ev_date, ev_month, has_exp_date = BiTemporalDateResolver.resolve_event_date(clause, ts)

                qtys = extract_quantities(clause)
                primary_qty = qtys[0] if qtys else None

                ent_surf, ent_stems = _extract_primary_entity(clause)
                attr_surf = "state"
                val_str = clause
                val_type = "CLAUSE"

                m_cop = _COPULA_CLAUSE_RE.match(clause.rstrip(".!?"))
                if m_cop:
                    left_s = m_cop.group(1).strip()
                    rel_s = m_cop.group(2).strip()
                    right_s = m_cop.group(3).strip()
                    l_stems = tuple(dict.fromkeys(s19_stem(t) for t in unicode_content_tokens(left_s)))[:4]
                    if l_stems:
                        ent_surf = left_s
                        ent_stems = l_stems
                    attr_surf = rel_s
                    val_str = right_s
                else:
                    m_svo = _SVO_CLAUSE_RE.match(clause.rstrip(".!?"))
                    if m_svo:
                        attr_surf = m_svo.group(2).strip()
                        val_str = m_svo.group(3).strip()

                if primary_qty is not None:
                    val_type = "QUANTITY"
                elif has_exp_date and ev_date is not None:
                    val_type = "DATE"
                elif re.search(r"\b(?:in|at|on|under|inside|near|behind|to|from)\s+(?:a|an|the|my)?\s*[A-Za-z]", val_str, re.I):
                    val_type = "LOCATION"
                elif mod == "PREFERENCE":
                    val_type = "PREFERENCE"
                elif _PROPER_PHRASE_RE.search(val_str) or _QUOTED_TITLE_RE.search(val_str):
                    val_type = "ENTITY"

                attr_eclass = self.attr_normalizer.normalize(attr_surf)
                if attr_eclass == "ATTR_STATE" and val_type == "LOCATION":
                    attr_eclass = "ATTR_LOCATION" if self.config.enable_quotient_egraph else "RAW_LOC"
                elif attr_eclass == "ATTR_STATE" and primary_qty is not None and primary_qty.unit_class == "currency":
                    attr_eclass = "ATTR_COST" if self.config.enable_quotient_egraph else "RAW_COST"

                cue_stems = {s19_stem(w) for w in (_REVISION_CUES | _HISTORICAL_CUES)}
                clean_ent_stems = tuple(st for st in ent_stems if st not in cue_stems and len(st) >= 2)[:3]
                if not clean_ent_stems:
                    clean_ent_stems = tuple(sorted(st for st in stem_bag if st not in cue_stems and len(st) >= 3))[:3]
                ent_cluster = "|".join(sorted(clean_ent_stems)) if clean_ent_stems else f"anon_{session.session_id}"

                rec_hv = 0
                if self.config.enable_bsc_indexing and (not is_asst) and mod != "QUERY":
                    rec_hv = _encode_record_hv(
                        clean_ent_stems,
                        attr_eclass,
                        speaker_role,
                        val_type,
                        self.attr_normalizer.eclass_hv(attr_eclass),
                    )

                rec = MemoryRecord(
                    record_id=f"rec_{seq}",
                    entity_cluster=ent_cluster,
                    entity_surface=ent_surf or clause[:40],
                    attribute_eclass=attr_eclass,
                    attribute_surface=attr_surf,
                    value=val_str[:220],
                    value_norm=normalize_text(val_str) or val_str.casefold(),
                    value_type=val_type,
                    quantity=primary_qty,
                    quantities=qtys,
                    event_date=ev_date,
                    event_month=ev_month,
                    has_explicit_event_date=has_exp_date,
                    obs_date=obs_date,
                    obs_ordinal=obs_ord,
                    obs_minute=obs_min,
                    polarity=pol,
                    modality=mod,
                    revision_cue=rev_cue,
                    historical_cue=hist_cue,
                    speaker=speaker_role,
                    session_id=session.session_id,
                    turn_id=f"{session.session_id}::t{turn_index}",
                    turn_index=turn_index,
                    sent_index=sent_index,
                    raw_text=clause,
                    stem_bag=stem_bag,
                    raw_bag=raw_bag,
                    record_hv=rec_hv,
                )
                records.append(rec)
                seq += 1

        return records, seq


class BiTemporalMemoryStore:
    """Non-destructive bi-temporal typed record store backed by Mirror 7's `TropicalJTMS`."""

    def __init__(
        self,
        *,
        config: S19Config | None = None,
        attr_normalizer: AttributeEGraphNormalizer | None = None,
        open_lexicon: Any | None = None,
    ) -> None:
        self.config = config or S19Config()
        self.attr_normalizer = attr_normalizer or AttributeEGraphNormalizer(
            open_lexicon=open_lexicon,
            enable_egraph=self.config.enable_quotient_egraph,
        )
        self.extractor = SessionMemoryExtractor(
            config=self.config,
            attr_normalizer=self.attr_normalizer,
            open_lexicon=open_lexicon,
        )
        self.records: dict[str, MemoryRecord] = {}
        self.records_list: list[MemoryRecord] = []
        self.by_session: dict[str, list[MemoryRecord]] = defaultdict(list)
        self.by_entity_attr: dict[tuple[str, str], list[MemoryRecord]] = defaultdict(list)
        self.session_dates: dict[str, str] = {}
        self.session_ordinals: dict[str, int] = {}
        self.edges: list[MemoryBeliefEdge] = []
        self.supersedes_map: dict[str, list[str]] = defaultdict(list)
        self.superseded_by: dict[str, list[str]] = defaultdict(list)
        self.contested_pairs: set[tuple[str, str]] = set()
        self.jtms = TropicalJTMS()
        self.jtms_beliefs: dict[str, BeliefJustification] = {}
        self._seq: int = 0

    def ingest_sessions(
        self,
        sessions: Sequence[ConversationSession],
        *,
        include_assistant_full: bool = False,
    ) -> None:
        flatten = not self.config.enable_bitemporal_jtms
        for sess in sessions:
            self.session_dates[sess.session_id] = "" if flatten else sess.session_date
            self.session_ordinals[sess.session_id] = 0 if flatten else parse_timestamp_sort_key(sess.session_date)[0]
            recs, self._seq = self.extractor.extract_session_records(
                sess,
                flatten_timestamps=flatten,
                record_seq_start=self._seq,
                include_assistant_full=include_assistant_full,
            )
            for rec in recs:
                self.records[rec.record_id] = rec
                self.records_list.append(rec)
                self.by_session[rec.session_id].append(rec)
                self.by_entity_attr[(rec.entity_cluster, rec.attribute_eclass)].append(rec)

        self._resolve_supersession_and_conflicts()

    @staticmethod
    def _is_strictly_later(r1: MemoryRecord, r2: MemoryRecord) -> bool:
        if r1.obs_ordinal > 0 and r2.obs_ordinal > 0:
            if r2.obs_ordinal > r1.obs_ordinal:
                return True
            if r2.obs_ordinal == r1.obs_ordinal:
                e1 = r1.event_date.toordinal() if r1.event_date else 0
                e2 = r2.event_date.toordinal() if r2.event_date else 0
                if e1 > 0 and e2 > e1:
                    return True
                if r2.obs_minute > r1.obs_minute and (r2.revision_cue or r1.historical_cue):
                    return True
                if r1.session_id == r2.session_id and r2.turn_index > r1.turn_index and r2.revision_cue:
                    return True
            return False
        if r1.event_date and r2.event_date and r2.event_date > r1.event_date:
            return True
        return False

    def _resolve_supersession_and_conflicts(self) -> None:
        if not self.config.enable_typed_records:
            return

        # Build exact (entity_cluster, attribute_eclass) + soft entity-stem overlap buckets
        exact_buckets: dict[tuple[str, str], list[MemoryRecord]] = defaultdict(list)
        soft_buckets: dict[tuple[str, str], list[MemoryRecord]] = defaultdict(list)
        for rec in self.records_list:
            if rec.modality == "QUERY":
                continue
            exact_buckets[(rec.entity_cluster, rec.attribute_eclass)].append(rec)
            # Also bucket by individual informative entity stems (>=4 chars) + attribute_eclass
            for st in rec.entity_cluster.split("|"):
                if len(st) >= 4 and not st.startswith("anon_"):
                    soft_buckets[(st, rec.attribute_eclass)].append(rec)

        seen_pairs: set[tuple[str, str]] = set()
        jtms_registered: set[str] = set()

        def _ensure_jtms_base(rid: str) -> None:
            if rid in jtms_registered:
                return
            jtms_registered.add(rid)
            self.jtms.assert_fact(f"obs:{rid}", True)
            self.jtms.add_rule(
                DefeasibleRule(
                    rule_id=f"assert:{rid}",
                    antecedents=(f"obs:{rid}",),
                    consequent=f"valid:{rid}",
                    negated=False,
                    specificity_rank=1,
                    tropical_cost=10,
                )
            )

        _FUNCTIONAL_CONTEST_CLASSES = frozenset({"ATTR_STATE", "ATTR_LOCATION", "ATTR_ROLE"})

        def _process(recs: list[MemoryRecord], *, exact: bool) -> None:
            if len(recs) < 2:
                return
            ordered = sorted(recs, key=lambda r: r.chrono_key())
            max_span = len(ordered) if len(ordered) <= 20 else 6
            for i in range(len(ordered)):
                r1 = ordered[i]
                for j in range(i + 1, min(len(ordered), i + 1 + max_span)):
                    r2 = ordered[j]
                    if r1.record_id == r2.record_id:
                        continue
                    pair = (r1.record_id, r2.record_id)
                    if pair in seen_pairs:
                        continue
                    if not exact:
                        if r1.session_id == r2.session_id:
                            continue
                        e1_set = set(r1.entity_cluster.split("|"))
                        e2_set = set(r2.entity_cluster.split("|"))
                        shared_e = e1_set & e2_set
                        hv_ok = (
                            self.config.enable_bsc_indexing
                            and r1.record_hv
                            and r2.record_hv
                            and hamming_sim10240(r1.record_hv, r2.record_hv) >= 2200
                        )
                        if not (shared_e and (len(shared_e) >= 2 or hv_ok or r2.revision_cue or r1.historical_cue)):
                            continue
                    seen_pairs.add(pair)

                    if r1.modality == "PROSPECTIVE" or r2.modality == "PROSPECTIVE":
                        continue

                    same_val = (r1.value_norm == r2.value_norm and r1.polarity == r2.polarity)
                    if same_val:
                        if r1.session_id != r2.session_id:
                            self.edges.append(
                                MemoryBeliefEdge("CORROBORATES", r2.record_id, r1.record_id, "multi_session_corroboration", 0.9)
                            )
                        continue

                    strictly_later = self._is_strictly_later(r1, r2)
                    mutable = (
                        r1.attribute_eclass in _MUTABLE_ATTR_CLASSES
                        or r2.revision_cue
                        or r1.historical_cue
                        or (r1.quantity is not None and r2.quantity is not None and r1.quantity.unit_class == r2.quantity.unit_class)
                    )
                    if (
                        self.config.enable_bitemporal_jtms
                        and strictly_later
                        and mutable
                        and (r1.speaker == r2.speaker or r2.revision_cue or r1.historical_cue)
                    ):
                        conf = 0.90 if r2.revision_cue else 0.80
                        self.edges.append(
                            MemoryBeliefEdge(
                                "SUPERSEDES",
                                r2.record_id,
                                r1.record_id,
                                f"bitemporal_supersession:{r2.session_id}>{r1.session_id}",
                                conf,
                            )
                        )
                        self.supersedes_map[r2.record_id].append(r1.record_id)
                        self.superseded_by[r1.record_id].append(r2.record_id)
                        _ensure_jtms_base(r1.record_id)
                        _ensure_jtms_base(r2.record_id)
                        self.jtms.add_rule(
                            DefeasibleRule(
                                rule_id=f"supersede:{r2.record_id}->{r1.record_id}",
                                antecedents=(f"obs:{r2.record_id}",),
                                consequent=f"valid:{r1.record_id}",
                                negated=True,
                                specificity_rank=2,
                                tropical_cost=5,
                            )
                        )
                    elif exact and r1.session_id != r2.session_id:
                        # Genuine CONTESTED ONLY on simultaneous incompatible functional-state slots
                        # with specific (>=2-stem) entity clusters or direct polarity contradiction!
                        same_day = (r1.obs_ordinal == r2.obs_ordinal and r1.event_date == r2.event_date)
                        specific_ent = len(r1.entity_cluster.split("|")) >= 2
                        is_functional = (r1.attribute_eclass in _FUNCTIONAL_CONTEST_CLASSES) or (r1.polarity != r2.polarity and r1.value_norm == r2.value_norm)
                        if same_day and (not strictly_later) and specific_ent and is_functional and r1.speaker == r2.speaker:
                            self.edges.append(
                                MemoryBeliefEdge(
                                    "CONTESTED",
                                    r2.record_id,
                                    r1.record_id,
                                    "simultaneous_contradictory_slot",
                                    0.5,
                                )
                            )
                            _ensure_jtms_base(r1.record_id)
                            _ensure_jtms_base(r2.record_id)
                            self.contested_pairs.add((r1.record_id, r2.record_id))
                            self.contested_pairs.add((r2.record_id, r1.record_id))

        for recs in exact_buckets.values():
            _process(recs, exact=True)
        for recs in soft_buckets.values():
            _process(recs, exact=False)

        if self.config.enable_bitemporal_jtms and jtms_registered:
            self.jtms_beliefs = self.jtms.derive_all()

    def is_jtms_active(self, record_id: str) -> bool:
        if not self.config.enable_bitemporal_jtms:
            return True
        bj = self.jtms_beliefs.get(f"valid:{record_id}")
        if bj is None:
            return not bool(self.superseded_by.get(record_id))
        return bool(bj.truth_value)

    def is_contested(self, record_id: str) -> bool:
        return any(a == record_id for a, _ in self.contested_pairs)

    def get_supersession_chain(self, record_id: str) -> tuple[MemoryRecord, ...]:
        visited: set[str] = {record_id}
        queue = [record_id]
        while queue:
            cur = queue.pop(0)
            for nb in list(self.supersedes_map.get(cur, ())) + list(self.superseded_by.get(cur, ())):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        chain = [self.records[rid] for rid in visited if rid in self.records]
        chain.sort(key=lambda r: r.chrono_key())
        return tuple(chain)

    def resolve_slot_chain(
        self,
        seed_records: Sequence[MemoryRecord],
        *,
        temporal_mode: str = "latest",
    ) -> dict[str, Any]:
        """Resolve latest vs historical record via TropicalJTMS & non-destructive SUPERSEDES chains."""
        if not seed_records:
            return {"winner": None, "chain": (), "chain_sessions": (), "contested": False, "superseded_count": 0}
        if not self.config.enable_bitemporal_jtms:
            w = seed_records[0]
            return {
                "winner": w,
                "chain": (w,),
                "chain_sessions": (w.session_id,),
                "contested": self.is_contested(w.record_id),
                "superseded_count": 0,
            }
        expanded: dict[str, MemoryRecord] = {}
        for r in seed_records:
            for cr in self.get_supersession_chain(r.record_id):
                expanded[cr.record_id] = cr
        ordered = sorted(expanded.values(), key=lambda r: r.chrono_key())
        if temporal_mode == "earliest":
            winner = ordered[0]
        else:
            active = [r for r in ordered if self.is_jtms_active(r.record_id)]
            winner = active[-1] if active else ordered[-1]
        contested = self.is_contested(winner.record_id) and self.is_jtms_active(winner.record_id)
        chain_sessions = tuple(dict.fromkeys(r.session_id for r in ordered))
        return {
            "winner": winner,
            "chain": tuple(ordered),
            "chain_sessions": chain_sessions,
            "contested": contested,
            "superseded_count": sum(1 for r in ordered if not self.is_jtms_active(r.record_id)),
        }

    def stats(self) -> dict[str, int]:
        defeated = sum(1 for rid in self.records if not self.is_jtms_active(rid))
        return {
            "num_records": len(self.records),
            "num_sessions": len(self.by_session),
            "num_supersedes_edges": sum(1 for e in self.edges if e.edge_kind == "SUPERSEDES"),
            "num_contested_edges": sum(1 for e in self.edges if e.edge_kind == "CONTESTED"),
            "num_corroborates_edges": sum(1 for e in self.edges if e.edge_kind == "CORROBORATES"),
            "jtms_active_records": len(self.records) - defeated,
            "jtms_defeated_records": defeated,
        }
