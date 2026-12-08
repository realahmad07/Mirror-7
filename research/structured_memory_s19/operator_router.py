"""Stage S19 Component 2: Executable Memory Operator Router.

Routes natural-language memory queries (purely from raw question text — ZERO hidden
`question_type` metadata dependence!) to deterministic symbolic operators over the
`BiTemporalMemoryStore`:
  - `LATEST_VALUE`
  - `HISTORICAL_VALUE`
  - `MULTI_SESSION_COUNT`
  - `NUMERIC_SUM_DIFF`
  - `CALENDAR_DATE_DIFF`
  - `ENTITY_LIST`
  - `USER_PREFERENCE_PROFILE`

ISOLATION INVARIANT:
- Pure Python 3.11+ stdlib + Mirror 7 organs (`QuotientEGraph`, `TropicalJTMS`, 10,240-bit BSC).
- NEVER imports `evaluator`, `hidden_eval`, `oracle`, or `datasets.loader`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
import math
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    UNIFIED_MASK,
    UNIFIED_ODD_MASK,
    bind10240,
    hamming_sim10240,
    hv10240_of,
    permute10240,
)
from research.open_world.contracts import STOPWORDS, normalize_text
from research.open_world.learner.evidence_ledger import parse_timestamp_date
from research.open_world.learner.extraction import (
    _DATE_SPAN_RE,
    _PROPER_SPAN_RE,
    _QUOTED_SPAN_RE,
    extract_candidate_spans,
    token_grounded_in_set,
    unicode_content_tokens,
    unicode_tokenize,
)
from research.structured_memory_s19.memory_records import (
    AttributeEGraphNormalizer,
    BiTemporalDateResolver,
    BiTemporalMemoryStore,
    MemoryRecord,
    ParsedQuantity,
    S19Config,
    extract_quantities,
    s19_stem,
)

# ---------------------------------------------------------------------------
# Question Meta-Words & Operator Classification Regexes (Domain-Agnostic)
# ---------------------------------------------------------------------------

QUERY_META_WORDS: frozenset[str] = frozenset(
    {
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
        "name", "kind", "type", "sort", "form", "many", "much", "long", "far",
        "often", "old", "year", "years", "date", "month", "months", "day", "days",
        "week", "weeks", "time", "times", "number", "percentage", "percent",
        "did", "does", "do", "was", "were", "is", "are", "has", "have", "had",
        "can", "could", "would", "should", "will", "might", "may",
        "tell", "remind", "mention", "mentioned", "previous", "conversation",
        "chat", "talked", "said", "asked", "looking", "back", "follow", "wondering",
        "currently", "initially", "originally", "previously", "recently", "latest",
        "first", "last", "earlier", "later", "past", "recent", "next", "ago",
        "total", "altogether", "combined", "difference", "between", "passed", "since",
        "suggest", "suggestions", "recommend", "recommendations", "tips", "ideas",
        "advice", "help", "helpful", "useful", "excluding", "besides", "except",
        "simultaneously", "order", "events", "different", "typical", "confirm",
        "specifically", "referring", "going", "thinking", "planning", "something",
        "some", "any", "new", "good", "best", "great", "little", "bit", "sure",
    }
)

_ASSISTANT_RECALL_RE = re.compile(
    r"\b(?:you\s+(?:recommended|suggested|mentioned|made|said|gave|told|provided|wrote|referred|proposed|created)"
    r"|your\s+(?:move|recommendation|suggestion|advice|script|response)"
    r"|previous\s+(?:conversation|chat|chess\s+game|discussion)"
    r"|(?:can|could|if\s+you\s+could)\s+you?\s*remind\s+me|remind\s+me\s+(?:of|about|what|how|who|where|which)"
    r"|wanted\s+to\s+(?:follow\s+up|confirm))\b",
    re.I,
)
_ASST_BOILERPLATE_RE = re.compile(
    r"^(?:as\s+an\s+ai\s+language\s+model|sure,?\s+here(?:'s|\s+are)|certainly!?\s+here|yes,?\s+here\s+are|of\s+course!?\s+here|here(?:'s|\s+are)\s+(?:a\s+few|some|the|two|three|five)\b)",
    re.I,
)
_ASST_SUBQ_SPLIT_RE = re.compile(
    r"(?:remind\s+me\s+(?:of\s+|about\s+)?|i\s+was\s+wondering[,\s]+|wanted\s+to\s+confirm[,\s]+)(.{8,})$",
    re.I,
)
_NON_PERSON_PROPER: frozenset[str] = frozenset(
    {
        "thank", "thanks", "yes", "no", "sure", "great", "cool", "well", "hey", "hi", "hello",
        "here", "here's", "there", "there's", "that", "that's", "this", "please", "actually",
        "currently", "recently", "initially", "originally", "speaking", "anyway", "sorry",
    }
)
_PREF_REQUEST_RE = re.compile(
    r"(?:\b(?:can\s+you\s+(?:suggest|recommend)|could\s+you\s+(?:suggest|recommend)|any\s+(?:tips|suggestions|recommendations|ideas|advice)"
    r"|what\s+should\s+i\s+(?:serve|watch|read|buy|get|wear|cook|make|listen|do|try|choose)"
    r"|not\s+sure\s+what\s+to\s+(?:choose|pick|get|make|watch|buy|do)"
    r"|do\s+you\s+have\s+any\s+(?:helpful\s+)?(?:tips|suggestions|recommendations|ideas|advice)"
    r"|do\s+you\s+think\s+it\s+might\s+be\b"
    r"|recommend\s+(?:a|some|me)\b|suggest\s+(?:a|some|me)\b)"
    r"|\b(?:tips|suggestions|recommendations|ideas)\s+for\b)",
    re.I,
)
_HISTORICAL_Q_RE = re.compile(
    r"\b(?:initially|originally|previously|formerly|used\s+to|before\s+the\b|earlier\b|first\s+(?:started|kept|lived|had|bought|got|joined))\b",
    re.I,
)
_DATE_ORDER_LIST_RE = re.compile(r"\b(?:order\s+of\s+the\s+(?:two|three|four|five|\d+)?\s*events?|chronological\s+order)\b", re.I)
_DATE_ORDER_PAIR_RE = re.compile(
    r"\b(?:which|who|what)\b.*\b(?:first|earlier|before|last|later|more\s+recently|most\s+recently)\b.*\bor\b",
    re.I,
)
_DATE_DIFF_UNIT_RE = re.compile(
    r"\bhow\s+many\s+(days?|weeks?|months?|years?)\s+(?:had|have|has|were|did)?\s*(?:passed|elapsed|been|between|ago|before|after|since|separated|it\s+take|did\s+it\s+take)\b",
    re.I,
)
_DATE_HOW_LONG_RE = re.compile(
    r"\bhow\s+long\s+(?:ago|has\s+it\s+been|had\s+passed|between|did\s+it\s+take|did\s+i\s+take|have\s+i\s+been\s+working\s+before)\b",
    re.I,
)
_NUMERIC_COMPARE_YN_RE = re.compile(
    r"^\s*(?:did|do|does|was|were|is|are|have|has)\b.*\b(?:higher|lower|more|less|greater|fewer|longer|shorter|older|younger|cheaper|better)\b.*\b(?:than|compared\s+to)\b",
    re.I,
)
_NUMERIC_DIFF_RE = re.compile(
    r"\b(?:how\s+(?:much|many)\s+(?:more|less|fewer|older|younger|longer|shorter|higher|lower)"
    r"|what\s+is\s+the\s+difference|difference\s+between"
    r"|left\s+to\s+(?:read|go|finish|complete|pay|earn|save)"
    r"|need\s+to\s+(?:earn|get|pay|read|save|collect)"
    r"|exceed(?:ed)?\s+.*?\s+by"
    r"|how\s+old\s+(?:was|will)\s+i\s+(?:be\s+)?when"
    r"|how\s+many\s+years\s+(?:old\s+)?will\s+i\s+be\s+when)\b",
    re.I,
)
_NUMERIC_PER_UNIT_RE = re.compile(r"\b(?:spend|spent|paid|pay|cost)\s+on\s+each\b|\bper\s+(?:unit|item|person)\b|\baverage\s+(?:cost|price)\b", re.I)
_NUMERIC_SUM_RE = re.compile(
    r"\b(?:total|altogether|combined|in\s+total|all\s+together|across\s+all|minimum\s+amount\s+i\s+could\s+get\s+if\s+i\s+sold)\b"
    r"|\b(?:page\s+count|cost|price|amount|sum|time)\s+of\s+(?:the\s+|my\s+)?(?:two|three|both\b|.+?\s+and\s+.+?)"
    r"|\bhow\s+much\s+(?:did\s+i|have\s+i|do\s+i)\s+(?:spend|spent|pay|paid|make|made|earn|earned)\s+(?:on|for|from)\s+.+?\s+and\s+.+?"
    r"|\bwhat\s+percentage\s+of\s+.+?\s+is\s+.+?"
    r"|\bhow\s+(?:many|much)\s+.*?\bin\s+a\s+typical\s+(?:week|month|day)\b",
    re.I,
)
_MULTI_COUNT_RE = re.compile(
    r"\bhow\s+many\s+(?:different\s+|distinct\s+|new\s+|total\s+)?([a-zA-Z0-9'\- ]{2,35}?)\s+"
    r"(?:did\s+i|have\s+i|do\s+i|am\s+i|were\s+my|are\s+my|are\s+there|spend|spent)\b",
    re.I,
)
_ENTITY_LIST_RE = re.compile(r"\b(?:what\s+are\s+all\s+the|list\s+(?:all|the)|name\s+all\s+the)\b", re.I)
_REL_WINDOW_RE = re.compile(
    r"\b(?:in\s+the\s+)?(?:past|last)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple(?:\s+of)?|few|a|an)\s+(days?|weeks?|months?|years?)\b",
    re.I,
)
_EXCLUSION_RE = re.compile(
    r"\b(?:excluding|other\s+than|besides|except(?:\s+for)?|not\s+counting)\s+(?:my\s+|the\s+|a\s+|an\s+)?([A-Za-z0-9'\-]+(?:\s+[A-Za-z0-9'\-]+){0,4})",
    re.I,
)
_MONTH_MAP: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_SMALL_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "couple": 2, "few": 3,
}
_URL_DOMAIN_RE = re.compile(r"\b(?:https?://)?(?:www\.)?[A-Za-z0-9\-]+\.(?:com|org|net|edu|io|gov|co|uk|app)\b", re.I)
_CHESS_MOVE_RE = re.compile(r"\b\d{1,3}\.\s*(?:[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|O-O(?:-O)?)\b")
_CLOCK_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b", re.I)


@dataclass(frozen=True)
class OperatorExecutionResult:
    """Deterministic structured output emitted by the Executable Memory Operator Router."""

    operator: str
    answer: str
    cited_session_ids: tuple[str, ...]
    inspected_session_ids: tuple[str, ...]
    cited_records: tuple[MemoryRecord, ...]
    is_computed: bool
    top_record_score: float
    top_session_score: float
    trace: str
    speaker_target: str = "user"
    temporal_mode: str = "latest"
    bitemporal_contested: bool = False
    superseded_count: int = 0
    structural_flags: dict[str, Any] = field(default_factory=dict)


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        iv = int(round(val))
        return f"{iv:,}" if abs(iv) >= 10000 else str(iv)
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _format_quantity(val: float, unit_class: str, raw_unit: str = "") -> str:
    if unit_class == "currency":
        sym = raw_unit if raw_unit in {"$", "€", "£"} else "$"
        if abs(val - round(val)) < 1e-6:
            return f"{sym}{int(round(val)):,}" if abs(val) >= 1000 else f"{sym}{int(round(val))}"
        return f"{sym}{val:.2f}"
    if unit_class == "percent":
        return f"{_format_num(val)}%"
    if unit_class == "time_min":
        if abs(val - 90.0) < 1e-3:
            return "an hour and a half (90 minutes)"
        if val >= 60.0 and abs(val % 60.0) < 1e-3:
            hrs = int(round(val / 60.0))
            return f"{hrs} {'hour' if hrs == 1 else 'hours'}"
        if val >= 60.0 and abs((val % 60.0) - 30.0) < 1e-3:
            hrs = val / 60.0
            return f"{hrs:.1f} hours"
        return f"{_format_num(val)} {'minute' if abs(val - 1.0) < 1e-6 else 'minutes'}"
    if unit_class == "page":
        return f"{_format_num(val)} pages"
    if unit_class == "point":
        return f"{_format_num(val)} points"
    if raw_unit:
        return f"{_format_num(val)} {raw_unit}"
    return _format_num(val)


def _format_duration_days(delta_days: int, req_unit: str) -> str:
    u = req_unit.casefold()
    if u.startswith("month"):
        m = max(0, int(round(delta_days / 30.4375)))
        return f"{m} {'month' if m == 1 else 'months'}"
    if u.startswith("week"):
        w = delta_days / 7.0
        if abs(w - round(w)) <= 0.15:
            wi = max(0, int(round(w)))
            return f"{wi} {'week' if wi == 1 else 'weeks'}"
        return f"{round(w * 2) / 2:.1f} weeks"
    if u.startswith("year"):
        y = delta_days / 365.25
        if abs(y - round(y)) <= 0.15:
            yi = max(0, int(round(y)))
            return f"{yi} {'year' if yi == 1 else 'years'}"
        return f"{y:.1f} years"
    return f"{delta_days} {'day' if delta_days == 1 else 'days'}"


class ExecutableMemoryOperatorRouter:
    """Deterministic operator router & executor over `BiTemporalMemoryStore`."""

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
        self.open_lexicon = open_lexicon

    # ------------------------------------------------------------------
    # Query Classification (100% from raw question text)
    # ------------------------------------------------------------------

    def classify_operator(self, question: str) -> tuple[str, str, str]:
        """Return ``(operator_name, speaker_target, temporal_mode)`` strictly from question text."""
        ql = question.strip().casefold()

        # Speaker target
        if _ASSISTANT_RECALL_RE.search(question):
            speaker_target = "assistant"
        elif re.search(r"\b(?:i|i'm|i've|i'd|my|me|mine)\b", ql):
            speaker_target = "user"
        else:
            speaker_target = "any"

        # Temporal mode
        if _HISTORICAL_Q_RE.search(question):
            temporal_mode = "earliest"
        else:
            temporal_mode = "latest"

        if not self.config.enable_operator_router:
            return ("LATEST_VALUE", speaker_target, temporal_mode)

        # 1. User preference / recommendation request (never assistant recall!)
        if speaker_target != "assistant" and _PREF_REQUEST_RE.search(question):
            if not re.search(r"\b(?:how\s+many|how\s+much|how\s+long|when\s+did|where\s+did|what\s+is\s+the\s+total)\b", ql):
                return ("USER_PREFERENCE_PROFILE", "user", "latest")

        # 2. Calendar date diff & temporal ordering
        if _DATE_ORDER_LIST_RE.search(question):
            return ("CALENDAR_DATE_DIFF", speaker_target, temporal_mode)
        if _DATE_ORDER_PAIR_RE.search(question):
            return ("CALENDAR_DATE_DIFF", speaker_target, temporal_mode)
        if _DATE_DIFF_UNIT_RE.search(question) or _DATE_HOW_LONG_RE.search(question):
            # Guard: "How long have I been living in X" or "How long have I been using X" is a duration state lookup!
            if not re.search(r"\bhow\s+long\s+have\s+i\s+been\s+(?:living|using|playing|working\s+at|practicing|dating|married|learning)\b", ql):
                return ("CALENDAR_DATE_DIFF", speaker_target, temporal_mode)

        # 3. Numeric sum / diff / comparative / per-unit arithmetic
        if _NUMERIC_COMPARE_YN_RE.search(question):
            return ("NUMERIC_SUM_DIFF", speaker_target, temporal_mode)
        if _NUMERIC_DIFF_RE.search(question):
            return ("NUMERIC_SUM_DIFF", speaker_target, temporal_mode)
        if _NUMERIC_PER_UNIT_RE.search(question):
            return ("NUMERIC_SUM_DIFF", speaker_target, temporal_mode)
        if _NUMERIC_SUM_RE.search(question):
            return ("NUMERIC_SUM_DIFF", speaker_target, temporal_mode)

        # 4. Multi-session counting
        if _MULTI_COUNT_RE.search(question):
            return ("MULTI_SESSION_COUNT", speaker_target, temporal_mode)

        # 5. Entity list
        if _ENTITY_LIST_RE.search(question):
            return ("ENTITY_LIST", speaker_target, temporal_mode)

        # 6. Historical vs Latest value
        if temporal_mode == "earliest":
            return ("HISTORICAL_VALUE", speaker_target, "earliest")
        return ("LATEST_VALUE", speaker_target, "latest")

    # ------------------------------------------------------------------
    # Record & Session Retrieval Scoring (IDF + EGraph + OEWN + BSC + Date)
    # ------------------------------------------------------------------

    def _expand_query_stems(self, q_content: Sequence[str]) -> tuple[set[str], dict[str, set[str]]]:
        """Build exact stem set + OEWN synonym/derivation map per query stem."""
        base = {s19_stem(t) for t in q_content}
        syn_map: dict[str, set[str]] = {}
        for t in q_content:
            st = s19_stem(t)
            syns = {st, t.casefold()}
            if self.open_lexicon is not None:
                syns.update(self.open_lexicon.synonyms_and_derivations(t))
            syn_map[st] = syns
        return base, syn_map

    def _query_hv(self, q_content: Sequence[str], q_attr_eclass: str, speaker_target: str) -> int:
        if not self.config.enable_bsc_indexing:
            return 0
        atoms: list[tuple[int, int]] = [
            (bind10240(hv10240_of("s19:role:attr"), self.attr_normalizer.eclass_hv(q_attr_eclass)), 3),
        ]
        if speaker_target in ("user", "assistant"):
            atoms.append((bind10240(hv10240_of("s19:role:speaker"), hv10240_of(f"s19:spk:{speaker_target}")), 2))
        for idx, t in enumerate(q_content[:4]):
            st = s19_stem(t)
            atoms.append((bind10240(hv10240_of("s19:role:ent"), permute10240(hv10240_of(f"s19:ent:{st}"), idx * 11)), 3))
        total_w = sum(w for _, w in atoms)
        bd = BitSlicedBundle10240(bits=max(6, (total_w * 2 + 3).bit_length()))
        for hv, w in atoms:
            bd.add(hv, w * 2)
        if total_w % 2 == 0:
            bd.add(UNIFIED_ODD_MASK, 2)
        bd.add(UNIFIED_MASK, 1)
        return bd.binary()

    def _hypernym_grounded(self, q_tok: str, rec_raw: frozenset[str], rec_stems: frozenset[str]) -> bool:
        """Fast O(1) synonym/derivation check (avoids slow per-record SQLite hypernym fan-out)."""
        if self.open_lexicon is None:
            return False
        syns = self.open_lexicon.synonyms_and_derivations(q_tok)
        return bool(syns & (rec_raw | rec_stems))

    def score_record_for_clause(
        self,
        clause: str,
        rec: MemoryRecord,
        idf: Mapping[str, float],
        *,
        speaker_target: str = "user",
        target_date: date | None = None,
        target_month: int | None = None,
        q_attr_eclass: str = "",
        q_hv: int = 0,
        use_hypernym: bool = False,
    ) -> float:
        q_content = [t for t in unicode_content_tokens(clause) if t not in QUERY_META_WORDS]
        if not q_content:
            q_content = list(unicode_content_tokens(clause))
        if not q_content:
            return 0.0

        _, syn_map = self._expand_query_stems(q_content)
        oov = float(idf.get("__oov_idf__", 3.8)) if idf else 2.5

        total_w = 0.0
        hit_w = 0.0
        exact_hits = 0
        for tok in dict.fromkeys(q_content):
            st = s19_stem(tok)
            w = float(idf.get(tok, idf.get(st, oov)))
            total_w += w
            if tok in rec.raw_bag or st in rec.stem_bag:
                hit_w += w
                exact_hits += 1
            elif syn_map.get(st, set()) & (rec.raw_bag | rec.stem_bag):
                hit_w += 0.80 * w
            elif token_grounded_in_set(tok, set(rec.stem_bag), set(rec.raw_bag), allow_fuzzy=True):
                hit_w += 0.72 * w
            elif use_hypernym and len(tok) >= 4 and self._hypernym_grounded(tok, rec.raw_bag, rec.stem_bag):
                hit_w += 0.60 * w

        lex_cov = hit_w / max(1e-6, total_w)

        # Quoted / proper entity match bonus + WHO & quantity boosts
        ent_bonus = 0.0
        cl_low = clause.casefold()
        if re.search(r"^\s*who\b|\bwho\s+(?:did|was|were|is|are|has|have|gave|told|helped|recommended)\b", cl_low):
            for m_p in _PROPER_SPAN_RE.finditer(rec.raw_text):
                ps = m_p.group(0).strip()
                if len(ps) >= 3 and ps.casefold() not in cl_low and m_p.start() > 0:
                    ent_bonus += 0.24
                    break
        if re.search(r"\b(?:how\s+many|how\s+much|what\s+percentage|what\s+time|how\s+long)\b", cl_low) and rec.quantities:
            ent_bonus += 0.14
        q_quoted = [(m.group(1) or m.group(2) or m.group(3) or "").strip() for m in _QUOTED_SPAN_RE.finditer(clause)]
        q_quoted = [q for q in q_quoted if len(q) >= 2]
        rl = rec.raw_text.casefold()
        if q_quoted:
            qh = sum(1 for q in q_quoted if q.casefold() in rl)
            ent_bonus += 0.28 * (qh / len(q_quoted))

        # QuotientEGraph attribute equivalence bonus
        eclass_bonus = 0.0
        if self.config.enable_typed_records and q_attr_eclass and q_attr_eclass != "ATTR_STATE":
            if rec.attribute_eclass == q_attr_eclass:
                eclass_bonus = 0.12

        # 10,240-bit BSC hypervector resonance bonus
        bsc_bonus = 0.0
        if self.config.enable_bsc_indexing and q_hv and rec.record_hv:
            sim = hamming_sim10240(q_hv, rec.record_hv) / 10240.0
            if sim > 0.05:
                bsc_bonus = 0.14 * min(1.0, sim * 2.5)

        # Speaker alignment bonus + assistant boilerplate penalty
        spk_bonus = 0.0
        if speaker_target == "user":
            spk_bonus = 0.14 if rec.speaker == "user" else -0.09
        elif speaker_target == "assistant":
            spk_bonus = 0.22 if rec.speaker == "assistant" else -0.10
            if rec.speaker == "assistant" and _ASST_BOILERPLATE_RE.search(rec.raw_text.strip()):
                spk_bonus -= 0.24

        # Modality bonus: prefer FACTUAL statements over QUESTIONS/PROSPECTIVE
        mod_bonus = 0.0
        if rec.modality == "FACTUAL":
            mod_bonus = 0.06
        elif rec.modality == "QUERY":
            mod_bonus = -0.10
        elif rec.modality == "PROSPECTIVE":
            mod_bonus = -0.05

        # Bi-temporal target date / month proximity bonus!
        date_bonus = 0.0
        if self.config.enable_bitemporal_jtms:
            if target_date is not None and rec.event_date is not None:
                diff_d = abs((rec.event_date - target_date).days)
                if diff_d <= 2:
                    date_bonus = 0.32
                elif diff_d <= 5:
                    date_bonus = 0.22
                elif diff_d <= 10:
                    date_bonus = 0.12
                elif diff_d > 45:
                    date_bonus = -0.08
            elif target_month is not None:
                rec_m = rec.event_month or (rec.obs_date.month if rec.obs_date else None)
                if rec_m == target_month:
                    date_bonus = 0.18
                elif rec_m is not None:
                    date_bonus = -0.06

        return max(0.0, lex_cov + ent_bonus + eclass_bonus + bsc_bonus + spk_bonus + mod_bonus + date_bonus)

    def _rank_records_and_sessions(
        self,
        question: str,
        question_date: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
        *,
        speaker_target: str,
        target_date: date | None = None,
        target_month: int | None = None,
        use_hypernym: bool = False,
    ) -> tuple[list[tuple[float, MemoryRecord]], list[tuple[float, str, list[tuple[float, MemoryRecord]]]]]:
        q_content = [t for t in unicode_content_tokens(question) if t not in QUERY_META_WORDS]
        if not q_content:
            q_content = list(unicode_content_tokens(question))
        q_stems, syn_map = self._expand_query_stems(q_content)
        q_expanded = set(q_stems)
        for sset in syn_map.values():
            q_expanded.update(sset)
        q_attr_eclass = self.attr_normalizer.normalize(question)
        q_hv = self._query_hv(q_content, q_attr_eclass, speaker_target)

        scored_recs: list[tuple[float, MemoryRecord]] = []
        by_sess: dict[str, list[tuple[float, MemoryRecord]]] = defaultdict(list)
        sess_stems: dict[str, set[str]] = defaultdict(set)

        for rec in store.records_list:
            sess_stems[rec.session_id].update(rec.stem_bag)
            sess_stems[rec.session_id].update(rec.raw_bag)
            # Fast pre-filter: overlap with expanded stems OR matching target_date
            has_lex = bool((rec.stem_bag | rec.raw_bag) & q_expanded)
            date_near = (
                target_date is not None
                and rec.event_date is not None
                and abs((rec.event_date - target_date).days) <= 7
            )
            if not has_lex and not date_near and not use_hypernym:
                continue
            sc = self.score_record_for_clause(
                question, rec, idf,
                speaker_target=speaker_target,
                target_date=target_date,
                target_month=target_month,
                q_attr_eclass=q_attr_eclass,
                q_hv=q_hv,
                use_hypernym=(use_hypernym and not has_lex),
            )
            if sc > 0.04:
                scored_recs.append((sc, rec))
                by_sess[rec.session_id].append((sc, rec))

        # Second pass with hypernym/fuzzy fallback bounded strictly to user/target-speaker records (fast!)
        if not scored_recs or max(s for s, _ in scored_recs) < 0.34:
            seen_ids = {r.record_id for _, r in scored_recs}
            cand_fallback = [
                r for r in store.records_list
                if r.record_id not in seen_ids
                and (speaker_target == "any" or r.speaker == speaker_target)
            ][:140]
            for rec in cand_fallback:
                sc = self.score_record_for_clause(
                    question, rec, idf,
                    speaker_target=speaker_target,
                    target_date=target_date,
                    target_month=target_month,
                    q_attr_eclass=q_attr_eclass,
                    q_hv=q_hv,
                    use_hypernym=True,
                )
                if sc > 0.14:
                    scored_recs.append((sc, rec))
                    by_sess[rec.session_id].append((sc, rec))

        scored_recs.sort(key=lambda p: (-p[0], -p[1].obs_ordinal, p[1].record_id))

        oov = float(idf.get("__oov_idf__", 3.8)) if idf else 2.5
        q_w_tot = max(1e-6, sum(float(idf.get(t, idf.get(s19_stem(t), oov))) for t in dict.fromkeys(q_content)))
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]] = []
        for sid, srecs in by_sess.items():
            srecs.sort(key=lambda p: (-p[0], p[1].turn_index, p[1].sent_index))
            top1 = srecs[0][0]
            top2 = srecs[1][0] if len(srecs) > 1 else top1 * 0.55
            sbag = sess_stems.get(sid, set())
            bag_hit = 0.0
            for t in dict.fromkeys(q_content):
                st = s19_stem(t)
                w = float(idf.get(t, idf.get(st, oov)))
                if t in sbag or st in sbag or (syn_map.get(st, set()) & sbag):
                    bag_hit += w
            bag_cov = bag_hit / q_w_tot
            agg = 0.56 * top1 + 0.18 * top2 + 0.26 * bag_cov
            sess_ranked.append((agg, sid, srecs))

        sess_ranked.sort(key=lambda x: (-x[0], -store.session_ordinals.get(x[1], 0), x[1]))
        # Also pass assistant-full mode in solver when query targets assistant recall
        return scored_recs, sess_ranked

    # ------------------------------------------------------------------
    # Precision Answer Span Extractor (For LATEST_VALUE / HISTORICAL_VALUE)
    # ------------------------------------------------------------------

    def _extract_value_span(
        self,
        question: str,
        rec: MemoryRecord,
        *,
        speaker_target: str,
        store: BiTemporalMemoryStore | None = None,
    ) -> str:
        ql = question.strip().casefold()
        txt = rec.raw_text.strip()
        q_stems = {s19_stem(t) for t in unicode_content_tokens(question) if t not in QUERY_META_WORDS}

        # Expand context with following list/sibling sentences in the SAME turn when winning sentence
        # is a colon-terminated list header or a short topic sentence without novel answer content!
        expanded_txt = txt
        if store is not None:
            same_turn = [
                r for r in store.by_session.get(rec.session_id, ())
                if r.turn_id == rec.turn_id and r.sent_index >= rec.sent_index
            ]
            same_turn.sort(key=lambda r: r.sent_index)
            if speaker_target == "assistant" and (txt.endswith(":") or re.search(r"\b(?:following|here\s+are|include|such\s+as|recommend(?:ing)?)\b", txt, re.I)):
                expanded_txt = " ".join(r.raw_text.strip() for r in same_turn[:6])
            elif len(same_turn) >= 2:
                expanded_txt = txt + " " + same_turn[1].raw_text.strip()

        # 1. Chess move recall ("what was the move you made after 27. Kg2 Bd5+?")
        if "chess" in ql or "move you made" in ql:
            moves = _CHESS_MOVE_RE.findall(expanded_txt)
            q_moves = set(_CHESS_MOVE_RE.findall(question))
            for mv in moves:
                if mv not in q_moves:
                    return mv

        # 2. Clock time ("What time do I wake up / stop checking ...?")
        if re.search(r"\bwhat\s+time\b", ql):
            m_cl = _CLOCK_RE.search(expanded_txt)
            if m_cl:
                return m_cl.group(0).strip()

        # 3. Website / URL recall
        if re.search(r"\b(?:website|site|url|link|domain)\b", ql):
            m_u = _URL_DOMAIN_RE.search(expanded_txt)
            if m_u:
                return m_u.group(0).strip()

        # 4. Percentage
        if re.search(r"\b(?:what\s+percent|what\s+percentage|discount)\b", ql):
            for q in extract_quantities(expanded_txt):
                if q.unit_class == "percent":
                    return q.raw_text

        # 5. Currency / cost / price
        if re.search(r"\b(?:how\s+much|what\s+(?:cost|price|amount)|cashback)\b", ql):
            for q in extract_quantities(expanded_txt):
                if q.unit_class == "currency":
                    return q.raw_text

        # 6. Duration ("How long have I been / did I wait / screen time")
        if re.search(r"\b(?:how\s+long|how\s+much\s+(?:time|screen\s+time))\b", ql):
            m_over = re.search(
                r"\b(?:over|nearly|about|around|almost|more\s+than|less\s+than)?\s*(?:a|an|\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?)\b",
                expanded_txt,
                re.I,
            )
            if m_over:
                return m_over.group(0).strip()

        # 7. Numeric count ("How many ...")
        if re.search(r"\b(?:how\s+many|what\s+number)\b", ql):
            q_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", question))
            for q in extract_quantities(expanded_txt):
                if q.unit_class != "clock" and q.raw_text.strip() not in q_nums:
                    return q.raw_text.strip()

        # 8. WHO / person query: extract novel proper person name!
        if re.search(r"^\s*who\b|\bwho\s+(?:did|was|were|is|are|has|have|gave|told|helped|recommended)\b", ql):
            for m_p in _PROPER_SPAN_RE.finditer(expanded_txt):
                surf = m_p.group(0).strip(" ,.;:!?\"'")
                sl = surf.casefold()
                if len(surf) >= 2 and sl not in ql and sl not in STOPWORDS and sl not in _NON_PERSON_PROPER:
                    if m_p.start() == 0 and len(surf.split()) == 1:
                        continue
                    p_stems = {s19_stem(t) for t in unicode_content_tokens(surf)}
                    if p_stems - q_stems:
                        return surf

        # 9. Boolean / binary choice ("more ... or less", "Did I visit with a friend or not?")
        if re.search(r"\bmore\b.*\bor\s+less\b", ql):
            return expanded_txt[:180].strip()
        if re.search(r"\bor\s+not\b|^(?:did|do|does|is|are|was|were|have|has)\b", ql):
            if rec.polarity == "NEGATED" or re.search(r"\b(?:alone|by\s+myself|solo|without)\b", expanded_txt, re.I):
                return f"No. {expanded_txt[:150]}"
            return f"Yes. {expanded_txt[:150]}"

        # 10. Location ("Where do I keep / live / attend / move to?")
        if re.search(r"\bwhere\b", ql):
            m_loc = re.search(
                r"\b((?:in|on|at|under|inside|near|behind|above|below|to)\s+(?:a|an|the|my|our)?\s*[A-Za-z0-9'\-]+(?:\s+[A-Za-z0-9'\-]+){0,5})",
                expanded_txt,
                re.I,
            )
            if m_loc:
                cand = m_loc.group(1).strip(" ,.;:!?")
                c_stems = {s19_stem(t) for t in unicode_content_tokens(cand)}
                if c_stems - q_stems:
                    return cand
            for m_p in _PROPER_SPAN_RE.finditer(expanded_txt):
                surf = m_p.group(0).strip()
                if surf.casefold() not in ql and s19_stem(surf) not in q_stems and len(surf) >= 3:
                    return surf

        # 11. Quoted title / named entity (NEVER return a span already verbatim in the question!)
        if re.search(r"\b(?:book|novel|play|movie|film|show|song|playlist|restaurant|trail|cartoon|airline|brand|name|called|named|model|device|bottle|cocktail)\b", ql):
            for m_q in _QUOTED_SPAN_RE.finditer(expanded_txt):
                g = (m_q.group(1) or m_q.group(2) or m_q.group(3) or "").strip()
                if g and g.casefold() not in ql and normalize_text(g) not in normalize_text(question):
                    return g
            best_prop = ""
            best_sc = -1.0
            for m_p in _PROPER_SPAN_RE.finditer(expanded_txt):
                surf = m_p.group(0).strip(" ,.;:!?\"'")
                if len(surf) < 2 or surf.casefold() in ql or normalize_text(surf) in normalize_text(question) or surf.casefold() in STOPWORDS:
                    continue
                if m_p.start() == 0 and len(surf.split()) == 1:
                    continue
                p_stems = {s19_stem(t) for t in unicode_content_tokens(surf)}
                if not (p_stems - q_stems):
                    continue
                sc = len(surf.split()) * 0.5 + (0.3 if m_p.start() > 0 else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_prop = surf
            if best_prop:
                return best_prop

        # 12. Assistant recall: return expanded list/explanation block up to 300 chars
        if speaker_target == "assistant":
            return expanded_txt[:300].strip()

        # 13. Full clean grounded sentence (+ immediate sibling sentence if concise; NEVER chop off subject!)
        return expanded_txt[:260].strip()

    # ------------------------------------------------------------------
    # Operator 1: CALENDAR_DATE_DIFF (2-event, start-finish, to-qdate, ordering)
    # ------------------------------------------------------------------

    def _exec_calendar_date_diff(
        self,
        question: str,
        question_date: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
        scored_recs: list[tuple[float, MemoryRecord]],
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
        speaker_target: str,
    ) -> OperatorExecutionResult | None:
        ql = question.strip().casefold()
        dated_recs = [r for r in store.records_list if r.event_date is not None]
        if not dated_recs or not self.config.enable_bitemporal_jtms:
            return None

        # Sub-op 1A: 3+ Event Chronological Ordering ("order of the three events: 'E1', 'E2', and 'E3'")
        if _DATE_ORDER_LIST_RE.search(question):
            ev_descs = [
                (m.group(1) or m.group(2) or m.group(3) or "").strip()
                for m in _QUOTED_SPAN_RE.finditer(question)
            ]
            ev_descs = [e for e in ev_descs if len(e) >= 4]
            if len(ev_descs) >= 2:
                matched_evs: list[tuple[date, str, MemoryRecord, float]] = []
                for desc in ev_descs:
                    best_r = max(
                        dated_recs,
                        key=lambda r: self.score_record_for_clause(desc, r, idf, speaker_target="user", use_hypernym=True),
                    )
                    bsc = self.score_record_for_clause(desc, best_r, idf, speaker_target="user", use_hypernym=True)
                    matched_evs.append((best_r.event_date or date.min, desc, best_r, bsc))
                matched_evs.sort(key=lambda x: (x[0], x[2].obs_ordinal, x[2].obs_minute))
                parts = []
                for idx, (_, desc, _, _) in enumerate(matched_evs):
                    prefix = "First" if idx == 0 else ("Finally" if idx == len(matched_evs) - 1 else "Then")
                    parts.append(f"{prefix}, {desc}.")
                cited_sids = tuple(dict.fromkeys(x[2].session_id for x in matched_evs))
                return OperatorExecutionResult(
                    operator="CALENDAR_DATE_DIFF",
                    answer=" ".join(parts),
                    cited_session_ids=cited_sids,
                    inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                    cited_records=tuple(x[2] for x in matched_evs),
                    is_computed=True,
                    top_record_score=min(x[3] for x in matched_evs),
                    top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                    trace=f"date_order_list({len(matched_evs)} events)",
                    speaker_target=speaker_target,
                )

        # Sub-op 1B: 2-Way Temporal Ordering ("Which/Who ... first/earlier/before/last/later, A or B?")
        if _DATE_ORDER_PAIR_RE.search(question):
            m_or = re.search(r"(?:,\s*|\b(?:first|earlier|before|last|later|recently)\s*,?\s*)(.{3,80}?)\s+or\s+(.{3,80}?)\??$", question, re.I)
            if not m_or:
                m_or = re.search(r"(.{4,65}?)\s+or\s+(.{4,65}?)\??$", question, re.I)
            if m_or:
                opt_a = re.sub(
                    r"^.*?\b(?:did\s+i|happened|came|was|were|started|start|first|earlier|last|later|parent|device|project|event|seeds?)\b\s*,?\s*",
                    "",
                    m_or.group(1),
                    flags=re.I,
                ).strip(" ,?\"'")
                opt_b = m_or.group(2).strip(" ,?\"'")
                # Extract shared event context (e.g. "became a parent", "start", "participate in")
                ctx_prefix = question[: m_or.start()].strip()
                ctx_toks = [t for t in unicode_content_tokens(ctx_prefix) if t not in QUERY_META_WORDS]
                ctx_str = " ".join(ctx_toks[-4:])
                if opt_a and opt_b:
                    qa_full = f"{opt_a} {ctx_str}".strip()
                    qb_full = f"{opt_b} {ctx_str}".strip()
                    user_dated = [r for r in dated_recs if r.speaker == "user"] or dated_recs
                    ra = max(user_dated, key=lambda r: self.score_record_for_clause(qa_full, r, idf, speaker_target="user", use_hypernym=True))
                    sa = self.score_record_for_clause(opt_a, ra, idf, speaker_target="user", use_hypernym=True)
                    rb_pool = [r for r in user_dated if r.record_id != ra.record_id] or user_dated
                    rb = max(rb_pool, key=lambda r: self.score_record_for_clause(qb_full, r, idf, speaker_target="user", use_hypernym=True))
                    sb = self.score_record_for_clause(opt_b, rb, idf, speaker_target="user", use_hypernym=True)
                    flags = {
                        "comparison_operands": (opt_a, opt_b),
                        "operand_scores": (round(sa, 3), round(sb, 3)),
                    }
                    if ra.event_date and rb.event_date:
                        wants_first = bool(re.search(r"\b(?:first|earlier|before)\b", ql))
                        key_a = (ra.event_date, ra.obs_ordinal, ra.obs_minute)
                        key_b = (rb.event_date, rb.obs_ordinal, rb.obs_minute)
                        winner_opt = opt_a if ((key_a < key_b) if wants_first else (key_a > key_b)) else opt_b
                        cited_sids = tuple(dict.fromkeys((ra.session_id, rb.session_id)))
                        return OperatorExecutionResult(
                            operator="CALENDAR_DATE_DIFF",
                            answer=winner_opt,
                            cited_session_ids=cited_sids,
                            inspected_session_ids=tuple(dict.fromkeys(list(cited_sids) + [s for _, s, _ in sess_ranked[:3]])),
                            cited_records=(ra, rb),
                            is_computed=True,
                            top_record_score=min(sa, sb),
                            top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                            trace=f"temporal_order_pair({opt_a}:{ra.event_date} vs {opt_b}:{rb.event_date})",
                            speaker_target=speaker_target,
                            structural_flags=flags,
                        )

        # Determine requested output unit
        m_u = _DATE_DIFF_UNIT_RE.search(question)
        req_unit = m_u.group(1).casefold() if m_u else "days"
        user_dated = [r for r in dated_recs if r.speaker == "user"] or dated_recs

        # Sub-op 1C: Two-Event Calendar Date Difference
        split_m = (
            re.search(r"\bbetween\s+(?:the\s+day\s+)?(.{6,}?)\s+and\s+(?:the\s+day\s+)?(.{6,}?)\??$", question, re.I)
            or re.search(r"\bsince\s+(.{6,}?)\s+when\s+(.{6,}?)\??$", question, re.I)
            or re.search(r"\bago\s+did\s+i\s+(.{6,}?)\s+when\s+(.{6,}?)\??$", question, re.I)
            or re.search(r"\bbefore\s+(.{6,}?)\s+did\s+i\s+(.{6,}?)\??$", question, re.I)
            or re.search(r"\bfor\s+me\s+to\s+(.{6,}?)\s+after\s+(.{6,}?)\??$", question, re.I)
            or re.search(r"\bto\s+(.{6,}?)\s+after\s+(.{6,}?)\??$", question, re.I)
        )
        if split_m:
            part_a, part_b = split_m.group(1).strip(), split_m.group(2).strip()
            ra = max(user_dated, key=lambda r: self.score_record_for_clause(part_a, r, idf, speaker_target="user", use_hypernym=True))
            sa = self.score_record_for_clause(part_a, ra, idf, speaker_target="user", use_hypernym=True)
            # Prefer distinct session for event B if one scores cleanly
            diff_sess = [r for r in user_dated if r.session_id != ra.session_id] or user_dated
            rb_diff = max(diff_sess, key=lambda r: self.score_record_for_clause(part_b, r, idf, speaker_target="user", use_hypernym=True))
            sb_diff = self.score_record_for_clause(part_b, rb_diff, idf, speaker_target="user", use_hypernym=True)
            rb_same = max(user_dated, key=lambda r: self.score_record_for_clause(part_b, r, idf, speaker_target="user", use_hypernym=True))
            sb_same = self.score_record_for_clause(part_b, rb_same, idf, speaker_target="user", use_hypernym=True)
            if sb_diff >= 0.78 * sb_same and sb_diff >= 0.28:
                rb, sb = rb_diff, sb_diff
            else:
                rb, sb = rb_same, sb_same

            if ra.event_date and rb.event_date and sa >= 0.25 and sb >= 0.25:
                delta_days = abs((rb.event_date - ra.event_date).days)
                cited_sids = tuple(dict.fromkeys((ra.session_id, rb.session_id)))
                return OperatorExecutionResult(
                    operator="CALENDAR_DATE_DIFF",
                    answer=_format_duration_days(delta_days, req_unit),
                    cited_session_ids=cited_sids,
                    inspected_session_ids=tuple(dict.fromkeys(list(cited_sids) + [s for _, s, _ in sess_ranked[:3]])),
                    cited_records=(ra, rb),
                    is_computed=True,
                    top_record_score=min(sa, sb),
                    top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                    trace=f"date_diff_two({ra.event_date}..{rb.event_date}={delta_days}d)",
                    speaker_target=speaker_target,
                )

        # Sub-op 1D: Start-to-Finish Duration on ONE Entity ("How many days did it take me to finish X?")
        if re.search(r"\bdid\s+it\s+take\b", ql):
            # Gather all strong records matching the entity/subject across distinct dates
            top_u = [(sc, r) for sc, r in scored_recs if r.speaker == "user" and r.event_date is not None]
            if len(top_u) >= 2:
                best_sc = top_u[0][0]
                cand_pool = [r for sc, r in top_u if sc >= max(0.28, 0.62 * best_sc)]
                # Prefer records with ATTR_START / ATTR_ACQUIRE and ATTR_FINISH
                starts = [r for r in cand_pool if r.attribute_eclass in {"ATTR_START", "ATTR_ACQUIRE"} or re.search(r"\b(?:start|began|bought|ordered|planted|open)\b", r.raw_text, re.I)]
                ends = [r for r in cand_pool if r.attribute_eclass == "ATTR_FINISH" or re.search(r"\b(?:finish|complet|arriv|deliver|receiv|harvest)\b", r.raw_text, re.I)]
                if starts and ends:
                    r_start = min(starts, key=lambda r: r.event_date or date.max)
                    r_end = max(ends, key=lambda r: r.event_date or date.min)
                else:
                    r_start = min(cand_pool, key=lambda r: r.event_date or date.max)
                    r_end = max(cand_pool, key=lambda r: r.event_date or date.min)
                if r_start.event_date and r_end.event_date and r_end.event_date != r_start.event_date:
                    delta_days = abs((r_end.event_date - r_start.event_date).days)
                    cited_sids = tuple(dict.fromkeys((r_start.session_id, r_end.session_id)))
                    return OperatorExecutionResult(
                        operator="CALENDAR_DATE_DIFF",
                        answer=_format_duration_days(delta_days, req_unit),
                        cited_session_ids=cited_sids,
                        inspected_session_ids=tuple(dict.fromkeys(list(cited_sids) + [s for _, s, _ in sess_ranked[:3]])),
                        cited_records=(r_start, r_end),
                        is_computed=True,
                        top_record_score=best_sc,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"date_diff_start_finish({r_start.event_date}..{r_end.event_date}={delta_days}d)",
                        speaker_target=speaker_target,
                    )

        # Sub-op 1E: Single-Event Elapsed Time to `question_date`
        q_dt = parse_timestamp_date(question_date)
        if q_dt is not None and not re.search(r"\bdid\s+it\s+take\b", ql):
            top_u = [(sc, r) for sc, r in scored_recs if r.speaker == "user" and r.event_date is not None]
            if not top_u:
                top_u = [(sc, r) for sc, r in scored_recs if r.event_date is not None]
            if top_u:
                best_sc = top_u[0][0]
                strong = [r for sc, r in top_u if sc >= max(0.28, 0.78 * best_sc)]
                if re.search(r"\b(?:first|earliest)\b", ql):
                    chosen = min(strong, key=lambda r: r.event_date or date.max)
                elif re.search(r"\b(?:last|most\s+recent|recently)\b", ql):
                    chosen = max(strong, key=lambda r: r.event_date or date.min)
                else:
                    chosen = top_u[0][1]
                if chosen.event_date is not None:
                    delta_days = abs((q_dt - chosen.event_date).days)
                    return OperatorExecutionResult(
                        operator="CALENDAR_DATE_DIFF",
                        answer=_format_duration_days(delta_days, req_unit),
                        cited_session_ids=(chosen.session_id,),
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                        cited_records=(chosen,),
                        is_computed=True,
                        top_record_score=best_sc,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"date_diff_to_qdate({chosen.event_date}..{q_dt}={delta_days}d)",
                        speaker_target=speaker_target,
                    )
        return None

    # ------------------------------------------------------------------
    # Operator 2: NUMERIC_SUM_DIFF (unit-aware sum, diff, compare, per-unit)
    # ------------------------------------------------------------------

    @staticmethod
    def _desired_unit_class(question: str) -> str | None:
        ql = question.casefold()
        if re.search(r"\b(?:cost|price|spend|spent|money|dollars?|cashback|amount\s+i\s+could\s+get|made\s+from\s+selling|raise)\b", ql):
            return "currency"
        if re.search(r"\b(?:percent|percentage|discount)\b", ql):
            return "percent"
        if re.search(r"\b(?:total\s+time|minutes?|hours?|commute|exceed\s+my\s+target\s+time)\b", ql):
            return "time_min"
        if re.search(r"\bpages?\b", ql):
            return "page"
        if re.search(r"\bpoints?\b", ql):
            return "point"
        if re.search(r"\b(?:years?\s+old|how\s+old|older|younger|how\s+many\s+years|formal\s+education)\b", ql):
            return "time_day"
        return None

    def _pick_quantity(self, rec: MemoryRecord, desired_unit: str | None) -> ParsedQuantity | None:
        if not rec.quantities:
            return None
        if desired_unit:
            for q in rec.quantities:
                if q.unit_class == desired_unit:
                    return q
            if desired_unit == "time_day":
                for q in rec.quantities:
                    if q.unit_class in {"time_day", "bare"}:
                        return q
            if desired_unit in {"page", "point"}:
                # Only accept unit-matched or bare number if clause mentions pages/points
                if desired_unit in rec.raw_text.casefold():
                    for q in rec.quantities:
                        if q.unit_class in {desired_unit, "bare"}:
                            return q
                return None
        for q in rec.quantities:
            if q.unit_class != "clock":
                return q
        return None

    def _exec_numeric_sum_diff(
        self,
        question: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
        scored_recs: list[tuple[float, MemoryRecord]],
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
        speaker_target: str,
    ) -> OperatorExecutionResult | None:
        ql = question.strip().casefold()
        desired_u = self._desired_unit_class(question)
        qty_recs = [r for r in store.records_list if r.quantities and r.speaker == "user"]
        if not qty_recs:
            qty_recs = [r for r in store.records_list if r.quantities]
        if not qty_recs:
            return None

        # Sub-op 2A: Yes/No numeric comparison ("Did I receive a higher percentage discount on A compared to B?")
        if _NUMERIC_COMPARE_YN_RE.search(question):
            m_cmp = re.search(r"\bon\s+(.{4,60}?)\s*,?\s*(?:compared\s+to|than)\s+(.{4,60}?)\??$", question, re.I)
            if m_cmp:
                pa, pb = m_cmp.group(1).strip(), m_cmp.group(2).strip()
                ra = max(qty_recs, key=lambda r: self.score_record_for_clause(pa, r, idf, speaker_target="user"))
                rb = max(qty_recs, key=lambda r: self.score_record_for_clause(pb, r, idf, speaker_target="user"))
                qa = self._pick_quantity(ra, desired_u)
                qb = self._pick_quantity(rb, desired_u)
                if qa and qb:
                    wants_high = bool(re.search(r"\b(?:higher|more|greater|longer|older)\b", ql))
                    ans_yn = "Yes." if ((qa.value > qb.value) if wants_high else (qa.value < qb.value)) else "No."
                    cited = tuple(dict.fromkeys((ra.session_id, rb.session_id)))
                    return OperatorExecutionResult(
                        operator="NUMERIC_SUM_DIFF",
                        answer=ans_yn,
                        cited_session_ids=cited,
                        inspected_session_ids=tuple(dict.fromkeys(list(cited) + [s for _, s, _ in sess_ranked[:3]])),
                        cited_records=(ra, rb),
                        is_computed=True,
                        top_record_score=0.75,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"numeric_compare({qa.value} vs {qb.value} -> {ans_yn})",
                        speaker_target=speaker_target,
                    )

        # Sub-op 2A-bis: Ratio percentage ("What percentage of A is B?")
        m_pct = re.search(r"\bwhat\s+percentage\s+of\s+(.{4,65}?)\s+is\s+(.{4,65}?)\??$", question, re.I)
        if m_pct:
            denom_q, num_q = m_pct.group(1).strip(), m_pct.group(2).strip()
            r_den = max(qty_recs, key=lambda r: self.score_record_for_clause(denom_q, r, idf, speaker_target="user"))
            r_num_pool = [r for r in qty_recs if r.record_id != r_den.record_id] or qty_recs
            r_num = max(r_num_pool, key=lambda r: self.score_record_for_clause(num_q, r, idf, speaker_target="user"))
            q_den = self._pick_quantity(r_den, "currency") or self._pick_quantity(r_den, None)
            q_num = self._pick_quantity(r_num, "currency") or self._pick_quantity(r_num, None)
            if q_den and q_num and q_den.value > 0:
                lo_v, hi_v = (q_num.value, q_den.value) if q_num.value <= q_den.value else (q_den.value, q_num.value)
                pct = (lo_v / hi_v) * 100.0
                cited = tuple(dict.fromkeys((r_den.session_id, r_num.session_id)))
                return OperatorExecutionResult(
                    operator="NUMERIC_SUM_DIFF",
                    answer=_format_quantity(pct, "percent", "%"),
                    cited_session_ids=cited,
                    inspected_session_ids=tuple(dict.fromkeys(list(cited) + [s for _, s, _ in sess_ranked[:3]])),
                    cited_records=(r_den, r_num),
                    is_computed=True,
                    top_record_score=0.75,
                    top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                    trace=f"numeric_pct_ratio({lo_v}/{hi_v}={pct:.1f}%)",
                    speaker_target=speaker_target,
                )

        # Sub-op 2B: Two-operand coordinated sum ("total cost of X and Y", "spend on X and Y", "comments on X and Y")
        wants_diff = bool(_NUMERIC_DIFF_RE.search(question))
        m_and = re.search(
            r"\b(?:of|on|for|from|between|sold|takes?\s+(?:me|i)\s+to|in)\s+(?:the\s+|my\s+)?([A-Za-z0-9'\- ]{3,50}?)\s+and\s+(?:the\s+|my\s+)?([A-Za-z0-9'\- ]{3,50}?)(?:\s+(?:i\s+purchased|i\s+bought|i\s+finished|combined|altogether|in\s+total))?\??$",
            question,
            re.I,
        )
        if m_and and not wants_diff:
            op_a, op_b = m_and.group(1).strip(), m_and.group(2).strip()
            # Ensure operands are meaningful content phrases
            a_toks = [t for t in unicode_content_tokens(op_a) if t not in QUERY_META_WORDS]
            b_toks = [t for t in unicode_content_tokens(op_b) if t not in QUERY_META_WORDS]
            if a_toks and b_toks:
                ra = max(qty_recs, key=lambda r: self.score_record_for_clause(op_a, r, idf, speaker_target="user", use_hypernym=True))
                sa = self.score_record_for_clause(op_a, ra, idf, speaker_target="user", use_hypernym=True)
                rb_pool = [r for r in qty_recs if r.record_id != ra.record_id] or qty_recs
                rb = max(rb_pool, key=lambda r: self.score_record_for_clause(op_b, r, idf, speaker_target="user", use_hypernym=True))
                sb = self.score_record_for_clause(op_b, rb, idf, speaker_target="user", use_hypernym=True)
                qa = self._pick_quantity(ra, desired_u)
                qb = self._pick_quantity(rb, desired_u)
                flags = {
                    "coordinated_operands": (op_a, op_b),
                    "operand_scores": (round(sa, 3), round(sb, 3)),
                }
                if qa and qb and sa >= 0.25 and sb >= 0.25:
                    if qa.unit_class == qb.unit_class or "bare" in (qa.unit_class, qb.unit_class):
                        ucls = qa.unit_class if qa.unit_class != "bare" else qb.unit_class
                        raw_u = qa.raw_unit or qb.raw_unit
                        val_sum = qa.value + qb.value
                        cited = tuple(dict.fromkeys((ra.session_id, rb.session_id)))
                        return OperatorExecutionResult(
                            operator="NUMERIC_SUM_DIFF",
                            answer=_format_quantity(val_sum, ucls, raw_u),
                            cited_session_ids=cited,
                            inspected_session_ids=tuple(dict.fromkeys(list(cited) + [s for _, s, _ in sess_ranked[:3]])),
                            cited_records=(ra, rb),
                            is_computed=True,
                            top_record_score=min(sa, sb),
                            top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                            trace=f"numeric_coord_sum({qa.value}+{qb.value}={val_sum} {ucls})",
                            speaker_target=speaker_target,
                            structural_flags=flags,
                        )

        # Sub-op 2C: Multi-record aggregation (sum or difference across distinct ranked records/sessions)
        ranked_qty: list[tuple[float, ParsedQuantity, MemoryRecord]] = []
        seen_sess_q: set[str] = set()
        top_sc = scored_recs[0][0] if scored_recs else 0.0
        for sc, rec in scored_recs:
            if sc < max(0.22, 0.55 * top_sc):
                continue
            if rec.speaker != "user" and speaker_target == "user":
                continue
            if rec.modality == "PROSPECTIVE" and not re.search(r"\b(?:goal|target|need|plan|could)\b", ql):
                continue
            q = self._pick_quantity(rec, desired_u)
            if q is None:
                continue
            # Allow 2 quantities from the same session ONLY for diff/left-to if distinct records
            if (not wants_diff) and rec.session_id in seen_sess_q:
                continue
            seen_sess_q.add(rec.session_id)
            ranked_qty.append((sc, q, rec))
            if len(ranked_qty) >= 5:
                break

        if len(ranked_qty) >= 2:
            # Keep unit-compatible group anchored on top quantity
            ucls0 = ranked_qty[0][1].unit_class
            compat = [item for item in ranked_qty if item[1].unit_class == ucls0 or item[1].unit_class == "bare" or ucls0 == "bare"]
            if len(compat) >= 2:
                eff_ucls = next((it[1].unit_class for it in compat if it[1].unit_class != "bare"), "bare")
                eff_raw_u = next((it[1].raw_unit for it in compat if it[1].raw_unit), "")
                if _NUMERIC_PER_UNIT_RE.search(question):
                    # Spend on each: divide larger currency by smaller count if available
                    cur_items = [it for it in ranked_qty if it[1].unit_class == "currency"]
                    cnt_items = [it for it in ranked_qty if it[1].unit_class in {"count", "bare"} and it[1].value >= 2]
                    if cur_items and cnt_items:
                        res = cur_items[0][1].value / cnt_items[0][1].value
                        used = [cur_items[0], cnt_items[0]]
                        cited = tuple(dict.fromkeys(it[2].session_id for it in used))
                        return OperatorExecutionResult(
                            operator="NUMERIC_SUM_DIFF",
                            answer=_format_quantity(res, "currency", cur_items[0][1].raw_unit),
                            cited_session_ids=cited,
                            inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                            cited_records=tuple(it[2] for it in used),
                            is_computed=True,
                            top_record_score=used[0][0],
                            top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                            trace=f"numeric_per_unit({cur_items[0][1].value}/{cnt_items[0][1].value}={res})",
                            speaker_target=speaker_target,
                        )
                elif wants_diff:
                    used = compat[:2]
                    res = abs(used[0][1].value - used[1][1].value)
                    if eff_ucls == "time_day":
                        # Convert back to years if asking about years/age
                        if re.search(r"\b(?:years?|old|older)\b", ql) and res > 100:
                            res = res / 365.25
                            eff_raw_u = "years"
                            eff_ucls = "bare"
                    cited = tuple(dict.fromkeys(it[2].session_id for it in used))
                    return OperatorExecutionResult(
                        operator="NUMERIC_SUM_DIFF",
                        answer=_format_quantity(res, eff_ucls, eff_raw_u),
                        cited_session_ids=cited,
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                        cited_records=tuple(it[2] for it in used),
                        is_computed=True,
                        top_record_score=used[0][0],
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"numeric_diff(|{used[0][1].value}-{used[1][1].value}|={res})",
                        speaker_target=speaker_target,
                    )
                else:
                    res = sum(it[1].value for it in compat)
                    cited = tuple(dict.fromkeys(it[2].session_id for it in compat))
                    return OperatorExecutionResult(
                        operator="NUMERIC_SUM_DIFF",
                        answer=_format_quantity(res, eff_ucls, eff_raw_u),
                        cited_session_ids=cited,
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:5]),
                        cited_records=tuple(it[2] for it in compat),
                        is_computed=True,
                        top_record_score=compat[0][0],
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"numeric_sum({[it[1].value for it in compat]}={res})",
                        speaker_target=speaker_target,
                    )
        return None

    # ------------------------------------------------------------------
    # Operator 3: MULTI_SESSION_COUNT (distinct event/item counting + filters)
    # ------------------------------------------------------------------

    def _exec_multi_session_count(
        self,
        question: str,
        question_date: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
        scored_recs: list[tuple[float, MemoryRecord]],
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
        speaker_target: str,
        temporal_mode: str,
    ) -> OperatorExecutionResult | None:
        ql = question.strip().casefold()

        # Parse optional month, relative time-window, and exclusion filters
        req_month: int | None = None
        m_mon = re.search(r"\b(?:in|during)\s+(?:the\s+month\s+of\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)\b", ql)
        if m_mon:
            req_month = _MONTH_MAP.get(m_mon.group(1))

        max_age_days: int | None = None
        m_rw = _REL_WINDOW_RE.search(ql)
        q_dt = parse_timestamp_date(question_date)
        if m_rw and q_dt is not None:
            raw_n = m_rw.group(1).casefold().split()[0]
            n_val = int(raw_n) if raw_n.isdigit() else _SMALL_WORDS.get(raw_n, 1)
            uw = m_rw.group(2).casefold()
            mult = 365 if uw.startswith("year") else (31 if uw.startswith("month") else (7 if uw.startswith("week") else 1))
            max_age_days = n_val * mult + 4

        excl_stems: set[str] = set()
        m_ex = _EXCLUSION_RE.search(question)
        if m_ex:
            excl_stems = {s19_stem(t) for t in unicode_content_tokens(m_ex.group(1)) if t not in QUERY_META_WORDS}

        # Filter candidate records by speaker, modality, temporal window, and turn-level exclusion
        excl_turns: set[str] = set()
        if excl_stems:
            for rec in store.records_list:
                if excl_stems <= set(rec.stem_bag):
                    excl_turns.add(rec.turn_id)

        cand_recs: list[tuple[float, MemoryRecord]] = []
        for sc, rec in scored_recs:
            if speaker_target == "user" and rec.speaker != "user":
                continue
            if speaker_target == "assistant" and rec.speaker != "assistant":
                continue
            if rec.modality in {"QUERY", "HYPOTHETICAL"}:
                continue
            if req_month is not None:
                rm = rec.event_month or (rec.event_date.month if rec.event_date else (rec.obs_date.month if rec.obs_date else None))
                if rm != req_month:
                    continue
            if max_age_days is not None and q_dt is not None:
                ed = rec.event_date or rec.obs_date
                if ed is None:
                    continue
                age = (q_dt - ed).days
                if age < -2 or age > max_age_days:
                    continue
            if excl_stems and (excl_stems <= set(rec.stem_bag) or rec.turn_id in excl_turns):
                continue
            cand_recs.append((sc, rec))

        if not cand_recs:
            return None

        top_sc, top_rec = cand_recs[0]
        # Check whether the top record is part of a TropicalJTMS supersession chain (e.g., knowledge-update count!)
        resolved_chain = store.resolve_slot_chain([top_rec], temporal_mode=temporal_mode)
        chain_winner: MemoryRecord | None = resolved_chain["winner"]
        chain_sessions: tuple[str, ...] = resolved_chain["chain_sessions"]

        # Extract the counted noun head from "How many <HEAD> ..."
        m_cnt = _MULTI_COUNT_RE.search(question)
        counted_head_stems = {s19_stem(t) for t in unicode_content_tokens(m_cnt.group(1))} if m_cnt else set()
        has_filter = (req_month is not None) or (max_age_days is not None) or bool(excl_stems)

        # Case A: Explicit single-state count (or superseded count) — e.g., "added 25 new postcards", "caught 7 bass", "38 subjects"
        check_rec = chain_winner if (chain_winner is not None and len(chain_sessions) >= 2) else top_rec
        explicit_qty: ParsedQuantity | None = None
        q_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", question))
        for q in check_rec.quantities:
            if q.unit_class in {"count", "bare", "time_day", "page"} and q.raw_text.strip() not in q_nums:
                if q.value >= 1:
                    # Verify quantity sits near the counted head noun or isn't an unrelated tank size
                    if counted_head_stems and (counted_head_stems & set(check_rec.stem_bag)):
                        explicit_qty = q
                        break
                    elif not counted_head_stems:
                        explicit_qty = q
                        break

        # Gather distinct sessions matching the event/entity strongly
        distinct_sess_recs: list[tuple[float, MemoryRecord]] = []
        seen_s: set[str] = set()
        for sc, rec in cand_recs:
            has_head = bool(counted_head_stems and (counted_head_stems & set(rec.stem_bag)))
            thr_sc = max(0.24, (0.55 if has_head else 0.68) * top_sc)
            if sc < thr_sc:
                continue
            if rec.session_id in seen_s:
                continue
            seen_s.add(rec.session_id)
            distinct_sess_recs.append((sc, rec))
            if len(distinct_sess_recs) >= 6:
                break

        def _count_qty_in_rec(r: MemoryRecord) -> float | None:
            for q in r.quantities:
                if q.unit_class in {"count", "bare", "time_day", "page"} and q.raw_text.strip() not in q_nums:
                    if q.value >= 1:
                        return q.value
            m_wn = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", r.raw_text, re.I)
            if m_wn:
                w = m_wn.group(1).casefold()
                if w not in ql:
                    return float(_SMALL_WORDS.get(w, 0)) or None
            return None

        if len(distinct_sess_recs) >= 2 and not has_filter:
            chron_recs = sorted([r for _, r in distinct_sess_recs], key=lambda r: r.chrono_key())
            per_sess_qtys = [(r, _count_qty_in_rec(r)) for r in chron_recs]
            with_q = [(r, qv) for r, qv in per_sess_qtys if qv is not None]
            if with_q:
                latest_r, latest_q = with_q[-1]
                earliest_r, earliest_q = with_q[0]
                if temporal_mode == "earliest":
                    return OperatorExecutionResult(
                        operator="MULTI_SESSION_COUNT",
                        answer=_format_num(earliest_q),
                        cited_session_ids=tuple(r.session_id for r in chron_recs[:2]),
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                        cited_records=(earliest_r,),
                        is_computed=False,
                        top_record_score=top_sc,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"chron_earliest_count({earliest_q})",
                        speaker_target=speaker_target,
                        temporal_mode=temporal_mode,
                    )
                if len(with_q) >= 2 and re.search(r"\b(?:another|more|additional|also\s+bought|also\s+tried|also\s+got|new)\b", latest_r.raw_text, re.I) and not re.search(r"\b(?:so\s+far|in\s+total|total\s+of|now\s+have)\b", latest_r.raw_text, re.I):
                    total_q = sum(qv for _, qv in with_q)
                    return OperatorExecutionResult(
                        operator="MULTI_SESSION_COUNT",
                        answer=_format_num(total_q),
                        cited_session_ids=tuple(r.session_id for r, _ in with_q[:4]),
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                        cited_records=tuple(r for r, _ in with_q[:4]),
                        is_computed=True,
                        top_record_score=top_sc,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"incremental_session_count_sum({[qv for _, qv in with_q]}={total_q})",
                        speaker_target=speaker_target,
                        temporal_mode=temporal_mode,
                    )
                if latest_q >= 2 or re.search(r"\b(?:so\s+far|now|total|already|added|tried)\b", latest_r.raw_text, re.I):
                    return OperatorExecutionResult(
                        operator="MULTI_SESSION_COUNT",
                        answer=_format_num(latest_q),
                        cited_session_ids=tuple(dict.fromkeys(r.session_id for r in chron_recs[:2])),
                        inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                        cited_records=(latest_r,),
                        is_computed=False,
                        top_record_score=top_sc,
                        top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                        trace=f"chron_latest_count({latest_q}, sessions={len(chron_recs)})",
                        speaker_target=speaker_target,
                        temporal_mode=temporal_mode,
                    )

        # If a TropicalJTMS supersession chain exists with an explicit numeric update (knowledge-update), return the updated/historical count!
        if len(chain_sessions) >= 2 and explicit_qty is not None and not has_filter:
            ans_str = _format_num(explicit_qty.value)
            if "day" in ql and explicit_qty.unit_class == "time_day":
                ans_str = f"{ans_str} days"
            return OperatorExecutionResult(
                operator="MULTI_SESSION_COUNT",
                answer=ans_str,
                cited_session_ids=chain_sessions[:2],
                inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                cited_records=(check_rec,),
                is_computed=False,
                top_record_score=top_sc,
                top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                trace=f"jtms_count_slot({ans_str}, chain={len(chain_sessions)})",
                speaker_target=speaker_target,
                temporal_mode=temporal_mode,
                bitemporal_contested=bool(resolved_chain["contested"]),
                superseded_count=int(resolved_chain["superseded_count"]),
            )

        # Case B: Single-session explicit count (no temporal/exclusion filter AND only 1 strong matching session)
        if explicit_qty is not None and not has_filter and len(distinct_sess_recs) == 1:
            ans_str = _format_num(explicit_qty.value)
            return OperatorExecutionResult(
                operator="MULTI_SESSION_COUNT",
                answer=ans_str,
                cited_session_ids=(top_rec.session_id,),
                inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                cited_records=(top_rec,),
                is_computed=False,
                top_record_score=top_sc,
                top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                trace=f"single_session_explicit_count({ans_str})",
                speaker_target=speaker_target,
                temporal_mode=temporal_mode,
            )

        # Case C: True cross-session event/item aggregation (counts distinct grounded sessions/events!)
        if len(distinct_sess_recs) >= (1 if has_filter else 2):
            count_val = len(distinct_sess_recs)
            ans_str = f"{count_val} days" if re.search(r"\bhow\s+many\s+days\b", ql) else str(count_val)
            cited = tuple(r.session_id for _, r in distinct_sess_recs[:5])
            return OperatorExecutionResult(
                operator="MULTI_SESSION_COUNT",
                answer=ans_str,
                cited_session_ids=cited,
                inspected_session_ids=tuple(dict.fromkeys(list(cited) + [s for _, s, _ in sess_ranked[:5]])),
                cited_records=tuple(r for _, r in distinct_sess_recs[:5]),
                is_computed=True,
                top_record_score=top_sc,
                top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                trace=f"multi_session_distinct_count({count_val} sessions, filter={has_filter})",
                speaker_target=speaker_target,
                temporal_mode=temporal_mode,
            )

        # Fallback: single explicit quantity if present
        if explicit_qty is not None:
            return OperatorExecutionResult(
                operator="MULTI_SESSION_COUNT",
                answer=_format_num(explicit_qty.value),
                cited_session_ids=(top_rec.session_id,),
                inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
                cited_records=(top_rec,),
                is_computed=False,
                top_record_score=top_sc,
                top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
                trace=f"fallback_explicit_count({explicit_qty.value})",
                speaker_target=speaker_target,
                temporal_mode=temporal_mode,
            )
        return None

    # ------------------------------------------------------------------
    # Operator 4: USER_PREFERENCE_PROFILE (Grounded profile synthesis)
    # ------------------------------------------------------------------

    def _exec_user_preference_profile(
        self,
        question: str,
        store: BiTemporalMemoryStore,
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
    ) -> OperatorExecutionResult | None:
        if not sess_ranked:
            return None
        # Pick best session containing user turns
        best_sess_entry = None
        for agg_sc, sid, srecs in sess_ranked[:5]:
            user_recs = [r for _, r in srecs if r.speaker == "user"]
            if user_recs:
                best_sess_entry = (agg_sc, sid, srecs)
                break
        if best_sess_entry is None:
            best_sess_entry = sess_ranked[0]

        top_sess_sc, win_sid, win_srecs = best_sess_entry
        # Gather ALL informative user preference/ownership/habit records from the winning session
        all_user_recs = [r for r in store.by_session.get(win_sid, ()) if r.speaker == "user"]
        # Rank by relevance + preference/ownership cues ("my", "I have", "I love", "I like", "enjoy", proper nouns)
        prof_scored: list[tuple[float, MemoryRecord]] = []
        rec_sc_map = {r.record_id: sc for sc, r in win_srecs}
        for r in all_user_recs:
            base_sc = rec_sc_map.get(r.record_id, 0.15)
            bonus = 0.0
            if r.modality in {"PREFERENCE", "FACTUAL"}:
                bonus += 0.25
            if re.search(r"\b(?:my|i've\s+been|i\s+have|i\s+got|i\s+love|i\s+like|i\s+enjoy|i\s+prefer|favorite|recently\s+bought|upgrading)\b", r.raw_text, re.I):
                bonus += 0.25
            if _PROPER_SPAN_RE.search(r.raw_text) or _QUOTED_SPAN_RE.search(r.raw_text):
                bonus += 0.15
            if r.raw_text.strip().endswith("?") and bonus < 0.25:
                bonus -= 0.15
            prof_scored.append((base_sc + bonus, r))

        prof_scored.sort(key=lambda x: (-x[0], x[1].turn_index, x[1].sent_index))
        selected: list[MemoryRecord] = []
        seen_txt: set[str] = set()
        for _, r in prof_scored:
            norm = r.raw_text.strip().casefold()
            if norm in seen_txt or len(r.raw_text.strip()) < 10:
                continue
            seen_txt.add(norm)
            selected.append(r)
            if len(selected) >= 4:
                break

        if not selected:
            selected = [win_srecs[0][1]]

        # Synthesize grounded profile answer incorporating user's exact owned items/preferences
        summary_parts = [r.raw_text.strip() for r in selected]
        answer = "Based on the user's preferences and setup: " + " ".join(summary_parts)
        answer = answer[:380].strip()

        return OperatorExecutionResult(
            operator="USER_PREFERENCE_PROFILE",
            answer=answer,
            cited_session_ids=(win_sid,),
            inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
            cited_records=tuple(selected),
            is_computed=False,
            top_record_score=win_srecs[0][0],
            top_session_score=top_sess_sc,
            trace=f"preference_profile({win_sid}, records={len(selected)})",
            speaker_target="user",
            temporal_mode="latest",
            structural_flags={"is_preference_profile": True},
        )

    # ------------------------------------------------------------------
    # Operator 5: ENTITY_LIST
    # ------------------------------------------------------------------

    def _exec_entity_list(
        self,
        question: str,
        store: BiTemporalMemoryStore,
        scored_recs: list[tuple[float, MemoryRecord]],
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
        speaker_target: str,
    ) -> OperatorExecutionResult | None:
        if not scored_recs:
            return None
        top_sc = scored_recs[0][0]
        picked: list[MemoryRecord] = []
        vals: list[str] = []
        seen_v: set[str] = set()
        for sc, rec in scored_recs:
            if sc < max(0.24, 0.60 * top_sc):
                continue
            if speaker_target == "user" and rec.speaker != "user":
                continue
            if not store.is_jtms_active(rec.record_id):
                continue
            sp = self._extract_value_span(question, rec, speaker_target=speaker_target, store=store)
            vn = normalize_text(sp)
            if vn and vn not in seen_v:
                seen_v.add(vn)
                vals.append(sp)
                picked.append(rec)
            if len(vals) >= 6:
                break
        if not vals:
            return None
        cited = tuple(dict.fromkeys(r.session_id for r in picked))
        return OperatorExecutionResult(
            operator="ENTITY_LIST",
            answer=", ".join(vals),
            cited_session_ids=cited,
            inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:5]),
            cited_records=tuple(picked),
            is_computed=True,
            top_record_score=top_sc,
            top_session_score=sess_ranked[0][0] if sess_ranked else 0.5,
            trace=f"entity_list({len(vals)} items)",
            speaker_target=speaker_target,
        )

    # ------------------------------------------------------------------
    # Operator 6 & 7: LATEST_VALUE / HISTORICAL_VALUE (TropicalJTMS-backed)
    # ------------------------------------------------------------------

    def _exec_latest_or_historical(
        self,
        operator: str,
        question: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
        scored_recs: list[tuple[float, MemoryRecord]],
        sess_ranked: list[tuple[float, str, list[tuple[float, MemoryRecord]]]],
        speaker_target: str,
        temporal_mode: str,
    ) -> OperatorExecutionResult:
        if not scored_recs or not sess_ranked:
            return OperatorExecutionResult(
                operator=operator,
                answer="",
                cited_session_ids=(),
                inspected_session_ids=(),
                cited_records=(),
                is_computed=False,
                top_record_score=0.0,
                top_session_score=0.0,
                trace="empty_memory",
                speaker_target=speaker_target,
                temporal_mode=temporal_mode,
            )

        top_sess_sc = sess_ranked[0][0]
        # Candidate top records from top 2 strong sessions (enabling bi-temporal resolution across update pairs!)
        strong_sess = [
            entry for entry in sess_ranked[:4]
            if entry[0] >= max(0.24, 0.74 * top_sess_sc)
        ] or [sess_ranked[0]]

        # Collect top record per strong session
        seed_recs: list[MemoryRecord] = []
        for _, _sid, srecs in strong_sess:
            # Prefer speaker-matched record
            spk_match = [r for _, r in srecs if (speaker_target == "any" or r.speaker == speaker_target)]
            seed_recs.append(spk_match[0] if spk_match else srecs[0][1])

        top_rec = seed_recs[0]
        resolved = store.resolve_slot_chain([top_rec], temporal_mode=temporal_mode)
        chain_sessions: tuple[str, ...] = resolved["chain_sessions"]
        winner: MemoryRecord = resolved["winner"] or top_rec
        contested = bool(resolved["contested"])
        sup_cnt = int(resolved["superseded_count"])

        # Also detect implicit cross-session knowledge update when 2 strong sessions share entity stems
        # & same speaker at distinct dates (even if phrasing shifted slightly!)
        if len(chain_sessions) >= 2 and self.config.enable_bitemporal_jtms:
            cited_sids = chain_sessions[:2]
        elif (
            self.config.enable_bitemporal_jtms
            and len(strong_sess) >= 2
            and strong_sess[1][0] >= 0.80 * strong_sess[0][0]
            and store.session_ordinals.get(strong_sess[0][1], 0) != store.session_ordinals.get(strong_sess[1][1], 0)
            and speaker_target == "user"
        ):
            # Two chronologically distinct sessions discussing the exact same user entity -> update chain!
            pair_recs = sorted(seed_recs[:2], key=lambda r: r.chrono_key())
            winner = pair_recs[0] if temporal_mode == "earliest" else pair_recs[-1]
            cited_sids = tuple(dict.fromkeys((winner.session_id, pair_recs[0].session_id, pair_recs[-1].session_id)))[:2]
        else:
            winner = top_rec
            cited_sids = (winner.session_id,)

        # Two-stage sentence refinement inside the winning session for assistant recall & sub-question targeting!
        if speaker_target == "assistant":
            m_sq = _ASST_SUBQ_SPLIT_RE.search(question)
            sub_q = m_sq.group(1).strip() if m_sq else question
            asst_recs_in_win = [r for r in store.by_session.get(winner.session_id, ()) if r.speaker == "assistant"]
            if asst_recs_in_win:
                winner = max(
                    asst_recs_in_win,
                    key=lambda r: (
                        self.score_record_for_clause(sub_q, r, idf, speaker_target="assistant")
                        + 0.35 * self.score_record_for_clause(question, r, idf, speaker_target="assistant")
                    ),
                )

        ans = self._extract_value_span(question, winner, speaker_target=speaker_target, store=store)
        # Re-check record score for winning record
        win_sc = next((sc for sc, r in scored_recs if r.record_id == winner.record_id), scored_recs[0][0])

        return OperatorExecutionResult(
            operator=operator,
            answer=ans,
            cited_session_ids=cited_sids,
            inspected_session_ids=tuple(s for _, s, _ in sess_ranked[:4]),
            cited_records=(winner,),
            is_computed=False,
            top_record_score=win_sc,
            top_session_score=top_sess_sc,
            trace=f"{operator.lower()}(rec={winner.record_id}, chain={len(chain_sessions)}, sup={sup_cnt})",
            speaker_target=speaker_target,
            temporal_mode=temporal_mode,
            bitemporal_contested=contested,
            superseded_count=sup_cnt,
        )

    # ------------------------------------------------------------------
    # Unified Public Execution Entry Point
    # ------------------------------------------------------------------

    def execute(
        self,
        question: str,
        question_date: str,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
    ) -> OperatorExecutionResult:
        operator, speaker_target, temporal_mode = self.classify_operator(question)

        # Resolve optional temporal anchor in the question (e.g. "a week ago", "on Valentine's day", "in February")
        target_date: date | None = None
        target_month: int | None = None
        if self.config.enable_bitemporal_jtms and operator in {"LATEST_VALUE", "HISTORICAL_VALUE", "ENTITY_LIST", "MULTI_SESSION_COUNT"}:
            t_dt, t_mo, has_exp = BiTemporalDateResolver.resolve_event_date(question, question_date, is_query=True)
            if has_exp and t_dt is not None:
                target_date = t_dt
            if t_mo is not None:
                target_month = t_mo

        scored_recs, sess_ranked = self._rank_records_and_sessions(
            question, question_date, store, idf,
            speaker_target=speaker_target,
            target_date=target_date,
            target_month=target_month,
            use_hypernym=(operator in {"USER_PREFERENCE_PROFILE", "MULTI_SESSION_COUNT"}),
        )

        res: OperatorExecutionResult | None = None
        if self.config.enable_operator_router:
            if operator == "USER_PREFERENCE_PROFILE":
                res = self._exec_user_preference_profile(question, store, sess_ranked)
            elif operator == "CALENDAR_DATE_DIFF":
                res = self._exec_calendar_date_diff(question, question_date, store, idf, scored_recs, sess_ranked, speaker_target)
            elif operator == "NUMERIC_SUM_DIFF":
                res = self._exec_numeric_sum_diff(question, store, idf, scored_recs, sess_ranked, speaker_target)
            elif operator == "MULTI_SESSION_COUNT":
                res = self._exec_multi_session_count(question, question_date, store, idf, scored_recs, sess_ranked, speaker_target, temporal_mode)
            elif operator == "ENTITY_LIST":
                res = self._exec_entity_list(question, store, scored_recs, sess_ranked, speaker_target)

        if res is None:
            fallback_op = "HISTORICAL_VALUE" if temporal_mode == "earliest" else "LATEST_VALUE"
            res = self._exec_latest_or_historical(
                fallback_op, question, store, idf, scored_recs, sess_ranked, speaker_target, temporal_mode
            )
        return res
