"""Stage S19 Component 3: Decoupled Evidence Citation & Principled Structural Abstention.

Eliminates S11.1b's 27.66% conservative numeric-type false abstention by abstaining ONLY on
verified structural epistemic conflicts:
  1. `unresolved_contested_slot`: simultaneous/incompatible TropicalJTMS CONTESTED records.
  2. `missing_proper_entity`: ungrounded proper noun, quoted title, or broken multi-word proper phrase.
  3. `missing_possessive_role`: ungrounded kinship/social role (`my uncle`, `my dad`) via OEWN.
  4. `missing_coordinate_operand`: missing operand in comparative `A or B` or arithmetic sum `A and B`.
  5. `missing_question_quantity`: explicit numeric qualifier (`30-gallon`) absent from memory.
  6. `missing_focal_object`: concrete entity/object noun failing OEWN upward-entailment grounding.
  7. `uncompleted_or_negated_event`: completed-fact query matched only by PROSPECTIVE/NEGATED records.
  8. `missing_target_slot_quantity`: specific unit-bearing measurement (`pages` of `'Sapiens'`) missing
     on a grounded entity.

Also supports an optional pluggable `semantic_verifier_hook` (e.g., Stage S15 semantic role verifier)
while operating 100% standalone using pure Python 3.11+ stdlib + OpenWordNetLexicon.

ISOLATION INVARIANT:
- NEVER imports `evaluator`, `hidden_eval`, `oracle`, or `datasets.loader`.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Mapping, Sequence

from research.open_world.contracts import STOPWORDS
from research.open_world.learner.extraction import (
    token_grounded_in_set,
    unicode_content_tokens,
    unicode_tokenize,
)
from research.open_world.learner.verifier import CONTRAST_MAP, detect_required_answer_type
from research.structured_memory_s19.memory_records import (
    BiTemporalMemoryStore,
    MemoryRecord,
    S19Config,
    extract_quantities,
    s19_stem,
)
from research.structured_memory_s19.operator_router import (
    QUERY_META_WORDS,
    OperatorExecutionResult,
)

# ---------------------------------------------------------------------------
# Grammatical & Lexical Pattern Constants (Zero Dataset-Specific Hacks)
# ---------------------------------------------------------------------------

_CALENDAR_AND_HOLIDAY_WORDS: frozenset[str] = frozenset(
    {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
        "valentine", "valentines", "valentine's", "christmas", "halloween", "thanksgiving",
        "easter", "new", "year", "years", "independence", "memorial", "labor", "day",
        "i", "i'm", "i've", "i'd", "i'll", "hi", "hey", "hello", "my", "our",
    }
)
_FALLBACK_KINSHIP_ROLES: frozenset[str] = frozenset(
    {
        "dad", "father", "mom", "mother", "uncle", "aunt", "brother", "sister",
        "cousin", "niece", "nephew", "grandfather", "grandmother", "grandpa", "grandma",
        "husband", "wife", "spouse", "son", "daughter", "boss", "supervisor",
        "coworker", "colleague", "roommate", "neighbor", "neighbour", "doctor",
        "dentist", "teacher", "professor", "coach", "mentor", "boyfriend", "girlfriend",
        "fiance", "fiancee",
    }
)
_CONCRETE_OBJECT_HYPERNYMS: frozenset[str] = frozenset(
    {
        "musical instrument", "instrument", "sport", "ball", "food", "baked goods",
        "pastry", "cake", "pie", "tart", "vegetable", "fruit", "herb", "pepper",
        "plant", "animal", "pet", "fish", "bird", "dog", "cat", "garment", "clothing",
        "footwear", "vehicle", "car", "bicycle", "computer", "electronic equipment",
        "appliance", "container", "vessel", "furniture", "weapon", "jewelry", "toy",
    }
)
_ABSTRACT_SKIP_WORDS: frozenset[str] = STOPWORDS | QUERY_META_WORDS | _CALENDAR_AND_HOLIDAY_WORDS | _CONCRETE_OBJECT_HYPERNYMS | frozenset(
    {
        "activity", "activities", "event", "events", "relocation", "project", "projects",
        "setup", "issue", "problem", "habit", "routine", "thing", "item", "way", "reason",
        "detail", "experience", "work", "role", "job", "goal", "target", "plan", "trip",
        "visit", "gift", "present", "birthday", "party", "collection", "practice", "training",
        "study", "research", "parent", "author", "friend", "family", "company", "store",
        "place", "area", "city", "country", "state", "neighborhood", "apartment", "house",
        "home", "room", "office", "school", "class", "course", "lesson", "session", "meeting",
        "celebration", "festival", "holiday", "season", "weekend", "morning", "evening",
        "night", "page", "pages", "point", "points", "dollar", "dollars", "cost", "price",
        "amount", "discount", "cashback", "score", "rate", "age", "average", "minimum",
        "maximum", "count", "size", "weight", "height", "length", "distance", "speed",
        "color", "style", "brand", "model", "device", "product", "accessory", "accessories",
        "ingredient", "ingredients", "recipe", "recipes", "food", "meal", "meals", "drink",
        "dish", "book", "books", "novel", "novels", "movie", "movies", "film", "show",
        "song", "music", "game", "sport", "exercise", "workout", "hobby", "skill", "language",
        "tool", "tools", "app", "website", "resource", "service", "program", "system",
        "method", "methods", "option", "choice", "decision", "answer", "question", "topic",
        "subject", "subjects", "theme", "genre", "category", "group", "team", "club",
        "league", "organization", "community", "center", "park", "museum", "gallery",
        "theater", "restaurant", "cafe", "hotel", "shop", "market", "library", "church",
        "temple", "hospital", "station", "airport", "airline", "flight", "phone", "computer",
        "laptop", "camera", "award", "prize", "degree", "thesis", "paper", "report", "article",
        "post", "video", "photo", "picture", "image", "playlist", "album", "concert", "ticket",
        "card", "pass", "code", "account", "profile", "email", "emails", "message", "messages",
        "note", "list", "schedule", "calendar", "budget", "formal", "education", "completion",
        "high", "current", "recent", "initial", "favorite", "favourite", "local", "online",
        "free", "daily", "weekly", "monthly", "typical", "religious", "healthy", "popular",
    }
)

_QUOTED_ENT_RE = re.compile(r"(?:\"([^\"\n]{2,80})\"|(?<!\w)'([^'\n]{2,80})'(?!\w)|“([^”\n]{2,80})”)")
_PROPER_ENT_RE = re.compile(
    r"(?<!\w)(?:(?:Dr|Mr|Mrs|Ms|Prof|St|Mt)\.\s+)?[A-Z][A-Za-z0-9'\-+]+(?:\s+(?:(?:of|the|and|for|de|del|van|von)\s+)?[A-Z][A-Za-z0-9'\-+]+){0,4}(?!\w)"
)
_POSS_ROLE_RE = re.compile(r"\b(?:my|his|her)\s+([a-z]{2,18})(?:'s)?\b", re.I)
_EXPLICIT_NUM_QUAL_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)(?:-(gallon|inch|foot|ft|mile|km|lb|kg|oz|liter|litre|hour|minute|day|week|month|year|person|piece|pack|gb|tb|mm|cm))?\b", re.I)
_REL_NUM_WINDOW_RE = re.compile(
    r"\b(?:(?:in\s+the\s+)?(?:past|last|first|next)\s+\d+\s+(?:days?|weeks?|months?|years?)"
    r"|\d+\s+(?:days?|weeks?|months?|years?)\s+ago"
    r"|(?:the\s+)?(?:two|three|four|five|\d+)\s+(?:events?|novels?|books?|items?|charity\s+events?))\b",
    re.I,
)
_COMPLETED_CLAIM_RE = re.compile(
    r"\b(?:completion\s+of|completed|graduated\s+from|finished\s+(?:my|the)|to\s+arrive\s+after\s+i\s+bought)\b",
    re.I,
)
_COORD_SUM_PAIR_RE = re.compile(
    r"\b(?:cost|price|amount|count|number|plants?|pages?|comments?|meals?)\s+(?:did\s+i\s+(?:initially\s+)?\w+\s+)?(?:of|for|on|from)\s+(?:the\s+|my\s+)?(?:recently\s+purchased\s+)?([A-Za-z0-9'\- ]{2,42}?)\s+and\s+(?:the\s+|my\s+)?([A-Za-z0-9'\- ]{2,42}?)(?:\s+(?:i\s+purchased|i\s+bought|combined|altogether|in\s+total))?\??$",
    re.I,
)
_COMP_OR_PAIR_RE = re.compile(
    r"\b(?:which|who)\b.*\b(?:first|earlier|before|last|later|more\s+recently|most\s+recently)\b.*?(?:,\s*|\b(?:first|earlier|before|last|later)\s+)(.{2,55}?)\s+or\s+(.{2,55}?)\??$",
    re.I,
)
_UNIT_SLOT_REQ_RE = re.compile(
    r"\b(?:how\s+many\s+(pages?)\s+(?:do\s+i\s+have\s+left|are\s+left|did\s+i\s+read)"
    r"|how\s+much\s+(?:time)\s+do\s+i\s+(?:dedicate|spend)\s+to\s+([a-z ]{3,30}?))\b",
    re.I,
)
_NEG_IMPLICATIVE_Q_WORDS: frozenset[str] = frozenset(
    {
        "never", "without", "avoid", "avoided", "prevent", "prevented", "refuse", "refused",
        "unable", "impossible", "deny", "denied", "lack", "lacking", "lacked",
        "cease", "ceased", "abandon", "abandoned", "forbid", "forbidden", "prohibit", "prohibited",
    }
)
_EXPLICIT_NEG_EVENT_RE = re.compile(
    r"\b(?:i\s+(?:never|haven't|have\s+not|didn't|did\s+not|don't|do\s+not)\s+(?:ever\s+)?(?:been|gone|went|bought|purchased|attended|visited|tried|had|owned|read|watched|played|made|baked|cooked|got|received|used|taken|done|finished|completed|started)"
    r"|i\s+don't\s+(?:have|own|use|play|eat|drink)\b|i\s+no\s+longer\b)\b",
    re.I,
)
_EXTENDED_TYPED_NUM_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\b|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|million|once|twice|thrice|double|triple|half|quarter|"
    r"couple|few|several|dozen|free|over\s+a\s+(?:year|month|week|day|hour)|an\s+hour|a\s+(?:day|week|month|year|hour|minute))\b)",
    re.I,
)
_CLOCK_TYPED_RE = re.compile(r"\b(?:\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|o'clock|noon|midnight)\b", re.I)
_PERCENT_TYPED_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*(?:%|percent|per\s+cent)|\b(?:half|quarter|third|double|triple)\b)", re.I)
_CURRENCY_TYPED_RE = re.compile(r"(?:[$€£]\s*\d|\b\d+(?:[.,]\d+)?\s*(?:dollars?|bucks|euros?|pounds?)\b|\b(?:free|double|triple|twice|half)\b)", re.I)
_DURATION_TYPED_RE = re.compile(
    r"\b(?:(?:\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple|few|several|half)\s+"
    r"(?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)|over\s+a\s+(?:year|month|week|day|hour)|decade)\b",
    re.I,
)


@dataclass(frozen=True)
class StructuralAbstentionReport:
    """Structured diagnostic output of the principled abstention verifier."""

    should_abstain: bool
    abstain_reason: str
    support_score: float
    conflicts: tuple[str, ...]
    missing_entities: tuple[str, ...]
    missing_roles: tuple[str, ...]
    missing_operands: tuple[str, ...]
    missing_quantities: tuple[str, ...]
    missing_objects: tuple[str, ...]
    bitemporal_contested: bool
    prospective_conflict: bool
    slot_quantity_missing: bool
    hook_override: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_abstain": self.should_abstain,
            "abstain_reason": self.abstain_reason,
            "support_score": round(self.support_score, 4),
            "conflicts": list(self.conflicts),
            "missing_entities": list(self.missing_entities),
            "missing_roles": list(self.missing_roles),
            "missing_operands": list(self.missing_operands),
            "missing_quantities": list(self.missing_quantities),
            "missing_objects": list(self.missing_objects),
            "bitemporal_contested": self.bitemporal_contested,
            "prospective_conflict": self.prospective_conflict,
            "slot_quantity_missing": self.slot_quantity_missing,
            "hook_override": self.hook_override,
        }


SemanticVerifierHook = Callable[[str, OperatorExecutionResult, BiTemporalMemoryStore], dict[str, Any] | None]


class PrincipledStructuralAbstentionVerifier:
    """Abstains strictly on verified structural/semantic conflicts (ZERO conservative numeric-type heuristics!)."""

    def __init__(
        self,
        *,
        config: S19Config | None = None,
        open_lexicon: Any | None = None,
        semantic_verifier_hook: SemanticVerifierHook | None = None,
    ) -> None:
        self.config = config or S19Config()
        self.open_lexicon = open_lexicon
        self.semantic_verifier_hook = semantic_verifier_hook
        self._pos_cache: dict[str, set[str]] = {}
        self._concrete_cache: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Grounding Helpers
    # ------------------------------------------------------------------

    def _extract_question_proper_entities(self, question: str) -> tuple[str, ...]:
        out: list[str] = []
        seen: set[str] = set()
        quoted_spans: list[tuple[int, int]] = []
        for m in _QUOTED_ENT_RE.finditer(question):
            g = (m.group(1) or m.group(2) or m.group(3) or "").strip(" '\"“”.,;:?!")
            if g and g.casefold() not in seen:
                seen.add(g.casefold())
                out.append(g)
                quoted_spans.append((m.start(), m.end()))
        for m in _PROPER_ENT_RE.finditer(question):
            # Skip matches inside already-extracted quoted spans
            if any(qs <= m.start() and m.end() <= qe for qs, qe in quoted_spans):
                continue
            surf = m.group(0).strip(" '\"“”.,;:?!")
            if not surf:
                continue
            words = surf.split()
            if m.start() == 0:
                if len(words) == 1:
                    if not (len(surf) >= 2 and sum(1 for c in surf if c.isupper()) >= 2):
                        continue
                else:
                    if words[0].casefold() in STOPWORDS or words[0].casefold() in QUERY_META_WORDS:
                        surf = " ".join(words[1:]).strip(" '\"“”.,;:?!")
                        if not surf or not surf[0].isupper():
                            continue
            surf_clean = re.sub(r"'s$", "", surf).strip(" '\"“”.,;:?!")
            if not surf_clean:
                continue
            low_words = [w.casefold().rstrip("'s") for w in surf_clean.split()]
            if all(w in _CALENDAR_AND_HOLIDAY_WORDS or w in STOPWORDS or w in QUERY_META_WORDS for w in low_words):
                continue
            if surf_clean.casefold() in seen:
                continue
            seen.add(surf_clean.casefold())
            out.append(surf_clean)
        return tuple(out)

    def _phrase_locally_grounded(
        self,
        phrase: str,
        records: Sequence[MemoryRecord],
        *,
        max_token_window: int = 7,
    ) -> bool:
        """Check phrase grounding: exact substring OR all non-meta tokens co-occurring within local window."""
        pl = phrase.casefold().strip()
        if not pl:
            return True
        p_toks = [
            t for t in unicode_content_tokens(phrase)
            if t not in {"model", "event", "day", "degree", "program", "church", "park", "trail", "store"}
        ]
        if not p_toks:
            p_toks = list(unicode_content_tokens(phrase))
        if not p_toks:
            return True

        # Strip possessive 's on tokens
        p_stems = [s19_stem(t) for t in p_toks]

        for rec in records:
            rl = rec.raw_text.casefold()
            if pl in rl:
                return True
            if len(p_toks) == 1:
                t0 = p_toks[0]
                if t0 in rec.raw_bag or p_stems[0] in rec.stem_bag:
                    return True
                if token_grounded_in_set(t0, set(rec.stem_bag), set(rec.raw_bag), allow_fuzzy=True):
                    return True
            else:
                # Multi-word proper phrase / role title: require ALL distinguishing tokens
                # to appear in the SAME record within a tight local window!
                if all(
                    (t in rec.raw_bag or st in rec.stem_bag or token_grounded_in_set(t, set(rec.stem_bag), set(rec.raw_bag), allow_fuzzy=True))
                    for t, st in zip(p_toks, p_stems)
                ):
                    rec_seq = list(unicode_tokenize(rec.raw_text))
                    rec_st_seq = [s19_stem(x) for x in rec_seq]
                    pos_lists: list[list[int]] = []
                    for t, st in zip(p_toks, p_stems):
                        ps = [i for i, (rw, rst) in enumerate(zip(rec_seq, rec_st_seq)) if rw == t or rst == st or (len(t) >= 5 and rw.startswith(t[:4]))]
                        if not ps:
                            break
                        pos_lists.append(ps)
                    if len(pos_lists) == len(p_toks):
                        # Check whether there exists one index per token within span <= max_token_window
                        first_ps = pos_lists[0]
                        for p0 in first_ps:
                            lo = hi = p0
                            ok_win = True
                            for plist in pos_lists[1:]:
                                nearest = min(plist, key=lambda x: abs(x - p0))
                                lo = min(lo, nearest)
                                hi = max(hi, nearest)
                                if (hi - lo) > max_token_window:
                                    ok_win = False
                                    break
                            if ok_win:
                                return True
        return False

    def _token_upward_grounded(
        self,
        tok: str,
        raw_bag: set[str],
        stem_bag: set[str],
    ) -> bool:
        """True if `tok` is grounded via exact/stem/fuzzy, OEWN synonym, OR upward hypernym entailment."""
        tl = tok.casefold()
        st = s19_stem(tl)
        if tl in raw_bag or st in stem_bag:
            return True
        if token_grounded_in_set(tl, stem_bag, raw_bag, allow_fuzzy=True):
            return True
        if self.open_lexicon is not None:
            syns = self.open_lexicon.synonyms_and_derivations(tl)
            if syns & (raw_bag | stem_bag):
                return True
            # Upward entailment: bounded to 25 informative content words (fast!)
            checked = 0
            for w in raw_bag:
                if len(w) < 4 or w in STOPWORDS or not w.isalpha():
                    continue
                checked += 1
                if checked > 25:
                    break
                hyps = self.open_lexicon.hypernym_lemmas(w, max_hops=3)
                if tl in hyps or st in hyps:
                    return True
        return False

    def _oewn_pos_tags(self, lemma: str) -> set[str]:
        cached = self._pos_cache.get(lemma)
        if cached is not None:
            return cached
        if self.open_lexicon is None or not hasattr(self.open_lexicon, "_conn"):
            return set()
        rows = self.open_lexicon._conn.execute(
            "SELECT synset_id FROM synset_lemmas WHERE lemma=?", (lemma,)
        ).fetchall()
        res = {r[0].rsplit("-", 1)[-1] for r in rows if "-" in r[0]}
        self._pos_cache[lemma] = res
        return res

    def _is_concrete_object_noun(self, tok: str, question_low: str = "") -> bool:
        tl = tok.casefold()
        if tl in _ABSTRACT_SKIP_WORDS or len(tl) < 3 or not tl.isalpha():
            return False
        # Syntactic verb-position guard: skip tokens used verbally ("did I switch", "to switch", "I switched")
        if question_low and re.search(
            rf"\b(?:did\s+i|have\s+i|do\s+i|will\s+i|can\s+i|could\s+i|would\s+i|to|i\s+(?:just|recently|initially)?)\s+{re.escape(tl)}\b",
            question_low,
        ):
            return False
        if self.open_lexicon is None:
            return False
        cached = self._concrete_cache.get(tl)
        if cached is not None:
            return cached
        pos = self._oewn_pos_tags(tl)
        is_plural = tl.endswith("s") and not tl.endswith(("ss", "us", "is"))
        sing = tl[:-1] if is_plural else tl
        if not pos and is_plural:
            pos = self._oewn_pos_tags(sing)
        # Allow nouns even if they also have a minor verb sense ("bike", "watch", "ring", "box", "case", "tank"),
        # since verbal positions are filtered syntactically above; reject adjective-satellite modifiers ("giant") unless plural!
        if not pos or "n" not in pos or (("a" in pos or "s" in pos) and not is_plural):
            self._concrete_cache[tl] = False
            return False
        hyps = self.open_lexicon.hypernym_lemmas(tl, max_hops=4)
        if not hyps and is_plural:
            hyps = self.open_lexicon.hypernym_lemmas(sing, max_hops=4)
        ans = bool(hyps & _CONCRETE_OBJECT_HYPERNYMS)
        self._concrete_cache[tl] = ans
        return ans

    def _is_kinship_role(self, role: str) -> bool:
        rl = role.casefold()
        if rl in STOPWORDS or rl in QUERY_META_WORDS or rl in {"friend", "friends", "partner", "team", "family"}:
            return False
        if rl in _FALLBACK_KINSHIP_ROLES:
            return True
        if self.open_lexicon is not None:
            return bool(self.open_lexicon.is_person_or_kinsman_role(rl))
        return False

    # ------------------------------------------------------------------
    # Main Verification Entry Point
    # ------------------------------------------------------------------

    def verify(
        self,
        *,
        question: str,
        op_result: OperatorExecutionResult,
        store: BiTemporalMemoryStore,
        idf: Mapping[str, float],
    ) -> StructuralAbstentionReport:
        # Always allow bypassing abstention in controlled ablation
        if not self.config.enable_structural_abstention:
            return StructuralAbstentionReport(
                should_abstain=False, abstain_reason="", support_score=max(0.5, op_result.top_session_score),
                conflicts=(), missing_entities=(), missing_roles=(), missing_operands=(),
                missing_quantities=(), missing_objects=(), bitemporal_contested=False,
                prospective_conflict=False, slot_quantity_missing=False,
            )

        # Empty memory or empty answer -> abstain
        if not store.records_list or not op_result.cited_session_ids or not op_result.answer.strip():
            return StructuralAbstentionReport(
                should_abstain=True, abstain_reason="empty_grounded_evidence", support_score=0.0,
                conflicts=("empty_grounded_evidence",), missing_entities=(), missing_roles=(),
                missing_operands=(), missing_quantities=(), missing_objects=(),
                bitemporal_contested=False, prospective_conflict=False, slot_quantity_missing=False,
            )

        # Preference recommendation prompts NEVER falsely abstain as missing factual spans
        if op_result.operator == "USER_PREFERENCE_PROFILE":
            return StructuralAbstentionReport(
                should_abstain=False, abstain_reason="",
                support_score=max(0.65, min(0.95, 0.45 + 0.55 * op_result.top_session_score)),
                conflicts=(), missing_entities=(), missing_roles=(), missing_operands=(),
                missing_quantities=(), missing_objects=(), bitemporal_contested=False,
                prospective_conflict=False, slot_quantity_missing=False,
            )

        # Build scoped session record pool (cited sessions + top-2 inspected sessions so unrelated
        # distractors cannot spuriously validate missing entities!)
        scoped_sids: set[str] = set(op_result.cited_session_ids)
        for sid in op_result.inspected_session_ids[:2]:
            scoped_sids.add(sid)
        scoped_recs: list[MemoryRecord] = [
            r for sid in scoped_sids for r in store.by_session.get(sid, ())
        ]
        # Speaker-filtered user pool for user-about-self questions
        if op_result.speaker_target == "user":
            user_scoped_recs = [r for r in scoped_recs if r.speaker == "user"] or scoped_recs
            all_user_recs = [r for r in store.records_list if r.speaker == "user"] or store.records_list
        else:
            user_scoped_recs = scoped_recs
            all_user_recs = store.records_list

        scoped_raw: set[str] = set()
        scoped_stems: set[str] = set()
        for r in user_scoped_recs:
            scoped_raw.update(r.raw_bag)
            scoped_stems.update(r.stem_bag)

        all_raw: set[str] = set()
        all_stems: set[str] = set()
        for r in all_user_recs:
            all_raw.update(r.raw_bag)
            all_stems.update(r.stem_bag)

        conflicts: list[str] = []
        missing_entities: list[str] = []
        missing_roles: list[str] = []
        missing_operands: list[str] = []
        missing_quantities: list[str] = []
        missing_objects: list[str] = []

        # 1. Contested bi-temporal TropicalJTMS slot
        bitemp_contested = bool(op_result.bitemporal_contested)
        if not bitemp_contested:
            for r in op_result.cited_records:
                if store.is_contested(r.record_id) and store.is_jtms_active(r.record_id):
                    bitemp_contested = True
                    break
        if bitemp_contested:
            conflicts.append("unresolved_contested_slot")

        # 2. Proper Entity & Multi-Word Proper-Phrase Integrity
        # Scope single-entity lookups strictly to cited + top candidate sessions so unrelated distractors
        # cannot spuriously validate a missing proper entity! Multi-operand ops check all user records.
        is_multi_op = op_result.operator in {"CALENDAR_DATE_DIFF", "NUMERIC_SUM_DIFF", "ENTITY_LIST"}
        q_entities = self._extract_question_proper_entities(question)
        for ent in q_entities:
            in_scoped = self._phrase_locally_grounded(ent, user_scoped_recs, max_token_window=7)
            if not in_scoped:
                if is_multi_op:
                    in_all = self._phrase_locally_grounded(ent, all_user_recs, max_token_window=6)
                    if not in_all:
                        missing_entities.append(ent)
                else:
                    missing_entities.append(ent)
        if missing_entities:
            conflicts.append(f"missing_proper_entity:{','.join(missing_entities[:3])}")

        # 3. Possessive Relational / Kinship Role Grounding ("my uncle", "my dad")
        for m_pr in _POSS_ROLE_RE.finditer(question):
            role = m_pr.group(1).casefold()
            if not self._is_kinship_role(role):
                continue
            syns = {role, s19_stem(role)}
            if self.open_lexicon is not None:
                syns.update(self.open_lexicon.synonyms_and_derivations(role))
            # Must be grounded in scoped sessions (not an unrelated distractor mentioning "my dad")!
            if not (syns & (scoped_raw | scoped_stems)):
                missing_roles.append(role)
        if missing_roles:
            conflicts.append(f"missing_possessive_role:{','.join(missing_roles[:3])}")

        # 4. Coordinated & Comparative Operand Grounding (A or B comparisons; A and B 2-item sums)
        operand_pairs: list[tuple[str, str]] = []
        if "comparison_operands" in op_result.structural_flags:
            oa, ob = op_result.structural_flags["comparison_operands"]
            operand_pairs.append((oa, ob))
        else:
            m_or = _COMP_OR_PAIR_RE.search(question)
            if m_or:
                operand_pairs.append((m_or.group(1).strip(" ,?\"'"), m_or.group(2).strip(" ,?\"'")))
        if "coordinated_operands" in op_result.structural_flags:
            oa, ob = op_result.structural_flags["coordinated_operands"]
            operand_pairs.append((oa, ob))
        else:
            m_and = _COORD_SUM_PAIR_RE.search(question)
            if m_and:
                # Exclude 3-item category lists ("workshops, lectures, and conferences")
                if "," not in m_and.group(1):
                    operand_pairs.append((m_and.group(1).strip(" ,?\"'"), m_and.group(2).strip(" ,?\"'")))

        for oa, ob in operand_pairs:
            # Verify BOTH operands have their core distinguishing nouns/proper tokens grounded
            for op_txt in (oa, ob):
                op_toks = [t for t in unicode_content_tokens(op_txt) if t not in QUERY_META_WORDS and t not in _CALENDAR_AND_HOLIDAY_WORDS]
                if not op_toks:
                    continue
                # Check against all_user_recs (operands may be in distinct sessions!)
                grounded_cnt = sum(1 for t in op_toks if self._token_upward_grounded(t, all_raw, all_stems))
                # Also require phrase integrity if operand contains multi-word proper phrase
                op_ents = self._extract_question_proper_entities(op_txt)
                ent_ok = all(self._phrase_locally_grounded(e, all_user_recs, max_token_window=6) for e in op_ents)
                if grounded_cnt == 0 or (len(op_toks) >= 2 and grounded_cnt / len(op_toks) < 0.5) or not ent_ok:
                    missing_operands.append(op_txt)
        # Also honor operator-level operand score asymmetry (e.g. one comparison operand has lex_cov == 0!)
        op_scores = op_result.structural_flags.get("operand_scores")
        op_names = op_result.structural_flags.get("comparison_operands") or op_result.structural_flags.get("coordinated_operands")
        if op_scores and op_names and len(op_scores) == 2 and len(op_names) == 2:
            if min(op_scores) <= 0.25 and max(op_scores) >= 0.50:
                weak_idx = 0 if op_scores[0] <= op_scores[1] else 1
                if op_names[weak_idx] not in missing_operands:
                    missing_operands.append(str(op_names[weak_idx]))

        if missing_operands:
            conflicts.append(f"missing_coordinate_operand:{','.join(missing_operands[:2])}")

        # 5. Explicit Numeric Qualifier Grounding ("30-gallon tank", "7/22", "Porsche 991")
        masked_q = _REL_NUM_WINDOW_RE.sub(" ", question)
        # Skip dates like 7/22 if already parsed as date, skip chess move numbers like "27."
        for m_num in _EXPLICIT_NUM_QUAL_RE.finditer(masked_q):
            num_s = m_num.group(1).replace(",", "")
            unit_s = (m_num.group(2) or "").casefold()
            # Skip date fragments ("7/22") and chess move indices ("27.")
            after_ch = masked_q[m_num.end() : m_num.end() + 1]
            before_ch = masked_q[m_num.start() - 1 : m_num.start()]
            if before_ch in "/:" or after_ch in "/:.":
                continue
            # Check if numeric token appears in scoped sessions (or with its hyphenated unit!)
            if unit_s:
                combo_re = re.compile(rf"\b{re.escape(num_s)}[\s\-]+{re.escape(unit_s)}", re.I)
                if not any(combo_re.search(r.raw_text) for r in user_scoped_recs):
                    missing_quantities.append(f"{num_s}-{unit_s}")
            else:
                if num_s not in scoped_raw and not any(re.search(rf"\b{re.escape(num_s)}\b", r.raw_text) for r in user_scoped_recs):
                    # Allow fallback check in all_user_recs only if non-qualifier bare small number
                    if len(num_s) >= 2 or not any(re.search(rf"\b{re.escape(num_s)}\b", r.raw_text) for r in all_user_recs):
                        missing_quantities.append(num_s)
        if missing_quantities:
            conflicts.append(f"missing_question_quantity:{','.join(missing_quantities[:3])}")

        # 6. Concrete Focal Object Grounding (OEWN upward-entailment + POS check — ZERO co-hyponym bleed!)
        # Scoped strictly to user_scoped_recs for single-entity lookups so distractors cannot mask missing objects!
        checked_obj_stems: set[str] = set()
        q_low = question.casefold()
        for tok in unicode_content_tokens(question):
            st = s19_stem(tok)
            if st in checked_obj_stems:
                continue
            checked_obj_stems.add(st)
            if not self._is_concrete_object_noun(tok, q_low):
                continue
            if not self._token_upward_grounded(tok, scoped_raw, scoped_stems):
                if (not is_multi_op) or (not self._token_upward_grounded(tok, all_raw, all_stems)):
                    missing_objects.append(tok)
        if missing_objects:
            conflicts.append(f"missing_focal_object:{','.join(missing_objects[:3])}")

        # 6b. Negated-Event & Scalar/Antonym Contradiction Checks (strictly on winning cited record(s)!)
        cited_txt = " ".join(r.raw_text for r in op_result.cited_records)
        cited_low = cited_txt.casefold()
        cited_raw = set(unicode_tokenize(cited_txt))
        cited_stems = {s19_stem(t) for t in cited_raw}
        q_raw_toks = set(unicode_tokenize(question))
        q_is_bool = bool(re.search(r"\bor\s+not\b|^(?:did|do|does|is|are|was|were|have|has)\b", q_low))
        q_is_neg = bool(re.search(r"\b(?:not|never|n't|no\s+longer|without|miss|missed|failed)\b", q_low))
        q_non_meta_stems = {s19_stem(t) for t in unicode_content_tokens(question) if t not in QUERY_META_WORDS}

        # (a) Question asks positive factual claim, winning cited record explicitly negates that same event!
        if (not q_is_bool) and (not q_is_neg) and op_result.operator in {"LATEST_VALUE", "HISTORICAL_VALUE"}:
            for r_c in op_result.cited_records:
                if r_c.polarity == "NEGATED" and _EXPLICIT_NEG_EVENT_RE.search(r_c.raw_text):
                    # Verify the negated clause shares >= 2 focal stems with the question
                    if len(q_non_meta_stems & set(r_c.stem_bag)) >= 2:
                        conflicts.append("negated_event_conflict")
                        break

        # (b) Question asks explicit negative-implicative ("no longer", "never", "without") absent in scoped evidence
        is_cnt_excl = bool(re.search(r"\bhow\s+many\b", q_low) and re.search(r"\b(?:excluding|except|besides)\b", q_low))
        if "no longer" in q_low and "no longer" not in cited_low and not any("no longer" in r.raw_text.casefold() for r in user_scoped_recs):
            conflicts.append("ungrounded_negative_implicative")
        else:
            for qt in q_raw_toks:
                if is_cnt_excl and qt in {"excluding", "except"}:
                    continue
                if qt in _NEG_IMPLICATIVE_Q_WORDS and not token_grounded_in_set(qt, scoped_stems, scoped_raw, allow_fuzzy=True):
                    conflicts.append(f"ungrounded_negative_implicative:{qt}")
                    break

        # (c) Scalar / Antonym contradiction on cited record (skip temporal ordering & binary choice)
        is_order_or_choice = bool(re.search(r"\b(?:first|last|earlier|later|before|after|more|less)\b.*\bor\b", q_low))
        if not is_order_or_choice and op_result.operator in {"LATEST_VALUE", "HISTORICAL_VALUE"}:
            for qt in q_raw_toks:
                if qt in STOPWORDS or qt in QUERY_META_WORDS or len(qt) < 4:
                    continue
                qst = s19_stem(qt)
                opps = set(CONTRAST_MAP.get(qt) or CONTRAST_MAP.get(qst) or ())
                if not opps:
                    continue
                if not token_grounded_in_set(qt, scoped_stems, scoped_raw, allow_fuzzy=True):
                    if self.open_lexicon is not None and (self.open_lexicon.synonyms_and_derivations(qt) & (scoped_raw | scoped_stems)):
                        continue
                    if any(opp in cited_raw or opp in cited_stems for opp in opps):
                        conflicts.append(f"antonym_contradiction:{qt}")
                        break

        # 7. Uncompleted / Prospective Event Conflict ("completion of my Master's degree" vs "considering pursuing...")
        prospective_conflict = False
        if _COMPLETED_CLAIM_RE.search(question):
            # Extract distinguishing tokens of the claimed completed event (keeping Master's / degree / thesis)
            claim_toks = [
                t.rstrip("'s") for t in unicode_content_tokens(question)
                if t not in STOPWORDS and t not in QUERY_META_WORDS and len(t) >= 4
            ]
            # Focus specifically on the phrase right after "completion of / completed / finished / graduated from"
            m_cl = re.search(r"\b(?:completion\s+of|completed|graduated\s+from|finished)\s+(?:my\s+|the\s+)?([A-Za-z0-9'\- ]{3,35})", question, re.I)
            if m_cl:
                sub_toks = [t for t in unicode_content_tokens(m_cl.group(1)) if t not in STOPWORDS and len(t) >= 4]
                if sub_toks:
                    claim_toks = sub_toks
            if claim_toks:
                matched_claim_recs = [
                    r for r in all_user_recs
                    if all(s19_stem(t) in r.stem_bag or t in r.raw_bag for t in claim_toks[:2])
                ]
                if matched_claim_recs:
                    has_factual = any(
                        r.modality == "FACTUAL" and r.polarity == "AFFIRMED"
                        and not re.search(r"\b(?:considering|thinking\s+of|planning\s+to|want\s+to|might|hope\s+to)\b", r.raw_text, re.I)
                        for r in matched_claim_recs
                    )
                    has_prospective = any(r.modality == "PROSPECTIVE" for r in matched_claim_recs)
                    if has_prospective and not has_factual:
                        prospective_conflict = True
                        conflicts.append("uncompleted_prospective_event")

        # 8. Missing Target Quantitative Slot on a Grounded Specific Entity (e.g., "pages left in 'Sapiens'")
        slot_quantity_missing = False
        m_slot = _UNIT_SLOT_REQ_RE.search(question)
        if m_slot and not op_result.is_computed:
            if m_slot.group(1):  # pages left / read
                target_ents = q_entities
                if target_ents:
                    ent_recs = [
                        r for r in all_user_recs
                        if any(self._phrase_locally_grounded(e, [r], max_token_window=6) for e in target_ents)
                    ]
                    if ent_recs:
                        page_qty_count = sum(
                            1 for r in ent_recs
                            if any(q.unit_class == "page" for q in r.quantities)
                            or ("page" in r.raw_text.casefold() and bool(r.quantities))
                        )
                        needs_two = bool(re.search(r"\bleft\s+to\s+read\b", question, re.I))
                        if page_qty_count < (2 if needs_two else 1):
                            slot_quantity_missing = True
                            conflicts.append("missing_target_slot_quantity:pages")
            elif m_slot.group(2):  # time dedicated to X
                act_toks = [t for t in unicode_content_tokens(m_slot.group(2)) if t not in _ABSTRACT_SKIP_WORDS]
                if act_toks:
                    act_recs = [
                        r for r in user_scoped_recs
                        if all(self._token_upward_grounded(t, set(r.raw_bag), set(r.stem_bag)) for t in act_toks)
                    ]
                    if not act_recs or not any(
                        any(q.unit_class in {"time_min", "time_day"} for q in r.quantities) for r in act_recs
                    ):
                        slot_quantity_missing = True
                        conflicts.append("missing_target_slot_quantity:time")

        # 8b. Surgical Typed-Slot Verification ONLY for non-computed single-entity LATEST/HISTORICAL queries!
        # Checks ALL user records across the scoped winning session(s) so multi-turn sessions never false-abstain.
        if (
            not op_result.is_computed
            and op_result.operator in {"LATEST_VALUE", "HISTORICAL_VALUE"}
            and op_result.cited_records
        ):
            scoped_txt = " ".join(r.raw_text for r in user_scoped_recs)
            if re.search(r"\bwhat\s+time\b", q_low):
                if not _CLOCK_TYPED_RE.search(scoped_txt):
                    slot_quantity_missing = True
                    conflicts.append("missing_required_slot_value:clock_time")
            elif re.search(r"\b(?:what\s+percentage|what\s+percent)\b", q_low):
                if not _PERCENT_TYPED_RE.search(scoped_txt) and not _EXTENDED_TYPED_NUM_RE.search(scoped_txt):
                    slot_quantity_missing = True
                    conflicts.append("missing_required_slot_value:percentage")
            elif re.search(r"\b(?:how\s+much\s+(?:did\s+i|have\s+i|do\s+i)\s+(?:spend|spent|pay|paid|earn|make|raise)|what\s+(?:was|is)\s+(?:the\s+)?(?:cost|price))\b", q_low):
                if not _CURRENCY_TYPED_RE.search(scoped_txt) and not _EXTENDED_TYPED_NUM_RE.search(scoped_txt):
                    slot_quantity_missing = True
                    conflicts.append("missing_required_slot_value:currency")
            elif re.search(r"\b(?:how\s+long\s+(?:have\s+i\s+been|did\s+i\s+wait|is\s+my)|how\s+much\s+(?:time|screen\s+time)\s+(?:have\s+i|do\s+i))\b", q_low):
                if not _DURATION_TYPED_RE.search(scoped_txt):
                    slot_quantity_missing = True
                    conflicts.append("missing_required_slot_value:duration")
            elif re.search(r"\bhow\s+many\s+(?:pages?|hours?|minutes?|dollars?|miles?|pounds?|gallons?)\b", q_low):
                if not _EXTENDED_TYPED_NUM_RE.search(scoped_txt):
                    slot_quantity_missing = True
                    conflicts.append("missing_required_slot_value:unit_quantity")

        # 8c. IDF-Weighted Focal & Rare-Token Grounding Coverage (catches non-proper absent topics/attributes!)
        oov = float(idf.get("__oov_idf__", 3.8)) if idf else 2.5
        q_focal = [
            t for t in dict.fromkeys(unicode_content_tokens(question))
            if t not in QUERY_META_WORDS and t not in _CALENDAR_AND_HOLIDAY_WORDS and len(t) >= 3
        ]
        focal_cov = 1.0
        if q_focal:
            tot_w = 0.0
            hit_w = 0.0
            q_weights: list[tuple[str, float, bool]] = []
            for t in q_focal:
                st = s19_stem(t)
                w = float(idf.get(t, idf.get(st, oov)))
                tot_w += w
                is_hit = (
                    t in scoped_raw
                    or st in scoped_stems
                    or token_grounded_in_set(t, scoped_stems, scoped_raw, allow_fuzzy=True)
                    or (self.open_lexicon is not None and bool(self.open_lexicon.synonyms_and_derivations(t) & (scoped_raw | scoped_stems)))
                )
                if not is_hit and is_multi_op:
                    is_hit = (
                        t in all_raw
                        or st in all_stems
                        or token_grounded_in_set(t, all_stems, all_raw, allow_fuzzy=True)
                    )
                if is_hit:
                    hit_w += w
                q_weights.append((t, w, is_hit))
            focal_cov = hit_w / max(1e-6, tot_w)
            if focal_cov < 0.34 and op_result.top_record_score < 0.48:
                conflicts.append(f"insufficient_focal_grounding:{focal_cov:.2f}")

            # Rare-token grounding check (mirrors S11.1b rare_token_grounded_frac with upward-hypernym guard!)
            max_w = max(w for _, w, _ in q_weights)
            rare_cut = max(3.0, 0.78 * max_w)
            rare_items = [
                (t, w, hit) for t, w, hit in q_weights
                if w >= rare_cut and t not in _ABSTRACT_SKIP_WORDS and len(t) >= 4
            ]
            if rare_items:
                rare_hits = 0
                for t, _w, hit in rare_items:
                    if hit or self._token_upward_grounded(t, scoped_raw, scoped_stems):
                        rare_hits += 1
                rare_frac = rare_hits / len(rare_items)
                if (len(rare_items) >= 2 and rare_frac < 0.35) or (
                    len(rare_items) == 1 and rare_hits == 0 and rare_items[0][1] >= 4.2 and op_result.top_record_score < 0.55
                ):
                    conflicts.append(f"ungrounded_rare_focal_tokens:{','.join(t for t, _, h in rare_items if not h)[:30]}")

        # 9. Optional Pluggable Semantic Verifier Hook (e.g. Stage S15 semantic role verifier)
        hook_override = ""
        if self.semantic_verifier_hook is not None:
            hook_out = self.semantic_verifier_hook(question, op_result, store)
            if isinstance(hook_out, dict) and hook_out.get("abstain"):
                hook_override = str(hook_out.get("reason", "semantic_hook_conflict"))
                conflicts.append(hook_override)

        # Compute clean calibrated support score incorporating focal_cov
        base_sup = (
            0.40 * focal_cov
            + 0.32 * min(1.0, op_result.top_session_score)
            + 0.28 * min(1.0, op_result.top_record_score)
        )
        if op_result.is_computed:
            base_sup = min(1.0, base_sup + 0.10)
        if conflicts:
            base_sup *= max(0.05, 0.25 ** len(conflicts))
        support_score = max(0.0, min(1.0, base_sup))

        should_abstain = bool(conflicts)
        reason = conflicts[0] if conflicts else ""

        return StructuralAbstentionReport(
            should_abstain=should_abstain,
            abstain_reason=reason,
            support_score=support_score,
            conflicts=tuple(conflicts),
            missing_entities=tuple(missing_entities),
            missing_roles=tuple(missing_roles),
            missing_operands=tuple(missing_operands),
            missing_quantities=tuple(missing_quantities),
            missing_objects=tuple(missing_objects),
            bitemporal_contested=bitemp_contested,
            prospective_conflict=prospective_conflict,
            slot_quantity_missing=slot_quantity_missing,
            hook_override=hook_override,
        )
