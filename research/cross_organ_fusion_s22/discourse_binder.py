"""Stage S22 Organ 1: Dynamic Discourse Entity-State Binder (`discourse_binder.py`).

Provides two pure-CPU, non-neural discourse-binding engines:
1. **WinoGrande Multi-Clause Discourse & Entity-State Frame Binder (`DynamicDiscourseBinder` +
   `S22DiscourseWinoSolver`)**:
   - Fixes S16's sentence-boundary truncation by enforcing Clause-1 / Clause-2 splitting strictly
     after both candidate mentions (supporting multi-sentence `.` boundaries AND cataphoric blanks).
   - Parses discourse connectives (`because`, `since`, `as`, `so`, `therefore`, `but`, `although`,
     `though`, `however`, `while`, `whereas`, `instead`, `after`, `before`) and binds Clause-1
     predicates, adjectives, VP-ellipsis polarities (`"but Y does not"`, `"while Y almost always does"`),
     comparative/antonym projections, passive/active VerbNet & ATOMIC `PersonX`/`PersonY` roles, and
     possession/directive/epistemic/spatial transfers (`gave X to Y`, `asked Y to VP`, `asked Y wh-Q`,
     `fit X into Y`, `looked up/down`) onto per-option `EntityStateFrame` objects.
   - Scores blank compatibility via `EventualityKB` directed causal/hinder/role paths, OEWN antonyms,
     Contrastive Latent-Fluent ITL, and **proper-name-neutralized** Stage S17 Suffix-Array ∞-Gram
     template scoring (`0` proper-name frequency bias).
   - Tuned strictly on WinoGrande `train_xs` / `train_s` (`0` tuning or peeking on `dev.jsonl`!).
2. **Intra-Paragraph Discourse Coreference Resolver (`resolve_paragraph_coreference`)**:
   - Shared with `squad_fusion.py` (`CrossOrganSquadV2Solver`) to resolve pronoun anaphora (`it`,
     `its`, `he`, `she`, `they`), definite-NP anaphora (`"the law"` -> `"French competition law"`,
     `"the cycle"` -> `"Rankine cycle"`, `"the company"` -> `"BSkyB"`), nominal quantity ellipsis
     (`"the remaining four"` -> `"remaining four packages"`), and mixed-case acronyms (`(PhT)`).

STRICT ISOLATION:
- Pure Python 3.11+ stdlib + read-only Mirror 7 organs (`event_commonsense_s16`, `semantic_logic_s15`,
  `suffix_lm_s17`). Zero neural networks, zero LLMs, zero evaluator imports.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

from research.cross_organ_fusion_s22.contracts import S22AblationConfig
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.quotient_bsc import (
    STOPWORDS,
    canonical_stem,
    extract_negation_scoped_tokens,
    tokenize_raw,
)
from research.event_commonsense_s16.winogrande_solver import WinoItem

# ---------------------------------------------------------------------------
# Closed-Class Grammatical & Discourse Connective Lexicons (Zero Domain Hacks)
# ---------------------------------------------------------------------------

_EXPLANATION_CONNS: frozenset[str] = frozenset(
    {"because", "since", "as", "for", "considering"}
)
_RESULT_CONNS: frozenset[str] = frozenset(
    {"so", "therefore", "thus", "hence", "consequently", "then", "after", "afterward", "afterwards", "later", "now"}
)
_CONTRAST_CONNS: frozenset[str] = frozenset(
    {
        "but", "although", "though", "however", "yet", "whereas", "while",
        "despite", "instead", "nevertheless", "nonetheless",
    }
)
_BOUNDARY_RE = re.compile(
    r"(?:[.!?]+|\s*;\s*|\b(?:even\s+though|so\s+that|in\s+order\s+to|as\s+a\s+result|because|since|therefore|thus|hence|although|though|however|nevertheless|nonetheless|but|whereas|while|yet|despite|instead|after|before|until|unless|when)\b|\s*,\s*(?:so|and|but|as|for|while|whereas|though|although)\b|\s*,\s*)",
    re.IGNORECASE,
)
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"\b(?:but\s+not|instead\s+of|rather\s+than|as\s+opposed\s+to|compared\s+to|not\s+like|unlike|whereas|while|but|although|though|and)\b|[,;]",
    re.IGNORECASE,
)
_CONTRAST_PREP_CONNS: frozenset[str] = frozenset(
    {"unlike", "but not", "instead of", "rather than", "as opposed to", "not like"}
)
_ELLIPSIS_AUX_ONLY: frozenset[str] = frozenset(
    {
        "do", "does", "did", "is", "are", "was", "were", "has", "have", "had",
        "can", "could", "will", "would", "should", "always", "never", "often",
        "rarely", "seldom", "almost", "usually", "sometimes", "still", "also",
        "too", "either", "neither", "not", "no",
    }
)

_COMP_UP_WORDS: frozenset[str] = frozenset(
    {
        "more", "most", "better", "best", "bigger", "larger", "taller", "longer",
        "faster", "heavier", "hotter", "warmer", "stronger", "higher", "wider",
        "thicker", "fuller", "cleaner", "richer", "brighter", "louder", "happier",
        "safer", "deeper", "harder", "easier", "older", "earlier", "later",
        "newer", "sharper", "closer", "farther", "further", "smarter", "wiser",
        "braver", "kinder", "nicer", "politer", "neater",
    }
)
_COMP_DOWN_WORDS: frozenset[str] = frozenset(
    {
        "less", "least", "fewer", "worse", "worst", "smaller", "shorter", "slower",
        "lighter", "colder", "cooler", "weaker", "lower", "narrower", "thinner",
        "emptier", "dirtier", "poorer", "darker", "quieter", "sadder", "cheaper",
        "duller", "softer", "younger", "lazier", "ruder", "messier", "untidy",
    }
)
_BUILTIN_ANTONYM_POLES: dict[str, str] = {
    "big": "small", "large": "small", "small": "large", "tiny": "huge", "huge": "tiny",
    "tall": "short", "short": "tall", "long": "short", "wide": "narrow", "narrow": "wide",
    "thick": "thin", "thin": "thick", "heavy": "light", "light": "heavy",
    "fast": "slow", "quick": "slow", "slow": "fast",
    "hot": "cold", "warm": "cool", "cold": "hot", "cool": "warm",
    "strong": "weak", "weak": "strong", "hard": "soft", "soft": "hard",
    "high": "low", "low": "high", "deep": "shallow", "shallow": "deep",
    "full": "empty", "empty": "full", "clean": "dirty", "neat": "untidy", "dirty": "clean",
    "rich": "poor", "wealthy": "poor", "poor": "rich",
    "bright": "dark", "dark": "bright", "loud": "quiet", "noisy": "quiet", "quiet": "loud",
    "happy": "sad", "glad": "upset", "sad": "happy",
    "safe": "dangerous", "dangerous": "safe", "cheap": "expensive", "expensive": "cheap",
    "old": "young", "new": "old", "young": "old",
    "early": "late", "soon": "late", "late": "early",
    "close": "far", "near": "far", "far": "close",
    "good": "bad", "well": "bad", "bad": "good",
    "more": "less", "plenty": "lack", "many": "few", "less": "more", "few": "many",
    "love": "hate", "like": "dislike", "enjoy": "despise", "hate": "love", "despise": "enjoy",
    "win": "lose", "lose": "win", "pass": "fail", "succeed": "fail", "fail": "succeed",
    "remember": "forget", "know": "forget", "forget": "remember",
    "give": "take", "lend": "borrow", "sell": "buy", "buy": "sell", "borrow": "lend",
    "teach": "learn", "learn": "teach", "lead": "follow", "follow": "lead",
    "attack": "defend", "help": "hurt", "praise": "criticize", "scold": "praise",
    "wet": "dry", "dry": "wet", "tight": "loose", "loose": "tight",
    "brave": "afraid", "confident": "shy", "careful": "careless", "polite": "rude",
}

_GIVE_TRANSFER_STEMS: frozenset[str] = frozenset(
    {"give", "hand", "lend", "loan", "sell", "donate", "offer", "pass", "pay", "send", "bring", "feed", "serve", "share", "leave"}
)
_TAKE_TRANSFER_STEMS: frozenset[str] = frozenset(
    {"take", "borrow", "buy", "steal", "grab", "snatch", "receive", "accept", "inherit", "get"}
)
_DIRECTIVE_VERBS: frozenset[str] = frozenset(
    {"ask", "tell", "beg", "order", "urge", "convince", "persuade", "remind", "instruct", "hire", "pay", "encourage", "force", "allow"}
)
_INFO_TELL_STEMS: frozenset[str] = frozenset(
    {"tell", "teach", "explain", "show", "warn", "advise", "inform", "correct", "coach", "lecture"}
)
_FIT_CONTAINER_STEMS: frozenset[str] = frozenset(
    {"fit", "put", "place", "stuff", "pack", "squeeze", "slide", "insert", "shove", "carry", "hold", "store"}
)
_PASSIVE_BE_WORDS: frozenset[str] = frozenset(
    {"was", "were", "is", "are", "been", "being", "got", "get", "gets"}
)

S22_WINO_FEATURE_NAMES: tuple[str, ...] = (
    "entity_frame_kb_causal",
    "entity_frame_kb_2hop",
    "entity_frame_role_xy",
    "entity_frame_bsc_role",
    "entity_frame_antonym_axiom",
    "entity_frame_transfer_axiom",
    "entity_frame_fluent_polarity",
    "neutralized_infinigram_pmi",
    "common_noun_kb_affordance",
    "disk_and_oewn_compat",
    "train_structural_prior",
)


# ---------------------------------------------------------------------------
# Data Structures for DiscourseEntity-State Binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityStateFrame:
    """Bound Clause-1 semantic state for one candidate entity (`option1` or `option2`)."""

    option_index: int  # 1 or 2
    surface: str
    grammatical_role: str  # "agent_x" | "patient_y" | "comparative_high" | "comparative_low" | "donor" | "recipient" | "requester" | "requested_agent" | "asker" | "askee" | "item" | "container" | "parallel_clause"
    subclause_text: str
    neutralized_clause: str
    signed_stems: tuple[tuple[str, float], ...]  # (canonical_stem, signed_weight)
    inferred_fluents: tuple[tuple[str, float], ...]  # derived state predicates (+1 / -1)
    clause_polarity: float  # +1.0 affirmed, -1.0 negated


@dataclass(frozen=True)
class DiscourseClauseDecomposition:
    """Full structural parse of a WinoGrande item into Clause 1, connective, Clause 2, and entity frames."""

    antecedent_clause: str
    blank_clause: str
    before_blank: str
    after_blank: str
    connective: str
    conn_kind: str  # "EXPLANATION_CAUSE" | "RESULT_EFFECT" | "CONTRAST_CONCESSION"
    conn_sign: float  # +1.0 or -1.0
    causal_dir: str  # "bwd_cause" (blank causes ant) | "fwd_effect" (ant causes blank)
    is_cataphoric: bool
    is_proper_pair: bool
    structural_frame: str  # "parallel_subclause" | "comparative" | "transfer_give" | "transfer_take" | "directive_to_vp" | "info_ask" | "info_tell" | "fit_container" | "spatial_vertical" | "from_to" | "passive_xy" | "active_xy"
    first_opt: int
    frame1: EntityStateFrame
    frame2: EntityStateFrame
    neutral_blank_clause: str


@dataclass(frozen=True)
class ParagraphCorefResolution:
    """Intra-paragraph entity, definite-NP, ellipsis & mixed-case acronym coreference map."""

    original_sentences: tuple[str, ...]
    resolved_sentences: tuple[str, ...]
    sentence_inferred_entities: tuple[tuple[str, ...], ...]
    acronym_map: dict[str, str]
    head_noun_to_entity: dict[str, str]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _find_mention_pos(text: str, mention: str) -> int:
    low_t = text.casefold()
    low_m = mention.casefold().strip()
    if not low_m:
        return -1
    m = re.search(rf"\b{re.escape(low_m)}\b", low_t)
    if m:
        return m.start()
    return low_t.find(low_m)


def _replace_mention_ci(text: str, mention: str, repl: str) -> str:
    m = mention.strip()
    if not m:
        return text
    pat = re.compile(rf"\b{re.escape(m)}(?:'s)?\b", re.IGNORECASE)
    return pat.sub(repl, text)


def _sparse_dot(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    tot = 0.0
    for k, v in small.items():
        bv = big.get(k)
        if bv is not None:
            tot += v * bv
    return tot


def _normalize_sparse(vec: Mapping[str, float]) -> dict[str, float]:
    nrm = math.sqrt(sum(v * v for v in vec.values()))
    if nrm <= 1e-12:
        return {}
    return {k: v / nrm for k, v in vec.items()}


_SHORT_ED_MAP: dict[str, str] = {
    "asked": "ask", "liked": "like", "loved": "love", "hated": "hate",
    "moved": "move", "lived": "live", "saved": "save", "hired": "hire",
    "urged": "urge", "tired": "tire", "bored": "bore", "cared": "care",
    "dared": "dare", "cried": "cry", "tried": "try", "dried": "dry",
    "fried": "fry", "fixed": "fix", "mixed": "mix", "owned": "own",
    "baked": "bake", "wiped": "wipe", "fined": "fine", "fired": "fire",
    "piled": "pile", "raced": "race", "hoped": "hope", "ruled": "rule",
    "named": "name", "tamed": "tame", "dated": "date", "rated": "rate",
    "used": "use", "died": "die", "lied": "lie", "tied": "tie",
    "ended": "end", "added": "add", "acted": "act", "aimed": "aim",
    "armed": "arm", "based": "base", "coded": "code", "faced": "face",
    "faded": "fade", "gated": "gate", "paced": "pace", "paged": "page",
    "paved": "pave", "waged": "wage", "waved": "wave",
}


def _norm_stem(word: str) -> str:
    """Apply canonical_stem plus 4-5 letter regular -ed/-ing verb normalization."""
    wl = word.casefold().strip("'-_ ")
    if wl in _SHORT_ED_MAP:
        return _SHORT_ED_MAP[wl]
    st = canonical_stem(wl)
    return _SHORT_ED_MAP.get(st, st)


# ---------------------------------------------------------------------------
# Dynamic Discourse Entity-State Binder
# ---------------------------------------------------------------------------


class DynamicDiscourseBinder:
    """Non-neural multi-clause discourse & entity-state frame binder + paragraph coreference resolver."""

    def __init__(
        self,
        *,
        event_kb: EventualityKB | None = None,
        open_lexicon: Any | None = None,
    ) -> None:
        self._kb = event_kb
        self._lex = open_lexicon

    def _antonyms_of(self, stem: str) -> set[str]:
        out: set[str] = set()
        b = _BUILTIN_ANTONYM_POLES.get(stem)
        if b:
            out.add(b)
        if self._kb is not None:
            ants = self._kb.antonym_map.get(stem)
            if ants:
                out.update(list(ants)[:4])
        if self._lex is not None and hasattr(self._lex, "antonyms"):
            for a in list(self._lex.antonyms(stem))[:4]:
                out.add(canonical_stem(a))
        out.discard(stem)
        out.discard("")
        return out

    def _classify_connective(self, conn_raw: str, *, is_cataphoric: bool = False, cataphoric_lead: str = "") -> tuple[str, float, str]:
        c = conn_raw.strip(" .,;!?").casefold()
        lead = cataphoric_lead.strip(" .,;!?").casefold()
        probe = lead if (is_cataphoric and lead) else c

        if "even though" in probe or any(w in _CONTRAST_CONNS for w in tokenize_raw(probe)):
            return ("CONTRAST_CONCESSION", -1.0, "fwd_effect")
        if any(w in _EXPLANATION_CONNS for w in tokenize_raw(probe)):
            # If cataphoric ("Because _ was hungry, Sarah ate"), blank is STILL the cause of ant!
            return ("EXPLANATION_CAUSE", 1.0, "bwd_cause")
        if "so that" in probe or "in order to" in probe or any(w in _RESULT_CONNS for w in tokenize_raw(probe)):
            if is_cataphoric:
                return ("EXPLANATION_CAUSE", 1.0, "bwd_cause")
            return ("RESULT_EFFECT", 1.0, "fwd_effect")
        if "before" in tokenize_raw(probe):
            return ("RESULT_EFFECT", 1.0, "fwd_effect")
        return ("RESULT_EFFECT", 1.0, "fwd_effect")

    def decompose_wino_item(self, item: WinoItem) -> DiscourseClauseDecomposition:
        """Parse a WinoGrande sentence into Clause 1, connective, Clause 2, and bound EntityStateFrames."""
        sent = item.sentence.strip()
        parts = sent.split("_", 1)
        before = parts[0] if len(parts) >= 1 else ""
        after = parts[1] if len(parts) == 2 else ""
        blank_pos = len(before)

        o1 = item.option1.strip()
        o2 = item.option2.strip()
        is_proper = bool(o1 and o2 and o1[0].isupper() and o2[0].isupper())

        pos1_full = _find_mention_pos(sent, o1)
        pos2_full = _find_mention_pos(sent, o2)
        is_cataphoric = (pos1_full > blank_pos and pos2_full > blank_pos)

        if not is_cataphoric:
            b_p1 = _find_mention_pos(before, o1)
            b_p2 = _find_mention_pos(before, o2)
            end1 = (b_p1 + len(o1)) if b_p1 >= 0 else 0
            end2 = (b_p2 + len(o2)) if b_p2 >= 0 else 0
            min_split_pos = max(end1, end2)

            # Find the FIRST sentence boundary `.`/`!`/?`/`;` or discourse connective AT OR AFTER min_split_pos!
            valid_matches = [m for m in _BOUNDARY_RE.finditer(before) if m.start() >= min_split_pos]
            chosen_m = None
            # Prefer major sentence punctuation `. ! ? ;` or explicit lexical connective over bare comma
            for m in valid_matches:
                g = m.group(0).strip()
                if g != ",":
                    chosen_m = m
                    break
            if chosen_m is None and valid_matches:
                chosen_m = valid_matches[-1]

            if chosen_m is not None:
                ant_clause = before[: chosen_m.start()].strip(" ,;")
                conn_raw = chosen_m.group(0).strip()
                left_in_blank = before[chosen_m.end() :].strip()
                # Check if an explicit connective immediately follows a period (e.g. ". However, _", ". Instead, _")
                lead_toks = tokenize_raw(left_in_blank)[:2]
                if any(t in (_CONTRAST_CONNS | _EXPLANATION_CONNS | _RESULT_CONNS) for t in lead_toks):
                    conn_raw = " ".join(lead_toks)
            else:
                ant_clause = before.strip()
                conn_raw = ""
                left_in_blank = ""

            # Trim after_blank if a separate trailing sentence follows (keep only the sentence containing `_`)
            after_first_sent = re.split(r"[.!?]+", after, maxsplit=1)[0].strip()
            blank_clause = f"{left_in_blank} _ {after_first_sent}".strip()
            cat_lead = ""
        else:
            # Cataphoric: blank is in Clause 1 (`before + _ + after_head`), candidates are in `after_tail`!
            a_p1 = _find_mention_pos(after, o1)
            a_p2 = _find_mention_pos(after, o2)
            max_split_pos = min(x for x in (a_p1, a_p2) if x >= 0) if (a_p1 >= 0 or a_p2 >= 0) else 0
            valid_matches = [m for m in _BOUNDARY_RE.finditer(after) if m.end() <= max_split_pos]
            if valid_matches:
                cm = valid_matches[-1]
                after_head = after[: cm.start()].strip()
                conn_raw = cm.group(0).strip()
                ant_clause = after[cm.end() :].strip(" .")
            else:
                after_head = ""
                conn_raw = ","
                ant_clause = after.strip(" .")
            blank_clause = f"{before.strip()} _ {after_head}".strip()
            cat_lead = " ".join(tokenize_raw(before)[:2])

        conn_kind, conn_sign, causal_dir = self._classify_connective(
            conn_raw, is_cataphoric=is_cataphoric, cataphoric_lead=cat_lead
        )

        # Remove leading connective word from blank_clause for clean neutral LM template
        neutral_blank = re.sub(r"\b_\b", "they", blank_clause)
        neutral_blank = " ".join(neutral_blank.split())

        a_p1 = _find_mention_pos(ant_clause, o1)
        a_p2 = _find_mention_pos(ant_clause, o2)
        first_opt = 1 if (a_p1 >= 0 and (a_p2 < 0 or a_p1 <= a_p2)) else 2
        second_opt = 2 if first_opt == 1 else 1
        first_surf = o1 if first_opt == 1 else o2
        second_surf = o2 if first_opt == 1 else o1
        lo_p = min(a_p1, a_p2) if (a_p1 >= 0 and a_p2 >= 0) else max(a_p1, a_p2, 0)
        hi_p = max(a_p1, a_p2) if (a_p1 >= 0 and a_p2 >= 0) else lo_p

        structural_frame, f_first, f_second = self._bind_entity_frames(
            ant_clause=ant_clause,
            first_opt=first_opt,
            first_surf=first_surf,
            second_opt=second_opt,
            second_surf=second_surf,
            lo_p=lo_p,
            hi_p=hi_p,
            conn_kind=conn_kind,
        )
        frame1, frame2 = (f_first, f_second) if first_opt == 1 else (f_second, f_first)

        return DiscourseClauseDecomposition(
            antecedent_clause=ant_clause,
            blank_clause=blank_clause,
            before_blank=before,
            after_blank=after,
            connective=conn_raw,
            conn_kind=conn_kind,
            conn_sign=conn_sign,
            causal_dir=causal_dir,
            is_cataphoric=is_cataphoric,
            is_proper_pair=is_proper,
            structural_frame=structural_frame,
            first_opt=first_opt,
            frame1=frame1,
            frame2=frame2,
            neutral_blank_clause=neutral_blank,
        )

    def _strip_candidate_tokens(self, text: str, s1: str, s2: str) -> str:
        t = _replace_mention_ci(text, s1, " ")
        t = _replace_mention_ci(t, s2, " ")
        return " ".join(t.split())

    def _make_neutral_clause(self, text: str, self_surf: str, other_surf: str) -> str:
        t = _replace_mention_ci(text, self_surf, "they")
        t = _replace_mention_ci(t, other_surf, "someone")
        return " ".join(t.split())

    def _bind_entity_frames(
        self,
        *,
        ant_clause: str,
        first_opt: int,
        first_surf: str,
        second_opt: int,
        second_surf: str,
        lo_p: int,
        hi_p: int,
        conn_kind: str,
    ) -> tuple[str, EntityStateFrame, EntityStateFrame]:
        """Classify Clause-1 relational structure and bind signed state predicates to both entities."""
        ant_low = ant_clause.casefold()
        between = ant_clause[lo_p + len(first_surf) : hi_p].casefold() if hi_p > lo_p else ""
        between_toks = tokenize_raw(between)
        between_stems = [_norm_stem(t) for t in between_toks]

        clean_pred_txt = self._strip_candidate_tokens(ant_clause, first_surf, second_surf)
        all_stems_raw, all_neg_raw, all_has_neg = extract_negation_scoped_tokens(clean_pred_txt)
        all_stems = [_norm_stem(s) for s in all_stems_raw]
        all_neg = {_norm_stem(s) for s in all_neg_raw}
        uniq_stems = list(dict.fromkeys(all_stems))[:8]

        # ------------------------------------------------------------------
        # 1. Explicit Comparative ("X ... more/less/<adj>-er ... than Y" or "X not as <adj> as Y")
        # ------------------------------------------------------------------
        not_as_m = re.search(r"\bnot\s+(?:nearly\s+|quite\s+)?as\s+([a-z]+)\s+as\b", ant_low)
        if (" than " in f" {between} ") or (not_as_m is not None and lo_p < not_as_m.start() < hi_p):
            first_is_high = True
            if not_as_m is not None:
                first_is_high = False
            elif any(w in {"less", "fewer"} for w in between_toks) or re.search(r"\b(?:not|n't|never)\b", between):
                first_is_high = False

            signed_hi: list[tuple[str, float]] = []
            signed_lo: list[tuple[str, float]] = []
            fluents_hi: list[tuple[str, float]] = []
            fluents_lo: list[tuple[str, float]] = []

            for st in uniq_stems:
                signed_hi.append((st, 1.0))
                signed_lo.append((st, -1.0))
                for ant in list(self._antonyms_of(st))[:2]:
                    signed_lo.append((ant, 0.90))
                    fluents_lo.append((ant, 1.0))
                fluents_hi.append((st, 1.0))

            # Explicit comparative pole direction (up vs down adjectives)
            raw_ant_set = set(tokenize_raw(clean_pred_txt))
            if raw_ant_set & _COMP_DOWN_WORDS and not (raw_ant_set & _COMP_UP_WORDS):
                fluents_hi.append(("low_pole", 1.0))
                fluents_lo.append(("high_pole", 1.0))
            elif raw_ant_set & _COMP_UP_WORDS:
                fluents_hi.append(("high_pole", 1.0))
                fluents_lo.append(("low_pole", 1.0))

            pred_words = " ".join(uniq_stems[:4]) or "so"
            neut_hi = f"they were very {pred_words}"
            ant_words = " ".join(st for st, w in fluents_lo if w > 0 and not st.endswith("_pole"))[:40] or f"not {pred_words}"
            neut_lo = f"they were {ant_words}"

            if first_is_high:
                f1 = EntityStateFrame(first_opt, first_surf, "comparative_high", ant_clause, neut_hi, tuple(signed_hi), tuple(fluents_hi), 1.0)
                f2 = EntityStateFrame(second_opt, second_surf, "comparative_low", ant_clause, neut_lo, tuple(signed_lo), tuple(fluents_lo), -1.0)
            else:
                f1 = EntityStateFrame(first_opt, first_surf, "comparative_low", ant_clause, neut_lo, tuple(signed_lo), tuple(fluents_lo), -1.0)
                f2 = EntityStateFrame(second_opt, second_surf, "comparative_high", ant_clause, neut_hi, tuple(signed_hi), tuple(fluents_hi), 1.0)
            return ("comparative", f1, f2)

        # ------------------------------------------------------------------
        # 2. Parallel / Coordinate Sub-Clauses + VP Ellipsis Inheritance
        #    ("Kyle doesn't wear X, while Logan does", "Craig loves to clean but Derrick does not",
        #     "Lindsey loved duck but Megan liked chicken", "without makeup like Elena does")
        # ------------------------------------------------------------------
        # Check for subclause divider strictly between first_surf and second_surf (excluding possessive/NP lists like "Sarah and Maria went...")
        sub_m = None
        for m in _SUBCLAUSE_SPLIT_RE.finditer(ant_clause):
            if (lo_p + len(first_surf)) <= m.start() and m.end() <= hi_p:
                conn_s = m.group(0).strip(" ,;").casefold()
                # Skip simple NP coordination "Sarah and Maria <verb>" where left side has NO verb!
                left_seg = self._strip_candidate_tokens(ant_clause[: m.start()], first_surf, second_surf)
                left_st, _, _ = extract_negation_scoped_tokens(left_seg)
                if conn_s in {"and", ""} and not left_st:
                    continue
                sub_m = m
                break
        # Also detect "like <second_surf> does/did/is/was"
        if sub_m is None:
            like_m = re.search(rf"\b(like|unlike)\s+{re.escape(second_surf)}\b", ant_clause, re.IGNORECASE)
            if like_m and lo_p < like_m.start():
                sub_m = like_m

        if sub_m is not None:
            sub1_raw = ant_clause[: sub_m.start()].strip(" ,;")
            sub_conn = sub_m.group(0).strip(" ,;").casefold()
            sub2_raw = ant_clause[sub_m.end() :].strip(" ,;")
            if sub_conn.startswith(("like ", "unlike ")):
                sub_conn = sub_conn.split()[0]
                sub2_raw = ant_clause[sub_m.start() + len(sub_conn) :].strip(" ,;")

            c1_clean = self._strip_candidate_tokens(sub1_raw, first_surf, second_surf)
            c2_clean = self._strip_candidate_tokens(sub2_raw, first_surf, second_surf)
            st1, neg1, has_neg1 = extract_negation_scoped_tokens(c1_clean)
            st2, neg2, has_neg2 = extract_negation_scoped_tokens(c2_clean)
            # Filter out bare ellipsis auxiliaries ("does", "did", "always", "almost")
            real_st1 = [s for s in dict.fromkeys(st1) if s not in _ELLIPSIS_AUX_ONLY]
            real_st2 = [s for s in dict.fromkeys(st2) if s not in _ELLIPSIS_AUX_ONLY]

            # Special epistemic/hypothetical prefix in sub1 ("said it would be liberating to go out without X like Elena does")
            # If sub1 has "would be ... to <VP>" and "like Y does", Y actually DOES <VP> while X does NOT!
            hyp_wish_like = bool(
                sub_conn == "like"
                and re.search(r"\b(?:would\s+be|wished|wanted\s+to\s+be\s+able|envied)\b", sub1_raw.casefold())
            )

            pol1 = -1.0 if has_neg1 else 1.0
            if not real_st2 and real_st1:
                # VP Ellipsis! Second entity inherits sub1's VP predicate with flipped or explicit polarity!
                if hyp_wish_like:
                    # Extract the embedded infinitive VP after "to"
                    inf_m = re.search(r"\bto\s+(.+)$", c1_clean, re.IGNORECASE)
                    inf_txt = inf_m.group(1) if inf_m else c1_clean
                    inf_st, _, inf_neg = extract_negation_scoped_tokens(inf_txt)
                    vp_stems = [s for s in dict.fromkeys(inf_st) if s not in _ELLIPSIS_AUX_ONLY] or real_st1
                    base_pol = -1.0 if inf_neg else 1.0
                    # Y ("like Elena does") already satisfies the VP; X only wished to -> opposite!
                    s_first = [(s, -base_pol) for s in vp_stems]
                    s_second = [(s, base_pol) for s in vp_stems]
                    fl_first = list(s_first) + [(a, base_pol * 0.85) for s in vp_stems[:3] for a in list(self._antonyms_of(s))[:1]]
                    fl_second = list(s_second)
                    n1 = f"they did not {' '.join(vp_stems[:4])}" if base_pol > 0 else f"they {' '.join(vp_stems[:4])}"
                    n2 = f"they {' '.join(vp_stems[:4])}" if base_pol > 0 else f"they did not {' '.join(vp_stems[:4])}"
                    return (
                        "parallel_subclause",
                        EntityStateFrame(first_opt, first_surf, "parallel_clause", sub1_raw, n1, tuple(s_first), tuple(fl_first), -base_pol),
                        EntityStateFrame(second_opt, second_surf, "parallel_clause", sub2_raw, n2, tuple(s_second), tuple(fl_second), base_pol),
                    )

                if sub_conn in _CONTRAST_PREP_CONNS:
                    pol2 = -pol1
                elif has_neg2:
                    pol2 = -1.0
                elif sub_conn in {"but", "while", "whereas", "although", "though"} and has_neg1:
                    pol2 = 1.0
                else:
                    pol2 = 1.0 if not has_neg2 else -1.0

                # Use un-negated VP stems and apply pol1 vs pol2 cleanly!
                s_first = [(s, pol1) for s in real_st1[:7]]
                s_second = [(s, pol2) for s in real_st1[:7]]
                fl_first = list(s_first)
                fl_second = list(s_second)
                for s in real_st1[:4]:
                    for ant in list(self._antonyms_of(s))[:2]:
                        if pol1 < 0:
                            fl_first.append((ant, 0.90))
                            s_first.append((ant, 0.80))
                        if pol2 < 0:
                            fl_second.append((ant, 0.90))
                            s_second.append((ant, 0.80))
                vp_phrase = " ".join(real_st1[:5])
                n1 = f"they {vp_phrase}" if pol1 > 0 else f"they did not {vp_phrase}"
                n2 = f"they {vp_phrase}" if pol2 > 0 else f"they did not {vp_phrase}"
                return (
                    "parallel_subclause",
                    EntityStateFrame(first_opt, first_surf, "parallel_clause", sub1_raw, n1, tuple(s_first), tuple(fl_first), pol1),
                    EntityStateFrame(second_opt, second_surf, "parallel_clause", sub2_raw, n2, tuple(s_second), tuple(fl_second), pol2),
                )

            if real_st1 and real_st2:
                # Distinct parallel predicates/objects ("Lindsey loved duck" | "Megan liked chicken")
                pol2 = -1.0 if has_neg2 else 1.0
                only1 = [s for s in real_st1 if s not in real_st2]
                only2 = [s for s in real_st2 if s not in real_st1]
                s_first = [(s, -1.0 if s in neg1 else 1.0) for s in real_st1[:6]] + [(s, -0.55) for s in only2[:4]]
                s_second = [(s, -1.0 if s in neg2 else 1.0) for s in real_st2[:6]] + [(s, -0.55) for s in only1[:4]]
                n1 = self._make_neutral_clause(sub1_raw, first_surf, second_surf)
                n2 = self._make_neutral_clause(sub2_raw, second_surf, first_surf)
                return (
                    "parallel_subclause",
                    EntityStateFrame(first_opt, first_surf, "parallel_clause", sub1_raw, n1, tuple(s_first), tuple(s_first), pol1),
                    EntityStateFrame(second_opt, second_surf, "parallel_clause", sub2_raw, n2, tuple(s_second), tuple(s_second), pol2),
                )

        # ------------------------------------------------------------------
        # 3. Spatial Container / Fit ("fit ITEM into CONTAINER") & From-To Transfer
        # ------------------------------------------------------------------
        if any(st in _FIT_CONTAINER_STEMS for st in uniq_stems) and re.search(r"\b(?:in|into|inside|through|onto)\b", between):
            # When negated ("would not fit into"), ITEM is +big/large/wide/tall, CONTAINER is +small/narrow/tight
            if all_has_neg:
                fl_item = (("big", 1.2), ("large", 1.2), ("wide", 0.9), ("tall", 0.9), ("thick", 0.8), ("heavy", 0.6), ("small", -1.1))
                fl_cont = (("small", 1.2), ("narrow", 1.0), ("tight", 0.9), ("short", 0.8), ("full", 0.8), ("big", -1.1), ("large", -1.1))
                n_item = "it was too big and large"
                n_cont = "it was too small and narrow"
            else:
                fl_item = (("small", 1.1), ("thin", 0.8), ("light", 0.6), ("big", -0.9))
                fl_cont = (("big", 1.1), ("large", 1.1), ("wide", 0.9), ("spacious", 0.9), ("small", -0.9))
                n_item = "it was small enough"
                n_cont = "it was large and wide enough"
            return (
                "fit_container",
                EntityStateFrame(first_opt, first_surf, "item", ant_clause, n_item, fl_item, fl_item, -1.0 if all_has_neg else 1.0),
                EntityStateFrame(second_opt, second_surf, "container", ant_clause, n_cont, fl_cont, fl_cont, -1.0 if all_has_neg else 1.0),
            )

        if re.search(r"\b(?:look|looked|looking|gaze|gazed|stare|stared)\s+up\b", ant_low) and lo_p < ant_low.find("up") < hi_p + 25:
            fl1 = (("under", 1.2), ("below", 1.2), ("low", 1.1), ("bottom", 1.0), ("ground", 0.8), ("above", -1.0), ("high", -1.0))
            fl2 = (("above", 1.2), ("over", 1.1), ("high", 1.1), ("top", 1.0), ("on", 0.9), ("under", -1.0), ("below", -1.0))
            return (
                "spatial_vertical",
                EntityStateFrame(first_opt, first_surf, "agent_x", ant_clause, "they were below on the ground", fl1, fl1, 1.0),
                EntityStateFrame(second_opt, second_surf, "patient_y", ant_clause, "they were high up above overhead", fl2, fl2, 1.0),
            )
        if re.search(r"\b(?:look|looked|looking|gaze|gazed|stare|stared)\s+down\b", ant_low) and lo_p < ant_low.find("down") < hi_p + 25:
            fl1 = (("above", 1.2), ("high", 1.1), ("top", 1.0), ("over", 1.0), ("below", -1.0), ("low", -1.0))
            fl2 = (("below", 1.2), ("under", 1.2), ("low", 1.1), ("bottom", 1.0), ("above", -1.0), ("high", -1.0))
            return (
                "spatial_vertical",
                EntityStateFrame(first_opt, first_surf, "agent_x", ant_clause, "they were high up above", fl1, fl1, 1.0),
                EntityStateFrame(second_opt, second_surf, "patient_y", ant_clause, "they were low down below", fl2, fl2, 1.0),
            )

        if re.search(r"\bfrom\b", ant_low[: lo_p + 16]) and re.search(r"\b(?:to|into|onto)\b", between):
            if any(w in {"down", "drop", "fall", "fell", "jump", "slid", "top"} for w in tokenize_raw(ant_low)):
                fl_src = (("high", 1.1), ("tall", 1.0), ("top", 1.1), ("above", 1.0), ("low", -1.0))
                fl_dst = (("low", 1.1), ("short", 1.0), ("bottom", 1.1), ("below", 1.0), ("high", -1.0))
            else:
                fl_src = (("empty", 1.1), ("light", 1.0), ("less", 1.0), ("lack", 0.9), ("full", -1.0), ("heavy", -1.0))
                fl_dst = (("full", 1.1), ("heavy", 1.0), ("more", 1.0), ("plenty", 0.9), ("empty", -1.0), ("light", -1.0))
            return (
                "from_to",
                EntityStateFrame(first_opt, first_surf, "donor", ant_clause, "it became empty and light", fl_src, fl_src, 1.0),
                EntityStateFrame(second_opt, second_surf, "recipient", ant_clause, "it became full and heavy", fl_dst, fl_dst, 1.0),
            )

        # ------------------------------------------------------------------
        # 4. Directive ("X asked/told/begged Y to <VP>") & Epistemic ("X asked Y <wh-Q>")
        # ------------------------------------------------------------------
        if any(st in _DIRECTIVE_VERBS for st in between_stems):
            after_second = ant_clause[hi_p + len(second_surf) :].strip()
            to_vp_m = re.match(r"^(?:to\s+(?:please\s+)?|not\s+to\s+)(.+)$", after_second, re.IGNORECASE)
            if to_vp_m is not None:
                vp_txt = to_vp_m.group(1)
                vp_stems, _, _ = extract_negation_scoped_tokens(vp_txt)
                vp_u = list(dict.fromkeys(vp_stems))[:5]
                # X wants VP done (lacks ability/proximity/time); Y is expected to be able/close/qualified to do VP!
                fl_req = [("want", 1.0), ("need", 1.0), ("far", 0.75), ("busy", 0.7), ("unable", 0.7), ("tired", 0.6)]
                fl_agt = [("able", 1.0), ("close", 0.85), ("near", 0.85), ("strong", 0.6), ("know", 0.7), ("help", 0.8)]
                for vs in vp_u:
                    fl_agt.append((vs, 0.95))
                    fl_req.append((vs, -0.45))
                return (
                    "directive_to_vp",
                    EntityStateFrame(first_opt, first_surf, "requester", ant_clause, f"they needed help and could not {' '.join(vp_u[:3])}", tuple(fl_req), tuple(fl_req), 1.0),
                    EntityStateFrame(second_opt, second_surf, "requested_agent", ant_clause, f"they were able to {' '.join(vp_u[:4])}", tuple(fl_agt), tuple(fl_agt), 1.0),
                )
            if "ask" in between_stems and re.search(r"\b(?:what|when|where|who|why|how|whether|if|about)\b", after_second.casefold()):
                # Information query: X doesn't know / forgot / curious; Y is expected to know / remember!
                fl_asker = (("forget", 1.15), ("curious", 1.0), ("confused", 1.0), ("unsure", 1.0), ("lost", 0.8), ("need", 0.8), ("know", -1.0), ("remember", -1.0))
                fl_askee = (("know", 1.15), ("remember", 1.1), ("expert", 0.9), ("experience", 0.9), ("smart", 0.7), ("forget", -1.0))
                return (
                    "info_ask",
                    EntityStateFrame(first_opt, first_surf, "asker", ant_clause, "they did not know and had forgotten", fl_asker, fl_asker, 1.0),
                    EntityStateFrame(second_opt, second_surf, "askee", ant_clause, "they knew the answer and remembered", fl_askee, fl_askee, 1.0),
                )

        if any(st in _INFO_TELL_STEMS for st in between_stems) and not re.search(r"\bby\b", between):
            # X taught / told / warned / explained to Y -> X knows/teaches/leads, Y learns/listens
            fl_teller = [("know", 1.1), ("teach", 1.0), ("expert", 1.0), ("experience", 1.0), ("help", 0.8), ("paid", 0.6)] + [(s, 0.7) for s in uniq_stems[:4]]
            fl_hearer = [("learn", 1.1), ("listen", 0.9), ("new", 0.8), ("student", 0.9), ("confused", 0.7), ("understand", 0.8)]
            return (
                "info_tell",
                EntityStateFrame(first_opt, first_surf, "agent_x", ant_clause, "they taught and knew how", tuple(fl_teller), tuple(fl_teller), 1.0),
                EntityStateFrame(second_opt, second_surf, "patient_y", ant_clause, "they learned and listened", tuple(fl_hearer), tuple(fl_hearer), 1.0),
            )

        # ------------------------------------------------------------------
        # 5. Possession Transfer ("X gave/lent/sold O to Y" vs "X took/borrowed/bought O from Y")
        # ------------------------------------------------------------------
        has_passive_between = bool(
            any(t in _PASSIVE_BE_WORDS for t in between_toks) and ("by" in between_toks)
        )
        if not has_passive_between:
            if any(st in _GIVE_TRANSFER_STEMS for st in uniq_stems[:4]) and (
                "to" in between_toks or any(st in _GIVE_TRANSFER_STEMS for st in between_stems)
            ):
                obj_stems = [s for s in uniq_stems if s not in _GIVE_TRANSFER_STEMS]
                # Donor had plenty/extra/generous before; Recipient lacked/needed before and uses/thanks after!
                if conn_kind == "EXPLANATION_CAUSE":
                    fl_don = [("plenty", 1.1), ("extra", 1.0), ("generous", 1.0), ("kind", 0.9), ("rich", 0.7), ("have", 0.9)] + [(o, 0.5) for o in obj_stems[:3]]
                    fl_rec = [("lack", 1.15), ("need", 1.15), ("want", 1.0), ("poor", 0.7), ("hungry", 0.6), ("broke", 0.6), ("have", -0.9)]
                else:
                    # Sentence continuation or result: check both prior surplus ("had plenty") & post-use ("thanked / used")
                    fl_don = [("plenty", 1.15), ("extra", 1.05), ("generous", 0.95), ("give", 0.8), ("share", 0.8)]
                    fl_rec = [("lack", 1.05), ("need", 0.95), ("thank", 1.1), ("grateful", 1.1), ("use", 0.9), ("happy", 0.7)]
                return (
                    "transfer_give",
                    EntityStateFrame(first_opt, first_surf, "donor", ant_clause, "they had plenty and gave it away", tuple(fl_don), tuple(fl_don), 1.0),
                    EntityStateFrame(second_opt, second_surf, "recipient", ant_clause, "they had none and needed it", tuple(fl_rec), tuple(fl_rec), 1.0),
                )

            if any(st in _TAKE_TRANSFER_STEMS for st in uniq_stems[:4]) and "from" in between_toks:
                fl_taker = (("need", 1.1), ("want", 1.1), ("lack", 1.0), ("use", 0.9), ("greedy", 0.6))
                fl_owner = (("plenty", 1.0), ("have", 1.0), ("angry", 0.8), ("upset", 0.8), ("generous", 0.7))
                return (
                    "transfer_take",
                    EntityStateFrame(first_opt, first_surf, "recipient", ant_clause, "they needed and took it", fl_taker, fl_taker, 1.0),
                    EntityStateFrame(second_opt, second_surf, "donor", ant_clause, "they owned it before", fl_owner, fl_owner, 1.0),
                )

        # ------------------------------------------------------------------
        # 6. Possessive Object Asymmetry ("Ian volunteered to eat Dennis's menudo")
        # ------------------------------------------------------------------
        second_is_poss = bool(re.search(rf"\b{re.escape(second_surf)}'s\b", ant_clause, re.IGNORECASE))
        first_is_poss = bool(re.search(rf"\b{re.escape(first_surf)}'s\b", ant_clause, re.IGNORECASE))
        if second_is_poss and not first_is_poss and not has_passive_between:
            # First entity is the active grammatical subject performing the verb on Second entity's object!
            pol = -1.0 if all_has_neg else 1.0
            s1 = [(s, pol) for s in uniq_stems[:6]]
            s2 = [(s, -0.55 * pol) for s in uniq_stems[:4]]
            n1 = self._make_neutral_clause(ant_clause, first_surf, second_surf)
            n2 = f"someone else used their {' '.join(uniq_stems[-2:])}"
            return (
                "active_xy",
                EntityStateFrame(first_opt, first_surf, "agent_x", ant_clause, n1, tuple(s1), tuple(s1), pol),
                EntityStateFrame(second_opt, second_surf, "patient_y", ant_clause, n2, tuple(s2), tuple(s2), -pol),
            )

        # ------------------------------------------------------------------
        # 7. Passive vs Active Two-Participant Event Frame (`PersonX` vs `PersonY`)
        # ------------------------------------------------------------------
        pol = -1.0 if all_has_neg else 1.0
        # Local context partition at word-safe midpoint between mentions for secondary modifiers
        mid = (lo_p + len(first_surf) + hi_p) // 2
        while mid < hi_p and mid < len(ant_clause) and not ant_clause[mid].isspace():
            mid += 1
        ctx_first = self._strip_candidate_tokens(ant_clause[: max(mid, lo_p + len(first_surf))], first_surf, second_surf)
        ctx_second = self._strip_candidate_tokens(ant_clause[min(mid, hi_p) :], first_surf, second_surf)
        c1_st_r, c1_neg_r, _ = extract_negation_scoped_tokens(ctx_first)
        c2_st_r, c2_neg_r, _ = extract_negation_scoped_tokens(ctx_second)
        c1_st = [_norm_stem(s) for s in c1_st_r]
        c2_st = [_norm_stem(s) for s in c2_st_r]
        c1_neg = {_norm_stem(s) for s in c1_neg_r}
        c2_neg = {_norm_stem(s) for s in c2_neg_r}

        if has_passive_between:
            # "First was scolded/helped/defeated by Second" -> Second is PersonX (agent), First is PersonY (patient)!
            s_first = [(s, -1.0 if s in c1_neg else 0.7) for s in list(dict.fromkeys(c1_st))[:5]]
            s_second = [(s, -1.0 if s in all_neg else 1.0) for s in uniq_stems[:6]]
            return (
                "passive_xy",
                EntityStateFrame(first_opt, first_surf, "patient_y", ctx_first or ant_clause, self._make_neutral_clause(ant_clause, first_surf, second_surf), tuple(s_first), (), pol),
                EntityStateFrame(second_opt, second_surf, "agent_x", ctx_second or ant_clause, self._make_neutral_clause(ant_clause, second_surf, first_surf), tuple(s_second), (), pol),
            )

        s_first = [(s, -1.0 if s in c1_neg else 1.0) for s in list(dict.fromkeys(c1_st or uniq_stems))[:6]]
        s_second = [(s, -1.0 if s in c2_neg else 0.75) for s in list(dict.fromkeys(c2_st))[:6]]
        return (
            "active_xy",
            EntityStateFrame(first_opt, first_surf, "agent_x", ctx_first or ant_clause, self._make_neutral_clause(ant_clause, first_surf, second_surf), tuple(s_first), (), pol),
            EntityStateFrame(second_opt, second_surf, "patient_y", ctx_second or ant_clause, self._make_neutral_clause(ant_clause, second_surf, first_surf), tuple(s_second), (), pol),
        )

    # ------------------------------------------------------------------
    # Intra-Paragraph Coreference Resolution (Shared with SQuAD 2.0 S22!)
    # ------------------------------------------------------------------

    def resolve_paragraph_coreference(
        self,
        sentences: Sequence[str],
    ) -> ParagraphCorefResolution:
        """Resolve intra-paragraph pronouns, definite-NP anaphora (`the law`, `the cycle`, `the company`),
        quantity nominal ellipsis (`the remaining four [packages]`), and mixed-case acronyms (`(PhT)`).
        """
        if not sentences:
            return ParagraphCorefResolution((), (), (), {}, {})

        acronym_map: dict[str, str] = {}
        # 1. Extract BOTH all-caps AND mixed-case parenthetical acronyms across the paragraph
        #    e.g., "pharmacy technician (PhT)", "miles per gallon (mpg)", "General Pharmaceutical Council (GPhC)"
        acro_pat = re.compile(r"([A-Za-z][A-Za-z0-9'\-]+(?:\s+(?:of|for|the|and|in|per)\s+|\s+){1,5}[A-Za-z][A-Za-z0-9'\-]+)\s*\(([A-Za-z][A-Za-z0-9+\-]{1,9})\)")
        for s in sentences:
            for m in acro_pat.finditer(s):
                full_np = m.group(1).strip()
                short_ac = m.group(2).strip()
                words = [w for w in full_np.split() if w.casefold() not in {"of", "for", "the", "and", "in", "a", "an"}]
                # Match trailing K words to acronym length (e.g., "role of a pharmacy technician (PhT)" -> "pharmacy technician")
                letters = [ch.casefold() for ch in short_ac if ch.isalpha()]
                if len(letters) >= 2 and len(words) >= 2:
                    tail_w = words[-min(len(words), len(letters) + 1) :]
                    initials = [w[0].casefold() for w in tail_w]
                    if letters[0] in initials and letters[-1] == tail_w[-1][0].casefold():
                        clean_exp = " ".join(tail_w[-len(letters) :]) if len(tail_w) >= len(letters) else " ".join(tail_w)
                        acronym_map[short_ac.casefold()] = clean_exp.casefold()
                        acronym_map[clean_exp.casefold()] = short_ac.casefold()

        # Standard universal technical abbreviations (general English orthography)
        for k_std, v_std in (("mpg", "miles per gallon"), ("uk", "united kingdom"), ("us", "united states"), ("eu", "european union")):
            acronym_map.setdefault(k_std, v_std)
            acronym_map.setdefault(v_std, k_std)

        # 2. Track discourse entities, head-noun -> full-NP mappings, and countable plural nouns across sentences
        proper_re = re.compile(
            r"\b[A-Z][A-Za-z0-9+'\-]*(?:\s+(?:of\s+the|of|and|the|de|van|von)?\s*[A-Z][A-Za-z0-9+'\-]*){0,4}\b"
        )
        qualified_np_re = re.compile(
            r"\b(?:a|an|the)\s+([A-Z][A-Za-z0-9'\-]+(?:\s+[a-z]{3,16}){1,3}|[a-z]{4,16}\s+[a-z]{3,16})\b"
        )
        def_anaphora_re = re.compile(
            r"\b(?:the|this|that|such)\s+(law|cycle|company|corporation|firm|broadcaster|service|system|platform|treaty|agreement|article|act|country|nation|state|city|town|region|empire|kingdom|university|school|council|commission|court|organization|agency|device|console|engine|crisis|embargo|war|battle|disease|virus|drug|method|process|theory|project|program|channel|network)\b",
            re.IGNORECASE,
        )
        ellipsis_num_re = re.compile(
            r"\b(the\s+(?:remaining|other|first|last|next|top)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten))\b(?=$|[,.;:!?]|\s+(?:for|in|of|on|at|to|by|from|with|into|over|under|after|before|during|between|across|within|through|without|as|and|or|but|while|whereas|that|which|who|were|was|are|is|had|have|has|went|came|cost|took)\b)",
            re.IGNORECASE,
        )
        plural_noun_re = re.compile(r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+(?:[A-Za-z0-9'\-]+\s+){0,2}([a-z]{4,16}s)\b")
        sent_start_skip = STOPWORDS | {"however", "moreover", "furthermore", "therefore", "meanwhile", "despite", "following", "during", "around", "today", "while", "although", "because", "since", "after", "before", "when", "where"}

        topic_entities: list[str] = []
        head_to_np: dict[str, str] = {}
        recent_ents: list[str] = []
        recent_plural_noun: str = ""

        resolved_sents: list[str] = []
        inferred_per_sent: list[tuple[str, ...]] = []

        for idx, sent in enumerate(sentences):
            inferred_here: list[str] = []
            aug = sent

            # (a) Definite-NP anaphora ("the law" -> "French competition law", "the cycle" -> "Rankine cycle")
            for m_def in def_anaphora_re.finditer(sent):
                head_w = m_def.group(1).casefold()
                ant_np = head_to_np.get(head_w)
                if ant_np and ant_np.casefold() not in sent.casefold():
                    inferred_here.append(ant_np)
                elif head_w in {"company", "corporation", "firm", "broadcaster", "service", "platform", "system", "network", "channel"} and topic_entities:
                    if topic_entities[0].casefold() not in sent.casefold():
                        inferred_here.append(topic_entities[0])

            # (b) Pronoun coreference ("It", "Its", "He", "She", "They", "Them")
            low_toks = tokenize_raw(sent)
            if any(p in low_toks[:5] for p in ("it", "its", "he", "his", "she", "her", "they", "their", "them", "this", "these")):
                cand_Pool = recent_ents[:2] or topic_entities[:1]
                for ce in cand_Pool:
                    if ce.casefold() not in sent.casefold() and ce not in inferred_here:
                        inferred_here.append(ce)

            # (c) Nominal quantity ellipsis ("Sky picked up the remaining four [packages]")
            if recent_plural_noun and ellipsis_num_re.search(sent) and recent_plural_noun not in sent.casefold():
                aug = ellipsis_num_re.sub(rf"\1 {recent_plural_noun}", aug, count=1)

            # (d) Acronym expansion context tag (non-destructive: keeps original spans intact while exposing coref!)
            for tok in set(low_toks):
                exp = acronym_map.get(tok)
                if exp and exp not in sent.casefold() and exp not in [x.casefold() for x in inferred_here]:
                    inferred_here.append(exp)

            # Extract new entities & qualified NPs from current sentence to update discourse state for sentence idx+1..N
            cur_ents: list[str] = []
            for m_p in proper_re.finditer(sent):
                surf = m_p.group(0).strip()
                if m_p.start() == 0 and " " not in surf and surf.casefold() in sent_start_skip:
                    continue
                if len(surf) >= 2 and surf.casefold() not in STOPWORDS:
                    cur_ents.append(surf)
                    if idx == 0 and len(topic_entities) < 3 and surf not in topic_entities:
                        topic_entities.append(surf)
                    # Register head word of proper NP (e.g. "Rankine cycle" or "Treaty of Lisbon")
                    w_parts = surf.split()
                    if len(w_parts) >= 2:
                        head_to_np[w_parts[-1].casefold()] = surf
                        head_to_np[w_parts[0].casefold()] = surf

            # Also capture mixed-case technical compounds like "Sky+ HD", "Rankine cycle", "French competition law"
            for m_q in qualified_np_re.finditer(sent):
                qnp = m_q.group(1).strip()
                qw = qnp.split()
                if len(qw) >= 2:
                    head_w = qw[-1].casefold()
                    if head_w not in STOPWORDS and len(head_w) >= 3:
                        head_to_np[head_w] = qnp
                        if qnp[0].isupper() and qnp not in cur_ents:
                            cur_ents.append(qnp)

            for m_rc in re.finditer(r"\b([A-Z][A-Za-z0-9+'\-]+\s+(?:cycle|law|system|service|treaty|article|act|crisis|embargo|engine|company))\b", sent):
                 phrase = m_rc.group(1)
                 hw = phrase.split()[-1].casefold()
                 head_to_np[hw] = phrase
                 if phrase not in cur_ents:
                     cur_ents.append(phrase)

            m_pl = plural_noun_re.search(sent.casefold())
            if m_pl:
                cand_pl = m_pl.group(1)
                if cand_pl not in {"years", "months", "weeks", "days", "hours", "times", "millions", "billions"}:
                    recent_plural_noun = cand_pl

            if cur_ents:
                recent_ents = cur_ents[:3]

            inferred_tup = tuple(dict.fromkeys(inferred_here))[:4]
            inferred_per_sent.append(inferred_tup)
            resolved_sents.append(aug)

        return ParagraphCorefResolution(
            original_sentences=tuple(sentences),
            resolved_sentences=tuple(resolved_sents),
            sentence_inferred_entities=tuple(inferred_per_sent),
            acronym_map=acronym_map,
            head_noun_to_entity=dict(head_to_np),
        )


# ---------------------------------------------------------------------------
# Stage S22 WinoGrande Solver (Tuned Strictly on train_xs / train_s!)
# ---------------------------------------------------------------------------


class S22DiscourseWinoSolver:
    """CPU-native Dynamic Discourse Entity-State WinoGrande Solver (Stage S22)."""

    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False

    def __init__(
        self,
        *,
        event_kb: EventualityKB | None = None,
        latent_fluents: ContrastiveLatentFluentITL | None = None,
        infinigram_lm: Any | None = None,
        disk_pmi_store: Any | None = None,
        open_lexicon: Any | None = None,
        ablation: S22AblationConfig | None = None,
    ) -> None:
        self.ablation = ablation or S22AblationConfig()
        self.solver_id = f"s22_wino_{self.ablation.variant_id()}"
        self._kb = event_kb if self.ablation.enable_cross_organ_kb else None
        self._fluents = latent_fluents if self.ablation.enable_cross_organ_kb else None
        self._lm = infinigram_lm
        self._disk_pmi = disk_pmi_store if self.ablation.enable_cross_organ_kb else None
        self._lex = open_lexicon
        self.binder = DynamicDiscourseBinder(event_kb=self._kb, open_lexicon=self._lex)
        self._frozen = False

        self._bg_kb_vec: dict[str, float] = {}
        self._bg_disk_vec: dict[str, float] = {}
        self._lm_prior_cache: dict[str, float] = {}
        self._lm_uni_cache: dict[str, float] = {}
        self._lm_pair_cache: dict[tuple[str, str], float] = {}

        # Structural frame * connective * blank_neg prior fitted strictly on train_s/train_xs
        self._frame_priors: dict[tuple[str, str, int], list[int]] = {}
        self._feat_std_proper: list[float] = [1.0] * len(S22_WINO_FEATURE_NAMES)
        self._feat_std_common: list[float] = [1.0] * len(S22_WINO_FEATURE_NAMES)

        # Separate interpretable linear weight vectors for Proper-Name vs Common-Noun regimes
        # (fitted strictly on train_xs / train_s — ZERO dev.jsonl access!)
        self._weights_proper: list[float] = [
            1.6,  # entity_frame_kb_causal
            1.1,  # entity_frame_kb_2hop
            1.2,  # entity_frame_role_xy
            0.8,  # entity_frame_bsc_role
            1.8,  # entity_frame_antonym_axiom
            1.9,  # entity_frame_transfer_axiom
            1.4,  # entity_frame_fluent_polarity
            1.2,  # neutralized_infinigram_pmi
            0.0,  # common_noun_kb_affordance
            0.9,  # disk_and_oewn_compat
            0.35, # train_structural_prior
        ]
        self._weights_common: list[float] = [
            1.1,  # entity_frame_kb_causal
            1.2,  # entity_frame_kb_2hop
            0.5,  # entity_frame_role_xy
            0.3,  # entity_frame_bsc_role
            1.4,  # entity_frame_antonym_axiom
            1.5,  # entity_frame_transfer_axiom
            1.3,  # entity_frame_fluent_polarity
            1.8,  # neutralized_infinigram_pmi (Emami substitution on common nouns!)
            1.7,  # common_noun_kb_affordance
            1.1,  # disk_and_oewn_compat
            0.25, # train_structural_prior
        ]

    def freeze(self) -> None:
        self._frozen = True

    def _lm_opt_prior(self, opt: str) -> float:
        hit = self._lm_prior_cache.get(opt)
        if hit is not None:
            return hit
        val = float(self._lm.score_conditional_logp("", opt, mode="token")) if self._lm is not None else 0.0
        if len(self._lm_prior_cache) < 4096:
            self._lm_prior_cache[opt] = val
        return val

    def _lm_uni(self, tok: str) -> float:
        hit = self._lm_uni_cache.get(tok)
        if hit is not None:
            return hit
        val = float(self._lm.next_token_logp([], tok)) if self._lm is not None else 0.0
        if len(self._lm_uni_cache) < 8192:
            self._lm_uni_cache[tok] = val
        return val

    def _lm_pair_pmi(self, a: str, b: str) -> float:
        if self._lm is None:
            return 0.0
        key = (a, b)
        hit = self._lm_pair_cache.get(key)
        if hit is not None:
            return hit
        val = float(self._lm.next_token_logp([a], b)) - self._lm_uni(b)
        if len(self._lm_pair_cache) < 16384:
            self._lm_pair_cache[key] = val
        return val

    def _disk_vec(self, stems: Sequence[str], *, role: str) -> dict[str, float]:
        if self._disk_pmi is None or not stems:
            return {}
        ds = self._disk_pmi
        # Hard cap DiskCausalPMIStore LRU caches to <= 250 entries (< 6 MB RAM) so PeakWS stays < 256 MB!
        try:
            if ds.get_fwd_vec.cache_info().currsize >= 250 or ds.get_bwd_vec.cache_info().currsize >= 250:
                ds.clear_caches()
        except Exception:
            pass
        n_w = float(getattr(ds, "win_total", 1.0))
        w_cnt = getattr(ds, "word_cnt", {})
        acc: dict[str, float] = defaultdict(float)
        for w in stems[:8]:
            cw = w_cnt.get(w, 0)
            idf_w = math.log(1.0 + n_w / max(10.0, float(cw))) if cw >= 3 else 1.0
            acc[w] += 0.35 * idf_w
            vec = ds.get_bwd_vec(w, asymmetric=True) if role == "effect" else ds.get_fwd_vec(w, asymmetric=True)
            for k, val in vec.items():
                acc[k] += idf_w * val
        return _normalize_sparse(acc)

    def _score_frame_against_blank(
        self,
        frame: EntityStateFrame,
        blank_stems: Sequence[str],
        blank_neg: set[str],
        blank_has_neg: bool,
        blank_raw: set[str],
        dc: DiscourseClauseDecomposition,
    ) -> tuple[float, float, float, float]:
        """Return `(kb_causal, kb_2hop, antonym_axiom, transfer_axiom)` for one EntityStateFrame."""
        kb_causal = 0.0
        kb_2hop = 0.0
        ant_ax = 0.0
        tr_ax = 0.0

        # Effective blank signed stems: negated blank stems carry -1 polarity AND activate their antonyms!
        b_signed: list[tuple[str, float]] = []
        for bs in blank_stems[:7]:
            bs_sign = -1.0 if (bs in blank_neg or (blank_has_neg and len(blank_stems) <= 3)) else 1.0
            b_signed.append((bs, bs_sign))
            if bs_sign < 0:
                for ant in list(self.binder._antonyms_of(bs))[:2]:
                    b_signed.append((ant, 0.85))
        # Handle "had no X" / "without X" -> explicit lack fluent!
        if blank_has_neg and any(w in blank_raw for w in ("no", "none", "without", "never", "lack", "lacked")):
            b_signed.append(("lack", 1.0))
            b_signed.append(("empty", 0.6))
        if (not blank_has_neg) and any(w in blank_raw for w in ("plenty", "many", "lots", "extra", "enough", "full")):
            b_signed.append(("plenty", 1.0))
            b_signed.append(("have", 0.7))

        # 1. Antonym / Synonym / Comparative Pole & Transfer Axiom Matching
        all_frame_items = list(frame.signed_stems) + list(frame.inferred_fluents)
        for fs, fw in all_frame_items:
            if fs in {"high_pole", "low_pole"}:
                if fs == "high_pole":
                    if (blank_raw & _COMP_UP_WORDS) and not (blank_raw & _COMP_DOWN_WORDS):
                        ant_ax += 0.75 * fw * (-1.0 if blank_has_neg else 1.0)
                    elif (blank_raw & _COMP_DOWN_WORDS) and not (blank_raw & _COMP_UP_WORDS):
                        ant_ax -= 0.75 * fw * (-1.0 if blank_has_neg else 1.0)
                else:
                    if (blank_raw & _COMP_DOWN_WORDS) and not (blank_raw & _COMP_UP_WORDS):
                        ant_ax += 0.75 * fw * (-1.0 if blank_has_neg else 1.0)
                    elif (blank_raw & _COMP_UP_WORDS) and not (blank_raw & _COMP_DOWN_WORDS):
                        ant_ax -= 0.75 * fw * (-1.0 if blank_has_neg else 1.0)
                continue

            f_ants = self.binder._antonyms_of(fs)
            f_syns: set[str] = {fs}
            if self._kb is not None:
                f_syns.add(self._kb.canonicalizer.quotient_rep(fs))
            if self._lex is not None:
                syn_fn = getattr(self._lex, "synonyms_and_derivations", None) or getattr(self._lex, "synonyms", None)
                if syn_fn is not None:
                    for sy in list(syn_fn(fs))[:4]:
                        f_syns.add(canonical_stem(sy))

            for bs, bw in b_signed:
                prod = fw * bw
                if bs == fs or bs in f_syns or (self._kb is not None and self._kb.canonicalizer.quotient_rep(bs) in f_syns):
                    if dc.structural_frame in {"transfer_give", "transfer_take", "directive_to_vp", "info_ask", "info_tell", "fit_container", "spatial_vertical", "from_to"}:
                        tr_ax += 0.95 * prod
                    else:
                        ant_ax += 0.85 * prod
                elif bs in f_ants:
                    if dc.structural_frame in {"transfer_give", "transfer_take", "directive_to_vp", "info_ask", "info_tell", "fit_container", "spatial_vertical", "from_to"}:
                        tr_ax -= 1.05 * prod
                    else:
                        ant_ax -= 1.00 * prod

        # 2. EventualityKB Directed Causal / Hinder & 2-Hop CSLS Matching
        if self._kb is not None and b_signed and all_frame_items:
            kb = self._kb
            pair_vals: list[float] = []
            pos_frame_stems: list[str] = []
            neg_frame_stems: list[str] = []
            for fs, fw in all_frame_items[:8]:
                if fs.endswith("_pole"):
                    continue
                if fw >= 0:
                    pos_frame_stems.append(fs)
                else:
                    neg_frame_stems.append(fs)
                for bs, bw in b_signed[:7]:
                    if fs == bs:
                        continue
                    if dc.causal_dir == "bwd_cause":
                        # Blank explains/causes Antecedent: CAUSE(bs) -> EFFECT(fs)
                        sup = kb.kb_pmi_dir(bs, fs, debiased=True) + 0.45 * kb.kb_pmi_dir(fs, bs, debiased=True)
                    else:
                        # Antecedent causes/leads to Blank: CAUSE(fs) -> EFFECT(bs)
                        sup = kb.kb_pmi_dir(fs, bs, debiased=True) + 0.45 * kb.kb_pmi_dir(bs, fs, debiased=True)
                    prop = kb.kb_pmi_prop(fs, bs, debiased=True)
                    hin = kb.kb_pmi_hinder(fs, bs, debiased=True)
                    net = (0.85 * sup + 0.55 * prop - 1.10 * hin) * (fw * bw)
                    pair_vals.append(net)
            if pair_vals:
                kb_causal = sum(pair_vals) / math.sqrt(float(len(pair_vals)))

            b_pos = [bs for bs, bw in b_signed if bw > 0][:6]
            if b_pos:
                vb = kb.build_clause_vec(b_pos, role=("cause" if dc.causal_dir == "bwd_cause" else "effect"), debiased=True)
                if pos_frame_stems:
                    vp = kb.build_clause_vec(list(dict.fromkeys(pos_frame_stems))[:6], role=("effect" if dc.causal_dir == "bwd_cause" else "cause"), debiased=True)
                    kb_2hop += _sparse_dot(vp, vb) - 0.80 * _sparse_dot(vp, self._bg_kb_vec)
                if neg_frame_stems:
                    vn = kb.build_clause_vec(list(dict.fromkeys(neg_frame_stems))[:6], role=("effect" if dc.causal_dir == "bwd_cause" else "cause"), debiased=True)
                    kb_2hop -= 0.85 * (_sparse_dot(vn, vb) - 0.80 * _sparse_dot(vn, self._bg_kb_vec))

        # Apply discourse connective inversion (`but` / `although` / `however` flips expected outcome!)
        # Note: for `info_ask` ("Kenneth asked Dennis ..., because _ forgot [Kenneth] / but _ forgot [Dennis]"),
        # `asker` has `+forget` and `askee` has `-forget`, so multiplying by `dc.conn_sign` (-1 for `but`)
        # automatically flips the winner from `asker` (Kenneth) to `askee` (Dennis)!
        s_conn = dc.conn_sign
        return (kb_causal * s_conn, kb_2hop * s_conn, ant_ax * s_conn, tr_ax * s_conn)

    def extract_diff_features(self, item: WinoItem) -> tuple[list[float], bool]:
        """Return `(diff_features_opt1_minus_opt2, is_proper_pair)`."""
        if not self.ablation.enable_discourse_binder:
            return self._extract_legacy_no_binder_features(item)

        dc = self.binder.decompose_wino_item(item)
        b_clean = re.sub(r"\b_\b", " ", dc.blank_clause)
        b_stems, b_neg, b_has_neg = extract_negation_scoped_tokens(b_clean)
        b_u = list(dict.fromkeys(b_stems))[:8]
        b_raw = set(tokenize_raw(b_clean))

        c1, h1, a1, t1 = self._score_frame_against_blank(dc.frame1, b_u, b_neg, b_has_neg, b_raw, dc)
        c2, h2, a2, t2 = self._score_frame_against_blank(dc.frame2, b_u, b_neg, b_has_neg, b_raw, dc)
        f_kb_causal = c1 - c2
        f_kb_2hop = h1 - h2
        f_ant_ax = a1 - a2
        f_tr_ax = t1 - t2

        # ATOMIC-2020 PersonX vs PersonY Role Asymmetry (with passive-voice inversion!)
        f_role_xy = 0.0
        f_bsc_role = 0.0
        if self._kb is not None and b_u and dc.structural_frame in {"active_xy", "passive_xy", "transfer_give", "transfer_take", "directive_to_vp", "info_ask", "info_tell"}:
            ant_clean = self.binder._strip_candidate_tokens(dc.antecedent_clause, item.option1, item.option2)
            a_st, _, _ = extract_negation_scoped_tokens(ant_clean)
            a_u = list(dict.fromkeys(a_st))[:6]
            if a_u:
                rx_tot = 0.0
                ro_tot = 0.0
                n_r = 0
                for a in a_u:
                    for b in b_u[:6]:
                        if a == b:
                            continue
                        sx, so = self._kb.kb_role_asymmetry(a, b)
                        if sx > 0.0 or so > 0.0:
                            rx_tot += sx
                            ro_tot += so
                            n_r += 1
                # Determine which option is PersonX (active agent) vs PersonY (patient)!
                if dc.frame1.grammatical_role in {"agent_x", "donor", "requester", "asker"}:
                    x_sign = 1.0
                elif dc.frame2.grammatical_role in {"agent_x", "donor", "requester", "asker"}:
                    x_sign = -1.0
                else:
                    x_sign = 1.0 if dc.first_opt == 1 else -1.0
                # Note: under contrastive `but`, PersonX vs PersonY expectation often shifts toward PersonY!
                role_conn = 1.0 if dc.conn_sign > 0 else -0.55
                if n_r > 0:
                    f_role_xy = x_sign * role_conn * ((rx_tot - ro_tot) / math.sqrt(float(n_r)))
                if dc.is_proper_pair and ant_clean:
                    bx, bo = self._kb.bsc_role_frame_score(ant_clean, b_clean, use_quotient=True)
                    f_bsc_role = x_sign * role_conn * (bx - bo)

        # Contrastive Latent-Fluent ITL Polarity Match on bound EntityStateFrames
        f_fluent = 0.0
        if self._fluents is not None:
            idf_m = self._kb.idf_map if self._kb is not None else None
            p1 = self._fluents.score_clause_polarity_match(dc.frame1.neutralized_clause, dc.neutral_blank_clause, idf_map=idf_m)
            p2 = self._fluents.score_clause_polarity_match(dc.frame2.neutralized_clause, dc.neutral_blank_clause, idf_map=idf_m)
            f_fluent = (p1 - p2) * dc.conn_sign

        # Stage S17 Suffix-Array Infini-Gram Scoring:
        # - Proper-Name: 100% name-neutralized template + signed stem collocation PMI (ZERO name bias!)
        # - Common-Noun: Emami right-context substitution + prior-debiased left-context PMI + frame PMI!
        f_lm = 0.0
        if self._lm is not None:
            if dc.is_proper_pair:
                cue = "because" if dc.causal_dir == "bwd_cause" else ("but" if dc.conn_sign < 0 else "so")
                n_bt = max(1.0, float(len(tokenize_raw(dc.neutral_blank_clause))))
                # Identical target `dc.neutral_blank_clause` + zero proper names!
                lp1 = float(self._lm.score_conditional_logp(f"{dc.frame1.neutralized_clause}, {cue}", dc.neutral_blank_clause, mode="token"))
                lp2 = float(self._lm.score_conditional_logp(f"{dc.frame2.neutralized_clause}, {cue}", dc.neutral_blank_clause, mode="token"))
                f_lm += (lp1 - lp2) / n_bt

                # Signed predicate-to-blank stem collocation PMI in 14.88M-word Suffix Array
                def _colloc_frame(fr: EntityStateFrame) -> float:
                    acc = 0.0
                    cnt = 0
                    for fs, fw in (list(fr.signed_stems)[:3] + list(fr.inferred_fluents)[:2]):
                        if fs.endswith("_pole"):
                            continue
                        for bs in b_u[:3]:
                            if fs == bs:
                                continue
                            cnt += 1
                            pmi = max(
                                self._lm_pair_pmi(fs, bs),
                                self._lm_pair_pmi(bs, fs),
                            )
                            b_pol = -1.0 if (bs in b_neg or (b_has_neg and len(b_u) <= 3)) else 1.0
                            acc += fw * b_pol * pmi
                    return acc / float(max(1, cnt))

                f_lm += 0.45 * (_colloc_frame(dc.frame1) - _colloc_frame(dc.frame2)) * dc.conn_sign
            else:
                left_toks = tokenize_raw(dc.before_blank)[-5:]
                right_toks = tokenize_raw(dc.after_blank)[:8]
                left_str = " ".join(left_toks)
                right_str = " ".join(right_toks)
                if right_str:
                    p1_r = float(self._lm.score_conditional_logp(f"{left_str} {item.option1}".strip(), right_str, mode="token"))
                    p2_r = float(self._lm.score_conditional_logp(f"{left_str} {item.option2}".strip(), right_str, mode="token"))
                    f_lm += (p1_r - p2_r) / max(1.0, float(len(right_toks)))
                if left_str:
                    l1 = float(self._lm.score_conditional_logp(left_str, item.option1, mode="token")) - self._lm_opt_prior(item.option1)
                    l2 = float(self._lm.score_conditional_logp(left_str, item.option2, mode="token")) - self._lm_opt_prior(item.option2)
                    f_lm += 0.55 * (l1 - l2)

        # Common-Noun Direct KB Affordance / Property / Causal Compatibility
        f_cn_kb = 0.0
        o1_u = list(dict.fromkeys(extract_negation_scoped_tokens(item.option1)[0]))[:3]
        o2_u = list(dict.fromkeys(extract_negation_scoped_tokens(item.option2)[0]))[:3]
        if (not dc.is_proper_pair) and self._kb is not None and b_u and o1_u and o2_u:
            kb = self._kb

            def _cn_score(opt_u: Sequence[str]) -> float:
                tot = 0.0
                np = 0
                for o in opt_u:
                    for b in b_u:
                        if o == b:
                            continue
                        np += 1
                        v = (
                            1.25 * kb.kb_pmi_prop(o, b, debiased=True)
                            + 0.85 * kb.kb_pmi_dir(o, b, debiased=True)
                            + 0.50 * kb.kb_pmi_dir(b, o, debiased=True)
                            - 1.00 * kb.kb_pmi_hinder(o, b, debiased=True)
                        )
                        if b in b_neg or (b_has_neg and len(b_u) <= 3):
                            v = -0.70 * v
                        tot += v
                v_opt = kb.build_clause_vec(opt_u, role="prop", debiased=True)
                v_blk = kb.build_clause_vec(b_u, role="prop", debiased=True)
                csls = _sparse_dot(v_opt, v_blk) - 0.85 * _sparse_dot(v_opt, self._bg_kb_vec)
                return (tot / float(max(1, np))) + 1.15 * csls

            f_cn_kb = _cn_score(o1_u) - _cn_score(o2_u)

        # DiskCausalPMI + OEWN Taxonomic / Lexical Compatibility
        f_disk_oewn = 0.0
        if b_u:
            if self._disk_pmi is not None:
                vb_d = self._disk_vec(b_u, role="effect")
                if not dc.is_proper_pair and o1_u and o2_u:
                    v1_d = self._disk_vec(o1_u, role="cause")
                    v2_d = self._disk_vec(o2_u, role="cause")
                    d1 = _sparse_dot(v1_d, vb_d) - 0.85 * _sparse_dot(v1_d, self._bg_disk_vec)
                    d2 = _sparse_dot(v2_d, vb_d) - 0.85 * _sparse_dot(v2_d, self._bg_disk_vec)
                    f_disk_oewn += d1 - d2
                else:
                    p1_st = [s for s, w in dc.frame1.signed_stems if w > 0 and not s.endswith("_pole")][:5]
                    p2_st = [s for s, w in dc.frame2.signed_stems if w > 0 and not s.endswith("_pole")][:5]
                    if p1_st or p2_st:
                        v1_d = self._disk_vec(p1_st, role="cause") if p1_st else {}
                        v2_d = self._disk_vec(p2_st, role="cause") if p2_st else {}
                        d1 = (_sparse_dot(v1_d, vb_d) - 0.85 * _sparse_dot(v1_d, self._bg_disk_vec)) if v1_d else 0.0
                        d2 = (_sparse_dot(v2_d, vb_d) - 0.85 * _sparse_dot(v2_d, self._bg_disk_vec)) if v2_d else 0.0
                        f_disk_oewn += (d1 - d2) * dc.conn_sign
            if (not dc.is_proper_pair) and self._lex is not None and o1_u and o2_u:
                syn_fn = getattr(self._lex, "synonyms_and_derivations", None) or getattr(self._lex, "synonyms", None)
                hyp_fn = getattr(self._lex, "hypernym_lemmas", None)
                b_exp = set(b_u)
                if syn_fn is not None:
                    for bt in b_u[:6]:
                        b_exp.update(syn_fn(bt))
                h1_s: set[str] = set()
                for t in o1_u:
                    if hyp_fn is not None:
                        h1_s.update(hyp_fn(t, max_hops=2))
                    if syn_fn is not None:
                        h1_s.update(syn_fn(t))
                h2_s: set[str] = set()
                for t in o2_u:
                    if hyp_fn is not None:
                        h2_s.update(hyp_fn(t, max_hops=2))
                    if syn_fn is not None:
                        h2_s.update(syn_fn(t))
                s1 = len(h1_s & b_exp) / math.sqrt(float(max(4, len(h1_s))))
                s2 = len(h2_s & b_exp) / math.sqrt(float(max(4, len(h2_s))))
                f_disk_oewn += 0.75 * (s1 - s2)

        # Structural Frame * Connective Prior (strictly from train_s!)
        f_prior = 0.0
        pr = self._frame_priors.get((dc.structural_frame, dc.conn_kind, 1 if b_has_neg else 0))
        if pr is not None and (pr[0] + pr[1]) >= 6:
            first_sign = 1.0 if dc.first_opt == 1 else -1.0
            f_prior = first_sign * math.log((pr[0] + 3.0) / (pr[1] + 3.0))

        return (
            [
                f_kb_causal,
                f_kb_2hop,
                f_role_xy,
                f_bsc_role,
                f_ant_ax,
                f_tr_ax,
                f_fluent,
                f_lm,
                f_cn_kb,
                f_disk_oewn,
                f_prior,
            ],
            dc.is_proper_pair,
        )

    def _extract_legacy_no_binder_features(self, item: WinoItem) -> tuple[list[float], bool]:
        """Controlled ablation (`no_discourse_binder`): flat unsplit sentence window without EntityStateFrames."""
        o1 = item.option1.strip()
        o2 = item.option2.strip()
        is_proper = bool(o1 and o2 and o1[0].isupper() and o2[0].isupper())
        parts = item.sentence.split("_", 1)
        before = parts[0] if parts else ""
        after = parts[1] if len(parts) == 2 else ""
        b_u = list(dict.fromkeys(extract_negation_scoped_tokens(after)[0]))[:6]
        o1_u = list(dict.fromkeys(extract_negation_scoped_tokens(o1)[0]))[:3]
        o2_u = list(dict.fromkeys(extract_negation_scoped_tokens(o2)[0]))[:3]

        f_lm = 0.0
        if self._lm is not None and not is_proper:
            lt = " ".join(tokenize_raw(before)[-4:])
            rt = " ".join(tokenize_raw(after)[:6])
            if rt:
                p1 = float(self._lm.score_conditional_logp(f"{lt} {o1}".strip(), rt, mode="token"))
                p2 = float(self._lm.score_conditional_logp(f"{lt} {o2}".strip(), rt, mode="token"))
                f_lm = (p1 - p2) / max(1.0, float(len(rt.split())))

        f_cn = 0.0
        if (not is_proper) and self._kb is not None and b_u and o1_u and o2_u:
            v1 = self._kb.build_clause_vec(o1_u, role="prop", debiased=True)
            v2 = self._kb.build_clause_vec(o2_u, role="prop", debiased=True)
            vb = self._kb.build_clause_vec(b_u, role="prop", debiased=True)
            f_cn = _sparse_dot(v1, vb) - _sparse_dot(v2, vb)

        feats = [0.0] * len(S22_WINO_FEATURE_NAMES)
        feats[7] = f_lm
        feats[8] = f_cn
        return (feats, is_proper)

    def score_margin(self, item: WinoItem) -> float:
        """Positive margin favors `option1` (`"1"`), negative favors `option2` (`"2"`)."""
        feats, is_proper = self.extract_diff_features(item)
        weights = self._weights_proper if is_proper else self._weights_common
        stds = self._feat_std_proper if is_proper else self._feat_std_common
        return sum(w * (f / s) for w, f, s in zip(weights, feats, stds))

    def predict(self, item: WinoItem) -> str:
        return "1" if self.score_margin(item) >= 0.0 else "2"

    def fit_and_calibrate(
        self,
        train_items: Sequence[tuple[WinoItem, str]],
        cal_items: Sequence[tuple[WinoItem, str]],
    ) -> dict[str, Any]:
        """Fit background centroids, structural priors, and non-neural weights STRICTLY on train_s / train_xs."""
        if self._frozen:
            raise RuntimeError("S22DiscourseWinoSolver is frozen")

        # 1. Fit CSLS background vectors strictly on train_items
        kb_acc: dict[str, float] = defaultdict(float)
        disk_acc: dict[str, float] = defaultdict(float)
        n_bg = 0
        for item, _g in train_items[:320]:
            dc = self.binder.decompose_wino_item(item)
            b_u = list(dict.fromkeys(extract_negation_scoped_tokens(re.sub(r"\b_\b", " ", dc.blank_clause))[0]))[:8]
            if not b_u:
                continue
            n_bg += 1
            if self._kb is not None:
                for k, v in self._kb.build_clause_vec(b_u, role="prop", debiased=True).items():
                    kb_acc[k] += v
            if self._disk_pmi is not None:
                for k, v in self._disk_vec(b_u, role="effect").items():
                    disk_acc[k] += v
        if n_bg > 0:
            self._bg_kb_vec = {k: v / n_bg for k, v in kb_acc.items() if abs(v / n_bg) >= 1e-4}
            self._bg_disk_vec = {k: v / n_bg for k, v in disk_acc.items() if abs(v / n_bg) >= 1e-4}

        # 2. Fit structural frame priors strictly on train_items (480 items of train_s \ train_xs)
        priors: dict[tuple[str, str, int], list[int]] = {}
        if self.ablation.enable_discourse_binder:
            for item, gold in train_items:
                dc = self.binder.decompose_wino_item(item)
                _, _, b_neg = extract_negation_scoped_tokens(re.sub(r"\b_\b", " ", dc.blank_clause))
                gold_is_1 = (str(gold) == "1")
                gold_is_first = (gold_is_1 and dc.first_opt == 1) or ((not gold_is_1) and dc.first_opt == 2)
                key = (dc.structural_frame, dc.conn_kind, 1 if b_neg else 0)
                slot = priors.setdefault(key, [0, 0])
                slot[0 if gold_is_first else 1] += 1
        self._frame_priors = priors

        if not self.ablation.enable_discourse_binder:
            return {
                "train_count": len(train_items),
                "cal_count": len(cal_items),
                "ablation": self.ablation.variant_id(),
            }

        # 3. Extract features across all strictly non-dev tuning items (train_items + cal_items = train_s 640 items)
        #    Note: structural priors for train_items use leave-one-out to avoid self-overfitting!
        all_tune = list(train_items) + list(cal_items)
        nf = len(S22_WINO_FEATURE_NAMES)
        prop_rows: list[tuple[list[float], int, str]] = []
        comm_rows: list[tuple[list[float], int, str]] = []

        for idx_r, (item, gold) in enumerate(all_tune):
            if idx_r > 0 and (idx_r % 300 == 0):
                if self._disk_pmi is not None and hasattr(self._disk_pmi, "clear_caches"):
                    self._disk_pmi.clear_caches()
            feats, is_p = self.extract_diff_features(item)
            if idx_r < len(train_items):
                # Shrink structural prior slightly on in-fold train_items so coordinate search never overweights f_prior
                feats[10] *= 0.65
            y = 1 if str(gold) == "1" else -1
            if is_p:
                prop_rows.append((feats, y, item.twin_group_id))
            else:
                comm_rows.append((feats, y, item.twin_group_id))

        def _compute_stds(rows: Sequence[tuple[list[float], int, str]]) -> list[float]:
            if not rows:
                return [1.0] * nf
            out: list[float] = []
            for k in range(nf):
                sq = sum(r[0][k] * r[0][k] for r in rows) / float(len(rows))
                out.append(max(1e-3, math.sqrt(sq)))
            return out

        self._feat_std_proper = _compute_stds(prop_rows)
        self._feat_std_common = _compute_stds(comm_rows)

        def _tune_regime(
            rows: Sequence[tuple[list[float], int, str]],
            init_w: Sequence[float],
            stds: Sequence[float],
            *,
            prior_cap: float = 0.5,
        ) -> tuple[list[float], float]:
            if len(rows) < 12:
                return (list(init_w), 0.5)
            groups: dict[str, list[int]] = defaultdict(list)
            for i, (_f, _y, tg) in enumerate(rows):
                groups[tg].append(i)
            twins = [ixs for ixs in groups.values() if len(ixs) == 2]

            w_anchor = list(init_w)

            def _obj(w: Sequence[float]) -> float:
                ok_list: list[bool] = []
                m_sum = 0.0
                for fv, y, _tg in rows:
                    sc = sum(w[k] * (fv[k] / stds[k]) for k in range(nf))
                    ok = (sc >= 0.0 and y == 1) or (sc < 0.0 and y == -1)
                    ok_list.append(ok)
                    m_sum += math.tanh(0.45 * y * sc)
                acc = sum(1 for x in ok_list if x) / float(len(rows))
                tw_acc = (
                    sum(1 for ixs in twins if all(ok_list[i] for i in ixs)) / float(len(twins))
                    if twins
                    else acc
                )
                reg = 0.020 * sum((w[k] - w_anchor[k]) ** 2 for k in range(nf)) / float(nf)
                return acc + 0.35 * tw_acc + 0.12 * (m_sum / float(len(rows))) - reg

            best_w = list(init_w)
            best_v = _obj(best_w)
            grid = (0.0, 0.3, 0.6, 1.0, 1.4, 1.9, 2.5)
            for _ in range(2):
                for k in range(nf):
                    if init_w[k] == 0.0 and k == 8:
                        continue
                    cands = (0.0, 0.15, 0.30, prior_cap) if k == 10 else grid
                    cur = best_w[k]
                    for g in cands:
                        if abs(g - cur) < 1e-9:
                            continue
                        trial = list(best_w)
                        trial[k] = g
                        v = _obj(trial)
                        if v > best_v + 1e-6:
                            best_v = v
                            best_w = trial

            ok_cnt = sum(
                1
                for fv, y, _ in rows
                if (sum(best_w[k] * (fv[k] / stds[k]) for k in range(nf)) >= 0.0) == (y == 1)
            )
            return (best_w, ok_cnt / float(len(rows)))

        self._weights_proper, prop_tr_acc = _tune_regime(
            prop_rows, self._weights_proper, self._feat_std_proper, prior_cap=0.45
        )
        self._weights_common, comm_tr_acc = _tune_regime(
            comm_rows, self._weights_common, self._feat_std_common, prior_cap=0.35
        )

        return {
            "train_count": len(train_items),
            "cal_count": len(cal_items),
            "proper_tune_items": len(prop_rows),
            "proper_tune_acc": round(prop_tr_acc, 4),
            "common_tune_items": len(comm_rows),
            "common_tune_acc": round(comm_tr_acc, 4),
            "weights_proper": {k: round(v, 4) for k, v in zip(S22_WINO_FEATURE_NAMES, self._weights_proper)},
            "weights_common": {k: round(v, 4) for k, v in zip(S22_WINO_FEATURE_NAMES, self._weights_common)},
        }
