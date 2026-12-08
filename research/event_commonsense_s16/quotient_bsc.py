"""Quotient Eventuality Canonicalizer & 10,240-Bit BSC Event-Frame Encoder (Stage S16).

Uses Mirror 7's native 10,240-bit Binary Spatter Code (BSC) algebra and deferred-rebuild
``QuotientEGraph`` from ``mirror_crystal.quotient_egraph_resonator`` so semantically
equivalent event phrasings map to aligned Quotient E-classes and high-similarity 10,240-bit
hypervectors even under low surface lexical overlap.

Pure Python 3.11+ stdlib + Mirror 7 ``mirror_crystal.quotient_egraph_resonator`` ONLY.
"""
from __future__ import annotations

from collections import defaultdict
import re
from typing import Iterable, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    D_UNIFIED,
    QuotientEGraph,
    UNIFIED_MASK,
    bind10240,
    hamming_distance10240,
    hamming_sim10240,
    hv10240_of,
    permute10240,
)

_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[0-9]+")

# Grammatical English function words / placeholders (strictly non-domain stopwords)
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "did", "do", "does", "doing", "done", "for", "from", "get", "gets", "getting",
        "got", "had", "has", "have", "having", "he", "her", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "may", "me", "might", "my", "myself", "of", "on", "onto", "or", "our",
        "ours", "personx", "persony", "personz", "personx's", "persony's", "personz's",
        "she", "should", "so", "some", "someone", "something", "than", "that", "the",
        "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
        "those", "to", "too", "us", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "whose", "why", "will", "with", "would", "you",
        "your", "yours", "yourself", "about", "also", "am", "because", "been", "but",
        "here", "now", "one", "other", "out", "over", "own", "s", "t", "up", "well",
    }
)

# Purely grammatical English negation markers (invert predicate polarity!)
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor",
        "without", "cannot", "can't", "cant", "don't", "dont", "doesn't", "doesnt",
        "didn't", "didnt", "won't", "wont", "wouldn't", "wouldnt", "couldn't", "couldnt",
        "shouldn't", "shouldnt", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
        "weren't", "werent", "haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt",
        "unable", "fail", "failed", "fails", "failing", "refuse", "refused", "refuses",
        "lack", "lacks", "lacked", "lacking", "stop", "stopped", "prevent", "prevented",
        "avoid", "avoided", "less", "fewer", "hardly", "barely", "rarely", "seldom",
    }
)

# Purely grammatical English irregular verb/noun morphological table (general English)
_IRREGULAR_LEMMAS: dict[str, str] = {
    "ran": "run", "running": "run", "went": "go", "gone": "go", "going": "go",
    "ate": "eat", "eaten": "eat", "drank": "drink", "drunk": "drink",
    "broke": "break", "broken": "break", "fell": "fall", "fallen": "fall",
    "flew": "fly", "flown": "fly", "grew": "grow", "grown": "grow",
    "knew": "know", "known": "know", "saw": "see", "seen": "see",
    "took": "take", "taken": "take", "gave": "give", "given": "give",
    "made": "make", "built": "build", "bought": "buy", "brought": "bring",
    "caught": "catch", "taught": "teach", "thought": "think", "fought": "fight",
    "found": "find", "lost": "lose", "won": "win", "paid": "pay", "said": "say",
    "sold": "sell", "told": "tell", "sent": "send", "spent": "spend", "lent": "lend",
    "slept": "sleep", "kept": "keep", "left": "leave", "felt": "feel", "met": "meet",
    "sat": "sit", "stood": "stand", "understood": "understand", "held": "hold",
    "heard": "hear", "read": "read", "led": "lead", "fed": "feed", "bled": "bleed",
    "woke": "wake", "woken": "wake", "wore": "wear", "worn": "wear",
    "tore": "tear", "torn": "tear", "swore": "swear", "sworn": "swear",
    "drove": "drive", "driven": "drive", "rode": "ride", "ridden": "ride",
    "wrote": "write", "written": "write", "rose": "rise", "risen": "rise",
    "chose": "choose", "chosen": "choose", "froze": "freeze", "frozen": "freeze",
    "spoke": "speak", "spoken": "speak", "stole": "steal", "stolen": "steal",
    "began": "begin", "begun": "begin", "sang": "sing", "sung": "sing",
    "sank": "sink", "sunk": "sink", "swam": "swim", "swum": "swim",
    "rang": "ring", "rung": "ring", "hid": "hide", "hidden": "hide",
    "bit": "bite", "bitten": "bite", "lit": "light", "shot": "shoot",
    "slid": "slide", "threw": "throw", "thrown": "throw", "blew": "blow", "blown": "blow",
    "drew": "draw", "drawn": "draw", "forgave": "forgive", "forgiven": "forgive",
    "forgot": "forget", "forgotten": "forget", "hurt": "hurt", "cut": "cut",
    "hit": "hit", "put": "put", "shut": "shut", "set": "set", "let": "let",
    "children": "child", "men": "man", "women": "woman", "people": "person",
    "feet": "foot", "teeth": "tooth", "mice": "mouse", "geese": "goose",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "larger": "large", "largest": "large", "bigger": "big", "biggest": "big",
    "smaller": "small", "smallest": "small", "taller": "tall", "tallest": "tall",
    "shorter": "short", "shortest": "short", "longer": "long", "longest": "long",
    "faster": "fast", "fastest": "fast", "slower": "slow", "slowest": "slow",
    "heavier": "heavy", "heaviest": "heavy", "lighter": "light", "lightest": "light",
    "hotter": "hot", "hottest": "hot", "colder": "cold", "coldest": "cold",
    "warmer": "warm", "warmest": "warm", "cooler": "cool", "coolest": "cool",
    "older": "old", "oldest": "old", "younger": "young", "youngest": "young",
    "stronger": "strong", "strongest": "strong", "weaker": "weak", "weakest": "weak",
    "harder": "hard", "hardest": "hard", "easier": "easy", "easiest": "easy",
    "higher": "high", "highest": "high", "lower": "low", "lowest": "low",
    "wider": "wide", "widest": "wide", "narrower": "narrow", "narrowest": "narrow",
    "thicker": "thick", "thickest": "thick", "thinner": "thin", "thinnest": "thin",
    "fuller": "full", "fullest": "full", "emptier": "empty", "emptiest": "empty",
    "cleaner": "clean", "cleanest": "clean", "dirtier": "dirty", "dirtiest": "dirty",
    "richer": "rich", "richest": "rich", "poorer": "poor", "poorest": "poor",
    "brighter": "bright", "brightest": "bright", "darker": "dark", "darkest": "dark",
    "louder": "loud", "loudest": "loud", "quieter": "quiet", "quietest": "quiet",
    "happier": "happy", "happiest": "happy", "sadder": "sad", "saddest": "sad",
    "angrier": "angry", "angriest": "angry", "safer": "safe", "safest": "safe",
    "cheaper": "cheap", "cheapest": "cheap", "deeper": "deep", "deepest": "deep",
    "closer": "close", "closest": "close", "farther": "far", "further": "far",
    "sooner": "soon", "earlier": "early", "later": "late", "newer": "new",
    "sharper": "sharp", "duller": "dull", "softer": "soft", "wetter": "wet", "drier": "dry",
}

_DOUBLE_CONS_RE = re.compile(r"([bcdfghjklmnpqrstvwxz])\1$")


def canonical_stem(word: str) -> str:
    """Deterministic lightweight English lemmatizer/stemmer (pure Python stdlib)."""
    w = word.casefold().strip("'-_ ")
    if not w:
        return ""
    if w.endswith("'s"):
        w = w[:-2]
    elif w.endswith("n't"):
        return "not"
    if not w or len(w) <= 2:
        return w
    irr = _IRREGULAR_LEMMAS.get(w)
    if irr is not None:
        return irr

    # Regular English inflectional stripping (conservative to avoid over-stemming)
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ied"):
        return w[:-3] + "y"
    if len(w) > 6 and w.endswith("ying"):
        return w[:-4] + "y"
    if len(w) > 5 and w.endswith("ing"):
        base = w[:-3]
        if _DOUBLE_CONS_RE.search(base) and len(base) > 3:
            base = base[:-1]
        elif base.endswith(("at", "bl", "iz", "ic", "ur", "ak", "av", "ov", "iv", "id", "in", "ir", "is", "it", "os", "ot", "us", "ut")):
            # Keep e-restoration conservative via exact common suffixes
            if base.endswith(("at", "bl", "iz", "ak", "av", "ov", "iv")):
                base = base + "e"
        return base
    if len(w) > 5 and w.endswith("ed"):
        base = w[:-2]
        if _DOUBLE_CONS_RE.search(base) and len(base) > 3:
            base = base[:-1]
        elif base.endswith(("at", "bl", "iz", "ak", "av", "ov", "iv")):
            base = base + "e"
        return base
    if len(w) > 4 and w.endswith("es") and (w.endswith(("ches", "shes", "xes", "zes", "sses", "oes"))):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        return w[:-1]
    if len(w) > 6 and w.endswith("ly"):
        base = w[:-2]
        if base.endswith("i"):
            base = base[:-1] + "y"
        return base
    return w


def tokenize_raw(text: str) -> list[str]:
    """Extract lowercase ASCII/English word tokens preserving contractions."""
    if not text:
        return []
    return [m.group(0).casefold() for m in _TOKEN_RE.finditer(text)]


def extract_event_tokens(text: str) -> tuple[list[str], bool]:
    """Return ``(canonical_content_stems, has_negation)`` from an event/clause string."""
    raw = tokenize_raw(text)
    if not raw:
        return ([], False)
    has_neg = False
    stems: list[str] = []
    for tok in raw:
        if tok in NEGATION_WORDS or tok.endswith("n't"):
            has_neg = True
        if tok in STOPWORDS:
            continue
        st = canonical_stem(tok)
        if not st or len(st) <= 1 or st in STOPWORDS:
            continue
        stems.append(st)
    return (stems, has_neg)


def extract_negation_scoped_tokens(text: str) -> tuple[list[str], set[str], bool]:
    """Return ``(stems, negated_stems, clause_has_negation)`` with 3-token post-negation scope."""
    raw = tokenize_raw(text)
    if not raw:
        return ([], set(), False)
    stems: list[str] = []
    neg_stems: set[str] = set()
    neg_window = 0
    has_neg = False
    for tok in raw:
        if tok in NEGATION_WORDS or tok.endswith("n't"):
            has_neg = True
            neg_window = 4
            continue
        if tok in {"but", "however", "although", "though", "yet", "because", "so", "and"}:
            neg_window = 0
        if tok in STOPWORDS:
            continue
        st = canonical_stem(tok)
        if not st or len(st) <= 1 or st in STOPWORDS:
            continue
        stems.append(st)
        if neg_window > 0:
            neg_stems.add(st)
            neg_window -= 1
    return (stems, neg_stems, has_neg)


class QuotientEventCanonicalizer:
    """Mirror 7 ``QuotientEGraph`` lexical equivalence quotient + 10,240-bit BSC event encoder.

    Unions strictly high-precision synonym pairs from OEWN 2024 + ConceptNet 5.7 inside a
    Mirror 7 ``QuotientEGraph`` (with bounded max cluster size to prevent semantic drift),
    projecting equivalent words to identical canonical Quotient E-class IDs and encoding
    complete event clauses into 10,240-bit BSC hypervectors with:
      - Unigram canonical stem + Quotient E-class HVs (QE-HDC invariance),
      - Order-bound bigram HVs ``bind(hv(w_i), permute(hv(w_{i+1}), 1))``,
      - Negation-role-bound HVs ``bind(hv("ROLE:NEG"), hv(w))`` for negated predicates!
    """

    ROLE_NEG_HV: int = hv10240_of("s16:role:negated_predicate")
    ROLE_ECLASS_HV: int = hv10240_of("s16:role:quotient_eclass")
    ROLE_BIGRAM_HV: int = hv10240_of("s16:role:ordered_bigram")

    def __init__(
        self,
        synonym_pairs: Iterable[tuple[str, str]] = (),
        *,
        max_cluster_size: int = 8,
    ) -> None:
        self._egraph = QuotientEGraph()
        self._stem_to_eid: dict[str, int] = {}
        self._stem_to_canon: dict[str, str] = {}
        self._max_cluster_size = max(2, int(max_cluster_size))
        if synonym_pairs:
            self.load_synonym_equivalences(synonym_pairs)

    def load_synonym_equivalences(self, synonym_pairs: Iterable[tuple[str, str]]) -> int:
        """Merge high-precision synonym edges inside ``QuotientEGraph`` with cluster-size cap."""
        adj: dict[str, set[str]] = defaultdict(set)
        for a, b in synonym_pairs:
            sa = canonical_stem(a)
            sb = canonical_stem(b)
            if (
                not sa
                or not sb
                or sa == sb
                or len(sa) <= 2
                or len(sb) <= 2
                or sa in STOPWORDS
                or sb in STOPWORDS
            ):
                continue
            adj[sa].add(sb)
            adj[sb].add(sa)

        # Restrict to mutually tight low-degree synonym hubs so e-classes stay sharp & pure
        cluster_members: dict[int, list[str]] = {}
        merges = 0
        for stem in sorted(adj.keys()):
            if len(adj[stem]) > self._max_cluster_size:
                continue
            eid_a = self._stem_to_eid.get(stem)
            if eid_a is None:
                eid_a = self._egraph.add_expr(("lex", stem))
                self._stem_to_eid[stem] = eid_a
                cluster_members[self._egraph.find(eid_a)] = [stem]
            for nbr in sorted(adj[stem]):
                if len(adj[nbr]) > self._max_cluster_size:
                    continue
                eid_b = self._stem_to_eid.get(nbr)
                if eid_b is None:
                    eid_b = self._egraph.add_expr(("lex", nbr))
                    self._stem_to_eid[nbr] = eid_b
                    cluster_members[self._egraph.find(eid_b)] = [nbr]
                ra = self._egraph.find(eid_a)
                rb = self._egraph.find(eid_b)
                if ra == rb:
                    continue
                ma = cluster_members.get(ra, [stem])
                mb = cluster_members.get(rb, [nbr])
                if len(ma) + len(mb) <= self._max_cluster_size:
                    new_r = self._egraph.union(ra, rb)
                    other = rb if new_r == ra else ra
                    cluster_members[new_r] = ma + mb
                    cluster_members.pop(other, None)
                    merges += 1

        self._egraph.rebuild()

        # Assign deterministic canonical representative (lexicographically first stem) per e-class
        by_root: dict[int, list[str]] = defaultdict(list)
        for st, eid in self._stem_to_eid.items():
            by_root[self._egraph.find(eid)].append(st)
        self._stem_to_canon.clear()
        for members in by_root.values():
            if len(members) >= 2:
                rep = min(members)
                for m in members:
                    self._stem_to_canon[m] = rep
        # Release temporary QuotientEGraph construction structures to keep runtime RAM < 10 MB!
        self._egraph = QuotientEGraph()
        self._stem_to_eid.clear()
        return merges

    @property
    def num_quotient_mappings(self) -> int:
        return len(self._stem_to_canon)

    def quotient_rep(self, stem: str) -> str:
        """Return canonical Quotient E-Graph representative for ``stem``."""
        return self._stem_to_canon.get(stem, stem)

    def canonicalize_stems(self, stems: Sequence[str]) -> list[str]:
        """Map a sequence of stems through the Quotient E-Graph equivalence relation."""
        return [self.quotient_rep(s) for s in stems]

    def encode_event_hv(
        self,
        text: str,
        *,
        idf_map: Mapping[str, float] | None = None,
        use_quotient: bool = True,
    ) -> int:
        """Encode an event clause into a 10,240-bit BSC hypervector (0 floats in bit ops)."""
        stems, neg_stems, _ = extract_negation_scoped_tokens(text)
        return self.encode_stems_hv(
            stems,
            neg_stems=neg_stems,
            idf_map=idf_map,
            use_quotient=use_quotient,
        )

    def encode_stems_hv(
        self,
        stems: Sequence[str],
        *,
        neg_stems: Iterable[str] = (),
        idf_map: Mapping[str, float] | None = None,
        use_quotient: bool = True,
    ) -> int:
        """Encode stems + negation scope + Quotient E-classes into a 10,240-bit BSC hypervector."""
        if not stems:
            return 0
        neg_set = set(neg_stems)
        bundle = BitSlicedBundle10240(bits=12)
        seen: list[str] = []

        for st in stems[:16]:
            w_idf = 3
            if idf_map is not None:
                raw_idf = float(idf_map.get(st, 3.0))
                w_idf = max(1, min(8, int(round(raw_idf))))
            is_neg = st in neg_set
            tok_hv = hv10240_of(f"s16:tok:{st}")
            if is_neg:
                tok_hv = bind10240(self.ROLE_NEG_HV, tok_hv)
            bundle.add(tok_hv, weight=w_idf * 2)

            if use_quotient:
                rep = self.quotient_rep(st)
                if rep != st:
                    ec_hv = bind10240(self.ROLE_ECLASS_HV, hv10240_of(f"s16:ec:{rep}"))
                    if is_neg:
                        ec_hv = bind10240(self.ROLE_NEG_HV, ec_hv)
                    bundle.add(ec_hv, weight=max(1, w_idf))
            seen.append(st)

        # Add order-bound adjacent content bigrams to preserve compositional phrases
        for i in range(len(seen) - 1):
            a, b = seen[i], seen[i + 1]
            if a == b:
                continue
            bg_hv = bind10240(
                self.ROLE_BIGRAM_HV,
                bind10240(hv10240_of(f"s16:tok:{a}"), permute10240(hv10240_of(f"s16:tok:{b}"), 3)),
            )
            if a in neg_set or b in neg_set:
                bg_hv = bind10240(self.ROLE_NEG_HV, bg_hv)
            bundle.add(bg_hv, weight=2)

        return bundle.binary()

    @staticmethod
    def hv_to_bytes(hv: int) -> bytes:
        """Serialize a 10,240-bit hypervector to exactly 1,280 bytes (little-endian)."""
        return (hv & UNIFIED_MASK).to_bytes(D_UNIFIED // 8, "little")

    @staticmethod
    def bytes_to_hv(buf: bytes) -> int:
        """Deserialize 1,280 bytes into a 10,240-bit hypervector integer."""
        return int.from_bytes(buf, "little") & UNIFIED_MASK

    @staticmethod
    def cosine_sim(a: int, b: int) -> float:
        """Normalized signed BSC similarity in [-1.0, +1.0]."""
        if a == 0 or b == 0:
            return 0.0
        return float(hamming_sim10240(a, b)) / float(D_UNIFIED)

    @staticmethod
    def hamming_dist(a: int, b: int) -> int:
        return hamming_distance10240(a, b)
