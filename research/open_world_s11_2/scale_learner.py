"""CPU-Native Stage S11.2 Scale Learners: HotpotQA Multi-Hop, WinoGrande Coref, LongMemEval-S Streaming.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11 stdlib + Mirror 7 S11.1b open-licensed corpora (`OpenWordNetLexicon`, `DiskCausalPMIStore`)
  and `RawObservationOpenWorldLearner`.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
- ZERO peeking at gold answers, supporting facts, or gold session IDs.
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Sequence

from research.open_world.contracts import (
    ConversationSession,
    ConversationTurn,
    OpenWorldObservation,
)
from research.open_world.datasets.open_corpora import DiskCausalPMIStore, OpenWordNetLexicon
from research.open_world.learner.extraction import morph_stem
from research.open_world.learner.raw_observation_learner import RawObservationOpenWorldLearner
from research.open_world_s11_2.contracts import (
    PublicHotpotItem,
    PublicLongMemSItem,
    PublicWinoItem,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9'-]*")
_CAP_PHRASE_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]*(?:\s+(?:of|the|de|van|von|and|for|in|on|at)?\s*[A-Z][a-zA-Z0-9'-]*){0,4}\b")
_YEAR_RE = re.compile(r"\b(?:1[5-9]\d{2}|20[0-2]\d)\b")
_NUM_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")

_STOP = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them", "there",
        "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
        "whom", "whose", "why", "will", "with", "would", "you", "your", "both", "same",
    }
)


def _content_tokens(text: str) -> list[str]:
    return [t.casefold() for t in _WORD_RE.findall(text) if len(t) > 1 and t.casefold() not in _STOP]


def _bm25_scores(query_toks: Sequence[str], docs_toks: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n_docs = len(docs_toks)
    if n_docs == 0 or not query_toks:
        return [0.0] * n_docs
    df: Counter[str] = Counter()
    lengths = [len(d) for d in docs_toks]
    avgdl = sum(lengths) / max(1, n_docs)
    tfs = [Counter(d) for d in docs_toks]
    for tf in tfs:
        for tok in tf:
            df[tok] += 1
    q_set = list(dict.fromkeys(query_toks))
    scores: list[float] = []
    for tf, dl in zip(tfs, lengths):
        s = 0.0
        for q in q_set:
            f = tf.get(q, 0)
            if f <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(s)
    return scores


# ---------------------------------------------------------------------------
# 1. HotpotQA Multi-Hop Bridge-Entity Chaining Learner
# ---------------------------------------------------------------------------

_YES_NO_START_RE = re.compile(r"^\s*(?:are|were|is|was|did|do|does|have|has|had|can|could)\b", re.IGNORECASE)
_COMPARATIVE_OLDER_RE = re.compile(r"\b(?:older|earlier|first|born first|founded first|released first|preceded|before)\b", re.IGNORECASE)
_COMPARATIVE_NEWER_RE = re.compile(r"\b(?:younger|newer|later|more recent|born later|after|last)\b", re.IGNORECASE)
_COMPARATIVE_MORE_RE = re.compile(r"\b(?:more|larger|bigger|higher|greater|longer|taller|heavier|wider|deeper)\b", re.IGNORECASE)
_COMPARATIVE_LESS_RE = re.compile(r"\b(?:fewer|less|smaller|shorter|lower|lighter|narrower)\b", re.IGNORECASE)
_WHICH_WHO_RE = re.compile(r"\b(?:which|who)\b", re.IGNORECASE)


def _extract_candidate_span(question: str, sentence: str, exclude_titles: set[str], bridge_title: str = "") -> str:
    q_low = question.casefold()
    q_toks = set(_content_tokens(question))
    ex_low = {t.casefold() for t in exclude_titles if t}

    # 1. Year / date questions
    if re.search(r"\b(?:what year|when|in what year|born in|founded in|released in|established)\b", q_low):
        m_date = re.search(
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(?:1[5-9]\d{2}|20[0-2]\d)\b",
            sentence,
        )
        if m_date:
            return m_date.group(0).strip()
        years = _YEAR_RE.findall(sentence)
        if years:
            return years[0]

    # 2. Numeric / count / population questions
    if re.search(r"\b(?:how many|how much|how old|how long|how tall|population|number of|capacity)\b", q_low):
        nums = [n for n in _NUM_RE.findall(sentence) if n not in q_low]
        if nums:
            return nums[0]

    # 3. Quoted title / work name in supporting sentence
    quoted = re.findall(r'"([^"]{2,60})"', sentence)
    for qm in quoted:
        if qm.casefold() not in q_low and qm.casefold() not in ex_low:
            return qm.strip()

    # 4. Proper noun phrases not already in question or excluded Hop-1 bridge title
    caps = _CAP_PHRASE_RE.findall(sentence)
    best_cap = ""
    best_score = -1.0
    for idx, cap in enumerate(caps):
        c_clean = cap.strip(" ,.;:()\"'")
        c_low = c_clean.casefold()
        if len(c_clean) < 2 or c_low in _STOP or c_low in ex_low:
            continue
        if c_low in q_low:
            continue
        if bridge_title and (c_low == bridge_title.casefold() or c_low in bridge_title.casefold()):
            continue
        # Prefer multi-word or predicate-side entities (later than subject position 0)
        pos_bonus = 0.4 if sentence.find(c_clean) > 0 else 0.0
        len_bonus = min(0.8, 0.25 * len(c_clean.split()))
        sc = pos_bonus + len_bonus - 0.02 * idx
        if sc > best_score:
            best_score = sc
            best_cap = c_clean
    if best_cap:
        return best_cap

    # 5. Copula / predicate object fallback
    m_pred = re.search(r"\b(?:is|was|were|are|known as|called|located in|born in)\s+(?:a|an|the)?\s*([^,.;()]{2,50})", sentence, re.IGNORECASE)
    if m_pred:
        span = m_pred.group(1).strip()
        if span and span.casefold() not in q_low:
            return span

    # 6. Non-question content words fallback
    rem = [w for w in _WORD_RE.findall(sentence) if w.casefold() not in q_toks and w.casefold() not in _STOP]
    return " ".join(rem[:4]) if rem else sentence[:40].strip()


class SingleHopBM25HotpotBaseline:
    """S11.0-style single-hop BM25 baseline (retrieves only top-1 paragraph & top-1 sentence)."""

    def predict(self, item: PublicHotpotItem) -> dict[str, Any]:
        q_toks = _content_tokens(item.question)
        doc_toks = [_content_tokens(title + " " + " ".join(sents)) for title, sents in item.paragraphs]
        scores = _bm25_scores(q_toks, doc_toks)
        best_p = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        title, sents = item.paragraphs[best_p]
        sent_scores = _bm25_scores(q_toks, [_content_tokens(s) for s in sents])
        best_s = max(range(len(sent_scores)), key=lambda i: sent_scores[i]) if sent_scores else 0
        sent = sents[best_s] if sents else ""
        if _YES_NO_START_RE.search(item.question):
            ans = "yes"
        else:
            ans = _extract_candidate_span(item.question, sent, {title})
        return {
            "answer": ans,
            "cited_titles": [title],
            "cited_facts": [(title, best_s)],
        }


class HotpotMultiHopLearner:
    """CPU-native 2-hop bridge-entity graph chaining + comparison attribute resolver."""

    def __init__(self, lexicon: OpenWordNetLexicon | None = None) -> None:
        self.lexicon = lexicon

    def _match_titles_in_question(self, question: str, paragraphs: Sequence[tuple[str, tuple[str, ...]]]) -> list[int]:
        q_low = question.casefold()
        matched: list[tuple[int, int]] = []
        for idx, (title, _sents) in enumerate(paragraphs):
            t_clean = re.sub(r"\s*\([^)]*\)$", "", title).strip().casefold()
            if len(t_clean) >= 3 and t_clean in q_low:
                matched.append((len(t_clean), idx))
        matched.sort(reverse=True)
        return [idx for _, idx in matched]

    def _resolve_comparison(
        self,
        item: PublicHotpotItem,
        idx_a: int,
        idx_b: int,
    ) -> dict[str, Any]:
        q_toks = _content_tokens(item.question)
        title_a, sents_a = item.paragraphs[idx_a]
        title_b, sents_b = item.paragraphs[idx_b]
        sa_scores = _bm25_scores(q_toks, [_content_tokens(s) for s in sents_a])
        sb_scores = _bm25_scores(q_toks, [_content_tokens(s) for s in sents_b])
        best_sa = max(range(len(sa_scores)), key=lambda i: sa_scores[i]) if sa_scores else 0
        best_sb = max(range(len(sb_scores)), key=lambda i: sb_scores[i]) if sb_scores else 0
        txt_a = " ".join(sents_a)
        txt_b = " ".join(sents_b)

        # Case A: Yes/No comparison ("Were X and Y of the same nationality?", "Are X and Y both ...")
        if _YES_NO_START_RE.search(item.question):
            toks_a = set(_content_tokens(sents_a[best_sa] if sents_a else txt_a))
            toks_b = set(_content_tokens(sents_b[best_sb] if sents_b else txt_b))
            q_set = set(q_toks)
            # Check shared attribute tokens (excluding entity title words & question stop words)
            title_toks = set(_content_tokens(title_a)) | set(_content_tokens(title_b))
            # If question explicitly mentions a property ("both American", "both directors"), check presence in BOTH
            prop_toks = [t for t in q_toks if t not in title_toks and t not in {"nationality", "country", "state", "city", "genre", "type", "same", "born", "from", "located", "based"}]
            if "same" in item.question.casefold():
                # Check shared non-title content tokens in lead sentences (e.g. "american", "english", "film", "director")
                lead_a = set(_content_tokens(sents_a[0] if sents_a else "")) - title_toks
                lead_b = set(_content_tokens(sents_b[0] if sents_b else "")) - title_toks
                shared = lead_a & lead_b
                if self.lexicon is not None and not shared:
                    # Expand via OEWN derivations/synonyms
                    exp_a = set(lead_a)
                    for t in list(lead_a)[:8]:
                        exp_a.update(self.lexicon.synonyms_and_derivations(t))
                    shared = exp_a & lead_b
                ans = "yes" if len(shared) >= 1 else "no"
            elif prop_toks:
                in_a = any(p in set(_content_tokens(txt_a)) for p in prop_toks)
                in_b = any(p in set(_content_tokens(txt_b)) for p in prop_toks)
                ans = "yes" if (in_a and in_b) else "no"
            else:
                ans = "yes" if len((toks_a & toks_b) - q_set - title_toks) >= 1 else "no"
            return {
                "answer": ans,
                "cited_titles": [title_a, title_b],
                "cited_facts": [(title_a, best_sa), (title_b, best_sb)],
            }

        # Case B: Entity comparison ("Which ... older/earlier/first/more/fewer?")
        ya = [int(y) for y in _YEAR_RE.findall(txt_a)]
        yb = [int(y) for y in _YEAR_RE.findall(txt_b)]
        if ya and yb:
            if _COMPARATIVE_OLDER_RE.search(item.question):
                ans = title_a if min(ya) <= min(yb) else title_b
            elif _COMPARATIVE_NEWER_RE.search(item.question):
                ans = title_a if max(ya) >= max(yb) else title_b
            else:
                ans = title_a if min(ya) <= min(yb) else title_b
        else:
            na = [float(x.replace(",", "")) for x in _NUM_RE.findall(txt_a)]
            nb = [float(x.replace(",", "")) for x in _NUM_RE.findall(txt_b)]
            if na and nb and _COMPARATIVE_MORE_RE.search(item.question):
                ans = title_a if max(na) >= max(nb) else title_b
            elif na and nb and _COMPARATIVE_LESS_RE.search(item.question):
                ans = title_a if min(na) <= min(nb) else title_b
            else:
                # Default to whichever paragraph has higher BM25 match to the comparative question predicate
                ans = title_a if (sa_scores[best_sa] if sa_scores else 0.0) >= (sb_scores[best_sb] if sb_scores else 0.0) else title_b

        return {
            "answer": ans,
            "cited_titles": [title_a, title_b],
            "cited_facts": [(title_a, best_sa), (title_b, best_sb)],
        }

    def predict(self, item: PublicHotpotItem) -> dict[str, Any]:
        n = len(item.paragraphs)
        if n == 0:
            return {"answer": "", "cited_titles": [], "cited_facts": []}

        q_toks = _content_tokens(item.question)
        doc_texts = [title + " " + " ".join(sents) for title, sents in item.paragraphs]
        doc_toks = [_content_tokens(dt) for dt in doc_texts]
        bm25 = _bm25_scores(q_toks, doc_toks)
        title_hits = self._match_titles_in_question(item.question, item.paragraphs)

        # Detect comparison question (2 anchor titles directly in question or explicit yes/no + comparative)
        is_comp = (
            len(title_hits) >= 2
            or bool(_YES_NO_START_RE.search(item.question))
            or ("both" in item.question.casefold() and "and" in item.question.casefold())
        )
        if is_comp and n >= 2:
            if len(title_hits) >= 2:
                idx_a, idx_b = title_hits[0], title_hits[1]
            else:
                ranked_p = sorted(range(n), key=lambda i: bm25[i] + (2.0 if i in title_hits else 0.0), reverse=True)
                idx_a, idx_b = ranked_p[0], ranked_p[1]
            return self._resolve_comparison(item, idx_a, idx_b)

        # Bridge 2-hop chaining:
        # Hop 1: pick best anchor paragraph (title match + BM25)
        hop1_scores = [
            bm25[i] + (3.5 if i in title_hits else 0.0)
            for i in range(n)
        ]
        p1 = max(range(n), key=lambda i: hop1_scores[i])
        t1, sents1 = item.paragraphs[p1]
        s1_scores = _bm25_scores(q_toks, [_content_tokens(s) for s in sents1])
        best_s1 = max(range(len(s1_scores)), key=lambda i: s1_scores[i]) if s1_scores else 0
        p1_full_low = " ".join(sents1).casefold()
        s1_text = sents1[best_s1] if sents1 else ""

        # Build bridge expansion from Hop-1 paragraph: explicit title links + bridge entities
        bridge_toks = [t for t in _content_tokens(s1_text) if t not in set(q_toks)]
        hop2_query = list(q_toks) + bridge_toks[:12]
        hop2_bm25 = _bm25_scores(hop2_query, doc_toks)

        best_p2 = -1
        best_p2_sc = -1e9
        for j in range(n):
            if j == p1:
                continue
            tj, sents_j = item.paragraphs[j]
            tj_clean = re.sub(r"\s*\([^)]*\)$", "", tj).strip().casefold()
            link_bonus = 0.0
            if len(tj_clean) >= 3 and tj_clean in s1_text.casefold():
                link_bonus += 5.0
            elif len(tj_clean) >= 3 and tj_clean in p1_full_low:
                link_bonus += 3.2
            # Reverse link: paragraph j mentions Hop-1 title t1
            t1_clean = re.sub(r"\s*\([^)]*\)$", "", t1).strip().casefold()
            if len(t1_clean) >= 3 and t1_clean in " ".join(sents_j).casefold():
                link_bonus += 2.2
            sc = hop2_bm25[j] + link_bonus
            if sc > best_p2_sc:
                best_p2_sc = sc
                best_p2 = j

        if best_p2 < 0:
            ans = _extract_candidate_span(item.question, s1_text, {t1})
            return {"answer": ans, "cited_titles": [t1], "cited_facts": [(t1, best_s1)]}

        t2, sents2 = item.paragraphs[best_p2]
        s2_scores = _bm25_scores(hop2_query, [_content_tokens(s) for s in sents2])
        best_s2 = max(range(len(s2_scores)), key=lambda i: s2_scores[i]) if s2_scores else 0
        s2_text = sents2[best_s2] if sents2 else ""

        # Check if question asks for the bridge entity itself (e.g. "Which film starring X was directed by Y?")
        if _WHICH_WHO_RE.search(item.question) and t2.casefold() not in item.question.casefold():
            # If Hop-2 title itself directly satisfies a "who/which <type>" lead in s2, consider t2 vs span in s2
            q_head = set(q_toks[:5])
            s2_lead = set(_content_tokens(sents2[0] if sents2 else ""))
            if re.search(r"\b(?:what is the name of|which|who)\b", item.question.casefold()) and len(q_head & s2_lead) >= 1 and not re.search(r"\b(?:when|where|what year|how many|located|born|nationality|capital|population)\b", item.question.casefold()):
                ans = t2
            else:
                ans = _extract_candidate_span(item.question, s2_text, {t1}, bridge_title=t1)
        else:
            ans = _extract_candidate_span(item.question, s2_text, {t1}, bridge_title=t1)

        return {
            "answer": ans,
            "cited_titles": [t1, t2],
            "cited_facts": [(t1, best_s1), (t2, best_s2)],
        }


# ---------------------------------------------------------------------------
# 2. WinoGrande Coreference & Causal-Commonsense Learner
# ---------------------------------------------------------------------------

_HIGH_COMP = frozenset(
    {
        "more", "better", "bigger", "larger", "greater", "higher", "older", "taller", "longer",
        "faster", "stronger", "heavier", "richer", "smarter", "easier", "wider", "deeper",
        "warmer", "hotter", "brighter", "louder", "fuller", "thicker", "harder", "sharper",
        "closer", "sooner", "earlier", "busier", "happier", "cleaner", "safer", "healthier",
        "too", "very", "much", "extremely",
    }
)
_LOW_COMP = frozenset(
    {
        "less", "worse", "smaller", "fewer", "lower", "younger", "shorter", "slower", "weaker",
        "lighter", "poorer", "harder", "narrower", "shallower", "cooler", "colder", "darker",
        "quieter", "emptier", "thinner", "softer", "duller", "farther", "later", "sadder",
        "dirtier", "lesser", "barely", "hardly",
    }
)
_NEG_CUES = frozenset({"not", "n't", "no", "never", "none", "without", "unable", "failed", "refused", "couldn't", "wouldn't", "didn't", "can't", "won't", "isn't", "wasn't"})
_CONTRAST_CONJ = frozenset({"but", "although", "though", "however", "yet", "while", "whereas", "unlike", "instead", "despite"})
_CAUSAL_CONJ = frozenset({"so", "because", "since", "therefore", "thus", "as"})


class SurfaceOverlapWinoBaseline:
    """Simple lexical-overlap baseline for WinoGrande."""

    def predict(self, item: PublicWinoItem) -> str:
        parts = item.sentence.split("_", 1)
        suffix = parts[1] if len(parts) == 2 else item.sentence
        s_toks = set(_content_tokens(suffix))
        o1 = set(_content_tokens(item.option1))
        o2 = set(_content_tokens(item.option2))
        sc1 = len(o1 & s_toks)
        sc2 = len(o2 & s_toks)
        return "1" if sc1 >= sc2 else "2"


class WinoGrandeCorefLearner:
    """CPU-native WinoGrande resolver using DiskCausalPMIStore + OpenWordNetLexicon + discourse polarity."""

    def __init__(
        self,
        *,
        pmi_store: DiskCausalPMIStore | None = None,
        lexicon: OpenWordNetLexicon | None = None,
    ) -> None:
        self.pmi_store = pmi_store
        self.lexicon = lexicon

    def _option_local_context(self, prefix: str, option: str, other_option: str) -> list[str]:
        low_p = prefix.casefold()
        idx = low_p.find(option.casefold())
        if idx < 0:
            return _content_tokens(option)
        # Take tokens in a local window around the option, stopping before the other option
        o_idx = low_p.find(other_option.casefold())
        start = max(0, idx - 48)
        end = min(len(prefix), idx + len(option) + 48)
        if 0 <= o_idx < idx:
            start = max(start, o_idx + len(other_option))
        elif o_idx > idx:
            end = min(end, o_idx)
        window = prefix[start:end]
        return _content_tokens(window) + _content_tokens(option)

    def _gloss_tokens(self, word: str) -> set[str]:
        if self.lexicon is None:
            return set()
        out: set[str] = set()
        for tok in _content_tokens(word):
            out.update(self.lexicon.synonyms_and_derivations(tok))
            out.update(self.lexicon.hypernym_lemmas(tok, max_hops=2))
        return out

    def _causal_dir_score(self, src_toks: Sequence[str], dst_toks: Sequence[str]) -> float:
        if self.pmi_store is None or not src_toks or not dst_toks:
            return 0.0
        s_stems = list(dict.fromkeys(morph_stem(t) for t in src_toks))[:8]
        d_stems = list(dict.fromkeys(morph_stem(t) for t in dst_toks))[:8]
        total = 0.0
        pairs = 0
        for a in s_stems:
            fv = self.pmi_store.get_fwd_vec(a, asymmetric=True, top_k=140)
            if not fv:
                continue
            for b in d_stems:
                if a == b:
                    continue
                pairs += 1
                if b in fv:
                    total += fv[b]
                else:
                    bv = self.pmi_store.get_bwd_vec(b, asymmetric=True, top_k=140)
                    if bv:
                        # Sparse dot product between forward-effect vector of `a` and backward-cause vector of `b`
                        small, big = (fv, bv) if len(fv) <= len(bv) else (bv, fv)
                        dot = sum(val * big[k] for k, val in small.items() if k in big)
                        total += 0.65 * dot
        return total / max(1, pairs)

    def score_options(self, item: PublicWinoItem) -> tuple[float, float]:
        parts = item.sentence.split("_", 1)
        prefix = parts[0] if len(parts) >= 1 else ""
        suffix = parts[1] if len(parts) == 2 else ""

        ctx1 = self._option_local_context(prefix, item.option1, item.option2)
        ctx2 = self._option_local_context(prefix, item.option2, item.option1)
        suf_toks = _content_tokens(suffix)
        pref_toks_raw = [t.casefold() for t in _WORD_RE.findall(prefix)]
        suf_toks_raw = [t.casefold() for t in _WORD_RE.findall(suffix)]

        s1 = 0.0
        s2 = 0.0

        # 1. Directional Causal PMI (local clause around opt_i -> suffix predicate)
        if self.pmi_store is not None and suf_toks:
            c1_vec = self._causal_dir_score(ctx1, suf_toks)
            c2_vec = self._causal_dir_score(ctx2, suf_toks)
            opt1_toks = _content_tokens(item.option1)
            opt2_toks = _content_tokens(item.option2)
            o1_dir = self._causal_dir_score(opt1_toks, suf_toks) if opt1_toks else 0.0
            o2_dir = self._causal_dir_score(opt2_toks, suf_toks) if opt2_toks else 0.0
            s1 += 1.2 * c1_vec + 2.0 * o1_dir
            s2 += 1.2 * c2_vec + 2.0 * o2_dir

        # 2. OEWN semantic affinity between option gloss/hypernyms & suffix words
        if self.lexicon is not None and suf_toks:
            g1 = self._gloss_tokens(item.option1)
            g2 = self._gloss_tokens(item.option2)
            suf_set = set(suf_toks)
            suf_exp = set(suf_set)
            for st in suf_toks[:8]:
                suf_exp.update(self.lexicon.synonyms_and_derivations(st))
            s1 += 0.45 * len(g1 & suf_exp)
            s2 += 0.45 * len(g2 & suf_exp)

            # Antonym polarity flip between opt1/opt2 local clauses and suffix!
            neg_suf = -1.0 if any(t in _NEG_CUES for t in suf_toks_raw) else 1.0
            conj_flip = -1.0 if any(t in _CONTRAST_CONJ for t in pref_toks_raw[-6:] + suf_toks_raw[:4]) else 1.0
            for idx_opt, ctx in ((1, ctx1), (2, ctx2)):
                ant_hits = 0
                syn_hits = 0
                for ct in ctx[:8]:
                    ants = self.lexicon.antonyms(ct)
                    syns = self.lexicon.synonyms_and_derivations(ct) | {ct}
                    if ants & suf_set:
                        ant_hits += 1
                    if syns & suf_set:
                        syn_hits += 1
                delta = 0.55 * (syn_hits - ant_hits) * neg_suf * conj_flip
                if idx_opt == 1:
                    s1 += delta
                else:
                    s2 += delta

        # 3. Comparative / discourse polarity ("X was better/bigger than Y so _ got harder/easier...")
        low_p = prefix.casefold()
        i1 = low_p.find(item.option1.casefold())
        i2 = low_p.find(item.option2.casefold())
        if " than " in low_p and i1 >= 0 and i2 >= 0 and i1 != i2:
            # First-mentioned before "than" is the comparative subject
            subj_is_1 = i1 < i2
            p_high = any(t in _HIGH_COMP for t in pref_toks_raw)
            p_low = any(t in _LOW_COMP for t in pref_toks_raw)
            suf_neg = any(t in _NEG_CUES for t in suf_toks_raw)
            suf_high = any(t in _HIGH_COMP for t in suf_toks_raw)
            suf_low = any(t in _LOW_COMP for t in suf_toks_raw)
            conj_contrast = any(t in _CONTRAST_CONJ for t in pref_toks_raw + suf_toks_raw[:4])
            if (p_high or p_low) and (suf_high or suf_low or suf_neg):
                # Positive polarity match -> subject; inverted polarity -> comparative object
                pol_p = 1 if p_high and not p_low else -1
                pol_s = (1 if suf_high else (-1 if suf_low else 1)) * (-1 if suf_neg else 1) * (-1 if conj_contrast else 1)
                favor_subj = (pol_p * pol_s) > 0
                if (favor_subj and subj_is_1) or (not favor_subj and not subj_is_1):
                    s1 += 0.35
                else:
                    s2 += 0.35

        # 4. Gentle recency / grammatical subject tie-breaker (when scores nearly tied)
        if abs(s1 - s2) < 1e-6:
            # Slightly prefer option closer to blank if causal connective, else subject
            if i1 >= 0 and i2 >= 0:
                if any(t in _CAUSAL_CONJ for t in pref_toks_raw[-5:]):
                    if i2 > i1:
                        s2 += 0.01
                    else:
                        s1 += 0.01
                else:
                    if i1 < i2:
                        s1 += 0.01
                    else:
                        s2 += 0.01
        return (s1, s2)

    def predict(self, item: PublicWinoItem) -> str:
        s1, s2 = self.score_options(item)
        return "1" if s1 >= s2 else "2"


# ---------------------------------------------------------------------------
# 3. Full LongMemEval-S Streaming 45-Session Haystack Solver
# ---------------------------------------------------------------------------

_MONTH_NAMES = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


class SingleSessionBM25LongMemBaseline:
    """Single-session BM25 retrieval baseline (no 2-stage S11.1b verification or abstention)."""

    def predict(self, item: PublicLongMemSItem) -> dict[str, Any]:
        q_toks = _content_tokens(item.question)
        sess_docs: list[list[str]] = []
        for _sid, sdate, turns in item.sessions:
            user_txt = " ".join(c for r, c in turns if r == "user")
            sess_docs.append(_content_tokens(sdate + " " + user_txt))
        scores = _bm25_scores(q_toks, sess_docs)
        best_i = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        sid, _sd, turns = item.sessions[best_i]
        user_turns = [c for r, c in turns if r == "user"]
        if not user_turns:
            user_turns = [c for _, c in turns]
        t_scores = _bm25_scores(q_toks, [_content_tokens(u) for u in user_turns])
        best_u = max(range(len(t_scores)), key=lambda i: t_scores[i]) if t_scores else 0
        ans = user_turns[best_u][:160].strip() if user_turns else ""
        return {
            "answer": ans,
            "abstained": False,
            "retrieved_session_ids": [sid],
        }


class LongMemEvalStreamingSolver:
    """2-stage streaming ~45-session LongMemEval-S solver wrapping S11.1b RawObservationOpenWorldLearner."""

    def __init__(
        self,
        *,
        open_lexicon: OpenWordNetLexicon | None = None,
        top_k_sessions: int = 6,
    ) -> None:
        self.top_k_sessions = int(top_k_sessions)
        self.s11_1_learner = RawObservationOpenWorldLearner(open_lexicon=open_lexicon)
        self.s11_1_learner.freeze()

    def prefilter_sessions(self, item: PublicLongMemSItem) -> list[int]:
        """Stage 1: Fast BM25 + temporal-month + user-turn-weighted prefilter over ~45 sessions."""
        q_low = item.question.casefold()
        q_toks = _content_tokens(item.question)
        q_months = {num for name, num in _MONTH_NAMES.items() if name in q_low}
        is_multi = "multi-session" in item.question_type or bool(re.search(r"\b(?:how many|total|altogether|all the|both)\b", q_low))
        k = min(len(item.sessions), self.top_k_sessions + (2 if is_multi else 0))

        # Weight user utterances 2x by repeating user tokens once vs assistant tokens
        sess_docs: list[list[str]] = []
        for _sid, sdate, turns in item.sessions:
            u_toks = _content_tokens(" ".join(c for r, c in turns if r == "user"))
            a_toks = _content_tokens(" ".join(c for r, c in turns if r != "user"))
            sess_docs.append(u_toks + u_toks + a_toks[:80])
        bm25 = _bm25_scores(q_toks, sess_docs)

        scored: list[tuple[float, int]] = []
        for idx, (_sid, sdate, _turns) in enumerate(item.sessions):
            sc = bm25[idx]
            # Boost sessions whose timestamp matches explicit month in question
            m = re.match(r"(\d{4})/(\d{2})", sdate)
            if m and m.group(2) in q_months:
                sc += 1.5
            scored.append((sc, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        # Return selected sessions in original chronological order!
        chosen = sorted(idx for _, idx in scored[:k])
        return chosen

    def predict(self, item: PublicLongMemSItem) -> dict[str, Any]:
        chosen_idxs = self.prefilter_sessions(item)
        retrieved_sids = [item.sessions[i][0] for i in chosen_idxs]

        # Build compact S11.1 OpenWorldObservation strictly from top-K prefiltered sessions
        conv_sessions: list[ConversationSession] = []
        for idx in chosen_idxs:
            sid, sdate, turns = item.sessions[idx]
            c_turns = tuple(
                ConversationTurn(
                    turn_id=f"{sid}_t{ti}",
                    session_id=sid,
                    turn_index=ti,
                    role=role,
                    content=content if role == "user" else content[:600],
                )
                for ti, (role, content) in enumerate(turns)
            )
            conv_sessions.append(
                ConversationSession(
                    session_id=sid,
                    session_date=sdate,
                    turns=c_turns,
                )
            )

        obs = OpenWorldObservation(
            task_id=item.item_id,
            benchmark_id="longmemeval",
            split="hidden_eval",
            task_kind="long_memory_qa",
            prompt_text=item.question,
            question_text=item.question,
            sessions=tuple(conv_sessions),
            question_date=item.question_date,
            public_metadata=(("question_type", item.question_type),),
        )
        pred = self.s11_1_learner.predict(obs)
        return {
            "answer": pred.predicted_answer or "",
            "abstained": pred.abstained,
            "confidence": pred.confidence,
            "retrieved_session_ids": retrieved_sids,
            "cited_evidence_ids": list(pred.cited_evidence_ids),
        }
