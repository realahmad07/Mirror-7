"""Read-Only Disk-Backed Quotient Eventuality KB & 10,240-Bit BSC Paraphrase Matcher (Stage S16).

Opens ``.external_eval_cache/s16_commonsense/event_kb_v1.sqlite`` strictly read-only with
bounded LRU caches so total Python ``tracemalloc`` stays < 25 MB while supporting:
1. Hub-debiased directional KB-PMI ``kb_pmi_dir(src, dst)`` & directional asymmetry
   ``kb_pmi_dir(src, dst) - kb_pmi_dir(dst, src)``.
2. Sparse directional forward/backward neighbor vectors for 2-hop bridging and CSLS
   background-centroid prior debiasing.
3. Property / Affordance / Entity-Use PMI (ConceptNet + ATOMIC ``ObjectUse`` / ``HasProperty``
   / ``CapableOf`` / ``AtLocation`` / ``IsA``) for WinoGrande common-noun hunting.
4. Explicit ``PersonX`` vs ``PersonY`` role-predicate asymmetry (ATOMIC ``x*`` vs ``o*``)
   for WinoGrande two-participant social/causal clauses!
5. Exact 10,240-bit BSC Event-Frame Paraphrase Retrieval over persisted ATOMIC-2020 +
   ConceptNet causal frames (using Mirror 7's ``QuotientEGraph`` + ``hamming_sim10240``).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import math
from pathlib import Path
import sqlite3
from typing import Any, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    D_UNIFIED,
    hamming_sim10240,
)
from research.event_commonsense_s16.contracts import DEFAULT_KB_SQLITE_PATH
from research.event_commonsense_s16.quotient_bsc import (
    QuotientEventCanonicalizer,
    extract_negation_scoped_tokens,
)


class EventualityKB:
    """Read-only SQLite Eventuality Graph + Mirror 7 Quotient E-Graph + 10,240-Bit BSC Matcher."""

    def __init__(self, sqlite_path: Path = DEFAULT_KB_SQLITE_PATH) -> None:
        self.sqlite_path = Path(sqlite_path)
        self._conn = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True)
        self._conn.execute("PRAGMA cache_size=-4000")  # <= 4 MB SQLite page cache
        self.meta: dict[str, str] = dict(self._conn.execute("SELECT k, v FROM meta"))

        self.total_fwd_w: float = max(1.0, float(self.meta.get("total_fwd_w", "1.0")))
        self.total_hinder_w: float = max(1.0, float(self.meta.get("total_hinder_w", "1.0")))
        self.total_prop_w: float = max(1.0, float(self.meta.get("total_prop_w", "1.0")))
        self.total_role_x_w: float = max(1.0, float(self.meta.get("total_role_x_w", "1.0")))
        self.total_role_o_w: float = max(1.0, float(self.meta.get("total_role_o_w", "1.0")))

        # Compact in-RAM marginal token degree stats (active vocab deg >= 6.0 -> < 5 MB; SQLite fallback on miss)
        self.tok_stats: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {}
        for row in self._conn.execute(
            "SELECT tok, fwd_src, fwd_dst, hinder_deg, prop_src, prop_dst, "
            "role_x_src, role_o_src, role_x_dst, role_o_dst FROM token_stats "
            "WHERE (fwd_src + fwd_dst + prop_src + prop_dst + hinder_deg) >= 6.0"
        ):
            self.tok_stats[str(row[0])] = (
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
                float(row[6]),
                float(row[7]),
                float(row[8]),
                float(row[9]),
            )

        # Compact antonym lookup (< 1.5 MB) + Quotient E-Graph canonicalizer over top strong synonyms
        ant_tmp: dict[str, set[str]] = defaultdict(set)
        for a, b, _w in self._conn.execute("SELECT a, b, w FROM antonym_edges WHERE w >= 1.5"):
            sa, sb = str(a), str(b)
            ant_tmp[sa].add(sb)
            ant_tmp[sb].add(sa)
        self.antonym_map: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in ant_tmp.items()}
        del ant_tmp

        # Build QuotientEGraph strictly over top high-precision active-vocab synonyms (< 12 MB peak!)
        active_vocab = self.tok_stats
        syn_pairs: list[tuple[str, str]] = []
        for a, b, _w in self._conn.execute(
            "SELECT a, b, w FROM synonym_edges WHERE w >= 2.0 ORDER BY w DESC LIMIT 10000"
        ):
            sa, sb = str(a), str(b)
            if sa in active_vocab and sb in active_vocab:
                syn_pairs.append((sa, sb))
        self.synonym_map: dict[str, dict[str, float]] = {}
        self.canonicalizer = QuotientEventCanonicalizer(syn_pairs[:6000], max_cluster_size=6)
        del syn_pairs

        # IDF map derived directly from token marginal degree for weighting stems & BSC HVs
        n_v = max(100.0, float(len(self.tok_stats)))
        self.idf_map: dict[str, float] = {}
        for tok, st in self.tok_stats.items():
            deg = st[0] + st[1] + st[3] + st[4]
            self.idf_map[tok] = max(0.5, math.log1p(n_v / max(4.0, deg)))

    def load_synonym_map_for_discovery(self) -> dict[str, dict[str, float]]:
        """Stream synonym_edges strictly for Latent-Fluent discovery (caller discards immediately)."""
        syn_map: dict[str, dict[str, float]] = defaultdict(dict)
        ant_keys = self.antonym_map
        for a, b, w in self._conn.execute("SELECT a, b, w FROM synonym_edges WHERE w >= 1.8"):
            sa, sb, wf = str(a), str(b), float(w)
            if sa in ant_keys or sb in ant_keys:
                syn_map[sa][sb] = max(syn_map[sa].get(sb, 0.0), wf)
                syn_map[sb][sa] = max(syn_map[sb].get(sa, 0.0), wf)
        return dict(syn_map)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> "EventualityKB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def idf(self, stem: str) -> float:
        return self.idf_map.get(stem, 4.5)

    def are_antonyms(self, a: str, b: str) -> float:
        ants = self.antonym_map.get(a)
        return 2.5 if (ants is not None and b in ants) else 0.0

    def are_synonyms(self, a: str, b: str) -> float:
        return self.synonym_map.get(a, {}).get(b, 0.0)

    def release_build_maps(self) -> None:
        """Free temporary synonym map after Latent-Fluent discovery to minimize RAM."""
        self.synonym_map.clear()

    def clear_caches(self) -> None:
        """Clear bounded query LRU caches between ablation variants to keep peak RSS low."""
        self.get_edge.cache_clear()
        self.get_fwd_pmi_vec.cache_clear()
        self.get_bwd_pmi_vec.cache_clear()
        self.get_prop_pmi_vec.cache_clear()
        self._head_postings.cache_clear()
        self._tail_postings.cache_clear()
        self._fetch_head.cache_clear()
        self._fetch_tails.cache_clear()

    @lru_cache(maxsize=4096)
    def get_edge(self, src: str, dst: str) -> tuple[float, float, float, float, float] | None:
        """O(log E) point lookup for ``(fwd_w, hinder_w, prop_w, role_x_w, role_o_w)`` (< 0.5 MB cache)."""
        row = self._conn.execute(
            "SELECT fwd_w, hinder_w, prop_w, role_x_w, role_o_w FROM dir_edges WHERE src=? AND dst=?",
            (src, dst),
        ).fetchone()
        if row is None:
            return None
        return (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))

    def iter_out_edges(self, src: str):
        """Stream outgoing edges for ``src`` directly from SQLite without caching giant hub dicts."""
        return self._conn.execute(
            "SELECT dst, fwd_w, hinder_w, prop_w, role_x_w, role_o_w FROM dir_edges WHERE src=?",
            (src,),
        )

    def iter_in_edges(self, dst: str):
        """Stream incoming edges for ``dst`` directly from SQLite without caching giant hub dicts."""
        return self._conn.execute(
            "SELECT src, fwd_w, hinder_w, prop_w, role_x_w, role_o_w FROM dir_edges WHERE dst=?",
            (dst,),
        )

    def kb_pmi_dir(self, src: str, dst: str, *, debiased: bool = True) -> float:
        """Hub-debiased directional causal PMI ``CAUSE(src) -> EFFECT(dst)``."""
        e = self.get_edge(src, dst)
        if e is None or e[0] <= 0.0:
            return 0.0
        fw = e[0]
        if not debiased:
            return math.log1p(fw)
        s_st = self.tok_stats.get(src)
        d_st = self.tok_stats.get(dst)
        if s_st is None or d_st is None:
            return 0.0
        denom = (s_st[0] + 15.0) * (d_st[1] + 15.0)
        val = math.log(((fw + 0.15) * self.total_fwd_w) / denom)
        conf = fw / (fw + 1.5)
        return max(0.0, val) * conf

    def kb_pmi_hinder(self, a: str, b: str, *, debiased: bool = True) -> float:
        """HinderedBy / Antonym / Opposition PMI between ``a`` and ``b``."""
        e = self.get_edge(a, b)
        hw = e[1] if e is not None else 0.0
        ant_w = self.are_antonyms(a, b)
        tot = hw + ant_w
        if tot <= 0.0:
            return 0.0
        if not debiased:
            return math.log1p(tot)
        s_st = self.tok_stats.get(a)
        d_st = self.tok_stats.get(b)
        da = (s_st[2] if s_st else 0.0) + 12.0
        db = (d_st[2] if d_st else 0.0) + 12.0
        val = math.log(((tot + 0.15) * self.total_hinder_w) / (da * db))
        return max(0.0, val) * (tot / (tot + 1.2))

    def kb_pmi_prop(self, entity: str, prop: str, *, debiased: bool = True) -> float:
        """Entity -> Property/Use/CapableOf/AtLocation PMI (ConceptNet + ATOMIC)."""
        e = self.get_edge(entity, prop)
        pw = e[2] if e is not None else 0.0
        e_rev = self.get_edge(prop, entity)
        pw_rev = e_rev[2] if e_rev is not None else 0.0
        if pw <= 0.0 and pw_rev <= 0.0:
            return 0.0
        if not debiased:
            return math.log1p(pw + 0.6 * pw_rev)
        best = 0.0
        if pw > 0.0:
            s_st = self.tok_stats.get(entity)
            d_st = self.tok_stats.get(prop)
            if s_st and d_st:
                val = math.log(((pw + 0.15) * self.total_prop_w) / ((s_st[3] + 15.0) * (d_st[4] + 15.0)))
                best = max(best, max(0.0, val) * (pw / (pw + 1.2)))
        if pw_rev > 0.0:
            s_st = self.tok_stats.get(prop)
            d_st = self.tok_stats.get(entity)
            if s_st and d_st:
                val = math.log(((pw_rev + 0.15) * self.total_prop_w) / ((s_st[3] + 15.0) * (d_st[4] + 15.0)))
                best = max(best, 0.75 * max(0.0, val) * (pw_rev / (pw_rev + 1.2)))
        return best

    def kb_role_asymmetry(self, verb_or_head: str, target: str) -> tuple[float, float]:
        """Return hub-debiased ``(score_personX, score_personY)`` for ATOMIC x* vs o* predicates."""
        e = self.get_edge(verb_or_head, target)
        if e is None:
            return (0.0, 0.0)
        rx, ro = e[3], e[4]
        s_st = self.tok_stats.get(verb_or_head)
        d_st = self.tok_stats.get(target)
        if s_st is None or d_st is None:
            return (0.0, 0.0)
        sx = 0.0
        if rx > 0.0:
            vx = math.log(((rx + 0.15) * self.total_role_x_w) / ((s_st[5] + 12.0) * (d_st[7] + 12.0)))
            sx = max(0.0, vx) * (rx / (rx + 1.2))
        so = 0.0
        if ro > 0.0:
            vo = math.log(((ro + 0.15) * self.total_role_o_w) / ((s_st[6] + 12.0) * (d_st[8] + 12.0)))
            so = max(0.0, vo) * (ro / (ro + 1.2))
        return (sx, so)

    @lru_cache(maxsize=1024)
    def get_fwd_pmi_vec(self, src: str, *, top_k: int = 120, debiased: bool = True) -> dict[str, float]:
        """Unit-normalized sparse forward causal+property PMI vector (streaming, zero hub dict)."""
        s_st = self.tok_stats.get(src)
        if s_st is None:
            return {}
        scored: list[tuple[float, str]] = []
        s_fwd_d = s_st[0] + 15.0
        s_prop_d = s_st[3] + 15.0
        for dst, fw, pw in self._conn.execute(
            "SELECT dst, fwd_w, prop_w FROM dir_edges WHERE src=? AND (fwd_w > 0 OR prop_w > 0)",
            (src,),
        ):
            d_st = self.tok_stats.get(dst)
            if d_st is None:
                continue
            v = 0.0
            if fw > 0.0:
                if debiased:
                    pmi = math.log(((fw + 0.15) * self.total_fwd_w) / (s_fwd_d * (d_st[1] + 15.0)))
                    if pmi > 0.2:
                        v += pmi * (fw / (fw + 1.5))
                else:
                    v += math.log1p(fw)
            if pw > 0.0:
                if debiased:
                    ppmi = math.log(((pw + 0.15) * self.total_prop_w) / (s_prop_d * (d_st[4] + 15.0)))
                    if ppmi > 0.3:
                        v += 0.55 * ppmi * (pw / (pw + 1.5))
                else:
                    v += 0.55 * math.log1p(pw)
            if v > 0.25:
                scored.append((v, str(dst)))
        if not scored:
            return {}
        scored.sort(reverse=True)
        vec = {k: val for val, k in scored[:top_k]}
        nrm = math.sqrt(sum(val * val for val in vec.values())) or 1.0
        return {k: val / nrm for k, val in vec.items()}

    @lru_cache(maxsize=1024)
    def get_bwd_pmi_vec(self, dst: str, *, top_k: int = 120, debiased: bool = True) -> dict[str, float]:
        """Unit-normalized sparse backward cause+property PMI vector (streaming, zero hub dict)."""
        d_st = self.tok_stats.get(dst)
        if d_st is None:
            return {}
        scored: list[tuple[float, str]] = []
        d_fwd_d = d_st[1] + 15.0
        d_prop_d = d_st[4] + 15.0
        for src, fw, pw in self._conn.execute(
            "SELECT src, fwd_w, prop_w FROM dir_edges WHERE dst=? AND (fwd_w > 0 OR prop_w > 0)",
            (dst,),
        ):
            s_st = self.tok_stats.get(src)
            if s_st is None:
                continue
            v = 0.0
            if fw > 0.0:
                if debiased:
                    pmi = math.log(((fw + 0.15) * self.total_fwd_w) / ((s_st[0] + 15.0) * d_fwd_d))
                    if pmi > 0.2:
                        v += pmi * (fw / (fw + 1.5))
                else:
                    v += math.log1p(fw)
            if pw > 0.0:
                if debiased:
                    ppmi = math.log(((pw + 0.15) * self.total_prop_w) / ((s_st[3] + 15.0) * d_prop_d))
                    if ppmi > 0.3:
                        v += 0.55 * ppmi * (pw / (pw + 1.5))
                else:
                    v += 0.55 * math.log1p(pw)
            if v > 0.25:
                scored.append((v, str(src)))
        if not scored:
            return {}
        scored.sort(reverse=True)
        vec = {k: val for val, k in scored[:top_k]}
        nrm = math.sqrt(sum(val * val for val in vec.values())) or 1.0
        return {k: val / nrm for k, val in vec.items()}

    @lru_cache(maxsize=1024)
    def get_prop_pmi_vec(self, tok: str, *, top_k: int = 120, debiased: bool = True) -> dict[str, float]:
        """Unit-normalized sparse world-property + bidirectional association PMI vector."""
        t_st = self.tok_stats.get(tok)
        if t_st is None:
            return {}
        scored: dict[str, float] = {}
        t_pd = t_st[3] + 15.0
        t_fd = t_st[0] + 15.0
        for dst, fw, pw in self._conn.execute(
            "SELECT dst, fwd_w, prop_w FROM dir_edges WHERE src=? AND (prop_w > 0 OR fwd_w > 0)",
            (tok,),
        ):
            d_st = self.tok_stats.get(dst)
            if d_st is None:
                continue
            v = 0.0
            if pw > 0.0:
                if debiased:
                    pmi = math.log(((pw + 0.15) * self.total_prop_w) / (t_pd * (d_st[4] + 15.0)))
                    if pmi > 0.2:
                        v += 1.2 * pmi * (pw / (pw + 1.5))
                else:
                    v += 1.2 * math.log1p(pw)
            if fw > 0.0:
                if debiased:
                    fpmi = math.log(((fw + 0.15) * self.total_fwd_w) / (t_fd * (d_st[1] + 15.0)))
                    if fpmi > 0.2:
                        v += 0.7 * fpmi * (fw / (fw + 1.5))
                else:
                    v += 0.7 * math.log1p(fw)
            if v > 0.25:
                k = str(dst)
                if v > scored.get(k, 0.0):
                    scored[k] = v
        t_pd_in = t_st[4] + 15.0
        t_fd_in = t_st[1] + 15.0
        for src, fw, pw in self._conn.execute(
            "SELECT src, fwd_w, prop_w FROM dir_edges WHERE dst=? AND (prop_w > 0 OR fwd_w > 0)",
            (tok,),
        ):
            s_st = self.tok_stats.get(src)
            if s_st is None:
                continue
            v = 0.0
            if pw > 0.0:
                if debiased:
                    pmi = math.log(((pw + 0.15) * self.total_prop_w) / ((s_st[3] + 15.0) * t_pd_in))
                    if pmi > 0.2:
                        v += 1.1 * pmi * (pw / (pw + 1.5))
                else:
                    v += 1.1 * math.log1p(pw)
            if fw > 0.0:
                if debiased:
                    fpmi = math.log(((fw + 0.15) * self.total_fwd_w) / ((s_st[0] + 15.0) * t_fd_in))
                    if fpmi > 0.2:
                        v += 0.6 * fpmi * (fw / (fw + 1.5))
                else:
                    v += 0.6 * math.log1p(fw)
            if v > 0.25:
                k = str(src)
                if v > scored.get(k, 0.0):
                    scored[k] = v
        if not scored:
            return {}
        top_items = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        nrm = math.sqrt(sum(val * val for _, val in top_items)) or 1.0
        return {k: val / nrm for k, val in top_items}

    def build_clause_vec(
        self,
        stems: Sequence[str],
        *,
        role: str,
        debiased: bool = True,
    ) -> dict[str, float]:
        """Build unit-normalized IDF-weighted sparse KB vector for a clause (role='cause'|'effect'|'prop')."""
        acc: dict[str, float] = defaultdict(float)
        for st in stems[:10]:
            w_idf = self.idf(st)
            acc[st] += 0.45 * w_idf
            if role == "cause":
                vec = self.get_fwd_pmi_vec(st, debiased=debiased)
            elif role == "effect":
                vec = self.get_bwd_pmi_vec(st, debiased=debiased)
            else:
                vec = self.get_prop_pmi_vec(st, debiased=debiased)
            for k, val in vec.items():
                acc[k] += w_idf * val
        if not acc:
            return {}
        nrm = math.sqrt(sum(v * v for v in acc.values())) or 1.0
        return {k: v / nrm for k, v in acc.items()}

    # ------------------------------------------------------------------
    # Exact 10,240-Bit BSC Event-Frame Paraphrase Retrieval
    # ------------------------------------------------------------------

    @lru_cache(maxsize=1024)
    def _head_postings(self, stem: str, limit: int = 100) -> tuple[int, ...]:
        rows = self._conn.execute(
            "SELECT head_id FROM head_postings WHERE stem=? LIMIT ?",
            (stem, limit),
        ).fetchall()
        return tuple(int(r[0]) for r in rows)

    @lru_cache(maxsize=1024)
    def _tail_postings(self, stem: str, limit: int = 100) -> tuple[int, ...]:
        rows = self._conn.execute(
            "SELECT DISTINCT head_id FROM tail_postings WHERE stem=? LIMIT ?",
            (stem, limit),
        ).fetchall()
        return tuple(int(r[0]) for r in rows)

    @lru_cache(maxsize=1024)
    def _fetch_head(self, head_id: int) -> tuple[int, str, int, int] | None:
        row = self._conn.execute(
            "SELECT head_hv, head_stems, has_neg, has_person_y FROM event_heads WHERE head_id=?",
            (head_id,),
        ).fetchone()
        if row is None:
            return None
        return (
            self.canonicalizer.bytes_to_hv(bytes(row[0])),
            str(row[1]),
            int(row[2]),
            int(row[3]),
        )

    @lru_cache(maxsize=1024)
    def _fetch_tails(self, head_id: int) -> tuple[tuple[str, str, str, int], ...]:
        rows = self._conn.execute(
            "SELECT rel_group, role, tail_stems, has_neg FROM event_tails WHERE head_id=? LIMIT 28",
            (head_id,),
        ).fetchall()
        return tuple((str(r[0]), str(r[1]), str(r[2]), int(r[3])) for r in rows)

    def retrieve_matching_heads(
        self,
        text: str,
        *,
        top_k: int = 16,
        use_quotient: bool = True,
    ) -> list[tuple[float, int, str, int]]:
        """Retrieve top-K ATOMIC/ConceptNet event heads ranked by exact 10,240-bit BSC similarity."""
        stems, neg_stems, _ = extract_negation_scoped_tokens(text)
        if not stems:
            return []
        q_hv = self.canonicalizer.encode_stems_hv(
            stems, neg_stems=neg_stems, idf_map=self.idf_map, use_quotient=use_quotient
        )
        cand_counts: Counter[int] = Counter()
        query_stems = sorted(set(stems), key=lambda s: -self.idf(s))[:6]
        for s in query_stems:
            w = self.idf(s)
            for hid in self._head_postings(s):
                cand_counts[hid] += w
            if use_quotient:
                rep = self.canonicalizer.quotient_rep(s)
                if rep != s:
                    for hid in self._head_postings(rep):
                        cand_counts[hid] += 0.7 * w

        if not cand_counts:
            return []
        # Rerank top-48 posting hits via exact 10,240-bit BSC Hamming similarity!
        scored: list[tuple[float, int, str, int]] = []
        for hid, _ in cand_counts.most_common(48):
            hd = self._fetch_head(hid)
            if hd is None:
                continue
            h_hv, h_stems_s, h_neg, has_py = hd
            sim = float(hamming_sim10240(q_hv, h_hv)) / float(D_UNIFIED)
            if sim > 0.04:
                scored.append((sim, hid, h_stems_s, has_py))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:top_k]

    def bsc_event_frame_score(
        self,
        cause_text: str,
        effect_text: str,
        *,
        use_quotient: bool = True,
    ) -> tuple[float, float]:
        """Score ``(cause_text -> effect_text)`` via 10,240-bit BSC event-frame paraphrase retrieval.

        Returns ``(support_score, hinder_penalty)`` combining:
        - Forward retrieval: match ``cause_text`` against ATOMIC/CN ``event_heads`` via 10,240-bit
          BSC, then measure exact 10,240-bit BSC + IDF stem match against expected forward tails
          (``fwd_effect``, ``fwd_want``, ``fwd_react``) and negative ``hinder`` tails.
        - Backward retrieval: match ``effect_text`` against ``event_heads`` (``bwd_cause`` tails)
          and against ``tail_postings`` (reverse-indexed causes -> ``head_hv`` BSC match!).
        """
        c_stems, c_neg, _ = extract_negation_scoped_tokens(cause_text)
        e_stems, e_neg, _ = extract_negation_scoped_tokens(effect_text)
        if not c_stems or not e_stems:
            return (0.0, 0.0)

        c_hv = self.canonicalizer.encode_stems_hv(
            c_stems, neg_stems=c_neg, idf_map=self.idf_map, use_quotient=use_quotient
        )
        e_hv = self.canonicalizer.encode_stems_hv(
            e_stems, neg_stems=e_neg, idf_map=self.idf_map, use_quotient=use_quotient
        )
        c_set = set(c_stems)
        e_set = set(e_stems)

        fwd_support = 0.0
        fwd_hinder = 0.0

        # 1. Forward: cause_text -> matching heads -> expected effect tails vs effect_text
        cause_heads = self.retrieve_matching_heads(cause_text, top_k=4, use_quotient=use_quotient)
        for h_sim, hid, _h_st, _has_py in cause_heads:
            best_t_sup = 0.0
            best_t_hin = 0.0
            for rgrp, _role, t_stems_s, t_neg in self._fetch_tails(hid):
                t_st = t_stems_s.split()
                if not t_st:
                    continue
                t_set = set(t_st)
                # Fast pre-check: exact stem overlap OR Quotient E-Graph overlap before HV encode
                overlap = t_set & e_set
                if use_quotient and not overlap:
                    overlap = {self.canonicalizer.quotient_rep(x) for x in t_set} & {
                        self.canonicalizer.quotient_rep(x) for x in e_set
                    }
                if not overlap:
                    continue
                idf_ov = sum(self.idf(x) for x in overlap) / max(1.0, sum(self.idf(x) for x in t_set))
                if idf_ov < 0.20:
                    continue
                t_hv = self.canonicalizer.encode_stems_hv(
                    t_st,
                    neg_stems=(t_st if t_neg else ()),
                    idf_map=self.idf_map,
                    use_quotient=use_quotient,
                )
                tsim = max(0.0, float(hamming_sim10240(e_hv, t_hv)) / float(D_UNIFIED))
                comb = 0.65 * tsim + 0.35 * min(1.0, idf_ov)
                if rgrp in {"fwd_effect", "fwd_want", "fwd_react"}:
                    if comb > best_t_sup:
                        best_t_sup = comb
                elif rgrp == "hinder":
                    if comb > best_t_hin:
                        best_t_hin = comb
            fwd_support = max(fwd_support, h_sim * best_t_sup)
            fwd_hinder = max(fwd_hinder, h_sim * best_t_hin)

        # 2. Backward A: effect_text -> matching heads -> bwd_cause tails vs cause_text
        bwd_support = 0.0
        eff_heads = self.retrieve_matching_heads(effect_text, top_k=4, use_quotient=use_quotient)
        for h_sim, hid, _h_st, _has_py in eff_heads:
            best_b = 0.0
            for rgrp, _role, t_stems_s, t_neg in self._fetch_tails(hid):
                if rgrp != "bwd_cause":
                    continue
                t_st = t_stems_s.split()
                if not t_st:
                    continue
                t_set = set(t_st)
                overlap = t_set & c_set
                if use_quotient and not overlap:
                    overlap = {self.canonicalizer.quotient_rep(x) for x in t_set} & {
                        self.canonicalizer.quotient_rep(x) for x in c_set
                    }
                if not overlap:
                    continue
                idf_ov = sum(self.idf(x) for x in overlap) / max(1.0, sum(self.idf(x) for x in t_set))
                if idf_ov < 0.20:
                    continue
                t_hv = self.canonicalizer.encode_stems_hv(
                    t_st,
                    neg_stems=(t_st if t_neg else ()),
                    idf_map=self.idf_map,
                    use_quotient=use_quotient,
                )
                tsim = max(0.0, float(hamming_sim10240(c_hv, t_hv)) / float(D_UNIFIED))
                comb = 0.65 * tsim + 0.35 * min(1.0, idf_ov)
                if comb > best_b:
                    best_b = comb
            bwd_support = max(bwd_support, h_sim * best_b)

        # 3. Backward B (Reverse Tail -> Head!): effect_text matches an ATOMIC effect tail -> check cause_text vs head_hv!
        rev_cands: Counter[int] = Counter()
        for s in sorted(e_set, key=lambda x: -self.idf(x))[:3]:
            w = self.idf(s)
            for hid in self._tail_postings(s):
                rev_cands[hid] += w
        rev_support = 0.0
        for hid, _ in rev_cands.most_common(12):
            hd = self._fetch_head(hid)
            if hd is None:
                continue
            h_hv, _h_st, _h_neg, _has_py = hd
            csim = max(0.0, float(hamming_sim10240(c_hv, h_hv)) / float(D_UNIFIED))
            if csim > 0.12:
                # Verify tail match quality
                best_e = 0.0
                for rgrp, _role, t_stems_s, _tn in self._fetch_tails(hid):
                    if rgrp in {"fwd_effect", "fwd_want", "fwd_react"}:
                        t_set = set(t_stems_s.split())
                        ov = t_set & e_set
                        if ov:
                            val = sum(self.idf(x) for x in ov) / max(1.0, sum(self.idf(x) for x in t_set))
                            if val > best_e:
                                best_e = val
                rev_support = max(rev_support, csim * min(1.0, best_e))

        total_sup = fwd_support + 0.85 * bwd_support + 0.70 * rev_support
        return (total_sup, fwd_hinder)

    def bsc_role_frame_score(
        self,
        prefix_text: str,
        blank_text: str,
        *,
        use_quotient: bool = True,
    ) -> tuple[float, float]:
        """Score WinoGrande ``PersonX`` vs ``PersonY`` affinity via ATOMIC event frames."""
        b_stems, b_neg, _ = extract_negation_scoped_tokens(blank_text)
        if not b_stems:
            return (0.0, 0.0)
        b_hv = self.canonicalizer.encode_stems_hv(
            b_stems, neg_stems=b_neg, idf_map=self.idf_map, use_quotient=use_quotient
        )
        b_set = set(b_stems)

        heads = self.retrieve_matching_heads(prefix_text, top_k=14, use_quotient=use_quotient)
        score_x = 0.0
        score_o = 0.0
        for h_sim, hid, _h_st, has_py in heads:
            mult = 1.6 if has_py else 1.0
            for _rgrp, role, t_stems_s, t_neg in self._fetch_tails(hid):
                if role not in {"x", "o"}:
                    continue
                t_st = t_stems_s.split()
                if not t_st:
                    continue
                ov = set(t_st) & b_set
                if not ov:
                    continue
                t_hv = self.canonicalizer.encode_stems_hv(
                    t_st,
                    neg_stems=(t_st if t_neg else ()),
                    idf_map=self.idf_map,
                    use_quotient=use_quotient,
                )
                sim = max(0.0, float(hamming_sim10240(b_hv, t_hv)) / float(D_UNIFIED))
                val = h_sim * mult * sim
                if role == "x":
                    score_x = max(score_x, val)
                else:
                    score_o = max(score_o, val)
        return (score_x, score_o)
