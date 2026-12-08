"""Contrastive Latent-Fluent ITL (Stage S16).

Automatically discovers K orthogonal polar qualitative state dimensions
(e.g., positive<->negative, win<->lose, intact<->broken, large<->small, hot<->cold,
heavy<->light, open<->closed, polite<->rude) strictly from open lexical/commonsense
antonym & synonym graphs (OEWN 2024 + ConceptNet 5.7) + ATOMIC-2020 event reactions
(``xReact``, ``oReact``, ``xAttr``, ``xEffect``, ``HinderedBy``) — ZERO manual domain
schemas, ZERO neural networks, pure Python 3.11+ stdlib!

Supports:
1. Damped signed label propagation over the merged signed lexical graph ``(E+, E-)``.
2. Event-to-Fluent projection ``(PreFluent -> PostFluent)`` mapping arbitrary action/event
   verbs & nouns through ATOMIC-2020 + ConceptNet causal/reaction neighborhoods.
3. Compositional negation-scoped polarity flipping (``not``, ``never``, ``no one``,
   ``failed to``, ``unable``, ``without`` invert predicate fluent signs).
4. Strictly-train contrastive Hebbian-covariance transition refinement ``W_{cause->effect}``
   shrunk toward the identity diagonal, frozen before evaluation.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from research.event_commonsense_s16.quotient_bsc import (
    STOPWORDS,
    extract_negation_scoped_tokens,
)


class ContrastiveLatentFluentITL:
    """Non-neural polar qualitative state discovery and fluent transition learner."""

    def __init__(self, num_axes: int = 16) -> None:
        self.num_axes: int = max(1, int(num_axes))
        self.axis_seeds: list[tuple[str, str]] = []
        # Lexical fluent vectors: stem -> tuple[float, ...] of length K in [-1, +1]
        self._lex_fluents: dict[str, tuple[float, ...]] = {}
        # Event-projected PostFluent & PreFluent vectors for action/event words
        self._post_fluents: dict[str, tuple[float, ...]] = {}
        self._pre_fluents: dict[str, tuple[float, ...]] = {}
        # Antonym lookup (for exact negation-aware antonym parity scoring)
        self._antonyms: dict[str, set[str]] = {}
        # Learned K x K directional transition matrix (Cause -> Effect), initialized to I_K
        self._W: list[list[float]] = [
            [1.0 if i == j else 0.0 for j in range(self.num_axes)]
            for i in range(self.num_axes)
        ]
        self._frozen: bool = False
        self._kb_ref: Any | None = None

    def freeze(self) -> None:
        self._frozen = True

    def discover_from_kb(self, kb: Any) -> dict[str, Any]:
        """Discover K orthogonal polar fluent dimensions directly from ``EventualityKB``."""
        if self._frozen:
            raise RuntimeError("ContrastiveLatentFluentITL is frozen")
        self._kb_ref = kb
        syn_m = kb.load_synonym_map_for_discovery() if hasattr(kb, "load_synonym_map_for_discovery") else kb.synonym_map
        res = self.discover_from_graphs(
            antonym_map=kb.antonym_map,
            synonym_map=syn_m,
            kb=kb,
        )
        del syn_m
        return res

    def discover_from_graphs(
        self,
        *,
        antonym_map: Mapping[str, Mapping[str, float]],
        synonym_map: Mapping[str, Mapping[str, float]],
        kb: Any | None = None,
    ) -> dict[str, Any]:
        """Run automatic hub-pair axis discovery + 4-step damped signed label propagation."""
        if self._frozen:
            raise RuntimeError("ContrastiveLatentFluentITL is frozen")

        # 1. Clean signed graph (E+, E-) restricting to alphabetic content stems
        e_neg: dict[str, dict[str, float]] = defaultdict(dict)
        e_pos: dict[str, dict[str, float]] = defaultdict(dict)
        self._antonyms = defaultdict(set)

        for a, nbrs in antonym_map.items():
            if len(a) <= 2 or not a.isalpha() or a in STOPWORDS:
                continue
            items_iter = nbrs.items() if isinstance(nbrs, Mapping) else ((b, 2.5) for b in nbrs)
            for b, w in items_iter:
                if a == b or len(b) <= 2 or not b.isalpha() or b in STOPWORDS:
                    continue
                if w >= 1.5:
                    e_neg[a][b] = max(e_neg[a].get(b, 0.0), float(w))
                    e_neg[b][a] = max(e_neg[b].get(a, 0.0), float(w))
                    self._antonyms[a].add(b)
                    self._antonyms[b].add(a)

        for a, nbrs in synonym_map.items():
            if a not in e_neg and len(nbrs) > 10:
                continue
            if len(a) <= 2 or not a.isalpha() or a in STOPWORDS:
                continue
            for b, w in nbrs.items():
                if a == b or len(b) <= 2 or not b.isalpha() or b in STOPWORDS:
                    continue
                if w >= 1.8 and b not in e_neg.get(a, ()):
                    e_pos[a][b] = max(e_pos[a].get(b, 0.0), float(w))
                    e_pos[b][a] = max(e_pos[b].get(a, 0.0), float(w))

        # 2-hop same-pole closure: if a & b share strong antonyms, add mild positive link
        # (capped to nodes with <= 12 antonyms to avoid hub collapse)
        for pivot, anbrs in list(e_neg.items()):
            if not (2 <= len(anbrs) <= 10):
                continue
            top_a = sorted(anbrs.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            for i in range(len(top_a)):
                u, wu = top_a[i]
                for j in range(i + 1, len(top_a)):
                    v, wv = top_a[j]
                    if v not in e_neg.get(u, ()):
                        inc = 0.45 * min(wu, wv)
                        e_pos[u][v] = e_pos[u].get(v, 0.0) + inc
                        e_pos[v][u] = e_pos[v].get(u, 0.0) + inc

        # 2. Rank candidate antonym seed pairs by combined neighborhood richness & KB coverage
        cand_pairs: list[tuple[float, str, str]] = []
        seen_p: set[tuple[str, str]] = set()
        for a, nbrs in e_neg.items():
            for b, w in nbrs.items():
                pair = (a, b) if a < b else (b, a)
                if pair in seen_p:
                    continue
                seen_p.add(pair)
                deg_a = len(e_neg[a]) + 0.5 * len(e_pos.get(a, ()))
                deg_b = len(e_neg[b]) + 0.5 * len(e_pos.get(b, ()))
                # Prefer balanced high-connectivity antonym hubs (avoid obscure 1-edge pairs)
                kb_boost = 1.0
                if kb is not None:
                    sa = kb.tok_stats.get(a)
                    sb = kb.tok_stats.get(b)
                    da = (sa[0] + sa[1] + sa[3] + sa[4]) if sa else 0.0
                    db = (sb[0] + sb[1] + sb[3] + sb[4]) if sb else 0.0
                    kb_boost = math.log1p(min(da, db) + 1.0)
                score = w * math.sqrt(max(1.0, deg_a * deg_b)) * kb_boost
                cand_pairs.append((score, pair[0], pair[1]))
        cand_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

        # 3. Greedily select K orthogonal axes & run 4-step damped signed label propagation
        axes_scores: list[dict[str, float]] = []
        self.axis_seeds = []
        covered_strength: dict[str, float] = defaultdict(float)

        for _sc, pa, pb in cand_pairs:
            if len(axes_scores) >= self.num_axes:
                break
            if covered_strength[pa] >= 0.45 or covered_strength[pb] >= 0.45:
                continue

            # Initialize seed polarity (+1 on pa, -1 on pb)
            f: dict[str, float] = {pa: 1.0, pb: -1.0}
            active: set[str] = {pa, pb}
            for _step in range(4):
                # Expand frontier 1 hop from active nodes
                next_nodes: set[str] = set(active)
                for u in active:
                    for v in e_neg.get(u, ()):
                        next_nodes.add(v)
                    for v in e_pos.get(u, ()):
                        next_nodes.add(v)
                new_f: dict[str, float] = {}
                for u in next_nodes:
                    num = 0.0
                    den = 1.5
                    for v, w in e_pos.get(u, {}).items():
                        fv = f.get(v, 0.0)
                        if fv != 0.0:
                            num += w * fv
                            den += w
                    for v, w in e_neg.get(u, {}).items():
                        fv = f.get(v, 0.0)
                        if fv != 0.0:
                            num -= 1.25 * w * fv
                            den += 1.25 * w
                    prev = f.get(u, 0.0)
                    val = 0.30 * prev + 0.70 * math.tanh(num / den)
                    if abs(val) >= 0.08:
                        new_f[u] = val
                # Pin exact seed anchors
                new_f[pa] = 1.0
                new_f[pb] = -1.0
                f = new_f
                # Keep active frontier bounded to strongest <= 1500 nodes per axis for speed & sharpness
                if len(f) > 1500:
                    top_items = sorted(f.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:1500]
                    f = dict(top_items)
                active = set(f.keys())

            if len(f) < 4:
                continue
            self.axis_seeds.append((pa, pb))
            axes_scores.append(f)
            for u, val in f.items():
                covered_strength[u] = max(covered_strength[u], abs(val))

        k_found = len(axes_scores)
        if k_found < self.num_axes:
            self.num_axes = max(1, k_found)
            self._W = [
                [1.0 if i == j else 0.0 for j in range(self.num_axes)]
                for i in range(self.num_axes)
            ]

        # 4. Assemble compact per-stem K-dim lexical fluent vectors
        all_nodes: set[str] = set()
        for f in axes_scores:
            all_nodes.update(f.keys())
        self._lex_fluents = {}
        for u in all_nodes:
            vec = tuple(round(axes_scores[k].get(u, 0.0), 4) for k in range(self.num_axes))
            if any(abs(x) >= 0.08 for x in vec):
                self._lex_fluents[u] = vec

        # Clear cached projections (computed lazily & cached via KB on demand to save RAM!)
        self._post_fluents.clear()
        self._pre_fluents.clear()

        return {
            "num_axes_discovered": self.num_axes,
            "axis_seeds": list(self.axis_seeds),
            "lexical_fluent_vocab": len(self._lex_fluents),
            "antonym_vocab": len(self._antonyms),
        }

    def token_fluent_vec(self, stem: str, *, mode: str = "post") -> tuple[float, ...] | None:
        """Return K-dim signed fluent vector for ``stem`` (direct lexical + lazy KB projection)."""
        direct = self._lex_fluents.get(stem)
        cache = self._post_fluents if mode == "post" else self._pre_fluents
        cached = cache.get(stem)
        if cached is not None:
            return cached

        if self._kb_ref is None:
            return direct

        # Project stem through its outgoing causal/reaction/property & hinder KB neighbors (streaming!)
        edge_iter = (
            self._kb_ref.iter_out_edges(stem)
            if mode == "post"
            else self._kb_ref.iter_in_edges(stem)
        )
        k_dim = self.num_axes
        acc = [0.0] * k_dim
        tot_w = 0.0
        if direct is not None:
            for i in range(k_dim):
                acc[i] += 2.5 * direct[i]
            tot_w += 2.5

        for nbr, fw, hw, pw, _rx, _ro in edge_iter:
            nv = self._lex_fluents.get(nbr)
            if nv is None:
                continue
            pos_w = math.log1p(fw + 0.7 * pw)
            neg_w = 0.65 * math.log1p(hw)
            net = pos_w - neg_w
            if abs(net) < 0.05:
                continue
            tot_w += abs(net)
            for i in range(k_dim):
                acc[i] += net * nv[i]

        if tot_w <= 0.1:
            return direct
        out = tuple(math.tanh(acc[i] / (tot_w + 1.0)) for i in range(k_dim))
        if not any(abs(x) >= 0.03 for x in out):
            return direct
        if len(cache) < 25000:
            cache[stem] = out
        return out

    def encode_clause_fluents(
        self,
        text: str,
        *,
        mode: str = "post",
        idf_map: Mapping[str, float] | None = None,
        exclude_stems: set[str] | None = None,
    ) -> tuple[float, ...]:
        """Encode an English event clause into a K-dim signed fluent vector with negation flipping."""
        stems, neg_stems, has_neg = extract_negation_scoped_tokens(text)
        k_dim = self.num_axes
        if not stems:
            return (0.0,) * k_dim

        acc = [0.0] * k_dim
        w_sum = 0.0
        for st in stems:
            if exclude_stems and st in exclude_stems:
                continue
            fv = self.token_fluent_vec(st, mode=mode)
            if fv is None:
                continue
            w = float(idf_map.get(st, 3.0)) if idf_map is not None else 3.0
            # Direct lexical fluent tokens carry sharper polarity than projected event verbs
            if st in self._lex_fluents:
                w *= 1.6
            sign = -1.0 if st in neg_stems else 1.0
            for i in range(k_dim):
                acc[i] += sign * w * fv[i]
            w_sum += w

        if w_sum <= 0.0:
            return (0.0,) * k_dim
        # If clause has global negation (e.g. "no one voted") and none of the fluent tokens fell inside
        # the local window, apply gentle clause-level inversion
        global_flip = -0.65 if (has_neg and not (neg_stems & set(stems))) else 1.0
        nrm = math.sqrt(sum(x * x for x in acc)) or 1.0
        scale = min(1.0, w_sum / 5.0) * global_flip / nrm
        return tuple(x * scale for x in acc)

    def fit_contrastive_transitions(
        self,
        positive_pairs: Sequence[tuple[str, str]],
        negative_pairs: Sequence[tuple[str, str]],
        *,
        idf_map: Mapping[str, float] | None = None,
        shrinkage: float = 0.65,
    ) -> None:
        """Fit regularized K x K contrastive fluent transition matrix strictly on TRAIN pairs."""
        if self._frozen:
            raise RuntimeError("ContrastiveLatentFluentITL is frozen")
        k_dim = self.num_axes
        delta = [[0.0] * k_dim for _ in range(k_dim)]

        for cause_txt, eff_txt in positive_pairs:
            fc = self.encode_clause_fluents(cause_txt, mode="post", idf_map=idf_map)
            fe = self.encode_clause_fluents(eff_txt, mode="post", idf_map=idf_map)
            for i in range(k_dim):
                if fc[i] == 0.0:
                    continue
                for j in range(k_dim):
                    delta[i][j] += fc[i] * fe[j]

        for cause_txt, eff_txt in negative_pairs:
            fc = self.encode_clause_fluents(cause_txt, mode="post", idf_map=idf_map)
            fe = self.encode_clause_fluents(eff_txt, mode="post", idf_map=idf_map)
            for i in range(k_dim):
                if fc[i] == 0.0:
                    continue
                for j in range(k_dim):
                    delta[i][j] -= fc[i] * fe[j]

        max_abs = max(
            (abs(delta[i][j]) for i in range(k_dim) for j in range(k_dim)),
            default=0.0,
        )
        if max_abs > 1e-9:
            for i in range(k_dim):
                for j in range(k_dim):
                    ident = 1.0 if i == j else 0.0
                    learned = delta[i][j] / max_abs
                    self._W[i][j] = shrinkage * ident + (1.0 - shrinkage) * learned
        else:
            self._W = [[1.0 if i == j else 0.0 for j in range(k_dim)] for i in range(k_dim)]

    def score_fluent_alignment(
        self,
        cause_text: str,
        effect_text: str,
        *,
        idf_map: Mapping[str, float] | None = None,
        exclude_effect_stems: set[str] | None = None,
    ) -> float:
        """Compute signed bilinear fluent consistency ``F(cause)^T W F(effect)`` plus antonym parity."""
        fc = self.encode_clause_fluents(cause_text, mode="post", idf_map=idf_map)
        fe = self.encode_clause_fluents(
            effect_text,
            mode="post",
            idf_map=idf_map,
            exclude_stems=exclude_effect_stems,
        )
        k_dim = self.num_axes
        bilin = 0.0
        for i in range(k_dim):
            ci = fc[i]
            if ci == 0.0:
                continue
            row = self._W[i]
            s = 0.0
            for j in range(k_dim):
                s += row[j] * fe[j]
            bilin += ci * s

        # Exact negation-aware direct antonym / synonym parity check
        c_stems, c_neg, _ = extract_negation_scoped_tokens(cause_text)
        e_stems, e_neg, _ = extract_negation_scoped_tokens(effect_text)
        ant_term = 0.0
        for a in c_stems:
            ants = self._antonyms.get(a)
            if not ants:
                continue
            a_sign = -1.0 if a in c_neg else 1.0
            for b in e_stems:
                if exclude_effect_stems and b in exclude_effect_stems:
                    continue
                if b in ants:
                    b_sign = -1.0 if b in e_neg else 1.0
                    # If neither or both negated -> direct antonym opposition (-1)
                    # If exactly one negated -> negated antonym EQUIVALENCE (+1)! ("didn't win" <-> "lost")
                    ant_term -= a_sign * b_sign
        if ant_term != 0.0:
            ant_term = math.tanh(ant_term)
        return bilin + 0.45 * ant_term

    def score_clause_polarity_match(
        self,
        clause_a: str,
        clause_b: str,
        *,
        idf_map: Mapping[str, float] | None = None,
    ) -> float:
        """Symmetric fluent polarity dot product ``F(a) . F(b)`` + negation-aware antonym parity."""
        fa = self.encode_clause_fluents(clause_a, mode="post", idf_map=idf_map)
        fb = self.encode_clause_fluents(clause_b, mode="post", idf_map=idf_map)
        dot = sum(x * y for x, y in zip(fa, fb))

        a_stems, a_neg, _ = extract_negation_scoped_tokens(clause_a)
        b_stems, b_neg, _ = extract_negation_scoped_tokens(clause_b)
        ant_term = 0.0
        for a in a_stems:
            ants = self._antonyms.get(a)
            if not ants:
                continue
            sa = -1.0 if a in a_neg else 1.0
            for b in b_stems:
                if b in ants:
                    sb = -1.0 if b in b_neg else 1.0
                    ant_term -= sa * sb
        if ant_term != 0.0:
            ant_term = math.tanh(ant_term)
        return dot + 0.50 * ant_term
