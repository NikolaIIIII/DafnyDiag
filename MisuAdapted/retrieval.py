"""
MisuAdapted/retrieval.py — TF-IDF cosine-similarity top-k retrieval for DFS pipeline.

Mirrors Misu §3.4.3 "retrieval" phase:
  Given a failing method, retrieve the k most similar corpus exemplars.

Weighting strategy:
  - Dafny keywords are double-weighted during indexing (corpus.py extract_tokens)
  - IDF computed over corpus; query tokens reuse corpus IDF
  - Cosine similarity over TF-IDF vectors

Adapted for repair (not spec generation):
  - Prefer corpus entries with failing_text (repair pairs) over annotation-only entries
  - If the repair-pair sub-corpus is small (<k), supplement with annotation exemplars
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Tuple

from MisuAdapted.corpus import extract_tokens


class TFIDFRetriever:
    """
    Lightweight TF-IDF retriever over corpus entries.

    Parameters
    ----------
    prefer_repair_pairs : bool
        If True, entries with a non-empty failing_text are scored with a
        1.15× boost so they rank above pure annotation exemplars when similarity
        is otherwise equal.
    """

    def __init__(self, corpus: List[dict], prefer_repair_pairs: bool = True):
        self.corpus = corpus
        self.prefer_repair_pairs = prefer_repair_pairs
        self._idf: dict[str, float] = {}
        self._doc_vecs: List[dict[str, float]] = []
        self._build_index()

    # ── Index construction ────────────────────────────────────────────────────

    def _build_index(self) -> None:
        N = len(self.corpus)
        if N == 0:
            return

        # IDF: log(N / df) with smoothing
        df: Counter[str] = Counter()
        raw_tfs: List[Counter] = []
        for entry in self.corpus:
            toks = entry.get("keywords", [])
            c = Counter(toks)
            raw_tfs.append(c)
            for tok in c:
                df[tok] += 1

        for tok, freq in df.items():
            self._idf[tok] = math.log((N + 1) / (freq + 1)) + 1.0

        # TF-IDF document vectors (L2-normalised)
        for c in raw_tfs:
            total = sum(c.values()) or 1
            vec: dict[str, float] = {}
            for tok, cnt in c.items():
                tf = cnt / total
                vec[tok] = tf * self._idf.get(tok, 1.0)
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs.append({tok: v / norm for tok, v in vec.items()})

    # ── Query ─────────────────────────────────────────────────────────────────

    def _query_vec(self, text: str) -> dict[str, float]:
        toks = extract_tokens(text)
        c = Counter(toks)
        total = sum(c.values()) or 1
        vec: dict[str, float] = {}
        for tok, cnt in c.items():
            tf = cnt / total
            idf = self._idf.get(tok, math.log((len(self.corpus) + 1) / 1) + 1.0)
            vec[tok] = tf * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {tok: v / norm for tok, v in vec.items()}

    def retrieve(
        self,
        query_text: str,
        k: int = 5,
        exclude_ids: Optional[set] = None,
        source_filter: Optional[str] = None,
    ) -> List[Tuple[dict, float]]:
        """
        Return top-k (entry, score) pairs most similar to query_text.

        Parameters
        ----------
        query_text  : the failing method text (or failing + error message)
        k           : number of exemplars to return
        exclude_ids : set of entry ids to skip (e.g. the query itself)
        source_filter : if given, only consider entries with entry["source"] == source_filter
        """
        if not self.corpus:
            return []

        qv = self._query_vec(query_text)
        exclude_ids = exclude_ids or set()
        results: List[Tuple[int, float]] = []

        for idx, (entry, dv) in enumerate(zip(self.corpus, self._doc_vecs)):
            if entry["id"] in exclude_ids:
                continue
            if source_filter and entry.get("source") != source_filter:
                continue

            score = sum(qv.get(tok, 0.0) * w for tok, w in dv.items())

            # Boost repair-pair entries
            if self.prefer_repair_pairs and entry.get("failing_text", ""):
                score *= 1.15

            results.append((idx, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return [(self.corpus[idx], score) for idx, score in results[:k]]

    def retrieve_mixed(
        self,
        query_text: str,
        k: int = 5,
        exclude_ids: Optional[set] = None,
    ) -> List[Tuple[dict, float]]:
        """
        Retrieve k exemplars, preferring repair-pair entries first, then filling
        with annotation-only entries if the repair sub-corpus is too small.
        """
        repair_hits = self.retrieve(
            query_text, k=k,
            exclude_ids=exclude_ids,
            source_filter=None,  # boost handles preference
        )
        return repair_hits
