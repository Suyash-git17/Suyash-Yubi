"""Weightless Hybrid Policy RAG: BM25 + Pure-NumPy Bigram TF-IDF fused via RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from voiceguard.models import PolicyClause, PolicyCorpus, RetrievedPolicy, SpeakerRole, Utterance

_TOKEN_RE = re.compile(r"[a-z0-9%]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _ngrams(tokens: list[str]) -> list[str]:
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def load_policy_corpus(path: Path) -> PolicyCorpus:
    """Load versioned YAML policy corpus from disk."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PolicyCorpus.model_validate(raw)


class HybridPolicyRetriever:
    """Zero-neural-weight hybrid retriever combining BM25 and TF-IDF via RRF."""

    def __init__(self, corpus: PolicyCorpus, rrf_k: int = 60) -> None:
        self.corpus = corpus
        self.rrf_k = rrf_k
        self._policies = corpus.policies
        self._documents = [self._policy_to_text(p) for p in self._policies]
        self._tokenized_docs = [_tokenize(doc) for doc in self._documents]
        self._bm25 = BM25Okapi(self._tokenized_docs) if self._tokenized_docs else None

        # Pure-NumPy unigram+bigram TF-IDF matrix (no scikit-learn/scipy bloat)
        doc_terms = [_ngrams(toks) for toks in self._tokenized_docs]
        vocab: dict[str, int] = {}
        df: Counter[str] = Counter()
        for terms in doc_terms:
            for t in set(terms):
                df[t] += 1
                if t not in vocab:
                    vocab[t] = len(vocab)

        self._vocab = vocab
        n_docs = len(doc_terms)
        n_terms = len(vocab)
        self._idf = np.zeros(n_terms, dtype=np.float64)
        for term, idx in vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        mat = np.zeros((n_docs, n_terms), dtype=np.float64)
        for doc_idx, terms in enumerate(doc_terms):
            counts = Counter(terms)
            for term, cnt in counts.items():
                col = vocab[term]
                mat[doc_idx, col] = (1.0 + math.log(cnt)) * self._idf[col]
            norm = np.linalg.norm(mat[doc_idx])
            if norm > 0:
                mat[doc_idx] /= norm
        self._tfidf_matrix = mat

    @staticmethod
    def _policy_to_text(policy: PolicyClause) -> str:
        parts = [
            policy.policy_id,
            policy.title,
            policy.category,
            policy.regulatory_ref,
            policy.summary,
            " ".join(policy.must_do),
            " ".join(policy.must_not_do),
            " ".join(policy.keywords),
        ]
        return " ".join(parts)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        if len(self._policies) == 0 or not self._vocab:
            return np.zeros(len(self._policies), dtype=np.float64)
        terms = _ngrams(_tokenize(query))
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        counts = Counter(terms)
        for term, cnt in counts.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = (1.0 + math.log(cnt)) * self._idf[col]
        norm = np.linalg.norm(q_vec)
        if norm == 0:
            return np.zeros(len(self._policies), dtype=np.float64)
        q_vec /= norm
        return self._tfidf_matrix @ q_vec

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedPolicy]:
        """Retrieve top-K policy clauses using BM25 + TF-IDF Reciprocal Rank Fusion."""
        if not self._policies or not query.strip():
            return []

        query_tokens = _tokenize(query)
        bm25_scores = (
            self._bm25.get_scores(query_tokens)
            if self._bm25 is not None and query_tokens
            else np.zeros(len(self._policies))
        )
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        tfidf_scores = self._tfidf_scores(query)
        tfidf_order = np.argsort(-tfidf_scores)
        tfidf_ranks = {int(idx): rank + 1 for rank, idx in enumerate(tfidf_order)}

        fused: list[tuple[int, float]] = []
        for idx in range(len(self._policies)):
            score = (1.0 / (self.rrf_k + bm25_ranks[idx])) + (
                1.0 / (self.rrf_k + tfidf_ranks[idx])
            )
            fused.append((idx, float(score)))

        fused.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedPolicy] = []
        for idx, score in fused[:top_k]:
            results.append(
                RetrievedPolicy(
                    policy=self._policies[idx],
                    rrf_score=round(score, 6),
                    bm25_rank=bm25_ranks[idx],
                    tfidf_rank=tfidf_ranks[idx],
                )
            )
        return results

    def retrieve_for_transcript(
        self, utterances: list[Utterance], top_k: int = 5
    ) -> list[RetrievedPolicy]:
        """Retrieve relevant policies across agent turns and sliding conversation windows."""
        if not utterances:
            return []

        aggregated: dict[str, RetrievedPolicy] = {}
        queries: list[str] = []

        agent_text = " ".join(
            u.text for u in utterances if u.speaker in (SpeakerRole.AI_AGENT, SpeakerRole.UNKNOWN)
        )
        if agent_text.strip():
            queries.append(agent_text)

        for i in range(len(utterances)):
            window = " ".join(u.text for u in utterances[i : i + 3])
            if window.strip():
                queries.append(window)

        for q in queries:
            for hit in self.retrieve(q, top_k=top_k):
                pid = hit.policy.policy_id
                existing = aggregated.get(pid)
                if existing is None or hit.rrf_score > existing.rrf_score:
                    aggregated[pid] = hit

        ranked = sorted(aggregated.values(), key=lambda r: r.rrf_score, reverse=True)
        return ranked[:top_k]
