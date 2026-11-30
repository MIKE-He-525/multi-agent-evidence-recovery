from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?", re.UNICODE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "their", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "with", "would",
}


def tokenize(text: str, remove_stopwords: bool = False) -> List[str]:
    tokens = [m.group(0).lower().replace("’", "'") for m in TOKEN_RE.finditer(text)]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    return tokens


def keyword_overlap_scores(query: str, documents: Sequence[str]) -> List[float]:
    q = set(tokenize(query, remove_stopwords=True))
    if not q:
        q = set(tokenize(query))
    scores: List[float] = []
    for document in documents:
        d = set(tokenize(document, remove_stopwords=True))
        scores.append(len(q & d) / max(1, len(q)))
    return scores


def bm25_scores(
    query: str,
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    if not documents:
        return []
    doc_tokens = [tokenize(document) for document in documents]
    query_tokens = tokenize(query, remove_stopwords=True) or tokenize(query)
    n_docs = len(doc_tokens)
    avgdl = sum(len(doc) for doc in doc_tokens) / max(1, n_docs)
    document_frequency: Counter[str] = Counter()
    term_frequencies: List[Counter[str]] = []
    for doc in doc_tokens:
        tf = Counter(doc)
        term_frequencies.append(tf)
        document_frequency.update(tf.keys())

    scores = [0.0] * n_docs
    for term in query_tokens:
        df = document_frequency.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for i, (doc, tf) in enumerate(zip(doc_tokens, term_frequencies)):
            freq = tf.get(term, 0)
            if not freq:
                continue
            norm = freq + k1 * (1.0 - b + b * len(doc) / max(avgdl, 1e-9))
            scores[i] += idf * (freq * (k1 + 1.0) / norm)
    return scores


def rank(scores: Sequence[float]) -> List[int]:
    return sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))

