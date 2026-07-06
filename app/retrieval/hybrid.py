from collections import defaultdict
import re
from typing import Any

import faiss
import numpy as np

from app.core.config import get_settings
from app.retrieval.embeddings import embedding_service
from app.storage.in_memory import ChunkRecord, DocumentRecord


async def hybrid_retrieve(
    document: DocumentRecord,
    question: str,
    top_k: int | None = None,
) -> list[tuple[ChunkRecord, float]]:
    if not document.index or not document.bm25 or not document.chunks:
        return []

    settings = get_settings()
    dense_top_k = min(settings.dense_top_k, len(document.chunks))
    bm25_top_k = min(settings.bm25_top_k, len(document.chunks))

    dense_scores = await _dense_scores(document, question, dense_top_k)
    bm25_scores = _bm25_scores(document, question, bm25_top_k)
    metadata_scores = _metadata_scores(document, question)
    exact_scores = _exact_content_scores(document, question)

    combined: dict[str, float] = defaultdict(float)
    for chunk_id, score in dense_scores.items():
        combined[chunk_id] += 0.35 * score
    for chunk_id, score in bm25_scores.items():
        combined[chunk_id] += 0.40 * score
    for chunk_id, score in metadata_scores.items():
        combined[chunk_id] += 0.15 * score
    for chunk_id, score in exact_scores.items():
        combined[chunk_id] += 0.10 * score

    chunk_by_id = {chunk.id: chunk for chunk in document.chunks}
    limit = top_k or settings.rerank_top_k
    return [
        (chunk_by_id[chunk_id], score)
        for chunk_id, score in sorted(
            combined.items(),
            key=lambda item: item[1],
            reverse=True,
        )[: max(limit * 3, limit)]
        if chunk_id in chunk_by_id
    ]


async def _dense_scores(
    document: DocumentRecord,
    question: str,
    top_k: int,
) -> dict[str, float]:
    query = np.array([await embedding_service.embed_query(question)], dtype="float32")
    faiss.normalize_L2(query)
    scores, indexes = document.index.search(query, top_k)
    results: dict[str, float] = {}
    for score, index in zip(scores[0], indexes[0], strict=True):
        if index < 0:
            continue
        results[document.index_chunk_ids[index]] = float(score)
    return _normalize_scores(results)


def _bm25_scores(
    document: DocumentRecord,
    question: str,
    top_k: int,
) -> dict[str, float]:
    tokens = _tokenize(question)
    scores = document.bm25.get_scores(tokens)
    best_indexes = np.argsort(scores)[::-1][:top_k]
    return _normalize_scores(
        {
            document.chunks[index].id: float(scores[index])
            for index in best_indexes
            if scores[index] > 0
        }
    )


def _metadata_scores(
    document: DocumentRecord,
    question: str,
) -> dict[str, float]:
    query_tokens = set(_tokenize(question))
    scores: dict[str, float] = {}
    for chunk in document.chunks:
        metadata_text = " ".join(_flatten_metadata(chunk.metadata))
        metadata_tokens = set(_tokenize(metadata_text))
        overlap = len(query_tokens & metadata_tokens)
        if overlap:
            scores[chunk.id] = overlap / max(len(query_tokens), 1)
    return scores


def _exact_content_scores(
    document: DocumentRecord,
    question: str,
) -> dict[str, float]:
    query_tokens = _meaningful_tokens(question)
    if not query_tokens:
        return {}

    question_text = " ".join(query_tokens)
    scores: dict[str, float] = {}
    for chunk in document.chunks:
        searchable = f"{chunk.content} {' '.join(_flatten_metadata(chunk.metadata))}"
        chunk_tokens = _meaningful_tokens(searchable)
        if not chunk_tokens:
            continue

        token_set = set(chunk_tokens)
        coverage = len(set(query_tokens) & token_set) / len(set(query_tokens))
        phrase_bonus = 0.0
        chunk_text = " ".join(chunk_tokens)
        if question_text and question_text in chunk_text:
            phrase_bonus = 1.0
        elif len(query_tokens) >= 3:
            trigrams = {
                " ".join(query_tokens[index : index + 3])
                for index in range(len(query_tokens) - 2)
            }
            phrase_bonus = 0.5 if any(trigram in chunk_text for trigram in trigrams) else 0.0

        score = min(1.0, (0.75 * coverage) + (0.25 * phrase_bonus))
        if score > 0:
            scores[chunk.id] = score
    return scores


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    if max_score <= 0:
        return scores
    return {key: value / max_score for key, value in scores.items()}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", text.lower())


def _meaningful_tokens(text: str) -> list[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
    return [token for token in _tokenize(text) if token not in stopwords]


def _flatten_metadata(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _flatten_metadata(nested)]
    if isinstance(value, list | tuple | set):
        return [item for nested in value for item in _flatten_metadata(nested)]
    return [str(value)]
