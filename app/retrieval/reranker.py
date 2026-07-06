import re
from typing import Any

from app.retrieval.embeddings import embedding_service
from app.storage.in_memory import ChunkRecord


async def rerank(
    question: str,
    candidates: list[tuple[ChunkRecord, float]],
    top_k: int,
) -> list[tuple[ChunkRecord, float]]:
    if not candidates:
        return []

    query_embedding = await embedding_service.embed_query(question)
    chunk_embeddings = [chunk.embedding or [] for chunk, _ in candidates]
    reranked: list[tuple[ChunkRecord, float]] = []
    for (chunk, retrieval_score), embedding in zip(candidates, chunk_embeddings, strict=True):
        semantic_score = _cosine(query_embedding, embedding)
        lexical_score = _lexical_score(question, chunk)
        final_score = (
            (0.45 * semantic_score)
            + (0.35 * retrieval_score)
            + (0.20 * lexical_score)
        )
        reranked.append((chunk, final_score))

    return sorted(reranked, key=lambda item: item[1], reverse=True)[:top_k]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _lexical_score(question: str, chunk: ChunkRecord) -> float:
    query_tokens = _meaningful_tokens(question)
    if not query_tokens:
        return 0.0

    searchable = f"{chunk.content} {' '.join(_flatten_metadata(chunk.metadata))}"
    chunk_tokens = _meaningful_tokens(searchable)
    if not chunk_tokens:
        return 0.0

    query_set = set(query_tokens)
    chunk_set = set(chunk_tokens)
    coverage = len(query_set & chunk_set) / len(query_set)

    phrase_bonus = 0.0
    query_text = " ".join(query_tokens)
    chunk_text = " ".join(chunk_tokens)
    if query_text in chunk_text:
        phrase_bonus = 1.0
    elif len(query_tokens) >= 3:
        trigrams = {
            " ".join(query_tokens[index : index + 3])
            for index in range(len(query_tokens) - 2)
        }
        if any(trigram in chunk_text for trigram in trigrams):
            phrase_bonus = 0.5

    return min(1.0, (0.8 * coverage) + (0.2 * phrase_bonus))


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
