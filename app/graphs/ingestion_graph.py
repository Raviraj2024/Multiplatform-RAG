from typing import Any, TypedDict

import httpx
from langgraph.graph import END, StateGraph

from app.core.config import get_settings
from app.ingestion.chunker import chunk_html_sections, chunk_pdf_sections
from app.ingestion.html_loader import extract_labeled_sections
from app.ingestion.pdf_loader import extract_pdf_sections
from app.models.schemas import IngestionStatus
from app.retrieval.embeddings import embedding_service
from app.storage.in_memory import ChunkRecord, document_store


class IngestionState(TypedDict, total=False):
    document_id: str
    url: str
    is_pdf: bool
    raw_html: str
    pdf_bytes: bytes
    chunks: list[ChunkRecord]
    error: str


async def mark_running(state: IngestionState) -> IngestionState:
    await document_store.set_status(state["document_id"], IngestionStatus.running)
    return state


async def load_source(state: IngestionState) -> IngestionState:
    url = state["url"]
    settings = get_settings()
    async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    path = str(response.url).lower().split("?", 1)[0]
    state["is_pdf"] = path.endswith(".pdf") or "application/pdf" in content_type
    if state["is_pdf"]:
        state["pdf_bytes"] = response.content
    else:
        state["raw_html"] = response.text
    return state


async def chunk_source(state: IngestionState) -> IngestionState:
    if state["is_pdf"]:
        sections = await extract_pdf_sections(state["pdf_bytes"])
        chunks = chunk_pdf_sections(state["document_id"], state["url"], sections)
    else:
        sections = extract_labeled_sections(state["raw_html"], state["url"])
        chunks = chunk_html_sections(state["document_id"], state["url"], sections)

    if not chunks:
        raise ValueError("No readable content was extracted from the URL.")

    state["chunks"] = chunks
    return state


async def embed_chunks(state: IngestionState) -> IngestionState:
    texts = [chunk.content for chunk in state["chunks"]]
    embeddings = await embedding_service.embed_documents(texts)
    for chunk, embedding in zip(state["chunks"], embeddings, strict=True):
        chunk.embedding = embedding
    return state


async def persist_chunks(state: IngestionState) -> IngestionState:
    await document_store.save_chunks(state["document_id"], state["chunks"])
    return state


async def fail_ingestion(state: IngestionState) -> IngestionState:
    await document_store.set_status(
        state["document_id"],
        IngestionStatus.failed,
        state.get("error", "Ingestion failed."),
    )
    return state


async def guarded_node(
    state: IngestionState,
    node,
) -> IngestionState:
    try:
        return await node(state)
    except Exception as exc:
        state["error"] = str(exc)
        return state


async def guarded_load_source(state: IngestionState) -> IngestionState:
    return await guarded_node(state, load_source)


async def guarded_chunk_source(state: IngestionState) -> IngestionState:
    return await guarded_node(state, chunk_source)


async def guarded_embed_chunks(state: IngestionState) -> IngestionState:
    return await guarded_node(state, embed_chunks)


async def guarded_persist_chunks(state: IngestionState) -> IngestionState:
    return await guarded_node(state, persist_chunks)


def route_after_step(state: IngestionState) -> str:
    return "fail" if state.get("error") else "continue"


def build_ingestion_graph():
    graph = StateGraph(IngestionState)
    graph.add_node("mark_running", mark_running)
    graph.add_node("load_source", guarded_load_source)
    graph.add_node("chunk_source", guarded_chunk_source)
    graph.add_node("embed_chunks", guarded_embed_chunks)
    graph.add_node("persist_chunks", guarded_persist_chunks)
    graph.add_node("fail", fail_ingestion)

    graph.set_entry_point("mark_running")
    graph.add_edge("mark_running", "load_source")
    graph.add_conditional_edges(
        "load_source",
        route_after_step,
        {"continue": "chunk_source", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "chunk_source",
        route_after_step,
        {"continue": "embed_chunks", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "embed_chunks",
        route_after_step,
        {"continue": "persist_chunks", "fail": "fail"},
    )
    graph.add_conditional_edges(
        "persist_chunks",
        route_after_step,
        {"continue": END, "fail": "fail"},
    )
    graph.add_edge("fail", END)
    return graph.compile()


ingestion_graph = build_ingestion_graph()
