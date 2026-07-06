from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from app.graphs.ingestion_graph import ingestion_graph
from app.graphs.qa_graph import qa_graph
from app.models.schemas import (
    DocumentStatusResponse,
    IngestionStatus,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    UrlIngestRequest,
    UrlIngestResponse,
)
from app.storage.in_memory import document_store

router = APIRouter()


@router.post("/ingest", response_model=UrlIngestResponse)
async def ingest_url(
    payload: UrlIngestRequest,
    background_tasks: BackgroundTasks,
) -> UrlIngestResponse:
    document = await document_store.create_document(str(payload.url))
    background_tasks.add_task(
        ingestion_graph.ainvoke,
        {"document_id": document.id, "url": document.source_url},
    )
    return UrlIngestResponse(
        document_id=document.id,
        status=document.status,
        message="Ingestion has started. Poll the status endpoint before asking questions.",
    )


@router.get("/documents/{document_id}", response_model=DocumentStatusResponse)
async def document_status(document_id: str) -> DocumentStatusResponse:
    document = await document_store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentStatusResponse(
        document_id=document.id,
        status=document.status,
        source_url=document.source_url,
        chunk_count=len(document.chunks),
        error=document.error,
    )


@router.post("/query", response_model=QueryResponse)
async def query_document(payload: QueryRequest) -> QueryResponse:
    document = await document_store.get_document(payload.document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if document.status != IngestionStatus.completed:
        detail = {
            "message": "Document is not ready for querying.",
            "status": document.status.value,
            "error": document.error,
            "hint": "Poll /api/documents/{document_id} until status is completed.",
        }
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=detail,
        )

    result = await qa_graph.ainvoke(
        {
            "document_id": payload.document_id,
            "question": payload.question,
            "top_k": payload.top_k or 5,
        }
    )
    sources = [
        SourceChunk(
            chunk_id=chunk.id,
            score=score,
            content=chunk.content,
            metadata=chunk.metadata,
        )
        for chunk, score in result.get("sources", [])
    ]
    return QueryResponse(
        document_id=payload.document_id,
        answer=result.get("answer", ""),
        sources=sources,
    )
