from typing import Any
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.ingestion.html_loader import HtmlSection
from app.ingestion.pdf_loader import PdfSection
from app.storage.in_memory import ChunkRecord


def chunk_html_sections(
    document_id: str,
    source_url: str,
    sections: list[HtmlSection],
) -> list[ChunkRecord]:
    splitter = _splitter()
    chunks: list[ChunkRecord] = []
    for section_index, section in enumerate(sections):
        section_context = " > ".join(section.section_path)
        chunk_source = f"{section_context}\n{section.text}"
        for chunk_index, text in enumerate(splitter.split_text(chunk_source)):
            chunks.append(
                _chunk(
                    document_id=document_id,
                    content=text,
                    metadata={
                        "source_url": source_url,
                        "content_type": "html",
                        "label": section.label,
                        "section_path": section.section_path,
                        "hierarchy_level": section.level,
                        "section_index": section_index,
                        "chunk_index": chunk_index,
                    },
                )
            )
    return chunks


def chunk_pdf_sections(
    document_id: str,
    source_url: str,
    sections: list[PdfSection],
) -> list[ChunkRecord]:
    splitter = _splitter()
    chunks: list[ChunkRecord] = []
    for section_index, section in enumerate(sections):
        for chunk_index, text in enumerate(splitter.split_text(section.text)):
            chunks.append(
                _chunk(
                    document_id=document_id,
                    content=text,
                    metadata={
                        "source_url": source_url,
                        "content_type": "pdf",
                        "title": section.title,
                        "section_path": section.section_path,
                        "hierarchy_level": section.level,
                        "section_index": section_index,
                        "chunk_index": chunk_index,
                    },
                )
            )
    return chunks


def _splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _chunk(document_id: str, content: str, metadata: dict[str, Any]) -> ChunkRecord:
    return ChunkRecord(
        id=str(uuid4()),
        document_id=document_id,
        content=content,
        metadata=metadata,
    )
