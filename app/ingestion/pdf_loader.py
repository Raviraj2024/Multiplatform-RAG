import asyncio
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter
from docling.document_converter import PdfFormatOption


@dataclass(slots=True)
class PdfSection:
    title: str
    level: int
    section_path: list[str]
    text: str


async def extract_pdf_sections(pdf_bytes: bytes) -> list[PdfSection]:
    return await asyncio.to_thread(_extract_pdf_sections, pdf_bytes)


def _extract_pdf_sections(pdf_bytes: bytes) -> list[PdfSection]:
    with TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "source.pdf"
        pdf_path.write_bytes(pdf_bytes)

        pipeline_options = PdfPipelineOptions(do_ocr=False)
        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            },
        )
        result = converter.convert(str(pdf_path))
        markdown = result.document.export_to_markdown()
        return _markdown_to_sections(markdown)


def _markdown_to_sections(markdown: str) -> list[PdfSection]:
    sections: list[PdfSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = "Document"
    current_level = 0
    current_parts: list[str] = []

    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        heading = _parse_heading(line)
        if heading:
            _flush_section(
                sections=sections,
                title=current_title,
                level=current_level,
                section_path=[title for _, title in heading_stack] or ["Document"],
                parts=current_parts,
            )
            current_parts = []
            current_level, current_title = heading
            heading_stack = [
                (level, title) for level, title in heading_stack if level < current_level
            ]
            heading_stack.append((current_level, current_title))
        else:
            current_parts.append(_clean_markdown_line(line))

    _flush_section(
        sections=sections,
        title=current_title,
        level=current_level,
        section_path=[title for _, title in heading_stack] or ["Document"],
        parts=current_parts,
    )
    return sections


def _parse_heading(line: str) -> tuple[int, str] | None:
    if not line.startswith("#"):
        return None
    marker, _, title = line.partition(" ")
    if not marker or any(char != "#" for char in marker):
        return None
    title = title.strip()
    if not title:
        return None
    return min(len(marker), 6), title


def _flush_section(
    sections: list[PdfSection],
    title: str,
    level: int,
    section_path: list[str],
    parts: list[str],
) -> None:
    text = "\n".join(part for part in parts if part)
    if text:
        sections.append(
            PdfSection(
                title=title,
                level=level,
                section_path=section_path,
                text=text,
            )
        )


def _clean_markdown_line(line: str) -> str:
    return " ".join(line.replace("<!-- image -->", "").split())
