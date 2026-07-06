# Web URL QA Agentic Backend

An agentic FastAPI backend for question answering over a single URL. The system ingests either a web page or PDF, chunks the extracted content with metadata, stores embeddings in memory, and answers user questions with hybrid retrieval plus reranking.

## Features

- URL ingestion for HTML pages and PDFs.
- PDF extraction with Docling.
- HTML extraction that removes common boilerplate and groups visible content by heading hierarchy.
- Chunk metadata for source URL, content type, labels, section paths, hierarchy levels, and chunk order.
- Sentence Transformers MiniLM embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- In-memory document store with FAISS HNSW vector indexing.
- Hybrid retrieval using dense vectors, BM25 keyword search, metadata matching, and exact phrase/token overlap.
- Reranking with semantic and lexical scoring.
- Gemini 2.5 Flash for final grounded answers.
- Separate async LangGraph workflows for ingestion and question answering.

## Architecture

```text
app/
  api/
    routes.py              FastAPI routes
  core/
    config.py              App settings and environment handling
  graphs/
    ingestion_graph.py     Async URL ingestion workflow
    qa_graph.py            Async retrieval and answer workflow
  ingestion/
    html_loader.py         Clean HTML extraction and section labeling
    pdf_loader.py          Docling-based PDF extraction
    chunker.py             HTML/PDF chunk creation
  models/
    schemas.py             API request and response models
  retrieval/
    embeddings.py          MiniLM embedding service
    hybrid.py              HNSW, BM25, metadata, and exact-match retrieval
    reranker.py            Semantic and lexical reranking
  storage/
    in_memory.py           In-memory chunks, metadata, BM25, and FAISS index
  main.py                  FastAPI app factory
```

## Tech Stack

- FastAPI
- LangGraph
- LangChain
- Gemini 2.5 Flash
- Sentence Transformers MiniLM
- FAISS HNSW
- BM25
- Docling
- BeautifulSoup

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY="your-gemini-api-key"
```

The app also supports:

```env
GOOGLE_API_KEY="your-gemini-api-key"
GEMINI-API-KEY="your-gemini-api-key"
```

Do not commit `.env` to GitHub.

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```http
GET http://localhost:8000/health
```

## API

### Ingest a URL

```http
POST http://localhost:8000/api/ingest
Content-Type: application/json
```

```json
{
  "url": "https://example.com/document-or-page"
}
```

Example response:

```json
{
  "document_id": "uuid",
  "status": "queued",
  "message": "Ingestion has started. Poll the status endpoint before asking questions."
}
```

### Check Ingestion Status

```http
GET http://localhost:8000/api/documents/{document_id}
```

Wait until the response has:

```json
{
  "status": "completed"
}
```

### Ask a Question

```http
POST http://localhost:8000/api/query
Content-Type: application/json
```

```json
{
  "document_id": "uuid",
  "question": "What is the main conclusion?",
  "top_k": 5
}
```

The response includes the generated answer and the source chunks used for grounding.

## How It Works

1. The user submits a URL.
2. The ingestion graph downloads the URL.
3. If the response is a PDF, Docling extracts structured text.
4. If the response is HTML, the loader extracts visible main content and groups it by heading hierarchy.
5. Chunks are embedded with MiniLM and stored in memory.
6. FAISS HNSW indexes the embeddings.
7. BM25 indexes searchable content plus metadata.
8. Query-time retrieval combines dense search, BM25, metadata matching, and exact lexical overlap.
9. Retrieved chunks are reranked.
10. Gemini answers using only the retrieved context.

## Limitations

- Storage is in memory, so documents are lost when the server restarts.
- First-time embedding/model loading can be slow.
- Some JavaScript-heavy websites may expose little useful HTML without a browser renderer.
- Docling extraction quality depends on the PDF structure.
- This is a development backend; use persistent storage and a worker queue before production deployment.

## GitHub Notes

- Keep `.env`, `.venv`, caches, local model files, and generated artifacts out of Git.
- Re-ingest documents after changing chunking or retrieval logic because existing in-memory chunks use the old logic.

