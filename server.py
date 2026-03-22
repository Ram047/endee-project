"""
FastAPI server — exposes the RAG pipeline as a REST API.

Endpoints:
  POST /ingest          — ingest raw text documents
  POST /ask             — ask a question (full RAG pipeline)
  GET  /search          — pure vector search (no LLM generation)
  GET  /health          — health check
  DELETE /index         — drop and recreate the index
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.rag_engine import Document, RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG-Endee API",
    description="Retrieval-Augmented Generation powered by Endee vector database",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared RAG engine instance
_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    documents: list[dict[str, str]] = Field(
        ...,
        description="List of documents. Each dict must have 'doc_id', 'title', 'content'. "
                    "Optional: 'source'.",
        example=[
            {
                "doc_id": "policy-001",
                "title": "Refund Policy",
                "content": "Our refund policy allows returns within 30 days...",
                "source": "https://example.com/policy",
            }
        ],
    )


class IngestResponse(BaseModel):
    status: str
    vectors_inserted: int


class AskRequest(BaseModel):
    question: str = Field(..., example="What is the refund policy?")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")


class SourceModel(BaseModel):
    title: str
    source: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceModel]


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text_preview: str
    source: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "rag-endee"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    engine = get_engine()
    docs: list[Document] = []
    for d in req.documents:
        if not all(k in d for k in ("doc_id", "title", "content")):
            raise HTTPException(status_code=422, detail="Each document must have 'doc_id', 'title', 'content'.")
        docs.append(Document(
            doc_id=d["doc_id"],
            title=d["title"],
            content=d["content"],
            source=d.get("source", ""),
        ))
    n = engine.ingest_documents(docs)
    return IngestResponse(status="success", vectors_inserted=n)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    engine = get_engine()
    response = engine.ask(req.question, top_k=req.top_k)
    return AskResponse(
        question=response.question,
        answer=response.answer,
        sources=[SourceModel(**s) for s in response.sources],
    )


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(5, ge=1, le=20),
) -> SearchResponse:
    engine = get_engine()
    chunks = engine.retrieve(q, top_k=top_k)
    hits = [
        SearchHit(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            title=c.title,
            text_preview=c.text[:200],
            source=c.source,
            score=round(c.score, 4),
        )
        for c in chunks
    ]
    return SearchResponse(query=q, results=hits)


@app.delete("/index")
def reset_index() -> dict[str, str]:
    engine = get_engine()
    engine.delete_index()
    # Re-initialise so the index is recreated immediately
    engine._ensure_index()
    return {"status": "index reset successfully"}
