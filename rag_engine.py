"""
RAG Engine — Retrieval-Augmented Generation using Endee as the vector store.

Flow:
  1. Ingest documents → chunk → embed → upsert into Endee index
  2. At query time → embed question → retrieve top-k chunks from Endee → generate answer via LLM
"""

from __future__ import annotations

import hashlib
import logging
import os
import textwrap
from dataclasses import dataclass
from typing import Any

import openai
from endee import Endee, Precision
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENDEE_HOST        = os.getenv("ENDEE_HOST", "http://localhost:8080")
ENDEE_AUTH_TOKEN  = os.getenv("ENDEE_AUTH_TOKEN", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
INDEX_NAME        = os.getenv("INDEX_NAME", "rag_knowledge_base")
EMBED_MODEL       = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")   # 384-dim
EMBED_DIMENSION   = 384
CHUNK_SIZE        = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP     = int(os.getenv("CHUNK_OVERLAP", "64"))
TOP_K             = int(os.getenv("TOP_K", "5"))
LLM_MODEL         = os.getenv("LLM_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A raw document to be ingested."""
    doc_id: str
    title: str
    content: str
    source: str = ""


@dataclass
class Chunk:
    """A text chunk ready to be embedded and stored."""
    chunk_id: str
    doc_id: str
    title: str
    text: str
    chunk_index: int
    source: str = ""


@dataclass
class RetrievedChunk:
    """A chunk returned by Endee with its similarity score."""
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    score: float


@dataclass
class RAGResponse:
    """Final RAG answer with provenance."""
    question: str
    answer: str
    sources: list[dict[str, Any]]
    retrieved_chunks: list[RetrievedChunk]


# ---------------------------------------------------------------------------
# Text chunker
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Sliding-window chunker at the character level.
    Splits on word boundaries to avoid cutting mid-word.
    """
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

class RAGEngine:
    """
    Orchestrates ingestion and retrieval-augmented generation backed by Endee.
    """

    def __init__(self) -> None:
        # Embedding model (runs locally, no API key needed)
        logger.info("Loading embedding model: %s", EMBED_MODEL)
        self.embedder = SentenceTransformer(EMBED_MODEL)

        # Endee client
        logger.info("Connecting to Endee at %s", ENDEE_HOST)
        self.endee_client = Endee(ENDEE_AUTH_TOKEN if ENDEE_AUTH_TOKEN else None)
        self.endee_client.set_base_url(f"{ENDEE_HOST}/api/v1")

        # OpenAI client (for generation)
        if OPENAI_API_KEY:
            self.openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
        else:
            self.openai_client = None
            logger.warning("OPENAI_API_KEY not set — generation step will be skipped.")

        self._ensure_index()

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def _ensure_index(self) -> None:
        """Create the Endee index if it doesn't already exist."""
        existing = [idx["name"] for idx in self.endee_client.list_indexes()]
        if INDEX_NAME not in existing:
            logger.info("Creating Endee index '%s' (dim=%d, cosine, INT8)", INDEX_NAME, EMBED_DIMENSION)
            self.endee_client.create_index(
                name=INDEX_NAME,
                dimension=EMBED_DIMENSION,
                space_type="cosine",
                precision=Precision.INT8,
            )
        else:
            logger.info("Using existing Endee index '%s'", INDEX_NAME)
        self.index = self.endee_client.get_index(name=INDEX_NAME)

    def delete_index(self) -> None:
        """Drop the Endee index entirely (useful for re-ingestion)."""
        self.endee_client.delete_index(INDEX_NAME)
        logger.info("Deleted index '%s'", INDEX_NAME)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_documents(self, documents: list[Document]) -> int:
        """
        Chunk, embed, and upsert a list of documents into Endee.
        Returns the total number of vectors inserted.
        """
        all_chunks: list[Chunk] = []
        for doc in documents:
            raw_chunks = chunk_text(doc.content)
            for idx, text in enumerate(raw_chunks):
                chunk_id = hashlib.md5(f"{doc.doc_id}:{idx}".encode()).hexdigest()
                all_chunks.append(Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=text,
                    chunk_index=idx,
                    source=doc.source,
                ))

        logger.info("Embedding %d chunks …", len(all_chunks))
        texts = [c.text for c in all_chunks]
        embeddings = self.embedder.encode(texts, batch_size=64, show_progress_bar=True)

        vectors = [
            {
                "id": chunk.chunk_id,
                "vector": embedding.tolist(),
                "meta": {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "source": chunk.source,
                },
            }
            for chunk, embedding in zip(all_chunks, embeddings)
        ]

        # Endee supports large batch upserts
        BATCH_SIZE = 500
        total = 0
        for i in range(0, len(vectors), BATCH_SIZE):
            batch = vectors[i : i + BATCH_SIZE]
            self.index.upsert(batch)
            total += len(batch)
            logger.info("Upserted %d / %d vectors", total, len(vectors))

        return total

    def ingest_text_file(self, filepath: str, title: str | None = None) -> int:
        """Convenience helper: ingest a plain-text file as a single document."""
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        doc_id = hashlib.md5(filepath.encode()).hexdigest()
        doc_title = title or os.path.basename(filepath)
        return self.ingest_documents([Document(
            doc_id=doc_id,
            title=doc_title,
            content=content,
            source=filepath,
        )])

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        """
        Embed the question and perform approximate nearest-neighbour search in Endee.
        Returns the top-k most semantically similar chunks.
        """
        q_vec = self.embedder.encode([question])[0].tolist()
        raw_results = self.index.query(vector=q_vec, top_k=top_k)

        chunks: list[RetrievedChunk] = []
        for r in raw_results:
            meta = r.get("meta", {})
            chunks.append(RetrievedChunk(
                chunk_id=r.get("id", ""),
                doc_id=meta.get("doc_id", ""),
                title=meta.get("title", ""),
                text=meta.get("text", ""),
                source=meta.get("source", ""),
                score=r.get("similarity", 0.0),
            ))
        return chunks

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _build_prompt(self, question: str, chunks: list[RetrievedChunk]) -> str:
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[{i}] Source: {chunk.title}\n{textwrap.fill(chunk.text, width=120)}"
            )
        context = "\n\n".join(context_parts)

        return f"""You are a knowledgeable assistant. Answer the question below using ONLY the provided context.
If the answer cannot be found in the context, say "I don't have enough information to answer that."
Always cite the source number(s) in square brackets (e.g., [1], [2]) when referencing information.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    def generate(self, question: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        """Call the LLM to produce an answer grounded in the retrieved chunks."""
        if self.openai_client is None:
            # Fallback: return a formatted context dump without LLM
            lines = [f"[{i+1}] ({c.score:.3f}) {c.title}: {c.text[:200]}…"
                     for i, c in enumerate(retrieved_chunks)]
            return "Retrieved context (no LLM configured):\n" + "\n".join(lines)

        prompt = self._build_prompt(question, retrieved_chunks)
        response = self.openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Full RAG pipeline
    # ------------------------------------------------------------------

    def ask(self, question: str, top_k: int = TOP_K) -> RAGResponse:
        """
        End-to-end RAG: retrieve relevant chunks from Endee, then generate an answer.
        """
        logger.info("Retrieving top-%d chunks for: %s", top_k, question)
        chunks = self.retrieve(question, top_k=top_k)

        logger.info("Generating answer …")
        answer = self.generate(question, chunks)

        sources = []
        seen = set()
        for c in chunks:
            if c.doc_id not in seen:
                seen.add(c.doc_id)
                sources.append({"title": c.title, "source": c.source, "score": round(c.score, 4)})

        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            retrieved_chunks=chunks,
        )
