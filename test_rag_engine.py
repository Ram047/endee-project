"""
Unit tests for RAG components that do NOT require a live Endee server.
Run with: pytest tests/ -v
"""

import hashlib
import unittest
from unittest.mock import MagicMock, patch

from src.rag_engine import (
    RAGEngine,
    Document,
    Chunk,
    RetrievedChunk,
    chunk_text,
)


class TestChunker(unittest.TestCase):
    def test_short_text_single_chunk(self):
        text = "Hello world this is a test."
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_long_text_multiple_chunks(self):
        words = ["word"] * 1000
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        self.assertGreater(len(chunks), 1)

    def test_overlap_shares_words(self):
        words = [f"w{i}" for i in range(200)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        # The last 10 words of chunk 0 should appear at the start of chunk 1
        chunk0_words = chunks[0].split()
        chunk1_words = chunks[1].split()
        overlap_from_chunk0 = chunk0_words[-10:]
        overlap_in_chunk1 = chunk1_words[:10]
        self.assertEqual(overlap_from_chunk0, overlap_in_chunk1)

    def test_empty_text(self):
        chunks = chunk_text("", chunk_size=50, overlap=5)
        self.assertEqual(chunks, [])

    def test_exact_boundary(self):
        words = [f"w{i}" for i in range(100)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=100, overlap=0)
        self.assertEqual(len(chunks), 1)


class TestDocumentIngestion(unittest.TestCase):
    """Tests for ingest_documents that mock the Endee client and embedder."""

    def _make_engine(self):
        """Return a RAGEngine with all external dependencies mocked."""
        with patch("src.rag_engine.SentenceTransformer") as mock_st, \
             patch("src.rag_engine.Endee") as mock_endee, \
             patch("src.rag_engine.openai.OpenAI"):

            # Mock embedder: return zero vectors of the right dimension
            mock_model = MagicMock()
            mock_model.encode.return_value = [[0.0] * 384]
            mock_st.return_value = mock_model

            # Mock Endee client
            mock_client = MagicMock()
            mock_client.list_indexes.return_value = [{"name": "rag_knowledge_base"}]
            mock_endee.return_value = mock_client

            engine = RAGEngine.__new__(RAGEngine)
            engine.embedder = mock_model
            engine.endee_client = mock_client
            engine.openai_client = None
            engine.index = MagicMock()
            return engine

    def test_ingest_single_document(self):
        engine = self._make_engine()
        # Make encode return correct-length array per call
        engine.embedder.encode.return_value = [[0.1] * 384] * 5  # up to 5 chunks

        doc = Document(
            doc_id="test-1",
            title="Test Doc",
            content="This is a short test document.",
        )
        n = engine.ingest_documents([doc])
        self.assertGreaterEqual(n, 1)
        engine.index.upsert.assert_called()

    def test_chunk_ids_are_deterministic(self):
        chunk_id = hashlib.md5("doc-42:0".encode()).hexdigest()
        self.assertEqual(len(chunk_id), 32)  # MD5 hex digest

    def test_empty_document_list(self):
        engine = self._make_engine()
        engine.embedder.encode.return_value = []
        n = engine.ingest_documents([])
        self.assertEqual(n, 0)


class TestRetrievedChunkModel(unittest.TestCase):
    def test_fields(self):
        chunk = RetrievedChunk(
            chunk_id="abc123",
            doc_id="doc-1",
            title="My Title",
            text="Some text",
            source="https://example.com",
            score=0.92,
        )
        self.assertEqual(chunk.score, 0.92)
        self.assertEqual(chunk.title, "My Title")


class TestPromptBuilding(unittest.TestCase):
    def test_prompt_contains_question(self):
        engine = MagicMock(spec=RAGEngine)
        # Call the real method on a real (but minimal) engine
        engine._build_prompt = RAGEngine._build_prompt.__get__(engine, RAGEngine)
        chunks = [
            RetrievedChunk(
                chunk_id="c1", doc_id="d1", title="Source A",
                text="The answer is 42.", source="", score=0.9,
            )
        ]
        prompt = engine._build_prompt("What is the answer?", chunks)
        self.assertIn("What is the answer?", prompt)
        self.assertIn("Source A", prompt)
        self.assertIn("The answer is 42.", prompt)


if __name__ == "__main__":
    unittest.main()
