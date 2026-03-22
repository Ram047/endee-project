# 🔍 RAG-Endee: Retrieval-Augmented Generation with Endee Vector Database

> A production-ready RAG pipeline that uses **[Endee](https://github.com/endee-io/endee)** as the high-performance vector store, `sentence-transformers` for local embeddings, and any OpenAI-compatible LLM for answer generation.

[![CI](https://github.com/YOUR_USERNAME/rag-endee/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/rag-endee/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

1. [Project Overview & Problem Statement](#-project-overview--problem-statement)
2. [System Architecture](#-system-architecture)
3. [How Endee Is Used](#-how-endee-is-used)
4. [Project Structure](#-project-structure)
5. [Setup & Installation](#-setup--installation)
6. [Running the Project](#-running-the-project)
7. [API Reference](#-api-reference)
8. [Configuration](#-configuration)
9. [Running Tests](#-running-tests)
10. [Technical Approach](#-technical-approach)
11. [Contributing](#-contributing)

---

## 📌 Project Overview & Problem Statement

### The Problem

Large Language Models (LLMs) have a hard knowledge cutoff date and no access to proprietary or domain-specific information. When you ask a vanilla LLM about your company's refund policy, internal documentation, or recent research, it either hallucinates an answer or admits it doesn't know.

**Retrieval-Augmented Generation (RAG)** solves this by grounding the model's answers in a retrieval step: before asking the LLM to answer, we first look up the most relevant passages from a trusted knowledge base and inject them into the prompt as context.

### The Solution

This project implements a complete, production-ready RAG system with:

| Layer | Technology |
|---|---|
| **Vector storage & ANN search** | **Endee** (self-hosted, open source) |
| **Embedding (semantic encoding)** | `all-MiniLM-L6-v2` via `sentence-transformers` |
| **Answer generation** | OpenAI GPT (configurable model) |
| **REST API** | FastAPI |
| **CLI** | Built-in argparse CLI |

### Key Benefits

- **No hallucinations from known sources** — answers are grounded in your documents
- **Self-hosted vector store** — Endee runs locally; your data never leaves your infrastructure
- **Zero API cost for embeddings** — the embedding model runs entirely locally
- **Scales to millions of documents** — Endee handles up to 1B vectors on a single node
- **Transparent provenance** — every answer includes source citations

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OFFLINE INGESTION                            │
│                                                                     │
│  Raw Documents                                                      │
│  (txt, markdown,  ──► Chunker ──► Embedder ──► Endee (upsert)      │
│   API content)          │           │              │                │
│                    512-word     all-MiniLM     HNSW Index           │
│                    windows      L6-v2 (384d)   + metadata           │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                       ONLINE QUERY (RAG)                            │
│                                                                     │
│  User Question                                                      │
│       │                                                             │
│       ▼                                                             │
│  Embedder ──► query vector ──► Endee (ANN search) ──► top-k chunks │
│                                                            │        │
│                                                            ▼        │
│                                             Prompt = context+question│
│                                                            │        │
│                                                            ▼        │
│                                                     OpenAI LLM      │
│                                                            │        │
│                                                            ▼        │
│                                              Answer + citations      │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown

**1. Document Chunker** (`rag_engine.py → chunk_text`)
Splits documents into overlapping fixed-size word windows. Overlap prevents context loss at chunk boundaries.

**2. Embedding Model** (local, no API)
`sentence-transformers/all-MiniLM-L6-v2` encodes text into 384-dimensional dense vectors. Runs on CPU or GPU without any external API call.

**3. Endee Vector Database**
Receives vectors via HTTP `upsert` and answers approximate nearest-neighbour queries in sub-millisecond time. Each vector is stored alongside its metadata (title, source URL, raw text) so retrieval returns complete, ready-to-use passages.

**4. RAG Pipeline** (`RAGEngine.ask`)
Combines retrieval and generation into a single call: embed question → search Endee → build context prompt → call LLM → return structured response.

**5. FastAPI Server** (`src/server.py`)
Exposes the pipeline as REST endpoints for integration into any application.

---

## 🗄 How Endee Is Used

Endee is the **central storage and retrieval component** of the entire pipeline. It is not a peripheral dependency — the RAG system is built around it.

### Index Creation

```python
from endee import Endee, Precision

client = Endee()                        # connects to http://localhost:8080
client.set_base_url("http://localhost:8080/api/v1")

client.create_index(
    name="rag_knowledge_base",
    dimension=384,                      # matches all-MiniLM-L6-v2 output
    space_type="cosine",                # cosine similarity for text embeddings
    precision=Precision.INT8,           # 4× memory saving vs FP32, high recall
)
```

### Upserting Vectors (Ingestion)

```python
index = client.get_index("rag_knowledge_base")

index.upsert([
    {
        "id": "unique-chunk-id",
        "vector": [0.12, -0.34, ...],   # 384-dimensional embedding
        "meta": {
            "doc_id": "policy-001",
            "title": "Refund Policy",
            "text": "Items may be returned within 30 days ...",
            "source": "https://acme.com/policy",
            "chunk_index": 0,
        }
    }
])
```

Vectors are inserted in batches of 500 for throughput. Endee's HNSW index updates incrementally — no rebuilding required.

### Querying (Retrieval)

```python
results = index.query(
    vector=question_embedding,          # embed the user's question first
    top_k=5,                            # retrieve top-5 semantically similar chunks
)

# Each result: {"id": ..., "similarity": 0.87, "meta": {...}}
```

Endee performs approximate nearest-neighbour search using its optimised HNSW graph. On modern hardware (AVX2/NEON), this returns results in under 1 ms even for indices with millions of vectors.

### Why Endee Over Alternatives?

| Requirement | Endee | FAISS | Pinecone | Chroma |
|---|---|---|---|---|
| Self-hosted | ✅ | ✅ | ❌ (cloud only) | ✅ |
| HTTP API | ✅ | ❌ | ✅ | ✅ |
| Metadata storage | ✅ | ❌ | ✅ | ✅ |
| 1B vector scale | ✅ | With effort | ✅ | ❌ |
| Docker-native | ✅ | ❌ | N/A | ✅ |
| Python SDK | ✅ | ✅ | ✅ | ✅ |
| Open source | ✅ (Apache-2.0) | ✅ (MIT) | ❌ | ✅ |

Endee provides the ideal combination: **open source, self-hosted, HTTP API, metadata-aware, and massively scalable**.

---

## 📁 Project Structure

```
rag-endee/
├── src/
│   ├── __init__.py
│   ├── rag_engine.py      # Core RAG logic: chunking, embedding, Endee I/O, generation
│   ├── server.py          # FastAPI REST server
│   └── cli.py             # Command-line interface
├── scripts/
│   └── demo.py            # End-to-end demo with sample documents
├── tests/
│   └── test_rag_engine.py # Unit tests (no live Endee required)
├── data/
│   ├── artificial_intelligence.txt   # Sample knowledge base document
│   └── vector_databases.txt          # Sample knowledge base document
├── .github/
│   └── workflows/ci.yml   # GitHub Actions: test + lint on every push
├── .env.example           # Environment variable template
├── docker-compose.yml     # Full stack: Endee + RAG API
├── Dockerfile             # RAG API container
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- Docker & Docker Compose v2
- An OpenAI API key *(optional — system works without it in retrieval-only mode)*

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-endee.git
cd rag-endee
```

### Step 2: Start Endee

The fastest path is Docker:

```bash
docker run -d \
  --name endee-server \
  -p 8080:8080 \
  -v endee-data:/data \
  endeeio/endee-server:latest
```

Verify it's running:

```bash
curl http://localhost:8080/health
# or open http://localhost:8080 in your browser
```

### Step 3: Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 4: Configure Environment

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY (optional)
```

---

## 🚀 Running the Project

### Option A: Command-Line Interface

**Ingest documents from a directory:**

```bash
python -m src.cli ingest --path data/
```

**Ask a question:**

```bash
python -m src.cli ask "What is HNSW and why is it used in vector databases?"
```

**Ask with more context chunks:**

```bash
python -m src.cli ask "Explain deep learning architectures" --top-k 8
```

**Output as JSON:**

```bash
python -m src.cli ask "What is cosine similarity?" --json
```

**Reset the index:**

```bash
python -m src.cli reset
```

### Option B: FastAPI Server

```bash
uvicorn src.server:app --reload --port 8000
```

Interactive API docs: **http://localhost:8000/docs**

### Option C: Full Stack with Docker Compose

```bash
# Add your OpenAI key to .env first
docker compose up --build
```

- Endee dashboard: http://localhost:8080
- RAG API docs: http://localhost:8000/docs

### Option D: Quick Demo

```bash
python scripts/demo.py
```

Ingests three sample policy documents and runs six pre-defined questions automatically.

---

## 📡 API Reference

### `POST /ingest`

Ingest documents into Endee.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "doc_id": "policy-001",
        "title": "Return Policy",
        "content": "Items may be returned within 30 days...",
        "source": "https://example.com/policy"
      }
    ]
  }'
```

Response:
```json
{ "status": "success", "vectors_inserted": 3 }
```

### `POST /ask`

Run the full RAG pipeline.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{ "question": "How do I return a damaged item?", "top_k": 5 }'
```

Response:
```json
{
  "question": "How do I return a damaged item?",
  "answer": "If your item arrived damaged, contact support@acme.com within 48 hours with photos [1]. ACME will ship a replacement at no charge or issue a full refund at your choice [1].",
  "sources": [
    { "title": "Return Policy", "source": "https://example.com/policy", "score": 0.9134 }
  ]
}
```

### `GET /search?q=<query>&top_k=5`

Pure vector search (no LLM — returns raw chunks).

```bash
curl "http://localhost:8000/search?q=cosine+similarity&top_k=3"
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status": "ok", "service": "rag-endee"}
```

### `DELETE /index`

Drop and recreate the Endee index.

---

## 🔧 Configuration

All configuration is via environment variables (`.env` file or shell):

| Variable | Default | Description |
|---|---|---|
| `ENDEE_HOST` | `http://localhost:8080` | Endee server URL |
| `ENDEE_AUTH_TOKEN` | *(empty)* | Auth token if Endee is secured |
| `OPENAI_API_KEY` | *(empty)* | OpenAI key; omit for retrieval-only mode |
| `INDEX_NAME` | `rag_knowledge_base` | Endee index name |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformers model |
| `CHUNK_SIZE` | `512` | Words per chunk |
| `CHUNK_OVERLAP` | `64` | Overlapping words between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI model for generation |

### Embedding Model Options

| Model | Dimensions | Speed | Quality | Notes |
|---|---|---|---|---|
| `all-MiniLM-L6-v2` | 384 | ⚡ Fast | Good | Default; runs on CPU |
| `all-mpnet-base-v2` | 768 | Medium | Better | Higher quality |
| `BAAI/bge-small-en-v1.5` | 384 | ⚡ Fast | Better | Strong for RAG |

> **Note:** If you change `EMBED_MODEL`, reset the index and re-ingest all documents. Vectors from different models are not compatible.

---

## 🧪 Running Tests

Unit tests use mocks and do not require a live Endee instance:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pip install pytest-cov
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🧠 Technical Approach

### Chunking Strategy

Documents are split into **overlapping word windows** (default: 512 words, 64-word overlap). The overlap ensures that a sentence spanning a chunk boundary appears in at least one chunk in full, preventing context loss.

For production use, consider replacing the chunker with a **recursive character text splitter** that respects sentence and paragraph boundaries.

### Embedding Pipeline

Embeddings are generated locally using `sentence-transformers`. The model is downloaded once and cached by HuggingFace. Batched encoding (`batch_size=64`) maximises CPU/GPU throughput.

### Endee INT8 Precision

Vectors are stored at `INT8` precision in Endee, reducing memory consumption by approximately 4× compared to FP32. Endee's quantisation implementation maintains very high recall (>99% on standard benchmarks), making it safe for production RAG workloads.

### Prompt Engineering

The generation prompt:
1. Instructs the LLM to answer **only from the provided context**
2. Requires citation of source numbers in square brackets
3. Instructs the model to admit ignorance if the answer isn't in the context (reduces hallucination)
4. Uses a low temperature (0.2) for factual, deterministic responses

### Graceful Degradation

If `OPENAI_API_KEY` is not set, the system operates in **retrieval-only mode**: it still performs the full vector search via Endee and returns the top-k passages, but skips the LLM generation step. This is useful for evaluation, debugging, and cost-free search applications.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Write tests for new functionality
4. Run `pytest tests/ -v` and `ruff check src/` before submitting
5. Open a pull request with a clear description

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Endee](https://github.com/endee-io/endee) — the high-performance open-source vector database this project is built on
- [sentence-transformers](https://www.sbert.net/) — local embedding models
- [FastAPI](https://fastapi.tiangolo.com/) — the REST framework
- [OpenAI](https://openai.com/) — LLM generation backend
