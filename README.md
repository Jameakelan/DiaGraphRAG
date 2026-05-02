# DiaGraphRAG: Graph-Based Retrieval-Augmented Generation for Diabetes Knowledge Question Answering

DiaGraphRAG is a proof of concept for healthcare question answering over diabetes knowledge. It combines local retrieval over Thai diabetes documents with graph-aware expansion across entities, relationships, document sections, and community reports.

The project is inspired by the GraphRAG indexing and query-time summarization pattern from Edge et al. (2024), *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. In this POC, the global corpus is narrowed to diabetes-related clinical and educational content, with answers generated in Thai from retrieved evidence only.

![DiaGraphRAG pipeline](docs/assets/diagraph-rag-pipeline.svg)

## Goal

The goal is to test whether Graph RAG can improve diabetes knowledge question answering by retrieving both local text evidence and graph-derived community context.

This matters for healthcare QA because diabetes concepts are connected across symptoms, diagnostic tests, lab thresholds, complications, treatments, and guideline-style recommendations. A vector-only retriever can find semantically similar chunks, while graph expansion can pull in adjacent entities such as `FPG`, `HbA1c`, `OGTT`, `insulin`, `prediabetes`, and diabetes complications.

## Current POC

![DiaGraphRAG chat UI](docs/assets/diagraph-rag-chat.svg)

The current implementation provides:

- A FastAPI backend for synchronous and streaming chat.
- A Vite frontend chat widget that streams tokens with Server-Sent Events.
- Local Ollama embeddings and generation.
- A LangChain `InMemoryVectorStore`.
- `GraphRetriever` traversal over graph metadata.
- Thai-focused diabetes source data under `souces/data`.
- Source reporting so answers can show the retrieved evidence.

## Graph RAG Concept

DiaGraphRAG follows the local-to-global idea in two phases.

At indexing time, source documents are converted into text units. Entities and relationships are extracted or attached as metadata, and graph/community artifacts are serialized as LangChain-compatible documents.

At query time, the system retrieves semantically relevant nodes, expands through graph edges, assembles local text units and community reports, and asks the LLM to answer only from that context.

In this repository, the graph-aware retriever currently uses these edges:

```python
GRAPH_EDGES = [
    ("entities", "entities"),
    ("communities", "communities"),
    ("section", "section"),
    ("document_id", "document_id"),
]
```

The selected document types are:

```python
SELECTED_GRAPH_TYPES = {"text_unit", "community_report"}
```

## Architecture

```text
Thai diabetes documents
        |
        v
Text units + graph metadata
        |
        v
langchain_graph_rag_documents.jsonl
        |
        v
InMemoryVectorStore + Ollama embeddings
        |
        v
GraphRetriever with eager graph expansion
        |
        v
Thai answer generation with Ollama LLM
        |
        v
FastAPI response or SSE token stream
```

## Repository Layout

```text
app/
  data.py        # Loads local JSONL graph documents.
  dia_rag.py     # DiaGraphRAG retrieval and answer pipeline.
  main.py        # FastAPI app and streaming endpoint.
  models.py      # API request and response schemas.

src/
  main.js        # Browser chat UI.
  styles.css     # Tailwind-based UI styles.

souces/
  data/
    text_units.jsonl
    langchain_graph_rag_documents.jsonl
  pdf/
    example_doc_load.pdf
    example2.pdf

notebooks/
  dev.ipynb      # Development notebook for data loading and OCR experiments.
```

## Requirements

Python dependencies are tracked in `requirements-dev.txt`.

The runtime also expects:

- Python virtual environment at `.venv`.
- Ollama installed and running.
- Ollama models:
  - `all-minilm` for embeddings.
  - `llama3.2:1b` for answer generation.
- Tesseract and Thai language data if regenerating OCR/text extraction from Thai PDFs.

## Run Backend

Start Ollama:

```bash
ollama serve
```

Prepare models once:

```bash
ollama pull all-minilm
ollama pull llama3.2:1b
```

Install Python dependencies and start the API:

```bash
cd /Users/logan/DiaRAG
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8001
```

Open the API docs:

```text
http://127.0.0.1:8001/docs
```

## Run Frontend

```bash
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

The Vite dev server proxies `/api` requests to `http://127.0.0.1:8001`.

## API

Health check:

```http
GET /health
```

Non-streaming chat:

```http
POST /api/chat
Content-Type: application/json

{
  "question": "FPG HbA1c และ OGTT คืออะไร",
  "limit": 8
}
```

Streaming chat:

```http
GET /api/chat/stream?q=FPG%20HbA1c%20และ%20OGTT%20คืออะไร&limit=8
```

The stream endpoint emits:

- `start`
- `sources`
- `token`
- `rag_error`
- `done`

## Example UI Flow

1. User asks a diabetes question in Thai.
2. The backend embeds the question with Ollama.
3. `GraphRetriever` retrieves relevant text units and expands through graph metadata.
4. The system prompt instructs the LLM to answer in Thai using only retrieved context.
5. The frontend streams the answer and appends source snippets.

## Healthcare Scope

This is a technical POC, not a medical decision-support system. It should not be used as clinical advice. The current dataset is local and limited, and answers are constrained by the quality and coverage of the indexed source documents.

## Limitations

- Uses in-memory vector storage, so indexing is rebuilt at startup.
- Uses local Ollama models, so answer quality depends on installed model capability.
- OCR quality depends on PDF quality and Tesseract language data.
- Graph/community artifacts are precomputed and loaded from JSONL.
- No clinical validation, safety evaluation, or production monitoring is included.

## Future Work

- Persist vectors in a production vector database.
- Add explicit entity and relationship extraction pipeline.
- Add community detection and community report generation scripts.
- Evaluate against Thai diabetes QA benchmarks.
- Add citation formatting and page-level provenance.
- Add medical safety filters and abstention tests.

## Reference

```bibtex
@misc{edge2024localglobalgraphrag,
      title={From Local to Global: A Graph RAG Approach to Query-Focused Summarization},
      author={Darren Edge and Ha Trinh and Newman Cheng and Joshua Bradley and Alex Chao and Apurva Mody and Steven Truitt and Dasha Metropolitansky and Robert Osazuwa Ness and Jonathan Larson},
      year={2024},
      eprint={2404.16130},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2404.16130},
}
```
