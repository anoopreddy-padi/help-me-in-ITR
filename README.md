# help-me-in-ITR — Indian ITR Filing & Tax Regime Advisor (FY 2025-26 / AY 2026-27)

An **Applied AI + Deterministic Tax Engine** backend built with **FastAPI**, **Hybrid RAG (BM25 + Qdrant RRF)**, and **deterministic Python tax computation** to help Indian taxpayers choose the right ITR form (ITR-1 / ITR-2 / ITR-3), compare **Old vs. New Tax Regime (Section 115BAC)**, and generate citation-backed filing guidance from Form 16 / AIS PDFs or structured JSON.

---

## Key Engineering Highlights

- **Zero LLM Arithmetic:** All tax slabs, standard deductions, Section 87A rebates (with marginal relief), and 4% Health & Education Cess run in deterministic, unit-tested Python (`app/services/tax_engine.py`).
- **Hybrid Retrieval (BM25 + Dense Vectors via RRF):** Combines `BM25Okapi` exact statutory term matching (e.g., `115BAC`, `80CCD(1B)`, `87A`) with dense Qdrant embeddings (`BAAI/bge-small-en-v1.5`, 384-dim) merged via Reciprocal Rank Fusion (`k=60`).
- **Strict Citation Grounding:** Every filing instruction references indexed `doc_id` and section metadata from `data/tax_rules/`.
- **In-Memory PII Handling:** Uploaded Form 16 / AIS PDFs are parsed in memory (`BytesIO`) without writing to disk; PAN numbers and names are masked before external LLM calls.
- **Graceful Degradation:** Runs out of the box with zero external API keys (`LLM_PROVIDER=fallback`), returning exact deterministic tax math and grounded citations.

---

## Project Structure

```text
help-me-in-ITR/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI entrypoint & lifespan KB indexing
│   ├── config.py                   # Pydantic Settings (.env driven)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py               # REST API endpoints
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── itr_schemas.py          # Pydantic request/response models
│   └── services/
│       ├── __init__.py
│       ├── tax_engine.py           # Deterministic FY 2025-26 tax engine
│       ├── pdf_parser.py           # In-memory Form 16 / AIS PDF parser + PII masking
│       ├── rag_retriever.py        # Hybrid BM25 + Qdrant RRF retriever
│       ├── llm_client.py           # Groq / Ollama / deterministic fallback client
│       └── advisor_service.py      # Orchestrates TaxEngine + HybridRAG + LLM
├── data/tax_rules/                 # Seed statutory markdown knowledge base
│   ├── itr_form_eligibility.md
│   ├── section_115bac_slabs.md
│   └── deductions_80c_80d_hra.md
├── scripts/
│   └── ingest_knowledge_base.py    # CLI script to rebuild Qdrant + BM25 index
├── infra/terraform/                # AWS ECS Fargate + Secrets Manager scaffold
│   ├── main.tf
│   └── variables.tf
├── tests/
│   ├── __init__.py
│   └── test_tax_engine.py          # Unit tests for tax math & ITR routing
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── SYSTEM_DESIGN.md
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check & active provider/index status |
| `POST` | `/api/v1/ingest-kb` | Re-indexes `data/tax_rules/` into Qdrant + BM25 |
| `POST` | `/api/v1/extract-documents` | Uploads Form 16 / AIS PDFs and returns structured `TaxpayerProfile` JSON |
| `POST` | `/api/v1/analyze-itr` | Computes Old vs. New Regime comparison + grounded ITR filing plan from JSON |
| `POST` | `/api/v1/analyze-itr-pdfs` | End-to-end PDF upload → extraction → deterministic tax engine → grounded guide |
| `POST` | `/api/v1/ask-tax-rules` | Natural-language Indian tax Q&A via Hybrid Search (BM25 + Qdrant RRF) |

Interactive Swagger UI is available at `http://localhost:8000/docs`.

---

## Quick Start (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --reload --port 8000
```

## Quick Start (Docker Compose)

```bash
cp .env.example .env
docker compose up --build
```

- FastAPI Backend: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`
- Qdrant Vector DB: `http://localhost:6333/dashboard`
