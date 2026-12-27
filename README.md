# help-me-in-ITR — Indian ITR Filing & Tax Regime Advisor

An **Applied AI + Deterministic Tax Engine** web application built with **FastAPI**, **Hybrid RAG (BM25 + Qdrant RRF)**, **Groq (`openai/gpt-oss-120b`)**, and an **in-memory Form 16 / AIS PDF parser**. It helps Indian taxpayers compare the **New vs. Old Tax Regime (Section 115BAC)**, identify the applicable **ITR form (ITR-1 / ITR-2 / ITR-3 / ITR-4)**, auto-fill figures from Form 16 or password-protected AIS PDFs, and ask natural-language Indian tax questions backed by statutory references.

- **Live Web App:** [https://help-me-in-itr.onrender.com/](https://help-me-in-itr.onrender.com/)
- **Live Health Check:** [https://help-me-in-itr.onrender.com/health](https://help-me-in-itr.onrender.com/health)
- **Interactive API Docs:** Append `/docs` to the live app URL (Swagger UI)

---

## Interface & 3 Core Features

![help-me-in-ITR Single-Screen UI with 3 Core Features](docs/assets/ui-annotated.png)

1. **Form 16 & Password-Protected AIS PDF Auto-Fill** — Upload one or more PDFs directly under the Compute button (with optional password unlock for AIS/Form 16). Parsed strictly in memory (`BytesIO`) with zero disk writes and PAN/Aadhaar/email PII masking; extracted salary, deduplicated bank interest, TDS, and mutual fund STCG/LTCG tables automatically populate the Taxpayer Profile and immediately update the tax comparison.
2. **Ask Indian Tax Rules (Hybrid RAG + Groq AI)** — Natural-language tax Q&A right above the regime comparison. Combines `BM25Okapi` sparse search + `Qdrant` dense embeddings merged via Reciprocal Rank Fusion (`k=60`) and section-title boosting, synthesized by Groq (`openai/gpt-oss-120b`) with a **Response | References** toggle.
3. **Deterministic Old vs. New Tax Engine** — Zero LLM arithmetic. Computes exact FY 2025-26 (AY 2026-27) Section 115BAC slabs, ₹75,000 / ₹50,000 standard deduction, Section 87A rebate with marginal relief, surcharge tiers (including the 15% equity capital gains surcharge cap), Section 111A (20%) / 112A (12.5% above ₹1.25L) special-rate capital gains, 4% Health & Education Cess, and ITR-1/2/3 routing in unit-tested Python.

---

## System Architecture

```mermaid
flowchart TB
    User["User Browser (Single-Screen Light/Dark UI)"]
    Monitor["UptimeRobot Keep-Alive (HEAD /health)"]

    subgraph Render["Render Free Tier (Python / Uvicorn)"]
        API["FastAPI Application (app/main.py & app/api/routes.py)"]

        subgraph Core["Core Services (app/services/)"]
            Advisor["AdvisorService Orchestrator"]
            Parser["PDFDocumentParser (pdfplumber + pypdf + PII Masking)"]
            Engine["DeterministicTaxEngine (Slabs, 87A, Surcharge, 111A/112A, ITR Routing)"]
            RAG["HybridRAGRetriever (BM25Okapi + Qdrant RRF k=60 + Title Boost)"]
            LLM["LLMClient (Groq API + Auto 404 Fallback + Deterministic Fallback)"]
        end

        KB[("Markdown Tax Knowledge Base (data/tax_rules/*.md)")]
        Qdrant[("In-Memory Qdrant Vector Store (384-dim Cosine)")]
    end

    Groq["Groq Cloud API (openai/gpt-oss-120b)"]

    User -->|"GET / & POST /api/v1/*"| API
    Monitor -->|"HEAD /health (every 5-10 min)"| API

    API --> Advisor
    Advisor --> Parser
    Advisor --> Engine
    Advisor --> RAG
    Advisor --> LLM

    KB -->|"Indexed on startup"| RAG
    RAG <--> Qdrant
    LLM -->|"PII-masked prompts"| Groq
```

---

## Data Flow & API Call Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Browser UI)
    participant API as FastAPI Router
    participant Parser as PDFDocumentParser
    participant Engine as DeterministicTaxEngine
    participant RAG as HybridRAGRetriever
    participant LLM as LLMClient (Groq)

    rect rgb(236, 253, 245)
        Note over User,LLM: Flow 1: Form 16 / AIS PDF Upload & Auto-Fill
        User->>API: POST /api/v1/analyze-itr-pdfs (PDF bytes + optional password)
        API->>Parser: Unlock & parse tables in memory (BytesIO, zero disk writes)
        Parser-->>API: Structured TaxpayerProfile + warnings
        API->>Engine: compute_comparison(TaxpayerProfile)
        Engine-->>API: Exact Old vs New tax math + ITR-1/2/3 recommendation
        API->>RAG: retrieve(profile-derived tax rule query)
        RAG-->>API: Top-K statutory citations (BM25 + Qdrant RRF)
        API->>LLM: generate_filing_guide(exact numbers + citations, PII masked)
        LLM-->>API: Step-by-step filing checklist
        API-->>User: JSON response (auto-fills form inputs + renders regime comparison)
    end

    rect rgb(248, 250, 252)
        Note over User,LLM: Flow 2: Manual / Preset Tax Computation
        User->>API: POST /api/v1/analyze-itr (TaxpayerProfile JSON)
        API->>Engine: compute_comparison(TaxpayerProfile)
        Engine-->>API: Exact Old vs New comparison + ITR form
        API->>RAG: retrieve(applicable tax rules)
        RAG-->>API: Statutory citations
        API->>LLM: generate_filing_guide(exact numbers + citations)
        LLM-->>API: Grounded filing checklist
        API-->>User: Renders KPIs, liability bars, breakdown table & checklist
    end

    rect rgb(255, 251, 235)
        Note over User,LLM: Flow 3: Ask Indian Tax Rules (Inline Q&A)
        User->>API: POST /api/v1/ask-tax-rules (question, top_k=4)
        API->>RAG: Hybrid search (BM25 + Qdrant Dense + RRF + Title Boost)
        RAG-->>API: Top-4 matched tax rule sections
        API->>LLM: answer_tax_question(question + retrieved rules)
        LLM-->>API: Concise plain-text answer
        API-->>User: Renders answer with Response | References toggle
    end
```

---

## Key Engineering Highlights

- **Zero LLM Arithmetic:** All slab calculations, standard deductions, Section 87A rebates (with marginal relief), surcharge tiers, special-rate equity capital gains (`111A` / `112A`), and 4% cess run in deterministic, unit-tested Python (`app/services/tax_engine.py`).
- **Hybrid Retrieval (BM25 + Dense Vectors + Title Boost):** Combines `BM25Okapi` exact statutory term matching (normalizing `ITR1` / `ITR-1` / `ITR 1` through `ITR-7`, `115BAC`, `87A`, `111A`, `112A`, `80CCD(1B)`) with `Qdrant` dense search (`BAAI/bge-small-en-v1.5`, 384-dim) merged via Reciprocal Rank Fusion (`k=60`) and section-title matching.
- **Privacy-First In-Memory PDF Parsing:** Form 16 Part B and password-protected AIS PDFs are processed purely in RAM (`BytesIO`), deduplicating bank FD interest across `TDS-194A` & `SFT-016(TD)` and parsing mutual fund redemptions while masking PAN, Aadhaar, and email PII before any LLM call.
- **Resilient LLM Integration:** Uses Groq (`openai/gpt-oss-120b` with `reasoning_effort: "low"`) with automatic `404` model fallback (`openai/gpt-oss-20b`) and zero-key deterministic fallback so the app stays functional even without external API keys.
- **Zero-Cost Always-On Hosting:** Deployed on Render Free Tier via `render.yaml` with `GET`/`HEAD` support on `/health` for UptimeRobot keep-alive monitoring.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET`, `HEAD` | `/` | Serves the single-screen interactive web UI |
| `GET`, `HEAD` | `/health` | Service health check, active LLM provider & indexed chunk count |
| `POST` | `/api/v1/extract-documents` | Parses uploaded Form 16 / AIS PDFs into structured `TaxpayerProfile` JSON |
| `POST` | `/api/v1/analyze-itr` | Computes Old vs. New Regime comparison + grounded ITR filing plan from JSON |
| `POST` | `/api/v1/analyze-itr-pdfs` | End-to-end PDF upload → extraction → deterministic tax engine → grounded guide |
| `POST` | `/api/v1/ask-tax-rules` | Natural-language Indian tax Q&A via Hybrid RAG + Groq synthesis |
| `POST` | `/api/v1/ingest-kb` | Re-indexes `data/tax_rules/*.md` into Qdrant + BM25 |

---

## Project Structure

```text
help-me-in-ITR/
├── app/
│   ├── main.py                         # FastAPI entrypoint & lifespan KB indexing
│   ├── config.py                       # Pydantic Settings (.env / Render env driven)
│   ├── api/
│   │   └── routes.py                   # REST API, UI serving, favicon & /health
│   ├── schemas/
│   │   └── itr_schemas.py              # Pydantic request/response contracts
│   └── services/
│       ├── tax_engine.py               # Deterministic FY 2025-26 tax engine
│       ├── pdf_parser.py               # In-memory Form 16 & AIS parser + PII masking
│       ├── rag_retriever.py            # Hybrid BM25 + Qdrant RRF + Title Boost retriever
│       ├── llm_client.py               # Groq / Ollama / deterministic fallback client
│       └── advisor_service.py          # Orchestrates Parser, TaxEngine, RAG & LLM
├── frontend/
│   └── index.html                      # Single-screen Light/Dark web UI
├── data/tax_rules/                     # Statutory markdown knowledge base
│   ├── itr_form_eligibility.md
│   ├── section_115bac_slabs.md
│   ├── deductions_80c_80d_hra.md
│   ├── capital_gains_111a_112a.md
│   └── schedule_fa_and_ais_reconciliation.md
├── docs/assets/
│   └── ui-annotated.png                # Annotated UI walkthrough screenshot
├── tests/
│   ├── test_tax_engine.py              # Tax slabs, 87A, marginal relief, surcharge & ITR tests
│   ├── test_rag_and_api.py             # Hybrid RAG, Form 16/AIS parser & API E2E tests
│   └── test_lambda_and_cors.py         # CORS & serverless handler tests
├── render.yaml                         # Render deployment blueprint
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/` for the web UI or `http://localhost:8000/docs` for Swagger UI.

### Environment Variables (Optional — Enables Groq AI Q&A)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `fallback` | Set to `groq` to enable Groq synthesis (auto-activates when `GROQ_API_KEY` is set) |
| `GROQ_API_KEY` | `""` | Free API key from [console.groq.com/keys](https://console.groq.com/keys) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq production model ID (auto-falls back to `openai/gpt-oss-20b` on 404) |
| `QDRANT_URL` | `:memory:` | Uses in-memory Qdrant by default; set to a Qdrant URL for external persistence |

## Quick Start (Docker Compose)

```bash
cp .env.example .env
docker compose up --build
```
