# System Design — `help-me-in-ITR`

## 1. Problem Statement

Indian salaried and retail taxpayers face two distinct failure modes when using generic LLMs for Income Tax Return (ITR) filing:

1. **Arithmetic & Slab Hallucination:** LLMs frequently mix up FY 2024-25 and FY 2025-26 slabs, miscompute Section 87A rebates/marginal relief, or drop the 4% Health & Education Cess.
2. **Statutory Retrieval Misses:** Pure dense vector search often misses exact section identifiers (`115BAC`, `80CCD(1B)`, `10(13A)`, `ITR-2`) when semantic similarity scores favor generic tax prose.

`help-me-in-ITR` solves both by decoupling **deterministic tax calculation** from **hybrid statutory retrieval** and **citation-grounded synthesis**.

---

## 2. Architecture Overview

```text
Form 16 / AIS PDFs (BytesIO)  ──▶  PDFParser (pdfplumber + PII Masking)
                                           │
                                           ▼
TaxpayerProfile JSON          ──▶  Deterministic TaxEngine (FY 2025-26)
                                    • ITR-1 / ITR-2 / ITR-3 routing
                                    • Old vs New Regime (Sec 115BAC)
                                    • Sec 87A rebate + marginal relief + 4% Cess
                                           │
                                           ▼
                                   HybridRAGRetriever
                                    • Sparse: BM25Okapi (exact statutory terms)
                                    • Dense:  Qdrant + BAAI/bge-small-en-v1.5 (384-dim)
                                    • Fusion: Reciprocal Rank Fusion (RRF, k=60)
                                           │
                                           ▼
                                   LLMClient (Groq / Ollama / Deterministic Fallback)
                                    • Grounded filing checklist with [doc_id] citations
```

---

## 3. Core Engineering Principles

### 3.1 Zero LLM Arithmetic
All monetary computations live in `app/services/tax_engine.py`:
- **New Tax Regime (Section 115BAC, FY 2025-26 / AY 2026-27):** ₹75,000 standard deduction for salaried individuals, 7 progressive slabs (0% up to ₹4L, 5% ₹4L–₹8L, 10% ₹8L–₹12L, 15% ₹12L–₹16L, 20% ₹16L–₹20L, 25% ₹20L–₹24L, 30% above ₹24L), Section 87A rebate up to ₹60,000 for taxable income ≤ ₹12,00,000 with marginal relief, and 4% Health & Education Cess.
- **Old Tax Regime:** ₹50,000 standard deduction, Chapter VI-A & Section 10(13A)/24(b) deductions with statutory caps (80C ≤ ₹1.5L, 80CCD(1B) ≤ ₹50K, 24(b) ≤ ₹2L), classic slabs (0%/5%/20%/30%), Section 87A rebate up to ₹12,500 for taxable income ≤ ₹5,00,000, and 4% Cess.

### 3.2 Hybrid Retrieval Over Pure Vector Search
Statutory rules combine natural-language concepts ("health insurance for parents") with exact alphanumeric codes ("80D", "115BAC"). `HybridRAGRetriever` runs:
1. **Sparse retrieval** via `rank_bm25.BM25Okapi` over tokenized markdown chunks.
2. **Dense retrieval** via `QdrantClient` (`:memory:` locally or `http://qdrant:6333` in Docker) using `BAAI/bge-small-en-v1.5` (384-dimensional cosine embeddings via `fastembed`, with automatic deterministic fallback if offline).
3. **Reciprocal Rank Fusion (RRF):**
   $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### 3.3 Strict Citation Grounding
Every retrieved chunk carries `doc_id`, `source_file`, and `section_title`. The advisor prompt instructs the LLM to cite `[doc_id]` inline and forbids modifying any numeric tax output produced by `TaxEngine`.

### 3.4 In-Memory PII Handling
- Uploaded PDFs are read directly from `UploadFile` bytes into `io.BytesIO` and parsed with `pdfplumber` — zero temporary files are written to disk.
- Before any text or profile summary is sent to an external LLM provider (e.g., Groq), regex-based masking redacts PAN patterns (`[A-Z]{5}[0-9]{4}[A-Z]`), Aadhaar patterns, email addresses, and taxpayer names.

### 3.5 Graceful Degradation
When `LLM_PROVIDER=fallback` or no `GROQ_API_KEY` is configured, `LLMClient` deterministically formats the verified `TaxEngine` numbers alongside the top RRF-ranked statutory excerpts so the API remains 100% functional without external dependencies.

---

## 4. Deployment & Infrastructure (`infra/terraform/`)

- **Compute:** AWS ECS Fargate (`ap-south-1`), 512 CPU / 1024 MB RAM task definition.
- **Secrets:** AWS Secrets Manager for `GROQ_API_KEY` injected via ECS task execution role.
- **Observability:** CloudWatch Logs (`/ecs/help-me-in-itr`) with structured JSON request/latency logging and `/health` readiness probe.
