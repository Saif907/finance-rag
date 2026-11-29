# SEC Supply-Chain Agentic GraphRAG

A production-grade **Agentic GraphRAG** reasoning engine over SEC financial filings across the AI semiconductor and cloud supply chain (**TSMC**, **NVIDIA**, and **Microsoft**). Rather than relying on single-shot vector lookups or brittle cold-start Text2Cypher, the system combines layout-aware iXBRL/HTML parsing, temporal knowledge graphs in **Neo4j**, hybrid dense + sparse retrieval in **Qdrant**, and a bounded **LangGraph** agent with self-corrective evidence grading.

---

## Core Objectives

1. **Cross-Company Supply-Chain Reasoning**: Connect upstream foundry capacity and technology nodes (**TSMC**) to GPU/accelerator design (**NVIDIA**) and hyperscale cloud demand (**Microsoft**).
2. **Annual Baselines + Live Event Deltas**: Anchor structural knowledge in 3 years of annual reports (`10-K` / `20-F`) while tracking material temporal changes via `8-K` (Items `2.02`, `5.02`, `2.01`, plus `EX-99.1`) and `6-K` filings.
3. **Zero-Hallucination Provenance**: Every extracted graph edge and retrieved claim carries exact verbatim provenance quotes, deterministic `chunk_id`s, and `valid_from` / `valid_to` temporal bounds.

---

## Target Filing Corpus

| Company | Ticker | CIK | Annual Baseline | Live Event Deltas |
| :--- | :--- | :--- | :--- | :--- |
| **TSMC** | `TSM` | `0001046179` | Form `20-F` (3 years) | Form `6-K` (quarterly earnings, monthly revenue, material updates) |
| **NVIDIA** | `NVDA` | `0001045810` | Form `10-K` (3 years) | Form `8-K` (Items `2.02`, `5.02`, `2.01` + `EX-99.1`) |
| **Microsoft** | `MSFT` | `0000789019` | Form `10-K` (3 years) | Form `8-K` (Items `2.02`, `5.02`, `2.01` + `EX-99.1`) |

---

## System Architecture

```mermaid
flowchart LR
    A["SEC EDGAR Submissions & Exhibits"] --> B["Layout-Aware HTML/iXBRL Parser"]
    B --> C["Canonical Section Mapper & Table Extractor"]
    C --> D["Structure-Aware Chunker (Deterministic chunk_id)"]
    D --> E["Constrained Pydantic Extractor + 2-Tier Entity Resolution"]
    D --> F["Qdrant (Dense + BM25 Sparse + neo4j_node_ids)"]
    E --> G["Neo4j (Temporal Edges, Reified Events, Leiden Communities)"]
    F --> H["Bounded LangGraph Agent (Intent Router + Parameterized Tools + Grader)"]
    G --> H
    H --> I["Async FastAPI + SSE Streaming + RBAC + OpenTelemetry"]
```

### Subsystem Breakdown

1. **Ingestion & Layout-Aware Parsing (`backend/ingestion/`)**
   - Rate-limited async SEC EDGAR client (`<= 8 req/sec`) with `manifest.json` idempotency and Exhibit `99.1` / `99.2` resolution.
   - Deterministic iXBRL/HTML cleaning (`ix:hidden` stripping, `<table>` preservation with merged currency cells, multi-row headers, and unit multipliers like `"in millions"`).
   - Unified section taxonomy mapping `10-K` items (e.g., Item `1`, `1A`, `7`, `8`) and `20-F` items (e.g., Item `4`, `3.D`, `5`, `18`) into shared canonical sections.
   - Atomic table chunks and token-bounded narrative chunks with shared deterministic `chunk_id`s.

2. **Extraction & Two-Tier Entity Resolution**
   - Constrained Pydantic extraction over 8–15 domain relationship types with verbatim provenance quotes, `chunk_id`s, and `valid_from` / `valid_to` timestamps.
   - Two-tier entity resolution (embedding/lexical blocking + LLM adjudication) to merge corporate aliases cleanly (e.g., *"Taiwan Semiconductor Manufacturing Co., Ltd."* ↔ *"TSMC"*).

3. **Dual-Store Hybrid Memory**
   - **Neo4j**: Canonical entity nodes, temporal edges, reified corporate events, and pre-computed Leiden community summaries.
   - **Qdrant**: Narrative and table chunks indexed with dense embeddings + BM25 sparse vectors, carrying `neo4j_node_ids` in payloads for instant graph entry.

4. **Bounded LangGraph Reasoning Engine**
   - **Intent Router**: Routes queries across vector search, local multi-hop traversal, temporal diffs, or global community summaries.
   - **Parameterized Graph Tools**: Safe structured tools (`find_entity_seeds`, `get_1hop_neighbors`, `find_shortest_path`, `get_community_summary`) instead of brittle cold-start Text2Cypher.
   - **Self-Corrective Loop**: Grades retrieved evidence for groundedness, rewrites failing queries under strict recursion/token budgets, and records resolved edge cases as `:DecisionTrace` nodes.

5. **Production Serving & Evaluation**
   - **Serving (`backend/app/`)**: Async FastAPI with Server-Sent Events (SSE) streaming intermediate reasoning steps, RBAC metadata/Cypher filtering, and OpenTelemetry tracing.
   - **Golden Eval Harness**: Benchmark covering multi-hop supply-chain bridges, temporal diffs, live `8-K`/`6-K` deltas, global aggregations, and unanswerable hallucination traps, tracking **Context Recall**, **Faithfulness**, **Hop Efficiency**, and **P95 Latency**.

---

## Repository Structure

```text
sec_rag/
├── README.md
└── backend/
    ├── .env.example          # Environment variable template (OpenRouter, Groq, Gemini, SEC EDGAR)
    ├── requirements.txt      # Python dependencies
    ├── app/                  # FastAPI serving layer & core configuration
    │   ├── api/              # API routes (SSE streaming, query endpoints)
    │   └── core/
    │       └── config.py     # Pydantic BaseSettings configuration
    ├── ingestion/            # SEC EDGAR fetcher, iXBRL/HTML parser, table extractor & chunker
    └── tests/                # Pytest unit and integration test suites
```

*(Note: Modules for graph extraction, Neo4j/Qdrant loaders, LangGraph orchestration, and the evaluation harness are being built incrementally on top of this structure.)*

---

## Local Setup

### 1. Create and Activate a Virtual Environment

```bash
cd backend
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `backend/.env.example` to `backend/.env` and fill in your credentials and a SEC-compliant `User-Agent` (format: `AppName/Version contact@yourdomain.com`):

```bash
cp .env.example .env
```

> [!IMPORTANT]
> SEC EDGAR requires a descriptive `User-Agent` header containing a contact email and enforces a strict ceiling of 10 requests per second. Never commit `.env` files or API keys to version control.

### 4. Run Unit Tests

```bash
pytest
```

---

## Engineering Principles

- **Deterministic First, LLMs Where Needed**: Parsing, table normalization, section mapping, and chunking use zero LLM calls to minimize cost and eliminate parsing drift.
- **Strict Contracts & Invariants**: Every stage validates inputs/outputs via Pydantic v2 schemas and unit tests.
- **Safe & Bounded Execution**: No raw unparameterized Cypher generation from user prompts; bounded LangGraph recursion and token budgets prevent runaway agent loops.
