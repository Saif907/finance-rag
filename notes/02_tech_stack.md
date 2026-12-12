# 02 — Tech Stack (Tools We Use & Why)

> **In one line:** Every tool in this project has one clear job—use cheap Python code for structure, two specialized databases for memory, and smart AI models only where thinking is needed.

---

## 1. Visual Map: Which Tool Powers Which Box?

```mermaid
flowchart LR
    A["Download & Parse HTML (httpx, beautifulsoup4, lxml, tiktoken)"] --> B["Validate Data Shapes (pydantic, pydantic-settings)"]
    B --> C["Vector + Keyword DB (qdrant-client, fastembed)"]
    B --> D["Graph DB + Clustering (neo4j, networkx)"]
    C --> E["Agent Brain (langgraph, langchain_core, langchain_openai)"]
    D --> E
    E --> F["Live Web Server (fastapi, uvicorn)"]
    E -. "Calls Models" .-> G["LLMs & Reranker (Gemini, OpenRouter, Groq, Voyage)"]
    T["Automated Tests (pytest, pytest-asyncio)"] -. "Checks Everything" .-> A
```

---

## 2. Layer-by-Layer Breakdown

### A. Downloading & Cleaning SEC Files (Zero AI Cost)

| Tool | What It Does (Simple) | Why We Picked It |
| :--- | :--- | :--- |
| **`httpx`** | Downloads SEC filings over the internet asynchronously | Faster than old `requests`; handles rate limits (`<= 8 req/sec`) cleanly |
| **`beautifulsoup4` + `lxml`** | Reads messy SEC HTML and extracts clean text and `<table>` rows | `lxml` is super fast; `beautifulsoup4` makes navigating HTML tags easy |
| **`tiktoken`** | Counts exact tokens before splitting text into chunks | Prevents chunks from overflowing embedding or LLM size limits |

---

### B. Rules, Settings & Safety Checks

| Tool | What It Does (Simple) | Why We Picked It |
| :--- | :--- | :--- |
| **`pydantic`** | Forces AI outputs and pipeline data into strict templates | Stops the AI from saving missing fields or made-up relation types |
| **`pydantic-settings` + `python-dotenv`** | Loads keys and settings safely from `.env` | Keeps secret API keys out of code and catches missing config early |

---

### C. Dual Memory (Two Databases)

| Tool | What It Does (Simple) | Why We Picked It |
| :--- | :--- | :--- |
| **`qdrant-client`** | Stores and searches text/table chunks | Supports **both** meaning search (dense) and exact word search (BM25) in one place |
| **`fastembed`** | Creates fast local sparse/keyword or lightweight embeddings | Fast, low-cost vector generation without extra network overhead |
| **`neo4j`** | Stores companies, products, events, and dated relationships | Best database for following multi-step paths (`TSMC → NVIDIA → Microsoft`) |
| **`networkx`** | Runs graph math in Python (like grouping nodes into communities) | Easy way to compute Leiden clusters for big-picture summary questions |

---

### D. The Agent & AI Models

| Tool / Service | What It Does (Simple) | Why We Picked It |
| :--- | :--- | :--- |
| **`langgraph`** | Runs the step-by-step agent loop (Route → Search → Check Proof → Retry) | Gives full control over loops and hard stop limits so the AI never runs forever |
| **`langchain_core` + `langchain_openai`** | Connects LangGraph to any OpenAI-compatible model endpoint | Lets us swap Gemini, OpenRouter, or Groq using the same clean interface |
| **Gemini / OpenRouter / Groq** | Different model tiers (fast/cheap vs. deep thinking) | **Cost control:** use fast cheap models for routing/grading, strong models only for hard reasoning |
| **Voyage (`rerank-2.5-lite`)** | Re-orders retrieved chunks so the best proof sits at the top | Boosts accuracy without feeding 50 noisy chunks to the main LLM |

---

### E. Serving & Testing

| Tool | What It Does (Simple) | Why We Picked It |
| :--- | :--- | :--- |
| **`fastapi` + `uvicorn`** | Runs the async backend API and streams answers live (SSE) | Fast async Python server that streams thinking steps as they happen |
| **`pytest` + `pytest-asyncio`** | Runs automated unit tests (including async code) | Makes sure HTML parsing and table rules never silently break |

---

## 3. Why Not Just Use One Tool for Everything?

- **Why not only Qdrant?**
  Qdrant cannot easily walk a 3-company supply chain or compare `valid_from` / `valid_to` timelines across filings.
- **Why not only Neo4j?**
  Graphs summarize facts, but they lose exact paragraph wording and detailed financial tables.
- **Why not one big expensive LLM for everything?**
  Using a heavy reasoning model for simple routing or HTML cleaning wastes time and money. Splitting jobs across **plain Python → fast cheap model → smart model** gives better speed at a fraction of the cost.

---

## 4. System Design Rule to Remember

> **Rule #2:** Match the tool's cost to the job. Use **plain code** for structure, **cheap fast models** for simple sorting/checking, and **strong models** only for hard extraction and final reasoning.

---

**Next Note:** `03_ingestion_and_cleaning.md` — How raw SEC HTML becomes clean, standardized data with zero AI cost.
