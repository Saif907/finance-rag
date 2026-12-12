# 07 — Real Data Walkthrough (How Data Looks at Every Step)

> **In one line:** Follow one real SEC filing (`NVDA` `8-K` Exhibit `99.1` and `MSFT` `10-K`) from messy HTML all the way into Qdrant vectors and Neo4j graph nodes, seeing the **actual output shape** after every stage.

---

## Visual Overview: One Filing Moving Through All 6 Stages

```mermaid
flowchart LR
    S1["1. Raw HTML File (NVDA_20251119_8K_202_ex99-1_250228.htm)"] --> S2["2. FilingMetadata + DocumentBlocks (Cleaned Prose + Table Grid)"]
    S2 --> S3["3. DocumentChunks (Deterministic chunk_id + content_hash + Breadcrumb)"]
    S3 --> S4["4. ChunkExtractionResult (Entities + Edges + Verbatim Quotes)"]
    S4 --> S5["5. ResolvedGraphCorpus (Merged Names + Deterministic entity_id + chunk_entity_ids)"]
    S5 --> S6A["6A. Qdrant Point (Dense + BM25 + neo4j_node_ids)"]
    S5 --> S6B["6B. Neo4j Graph (:Entity + Dated Edge + :Community)"]
```

---

## Step 1: Raw Input File → `LoadedFiling` & `FilingMetadata`

**What goes in:**
`data/NVDA/NVDA_20251119_8K_202_ex99-1_250228.htm`

**What `local_loader.py` + `metadata_extractor.py` produce (actual output from `backend/output/processed/NVDA/0001045810-25-000228__ex-99_1.json`):**

```json
{
  "ticker": "NVDA",
  "cik": "0001045810",
  "company_name": "NVDA",
  "form_type": "8-K",
  "is_amendment": false,
  "accession_number": "0001045810-25-000228",
  "document_key": "0001045810-25-000228",
  "document_role": "EX-99.1",
  "source_file": "d:/Saif/projects/sec_rag/data/NVDA/NVDA_20251119_8K_202_ex99-1_250228.htm",
  "source_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000228/q3fy26pr.htm",
  "filing_date": null,
  "period_of_report": "2025-11-19",
  "fiscal_year": 2025,
  "fiscal_period": null,
  "items": [],
  "sha256": "8082f6529a40155c27209bfac514215713aa8fda4272b808e006f2ba7f790dbe"
}
```

**Notice what happened automatically:**
- Even though `EX-99.1` is a press release without iXBRL `dei:*` tags, the extractor pulled `cik` + `accession_number` from the EDGAR HTML comment, `document_role = "EX-99.1"` from the filename, and `period_of_report = "2025-11-19"` from `NVDA_20251119_...`!

---

## Step 2: Clean HTML & Tables → `DocumentBlock`s

`html_parser.py` + `table_extractor.py` strip hidden HTML tags, classify headings into `earnings_release`, and turn messy HTML `<table>` cells into clean Markdown grids.

**Example A — Narrative `DocumentBlock` (plain text):**
```text
block_type:        "narrative"
canonical_section: "earnings_release"
raw_section_title: "NVIDIA Announces Financial Results for Third Quarter Fiscal 2026"
text:              "NVIDIA Announces Financial Results for Third Quarter Fiscal 2026
                    •Record revenue of $57.0 billion, up 22% from Q2 and up 62% from a year ago..."
```

**Example B — Financial Table `DocumentBlock` (actual parsed table from the same filing):**
```text
block_type:        "table"
canonical_section: "earnings_release"
scale_unit:        "millions"
currency:          "USD"
markdown:
| GAAP ($ in millions, except earnings per share) | GAAP Q3 FY26 | GAAP Q2 FY26 | GAAP Q3 FY25 | ... |
| --- | --- | --- | --- | --- |
| Revenue | $57,006 | $46,743 | $35,082 | ... |
| Gross margin | 73.4% | 72.4% | 74.6% | ... |
| Net income | $31,910 | $26,422 | $19,309 | ... |
```

---

## Step 3: Chunking → `DocumentChunk` (Ready for Extraction & Search)

`chunker.py` packs blocks up to token limits, adds a metadata breadcrumb inside `embedding_text`, and creates deterministic `chunk_id` + `chunk_key` + `content_hash`.

**Actual narrative chunk (`0001045810-25-000228__ex-99_1.json`):**

```json
{
  "chunk_id": "7a66f858-f047-5650-8368-0e4486b3a07f",
  "chunk_key": "0001045810-25-000228::ex-99_1::earnings_release::0001",
  "ticker": "NVDA",
  "form_type": "8-K",
  "period_of_report": "2025-11-19",
  "canonical_section": "earnings_release",
  "chunk_type": "narrative",
  "chunk_index": 1,
  "token_count": 415,
  "text": "NVIDIA Announces Financial Results for Third Quarter Fiscal 2026\n\n•Record revenue of $57.0 billion... “Blackwell sales are off the charts, and cloud GPUs are sold out,” said Jensen Huang, founder and CEO of NVIDIA...",
  "embedding_text": "[NVDA | NVDA | 8-K | Period: 2025-11-19 | NVIDIA Announces Financial Results for Third Quarter Fiscal 2026 (earnings_release)]\nNVIDIA Announces Financial Results for Third Quarter Fiscal 2026\n\n•Record revenue of $57.0 billion..."
}
```

**Actual table chunk (`0001045810-25-000228__ex-99_1.json`):**

```json
{
  "chunk_id": "895aa8a6-2b89-5f8b-b286-ba40a2040e51",
  "chunk_key": "0001045810-25-000228::ex-99_1::earnings_release::0002",
  "chunk_type": "table",
  "chunk_index": 2,
  "token_count": 449,
  "embedding_text": "[NVDA | NVDA | 8-K | Period: 2025-11-19 | NVIDIA Announces Financial Results for Third Quarter Fiscal 2026 (earnings_release)]\nScale: millions | Currency: USD\n| GAAP ($ in millions, except earnings per share) | ... |\n| Revenue | $57,006 | ... |"
}
```

*(New chunks generated after adding `build_content_hash()` also automatically include `"content_hash": "<64-char sha256>"`.)*

---

## Step 4: LLM Graph Extraction + 6 Quality Gates → `ChunkExtractionResult`

`extractor.py` sends high-signal chunks to the LLM, and `relation_filter.py` verifies the exact quote exists in `chunk.text`.

**Actual extraction output from `backend/output/extractions/open_discovery/01ef45dc-9b1f-5b7a-8ad4-0911f9910c2e.json` (`MSFT` `10-K`):**

```json
{
  "chunk_id": "01ef45dc-9b1f-5b7a-8ad4-0911f9910c2e",
  "chunk_key": "0000950170-24-087843::primary::legal_proceedings::0066",
  "ticker": "MSFT",
  "form_type": "10-K",
  "mode": "open_discovery",
  "entities": [
    {
      "name": "MICROSOFT CORPORATION",
      "entity_type": "Company",
      "aliases": ["MSFT", "Microsoft"],
      "description": "A global technology company providing software, services, and hardware."
    },
    {
      "name": "Note 15 - Contingencies",
      "entity_type": "CorporateEvent",
      "aliases": ["Note 15"],
      "description": "A section of the financial statements detailing legal proceedings and contingencies."
    }
  ],
  "relations": [
    {
      "source_name": "MICROSOFT CORPORATION",
      "source_type": "Company",
      "target_name": "Note 15 - Contingencies",
      "target_type": "CorporateEvent",
      "relation_type": "PARTICIPATED_IN_EVENT",
      "epistemic_status": "asserted",
      "properties": { "section": "Item 8" },
      "valid_from": "2024-06-30",
      "valid_to": "2024-06-30",
      "provenance_quote": "Refer to Note 15  Contingencies of the Notes to Financial Statements (Part II, Item 8 of this Form 10-K) for information regarding legal proceedings in which we are involved.",
      "confidence": 1.0
    }
  ],
  "model_used": "gemini-3.1-flash-lite"
}
```

---

## Step 5: Two-Tier Name Merging → `ResolvedGraphCorpus`

`entity_resolver.py` merges duplicate names across all filings (e.g., `"NVIDIA"`, `"NVDA"`, `"NVIDIA CORPORATION"` → one canonical `entity_id`), logs every merge, and creates the `chunk_entity_ids` bridge.

**Illustrative output after resolution:**

```json
{
  "entities": [
    {
      "entity_id": "uuid5(Company::nvidia corporation)",
      "canonical_name": "NVIDIA CORPORATION",
      "entity_type": "Company",
      "aliases": ["NVDA", "NVIDIA"]
    },
    {
      "entity_id": "uuid5(Person::jensen huang)",
      "canonical_name": "Jensen Huang",
      "entity_type": "Person",
      "aliases": []
    }
  ],
  "relations": [
    {
      "source_entity_id": "uuid5(Person::jensen huang)",
      "target_entity_id": "uuid5(Company::nvidia corporation)",
      "relation_type": "EXECUTIVE_OF",
      "epistemic_status": "asserted",
      "valid_from": "2025-11-19",
      "provenance_quote": "“Blackwell sales are off the charts, and cloud GPUs are sold out,” said Jensen Huang, founder and CEO of NVIDIA.",
      "chunk_id": "7a66f858-f047-5650-8368-0e4486b3a07f",
      "confidence": 0.95
    }
  ],
  "chunk_entity_ids": {
    "7a66f858-f047-5650-8368-0e4486b3a07f": [
      "uuid5(Company::nvidia corporation)",
      "uuid5(Person::jensen huang)"
    ]
  },
  "merge_decisions": [
    {
      "entity_type": "Company",
      "canonical_name": "NVIDIA CORPORATION",
      "merged_aliases": ["NVDA", "NVIDIA", "NVIDIA CORPORATION"],
      "tier": "tier1_lexical",
      "reason": "Corporate suffix or metadata seed normalization"
    }
  ]
}
```

---

## Step 6: Saved Into Both Databases (`Qdrant` + `Neo4j`)

### A. Inside Qdrant (`storage/qdrant/store.py`)
Each chunk becomes one `PointStruct` ready for `SEMANTIC`, `BM25`, or `HYBRID` search:

```text
Point ID: "7a66f858-f047-5650-8368-0e4486b3a07f"
Vectors:
  "dense": [0.014, -0.032, ...]              (1536 floats from embedding_text)
  "bm25":  SparseVector(indices=[...], ...) (exact words like "Blackwell", "57.0")
Payload:
  ticker:            "NVDA"
  form_type:         "8-K"
  period_of_report:  "2025-11-19"
  canonical_section: "earnings_release"
  chunk_type:        "narrative"
  content_hash:      "<sha256 of chunk.text>"
  neo4j_node_ids:    ["uuid5(Company::nvidia corporation)", "uuid5(Person::jensen huang)"]
  text:              "NVIDIA Announces Financial Results..."
```

### B. Inside Neo4j (`storage/neo4j/store.py` + `communities.py`)
The exact same chunk creates/updates clean graph structures:

```text
Node 1:   (:Entity:Company {entity_id: "...", canonical_name: "NVIDIA CORPORATION", aliases: ["NVDA", "NVIDIA"]})
Node 2:   (:Entity:Person  {entity_id: "...", canonical_name: "Jensen Huang"})
Edge:     (Jensen Huang)-[:EXECUTIVE_OF {
             edge_key: "src::EXECUTIVE_OF::tgt::7a66f858-f047-5650-8368-0e4486b3a07f",
             valid_from: "2025-11-19",
             provenance_quote: "“Blackwell sales are off the charts...” said Jensen Huang...",
             chunk_id: "7a66f858-f047-5650-8368-0e4486b3a07f"
          }]->(NVIDIA CORPORATION)
Trace:    (:DecisionTrace {canonical_name: "NVIDIA CORPORATION", merged_aliases: [...], tier: "tier1_lexical"})
Cluster:  (NVIDIA CORPORATION)-[:IN_COMMUNITY]->(:Community {community_id: "comm-0001", title: "...", summary: "..."})
```

---

## Step 7: How a Real Query Uses Both Databases Together

When a user asks: *"How is TSMC connected to Microsoft, and what was NVIDIA's Q3 FY26 revenue?"*
1. **Qdrant (`SearchMode.HYBRID`)** finds the `8-K` `EX-99.1` table chunk (`$57,006 million`) AND the narrative chunk carrying `neo4j_node_ids`.
2. **Neo4j (`find_shortest_path`)** walks `(TSMC)-[:SUPPLIES_TO]->(NVIDIA CORPORATION)-[:SUPPLIES_TO]->(MICROSOFT CORPORATION)` and returns the exact `provenance_quotes` and `chunk_id`s along every hop.
3. **Result:** Numbers come from intact tables in Qdrant, multi-company links come from Neo4j, and every claim is backed by a real filing quote.
