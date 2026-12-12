# 04 — Chunking & Data Model (How Chunks & IDs Connect Everything)

> **In one line:** `chunker.py` turns clean `DocumentBlock`s into bounded `DocumentChunk`s with repeating table headers, rich search breadcrumbs, and deterministic UUIDv5 `chunk_id`s—creating the exact ID bridge between Qdrant and Neo4j.

---

## 1. Files Involved in This Stage

| File | Role in Plain English |
| :--- | :--- |
| `backend/ingestion/chunking/chunker.py` | Splits text and large tables safely, builds breadcrumbs, assigns deterministic IDs |
| `backend/ingestion/schemas/documents.py` | Defines `DocumentChunk`, `ParsedFiling`, `build_chunk_key()`, and `build_chunk_id()` |
| `backend/extraction/entity_resolver.py` | Produces `chunk_entity_ids` (`chunk_id → list[entity_id]`) to bridge Qdrant and Neo4j |

---

## 2. Chunking Flow Inside `chunker.py`

```mermaid
flowchart TD
    B["Ordered DocumentBlock list (from html_parser.py)"] --> CHK{"Narrative or Table?"}

    CHK -- "Narrative" --> FL1["Flush if section or heading changed"]
    FL1 --> OV["Split oversized paragraphs along sentences (_split_oversized_text)"]
    OV --> ACC["Pack paragraphs up to body_budget (~650 tokens total)"]
    ACC --> OL["Keep trailing sentences for overlap (_select_sentence_overlap, ~80 tokens)"]
    OL --> MK1["Build DocumentChunk (text + breadcrumb embedding_text)"]

    CHK -- "Table" --> FL2["Flush open narrative buffer first"]
    FL2 --> TB["_split_table_into_chunks() (<= 40 rows & <= 900 tokens per part)"]
    TB --> RPT["Repeat headers, caption, scale & currency on every table part"]
    RPT --> MK2["Build DocumentChunk (markdown + breadcrumb embedding_text)"]

    MK1 --> ID["build_chunk_key() -> build_chunk_id() (Deterministic UUIDv5)"]
    MK2 --> ID
    ID --> PF["ParsedFiling.from_chunks() (Computes totals & validates everything)"]
```

---

## 3. Step-by-Step: Reading + Exact Code

---

### Step 1: Size Bounds (`ChunkingConfig`)

`ChunkingConfig` sets strict size guardrails using `tiktoken` (`cl100k_base`):

| Setting | Default | Meaning in Simple Words |
| :--- | :--- | :--- |
| `target_tokens` | `650` | Max target size (breadcrumb + text) for each narrative chunk |
| `overlap_tokens` | `80` | Trailing sentences carried into the next narrative chunk so context isn't cut off |
| `max_table_rows` | `40` | Max data rows in one table chunk |
| `max_table_tokens` | `900` | Max tokens in one table chunk |

#### Code for Step 1
* **File:** `backend/ingestion/chunking/chunker.py` — `ChunkingConfig` (lines 23–31)

```python
# Belongs to: Step 1 — Size Bounds (chunker.py)
@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Bounds for narrative and table chunk generation."""

    target_tokens: int = 650
    overlap_tokens: int = 80
    max_table_rows: int = 40
    max_table_tokens: int = 900
    encoding_name: str = "cl100k_base"
```

---

### Step 2: Two Text Fields (`text` vs `embedding_text`)

Every `DocumentChunk` stores **two versions of its text**:

1. **`text`** — The clean raw prose or Markdown table (used for reading, quotes, and LLM extraction).
2. **`embedding_text`** — Prepends a **`_build_breadcrumb()`** header on top of `text`:

```text
[NVDA | NVIDIA CORP | 10-K | Period: 2025-01-26 | Item 7. MD&A (mda_operating_review)]
...chunk text...
```

**Why store both?**
If a paragraph only says *"Revenue grew 78% year-over-year"*, an embedding model wouldn't know *which company*, *which year*, or *which filing* it came from. Putting the breadcrumb inside `embedding_text` makes vector and BM25 search much smarter while keeping `text` clean for exact quote checks.

#### Code for Step 2
* **File:** `backend/ingestion/chunking/chunker.py` — `_build_breadcrumb()` (lines 45–57)

```python
# Belongs to: Step 2 — Metadata Breadcrumb Header for embedding_text (chunker.py)
def _build_breadcrumb(
    metadata: FilingMetadata,
    raw_section_title: str,
    canonical_section: CanonicalSection,
) -> str:
    """Build a concise keyword-rich header prepended to embedding_text."""
    parts = [metadata.ticker, metadata.company_name, metadata.form_type.value]
    if metadata.period_of_report is not None:
        parts.append(f"Period: {metadata.period_of_report.isoformat()}")
    elif metadata.fiscal_year is not None:
        parts.append(f"FY{metadata.fiscal_year}")
    parts.append(f"{raw_section_title} ({canonical_section.value})")
    return "[" + " | ".join(parts) + "]"
```

---

### Step 3: How Narrative Text Is Split Safely

1. **Never mix sections:** If `canonical_section` or `raw_section_title` changes, `_flush_narrative()` closes the current chunk immediately.
2. **Budget subtraction:** `body_budget = max(64, target_tokens - breadcrumb_tokens)` ensures adding the breadcrumb never pushes the chunk over `650` tokens.
3. **Sentence-aware splitting (`_split_oversized_text`):** Splits long paragraphs along sentence endings (`.`, `!`, `?`), only falling back to raw token slicing if a single sentence is huge.
4. **Clean sentence overlap (`_select_sentence_overlap`):** Takes complete trailing sentences from the last 1–2 paragraphs (up to `80` tokens) so the next chunk starts with full sentences, not half-cut words.

#### Code for Step 3
* **File:** `backend/ingestion/chunking/chunker.py` — `chunk_document_blocks()` (lines 289–309)

```python
# Belongs to: Step 3 — Splitting Narrative Text With Sentence Overlap (chunker.py)
        if buf_section != blk.canonical_section or buf_title != blk.raw_section_title:
            _flush_narrative()
            buf_section = blk.canonical_section
            buf_title = blk.raw_section_title

        breadcrumb = _build_breadcrumb(metadata, buf_title, buf_section)
        breadcrumb_tokens = count_tokens(breadcrumb, cfg.encoding_name)
        body_budget = max(64, cfg.target_tokens - breadcrumb_tokens)

        for piece in _split_oversized_text(blk.text, body_budget, cfg.encoding_name):
            candidate = "\n\n".join([*buf_texts, piece])
            if buf_texts and count_tokens(candidate, cfg.encoding_name) > body_budget:
                overlap = _select_sentence_overlap(
                    buf_texts, cfg.overlap_tokens, cfg.encoding_name
                )
                _flush_narrative()
                buf_section = blk.canonical_section
                buf_title = blk.raw_section_title
                if overlap:
                    buf_texts.append(overlap)
            buf_texts.append(piece)
```

---

### Step 4: How Large Tables Are Handled (`_split_table_into_chunks`)

- Small/medium tables stay **100% whole** in one chunk.
- If a huge financial table exceeds **40 rows** or **900 tokens**, `_split_table_into_chunks()` splits it by rows—**and repeats the column headers, `caption`, `scale_unit`, and `currency` on every part** (`tbl-0001-p1`, `tbl-0001-p2`, etc.).
- Every table's `embedding_text` looks like:

```text
[TSM | Taiwan Semiconductor... | 20-F | Period: 2024-12-31 | Financial Statements (financial_statements)]
Caption: Consolidated Statements of Income — (In millions)
Scale: millions | Currency: TWD
| Line Item | 2024 | 2023 |
| --- | --- | --- |
| Net revenue | NT$2,894,308 | ... |
```

#### Code for Step 4
* **File:** `backend/ingestion/chunking/chunker.py` — `_split_table_into_chunks()` (lines 140–169)

```python
# Belongs to: Step 4 — Splitting Large Tables Safely While Keeping Headers (chunker.py)
    scale_line = f"Scale: {table.scale_unit.value}"
    if table.currency:
        scale_line += f" | Currency: {table.currency}"
    caption_line = f"Caption: {table.caption}\n" if table.caption else ""
    prefix = f"{breadcrumb}\n{caption_line}{scale_line}\n"

    if not table.rows:
        md = table.markdown
        emb = f"{prefix}{md}"
        return [(table, emb, count_tokens(emb, config.encoding_name))]

    batches: list[list[list[str]]] = []
    current_batch: list[list[str]] = []

    for row in table.rows:
        candidate_batch = [*current_batch, row]
        candidate_emb = f"{prefix}{_render_markdown(table.headers, candidate_batch)}"
        exceeds_rows = len(candidate_batch) > config.max_table_rows
        exceeds_tokens = (
            len(current_batch) > 0
            and count_tokens(candidate_emb, config.encoding_name) > config.max_table_tokens
        )
        if current_batch and (exceeds_rows or exceeds_tokens):
            batches.append(current_batch)
            current_batch = [row]
        else:
            current_batch = candidate_batch

    if current_batch:
        batches.append(current_batch)
```

---

### Step 5: Deterministic IDs & Content Hashing (`build_chunk_key`, `build_chunk_id`, `build_content_hash`)

`chunker.py` creates **three linked fingerprints** for every chunk inside `schemas/documents.py`:

1. **`chunk_key` (human-readable for debugging):**
   `"{document_key}::{role}::{canonical_section}::{chunk_index:04d}"`
   Example: `0001045810-26-000021::primary::risk_factors::0014`

2. **`chunk_id` (machine UUID for Qdrant Point IDs):**
   Generated using `uuid.uuid5(_CHUNK_UUID_NAMESPACE, chunk_key)`.
   - **Always valid RFC 4122 UUID** (required by Qdrant).
   - **Per-filing identity:** Re-running ingestion on the same filing produces the **exact same `chunk_id`**, while keeping 2024 and 2025 filings separate so filing dates/provenance are never overwritten.

3. **`content_hash` (`build_content_hash(text)` — SHA-256 of `chunk.text`):**
   - **Detects real content edits:** If an amendment (`10-K/A`) or chunk-size change alters `text` at the same `chunk_index`, `content_hash` changes so Qdrant and `extractor.py` know to re-process instead of trusting stale cache.
   - **Spotting identical boilerplate across filings:** Two filings with the exact same Risk Factor paragraph share the same `content_hash`, while keeping distinct `chunk_id`s.
   - Defaults to `None` on `DocumentChunk` so older saved JSONs in `backend/output/processed/` still load cleanly.

#### Code for Step 5
* **File:** `backend/ingestion/schemas/documents.py` — `build_chunk_key()`, `build_chunk_id()`, `build_content_hash()` (lines 22, 46–74)

```python
# Belongs to: Step 5 — Deterministic chunk_key, UUIDv5 chunk_id & SHA-256 content_hash (schemas/documents.py)
_CHUNK_UUID_NAMESPACE = uuid.UUID("7f3b9c1a-4e2d-4c8b-9f1a-2e6c8b4a1099")


def build_chunk_key(
    document_key: str,
    document_role: DocumentRole,
    canonical_section: CanonicalSection,
    chunk_index: int,
) -> str:
    """Build a human-readable deterministic key for provenance inspection and debugging."""
    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative.")
    safe_key = _SAFE_SLUG_RE.sub("_", document_key.strip().lower()).strip("_")
    if not safe_key:
        raise ValueError("document_key cannot be empty.")
    safe_role = document_role.value.lower().replace(".", "_")
    return f"{safe_key}::{safe_role}::{canonical_section.value}::{chunk_index:04d}"


def build_chunk_id(chunk_key: str) -> str:
    """Derive a deterministic RFC 4122 UUIDv5 string from chunk_key (valid Qdrant Point ID)."""
    cleaned = chunk_key.strip()
    if not cleaned:
        raise ValueError("chunk_key cannot be empty.")
    return str(uuid.uuid5(_CHUNK_UUID_NAMESPACE, cleaned))


def build_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest of chunk text for change/dedup detection."""
    if not text:
        raise ValueError("text cannot be empty.")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
```

---

### Step 6: The Dual-Store Bridge (`chunk_id ↔ entity_id`)

Right now, your codebase prepares both sides of the dual-store bridge:

```text
QDRANT SIDE (from DocumentChunk + ResolvedGraphCorpus)
 ├── Point ID:   chunk_id (UUIDv5)
 ├── Vectors:    Dense embedding + BM25 sparse vector (over embedding_text)
 └── Payload:    ticker, cik, form_type, filing_date, period_of_report,
                 canonical_section, chunk_type, chunk_key, text,
                 neo4j_node_ids  <── filled from ResolvedGraphCorpus.chunk_entity_ids[chunk_id]

NEO4J SIDE (from ResolvedGraphCorpus in extraction/entity_resolver.py)
 ├── Nodes:      ResolvedEntity (entity_id = UUIDv5, canonical_name, entity_type, aliases)
 └── Edges:      ResolvedRelation (source_entity_id, target_entity_id, relation_type,
                                   epistemic_status, valid_from, valid_to,
                                   provenance_quote, chunk_id, chunk_key, confidence)
```

*(Note: `DocumentChunk`, `ParsedFiling`, `ResolvedEntity`, `ResolvedRelation`, and `chunk_entity_ids` are implemented and tested today; the Qdrant/Neo4j upsert loaders and LangGraph agent tools are the next layer to be built on top of these schemas.)*

#### Code for Step 6
* **File:** `backend/extraction/entity_resolver.py` — `resolve_entities_and_relations()` (lines 446–463, 484–489)

```python
# Belongs to: Step 6 — Building the Qdrant-to-Neo4j Bridge chunk_entity_ids (entity_resolver.py)
    resolved_relations: list[ResolvedRelation] = []
    chunk_entity_map: dict[str, set[str]] = defaultdict(set)

    for res in extraction_results:
        for ent in res.entities:
            canon = alias_to_canonical.get((ent.entity_type, ent.name))
            if canon is not None:
                chunk_entity_map[res.chunk_id].add(canon.entity_id)

        for rel in res.relations:
            src = alias_to_canonical[(rel.source_type, rel.source_name)]
            tgt = alias_to_canonical[(rel.target_type, rel.target_name)]
            if src.entity_id == tgt.entity_id:
                continue  # prevent post-merge self-loops

            chunk_entity_map[res.chunk_id].add(src.entity_id)
            chunk_entity_map[res.chunk_id].add(tgt.entity_id)
...
    return ResolvedGraphCorpus(
        entities=canonical_entities,
        relations=resolved_relations,
        chunk_entity_ids={cid: sorted(eids) for cid, eids in chunk_entity_map.items()},
        merge_decisions=merge_decisions,
    )
```

---

## 4. Schemas Summary (`schemas/documents.py`)

```text
DocumentChunk
 ├── Identity:   chunk_id (UUIDv5), chunk_key, document_key, chunk_index
 ├── Filing:     ticker, cik, company_name, form_type, accession_number,
 │               filing_date, period_of_report, document_role, source_file, items
 ├── Section:    canonical_section, raw_section_title
 ├── Content:    chunk_type ("narrative" | "table"), text, embedding_text, token_count, content_hash
 └── Table:      table: ParsedTable | None  (enforced: table iff chunk_type == "table")

ParsedFiling
 ├── metadata:              FilingMetadata
 ├── chunks:                list[DocumentChunk]
 ├── total_tokens:          int
 ├── narrative_chunk_count: int
 ├── table_chunk_count:     int
 └── parser_version, parsed_at
```

#### Code for Section 4 (`DocumentChunk`, `ParsedFiling`)
* **File:** `backend/ingestion/schemas/documents.py` (lines 166–245)

```python
# Belongs to: Section 4 — DocumentChunk & ParsedFiling Schemas (schemas/documents.py)
class DocumentChunk(BaseModel):
    """Atomic narrative or table chunk ready for graph extraction and Qdrant indexing."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str 
    chunk_key: str = Field(min_length=1)
    document_key: str 
    accession_number: str | None  = None 
    ticker: str 
    cik: str | None = None 
    company_name: str 
    form_type: FormType 
    filing_date: date | None = None 
    period_of_report: date | None = None  
    document_role: DocumentRole
    source_file: str 
    canonical_section: CanonicalSection
    raw_section_title: str 
    items: list[str] = Field(default_factory=list)
    chunk_type: ChunkType
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    embedding_text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    content_hash: str | None = Field(default=None, min_length=64, max_length=64)
    table: ParsedTable | None = None 

    @field_validator("chunk_id")
    @classmethod
    def _validate_uuid(cls, value: str) -> str:
        parsed = uuid.UUID(value)
        return str(parsed)

    @field_validator("cik")
    @classmethod
    def _validate_optional_cik(cls, value: str | None) -> str | None:
        return normalize_cik(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_table_consistency(self) -> DocumentChunk:
        if self.chunk_type == ChunkType.TABLE and self.table is None:
            raise ValueError("DocumentChunk with chunk_type='table' must include ParsedTable.")
        if self.chunk_type == ChunkType.NARRATIVE and self.table is not None:
            raise ValueError("DocumentChunk with chunk_type='narrative' cannot attach a table.")
        return self


class ParsedFiling(BaseModel):
    """Complete parsed and chunked output for a single SEC filing document."""

    model_config = ConfigDict(extra="forbid")

    metadata: FilingMetadata
    chunks: list[DocumentChunk] = Field(default_factory=list)
    total_tokens: int = Field(ge=0)
    narrative_chunk_count: int = Field(ge=0)
    table_chunk_count: int = Field(ge=0)
    parser_version: str = "1.0.0"
    parsed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_chunks(
        cls,
        metadata: FilingMetadata,
        chunks: list[DocumentChunk],
        parser_version: str = "1.0.0",
    ) -> ParsedFiling:
        """Build a ParsedFiling while computing token and chunk counts deterministically."""
        narrative_count = sum(1 for c in chunks if c.chunk_type == ChunkType.NARRATIVE)
        table_count = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
        total_tokens = sum(c.token_count for c in chunks)
        return cls(
            metadata=metadata,
            chunks=chunks,
            total_tokens=total_tokens,
            narrative_chunk_count=narrative_count,
            table_chunk_count=table_count,
            parser_version=parser_version,
        )
```

---

## 5. System Design Rule to Remember

> **Rule #4:** Never split a table blindly, never embed raw text without a company/date/section breadcrumb, and use **both** a deterministic UUIDv5 `chunk_id` (filing identity) and a SHA-256 `content_hash` (change/duplicate detection). That lets you link Qdrant chunks directly to Neo4j nodes (`chunk_entity_ids`) and re-run pipelines safely without stale caches or duplicates.

---

**Next Note:** `05_extraction_and_entity_resolution.md` — Exact code & working of `backend/extraction/` (`schemas.py`, `extractor.py`, `relation_filter.py`, `entity_resolver.py`).
