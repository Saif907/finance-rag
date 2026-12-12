# 03 — Ingestion & Cleaning (How Your Code Actually Works)

> **In one line:** Plain Python code loads local SEC HTML files, extracts company/date metadata automatically, cleans hidden iXBRL tags, turns messy HTML tables into clean Markdown grids, and maps all filing sections into one shared format—at **\$0 AI cost**.

---

## 1. Files Involved in This Stage

| File | Role in Plain English |
| :--- | :--- |
| `backend/ingestion/pipeline.py` | Main coordinator (`ingest_local_directory`, `ingest_local_file`, `ingest_html`) |
| `backend/ingestion/schemas/enums.py` | Allowed fixed categories (`FormType`, `DocumentRole`, `CanonicalSection`, `ScaleUnit`, `ChunkType`) |
| `backend/ingestion/schemas/documents.py` | Strict Pydantic data shapes (`FilingMetadata`, `ParsedTable`, `DocumentBlock`, `DocumentChunk`, `ParsedFiling`) |
| `backend/ingestion/sources/local_loader.py` | Finds `.htm`/`.html` files, computes SHA-256 hash, decodes bytes safely |
| `backend/ingestion/sources/metadata_extractor.py` | Reads ticker, CIK, form type, filing period, and 8-K items without hardcoding |
| `backend/ingestion/parsers/html_parser.py` | Removes hidden junk, walks DOM in reading order, emits `DocumentBlock`s |
| `backend/ingestion/parsers/section_mapper.py` | Maps `10-K`, `20-F`, `8-K`, and `6-K` headings into shared `CanonicalSection` names |
| `backend/ingestion/parsers/table_extractor.py` | Expands `colspan`/`rowspan`, merges `$` cells, detects units, renders Markdown tables |

---

## 2. End-to-End Flow Inside `pipeline.py`

```mermaid
flowchart TD
    A["1. local_loader.py: discover_filing_paths() + load_local_filing()"] --> B["2. metadata_extractor.py: extract_filing_metadata() -> FilingMetadata"]
    B --> C["3. pipeline.py: Harmonize tickers sharing the same CIK (e.g., TSMC -> TSM)"]
    C --> D["4. html_parser.py: parse_html_blocks() -> list of DocumentBlock"]
    D --> D1["section_mapper.py: classify_heading()"]
    D --> D2["table_extractor.py: extract_table() -> ParsedTable"]
    D1 --> D
    D2 --> D
    D --> E["5. chunker.py: chunk_document_blocks() -> ParsedFiling (Covered in Note 04)"]
    E --> F["6. Save JSON: output/processed/{TICKER}/{document_key}__{role}.json"]
```

---

## 3. Step-by-Step: Reading + Exact Code

---

### Step 1: Finding & Reading Files (`sources/local_loader.py`)

1. **`discover_filing_paths(data_dir, tickers)`**
   - Walks all folders under `data_dir` and picks `.htm` / `.html` files using `is_filing_html_path()`.
   - Automatically skips saved browser asset folders (`*_files`), hidden folders (`.`), and `__pycache__`.

2. **`load_local_filing(file_path)`**
   - Reads raw bytes once and creates a **`sha256`** fingerprint (so identical files can be tracked reliably).
   - **`decode_html_bytes(raw_bytes)`:** SEC files are often saved in `utf-8` or `cp1252` (Windows-1252). It checks `<meta charset=...>` inside the first 4KB, decodes cleanly, and strips invisible control characters (`\x00-\x1f`, `\x7f-\x9f`).
   - Returns a `LoadedFiling(file_path, html_text, metadata)` dataclass.

#### Code for Step 1
* **File:** `backend/ingestion/sources/local_loader.py` — `load_local_filing()` (lines 99–118)

```python
# Belongs to: Step 1 — Finding & Reading Files (local_loader.py)
def load_local_filing(
    file_path: Path,
    parse_dom: bool = True,
) -> LoadedFiling:
    """Read, decode, hash, and extract FilingMetadata for one local SEC HTML file."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Filing file not found: '{resolved}'.")

    raw_bytes = resolved.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    html_text = decode_html_bytes(raw_bytes)
    soup = build_soup(html_text) if parse_dom else None
    metadata = extract_filing_metadata(
        html_text=html_text,
        source_path=resolved,
        sha256=sha256,
        soup=soup,
    )
    return LoadedFiling(file_path=resolved, html_text=html_text, metadata=metadata)
```

---

### Step 2: Smart Metadata Extraction (`sources/metadata_extractor.py` + `pipeline.py`)

Instead of hardcoding company names or filenames, `extract_filing_metadata()` fills **`FilingMetadata`** using a **4-step fallback chain**:

1. **EDGAR URL comment (`_extract_edgar_url_info`):**
   - Scans the first 8KB of HTML for an embedded `sec.gov/Archives/edgar/data/{cik}/{accession}/...` URL to pull `cik`, `accession_number`, and `source_url`.

2. **iXBRL `dei:*` tags (`_extract_dei_tags`):**
   - Reads official inline XBRL tags embedded in modern filings:
     - `dei:tradingsymbol` → `ticker`
     - `dei:entitycentralindexkey` → `cik` (zero-padded to 10 digits via `normalize_cik()`)
     - `dei:entityregistrantname` → `company_name`
     - `dei:documenttype` + `dei:amendmentflag` → `form_type` (`10-K`, `20-F`, `8-K`, `6-K`) and `is_amendment`
     - `dei:documentperiodenddate` → `period_of_report`

3. **Smart Fallbacks when iXBRL tags are missing (common in `8-K` exhibits like `EX-99.1`):**
   - **Document Role (`_infer_document_role`):** Checks filename stem for `ex-99_1` / `ex-99_2` → `DocumentRole.EXHIBIT_99_1`, `EXHIBIT_99_2`, `EXHIBIT_OTHER`, or `PRIMARY`.
   - **Date fallbacks:** Checks `<xbrli:enddate>` / `<xbrli:instant>`, then filename dates (`_FILENAME_DATE_RE` for `YYYYMMDD`).
   - **8-K Items (`_extract_8k_items`):** Extracts item codes like `1.01`, `2.02`, `5.02` from visible cover text.
   - **Repeatable `document_key`:** Uses `accession_number` if available, or `{ticker}_{form}_{sha256[:12]}`.

4. **CIK Ticker Harmonization (`pipeline.py`):**
   - In real folders, TSMC filings might live under both `TSM/` and `TSMC/`.
   - `ingest_local_directory()` groups loaded filings by `cik` and picks the shortest ticker (`TSM`) so all TSMC filings share one clean ticker name in `output/processed/TSM/`.

#### Code for Step 2
* **File A:** `backend/ingestion/sources/metadata_extractor.py` — `extract_filing_metadata()` (lines 279–302)

```python
# Belongs to: Step 2 (Parts 1–3) — 4-Tier Metadata Fallback Extraction (metadata_extractor.py)
    url_info = _extract_edgar_url_info(html_text[:8192])
    dei_map = _extract_dei_tags(parsed_soup)
    visible_head = _extract_visible_text_head(parsed_soup)

    ticker = _infer_ticker(dei_map, source_path, opts)
    form_type, is_amendment = _infer_form_type(
        dei_map, parsed_soup, visible_head, source_path, opts
    )
    document_role = _infer_document_role(source_path, opts)

    cik = opts.get("cik") or dei_map.get("dei:entitycentralindexkey") or url_info.get("cik")
    accession = opts.get("accession_number") or url_info.get("accession_number")
    company_name = (
        opts.get("company_name")
        or dei_map.get("dei:entityregistrantname")
        or ticker
    )
    period_of_report = (
        opts.get("period_of_report")
        or parse_flexible_date(dei_map.get("dei:documentperiodenddate"))
        or _extract_context_end_date(parsed_soup)
        or _extract_filename_date(source_path)
    )
```

* **File B:** `backend/ingestion/pipeline.py` — `ingest_local_directory()` (lines 64–78)

```python
# Belongs to: Step 2 (Part 4) — Harmonizing Tickers Sharing One CIK (pipeline.py)
    # Harmonize tickers across filings sharing the same CIK (e.g. 'TSM' vs folder 'TSMC').
    cik_to_ticker: dict[str, str] = {}
    for loaded in loaded_filings:
        cik = loaded.metadata.cik
        ticker = loaded.metadata.ticker
        if not cik:
            continue
        if cik not in cik_to_ticker or len(ticker) < len(cik_to_ticker[cik]):
            cik_to_ticker[cik] = ticker

    results: list[ParsedFiling] = []
    for loaded in loaded_filings:
        meta = loaded.metadata
        if meta.cik and cik_to_ticker.get(meta.cik) and cik_to_ticker[meta.cik] != meta.ticker:
            meta = meta.model_copy(update={"ticker": cik_to_ticker[meta.cik]})
```

---

### Step 3: Cleaning HTML & Walking Document Order (`parsers/html_parser.py`)

`parse_html_blocks()` converts messy HTML into a clean, ordered list of **`DocumentBlock`** objects:

1. **`_clean_dom(soup)` removes noise and exposes numbers:**
   - **Deletes completely (`.decompose()`):** `ix:header`, `ix:hidden`, `ix:references`, `ix:resources`, `script`, `style`, `noscript`, `svg`, `img`, and any tag with `display: none` or `visibility: hidden`.
   - **Unwraps (`.unwrap()`):** Keeps the visible text inside `ix:nonfraction`, `ix:nonnumeric`, `ix:continuation`, and `ix:footnote` while removing the wrapper XML tag.

2. **`_iter_flow_elements(node)` handles real-world SEC HTML quirks:**
   - **Nested layout tables:** Many SEC filings put an entire page inside an outer `<table>`. If a `<table>` contains another `<table>` inside it, `_iter_flow_elements()` steps *into* its cells instead of treating the whole page as one giant table.
   - **Inline kerning `<span>` fix (`_extract_inline_text`):** SEC HTML often splits one word across `<span>` tags. It joins text without inventing broken spaces inside words, only adding spaces on block breaks (`br`, `p`, `div`, `li`).
   - **Boilerplate filter (`_is_boilerplate_line`):** Drops running page numbers (`F-12`, `Page 3 of 40`), `Back to Contents` links, and divider lines (`____`, `----`).

3. **Tracks Short Preceding Captions:**
   - If a short line (`<= 180` chars) mentions `"in millions"`, `"consolidated statements"`, or `"revenue by"`, it saves it as `last_short_text` and passes it to the next `<table>` as its caption.

#### Code for Step 3
* **File:** `backend/ingestion/parsers/html_parser.py` — `_clean_dom()` (lines 65–79) & `_iter_flow_elements()` (lines 128–136)

```python
# Belongs to: Step 3 (Part 1) — Stripping Hidden Junk & Unwrapping iXBRL Numbers (html_parser.py)
def _clean_dom(soup: BeautifulSoup) -> Tag:
    """Strip hidden iXBRL/script/CSS nodes and unwrap visible inline XBRL tags."""
    for tag in soup.find_all(_REMOVE_TAGS):
        if isinstance(tag, Tag) and tag.parent is not None:
            tag.decompose()

    for hidden in soup.find_all(style=_HIDDEN_STYLE_RE):
        if isinstance(hidden, Tag) and hidden.parent is not None:
            hidden.decompose()

    for ix_tag in soup.find_all(_UNWRAP_IX_TAGS):
        if isinstance(ix_tag, Tag) and ix_tag.parent is not None:
            ix_tag.unwrap()

    return soup.body if soup.body is not None else soup
```

```python
# Belongs to: Step 3 (Part 2) — Stepping Into Nested Layout Tables (html_parser.py)
        if name == "table":
            if child.find("table") is not None:
                for tr in child.find_all("tr", recursive=False) or child.find_all("tr"):
                    if tr.find_parent("table") == child:
                        for cell in tr.find_all(["td", "th"], recursive=False):
                            yield from _iter_flow_elements(cell)
            else:
                yield child
            continue
```

---

### Step 4: Mapping `10-K`, `20-F`, `8-K`, `6-K` to One Taxonomy (`parsers/section_mapper.py`)

`classify_heading()` turns raw headings into one of **16 `CanonicalSection` values** (defined in `schemas/enums.py`), such as `business_overview`, `risk_factors`, `mda_operating_review`, `financial_statements`, `earnings_release`, `executive_change`, `ma_transaction`, and `monthly_revenue`.

**How it avoids false section switches:**
1. Rejects lines longer than 180 characters (`_MAX_HEADING_LENGTH`).
2. Rejects Table of Contents rows ending in a page number (e.g., `"Risk Factors .... 20"` via `looks_like_toc_line()`).
3. Rejects prose cross-references (e.g., `"Item 1A of this Form 10-K requires..."` via `_PROSE_CONTINUATION_RE`).
4. Uses separate maps (`_FORM_10K_ITEM_MAP`, `_FORM_20F_ITEM_MAP`, `_FORM_8K_ITEM_MAP`) plus `_KEYWORD_RULES` for `6-K` and `EX-99.1` exhibit titles (e.g., `"Monthly Net Revenue"` → `MONTHLY_REVENUE`).

#### Code for Step 4
* **File:** `backend/ingestion/parsers/section_mapper.py` — `classify_heading()` (lines 199–223)

```python
# Belongs to: Step 4 — Mapping Headings While Rejecting ToC & Prose Cross-Refs (section_mapper.py)
def classify_heading(
    text: str,
    form_type: FormType,
    document_role: DocumentRole = DocumentRole.PRIMARY,
) -> SectionMatch | None:
    """Classify a candidate heading line into a SectionMatch, or return None if not a heading."""
    cleaned = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    if not cleaned or len(cleaned) > _MAX_HEADING_LENGTH:
        return None
    if looks_like_toc_line(cleaned):
        return None

    item_match = _ITEM_HEADING_RE.match(cleaned)
    if item_match:
        item_code = _normalize_item_code(item_match.group(1))
        trailing_title = item_match.group(2).strip()
        if trailing_title and _PROSE_CONTINUATION_RE.match(trailing_title):
            return None
        section = _lookup_item_section(item_code, form_type, trailing_title)
        return SectionMatch(
            canonical_section=section,
            raw_title=cleaned,
            item_code=item_code,
            match_source="item",
        )
```

---

### Step 5: Extracting Financial Tables (`parsers/table_extractor.py`)

`extract_table()` is the workhorse for numbers. It turns each `<table>` into a `TableExtractionResult` with one of **4 outcomes**:

1. **`kind = "skip"`:** Empty tables or Table of Contents grids (detected by `Item X ... page#` rows and `#` anchor links).
2. **`kind = "heading"`:** Small 1–2 row tables used just to style a section title (like `Item 1.01` in an `8-K`). `html_parser.py` uses this to update `current_section`.
3. **`kind = "narrative"`:** Cover-page checkbox grids (`☐`, `☑`), non-financial cover tables, or 1-column wrapper boxes—emitted as clean text lines instead of fake tables.
4. **`kind = "table"`:** Real data tables! Here is what happens step-by-step:
   - **`_table_to_grid()`:** Expands HTML `rowspan` and `colspan` (capped 1..50) into a true 2D grid so columns never shift out of alignment.
   - **`_clean_grid()`:** Merges prefix tokens (`$`, `€`, `£`, `¥`, `NT$`, `US$`, `USD`, `(`, `$(`, `-$`) into the right cell, suffix tokens (`)`, `%`) into the left cell, and drops spacer/duplicate columns.
   - **Unit & Currency Detection:** Pulls standalone unit rows like `"(In millions)"` out of the table body into `caption`, and runs `_detect_scale_and_currency()` to set `ScaleUnit` (`BILLIONS`, `MILLIONS`, `THOUSANDS`, `PERCENT`) and `currency` (`TWD`, `USD`, `EUR`).
   - **Header Flattening (`_split_headers_and_rows`):** Detects up to **2 stacked non-numeric header rows** (e.g., Row 1 = `Year Ended Dec 31`, Row 2 = `2024 | 2023`) and merges them cleanly into column headers.
   - **Outputs `ParsedTable`:** Validates `row_count == len(rows)` and renders clean GitHub-flavored `markdown`.

#### Code for Step 5
* **File:** `backend/ingestion/parsers/table_extractor.py` — `_clean_grid()` (lines 121–132) & `extract_table()` (lines 296–325)

```python
# Belongs to: Step 5 (Grid Cleanup) — Merging Split Currency & Suffix Cells (table_extractor.py)
    merged: list[list[str]] = []
    for row in grid:
        buf = row[:]
        for i in range(len(buf) - 1):
            if buf[i] in _PREFIX_TOKENS and buf[i + 1]:
                buf[i + 1] = f"{buf[i]}{buf[i + 1]}"
                buf[i] = ""
        for i in range(1, len(buf)):
            if buf[i] in _SUFFIX_TOKENS and buf[i - 1]:
                buf[i - 1] = f"{buf[i - 1]}{buf[i]}"
                buf[i] = ""
        merged.append(buf)
```

```python
# Belongs to: Step 5 (Table Output) — Unit Notes, Currency, Headers & Markdown (table_extractor.py)
    # 4. Pull standalone unit-note rows like "(In millions)" into caption/scale_unit
    caption_parts: list[str] = [preceding_text.strip()] if preceding_text.strip() else []
    while len(grid) >= 2 and _is_standalone_unit_note_row(grid[0]):
        note_text = next(c.strip() for c in grid[0] if c.strip())
        caption_parts.append(note_text)
        grid = grid[1:]
        joined_rows = joined_rows[1:]

    if len(grid) < 2 or len(grid[0]) < 2:
        narrative = "\n".join(line for line in joined_rows if line)
        return TableExtractionResult(kind="narrative", narrative_text=narrative)

    caption = " — ".join(dict.fromkeys(p for p in caption_parts if p))
    scale_unit, currency = _detect_scale_and_currency(f"{caption}\n{full_text[:400]}")

    headers, data_rows = _split_headers_and_rows(grid)
    markdown = _render_markdown(headers, data_rows)

    parsed = ParsedTable(
        table_id=table_id,
        caption=caption,
        scale_unit=scale_unit,
        currency=currency,
        headers=headers,
        rows=data_rows,
        markdown=markdown,
        row_count=len(data_rows),
        col_count=len(headers),
    )
    return TableExtractionResult(kind="table", table=parsed)
```

---

## 4. Core Pydantic Schemas (`schemas/documents.py`)

Every schema sets `model_config = ConfigDict(extra="forbid")` so typos or unexpected keys fail immediately:

```text
FilingMetadata
 ├── ticker (uppercased), cik (10-digit zero-padded), company_name
 ├── form_type (10-K / 20-F / 8-K / 6-K), is_amendment
 ├── accession_number ("0000000000-00-000000"), document_key, document_role
 ├── period_of_report, fiscal_year, fiscal_period, items (8-K codes)
 └── sha256 (exact 64-char digest)

DocumentBlock (emitted by html_parser.py)
 ├── block_index, block_type ("narrative" | "table")
 ├── canonical_section, raw_section_title
 ├── text (prose string OR table.markdown)
 └── table: ParsedTable | None  (enforced: table iff block_type == "table")

ParsedTable (emitted by table_extractor.py)
 ├── table_id ("tbl-0001"), caption
 ├── scale_unit ("ones" | "thousands" | "millions" | "billions" | "percent" | "unknown")
 ├── currency ("USD" | "TWD" | "EUR" | None)
 ├── headers: list[str], rows: list[list[str]], markdown: str
 └── row_count, col_count
```

#### Code for Section 4 (`FilingMetadata`, `ParsedTable`, `DocumentBlock`)
* **File:** `backend/ingestion/schemas/documents.py` (lines 69–156)

```python
# Belongs to: Section 4 — Core Pydantic Schemas (schemas/documents.py)
class FilingMetadata(BaseModel):
    """Metadata describing a local or EDGAR-fetched SEC filing document."""

    model_config = ConfigDict(extra="forbid")

    ticker: str 
    cik: str | None = None 
    company_name : str 
    form_type : FormType
    is_amendment: bool = False 
    accession_number: str | None = None 
    document_key : str 
    document_role: DocumentRole = DocumentRole.PRIMARY
    source_file: str 
    source_url: str | None = None 
    filing_date: date | None = None 
    period_of_report: date | None = None 
    fiscal_year: int | None = Field(default=None,ge=1990,le=2100)
    fiscal_period : str | None = None 
    items: list[str] = Field(default_factory=list)
    sha256: str = Field(min_length=64,max_length=64)

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("ticker cannot be empty. ")
        
        return cleaned
    

    @field_validator("cik")
    @classmethod
    def _validate_optional_cil(cls, value: str | None) -> str | None:
        return normalize_cik(value) if value is not None else None 

    
    @field_validator("accession_number")
    @classmethod
    def _validate_optional_accession(cls, value: str | None) -> str | None:
        return format_accession_number(value) if value is not None else None

    
class ParsedTable(BaseModel):
    """Structured financial or operational table extracted cleanly from HTML."""

    model_config = ConfigDict(extra="forbid")

    table_id: str 
    caption: str = ""
    scale_unit: ScaleUnit = ScaleUnit.UNKNOWN
    currency: str | None = None 
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    col_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> ParsedTable:
        if self.row_count != len(self.rows):
            raise ValueError(
                f"row_count ({self.row_count}) does not match len(rows) ({len(self.rows)})."
            )
        return self


class DocumentBlock(BaseModel):
    """Ordered layout-aware unit emitted by the HTML parser prior to chunking."""

    model_config = ConfigDict(extra="forbid")

    block_index: int = Field(ge=0)
    block_type: ChunkType
    canonical_section: CanonicalSection
    raw_section_title: str
    text: str = Field(min_length=1)
    table: ParsedTable | None = None

    @model_validator(mode="after")
    def _validate_block_table(self) -> DocumentBlock:
        if self.block_type == ChunkType.TABLE and self.table is None:
            raise ValueError("DocumentBlock with block_type='table' must attach a ParsedTable.")
        if self.block_type == ChunkType.NARRATIVE and self.table is not None:
            raise ValueError("DocumentBlock with block_type='narrative' cannot attach a table.")
        return self
```

---

## 5. System Design Rule to Remember

> **Rule #3:** Real-world HTML is messy—never assume a `<table>` is a data table or that `"Item 1A"` is always a heading. Classify first (`skip` / `heading` / `narrative` / `table`), expand spans into a clean 2D grid, merge split `$`/`)` cells, and validate every output with strict Pydantic models (`extra="forbid"`).

---

**Next Note:** `04_chunking_and_data_model.md` — Exact code & working of `chunker.py`, `DocumentChunk`, UUIDv5 `chunk_id`s, and the `chunk_entity_ids` bridge.
