# 05 — Graph Extraction & Entity Resolution (How Your Code Actually Works)

> **In one line:** Instead of letting an LLM dump messy facts into Neo4j, your code selects high-value chunks, extracts strictly typed facts with exact verbatim quotes, runs 6 cheap quality gates, and merges duplicate company/product names in two cost-saving tiers.

---

## 1. Files Involved in This Stage

| File | Role in Plain English |
| :--- | :--- |
| `backend/extraction/schemas.py` | Defines the 8 node types (`EntityType`), 12 core links (`CoreRelationType`), quote checker, and `ExtractedEntity` / `ExtractedRelation` / `ChunkExtractionResult` |
| `backend/extraction/extractor.py` | Filters high-signal chunks, runs 3-mode async LLM extraction with disk caching & retries |
| `backend/extraction/relation_filter.py` | Runs 6 fast quality checks to drop bad/ungrounded edges + summarizes newly discovered relations |
| `backend/extraction/entity_resolver.py` | Merges duplicate aliases (`"TSMC"` ↔ `"Taiwan Semiconductor..."`) in 2 tiers and builds `ResolvedGraphCorpus` |

---

## 2. End-to-End Extraction & Merge Flow

```mermaid
flowchart TD
    A["1. ParsedFiling chunks (from Note 04)"] --> B["2. extractor.py: select_high_signal_chunks() (9 key sections, tables <= 25 rows)"]
    B --> C["3. extractor.py: extract_chunks_async() (Semaphore=5 + JSON Disk Cache)"]
    C --> M{"ExtractionMode"}
    M -- "4% Sample" --> M1["OPEN_DISCOVERY -> Summarize & Curate"]
    M -- "100% Corpus" --> M2["LOCKED (12 CoreRelationType values only)"]

    M2 --> D["4. relation_filter.py: filter_runtime_edges() (6 Quality Gates + Audit Report)"]
    D --> E["5. entity_resolver.py: Tier 1 Blocking (Seeds + Suffix Strip + Acronym/Lexical)"]
    E --> F{"Similarity Score?"}
    F -- ">= 0.99" --> U["Auto-Merge via Union-Find"]
    F -- "0.72 to 0.99" --> T2["6. Tier 2: Batched LLM Adjudication"]
    F -- "< 0.72" --> SEP["Keep Separate"]

    U --> OUT["7. ResolvedGraphCorpus (Deterministic entity_id + ResolvedRelation + chunk_entity_ids)"]
    T2 --> OUT
    SEP --> OUT
```

---

## 3. Step-by-Step: Reading + Exact Code

---

### Step 1: Filtering High-Value Chunks & Balanced Sampling (`extractor.py`)

Not every page in a 200-page `10-K` is worth spending LLM money on (for example, Table of Contents or boilerplate control checklists).

1. **`select_high_signal_chunks()`**
   - Keeps chunks only from **`HIGH_SIGNAL_SECTIONS`** (9 sections: `business_overview`, `risk_factors`, `properties_and_fabs`, `mda_operating_review`, `earnings_release`, `executive_change`, `ma_transaction`, `monthly_revenue`, `legal_proceedings`).
   - Skips huge tables with more than `25` rows (`max_table_rows_for_llm = 25`), because giant balance sheets belong in Qdrant/table lookup, not graph edge extraction.

2. **`sample_stratified_chunks()`**
   - For Phase 1 (`OPEN_DISCOVERY`), instead of running on 100% of chunks right away, it picks a balanced `~4%` sample (10–80 chunks) round-robin across `(ticker, form_type, canonical_section)` so every company and filing type is represented fairly.

#### Code for Step 1
* **File:** `backend/extraction/extractor.py` — `select_high_signal_chunks()` (lines 179–198) & `sample_stratified_chunks()` (lines 201–244)

```python
# Belongs to: Step 1 (Part 1) — High-Signal Chunk Filtering (extractor.py)
def select_high_signal_chunks(
    filings: Sequence[ParsedFiling],
    config: ExtractorConfig | None = None,
) -> list[DocumentChunk]:
    """Filter parsed filings down to high-signal narrative and concise table chunks."""
    cfg = config or ExtractorConfig()
    selected: list[DocumentChunk] = []

    for filing in filings:
        for chunk in filing.chunks:
            if chunk.canonical_section not in cfg.high_signal_sections:
                continue
            if chunk.chunk_type == ChunkType.TABLE:
                if not cfg.include_tables:
                    continue
                if chunk.table and chunk.table.row_count > cfg.max_table_rows_for_llm:
                    continue
            selected.append(chunk)

    return selected
```

```python
# Belongs to: Step 1 (Part 2) — Balanced Stratified Sampling for Discovery (extractor.py)
def sample_stratified_chunks(
    chunks: Sequence[DocumentChunk],
    fraction: float = 0.04,
    max_chunks: int = 80,
    min_chunks: int = 10,
    exclude_chunk_ids: set[str] | None = None,
) -> list[DocumentChunk]:
    """Sample a balanced subset across (ticker, form_type, canonical_section) strata."""
    excluded = exclude_chunk_ids or set()
    candidates = [c for c in chunks if c.chunk_id not in excluded]
    if not candidates:
        return []

    target_count = min(
        len(candidates),
        max_chunks,
        max(min_chunks, round(len(candidates) * fraction)),
    )

    strata: dict[tuple[str, str, str], list[DocumentChunk]] = defaultdict(list)
    for chunk in candidates:
        key = (chunk.ticker, chunk.form_type.value, chunk.canonical_section.value)
        strata[key].append(chunk)

    # Round-robin across strata (picking evenly spaced items inside each stratum)
    ordered_keys = sorted(strata.keys())
    sampled: list[DocumentChunk] = []
    cursors = {k: 0 for k in ordered_keys}

    while len(sampled) < target_count:
        progressed = False
        for key in ordered_keys:
            bucket = strata[key]
            idx = cursors[key]
            if idx < len(bucket):
                sampled.append(bucket[idx])
                cursors[key] = idx + 1
                progressed = True
                if len(sampled) >= target_count:
                    break
        if not progressed:
            break

    return sampled
```

---

### Step 2: 3-Mode Extraction, Prompting & Disk Cache (`extractor.py`)

1. **Three `ExtractionMode`s prevent schema drift:**
   - **`OPEN_DISCOVERY`:** Run on a small sample; allows the LLM to suggest new `UPPER_SNAKE_CASE` relation names so you don't miss important domain links.
   - **`HOLDOUT_VALIDATION`:** Tests your locked list on unseen chunks (`OTHER` allowed only if genuinely missing).
   - **`LOCKED`:** Runs on 100% of high-signal chunks; strictly allows **only** the 12 `CoreRelationType` values.

2. **`build_extraction_prompts()` enforces 4 strict rules:**
   - Must copy an **exact verbatim `provenance_quote`** from the chunk.
   - No self-loops or generic placeholders (`"the Company"`, `"we"`).
   - Must tag **`epistemic_status`** (`asserted` fact vs. `contingent` pending deal vs. `hypothetical` `"if..."` risk).
   - Injects **`Anchor Date`** (`period_of_report` or `filing_date`) so the LLM fills `valid_from` / `valid_to` cleanly.

3. **`_extract_single_chunk()` saves money & prevents stale cache bugs:**
   - Checks `cache_dir/{mode}/{chunk_id}.json` first—and verifies `cached.content_hash == chunk.content_hash` (when both are set). If unchanged, returns from disk immediately (**\$0**); if chunk text changed, it bypasses the stale cache and re-extracts.
   - Limits parallel API calls with `asyncio.Semaphore(5)` (`max_concurrency=5`) and retries up to 2 times with backoff (`1.5s`, `3.0s`).

#### Code for Step 2
* **File:** `backend/extraction/extractor.py` — `build_extraction_prompts()` (lines 247–297) & `_extract_single_chunk()` (lines 380–424)

```python
# Belongs to: Step 2 (Part 1 & 2) — Mode-Specific Prompting + Anchor Date (extractor.py)
def build_extraction_prompts(
    chunk: DocumentChunk,
    config: ExtractorConfig,
) -> tuple[str, str]:
    """Construct mode-specific system and user prompts with anchor temporal context."""
    entity_list = ", ".join(e.value for e in EntityType)
    locked_sorted = ", ".join(sorted(config.locked_relations))

    if config.mode == ExtractionMode.OPEN_DISCOVERY:
        rel_instruction = (
            f"Prefer these core relation_type values when they fit: [{locked_sorted}]. "
            "If a clear, important domain relationship does NOT fit any core type, "
            "invent a concise UPPER_SNAKE_CASE relation_type (e.g., LICENSES_IP_FROM, REGULATED_BY). "
            f"Extract at most {MAX_RELATIONS_PER_CHUNK} relations."
        )
    elif config.mode == ExtractionMode.HOLDOUT_VALIDATION:
        rel_instruction = (
            f"Use ONLY these allowed relation_type values: [{locked_sorted}, OTHER]. "
            "Use OTHER only when an important factual relationship genuinely does not fit any locked type."
        )
    else:
        rel_instruction = (
            f"Use ONLY these locked relation_type values: [{locked_sorted}]. "
            "Do NOT invent any relation_type outside this list."
        )

    system_prompt = (
        "You are a senior financial knowledge-graph extractor for SEC filings.\n"
        f"Allowed entity_type values: [{entity_list}].\n"
        f"{rel_instruction}\n"
        "Rules:\n"
        "1. Every relation MUST include an exact verbatim provenance_quote copied directly from the chunk text.\n"
        "2. Do not create self-loops or generic entities like 'the Company', 'we', or 'certain customers'.\n"
        "3. Tag epistemic_status as 'asserted' (fact), 'contingent' (pending/conditional), "
        "or 'hypothetical' (risk scenario / 'if...').\n"
        "4. Populate valid_from / valid_to (YYYY-MM-DD or YYYY) when stated or implied by the filing period."
    )

    anchor_date = (
        chunk.period_of_report.isoformat()
        if chunk.period_of_report
        else (chunk.filing_date.isoformat() if chunk.filing_date else "unknown")
    )
    user_prompt = (
        f"Company: {chunk.company_name} ({chunk.ticker})\n"
        f"Form: {chunk.form_type.value} | Role: {chunk.document_role.value} | "
        f"Anchor Date: {anchor_date}\n"
        f"Section: {chunk.raw_section_title} ({chunk.canonical_section.value})\n\n"
        f"CHUNK TEXT:\n{chunk.text}"
    )
    return system_prompt, user_prompt
```

```python
# Belongs to: Step 2 (Part 3) — Disk Cache (With content_hash Check), Bounded Concurrency & Retries (extractor.py)
async def _extract_single_chunk(
    chunk: DocumentChunk,
    backend: ExtractionBackend,
    config: ExtractorConfig,
    semaphore: asyncio.Semaphore,
) -> ChunkExtractionResult | None:
    """Extract one chunk with disk-cache lookup, bounded concurrency, and retries."""
    if config.cache_dir is not None:
        cpath = _cache_path(config.cache_dir, config.mode, chunk.chunk_id)
        if cpath.is_file():
            cached = ChunkExtractionResult.model_validate_json(
                cpath.read_text(encoding="utf-8")
            )
            if (
                chunk.content_hash is None
                or cached.content_hash is None
                or cached.content_hash == chunk.content_hash
            ):
                return cached

    sys_prompt, user_prompt = build_extraction_prompts(chunk, config)

    async with semaphore:
        last_err: Exception | None = None
        for attempt in range(config.max_retries + 1):
            try:
                payload = await backend.extract(sys_prompt, user_prompt)
                result = _to_chunk_result(
                    chunk=chunk,
                    payload=payload,
                    config=config,
                    model_used=backend.model_name,
                )
                if config.cache_dir is not None:
                    cpath = _cache_path(config.cache_dir, config.mode, chunk.chunk_id)
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(result.model_dump_json(indent=2), encoding="utf-8")
                return result
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < config.max_retries:
                    await asyncio.sleep(1.5 * (attempt + 1))

    logger.warning("Extraction failed for chunk %s: %s", chunk.chunk_id, last_err)
    return None
```

---

### Step 3: 6 Automated Runtime Quality Gates (`relation_filter.py`)

LLMs still occasionally slip past prompt rules. `filter_runtime_edges()` runs **6 fast, zero-cost checks** and counts every rejection in a **`RuntimeFilterReport`**:

1. **Allowed relation check:** Drops any edge outside `CoreRelationType`.
2. **Confidence gate:** Drops edges below `min_confidence = 0.65`.
3. **Verbatim quote verification (`quote_exists_in_text()`):** Normalizes smart quotes/spaces and checks that `provenance_quote` *actually appears* in the source chunk text.
4. **Self-loop block:** Drops `source == target`.
5. **Generic entity block:** Drops vague nodes in `DEFAULT_GENERIC_ENTITIES` (like `"the company"`, `"we"`, `"suppliers"`, `"certain customers"`).
6. **Hypothetical edge gate:** Only allows `HYPOTHETICAL` edges on `HAS_RISK`—never lets a hypothetical `"what if"` scenario pretend to be a real `SUPPLIES_TO` fact!

*(Note: `relation_filter.py` also includes `summarize_discovered_relations()` and `DISCOVERED_SYNONYM_MAP` to help map `OPEN_DISCOVERY` labels like `FOUNDRY_FOR` → `SUPPLIES_TO`.)*

#### Code for Step 3
* **File:** `backend/extraction/relation_filter.py` — `filter_runtime_edges()` (lines 184–235)

```python
# Belongs to: Step 3 — 6 Automated Quality Gates Before Graph Resolution (relation_filter.py)
def filter_runtime_edges(
    results: list[ChunkExtractionResult],
    chunk_texts: dict[str, str] | None = None,
    config: RuntimeEdgeFilterConfig | None = None,
) -> tuple[list[ChunkExtractionResult], RuntimeFilterReport]:
    """Apply automated runtime gates to locked-schema extraction results."""
    cfg = config or RuntimeEdgeFilterConfig()
    report = RuntimeFilterReport()
    filtered_results: list[ChunkExtractionResult] = []

    for res in results:
        kept: list[ExtractedRelation] = []
        src_text = chunk_texts.get(res.chunk_id) if chunk_texts else None

        for rel in res.relations:
            report.total_input_edges += 1

            if rel.relation_type not in cfg.allowed_relations:
                report.dropped_disallowed_relation += 1
                continue
            if rel.confidence < cfg.min_confidence:
                report.dropped_low_confidence += 1
                continue
            if src_text is not None and not quote_exists_in_text(
                rel.provenance_quote, src_text
            ):
                report.dropped_ungrounded += 1
                continue

            src_norm = _norm_entity_name(rel.source_name)
            tgt_norm = _norm_entity_name(rel.target_name)
            if cfg.block_self_loops and src_norm == tgt_norm:
                report.dropped_self_loop += 1
                continue
            if cfg.block_generic_entities and (
                src_norm in cfg.generic_entities or tgt_norm in cfg.generic_entities
            ):
                report.dropped_generic_entity += 1
                continue
            if (
                rel.epistemic_status == EpistemicStatus.HYPOTHETICAL
                and rel.relation_type not in cfg.allow_hypothetical_only_on
            ):
                report.dropped_hypothetical_non_risk += 1
                continue

            kept.append(rel)
            report.kept_edges += 1

        filtered_results.append(res.model_copy(update={"relations": kept}))

    return filtered_results, report
```

---

### Step 4: Two-Tier Entity Resolution & Name Merging (`entity_resolver.py`)

`resolve_entities_and_relations()` ensures `"TSMC"`, `"TSM"`, and `"Taiwan Semiconductor Manufacturing Company Limited"` become **one** canonical node (`entity_id`), **without** calling an LLM on all $N^2$ pairs:

1. **Tier 1A — Metadata Seeds:** Automatically links `meta.company_name` ↔ `meta.ticker` from `FilingMetadata`.
2. **Tier 1B — Corporate Suffix Collapse:** `normalize_entity_key()` strips suffixes (`inc`, `corp`, `ltd`, `limited`, `co`, `llc`, etc.) so `"NVIDIA Corp."` and `"NVIDIA Corporation"` merge at **\$0 cost**.
3. **Tier 1C — Lexical & Acronym Blocking (`_lexical_similarity`):**
   - Computes acronyms (`compute_acronym()` turns `"Taiwan Semiconductor Manufacturing Company Limited"` → `"TSMC"` → score `0.92` against `"TSMC"`!) plus `SequenceMatcher` and token Jaccard similarity.
   - `>= 0.99` (`auto_merge_threshold`): merges automatically via `_UnionFind`.
   - `0.72` to `0.99` (`blocking_threshold`): flagged as ambiguous candidate pairs.
4. **Tier 2 — Batched LLM Adjudication (`OpenAIEntityAdjudicator`):**
   - Sends **only** those ambiguous pairs (in batches of 20) to an LLM with explicit rules: *never merge distinct product generations like `H100` vs `B200` or parent vs subsidiary unless they are true aliases*.
5. **Final Cleanup & Outputs (`ResolvedGraphCorpus`):**
   - Generates deterministic UUIDv5 `entity_id` via `build_entity_id(entity_type, canonical_name)`.
   - Rewrites edges into `ResolvedRelation`, drops any post-merge self-loops, records every merge in `AliasMergeDecision`, and builds `chunk_entity_ids` (`chunk_id → list[entity_id]`) for Qdrant!

#### Code for Step 4
* **File:** `backend/extraction/entity_resolver.py` — `_lexical_similarity()` (lines 65–92) & Tier 1C / Tier 2 loop in `resolve_entities_and_relations()` (lines 362–398)

```python
# Belongs to: Step 4 (Tier 1C) — Acronym + Sequence + Jaccard Similarity (entity_resolver.py)
def _lexical_similarity(a: str, b: str) -> float:
    """Combine sequence ratio, token Jaccard, and acronym matching into [0.0, 1.0]."""
    na = normalize_entity_key(a)
    nb = normalize_entity_key(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    # Acronym check (e.g., 'TSMC' vs 'Taiwan Semiconductor Manufacturing Company Limited')
    acr_a = compute_acronym(a)
    acr_b = compute_acronym(b)
    a_compacts = {
        na.replace(" ", ""),
        normalize_entity_key(a, strip_corporate_suffixes=False).replace(" ", ""),
    }
    b_compacts = {
        nb.replace(" ", ""),
        normalize_entity_key(b, strip_corporate_suffixes=False).replace(" ", ""),
    }
    if (acr_a and acr_a.lower() in b_compacts) or (acr_b and acr_b.lower() in a_compacts):
        return 0.92

    seq_score = SequenceMatcher(None, na, nb).ratio()
    toks_a = set(na.split())
    toks_b = set(nb.split())
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    return max(seq_score, jaccard)
```

```python
# Belongs to: Step 4 (Tier 1C -> Tier 2) — Blocking Ambiguous Pairs & Batched LLM Check (entity_resolver.py)
        candidate_pairs: list[tuple[int, EntityType, str, str]] = []
        for i in range(len(cluster_reps)):
            rep_a, members_a = cluster_reps[i]
            for j in range(i + 1, len(cluster_reps)):
                rep_b, members_b = cluster_reps[j]
                sim = max(
                    _lexical_similarity(ma, mb)
                    for ma in members_a
                    for mb in members_b
                )
                if sim >= cfg.auto_merge_threshold:
                    uf.union(rep_a, rep_b)
                elif sim >= cfg.blocking_threshold:
                    candidate_pairs.append((len(candidate_pairs), etype, rep_a, rep_b))

        # Tier 2: LLM adjudication on blocked ambiguous pairs
        llm_preferred_by_member: dict[str, str] = {}
        if adjudicator is not None and candidate_pairs:
            for start in range(0, len(candidate_pairs), cfg.adjudication_batch_size):
                batch = candidate_pairs[start : start + cfg.adjudication_batch_size]
                decisions = await adjudicator.adjudicate(batch)
                pair_lookup = {item[0]: (item[2], item[3]) for item in batch}
                for dec in decisions:
                    if dec.same_entity and dec.pair_index in pair_lookup:
                        a, b = pair_lookup[dec.pair_index]
                        uf.union(a, b)
                        if dec.canonical_name.strip():
                            llm_preferred_by_member[a] = dec.canonical_name.strip()
                        merge_decisions.append(
                            AliasMergeDecision(
                                entity_type=etype,
                                canonical_name=dec.canonical_name.strip() or a,
                                merged_aliases=[a, b],
                                tier="tier2_llm",
                                reason=dec.reason,
                            )
                        )
```

---

## 4. Core Pydantic Schemas (`extraction/schemas.py` & `entity_resolver.py`)

```text
Allowed Graph Types (extraction/schemas.py)
 ├── EntityType (8 labels): Company, ProductOrTech, Facility, Person,
 │                          RiskFactor, FinancialMetric, CorporateEvent, RegulatorOrBody
 └── CoreRelationType (12 edges): SUPPLIES_TO, DEPENDS_ON_TECH, PRODUCES, COMPETES_WITH,
                                  PARTNERS_WITH, OPERATES_FACILITY, SUBSIDIARY_OF,
                                  EXECUTIVE_OF, HAS_RISK, REPORTED_METRIC,
                                  PARTICIPATED_IN_EVENT, TARGETS_ENTITY

Raw Extraction Output (extraction/schemas.py)
 ├── ExtractedEntity       → name, entity_type, aliases, description
 ├── ExtractedRelation     → source/target, relation_type, epistemic_status, valid_from/valid_to, provenance_quote, confidence
 └── ChunkExtractionResult → chunk_id, chunk_key, ticker, form_type, mode, entities, relations (max 25), content_hash

Resolved Output for Neo4j + Qdrant (extraction/entity_resolver.py)
 ├── ResolvedEntity        → entity_id (UUIDv5), canonical_name, entity_type, aliases, description
 ├── ResolvedRelation      → source_entity_id, target_entity_id, relation_type, valid_from/valid_to, provenance_quote, chunk_id
 ├── AliasMergeDecision    → entity_type, canonical_name, merged_aliases, tier ("tier1_lexical" | "tier2_llm"), reason
 └── ResolvedGraphCorpus   → entities, relations, chunk_entity_ids, merge_decisions
```

#### Code for Section 4A (`EntityType`, `CoreRelationType`, `ExtractedEntity`, `ExtractedRelation`, `ChunkExtractionResult`)
* **File:** `backend/extraction/schemas.py` (lines 32–60, 89–176)

```python
# Belongs to: Section 4 — Extraction Taxonomy & Raw Output Schemas (extraction/schemas.py)
class EntityType(StrEnum):
    """Closed set of canonical Neo4j node labels."""

    COMPANY = "Company"
    PRODUCT_OR_TECH = "ProductOrTech"
    FACILITY = "Facility"
    PERSON = "Person"
    RISK_FACTOR = "RiskFactor"
    FINANCIAL_METRIC = "FinancialMetric"
    CORPORATE_EVENT = "CorporateEvent"
    REGULATOR_OR_BODY = "RegulatorOrBody"


class CoreRelationType(StrEnum):
    """Human-defined core relationship types forming the Neo4j backbone."""

    SUPPLIES_TO = "SUPPLIES_TO"
    DEPENDS_ON_TECH = "DEPENDS_ON_TECH"
    PRODUCES = "PRODUCES"
    COMPETES_WITH = "COMPETES_WITH"
    PARTNERS_WITH = "PARTNERS_WITH"
    OPERATES_FACILITY = "OPERATES_FACILITY"
    SUBSIDIARY_OF = "SUBSIDIARY_OF"
    EXECUTIVE_OF = "EXECUTIVE_OF"
    HAS_RISK = "HAS_RISK"
    REPORTED_METRIC = "REPORTED_METRIC"
    PARTICIPATED_IN_EVENT = "PARTICIPATED_IN_EVENT"
    TARGETS_ENTITY = "TARGETS_ENTITY"


class ExtractedEntity(BaseModel):
    """Canonical entity candidate extracted from a single filing chunk."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
    description: str = ""

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = _WHITESPACE_RE.sub(" ", value).strip()
        if not cleaned:
            raise ValueError("Entity name cannot be empty.")
        return cleaned


class ExtractedRelation(BaseModel):
    """Typed temporal edge with mandatory verbatim provenance quote."""

    model_config = ConfigDict(extra="forbid")

    source_name: str = Field(min_length=1)
    source_type: EntityType
    target_name: str = Field(min_length=1)
    target_type: EntityType
    relation_type: str = Field(min_length=2)
    is_discovered: bool = False
    epistemic_status: EpistemicStatus = EpistemicStatus.ASSERTED
    detail: str = ""
    properties: dict[str, str | float | int | bool] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_to: str | None = None
    provenance_quote: str = Field(min_length=8)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("relation_type")
    @classmethod
    def _normalize_rel(cls, value: str) -> str:
        return normalize_relation_label(value)

    @model_validator(mode="after")
    def _validate_core_vs_discovered(self) -> ExtractedRelation:
        core_values = {member.value for member in CoreRelationType}
        if (
            not self.is_discovered
            and self.relation_type != "OTHER"
            and self.relation_type not in core_values
        ):
            raise ValueError(
                f"Relation '{self.relation_type}' is not in CoreRelationType; "
                "set is_discovered=True during open discovery."
            )
        return self


class ChunkExtractionResult(BaseModel):
    """Validated graph extraction payload for a single DocumentChunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    chunk_key: str
    ticker: str
    form_type: FormType
    mode: ExtractionMode = ExtractionMode.LOCKED
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(
        default_factory=list,
        max_length=MAX_RELATIONS_PER_CHUNK,
    )
    model_used: str = ""
    content_hash: str | None = Field(default=None, min_length=64, max_length=64)

    def partition_verified_relations(
        self, chunk_text: str
    ) -> tuple[list[ExtractedRelation], list[ExtractedRelation]]:
        """Split extracted relations into (grounded, ungrounded) against chunk_text."""
        grounded: list[ExtractedRelation] = []
        ungrounded: list[ExtractedRelation] = []
        for rel in self.relations:
            if quote_exists_in_text(rel.provenance_quote, chunk_text):
                grounded.append(rel)
            else:
                ungrounded.append(rel)
        return grounded, ungrounded
```

#### Code for Section 4B (`ResolvedEntity`, `ResolvedRelation`, `AliasMergeDecision`, `ResolvedGraphCorpus`)
* **File:** `backend/extraction/entity_resolver.py` (lines 197–253)

```python
# Belongs to: Section 4 — Resolved Graph Output Schemas (extraction/entity_resolver.py)
class ResolvedEntity(BaseModel):
    """Canonical entity node ready for Neo4j upsert."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    canonical_name: str
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class ResolvedRelation(BaseModel):
    """Canonicalized temporal edge pointing to resolved Neo4j entity IDs."""

    model_config = ConfigDict(extra="forbid")

    source_entity_id: str
    source_name: str
    source_type: EntityType
    target_entity_id: str
    target_name: str
    target_type: EntityType
    relation_type: str
    epistemic_status: EpistemicStatus
    detail: str = ""
    properties: dict[str, str | float | int | bool] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_to: str | None = None
    provenance_quote: str
    chunk_id: str
    chunk_key: str
    confidence: float


class AliasMergeDecision(BaseModel):
    """Audit record of Tier-1 / Tier-2 alias resolution for :DecisionTrace logging."""

    model_config = ConfigDict(extra="forbid")

    entity_type: EntityType
    canonical_name: str
    merged_aliases: list[str]
    tier: str
    reason: str = ""


class ResolvedGraphCorpus(BaseModel):
    """Complete deduplicated entity & relation output ready for Neo4j and Qdrant."""

    model_config = ConfigDict(extra="forbid")

    entities: list[ResolvedEntity] = Field(default_factory=list)
    relations: list[ResolvedRelation] = Field(default_factory=list)
    chunk_entity_ids: dict[str, list[str]] = Field(default_factory=dict)
    merge_decisions: list[AliasMergeDecision] = Field(default_factory=list)
```

---

## 5. System Design Rule to Remember

> **Rule #5:** Never trust raw LLM graph extraction directly into your database. Lock the schema after small stratified discovery, enforce verbatim quote + epistemic status checks with cheap Python gates, and resolve aliases in **two tiers** (fast lexical/acronym filter first → batched LLM only on ambiguous pairs).

---

**Next Note:** `06_agent_serving_and_evals.md` — The next build layer: Qdrant/Neo4j loaders, the bounded LangGraph agent (4 safe parameterized tools + Evidence Grader), FastAPI SSE serving, and Golden Evals.
