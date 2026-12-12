# 06 — Dual Storage: Qdrant & Neo4j (How Your Code Actually Works)

> **In one line:** `storage/qdrant/` stores text and tables with both meaning + keyword search (skipping unchanged chunks via `content_hash`), while `storage/neo4j/` stores clean entities, dated edges, `:DecisionTrace` logs, and NetworkX communities with 4 safe parameterized tools.

---

## 1. Files Involved in This Stage

| File | Role in Plain English |
| :--- | :--- |
| `backend/storage/qdrant/schemas.py` | Search modes (`SearchMode`), `QdrantStoreConfig`, `QdrantUpsertReport`, `RetrievedChunk` |
| `backend/storage/qdrant/embeddings.py` | Embedding protocols + `OpenRouterDenseEmbedder` + local `FastEmbedSparseBM25` |
| `backend/storage/qdrant/client.py` | Creates local/cloud Qdrant client, loads `output/processed/` JSONs, builds chunk payloads |
| `backend/storage/qdrant/store.py` | Creates collection + indexes, runs incremental `upsert_chunks()`, runs 3-mode `search()` |
| `backend/storage/neo4j/schemas.py` | `Neo4jStoreConfig`, `Neo4jUpsertReport`, `CommunitySummary`, `EntitySeed`, `GraphNeighbor`, `GraphPathResult` |
| `backend/storage/neo4j/client.py` | Creates and verifies the Neo4j AuraDB `Driver` from `settings.get_neo4j_credentials()` |
| `backend/storage/neo4j/communities.py` | Builds a `networkx` graph, finds Louvain clusters, and summarizes them |
| `backend/storage/neo4j/store.py` | Creates Neo4j constraints, runs idempotent `UNWIND` batch writes, and provides 4 safe read tools |

---

## 2. Dual-Store Flow Diagram

```mermaid
flowchart LR
    PF["ParsedFiling (from Note 04)"] --> QC["QdrantChunkStore.upsert_filings()"]
    RG["ResolvedGraphCorpus (from Note 05)"] --> QC
    RG --> NC["Neo4jGraphStore.upsert_corpus()"]
    RG --> CM["detect_and_summarize_communities() (NetworkX Louvain)"] --> NC2["Neo4jGraphStore.upsert_communities()"]

    QC --> QDB[("Qdrant DB: dense + bm25 + content_hash + neo4j_node_ids")]
    NC --> NDB[("Neo4j AuraDB: :Entity + dated edges + :DecisionTrace + :Community")]
    NC2 --> NDB

    QDB -. "Returns neo4j_node_ids" .-> AGENT["LangGraph Agent"]
    NDB -. "4 Safe Parameterized Tools" .-> AGENT
```

---

## 3. Step-by-Step Reading + Exact Code

---

### Step 1: Qdrant Collection Setup & Payload Indexes (`storage/qdrant/store.py`)

`QdrantChunkStore.ensure_collection()` sets up one collection (`"sec_chunks"`) with **two named vectors** per chunk:
1. **`"dense"`** (`1536` dims, Cosine similarity) — for meaning/semantic search.
2. **`"bm25"`** (Sparse vector with IDF modifier) — for exact keywords, tickers, and codes (`"CoWoS"`, `"Item 2.02"`).

**Smart local vs. cloud index handling:**
- Local Qdrant (`use_local=True`) scans payloads in memory and prints a `UserWarning` if you create non-text payload indexes.
- Qdrant Server / Cloud (`use_local=False`) **requires** payload indexes before filtering.
- So `should_index` automatically creates **14 indexes** (`11 KEYWORD`, `2 DATETIME` for `filing_date` & `period_of_report`, `1 INTEGER` for `chunk_index`) when remote or explicitly requested—and skips them cleanly in local mode.

#### Code for Step 1
* **File:** `backend/storage/qdrant/store.py` — `ensure_collection()`

```python
# Belongs to: Step 1 — Hybrid Collection & Cloud-Ready Payload Indexes (qdrant/store.py)
    def ensure_collection(self) -> None:
        """Create the hybrid collection and (when remote/requested) payload indexes."""
        name = self.config.collection_name
        if self.client.collection_exists(name):
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config={
                self.config.dense_vector_name: models.VectorParams(
                    size=self.dense_embedder.dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.config.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        should_index = (
            self.config.create_payload_indexes
            if self.config.create_payload_indexes is not None
            else not self.config.use_local
        )
        if not should_index:
            return

        for field_name in _KEYWORD_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        for date_field in _DATE_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=name,
                field_name=date_field,
                field_schema=models.PayloadSchemaType.DATETIME,
            )
        self.client.create_payload_index(
            collection_name=name,
            field_name="chunk_index",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
```

---

### Step 2: Incremental Qdrant Upserts Using `content_hash` (`storage/qdrant/store.py`)

Calling the embedding API on thousands of unchanged chunks wastes time and money. `upsert_chunks()` checks Qdrant first via `_fetch_existing_state()`:

1. **Unchanged (`content_hash` AND `neo4j_node_ids` match):** Skipped (**\$0 cost**).
2. **Only `neo4j_node_ids` changed** (for example, after running Neo4j entity resolution): Calls `set_payload()` to patch only `neo4j_node_ids` without re-embedding (**\$0 embedding cost**).
3. **New or edited (`content_hash` changed):** Generates dense + BM25 vectors over `chunk.embedding_text` and upserts in batches of `64`.

#### Code for Step 2
* **File:** `backend/storage/qdrant/store.py` — `upsert_chunks()`

```python
# Belongs to: Step 2 — Incremental Sync Saving Embedding Cost (qdrant/store.py)
            to_embed: list[tuple[DocumentChunk, dict[str, Any]]] = []
            for chunk in batch:
                node_ids = sorted(set(entity_map.get(chunk.chunk_id, [])))
                payload = build_chunk_payload(chunk, neo4j_node_ids=node_ids)
                prev = existing.get(chunk.chunk_id)

                if prev is not None and prev[0] == payload["content_hash"]:
                    if prev[1] == node_ids:
                        report.skipped_unchanged += 1
                    else:
                        self.client.set_payload(
                            collection_name=self.config.collection_name,
                            payload={"neo4j_node_ids": node_ids},
                            points=[chunk.chunk_id],
                        )
                        report.payload_only_updated += 1
                    continue

                to_embed.append((chunk, payload))
```

---

### Step 3: 3-Mode Agentic Search (`SEMANTIC`, `BM25`, `HYBRID`) (`storage/qdrant/store.py`)

Because every point stores both `"dense"` and `"bm25"` vectors, the agent picks the best search mode per question via `SearchMode`:

1. **`SearchMode.BM25`:** Keyword-only (`\$0` dense API call). Best for exact codes like `"Item 2.02"` or `"CoWoS"`.
2. **`SearchMode.SEMANTIC`:** Dense-only. Best for conceptual phrasing.
3. **`SearchMode.HYBRID`:** Prefetches both `dense` and `bm25` and merges them using **Reciprocal Rank Fusion (`Fusion.RRF`)**.

All 3 modes share `_build_filter()` supporting `ticker`, `cik`, `form_type`, `document_role`, `canonical_section`, `chunk_type`, `neo4j_node_id`, `period_from`/`period_to`, and `filing_from`/`filing_to`.

#### Code for Step 3
* **File:** `backend/storage/qdrant/store.py` — `search()`

```python
# Belongs to: Step 3 — Semantic, BM25, or Hybrid (RRF) Search (qdrant/store.py)
        if resolved_mode == SearchMode.SEMANTIC:
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=self.dense_embedder.embed_query(cleaned),
                using=self.config.dense_vector_name,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        elif resolved_mode == SearchMode.BM25:
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=self.sparse_embedder.embed_sparse([cleaned])[0],
                using=self.config.sparse_vector_name,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            dense_q = self.dense_embedder.embed_query(cleaned)
            sparse_q = self.sparse_embedder.embed_sparse([cleaned])[0]
            prefetch_limit = max(limit * 3, 20)
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_q,
                        using=self.config.dense_vector_name,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                    models.Prefetch(
                        query=sparse_q,
                        using=self.config.sparse_vector_name,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
```

---

### Step 4: Neo4j Schema & Idempotent `UNWIND` Graph Writes (`storage/neo4j/store.py`)

1. **`ensure_schema()`** creates 3 uniqueness constraints (`:Entity(entity_id)`, `:Community(community_id)`, `:DecisionTrace(trace_id)`) and 2 lookup indexes (`canonical_name`, `entity_type`).
2. **`upsert_corpus()`** writes data in fast `UNWIND` batches (`batch_size=200`) instead of 1 query per node/edge:
   - **Entities:** Validates label against `EntityType` allowlist (`_validate_entity_label`) and merges on `entity_id`.
   - **Temporal Edges:** Validates relationship label (`_validate_relation_type`), serializes extra `properties` safely as JSON (`properties_json`), and builds a unique **`edge_key`**:
     `"{source_entity_id}::{relation_type}::{target_entity_id}::{chunk_id}"`
     - Different relation types (`SUPPLIES_TO` vs `PARTNERS_WITH`) stay separate.
     - Re-running the same chunk merges cleanly with zero duplicates.
   - **`:DecisionTrace` Nodes:** Saves every `AliasMergeDecision` (`tier1_lexical` / `tier2_llm`) with a deterministic UUIDv5 `trace_id`.
3. **Static Cypher Type Safety (`LiteralString`):** `_run_write()` and `_run_read()` require `LiteralString`, and only the 3 allowlist-validated dynamic queries use `cast(LiteralString, cypher)`.

#### Code for Step 4
* **File:** `backend/storage/neo4j/store.py` — `upsert_corpus()` (relation batching)

```python
# Belongs to: Step 4 — Idempotent Temporal Edge Upsert with edge_key (neo4j/store.py)
        for rtype, rows in rels_by_type.items():
            cypher = (
                "UNWIND $rows AS row "
                "MATCH (src:Entity {entity_id: row.source_entity_id}) "
                "MATCH (tgt:Entity {entity_id: row.target_entity_id}) "
                f"MERGE (src)-[r:{rtype} {{edge_key: row.edge_key}}]->(tgt) "
                "SET r.epistemic_status = row.epistemic_status, "
                "r.detail = row.detail, "
                "r.properties_json = row.properties_json, "
                "r.valid_from = row.valid_from, "
                "r.valid_to = row.valid_to, "
                "r.provenance_quote = row.provenance_quote, "
                "r.chunk_id = row.chunk_id, "
                "r.chunk_key = row.chunk_key, "
                "r.confidence = row.confidence"
            )
            for batch in _chunk_rows(rows, self.config.batch_size):
                self._run_write(cast(LiteralString, cypher), {"rows": batch})
                report.relations_upserted += len(batch)
```

---

### Step 5: AuraDB-Friendly Community Detection (`storage/neo4j/communities.py`)

Neo4j AuraDB Free does not include the GDS plugin. So `communities.py` detects communities in Python first:

1. **`build_networkx_graph()`** creates an undirected weighted `nx.Graph` (skipping `HYPOTHETICAL` risk edges by default, and summing `confidence` weights if two entities share multiple relation types).
2. **`detect_and_summarize_communities()`** runs `nx.community.louvain_communities(graph, weight="weight", seed=42)`.
3. Summarizes each cluster using `OpenAICommunitySummarizer` (or `_fallback_summary()` at `\$0` cost), then `store.upsert_communities()` saves `:Community` nodes and `(:Entity)-[:IN_COMMUNITY]->(:Community)` links.

#### Code for Step 5
* **File:** `backend/storage/neo4j/communities.py` — `build_networkx_graph()` & `detect_and_summarize_communities()`

```python
# Belongs to: Step 5 — Weighted Graph & Louvain Community Clustering (neo4j/communities.py)
def build_networkx_graph(
    corpus: ResolvedGraphCorpus,
    include_hypothetical: bool = False,
) -> nx.Graph:
    """Build an undirected weighted NetworkX graph from resolved entities and relations."""
    graph = nx.Graph()
    for ent in corpus.entities:
        graph.add_node(
            ent.entity_id,
            canonical_name=ent.canonical_name,
            entity_type=ent.entity_type.value,
        )

    for rel in corpus.relations:
        if not include_hypothetical and rel.epistemic_status == EpistemicStatus.HYPOTHETICAL:
            continue
        weight = max(0.1, float(rel.confidence))
        if graph.has_edge(rel.source_entity_id, rel.target_entity_id):
            graph[rel.source_entity_id][rel.target_entity_id]["weight"] += weight
        else:
            graph.add_edge(rel.source_entity_id, rel.target_entity_id, weight=weight)
    return graph
```

---

### Step 6: 4 Safe Parameterized Graph Tools (`storage/neo4j/store.py`)

Instead of brittle cold-start Text2Cypher, the LangGraph agent only calls 4 safe methods:
1. **`find_entity_seeds(query, entity_type, limit)`** — case-insensitive match on `canonical_name` and `aliases`.
2. **`get_1hop_neighbors(entity_id, relation_type, valid_at, include_hypothetical, limit)`** — inspects direct links with date (`valid_from`/`valid_to`) and `epistemic_status` filtering.
3. **`find_shortest_path(source_entity_id, target_entity_id, max_hops)`** — clamps `max_hops` strictly to `1..5` (`max_allowed_hops`) before running `shortestPath`.
4. **`get_community_summary(community_id, entity_id, limit)`** — fetches pre-computed `:Community` summaries for big-picture questions.

#### Code for Step 6
* **File:** `backend/storage/neo4j/store.py` — `find_shortest_path()`

```python
# Belongs to: Step 6 — Bounded Multi-Hop Shortest Path Tool (neo4j/store.py)
    def find_shortest_path(
        self,
        source_entity_id: str,
        target_entity_id: str,
        max_hops: int = 4,
    ) -> GraphPathResult | None:
        """Find a bounded shortest path between two canonical Neo4j entities."""
        if source_entity_id == target_entity_id:
            raise ValueError("source_entity_id and target_entity_id must be distinct.")

        bounded_hops = max(1, min(int(max_hops), self.config.max_allowed_hops))
        cypher = (
            "MATCH (a:Entity {entity_id: $src_id}), (b:Entity {entity_id: $tgt_id}) "
            f"MATCH p = shortestPath((a)-[*1..{bounded_hops}]-(b)) "
            "RETURN [n IN nodes(p) | n.entity_id] AS node_ids, "
            "       [n IN nodes(p) | n.canonical_name] AS node_names, "
            "       [r IN relationships(p) | type(r)] AS relation_types, "
            "       [r IN relationships(p) | coalesce(r.provenance_quote, '')] AS provenance_quotes, "
            "       [r IN relationships(p) | coalesce(r.chunk_id, '')] AS chunk_ids "
            "LIMIT 1"
        )
        records = self._run_read(
            cast(LiteralString, cypher),
            {"src_id": source_entity_id, "tgt_id": target_entity_id},
        )
        return GraphPathResult(**records[0]) if records else None
```

---

## 4. Core Pydantic Schemas (`qdrant/schemas.py` & `neo4j/schemas.py`)

```text
Qdrant Schemas (storage/qdrant/schemas.py)
 ├── SearchMode        → "hybrid" | "semantic" | "bm25"
 ├── QdrantStoreConfig → collection_name, local_path, use_local, create_payload_indexes, batch_size
 ├── QdrantUpsertReport→ total_chunks, embedded_and_upserted, payload_only_updated, skipped_unchanged
 └── RetrievedChunk    → chunk_id, score, chunk_key, ticker, form_type, canonical_section, chunk_type, text, neo4j_node_ids, payload

Neo4j Schemas (storage/neo4j/schemas.py)
 ├── Neo4jStoreConfig  → database, batch_size, max_allowed_hops (5)
 ├── Neo4jUpsertReport → entities_upserted, relations_upserted, decision_traces_upserted, communities_upserted
 ├── CommunitySummary  → community_id, title, summary, member_entity_ids, member_names, size
 ├── EntitySeed        → entity_id, canonical_name, entity_type, aliases, description
 ├── GraphNeighbor     → direction, relation_type, neighbor_id, neighbor_name, valid_from, valid_to, provenance_quote, chunk_id, confidence, properties
 └── GraphPathResult   → node_ids, node_names, relation_types, provenance_quotes, chunk_ids
```

#### Code for Section 4A (`storage/qdrant/schemas.py`)
* **File:** `backend/storage/qdrant/schemas.py` (lines 1–60)

```python
# Belongs to: Section 4 — Qdrant Storage Schemas (qdrant/schemas.py)
class SearchMode(StrEnum):
    """Retrieval strategy selectable by the LangGraph agent."""

    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    BM25 = "bm25"


@dataclass(frozen=True, slots=True)
class QdrantStoreConfig:
    """Configuration for local or remote Qdrant chunk storage."""

    collection_name: str = settings.QDRANT_COLLECTION
    local_path: str = settings.QDRANT_PATH
    use_local: bool = settings.QDRANT_USE_LOCAL
    create_payload_indexes: bool | None = None
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    batch_size: int = 64


class QdrantUpsertReport(BaseModel):
    """Audit counts for incremental Qdrant chunk indexing."""

    model_config = ConfigDict(extra="forbid")

    total_chunks: int = 0
    embedded_and_upserted: int = 0
    payload_only_updated: int = 0
    skipped_unchanged: int = 0


class RetrievedChunk(BaseModel):
    """Search hit returned from Qdrant retrieval."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    chunk_key: str
    ticker: str
    form_type: str
    canonical_section: str
    chunk_type: str
    text: str
    neo4j_node_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
```

#### Code for Section 4B (`storage/neo4j/schemas.py`)
* **File:** `backend/storage/neo4j/schemas.py` (lines 1–82)

```python
# Belongs to: Section 4 — Neo4j Storage & Query Tool Schemas (neo4j/schemas.py)
@dataclass(frozen=True, slots=True)
class Neo4jStoreConfig:
    """Configuration for Neo4j AuraDB graph writes and bounded agent queries."""

    database: str = "neo4j"
    batch_size: int = 200
    max_allowed_hops: int = 5


class Neo4jUpsertReport(BaseModel):
    """Audit counts for idempotent Neo4j corpus ingestion."""

    model_config = ConfigDict(extra="forbid")

    entities_upserted: int = 0
    relations_upserted: int = 0
    decision_traces_upserted: int = 0
    communities_upserted: int = 0


class CommunitySummary(BaseModel):
    """Pre-computed graph community node and summary for global queries."""

    model_config = ConfigDict(extra="forbid")

    community_id: str
    title: str
    summary: str
    member_entity_ids: list[str] = Field(default_factory=list)
    member_names: list[str] = Field(default_factory=list)
    size: int = Field(ge=0)


class EntitySeed(BaseModel):
    """Canonical entity candidate returned by find_entity_seeds()."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class GraphNeighbor(BaseModel):
    """1-hop relationship with temporal bounds and verbatim provenance."""

    model_config = ConfigDict(extra="forbid")

    direction: str
    relation_type: str
    neighbor_id: str
    neighbor_name: str
    neighbor_type: str
    epistemic_status: str
    valid_from: str | None = None
    valid_to: str | None = None
    provenance_quote: str = ""
    chunk_id: str = ""
    confidence: float = 0.0
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphPathResult(BaseModel):
    """Bounded shortest path between two Neo4j entities."""

    model_config = ConfigDict(extra="forbid")

    node_ids: list[str] = Field(default_factory=list)
    node_names: list[str] = Field(default_factory=list)
    relation_types: list[str] = Field(default_factory=list)
    provenance_quotes: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
```

---

## 5. System Design Rule to Remember

> **Rule #6:** Make every database write **idempotent and cost-aware** (`content_hash` in Qdrant + `edge_key` in Neo4j), compute communities in Python (`networkx`) if your managed DB lacks plugins, and replace risky raw AI queries with **allowlist-validated, bounded parameterized tools**.

---

**Next Note:** `07_end_to_end_data_example.md` — Real examples showing what your actual data looks like at every single step of the pipeline!
