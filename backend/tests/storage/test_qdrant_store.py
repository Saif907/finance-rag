from datetime import date
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from ingestion.schemas import (
    CanonicalSection,
    ChunkType,
    DocumentChunk,
    DocumentRole,
    FilingMetadata,
    FormType,
    ParsedFiling,
    build_chunk_id,
    build_chunk_key,
    build_content_hash,
)
from storage.qdrant import (
    QdrantChunkStore,
    QdrantStoreConfig,
    SearchMode,
    load_processed_filings,
)


class FakeDenseEmbedder:
    """Deterministic 4D embedder reflecting domain keywords for offline tests."""

    dimension = 4

    def __init__(self) -> None:
        self.doc_calls = 0
        self.query_calls = 0

    @staticmethod
    def _vec(text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if ("tsmc" in low or "cowos" in low or "foundry" in low) else 0.1,
            1.0 if ("nvidia" in low or "blackwell" in low or "gpu" in low) else 0.1,
            1.0 if ("microsoft" in low or "azure" in low or "cloud" in low) else 0.1,
            1.0 if ("revenue" in low or "billion" in low) else 0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        return self._vec(query)


class FakeSparseEmbedder:
    """Deterministic bag-of-words sparse embedder for offline BM25 tests."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        self.calls += 1
        vectors: list[models.SparseVector] = []
        for text in texts:
            counts: dict[int, float] = {}
            for raw in text.lower().split():
                tok = raw.strip(".,()[]:;\"'")
                if not tok:
                    continue
                idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(tok)) % 10_000
                counts[idx] = counts.get(idx, 0.0) + 1.0
            sorted_items = sorted(counts.items())
            vectors.append(
                models.SparseVector(
                    indices=[k for k, _ in sorted_items],
                    values=[v for _, v in sorted_items],
                )
            )
        return vectors


def _make_chunk(
    idx: int,
    ticker: str,
    text: str,
    period: date = date(2025, 1, 26),
    section: CanonicalSection = CanonicalSection.BUSINESS_OVERVIEW,
    form_type: FormType = FormType.FORM_10K,
) -> DocumentChunk:
    doc_key = f"{ticker.lower()}_{period.year}"
    ckey = build_chunk_key(doc_key, DocumentRole.PRIMARY, section, idx)
    return DocumentChunk(
        chunk_id=build_chunk_id(ckey),
        chunk_key=ckey,
        document_key=doc_key,
        accession_number="0001045810-25-000023",
        ticker=ticker,
        cik="0001045810",
        company_name=f"{ticker} Corp",
        form_type=form_type,
        filing_date=period,
        period_of_report=period,
        document_role=DocumentRole.PRIMARY,
        source_file=f"data/{ticker}/filing.htm",
        canonical_section=section,
        raw_section_title=section.value,
        items=["2.02"] if form_type == FormType.FORM_8K else [],
        chunk_type=ChunkType.NARRATIVE,
        chunk_index=idx,
        text=text,
        embedding_text=f"[{ticker} | {period.isoformat()}] {text}",
        token_count=20,
        content_hash=build_content_hash(text),
    )


def _make_store() -> tuple[QdrantChunkStore, FakeDenseEmbedder, FakeSparseEmbedder]:
    client = QdrantClient(":memory:")
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    cfg = QdrantStoreConfig(collection_name="test_sec_chunks", use_local=True, batch_size=2)
    return QdrantChunkStore(client, dense, sparse, config=cfg), dense, sparse


def test_upsert_chunks_incremental_skip_payload_patch_and_reembed() -> None:
    store, dense, _sparse = _make_store()
    c1 = _make_chunk(0, "NVDA", "TSMC manufactures NVIDIA CoWoS GPUs.")
    c2 = _make_chunk(1, "MSFT", "Microsoft Azure expands cloud AI capacity.")

    # 1. First insert embeds both chunks
    r1 = store.upsert_chunks([c1, c2], chunk_entity_ids={c1.chunk_id: ["node-tsmc"]})
    assert r1.embedded_and_upserted == 2
    assert r1.skipped_unchanged == 0
    assert dense.doc_calls == 1

    # 2. Repeat identical run skips all embedding work
    r2 = store.upsert_chunks([c1, c2], chunk_entity_ids={c1.chunk_id: ["node-tsmc"]})
    assert r2.skipped_unchanged == 2
    assert r2.embedded_and_upserted == 0
    assert dense.doc_calls == 1

    # 3. Updating ONLY neo4j_node_ids patches payload without calling dense embedder
    r3 = store.upsert_chunks(
        [c1, c2],
        chunk_entity_ids={c1.chunk_id: ["node-tsmc", "node-nvda"]},
    )
    assert r3.payload_only_updated == 1
    assert r3.skipped_unchanged == 1
    assert r3.embedded_and_upserted == 0
    assert dense.doc_calls == 1

    # 4. Changing chunk text / content_hash triggers re-embedding for only that chunk
    c2_edited = _make_chunk(1, "MSFT", "Microsoft Azure deployed Blackwell clusters.")
    r4 = store.upsert_chunks(
        [c1, c2_edited],
        chunk_entity_ids={c1.chunk_id: ["node-tsmc", "node-nvda"]},
    )
    assert r4.embedded_and_upserted == 1
    assert r4.skipped_unchanged == 1
    assert dense.doc_calls == 2


def test_search_modes_and_payload_filters() -> None:
    store, dense, sparse = _make_store()
    c_nvda = _make_chunk(
        0,
        "NVDA",
        "TSMC CoWoS packaging capacity supports NVIDIA Blackwell GPUs.",
        period=date(2025, 1, 26),
        section=CanonicalSection.RISK_FACTORS,
    )
    c_msft = _make_chunk(
        1,
        "MSFT",
        "Microsoft Azure revenue grew from cloud AI demand.",
        period=date(2024, 6, 30),
        section=CanonicalSection.MDA_OPERATING_REVIEW,
    )
    store.upsert_chunks(
        [c_nvda, c_msft],
        chunk_entity_ids={c_nvda.chunk_id: ["ent-tsmc", "ent-nvda"]},
    )

    # BM25-only: zero dense query calls
    bm25_hits = store.search("CoWoS Blackwell", mode=SearchMode.BM25, limit=2)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0].chunk_id == c_nvda.chunk_id
    assert dense.query_calls == 0

    # Semantic-only: calls dense embedder, not sparse embedder for query
    sparse_calls_before = sparse.calls
    sem_hits = store.search("cloud azure", mode=SearchMode.SEMANTIC, limit=2)
    assert sem_hits[0].chunk_id == c_msft.chunk_id
    assert dense.query_calls == 1
    assert sparse.calls == sparse_calls_before

    # Hybrid + date range + neo4j_node_id filter
    hyb_hits = store.hybrid_search(
        "NVIDIA GPUs",
        neo4j_node_id="ent-tsmc",
        period_from="2025-01-01",
        period_to="2025-12-31",
    )
    assert len(hyb_hits) == 1
    assert hyb_hits[0].chunk_id == c_nvda.chunk_id
    assert hyb_hits[0].neo4j_node_ids == ["ent-nvda", "ent-tsmc"]

    with pytest.raises(ValueError):
        store.search("   ")


def test_load_processed_filings_reads_json_and_validates_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        load_processed_filings(missing)

    meta = FilingMetadata(
        ticker="NVDA",
        cik="1045810",
        company_name="NVIDIA Corporation",
        form_type=FormType.FORM_10K,
        document_key="nvda_10k_2025",
        source_file="data/NVDA/nvda.htm",
        sha256="a" * 64,
    )
    c = _make_chunk(0, "NVDA", "NVIDIA designs GPUs.")
    pf = ParsedFiling.from_chunks(meta, [c])

    out_dir = tmp_path / "processed" / "NVDA"
    out_dir.mkdir(parents=True)
    (out_dir / "nvda_10k_2025__primary.json").write_text(
        pf.model_dump_json(), encoding="utf-8"
    )

    loaded = load_processed_filings(tmp_path / "processed")
    assert len(loaded) == 1
    assert loaded[0].chunks[0].chunk_id == c.chunk_id
