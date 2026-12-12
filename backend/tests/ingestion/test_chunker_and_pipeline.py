from datetime import date
from pathlib import Path

from ingestion.chunking import ChunkingConfig, chunk_document_blocks
from ingestion.pipeline import ingest_local_directory
from ingestion.schemas import (
    CanonicalSection,
    ChunkType,
    DocumentBlock,
    FilingMetadata,
    FormType,
    ParsedFiling,
    ParsedTable,
    ScaleUnit,
)

_DUMMY_SHA = "b" * 64


def _sample_metadata() -> FilingMetadata:
    return FilingMetadata(
        ticker="NVDA",
        cik="1045810",
        company_name="NVIDIA Corporation",
        form_type=FormType.FORM_10K,
        accession_number="0001045810-25-000012",
        document_key="0001045810-25-000012",
        source_file="data/NVDA/nvda_10k.htm",
        period_of_report=date(2025, 1, 26),
        sha256=_DUMMY_SHA,
    )


def test_chunker_never_crosses_sections_and_applies_sentence_overlap() -> None:
    meta = _sample_metadata()
    s1 = "First sentence describes GPU architecture in detail. "
    s2 = "Second sentence explains TSMC CoWoS packaging capacity constraints."
    blocks = [
        DocumentBlock(
            block_index=0,
            block_type=ChunkType.NARRATIVE,
            canonical_section=CanonicalSection.BUSINESS_OVERVIEW,
            raw_section_title="Item 1. Business",
            text=s1 * 8 + s2,
        ),
        DocumentBlock(
            block_index=1,
            block_type=ChunkType.NARRATIVE,
            canonical_section=CanonicalSection.BUSINESS_OVERVIEW,
            raw_section_title="Item 1. Business",
            text="Third paragraph covers data center networking.",
        ),
        DocumentBlock(
            block_index=2,
            block_type=ChunkType.NARRATIVE,
            canonical_section=CanonicalSection.RISK_FACTORS,
            raw_section_title="Item 1A. Risk Factors",
            text="Supply chain concentration poses material operational risk.",
        ),
    ]

    cfg = ChunkingConfig(target_tokens=110, overlap_tokens=30)
    chunks = chunk_document_blocks(blocks, meta, config=cfg)

    assert len(chunks) >= 3
    assert chunks[-1].canonical_section == CanonicalSection.RISK_FACTORS
    assert all(
        c.canonical_section == CanonicalSection.BUSINESS_OVERVIEW for c in chunks[:-1]
    )
    assert (
        "[NVDA | NVIDIA Corporation | 10-K | Period: 2025-01-26 | Item 1A. Risk Factors"
        in chunks[-1].embedding_text
    )
    assert not chunks[-1].text.startswith("[NVDA")


def test_chunker_splits_large_table_by_token_and_row_limits_with_headers() -> None:
    meta = _sample_metadata()
    rows = [[f"Segment {i}", f"${100 + i}", f"${90 + i}"] for i in range(12)]
    tbl = ParsedTable(
        table_id="tbl-0001",
        caption="Segment Revenue",
        scale_unit=ScaleUnit.MILLIONS,
        currency="USD",
        headers=["Segment", "FY2025", "FY2024"],
        rows=rows,
        markdown="| Segment | FY2025 | FY2024 |\n| --- | --- | --- |\n| Segment 0 | $100 | $90 |",
        row_count=len(rows),
        col_count=3,
    )
    blk = DocumentBlock(
        block_index=0,
        block_type=ChunkType.TABLE,
        canonical_section=CanonicalSection.MDA_OPERATING_REVIEW,
        raw_section_title="Item 7. MD&A",
        text=tbl.markdown,
        table=tbl,
    )

    cfg = ChunkingConfig(max_table_rows=5, max_table_tokens=900)
    chunks = chunk_document_blocks([blk], meta, config=cfg)

    assert len(chunks) == 3
    assert sum(c.table.row_count for c in chunks if c.table) == 12
    for chunk in chunks:
        assert chunk.table is not None
        assert chunk.table.headers == ["Segment", "FY2025", "FY2024"]
        assert "Scale: millions | Currency: USD" in chunk.embedding_text


def test_ingest_local_directory_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "processed"
    nvda_dir = data_dir / "NVDA"
    nvda_dir.mkdir(parents=True)

    html = """
    <!-- saved from url=(0080)https://www.sec.gov/Archives/edgar/data/1045810/000104581025000012/nvda.htm -->
    <html>
      <body>
        <div style="display:none"><ix:header><ix:hidden>
          <ix:nonnumeric name="dei:DocumentType">8-K</ix:nonnumeric>
          <ix:nonnumeric name="dei:EntityRegistrantName">NVIDIA CORPORATION</ix:nonnumeric>
        </ix:hidden></ix:header></div>
        <table><tr><td>Item 2.02</td><td>Results of Operations and Financial Condition.</td></tr></table>
        <p>Quarterly revenue reached $39,331 million driven by Blackwell demand.</p>
      </body>
    </html>
    """
    (nvda_dir / "nvda_8k.htm").write_text(html, encoding="utf-8")

    results = ingest_local_directory(data_dir=data_dir, output_dir=out_dir)
    assert len(results) == 1
    assert isinstance(results[0], ParsedFiling)
    assert results[0].metadata.ticker == "NVDA"
    assert results[0].metadata.items == ["2.02"]
    assert results[0].narrative_chunk_count == 1

    saved_json = out_dir / "NVDA" / "0001045810-25-000012__primary.json"
    assert saved_json.is_file()


def test_chunker_sets_content_hash_same_across_filings_with_distinct_chunk_ids() -> None:
    shared_text = "Export controls could restrict advanced GPU shipments."
    blk = DocumentBlock(
        block_index=0,
        block_type=ChunkType.NARRATIVE,
        canonical_section=CanonicalSection.RISK_FACTORS,
        raw_section_title="Item 1A. Risk Factors",
        text=shared_text,
    )
    meta_2024 = _sample_metadata().model_copy(
        update={"document_key": "0001045810-24-000029", "period_of_report": date(2024, 1, 28)}
    )
    meta_2025 = _sample_metadata()

    c_2024 = chunk_document_blocks([blk], meta_2024)[0]
    c_2025 = chunk_document_blocks([blk], meta_2025)[0]

    assert c_2024.content_hash is not None and len(c_2024.content_hash) == 64
    assert c_2024.content_hash == c_2025.content_hash
    assert c_2024.chunk_id != c_2025.chunk_id
