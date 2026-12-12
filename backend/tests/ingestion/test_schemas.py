import uuid
from datetime import date

import pytest
from pydantic import ValidationError

from ingestion.schemas import (
    CanonicalSection,
    ChunkType,
    DocumentBlock,
    DocumentChunk,
    DocumentRole,
    FilingMetadata,
    FormType,
    ParsedFiling,
    ParsedTable,
    ScaleUnit,
    build_chunk_id,
    build_chunk_key,
    build_content_hash,
    format_accession_number,
    normalize_cik,
)

_DUMMY_SHA = "a" * 64


def test_form_type_from_raw_handles_case_and_amendments() -> None:
    assert FormType.from_raw("10-k") == (FormType.FORM_10K, False)
    assert FormType.from_raw("Form 20-F/A") == (FormType.FORM_20F, True)
    assert FormType.from_raw("8-K") == (FormType.FORM_8K, False)
    assert FormType.from_raw("6-K/A") == (FormType.FORM_6K, True)

    with pytest.raises(ValueError):
        FormType.from_raw("S-1")


def test_normalize_cik_pads_and_rejects_invalid() -> None:
    assert normalize_cik("1045810") == "0001045810"
    assert normalize_cik(" 0000789019 ") == "0000789019"

    with pytest.raises(ValueError):
        normalize_cik("NVDA")
    with pytest.raises(ValueError):
        normalize_cik("12345678901")


def test_format_accession_number_normalizes_plain_and_hyphenated() -> None:
    assert format_accession_number("000095017024087843") == "0000950170-24-087843"
    assert format_accession_number("0001193125-20-244601") == "0001193125-20-244601"

    with pytest.raises(ValueError):
        format_accession_number("invalid-acc")


def test_build_chunk_key_and_deterministic_uuid5() -> None:
    key = build_chunk_key(
        document_key="0001193125-20-244601",
        document_role=DocumentRole.EXHIBIT_99_1,
        canonical_section=CanonicalSection.EARNINGS_RELEASE,
        chunk_index=3,
    )
    assert key == "0001193125-20-244601::ex-99_1::earnings_release::0003"

    cid_1 = build_chunk_id(key)
    cid_2 = build_chunk_id(key)
    assert cid_1 == cid_2
    assert uuid.UUID(cid_1).version == 5

    other_key = build_chunk_key(
        document_key="0001193125-20-244601",
        document_role=DocumentRole.EXHIBIT_99_1,
        canonical_section=CanonicalSection.EARNINGS_RELEASE,
        chunk_index=4,
    )
    assert build_chunk_id(other_key) != cid_1

    with pytest.raises(ValueError):
        build_chunk_key("doc", DocumentRole.PRIMARY, CanonicalSection.OTHER_EVENT, -1)
    with pytest.raises(ValueError):
        build_chunk_id("   ")


def test_document_chunk_rejects_non_uuid_chunk_id() -> None:
    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="not-a-valid-uuid",
            chunk_key="k::primary::other_event::0000",
            document_key="k",
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            form_type=FormType.FORM_8K,
            document_role=DocumentRole.PRIMARY,
            source_file="data/NVDA/nvda.htm",
            canonical_section=CanonicalSection.OTHER_EVENT,
            raw_section_title="Item 1.01",
            chunk_type=ChunkType.NARRATIVE,
            chunk_index=0,
            text="NVIDIA entered into a Share Purchase Agreement.",
            embedding_text="[NVDA] NVIDIA entered into a Share Purchase Agreement.",
            token_count=9,
        )


def test_document_block_and_chunk_enforce_table_invariants() -> None:
    with pytest.raises(ValidationError):
        DocumentBlock(
            block_index=0,
            block_type=ChunkType.TABLE,
            canonical_section=CanonicalSection.FINANCIAL_STATEMENTS,
            raw_section_title="Item 8",
            text="| A |\n| --- |\n| 1 |",
            table=None,
        )

    chunk_key = build_chunk_key(
        "k", DocumentRole.PRIMARY, CanonicalSection.OTHER_EVENT, 0
    )
    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id=build_chunk_id(chunk_key),
            chunk_key=chunk_key,
            document_key="k",
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            form_type=FormType.FORM_8K,
            document_role=DocumentRole.PRIMARY,
            source_file="data/NVDA/nvda.htm",
            canonical_section=CanonicalSection.OTHER_EVENT,
            raw_section_title="Item 1.01",
            chunk_type=ChunkType.NARRATIVE,
            chunk_index=0,
            text="NVIDIA entered into a Share Purchase Agreement.",
            embedding_text="[NVDA] NVIDIA entered into a Share Purchase Agreement.",
            token_count=9,
            table=ParsedTable(
                table_id="t1",
                headers=["Col"],
                rows=[["1"]],
                markdown="| Col |\n| --- |\n| 1 |",
                row_count=1,
                col_count=1,
            ),
        )


def test_parsed_filing_from_chunks_aggregates_counts() -> None:
    meta = FilingMetadata(
        ticker="NVDA",
        cik="1045810",
        company_name="NVIDIA Corporation",
        form_type=FormType.FORM_8K,
        accession_number="000119312520244601",
        document_key="0001193125-20-244601",
        source_file="data/NVDA/NVDA_20200913_8K_101_cover_204601.htm",
        period_of_report=date(2020, 9, 13),
        items=["1.01"],
        sha256=_DUMMY_SHA,
    )
    key_0 = build_chunk_key(
        meta.document_key,
        DocumentRole.PRIMARY,
        CanonicalSection.MA_TRANSACTION,
        0,
    )
    narrative = DocumentChunk(
        chunk_id=build_chunk_id(key_0),
        chunk_key=key_0,
        document_key=meta.document_key,
        accession_number=meta.accession_number,
        ticker="NVDA",
        cik=meta.cik,
        company_name=meta.company_name,
        form_type=meta.form_type,
        period_of_report=meta.period_of_report,
        document_role=DocumentRole.PRIMARY,
        source_file=meta.source_file,
        canonical_section=CanonicalSection.MA_TRANSACTION,
        raw_section_title="Item 1.01 Entry into a Material Definitive Agreement",
        items=["1.01"],
        chunk_type=ChunkType.NARRATIVE,
        chunk_index=0,
        text="NVIDIA will acquire Arm Limited in a transaction valued at $40 billion.",
        embedding_text="[NVDA | 8-K | MA_TRANSACTION] NVIDIA will acquire Arm Limited.",
        token_count=14,
    )
    table = ParsedTable(
        table_id="tbl-0001",
        caption="Consideration Breakdown",
        scale_unit=ScaleUnit.BILLIONS,
        currency="USD",
        headers=["Component", "Amount"],
        rows=[["Cash at Closing", "$10"]],
        markdown="| Component | Amount |\n| --- | --- |\n| Cash at Closing | $10 |",
        row_count=1,
        col_count=2,
    )
    key_1 = build_chunk_key(
        meta.document_key,
        DocumentRole.PRIMARY,
        CanonicalSection.MA_TRANSACTION,
        1,
    )
    table_chunk = DocumentChunk(
        chunk_id=build_chunk_id(key_1),
        chunk_key=key_1,
        document_key=meta.document_key,
        accession_number=meta.accession_number,
        ticker="NVDA",
        cik=meta.cik,
        company_name=meta.company_name,
        form_type=meta.form_type,
        period_of_report=meta.period_of_report,
        document_role=DocumentRole.PRIMARY,
        source_file=meta.source_file,
        canonical_section=CanonicalSection.MA_TRANSACTION,
        raw_section_title="Item 1.01 Entry into a Material Definitive Agreement",
        items=["1.01"],
        chunk_type=ChunkType.TABLE,
        chunk_index=1,
        text=table.markdown,
        embedding_text="[NVDA | 8-K | MA_TRANSACTION] Consideration Breakdown\n" + table.markdown,
        token_count=22,
        table=table,
    )

    parsed = ParsedFiling.from_chunks(metadata=meta, chunks=[narrative, table_chunk])
    assert parsed.total_tokens == 36
    assert parsed.narrative_chunk_count == 1
    assert parsed.table_chunk_count == 1


def test_build_content_hash_is_deterministic_and_sensitive_to_edits() -> None:
    h1 = build_content_hash("TSMC supplies advanced wafers to NVIDIA.")
    h2 = build_content_hash("TSMC supplies advanced wafers to NVIDIA.")
    h3 = build_content_hash("TSMC supplies advanced packaging to NVIDIA.")
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3

    with pytest.raises(ValueError):
        build_content_hash("")