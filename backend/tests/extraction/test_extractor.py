from datetime import date
from pathlib import Path

import pytest

from extraction.extractor import (
    ExtractorConfig,
    _LLMEntityItem,
    _LLMExtractionPayload,
    _LLMRelationItem,
    build_extraction_prompts,
    extract_chunks_async,
    sample_stratified_chunks,
    select_high_signal_chunks,
)
from extraction.schemas import (
    CoreRelationType,
    EntityType,
    ExtractionMode,
)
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


def _make_chunk(
    idx: int,
    ticker: str = "NVDA",
    section: CanonicalSection = CanonicalSection.BUSINESS_OVERVIEW,
    text: str = "TSMC manufactures NVIDIA GPUs on advanced process nodes.",
) -> DocumentChunk:
    doc_key = f"{ticker.lower()}_10k_2025"
    ckey = build_chunk_key(doc_key, DocumentRole.PRIMARY, section, idx)
    return DocumentChunk(
        chunk_id=build_chunk_id(ckey),
        chunk_key=ckey,
        document_key=doc_key,
        ticker=ticker,
        company_name=f"{ticker} Inc.",
        form_type=FormType.FORM_10K,
        period_of_report=date(2025, 1, 26),
        document_role=DocumentRole.PRIMARY,
        source_file=f"data/{ticker}/filing.htm",
        canonical_section=section,
        raw_section_title=section.value,
        chunk_type=ChunkType.NARRATIVE,
        chunk_index=idx,
        text=text,
        embedding_text=f"[{ticker}] {text}",
        token_count=15,
    )


class FakeExtractionBackend:
    def __init__(self, fail_once: bool = False) -> None:
        self.model_name = "fake-llm"
        self.calls = 0
        self.fail_once = fail_once

    async def extract(self, system_prompt: str, user_prompt: str) -> _LLMExtractionPayload:
        self.calls += 1
        if self.fail_once and self.calls == 1:
            raise RuntimeError("transient rate limit")
        return _LLMExtractionPayload(
            entities=[_LLMEntityItem(name="TSMC", entity_type=EntityType.COMPANY)],
            relations=[
                _LLMRelationItem(
                    source_name="TSMC",
                    source_type=EntityType.COMPANY,
                    target_name="NVIDIA",
                    target_type=EntityType.COMPANY,
                    relation_type="LICENSES_IP_FROM",
                    provenance_quote="TSMC manufactures NVIDIA GPUs",
                )
            ],
        )


def test_select_high_signal_and_disjoint_stratified_sampling() -> None:
    meta = FilingMetadata(
        ticker="NVDA",
        company_name="NVIDIA Corporation",
        form_type=FormType.FORM_10K,
        document_key="nvda_10k_2025",
        source_file="data/NVDA/filing.htm",
        sha256="c" * 64,
    )
    keep1 = _make_chunk(0, section=CanonicalSection.BUSINESS_OVERVIEW)
    keep2 = _make_chunk(1, section=CanonicalSection.RISK_FACTORS)
    skip = _make_chunk(2, section=CanonicalSection.COVER_AND_TOC)
    filing = ParsedFiling.from_chunks(meta, [keep1, keep2, skip])

    high_signal = select_high_signal_chunks([filing])
    assert [c.chunk_id for c in high_signal] == [keep1.chunk_id, keep2.chunk_id]

    discovery = sample_stratified_chunks(high_signal, fraction=0.5, min_chunks=1, max_chunks=1)
    holdout = sample_stratified_chunks(
        high_signal,
        fraction=0.5,
        min_chunks=1,
        max_chunks=1,
        exclude_chunk_ids={c.chunk_id for c in discovery},
    )
    assert len(discovery) == 1
    assert len(holdout) == 1
    assert discovery[0].chunk_id != holdout[0].chunk_id


def test_prompts_reflect_mode() -> None:
    chunk = _make_chunk(0)
    sys_open, _ = build_extraction_prompts(
        chunk, ExtractorConfig(mode=ExtractionMode.OPEN_DISCOVERY)
    )
    assert "invent a concise UPPER_SNAKE_CASE" in sys_open

    sys_holdout, _ = build_extraction_prompts(
        chunk, ExtractorConfig(mode=ExtractionMode.HOLDOUT_VALIDATION)
    )
    assert "OTHER" in sys_holdout

    sys_locked, _ = build_extraction_prompts(
        chunk, ExtractorConfig(mode=ExtractionMode.LOCKED)
    )
    assert "Do NOT invent any relation_type" in sys_locked


@pytest.mark.asyncio
async def test_extract_chunks_async_retries_caches_and_handles_promoted_labels(
    tmp_path: Path,
) -> None:
    chunk = _make_chunk(0)
    cfg = ExtractorConfig(
        mode=ExtractionMode.LOCKED,
        locked_relations=frozenset({CoreRelationType.SUPPLIES_TO.value, "LICENSES_IP_FROM"}),
        cache_dir=tmp_path,
        max_retries=1,
    )
    backend = FakeExtractionBackend(fail_once=True)

    results, failed = await extract_chunks_async([chunk], backend, config=cfg)
    assert failed == []
    assert len(results) == 1
    assert backend.calls == 2  # 1 transient failure + 1 retry
    assert results[0].relations[0].relation_type == "LICENSES_IP_FROM"
    assert results[0].relations[0].is_discovered is True

    # Second run must hit disk cache with zero additional LLM calls
    results_cached, failed_cached = await extract_chunks_async([chunk], backend, config=cfg)
    assert failed_cached == []
    assert len(results_cached) == 1
    assert backend.calls == 2


@pytest.mark.asyncio
async def test_extract_chunks_async_invalidates_cache_when_content_hash_changes(
    tmp_path: Path,
) -> None:
    text_v1 = "TSMC manufactures NVIDIA GPUs on advanced process nodes."
    text_v2 = "TSMC manufactures NVIDIA GPUs on CoWoS and 3nm nodes."
    chunk_v1 = _make_chunk(0, text=text_v1).model_copy(
        update={"content_hash": build_content_hash(text_v1)}
    )
    chunk_v2 = _make_chunk(0, text=text_v2).model_copy(
        update={"content_hash": build_content_hash(text_v2)}
    )
    assert chunk_v1.chunk_id == chunk_v2.chunk_id

    cfg = ExtractorConfig(
        mode=ExtractionMode.LOCKED,
        locked_relations=frozenset({CoreRelationType.SUPPLIES_TO.value, "LICENSES_IP_FROM"}),
        cache_dir=tmp_path,
        max_retries=0,
    )
    backend = FakeExtractionBackend(fail_once=False)

    res1, failed1 = await extract_chunks_async([chunk_v1], backend, config=cfg)
    assert failed1 == [] and backend.calls == 1
    assert res1[0].content_hash == chunk_v1.content_hash

    # Same chunk_id, different text/content_hash -> must bypass stale cache and re-extract
    res2, failed2 = await extract_chunks_async([chunk_v2], backend, config=cfg)
    assert failed2 == [] and backend.calls == 2
    assert res2[0].content_hash == chunk_v2.content_hash


class RateLimitOnceBackend:
    model_name = "fake-rate-limited"

    def __init__(self) -> None:
        self.calls = 0

    async def extract(self, system_prompt: str, user_prompt: str) -> _LLMExtractionPayload:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Error code: 429 rate limit exceeded")
        return _LLMExtractionPayload()


@pytest.mark.asyncio
async def test_extract_chunks_async_handles_429_cooldown_and_retries() -> None:
    chunk = _make_chunk(0)
    cfg = ExtractorConfig(
        mode=ExtractionMode.LOCKED,
        max_retries=1,
        rate_limit_cooldown_seconds=0.01,
        requests_per_minute=6000.0,
    )
    backend = RateLimitOnceBackend()
    results, failed = await extract_chunks_async([chunk], backend, config=cfg)
    assert failed == []
    assert len(results) == 1
    assert backend.calls == 2