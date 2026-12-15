import asyncio
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from extraction.schemas import (
    MAX_RELATIONS_PER_CHUNK,
    ChunkExtractionResult,
    CoreRelationType,
    EntityType,
    EpistemicStatus,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionMode,
)
from ingestion.schemas import CanonicalSection, ChunkType, DocumentChunk, ParsedFiling

logger = logging.getLogger(__name__)

_CORE_LABELS = frozenset(member.value for member in CoreRelationType)


HIGH_SIGNAL_SECTIONS: frozenset[CanonicalSection] = frozenset(
    {
        CanonicalSection.BUSINESS_OVERVIEW,
        CanonicalSection.RISK_FACTORS,
        CanonicalSection.PROPERTIES_AND_FABS,
        CanonicalSection.MDA_OPERATING_REVIEW,
        CanonicalSection.EARNINGS_RELEASE,
        CanonicalSection.EXECUTIVE_CHANGE,
        CanonicalSection.MA_TRANSACTION,
        CanonicalSection.MONTHLY_REVENUE,
        CanonicalSection.LEGAL_PROCEEDINGS,
    }
)

class _LLMEntityItem(BaseModel):
    """Flat, Gemini/OpenRouter-friendly entity schema for structured output."""

    model_config = ConfigDict(extra="forbid")

    name: str
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class _LLMRelationItem(BaseModel):
    """Flat, constraint-free relation schema for structured LLM output."""

    model_config = ConfigDict(extra="forbid")

    source_name: str
    source_type: EntityType
    target_name: str
    target_type: EntityType
    relation_type: str
    epistemic_status: EpistemicStatus = EpistemicStatus.ASSERTED
    detail: str = ""
    attributes: list[str] = Field(
        default_factory=list,
        description="Optional short 'key=value' tags, e.g. ['role=CEO', 'value=$40B'].",
    )
    valid_from: str = ""
    valid_to: str = ""
    provenance_quote: str
    confidence: float = 0.9


class _LLMExtractionPayload(BaseModel):
    """Lean extraction payload returned by structured LLM output."""

    model_config = ConfigDict(extra="forbid")

    entities: list[_LLMEntityItem] = Field(default_factory=list)
    relations: list[_LLMRelationItem] = Field(default_factory=list)


class ExtractionBackend(Protocol):
    """Protocol for pluggable async LLM structured extraction backends."""

    model_name: str

    async def extract(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> _LLMExtractionPayload:
        """Extract entities and relations for a single chunk prompt."""
        ...


class OpenAICompatibleBackend:
    """Async structured-output extractor backed by OpenRouter, Gemini, or Groq."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = "auto",
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        resolved_key, resolved_base, resolved_model = self._resolve_provider(
            provider=provider,
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
        )
        self.model_name = str(resolved_model)
        llm = ChatOpenAI(
            model=self.model_name,
            api_key=resolved_key,
            base_url=resolved_base,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,
        )
        self._structured_llm = llm.with_structured_output(_LLMExtractionPayload)

    @staticmethod
    def _resolve_provider(
        provider: str,
        model_name: str | None,
        api_key: str | None,
        base_url: str | None,
    ) -> tuple[str, str, str]:
        choice = provider.strip().lower()
        gemini_key = settings.GEMINI_PAID_API_KEY or settings.GEMINI_FREE_API_KEY
        provider_table = {
            "gemini": (
                gemini_key,
                settings.GEMINI_BASE_URL,
                settings.GEMINI_MODEL,
            ),
            "openrouter": (
                settings.OPENROUTER_API_KEY,
                settings.OPENROUTER_BASE_URL,
                settings.OPENROUTER_PAID_MODEL or "openai/gpt-4o-mini",
            ),
            "groq": (
                settings.GROQ_API_KEY,
                settings.GROQ_BASE_URL,
                settings.GROQ_MODEL,
            ),
        }
        if choice != "auto":
            if choice not in provider_table:
                raise ValueError(f"Unsupported extraction provider: '{provider}'.")
            p_key, p_base, p_model = provider_table[choice]
            final_key = api_key or p_key
            if not final_key:
                raise ValueError(f"No API key configured for provider '{choice}'.")
            return final_key, base_url or p_base, model_name or p_model

        for name in ("gemini", "openrouter", "groq"):
            p_key, p_base, p_model = provider_table[name]
            if api_key or p_key:
                return api_key or str(p_key), base_url or p_base, model_name or p_model

        raise ValueError("No LLM API key configured for extraction backend.")

    async def extract(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> _LLMExtractionPayload:
        """Invoke structured LLM extraction asynchronously."""
        result = await self._structured_llm.ainvoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
        )
        if isinstance(result, _LLMExtractionPayload):
            return result
        return _LLMExtractionPayload.model_validate(result)


@dataclass(frozen=True, slots=True)
class ExtractorConfig:
    """Runtime settings for chunk selection, prompting, concurrency, and caching."""

    mode: ExtractionMode = ExtractionMode.LOCKED
    locked_relations: frozenset[str] = field(default_factory=lambda: _CORE_LABELS)
    high_signal_sections: frozenset[CanonicalSection] = field(
        default_factory=lambda: HIGH_SIGNAL_SECTIONS
    )
    include_tables: bool = True
    max_table_rows_for_llm: int = 25
    max_concurrency: int = 5
    max_retries: int = 3
    requests_per_minute: float | None = None
    rate_limit_cooldown_seconds: float = 15.0
    cache_dir: Path | None = None


class _AsyncRateLimiter:
    """Shared async request pacer with global 429 cooldown across concurrent workers."""

    def __init__(self, requests_per_minute: float | None = None) -> None:
        self._min_interval = (
            60.0 / requests_per_minute
            if requests_per_minute and requests_per_minute > 0
            else 0.0
        )
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def wait_turn(self) -> None:
        """Space out requests and honor any active rate-limit cooldown."""
        while True:
            async with self._lock:
                now = asyncio.get_running_loop().time()
                delay = self._next_allowed - now
                if delay <= 0:
                    self._next_allowed = now + self._min_interval
                    return
            await asyncio.sleep(delay)

    async def trigger_cooldown(self, seconds: float) -> None:
        """Pause all workers together when a 429 RateLimitError occurs."""
        async with self._lock:
            target = asyncio.get_running_loop().time() + max(0.0, seconds)
            if target > self._next_allowed:
                self._next_allowed = target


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


def _cache_path(cache_dir: Path, mode: ExtractionMode, chunk_id: str) -> Path:
    return cache_dir / mode.value / f"{chunk_id}.json"


def _parse_attributes(raw_attrs: list[str]) -> dict[str, str]:
    """Convert 'key=value' attribute tags into a clean string dictionary."""
    props: dict[str, str] = {}
    for entry in raw_attrs:
        if "=" in entry:
            k, _, v = entry.partition("=")
            if k.strip() and v.strip():
                props[k.strip()] = v.strip()
    return props


def _to_chunk_result(
    chunk: DocumentChunk,
    payload: _LLMExtractionPayload,
    config: ExtractorConfig,
    model_used: str,
) -> ChunkExtractionResult:
    """Convert raw LLM payload into validated ChunkExtractionResult with safe metadata."""
    entities: list[ExtractedEntity] = []
    for ent in payload.entities:
        if ent.name.strip():
            entities.append(
                ExtractedEntity(
                    name=ent.name,
                    entity_type=ent.entity_type,
                    aliases=ent.aliases,
                    description=ent.description,
                )
            )

    relations: list[ExtractedRelation] = []
    for item in payload.relations[:MAX_RELATIONS_PER_CHUNK]:
        if (
            not item.source_name.strip()
            or not item.target_name.strip()
            or len(item.provenance_quote.strip()) < 8
        ):
            continue

        clamped_conf = max(0.0, min(1.0, float(item.confidence)))
        try:
            rel = ExtractedRelation(
                source_name=item.source_name,
                source_type=item.source_type,
                target_name=item.target_name,
                target_type=item.target_type,
                relation_type=item.relation_type,
                is_discovered=(
                    item.relation_type.strip().upper() not in _CORE_LABELS
                    and item.relation_type.strip().upper() != "OTHER"
                ),
                epistemic_status=item.epistemic_status,
                detail=item.detail,
                properties=_parse_attributes(item.attributes),
                valid_from=item.valid_from.strip() or None,
                valid_to=item.valid_to.strip() or None,
                provenance_quote=item.provenance_quote,
                confidence=clamped_conf,
            )
            relations.append(rel)
        except Exception:  # noqa: BLE001
            continue

    return ChunkExtractionResult(
        chunk_id=chunk.chunk_id,
        chunk_key=chunk.chunk_key,
        ticker=chunk.ticker,
        form_type=chunk.form_type,
        mode=config.mode,
        entities=entities,
        relations=relations,
        model_used=model_used,
        content_hash=chunk.content_hash,
    )


async def _extract_single_chunk(
    chunk: DocumentChunk,
    backend: ExtractionBackend,
    config: ExtractorConfig,
    semaphore: asyncio.Semaphore,
    rate_limiter: _AsyncRateLimiter | None = None,
    progress: dict[str, int] | None = None,
) -> ChunkExtractionResult | None:
    """Extract one chunk with disk-cache lookup, bounded concurrency, and 429 backoff."""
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
                if progress is not None:
                    progress["done"] += 1
                    progress["cached"] += 1
                return cached

    sys_prompt, user_prompt = build_extraction_prompts(chunk, config)

    async with semaphore:
        last_err: Exception | None = None
        for attempt in range(config.max_retries + 1):
            if rate_limiter is not None:
                await rate_limiter.wait_turn()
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
                if progress is not None:
                    progress["done"] += 1
                    if progress["done"] % 20 == 0 or progress["done"] == progress["total"]:
                        logger.info(
                            "Extraction progress: %d/%d chunks (%d cached, %d failed)",
                            progress["done"],
                            progress["total"],
                            progress["cached"],
                            progress["failed"],
                        )
                return result
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < config.max_retries:
                    msg = str(exc).lower()
                    is_rate_limit = "429" in msg or "rate" in msg or "quota" in msg
                    delay = (
                        config.rate_limit_cooldown_seconds * (2**attempt)
                        if is_rate_limit
                        else 1.5 * (attempt + 1)
                    )
                    if is_rate_limit:
                        logger.warning(
                            "Rate limit on chunk %s (attempt %d/%d); cooling down %.1fs.",
                            chunk.chunk_id,
                            attempt + 1,
                            config.max_retries + 1,
                            delay,
                        )
                        if rate_limiter is not None:
                            await rate_limiter.trigger_cooldown(delay)
                    else:
                        await asyncio.sleep(delay)

    if progress is not None:
        progress["done"] += 1
        progress["failed"] += 1
    logger.warning("Extraction failed for chunk %s: %s", chunk.chunk_id, last_err)
    return None


async def extract_chunks_async(
    chunks: Sequence[DocumentChunk],
    backend: ExtractionBackend,
    config: ExtractorConfig | None = None,
) -> tuple[list[ChunkExtractionResult], list[str]]:
    """Run bounded async extraction across chunks, returning (results, failed_chunk_ids)."""
    cfg = config or ExtractorConfig()
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    rate_limiter = _AsyncRateLimiter(cfg.requests_per_minute)
    progress = {"done": 0, "cached": 0, "failed": 0, "total": len(chunks)}

    logger.info(
        "Starting extraction of %d chunks (mode=%s, model=%s, concurrency=%d, rpm=%s).",
        len(chunks),
        cfg.mode.value,
        backend.model_name,
        cfg.max_concurrency,
        cfg.requests_per_minute,
    )
    tasks = [
        _extract_single_chunk(chunk, backend, cfg, semaphore, rate_limiter, progress)
        for chunk in chunks
    ]
    raw_outputs = await asyncio.gather(*tasks)

    results: list[ChunkExtractionResult] = []
    failed_ids: list[str] = []
    for chunk, output in zip(chunks, raw_outputs, strict=True):
        if output is None:
            failed_ids.append(chunk.chunk_id)
        else:
            results.append(output)

    logger.info(
        "Extraction finished: %d succeeded (%d from cache), %d failed.",
        len(results),
        progress["cached"],
        len(failed_ids),
    )
    return results, failed_ids

