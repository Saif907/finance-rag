from __future__ import annotations

import hashlib
import re
import uuid
from datetime import date, datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ingestion.schemas.enums import (
    CanonicalSection,
    ChunkType,
    DocumentRole,
    FormType,
    ScaleUnit,
)

_ACCESSION_HYPHEN_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_ACCESSION_PLAIN_RE = re.compile(r"^\d{18}$")
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")

# Fixed project namespace for deterministic UUIDv5 generation across runs.
_CHUNK_UUID_NAMESPACE = uuid.UUID("7f3b9c1a-4e2d-4c8b-9f1a-2e6c8b4a1099")


def normalize_cik(value: str) -> str:
    """Validate and zero-pad a numeric SEC CIK to 10 digits."""
    digits = value.strip()
    if not digits.isdigit() or len(digits) > 10:
        raise ValueError(f"Invalid CIK '{value}': expected 1 to 10 numeric digits.")
    return digits.zfill(10)


def format_accession_number(value: str) -> str:
    """Normalize an 18-digit or hyphenated SEC accession number to '0000000000-00-000000'."""
    cleaned = value.strip()
    if _ACCESSION_HYPHEN_RE.match(cleaned):
        return cleaned
    if _ACCESSION_PLAIN_RE.match(cleaned):
        return f"{cleaned[:10]}-{cleaned[10:12]}-{cleaned[12:]}"
    raise ValueError(
        f"Invalid accession_number '{value}': expected 18 digits or '0000000000-00-000000'."
    )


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
