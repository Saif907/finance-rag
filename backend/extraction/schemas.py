from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ingestion.schemas import FormType

_UPPER_SNAKE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,48}$")
_WHITESPACE_RE = re.compile(r"\s+")

MAX_RELATIONS_PER_CHUNK = 25


class ExtractionMode(StrEnum):
    """Controls whether the extractor allows open relation discovery or locks the schema."""

    OPEN_DISCOVERY = "open_discovery"
    HOLDOUT_VALIDATION = "holdout_validation"
    LOCKED = "locked"


class EpistemicStatus(StrEnum):
    """Distinguishes asserted facts from pending/conditional deals or hypothetical risks."""

    ASSERTED = "asserted"
    CONTINGENT = "contingent"
    HYPOTHETICAL = "hypothetical"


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
    REGULATED_BY = "REGULATED_BY"


def normalize_relation_label(raw_label: str) -> str:
    """Normalize a relation label into UPPER_SNAKE_CASE."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_label.strip()).strip("_").upper()
    if not _UPPER_SNAKE_RE.match(cleaned):
        raise ValueError(f"Invalid relation label '{raw_label}'.")
    return cleaned


def normalize_quote_text(text: str) -> str:
    """Collapse whitespace and smart quotes for deterministic provenance quote checks."""
    normalized = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\xa0", " ")
    )
    return _WHITESPACE_RE.sub(" ", normalized).strip().lower()


def quote_exists_in_text(quote: str, source_text: str) -> bool:
    """Return True if provenance_quote appears verbatim (whitespace-normalized) in source_text."""
    q = normalize_quote_text(quote)
    src = normalize_quote_text(source_text)
    return len(q) >= 8 and q in src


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