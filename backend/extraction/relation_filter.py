from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from extraction.schemas import (
    ChunkExtractionResult,
    CoreRelationType,
    EpistemicStatus,
    ExtractedRelation,
    quote_exists_in_text,
)


# Maps common LLM-discovered variants back to CoreRelationType during curation.
DISCOVERED_SYNONYM_MAP: dict[str, CoreRelationType] = {
    "MANUFACTURES_FOR": CoreRelationType.SUPPLIES_TO,
    "FOUNDRY_FOR": CoreRelationType.SUPPLIES_TO,
    "VENDORS_FOR": CoreRelationType.SUPPLIES_TO,
    "PACKAGES_FOR": CoreRelationType.SUPPLIES_TO,
    "PROVIDES_COMPONENTS_TO": CoreRelationType.SUPPLIES_TO,
    "USES_TECH": CoreRelationType.DEPENDS_ON_TECH,
    "BUILT_ON": CoreRelationType.DEPENDS_ON_TECH,
    "RUNS_ON": CoreRelationType.DEPENDS_ON_TECH,
    "RELIES_ON_TECH": CoreRelationType.DEPENDS_ON_TECH,
    "MAKES": CoreRelationType.PRODUCES,
    "DEVELOPS": CoreRelationType.PRODUCES,
    "OFFERS_PRODUCT": CoreRelationType.PRODUCES,
    "PROVIDES_SERVICE": CoreRelationType.PRODUCES,
    "RIVAL_OF": CoreRelationType.COMPETES_WITH,
    "COMPETITOR_OF": CoreRelationType.COMPETES_WITH,
    "COMPETES_AGAINST": CoreRelationType.COMPETES_WITH,
    "COLLABORATES_WITH": CoreRelationType.PARTNERS_WITH,
    "ALLIES_WITH": CoreRelationType.PARTNERS_WITH,
    "JOINT_VENTURE_WITH": CoreRelationType.PARTNERS_WITH,
    "OWNS_FACILITY": CoreRelationType.OPERATES_FACILITY,
    "OPERATES_FAB": CoreRelationType.OPERATES_FACILITY,
    "HAS_DATACENTER": CoreRelationType.OPERATES_FACILITY,
    "WHOLLY_OWNED_BY": CoreRelationType.SUBSIDIARY_OF,
    "ACQUIRED_SUBSIDIARY": CoreRelationType.SUBSIDIARY_OF,
    "CEO_OF": CoreRelationType.EXECUTIVE_OF,
    "CFO_OF": CoreRelationType.EXECUTIVE_OF,
    "DIRECTOR_OF": CoreRelationType.EXECUTIVE_OF,
    "APPOINTED_AT": CoreRelationType.EXECUTIVE_OF,
    "RESIGNED_FROM": CoreRelationType.EXECUTIVE_OF,
    "FACES_RISK": CoreRelationType.HAS_RISK,
    "EXPOSED_TO_RISK": CoreRelationType.HAS_RISK,
    "REPORTS_METRIC": CoreRelationType.REPORTED_METRIC,
    "ACHIEVED_METRIC": CoreRelationType.REPORTED_METRIC,
}

DEFAULT_GENERIC_ENTITIES: frozenset[str] = frozenset(
    {
        "company",
        "the company",
        "registrant",
        "the registrant",
        "our company",
        "we",
        "us",
        "customer",
        "customers",
        "certain customers",
        "supplier",
        "suppliers",
        "third party",
        "third parties",
        "various",
        "other",
        "others",
        "none",
        "n/a",
        "unknown",
    }
)

_CORE_LABELS = frozenset(member.value for member in CoreRelationType)
_ENTITY_NORM_RE = re.compile(r"[^a-z0-9]+")

def _norm_entity_name(name: str) -> str:
    return _ENTITY_NORM_RE.sub(" ", name.lower()).strip()


class DiscoveredRelationStats(BaseModel):
    """Frequency and sample provenance for one discovered relation label (Phase 1/2)."""

    model_config = ConfigDict(extra="forbid")
    relation_type: str
    mapped_core_suggestion: str | None = None
    chunk_count: int
    edge_count: int
    example_signatures: list[str] = Field(default_factory=list)
    example_quotes: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RuntimeEdgeFilterConfig:
    """Runtime quality gates applied to 100%-corpus locked extraction results."""

    allowed_relations: frozenset[str] = field(default_factory=lambda: _CORE_LABELS)
    min_confidence: float = 0.65
    block_self_loops: bool = True
    block_generic_entities: bool = True
    generic_entities: frozenset[str] = field(
        default_factory=lambda: DEFAULT_GENERIC_ENTITIES
    )
    allow_hypothetical_only_on: frozenset[str] = field(
        default_factory=lambda: frozenset({CoreRelationType.HAS_RISK.value})
    )


class RuntimeFilterReport(BaseModel):
    """Audit counts for runtime edge filtering."""

    model_config = ConfigDict(extra="forbid")

    total_input_edges: int = 0
    kept_edges: int = 0
    dropped_ungrounded: int = 0
    dropped_self_loop: int = 0
    dropped_generic_entity: int = 0
    dropped_low_confidence: int = 0
    dropped_disallowed_relation: int = 0
    dropped_hypothetical_non_risk: int = 0


def summarize_discovered_relations(
    results: list[ChunkExtractionResult],
    chunk_texts: dict[str, str] | None = None,
    min_confidence: float = 0.6,
) -> list[DiscoveredRelationStats]:
    """Aggregate open-discovery (or 'OTHER' holdout) relations for offline 2-hop curation."""
    chunks_by_rel: dict[str, set[str]] = defaultdict(set)
    edges_by_rel: dict[str, int] = defaultdict(int)
    sigs_by_rel: dict[str, list[str]] = defaultdict(list)
    quotes_by_rel: dict[str, list[str]] = defaultdict(list)


    for res in results:
        src_text = chunk_texts.get(res.chunk_id) if chunk_texts else None
        for rel in res.relations:
            if rel.confidence < min_confidence:
                continue
            if src_text is not None and not quote_exists_in_text(
                rel.provenance_quote, src_text
            ):
                continue

            label = rel.relation_type
            chunks_by_rel[label].add(res.chunk_id)
            edges_by_rel[label] += 1

            sig = f"{rel.source_type.value} -> {rel.target_type.value}"
            if sig not in sigs_by_rel[label] and len(sigs_by_rel[label]) < 4:
                sigs_by_rel[label].append(sig)
            if (
                rel.provenance_quote not in quotes_by_rel[label]
                and len(quotes_by_rel[label]) < 3
            ):
                quotes_by_rel[label].append(rel.provenance_quote)

    summary = [
        DiscoveredRelationStats(
            relation_type=label,
            mapped_core_suggestion=(
                DISCOVERED_SYNONYM_MAP[label].value
                if label in DISCOVERED_SYNONYM_MAP
                else None
            ),
            chunk_count=len(chunk_ids),
            edge_count=edges_by_rel[label],
            example_signatures=sigs_by_rel[label],
            example_quotes=quotes_by_rel[label],
        )
        for label, chunk_ids in chunks_by_rel.items()
    ]
    summary.sort(key=lambda item: (-item.chunk_count, -item.edge_count, item.relation_type))
    return summary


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