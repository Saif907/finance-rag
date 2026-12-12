import pytest

from extraction.entity_resolver import (
    _AdjudicationItem,
    build_entity_id,
    compute_acronym,
    normalize_entity_key,
    resolve_entities_and_relations,
)
from extraction.schemas import (
    ChunkExtractionResult,
    CoreRelationType,
    EntityType,
    ExtractedEntity,
    ExtractedRelation,
)
from ingestion.schemas import FilingMetadata, FormType


class FakeAdjudicator:
    def __init__(self) -> None:
        self.calls = 0

    async def adjudicate(self, pairs):
        self.calls += 1
        decisions = []
        for idx, _etype, a, b in pairs:
            if {"tsmc", "taiwan semiconductor manufacturing"}.issubset(
                {normalize_entity_key(a), normalize_entity_key(b)}
            ) or "taiwan semiconductor" in (a.lower() + b.lower()):
                decisions.append(
                    _AdjudicationItem(
                        pair_index=idx,
                        same_entity=True,
                        canonical_name="Taiwan Semiconductor Manufacturing Company Limited",
                        reason="Known acronym alias",
                    )
                )
            else:
                decisions.append(
                    _AdjudicationItem(pair_index=idx, same_entity=False)
                )
        return decisions


def test_lexical_normalization_and_acronym_helpers() -> None:
    assert normalize_entity_key("NVIDIA Corporation") == "nvidia"
    assert normalize_entity_key("Microsoft Corp.") == "microsoft"
    assert compute_acronym("Taiwan Semiconductor Manufacturing Company") == "TSMC"
    assert build_entity_id(EntityType.COMPANY, "NVIDIA") == build_entity_id(
        EntityType.COMPANY, "nvidia"
    )


@pytest.mark.asyncio
async def test_two_tier_resolution_merges_suffixes_metadata_and_llm_aliases() -> None:
    meta_tsmc = FilingMetadata(
        ticker="TSM",
        cik="1046179",
        company_name="Taiwan Semiconductor Manufacturing Company Limited",
        form_type=FormType.FORM_20F,
        document_key="tsm_20f_2025",
        source_file="data/TSMC/TSMC_20F_FY2025.htm",
        sha256="d" * 64,
    )
    r1 = ChunkExtractionResult(
        chunk_id="c1",
        chunk_key="k1",
        ticker="NVDA",
        form_type=FormType.FORM_10K,
        entities=[
            ExtractedEntity(name="NVIDIA Corp.", entity_type=EntityType.COMPANY),
            ExtractedEntity(name="TSMC", entity_type=EntityType.COMPANY),
        ],
        relations=[
            ExtractedRelation(
                source_name="TSMC",
                source_type=EntityType.COMPANY,
                target_name="NVIDIA Corp.",
                target_type=EntityType.COMPANY,
                relation_type=CoreRelationType.SUPPLIES_TO,
                provenance_quote="TSMC manufactures GPUs for NVIDIA Corp.",
            )
        ],
    )
    r2 = ChunkExtractionResult(
        chunk_id="c2",
        chunk_key="k2",
        ticker="TSM",
        form_type=FormType.FORM_20F,
        entities=[
            ExtractedEntity(name="NVIDIA Corporation", entity_type=EntityType.COMPANY),
            ExtractedEntity(name="TSM", entity_type=EntityType.COMPANY),
        ],
        relations=[
            ExtractedRelation(
                source_name="TSM",
                source_type=EntityType.COMPANY,
                target_name="NVIDIA Corporation",
                target_type=EntityType.COMPANY,
                relation_type=CoreRelationType.PARTNERS_WITH,
                provenance_quote="TSM collaborates with NVIDIA Corporation on 3nm.",
            )
        ],
    )

    adjudicator = FakeAdjudicator()
    corpus = await resolve_entities_and_relations(
        [r1, r2],
        filing_metadata=[meta_tsmc],
        adjudicator=adjudicator,
    )

    companies = {e.canonical_name: e for e in corpus.entities if e.entity_type == EntityType.COMPANY}
    assert "Taiwan Semiconductor Manufacturing Company Limited" in companies
    assert len(companies) == 2  # TSMC/TSM merged + NVIDIA Corp/Corporation merged

    tsmc_node = companies["Taiwan Semiconductor Manufacturing Company Limited"]
    assert "TSMC" in tsmc_node.aliases
    assert "TSM" in tsmc_node.aliases
    assert len(corpus.relations) == 2
    assert corpus.relations[0].source_entity_id == tsmc_node.entity_id
    assert len(corpus.chunk_entity_ids["c1"]) == 2
    assert adjudicator.calls == 1