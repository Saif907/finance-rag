import pytest
from pydantic import ValidationError

from extraction.schemas import (
    ChunkExtractionResult,
    CoreRelationType,
    EntityType,
    ExtractedEntity,
    ExtractedRelation,
    quote_exists_in_text,
)
from ingestion.schemas import FormType


def test_core_relation_rejects_unknown_label_unless_discovered() -> None:
    core = ExtractedRelation(
        source_name="TSMC",
        source_type=EntityType.COMPANY,
        target_name="NVIDIA",
        target_type=EntityType.COMPANY,
        relation_type="supplies to",
        provenance_quote="TSMC manufactures substantially all of our GPUs.",
    )
    assert core.relation_type == CoreRelationType.SUPPLIES_TO.value

    with pytest.raises(ValidationError):
        ExtractedRelation(
            source_name="NVIDIA",
            source_type=EntityType.COMPANY,
            target_name="Arm",
            target_type=EntityType.COMPANY,
            relation_type="LICENSES_IP_FROM",
            is_discovered=False,
            provenance_quote="NVIDIA licenses processor architecture IP from Arm.",
        )

    discovered = ExtractedRelation(
        source_name="NVIDIA",
        source_type=EntityType.COMPANY,
        target_name="Arm",
        target_type=EntityType.COMPANY,
        relation_type="licenses ip from",
        is_discovered=True,
        provenance_quote="NVIDIA licenses processor architecture IP from Arm.",
    )
    assert discovered.relation_type == "LICENSES_IP_FROM"
    assert discovered.is_discovered is True


def test_quote_verification_partitions_grounded_and_hallucinated_edges() -> None:
    chunk_text = (
        "On September 13, 2020, NVIDIA Corporation entered into a Share Purchase Agreement "
        "with Arm Limited and SoftBank Group Capital Limited."
    )
    r_valid = ExtractedRelation(
        source_name="NVIDIA Corporation",
        source_type=EntityType.COMPANY,
        target_name="Arm Share Purchase",
        target_type=EntityType.CORPORATE_EVENT,
        relation_type=CoreRelationType.PARTICIPATED_IN_EVENT,
        valid_from="2020-09-13",
        provenance_quote="NVIDIA Corporation entered into a Share Purchase Agreement",
    )
    r_hallucinated = ExtractedRelation(
        source_name="NVIDIA Corporation",
        source_type=EntityType.COMPANY,
        target_name="Intel",
        target_type=EntityType.COMPANY,
        relation_type=CoreRelationType.COMPETES_WITH,
        provenance_quote="NVIDIA exclusively uses Intel foundries in 2020.",
    )

    result = ChunkExtractionResult(
        chunk_id="c1",
        chunk_key="k1",
        ticker="NVDA",
        form_type=FormType.FORM_8K,
        entities=[
            ExtractedEntity(name="NVIDIA Corporation", entity_type=EntityType.COMPANY)
        ],
        relations=[r_valid, r_hallucinated],
    )
    grounded, ungrounded = result.partition_verified_relations(chunk_text)
    assert grounded == [r_valid]
    assert ungrounded == [r_hallucinated]
    assert quote_exists_in_text("Arm Limited\nand SoftBank", chunk_text) is True