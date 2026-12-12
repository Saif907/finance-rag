from extraction.relation_filter import (
    RuntimeEdgeFilterConfig,
    filter_runtime_edges,
    summarize_discovered_relations,
)
from extraction.schemas import (
    ChunkExtractionResult,
    CoreRelationType,
    EntityType,
    EpistemicStatus,
    ExtractedRelation,
    ExtractionMode,
)
from ingestion.schemas import FormType


def _rel(
    src: str,
    tgt: str,
    rel_type: str,
    quote: str,
    *,
    is_discovered: bool = False,
    epistemic: EpistemicStatus = EpistemicStatus.ASSERTED,
    confidence: float = 0.9,
) -> ExtractedRelation:
    return ExtractedRelation(
        source_name=src,
        source_type=EntityType.COMPANY,
        target_name=tgt,
        target_type=EntityType.COMPANY,
        relation_type=rel_type,
        is_discovered=is_discovered,
        epistemic_status=epistemic,
        provenance_quote=quote,
        confidence=confidence,
    )


def test_summarize_discovered_relations_aggregates_and_suggests_core() -> None:
    r1 = ChunkExtractionResult(
        chunk_id="c1",
        chunk_key="k1",
        ticker="NVDA",
        form_type=FormType.FORM_10K,
        mode=ExtractionMode.OPEN_DISCOVERY,
        relations=[
            _rel(
                "TSMC",
                "NVIDIA",
                "MANUFACTURES_FOR",
                "TSMC manufactures our GPUs.",
                is_discovered=True,
            ),
            _rel(
                "NVIDIA",
                "Arm",
                "LICENSES_IP_FROM",
                "NVIDIA licenses processor IP from Arm.",
                is_discovered=True,
            ),
        ],
    )
    r2 = ChunkExtractionResult(
        chunk_id="c2",
        chunk_key="k2",
        ticker="AMD",
        form_type=FormType.FORM_10K,
        mode=ExtractionMode.OPEN_DISCOVERY,
        relations=[
            _rel(
                "AMD",
                "Arm",
                "LICENSES_IP_FROM",
                "AMD licenses processor IP from Arm.",
                is_discovered=True,
            ),
        ],
    )

    stats = summarize_discovered_relations([r1, r2])
    assert stats[0].relation_type == "LICENSES_IP_FROM"
    assert stats[0].chunk_count == 2
    assert stats[1].relation_type == "MANUFACTURES_FOR"
    assert stats[1].mapped_core_suggestion == CoreRelationType.SUPPLIES_TO.value


def test_runtime_edge_filter_blocks_self_loops_generic_hallucinations_and_hypotheticals() -> None:
    chunk_texts = {
        "c1": (
            "TSMC manufactures NVIDIA GPUs. If supply fails, NVIDIA faces risk. "
            "Certain customers bought GPUs."
        )
    }
    res = ChunkExtractionResult(
        chunk_id="c1",
        chunk_key="k1",
        ticker="NVDA",
        form_type=FormType.FORM_10K,
        mode=ExtractionMode.LOCKED,
        relations=[
            _rel(
                "TSMC",
                "NVIDIA",
                CoreRelationType.SUPPLIES_TO,
                "TSMC manufactures NVIDIA GPUs.",
            ),
            _rel(
                "NVIDIA",
                "NVIDIA",
                CoreRelationType.SUPPLIES_TO,
                "TSMC manufactures NVIDIA GPUs.",
            ),
            _rel(
                "Certain Customers",
                "NVIDIA",
                CoreRelationType.PARTNERS_WITH,
                "Certain customers bought GPUs.",
            ),
            _rel(
                "TSMC",
                "NVIDIA",
                CoreRelationType.COMPETES_WITH,
                "TSMC manufactures NVIDIA GPUs.",
                epistemic=EpistemicStatus.HYPOTHETICAL,
            ),
            _rel(
                "NVIDIA",
                "Supply Disruption",
                CoreRelationType.HAS_RISK,
                "If supply fails, NVIDIA faces risk.",
                epistemic=EpistemicStatus.HYPOTHETICAL,
            ),
            _rel(
                "Intel",
                "NVIDIA",
                CoreRelationType.SUPPLIES_TO,
                "Ungrounded quote not in chunk.",
            ),
        ],
    )

    curated, report = filter_runtime_edges(
        [res],
        chunk_texts=chunk_texts,
        config=RuntimeEdgeFilterConfig(),
    )
    assert report.kept_edges == 2
    assert report.dropped_self_loop == 1
    assert report.dropped_generic_entity == 1
    assert report.dropped_hypothetical_non_risk == 1
    assert report.dropped_ungrounded == 1
    assert [r.relation_type for r in curated[0].relations] == ["SUPPLIES_TO", "HAS_RISK"]