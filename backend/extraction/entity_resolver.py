from __future__ import annotations

import logging
import re
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Protocol

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from extraction.schemas import (
    ChunkExtractionResult,
    EntityType,
    EpistemicStatus,
    ExtractedEntity,
)
from ingestion.schemas import FilingMetadata

logger = logging.getLogger(__name__)

_ENTITY_UUID_NAMESPACE = uuid.UUID("9c8b4a10-2e6c-4e2d-8f1a-7f3b9c1a5511")

_CORP_SUFFIX_RE = re.compile(
    r"\b(?:incorporated|inc|corporation|corp|limited|ltd|co|company|llc|llp|plc|lp|nv|sa|ag|gmbh)\b\.?",
    re.IGNORECASE,
)
_LEGAL_TAIL_RE = re.compile(
    r"\b(?:incorporated|inc|corporation|corp|limited|ltd|llc|llp|plc|lp|nv|sa|ag|gmbh)\b\.?",
    re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_STOPWORDS = frozenset({"the", "of", "and", "for", "a", "an", "in", "on"})


def normalize_entity_key(name: str, strip_corporate_suffixes: bool = True) -> str:
    """Normalize an entity name for Tier-1 blocking and exact alias matching."""
    cleaned = _PUNCT_RE.sub(" ", name.lower())
    if strip_corporate_suffixes:
        cleaned = _CORP_SUFFIX_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def compute_acronym(name: str) -> str:
    """Generate uppercase acronym after removing legal designators (e.g. 'TSMC', 'IBM', 'AMD')."""
    without_legal = _LEGAL_TAIL_RE.sub(" ", name.lower())
    tokens = [
        tok
        for tok in _PUNCT_RE.sub(" ", without_legal).split()
        if tok and tok not in _STOPWORDS
    ]
    if len(tokens) < 2:
        return ""
    return "".join(tok[0] for tok in tokens).upper()


def build_entity_id(entity_type: EntityType, canonical_name: str) -> str:
    """Build a deterministic UUIDv5 Neo4j entity ID from (entity_type, canonical_name)."""
    key = f"{entity_type.value}::{normalize_entity_key(canonical_name, strip_corporate_suffixes=False)}"
    return str(uuid.uuid5(_ENTITY_UUID_NAMESPACE, key))


def _lexical_similarity(a: str, b: str) -> float:
    """Combine sequence ratio, token Jaccard, and acronym matching into [0.0, 1.0]."""
    na = normalize_entity_key(a)
    nb = normalize_entity_key(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    # Acronym check (e.g., 'TSMC' vs 'Taiwan Semiconductor Manufacturing Company Limited')
    acr_a = compute_acronym(a)
    acr_b = compute_acronym(b)
    a_compacts = {
        na.replace(" ", ""),
        normalize_entity_key(a, strip_corporate_suffixes=False).replace(" ", ""),
    }
    b_compacts = {
        nb.replace(" ", ""),
        normalize_entity_key(b, strip_corporate_suffixes=False).replace(" ", ""),
    }
    if (acr_a and acr_a.lower() in b_compacts) or (acr_b and acr_b.lower() in a_compacts):
        return 0.92

    seq_score = SequenceMatcher(None, na, nb).ratio()
    toks_a = set(na.split())
    toks_b = set(nb.split())
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    return max(seq_score, jaccard)


class _AdjudicationItem(BaseModel):
    """Structured decision returned by the Tier-2 LLM adjudicator for one candidate pair."""

    model_config = ConfigDict(extra="forbid")

    pair_index: int
    same_entity: bool
    canonical_name: str = ""
    reason: str = ""


class _AdjudicationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[_AdjudicationItem] = Field(default_factory=list)


class EntityAdjudicationBackend(Protocol):
    """Protocol for Tier-2 LLM adjudication of ambiguous entity pairs."""

    async def adjudicate(
        self,
        pairs: list[tuple[int, EntityType, str, str]],
    ) -> list[_AdjudicationItem]:
        """Decide whether candidate pairs represent the same canonical entity."""
        ...


class OpenAIEntityAdjudicator:
    """Cost-efficient batched Tier-2 entity adjudicator via configured LLM."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        resolved_key = (
            api_key
            or settings.GEMINI_PAID_API_KEY
            or settings.GEMINI_FREE_API_KEY
            or settings.OPENROUTER_API_KEY
            or settings.GROQ_API_KEY
        )
        if not resolved_key:
            raise ValueError("No LLM API key configured for entity adjudication.")

        if base_url is not None:
            resolved_base = base_url
            resolved_model = model_name or settings.GEMINI_MODEL
        elif api_key is None and (
            settings.GEMINI_PAID_API_KEY or settings.GEMINI_FREE_API_KEY
        ):
            resolved_base = settings.GEMINI_BASE_URL
            resolved_model = model_name or settings.GEMINI_MODEL
        elif api_key is None and settings.OPENROUTER_API_KEY:
            resolved_base = settings.OPENROUTER_BASE_URL
            resolved_model = model_name or settings.OPENROUTER_PAID_MODEL or "openai/gpt-4o-mini"
        else:
            resolved_base = settings.GROQ_BASE_URL
            resolved_model = model_name or settings.GROQ_MODEL

        llm = ChatOpenAI(
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_base,
            temperature=0.0,
            timeout=60.0,
        )
        self._structured = llm.with_structured_output(_AdjudicationBatch)

    async def adjudicate(
        self,
        pairs: list[tuple[int, EntityType, str, str]],
    ) -> list[_AdjudicationItem]:
        if not pairs:
            return []
        lines = [
            f"{idx}. [{etype.value}] '{a}'  <-->  '{b}'"
            for idx, etype, a, b in pairs
        ]
        sys_msg = (
            "You resolve corporate and technical entity aliases for an SEC knowledge graph. "
            "For each numbered pair, decide if both names refer to the exact same entity. "
            "Never merge distinct products/generations (e.g., H100 vs B200) or parent vs subsidiary "
            "unless they are true aliases of the same entity. Pick the clearest canonical_name if same_entity=true."
        )
        user_msg = "Adjudicate these candidate pairs:\n" + "\n".join(lines)
        res = await self._structured.ainvoke([("system", sys_msg), ("human", user_msg)])
        batch = res if isinstance(res, _AdjudicationBatch) else _AdjudicationBatch.model_validate(res)
        return batch.decisions


@dataclass(frozen=True, slots=True)
class EntityResolutionConfig:
    """Thresholds controlling Tier-1 blocking and Tier-2 LLM adjudication."""

    auto_merge_threshold: float = 0.99
    blocking_threshold: float = 0.72
    adjudication_batch_size: int = 20


class ResolvedEntity(BaseModel):
    """Canonical entity node ready for Neo4j upsert."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    canonical_name: str
    entity_type: EntityType
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class ResolvedRelation(BaseModel):
    """Canonicalized temporal edge pointing to resolved Neo4j entity IDs."""

    model_config = ConfigDict(extra="forbid")

    source_entity_id: str
    source_name: str
    source_type: EntityType
    target_entity_id: str
    target_name: str
    target_type: EntityType
    relation_type: str
    epistemic_status: EpistemicStatus
    detail: str = ""
    properties: dict[str, str | float | int | bool] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_to: str | None = None
    provenance_quote: str
    chunk_id: str
    chunk_key: str
    confidence: float


class AliasMergeDecision(BaseModel):
    """Audit record of Tier-1 / Tier-2 alias resolution for :DecisionTrace logging."""

    model_config = ConfigDict(extra="forbid")

    entity_type: EntityType
    canonical_name: str
    merged_aliases: list[str]
    tier: str
    reason: str = ""


class ResolvedGraphCorpus(BaseModel):
    """Complete deduplicated entity & relation output ready for Neo4j and Qdrant."""

    model_config = ConfigDict(extra="forbid")

    entities: list[ResolvedEntity] = Field(default_factory=list)
    relations: list[ResolvedRelation] = Field(default_factory=list)
    chunk_entity_ids: dict[str, list[str]] = Field(default_factory=dict)
    merge_decisions: list[AliasMergeDecision] = Field(default_factory=list)


class _UnionFind:
    """Disjoint-set helper for transitive entity cluster merging."""

    def __init__(self, items: Sequence[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _pick_canonical_name(names: Sequence[str], preferred_names: set[str]) -> str:
    """Choose the cleanest canonical display name from a merged alias cluster."""
    for name in names:
        if name in preferred_names:
            return name
    # Prefer informative non-acronym names over tiny abbreviations, breaking ties cleanly
    return sorted(names, key=lambda n: (-len(n.split()), -len(n), n))[0]


async def resolve_entities_and_relations(
    extraction_results: Sequence[ChunkExtractionResult],
    filing_metadata: Sequence[FilingMetadata] = (),
    adjudicator: EntityAdjudicationBackend | None = None,
    config: EntityResolutionConfig | None = None,
) -> ResolvedGraphCorpus:
    """Run Two-Tier Entity Resolution across extracted chunks and rewrite graph edges."""
    cfg = config or EntityResolutionConfig()
    merge_decisions: list[AliasMergeDecision] = []

    # Seed metadata-derived company aliases (e.g., ticker <-> registrant name) dynamically
    preferred_company_names: set[str] = set()
    seed_pairs: list[tuple[EntityType, str, str]] = []
    for meta in filing_metadata:
        if meta.company_name and meta.ticker and meta.company_name != meta.ticker:
            preferred_company_names.add(meta.company_name)
            seed_pairs.append((EntityType.COMPANY, meta.company_name, meta.ticker))

    # Collect all mentions per EntityType
    mentions_by_type: dict[EntityType, dict[str, ExtractedEntity]] = defaultdict(dict)
    for res in extraction_results:
        for ent in res.entities:
            mentions_by_type[ent.entity_type].setdefault(ent.name, ent)
        for rel in res.relations:
            mentions_by_type[rel.source_type].setdefault(
                rel.source_name,
                ExtractedEntity(name=rel.source_name, entity_type=rel.source_type),
            )
            mentions_by_type[rel.target_type].setdefault(
                rel.target_name,
                ExtractedEntity(name=rel.target_name, entity_type=rel.target_type),
            )

    for _etype, a, b in seed_pairs:
        mentions_by_type[EntityType.COMPANY].setdefault(
            a, ExtractedEntity(name=a, entity_type=EntityType.COMPANY)
        )
        mentions_by_type[EntityType.COMPANY].setdefault(
            b, ExtractedEntity(name=b, entity_type=EntityType.COMPANY)
        )

    alias_to_canonical: dict[tuple[EntityType, str], ResolvedEntity] = {}
    canonical_entities: list[ResolvedEntity] = []

    for etype, raw_map in mentions_by_type.items():
        names = sorted(raw_map.keys())
        uf = _UnionFind(names)

        # Tier 1A: Metadata seeds
        if etype == EntityType.COMPANY:
            for _se, a, b in seed_pairs:
                if a in uf.parent and b in uf.parent:
                    uf.union(a, b)

        # Tier 1B: Normalized corporate-suffix collapse + explicit extracted aliases
        norm_buckets: dict[str, list[str]] = defaultdict(list)
        for name in names:
            nkey = normalize_entity_key(name)
            if nkey:
                norm_buckets[nkey].append(name)
            for al in raw_map[name].aliases:
                if al in uf.parent:
                    uf.union(name, al)

        for bucket in norm_buckets.values():
            for other in bucket[1:]:
                uf.union(bucket[0], other)

        # Tier 1C: Lexical/acronym blocking among remaining distinct clusters
        pre_clusters: dict[str, list[str]] = defaultdict(list)
        for name in names:
            pre_clusters[uf.find(name)].append(name)

        cluster_reps = sorted(
            (
                (_pick_canonical_name(members, preferred_company_names), members)
                for members in pre_clusters.values()
            ),
            key=lambda item: item[0],
        )
        candidate_pairs: list[tuple[int, EntityType, str, str]] = []
        for i in range(len(cluster_reps)):
            rep_a, members_a = cluster_reps[i]
            for j in range(i + 1, len(cluster_reps)):
                rep_b, members_b = cluster_reps[j]
                sim = max(
                    _lexical_similarity(ma, mb)
                    for ma in members_a
                    for mb in members_b
                )
                if sim >= cfg.auto_merge_threshold:
                    uf.union(rep_a, rep_b)
                elif sim >= cfg.blocking_threshold:
                    candidate_pairs.append((len(candidate_pairs), etype, rep_a, rep_b))

        # Tier 2: LLM adjudication on blocked ambiguous pairs
        llm_preferred_by_member: dict[str, str] = {}
        if adjudicator is not None and candidate_pairs:
            logger.info(
                "Tier-2 adjudicating %d candidate %s pair(s).",
                len(candidate_pairs),
                etype.value,
            )
            for start in range(0, len(candidate_pairs), cfg.adjudication_batch_size):
                batch = candidate_pairs[start : start + cfg.adjudication_batch_size]
                decisions = await adjudicator.adjudicate(batch)
                pair_lookup = {item[0]: (item[2], item[3]) for item in batch}
                for dec in decisions:
                    if dec.same_entity and dec.pair_index in pair_lookup:
                        a, b = pair_lookup[dec.pair_index]
                        uf.union(a, b)
                        if dec.canonical_name.strip():
                            llm_preferred_by_member[a] = dec.canonical_name.strip()
                        merge_decisions.append(
                            AliasMergeDecision(
                                entity_type=etype,
                                canonical_name=dec.canonical_name.strip() or a,
                                merged_aliases=[a, b],
                                tier="tier2_llm",
                                reason=dec.reason,
                            )
                        )

        # Materialize canonical clusters
        clusters: dict[str, list[str]] = defaultdict(list)
        for name in names:
            clusters[uf.find(name)].append(name)

        for _root, cluster_names in clusters.items():
            chosen_llm = next(
                (
                    llm_preferred_by_member[n]
                    for n in cluster_names
                    if n in llm_preferred_by_member
                ),
                None,
            )
            chosen = chosen_llm or _pick_canonical_name(
                cluster_names, preferred_company_names
            )
            eid = build_entity_id(etype, chosen)
            descriptions = [raw_map[n].description for n in cluster_names if raw_map[n].description]
            all_aliases = sorted(
                {n for n in cluster_names if n != chosen}
                | {al for n in cluster_names for al in raw_map[n].aliases if al != chosen}
            )
            resolved = ResolvedEntity(
                entity_id=eid,
                canonical_name=chosen,
                entity_type=etype,
                aliases=all_aliases,
                description=descriptions[0] if descriptions else "",
            )
            canonical_entities.append(resolved)
            for member in cluster_names:
                alias_to_canonical[(etype, member)] = resolved

            if len(cluster_names) > 1 and chosen_llm is None:
                merge_decisions.append(
                    AliasMergeDecision(
                        entity_type=etype,
                        canonical_name=chosen,
                        merged_aliases=cluster_names,
                        tier="tier1_lexical",
                        reason="Corporate suffix or metadata seed normalization",
                    )
                )

    # Rewrite relations and compute chunk_id -> neo4j entity_ids map for Qdrant
    resolved_relations: list[ResolvedRelation] = []
    chunk_entity_map: dict[str, set[str]] = defaultdict(set)

    for res in extraction_results:
        for ent in res.entities:
            canon = alias_to_canonical.get((ent.entity_type, ent.name))
            if canon is not None:
                chunk_entity_map[res.chunk_id].add(canon.entity_id)

        for rel in res.relations:
            src = alias_to_canonical[(rel.source_type, rel.source_name)]
            tgt = alias_to_canonical[(rel.target_type, rel.target_name)]
            if src.entity_id == tgt.entity_id:
                continue  # prevent post-merge self-loops

            chunk_entity_map[res.chunk_id].add(src.entity_id)
            chunk_entity_map[res.chunk_id].add(tgt.entity_id)
            resolved_relations.append(
                ResolvedRelation(
                    source_entity_id=src.entity_id,
                    source_name=src.canonical_name,
                    source_type=src.entity_type,
                    target_entity_id=tgt.entity_id,
                    target_name=tgt.canonical_name,
                    target_type=tgt.entity_type,
                    relation_type=rel.relation_type,
                    epistemic_status=rel.epistemic_status,
                    detail=rel.detail,
                    properties=rel.properties,
                    valid_from=rel.valid_from,
                    valid_to=rel.valid_to,
                    provenance_quote=rel.provenance_quote,
                    chunk_id=res.chunk_id,
                    chunk_key=res.chunk_key,
                    confidence=rel.confidence,
                )
            )

    logger.info(
        "Entity resolution complete: %d entities, %d relations, %d merge decisions.",
        len(canonical_entities),
        len(resolved_relations),
        len(merge_decisions),
    )
    return ResolvedGraphCorpus(
        entities=canonical_entities,
        relations=resolved_relations,
        chunk_entity_ids={cid: sorted(eids) for cid, eids in chunk_entity_map.items()},
        merge_decisions=merge_decisions,
    )