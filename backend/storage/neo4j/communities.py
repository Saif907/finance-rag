from __future__ import annotations

from typing import Protocol

import networkx as nx
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict

from app.core.config import settings
from extraction.entity_resolver import ResolvedGraphCorpus
from extraction.schemas import EpistemicStatus
from storage.neo4j.schemas import CommunitySummary


class _CommunityTextPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    summary: str


class CommunitySummarizerBackend(Protocol):
    """Protocol for summarizing a detected entity community."""

    def summarize(
        self,
        member_names: list[str],
        edge_facts: list[str],
    ) -> tuple[str, str]:
        """Return (title, summary) for a community cluster."""
        ...


class OpenAICommunitySummarizer:
    """LLM-backed community summarizer using configured Gemini/OpenRouter/Groq."""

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
            raise ValueError("No LLM API key configured for community summarization.")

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
        self._structured = llm.with_structured_output(_CommunityTextPayload)

    def summarize(
        self,
        member_names: list[str],
        edge_facts: list[str],
    ) -> tuple[str, str]:
        sys_msg = (
            "Summarize this financial supply-chain knowledge graph cluster into a concise "
            "title (4-8 words) and a 2-3 sentence factual summary grounded strictly in the provided facts."
        )
        user_msg = (
            f"Entities: {', '.join(member_names[:25])}\n"
            "Key Relationships:\n- "
            + "\n- ".join(edge_facts[:30])
        )
        res = self._structured.invoke([("system", sys_msg), ("human", user_msg)])
        payload = (
            res
            if isinstance(res, _CommunityTextPayload)
            else _CommunityTextPayload.model_validate(res)
        )
        return payload.title.strip(), payload.summary.strip()


def build_networkx_graph(
    corpus: ResolvedGraphCorpus,
    include_hypothetical: bool = False,
) -> nx.Graph:
    """Build an undirected weighted NetworkX graph from resolved entities and relations."""
    
    graph = nx.Graph()
    for ent in corpus.entities:
        graph.add_node(
            ent.entity_id,
            canonical_name=ent.canonical_name,
            entity_type=ent.entity_type.value,
        )

    for rel in corpus.relations:
        if not include_hypothetical and rel.epistemic_status == EpistemicStatus.HYPOTHETICAL:
            continue

        weight = max(0.1, float(rel.confidence))

        if graph.has_edge(rel.source_entity_id, rel.target_entity_id):
            graph[rel.source_entity_id][rel.target_entity_id]["weight"] += weight
        else:
            graph.add_edge(rel.source_entity_id, rel.target_entity_id, weight=weight)

    return graph


def _fallback_summary(
    member_names: list[str],
    edge_facts: list[str],
) -> tuple[str, str]:
    """Deterministic zero-cost summary when no LLM summarizer is provided."""
    head = ", ".join(member_names[:3])
    title = f"Cluster: {head}" if len(member_names) <= 3 else f"Cluster: {head} (+{len(member_names) - 3})"
    facts_preview = "; ".join(edge_facts[:5]) if edge_facts else "No asserted edges."
    summary = f"Includes {len(member_names)} linked entities ({', '.join(member_names[:6])}). Key links: {facts_preview}"
    return title, summary


def detect_and_summarize_communities(
    corpus: ResolvedGraphCorpus,
    summarizer: CommunitySummarizerBackend | None = None,
    min_size: int = 2,
    include_hypothetical: bool = False,
    seed: int = 42,
) -> list[CommunitySummary]:

    """Detect graph communities with Louvain clustering and build CommunitySummary records."""
    graph = build_networkx_graph(corpus, include_hypothetical=include_hypothetical)
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        return []

    entity_by_id = {e.entity_id: e for e in corpus.entities}
    raw_communities = nx.community.louvain_communities(graph,weight="weight", seed=seed)
    filtered = [
        sorted(comm) for comm in raw_communities if len(comm) >= max(1, min_size)
    ]
    filtered.sort(key=lambda c: (-len(c), c[0]))

    summaries: list[CommunitySummary] = []
    for idx, member_ids in enumerate(filtered, start=1):
        member_set = set(member_ids)
        member_names = [
            entity_by_id[eid].canonical_name
            for eid in member_ids
            if eid in entity_by_id
        ]
        edge_facts = [
            f"{r.source_name} -[{r.relation_type}]-> {r.target_name}"
            for r in corpus.relations
            if r.source_entity_id in member_set and r.target_entity_id in member_set
        ]
        if summarizer is not None:
            title, summary = summarizer.summarize(member_names, edge_facts)
        else:
            title, summary = _fallback_summary(member_names, edge_facts)

        summaries.append(
            CommunitySummary(
                community_id=f"comm-{idx:04d}",
                title=title,
                summary=summary,
                member_entity_ids=member_ids,
                member_names=member_names,
                size=len(member_ids),
            )
        )
    return summaries
