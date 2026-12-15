from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.core.config import settings
from ingestion.schemas import DocumentChunk, ParsedFiling, build_content_hash
from storage.qdrant.schemas import QdrantStoreConfig

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


def resolve_local_qdrant_path(raw_path: str | Path | None = None) -> Path:
    """Resolve local Qdrant storage relative to backend/ so notebooks and API share one DB."""
    path = Path(raw_path or settings.QDRANT_PATH)
    return path if path.is_absolute() else (_BACKEND_DIR / path).resolve()


def create_qdrant_client(config: QdrantStoreConfig | None = None) -> QdrantClient:
    """Create a Qdrant Cloud client (or local persistent client when use_local=True)."""
    cfg = config or QdrantStoreConfig()
    if cfg.use_local:
        db_path = resolve_local_qdrant_path(cfg.local_path)
        db_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(db_path))

    url, api_key = settings.get_qdrant_credentials()
    return QdrantClient(
        url=url,
        api_key=api_key,
        timeout=cfg.timeout,
    )


def load_processed_filings(
    processed_dir: Path | None = None,
) -> list[ParsedFiling]:
    """Load all persisted ParsedFiling JSON files from backend/output/processed/."""
    root = processed_dir or (_BACKEND_DIR / "output" / "processed")
    if not root.exists():
        raise FileNotFoundError(f"Processed directory does not exist: '{root}'.")
    return [
        ParsedFiling.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(root.rglob("*.json"))
    ]


def build_chunk_payload(
    chunk: DocumentChunk,
    neo4j_node_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Qdrant metadata payload with content_hash and Neo4j node IDs."""
    content_hash = chunk.content_hash or build_content_hash(chunk.text)
    node_ids = sorted(set(neo4j_node_ids))
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_key": chunk.chunk_key,
        "document_key": chunk.document_key,
        "accession_number": chunk.accession_number,
        "ticker": chunk.ticker,
        "cik": chunk.cik,
        "company_name": chunk.company_name,
        "form_type": chunk.form_type.value,
        "filing_date": chunk.filing_date.isoformat() if chunk.filing_date else None,
        "period_of_report": (
            chunk.period_of_report.isoformat() if chunk.period_of_report else None
        ),
        "document_role": chunk.document_role.value,
        "canonical_section": chunk.canonical_section.value,
        "raw_section_title": chunk.raw_section_title,
        "items": list(chunk.items),
        "chunk_type": chunk.chunk_type.value,
        "chunk_index": chunk.chunk_index,
        "token_count": chunk.token_count,
        "content_hash": content_hash,
        "text": chunk.text,
        "neo4j_node_ids": node_ids,
    }
