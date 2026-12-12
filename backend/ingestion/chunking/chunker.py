from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from ingestion.schemas import (
    CanonicalSection,
    ChunkType,
    DocumentBlock,
    DocumentChunk,
    FilingMetadata,
    ParsedTable,
    build_chunk_id,
    build_chunk_key,
    build_content_hash,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Bounds for narrative and table chunk generation."""

    target_tokens: int = 650
    overlap_tokens: int = 80
    max_table_rows: int = 40
    max_table_tokens: int = 900
    encoding_name: str = "cl100k_base"


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    """Cache tiktoken encoding instances across filings."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return exact token count (minimum 1 for non-empty text)."""
    return max(1, len(_get_encoding(encoding_name).encode(text)))


def _build_breadcrumb(
    metadata: FilingMetadata,
    raw_section_title: str,
    canonical_section: CanonicalSection,
) -> str:
    """Build a concise keyword-rich header prepended to embedding_text."""
    parts = [metadata.ticker, metadata.company_name, metadata.form_type.value]
    if metadata.period_of_report is not None:
        parts.append(f"Period: {metadata.period_of_report.isoformat()}")
    elif metadata.fiscal_year is not None:
        parts.append(f"FY{metadata.fiscal_year}")
    parts.append(f"{raw_section_title} ({canonical_section.value})")
    return "[" + " | ".join(parts) + "]"


def _split_oversized_text(
    text: str,
    max_tokens: int,
    encoding_name: str,
) -> list[str]:
    """Split a long paragraph along sentence boundaries (or token windows if needed)."""
    if count_tokens(text, encoding_name) <= max_tokens:
        return [text]

    enc = _get_encoding(encoding_name)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    pieces: list[str] = []
    buf: list[str] = []

    for sent in sentences:
        if count_tokens(sent, encoding_name) > max_tokens:
            if buf:
                pieces.append(" ".join(buf))
                buf = []
            toks = enc.encode(sent)
            for start in range(0, len(toks), max_tokens):
                sub = enc.decode(toks[start : start + max_tokens]).strip()
                if sub:
                    pieces.append(sub)
            continue

        candidate = " ".join([*buf, sent])
        if buf and count_tokens(candidate, encoding_name) > max_tokens:
            pieces.append(" ".join(buf))
            buf = [sent]
        else:
            buf.append(sent)

    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _select_sentence_overlap(
    paragraphs: list[str],
    overlap_tokens: int,
    encoding_name: str,
) -> str:
    """Select complete trailing sentences fitting within overlap_tokens."""
    if overlap_tokens <= 0 or not paragraphs:
        return ""

    tail_text = " ".join(paragraphs[-2:])
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(tail_text) if s.strip()]
    if not sentences:
        return ""

    chosen: list[str] = []
    for sent in reversed(sentences):
        candidate = " ".join([sent, *chosen])
        if count_tokens(candidate, encoding_name) <= overlap_tokens:
            chosen.insert(0, sent)
        else:
            break
    return " ".join(chosen)


def _render_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render headers and rows into a GitHub-flavored Markdown table."""
    esc = lambda s: s.replace("|", "\\|")
    lines = [
        "| " + " | ".join(esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


def _split_table_into_chunks(
    table: ParsedTable,
    breadcrumb: str,
    config: ChunkingConfig,
) -> list[tuple[ParsedTable, str, int]]:
    """Split large tables by row count and token budget while repeating headers."""
    scale_line = f"Scale: {table.scale_unit.value}"
    if table.currency:
        scale_line += f" | Currency: {table.currency}"
    caption_line = f"Caption: {table.caption}\n" if table.caption else ""
    prefix = f"{breadcrumb}\n{caption_line}{scale_line}\n"

    if not table.rows:
        md = table.markdown
        emb = f"{prefix}{md}"
        return [(table, emb, count_tokens(emb, config.encoding_name))]

    batches: list[list[list[str]]] = []
    current_batch: list[list[str]] = []

    for row in table.rows:
        candidate_batch = [*current_batch, row]
        candidate_emb = f"{prefix}{_render_markdown(table.headers, candidate_batch)}"
        exceeds_rows = len(candidate_batch) > config.max_table_rows
        exceeds_tokens = (
            len(current_batch) > 0
            and count_tokens(candidate_emb, config.encoding_name) > config.max_table_tokens
        )
        if current_batch and (exceeds_rows or exceeds_tokens):
            batches.append(current_batch)
            current_batch = [row]
        else:
            current_batch = candidate_batch

    if current_batch:
        batches.append(current_batch)

    results: list[tuple[ParsedTable, str, int]] = []
    total_parts = len(batches)
    for idx, batch in enumerate(batches):
        md = _render_markdown(table.headers, batch)
        sub_table = ParsedTable(
            table_id=f"{table.table_id}-p{idx + 1}" if total_parts > 1 else table.table_id,
            caption=table.caption,
            scale_unit=table.scale_unit,
            currency=table.currency,
            headers=table.headers,
            rows=batch,
            markdown=md,
            row_count=len(batch),
            col_count=table.col_count,
        )
        emb = f"{prefix}{md}"
        results.append((sub_table, emb, count_tokens(emb, config.encoding_name)))

    return results


def chunk_document_blocks(
    blocks: list[DocumentBlock],
    metadata: FilingMetadata,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Convert ordered DocumentBlocks into bounded, deterministic DocumentChunks."""
    cfg = config or ChunkingConfig()
    chunks: list[DocumentChunk] = []

    buf_texts: list[str] = []
    buf_section: CanonicalSection | None = None
    buf_title = ""

    def _make_chunk(
        section: CanonicalSection,
        raw_title: str,
        chunk_type: ChunkType,
        text: str,
        embedding_text: str,
        token_count: int,
        table: ParsedTable | None = None,
    ) -> DocumentChunk:
        idx = len(chunks)
        ckey = build_chunk_key(
            document_key=metadata.document_key,
            document_role=metadata.document_role,
            canonical_section=section,
            chunk_index=idx,
        )
        return DocumentChunk(
            chunk_id=build_chunk_id(ckey),
            chunk_key=ckey,
            document_key=metadata.document_key,
            accession_number=metadata.accession_number,
            ticker=metadata.ticker,
            cik=metadata.cik,
            company_name=metadata.company_name,
            form_type=metadata.form_type,
            filing_date=metadata.filing_date,
            period_of_report=metadata.period_of_report,
            document_role=metadata.document_role,
            source_file=metadata.source_file,
            canonical_section=section,
            raw_section_title=raw_title,
            items=metadata.items,
            chunk_type=chunk_type,
            chunk_index=idx,
            text=text,
            embedding_text=embedding_text,
            token_count=token_count,
            content_hash=build_content_hash(text),
            table=table,
        )

    def _flush_narrative() -> None:
        nonlocal buf_texts
        if not buf_texts or buf_section is None:
            buf_texts = []
            return

        body = "\n\n".join(buf_texts).strip()
        if body:
            breadcrumb = _build_breadcrumb(metadata, buf_title, buf_section)
            emb = f"{breadcrumb}\n{body}"
            chunks.append(
                _make_chunk(
                    section=buf_section,
                    raw_title=buf_title,
                    chunk_type=ChunkType.NARRATIVE,
                    text=body,
                    embedding_text=emb,
                    token_count=count_tokens(emb, cfg.encoding_name),
                )
            )
        buf_texts = []

    for blk in blocks:
        if blk.block_type == ChunkType.TABLE and blk.table is not None:
            _flush_narrative()
            breadcrumb = _build_breadcrumb(
                metadata, blk.raw_section_title, blk.canonical_section
            )
            for sub_tbl, emb, tok_count in _split_table_into_chunks(
                blk.table, breadcrumb, cfg
            ):
                chunks.append(
                    _make_chunk(
                        section=blk.canonical_section,
                        raw_title=blk.raw_section_title,
                        chunk_type=ChunkType.TABLE,
                        text=sub_tbl.markdown,
                        embedding_text=emb,
                        token_count=tok_count,
                        table=sub_tbl,
                    )
                )
            continue

        if buf_section != blk.canonical_section or buf_title != blk.raw_section_title:
            _flush_narrative()
            buf_section = blk.canonical_section
            buf_title = blk.raw_section_title

        breadcrumb = _build_breadcrumb(metadata, buf_title, buf_section)
        breadcrumb_tokens = count_tokens(breadcrumb, cfg.encoding_name)
        body_budget = max(64, cfg.target_tokens - breadcrumb_tokens)

        for piece in _split_oversized_text(blk.text, body_budget, cfg.encoding_name):
            candidate = "\n\n".join([*buf_texts, piece])
            if buf_texts and count_tokens(candidate, cfg.encoding_name) > body_budget:
                overlap = _select_sentence_overlap(
                    buf_texts, cfg.overlap_tokens, cfg.encoding_name
                )
                _flush_narrative()
                buf_section = blk.canonical_section
                buf_title = blk.raw_section_title
                if overlap:
                    buf_texts.append(overlap)
            buf_texts.append(piece)

    _flush_narrative()
    return chunks
