from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from bs4 import Tag

from ingestion.parsers.section_mapper import classify_heading
from ingestion.schemas import (
    CanonicalSection,
    DocumentRole,
    FormType,
    ParsedTable,
    ScaleUnit,
)

_PREFIX_TOKENS = frozenset({"$", "€", "£", "¥", "NT$", "US$", "USD", "(", "$(", "-$"})
_SUFFIX_TOKENS = frozenset({")", "%"})
_CHECKBOX_RE = re.compile(r"[☐☒☑]")
_TOC_ROW_RE = re.compile(r"\bITEM\s+\d+[A-Z]?\b.*\b\d{1,3}\s*$", re.IGNORECASE)
_YEAR_ONLY_RE = re.compile(r"^(?:FY\s*)?(?:19|20)\d{2}$", re.IGNORECASE)
_UNIT_NOTE_ROW_RE = re.compile(
    r"^\(?\s*(?:in\s+(?:thousands|millions|billions)|dollars\s+in\s+(?:thousands|millions|billions)|except\s+per\s+share)",
    re.IGNORECASE,
)
_NUMERIC_CELL_RE = re.compile(
    r"^(?:NT\$|US\$|[\$\€\£\¥])?\s*\(?\s*[-+]?\s*\d[\d,\.]*\s*%?\s*\)?$"
)

_SCALE_PATTERNS: tuple[tuple[re.Pattern[str], ScaleUnit], ...] = (
    (re.compile(r"\bin\s+billions\b", re.IGNORECASE), ScaleUnit.BILLIONS),
    (re.compile(r"\bin\s+millions\b", re.IGNORECASE), ScaleUnit.MILLIONS),
    (re.compile(r"\bin\s+thousands\b", re.IGNORECASE), ScaleUnit.THOUSANDS),
    (re.compile(r"\bpercentages?\b|%", re.IGNORECASE), ScaleUnit.PERCENT),
)


@dataclass(frozen=True, slots=True)
class TableExtractionResult:
    """Outcome of classifying and extracting a single HTML <table> element."""

    kind: Literal["table", "heading", "narrative", "skip"]
    table: ParsedTable | None = None
    heading_text: str | None = None
    narrative_text: str | None = None


def _parse_span(raw_value: object, default: int = 1) -> int:
    """Safely parse HTML colspan/rowspan attributes into bounded positive ints."""
    try:
        return max(1, min(int(str(raw_value)), 50))
    except (TypeError, ValueError):
        return default


def _clean_cell_text(cell: Tag) -> str:
    """Extract cell text without injecting spaces between inline <span> tags."""
    parts: list[str] = []
    for desc in cell.descendants:
        if isinstance(desc, Tag):
            if desc.name in {"br", "p", "div", "li"}:
                parts.append(" ")
        else:
            parts.append(str(desc))

    raw = "".join(parts).replace("\xa0", " ").replace("\u200b", "")
    cleaned = re.sub(r"\s+", " ", raw).strip()
    cleaned = re.sub(r"\(\s+", "(", cleaned)
    cleaned = re.sub(r"\s+\)", ")", cleaned)
    return cleaned


def _table_to_grid(table_tag: Tag) -> list[list[str]]:
    """Expand an HTML <table> with colspan/rowspan into a rectangular 2D grid."""
    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}

    rows = [
        tr for tr in table_tag.find_all("tr") if tr.find_parent("table") == table_tag
    ]
    for r_idx, tr in enumerate(rows):
        row: list[str] = []
        c_idx = 0
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r_idx, c_idx) in occupied:
                row.append(occupied.pop((r_idx, c_idx)))
                c_idx += 1

            text = _clean_cell_text(cell)
            rowspan = _parse_span(cell.get("rowspan"))
            colspan = _parse_span(cell.get("colspan"))

            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr == 0:
                        row.append(text)
                    else:
                        occupied[(r_idx + dr, c_idx + dc)] = text
            c_idx += colspan

        while (r_idx, c_idx) in occupied:
            row.append(occupied.pop((r_idx, c_idx)))
            c_idx += 1

        if any(cell for cell in row):
            grid.append(row)

    if not grid:
        return []

    width = max(len(r) for r in grid)
    return [r + [""] * (width - len(r)) for r in grid]


def _clean_grid(grid: list[list[str]]) -> list[list[str]]:
    """Merge split currency/parenthesis cells and collapse spacer/colspan duplicates."""
    if not grid:
        return []

    merged: list[list[str]] = []
    for row in grid:
        buf = row[:]
        for i in range(len(buf) - 1):
            if buf[i] in _PREFIX_TOKENS and buf[i + 1]:
                buf[i + 1] = f"{buf[i]}{buf[i + 1]}"
                buf[i] = ""
        for i in range(1, len(buf)):
            if buf[i] in _SUFFIX_TOKENS and buf[i - 1]:
                buf[i - 1] = f"{buf[i - 1]}{buf[i]}"
                buf[i] = ""
        merged.append(buf)

    keep_cols = [
        col_idx
        for col_idx in range(len(merged[0]))
        if any(r[col_idx] for r in merged)
    ]
    if not keep_cols:
        return []

    cleaned = [
        [r[col] for col in keep_cols]
        for r in merged
        if any(r[col] for col in keep_cols)
    ]
    if not cleaned or len(cleaned[0]) <= 1:
        return cleaned

    # Collapse columns carrying zero independent data (identical to right/left neighbor or blank).
    width = len(cleaned[0])
    drop_cols: set[int] = set()
    for c in range(width):
        if c + 1 < width and all(r[c] == "" or r[c] == r[c + 1] for r in cleaned):
            drop_cols.add(c)
        elif c > 0 and (c - 1) not in drop_cols and all(
            r[c] == "" or r[c] == r[c - 1] for r in cleaned
        ):
            drop_cols.add(c)

    final_cols = [c for c in range(width) if c not in drop_cols]
    if not final_cols:
        final_cols = [0]
    return [[r[c] for c in final_cols] for r in cleaned]


def _is_standalone_unit_note_row(row: list[str]) -> bool:
    """Return True only when an entire row is a single unit note like '(In millions)'."""
    non_empty = list(dict.fromkeys(cell.strip() for cell in row if cell.strip()))
    return len(non_empty) == 1 and bool(_UNIT_NOTE_ROW_RE.match(non_empty[0]))


def _is_financial_data_row(row: list[str]) -> bool:
    """Return True if a row contains numeric values beyond simple year column headers."""
    for cell in row[1:]:
        cleaned = cell.strip()
        if not cleaned or _YEAR_ONLY_RE.match(cleaned):
            continue
        if _NUMERIC_CELL_RE.match(cleaned) and any(ch.isdigit() for ch in cleaned):
            return True
    return False


def _detect_scale_and_currency(text: str) -> tuple[ScaleUnit, str | None]:
    """Infer numeric scale unit and currency from table caption or header text."""
    scale = ScaleUnit.UNKNOWN
    for pattern, unit in _SCALE_PATTERNS:
        if pattern.search(text):
            scale = unit
            break

    currency: str | None = None
    if "NT$" in text or "NTD" in text or "TWD" in text:
        currency = "TWD"
    elif "$" in text or "USD" in text or "U.S. dollars" in text:
        currency = "USD"
    elif "€" in text or "EUR" in text:
        currency = "EUR"

    return scale, currency


def _split_headers_and_rows(grid: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Separate up to 2 stacked non-numeric header rows from data rows and flatten them."""
    if len(grid) == 1:
        return grid[0], []

    if _is_financial_data_row(grid[0]):
        num_cols = len(grid[0])
        if num_cols == 2:
            return ["Line Item", "Value"], grid
        return ["Line Item"] + [f"Col {i}" for i in range(1, num_cols)], grid

    header_end = 1
    if (
        len(grid) >= 3
        and not _is_financial_data_row(grid[0])
        and not _is_financial_data_row(grid[1])
    ):
        header_end = 2

    header_rows = grid[:header_end]
    data_rows = grid[header_end:]

    num_cols = len(grid[0])
    flat_headers: list[str] = []
    for col in range(num_cols):
        parts: list[str] = []
        for h_row in header_rows:
            val = h_row[col].strip()
            if val and (not parts or val != parts[-1]):
                parts.append(val)
        flat_headers.append(" ".join(parts).strip())

    return flat_headers, data_rows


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


def extract_table(
    table_tag: Tag,
    table_id: str,
    form_type: FormType,
    document_role: DocumentRole = DocumentRole.PRIMARY,
    current_section: CanonicalSection = CanonicalSection.OTHER_EVENT,
    preceding_text: str = "",
) -> TableExtractionResult:
    """Classify an HTML <table> and extract a clean ParsedTable when appropriate."""
    grid = _clean_grid(_table_to_grid(table_tag))
    if not grid:
        return TableExtractionResult(kind="skip")

    joined_rows = [" ".join(c for c in r if c).strip() for r in grid]
    full_text = "\n".join(joined_rows)

    # 1. Table of Contents detection
    toc_hits = sum(1 for r in joined_rows if _TOC_ROW_RE.search(r))
    anchor_hits = len(table_tag.find_all("a", href=re.compile(r"^#")))
    if toc_hits >= 3 or (toc_hits >= 2 and anchor_hits >= 3):
        return TableExtractionResult(kind="skip")

    # 2. Single-section heading wrapper table (e.g., 8-K Item 1.01 table)
    if len(grid) <= 2 and len(grid[0]) <= 3:
        first_line = joined_rows[0]
        if classify_heading(first_line, form_type=form_type, document_role=document_role):
            return TableExtractionResult(kind="heading", heading_text=first_line)

    # 3. Cover-page checkbox/metadata grids or 1-column layout wrappers
    is_cover_non_financial = (
        current_section == CanonicalSection.COVER_AND_TOC
        and not any(_is_financial_data_row(r) for r in grid)
    )
    if (
        _CHECKBOX_RE.search(full_text)
        or is_cover_non_financial
        or len(grid) < 2
        or len(grid[0]) < 2
    ):
        narrative = "\n".join(line for line in joined_rows if line)
        return (
            TableExtractionResult(kind="narrative", narrative_text=narrative)
            if narrative
            else TableExtractionResult(kind="skip")
        )

    # 4. Pull standalone unit-note rows like "(In millions)" into caption/scale_unit
    caption_parts: list[str] = [preceding_text.strip()] if preceding_text.strip() else []
    while len(grid) >= 2 and _is_standalone_unit_note_row(grid[0]):
        note_text = next(c.strip() for c in grid[0] if c.strip())
        caption_parts.append(note_text)
        grid = grid[1:]
        joined_rows = joined_rows[1:]

    if len(grid) < 2 or len(grid[0]) < 2:
        narrative = "\n".join(line for line in joined_rows if line)
        return TableExtractionResult(kind="narrative", narrative_text=narrative)

    caption = " — ".join(dict.fromkeys(p for p in caption_parts if p))
    scale_unit, currency = _detect_scale_and_currency(f"{caption}\n{full_text[:400]}")

    headers, data_rows = _split_headers_and_rows(grid)
    markdown = _render_markdown(headers, data_rows)

    parsed = ParsedTable(
        table_id=table_id,
        caption=caption,
        scale_unit=scale_unit,
        currency=currency,
        headers=headers,
        rows=data_rows,
        markdown=markdown,
        row_count=len(data_rows),
        col_count=len(headers),
    )
    return TableExtractionResult(kind="table", table=parsed)
