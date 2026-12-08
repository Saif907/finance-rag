from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from bs4 import BeautifulSoup, NavigableString, Tag

from ingestion.parsers.section_mapper import classify_heading, default_section_for_filing
from ingestion.parsers.table_extractor import extract_table
from ingestion.schemas import (
    ChunkType,
    DocumentBlock,
    DocumentRole,
    FormType,
)

_REMOVE_TAGS = (
    "ix:header",
    "ix:hidden",
    "ix:references",
    "ix:resources",
    "script",
    "style",
    "noscript",
    "svg",
    "img",
)
_UNWRAP_IX_TAGS = ("ix:nonfraction", "ix:nonnumeric", "ix:continuation", "ix:footnote")
_HIDDEN_STYLE_RE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)

_BLOCK_CONTAINERS = frozenset(
    {"div", "section", "article", "main", "body", "ul", "ol", "td", "th"}
)
_LEAF_TEXT_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre"})
_BLOCK_DESCENDANT_SELECTOR = (
    "p",
    "div",
    "table",
    "ul",
    "ol",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
)

_TOC_LINK_RE = re.compile(
    r"^(?:table\s+of\s+contents|back\s+to\s+(?:table\s+of\s+)?contents|index(?:\s+to\s+financial\s+statements)?)$",
    re.IGNORECASE,
)
_PAGE_NUMBER_RE = re.compile(
    r"^(?:[-–—\s]*\d{1,4}[-–—\s]*|page\s+\d+\s*(?:of\s+\d+)?|f-\d{1,3})$",
    re.IGNORECASE,
)
_DECORATIVE_RULE_RE = re.compile(r"^[\s_\-=*•·.]+$")
_CAPTION_HINT_RE = re.compile(
    r"(?:\bin\s+(?:thousands|millions|billions)|table\s+of|consolidated\s+statements|summary\s+of|revenue\s+by)",
    re.IGNORECASE,
)


def _clean_dom(soup: BeautifulSoup) -> Tag:
    """Strip hidden iXBRL/script/CSS nodes and unwrap visible inline XBRL tags."""
    for tag in soup.find_all(_REMOVE_TAGS):
        if isinstance(tag, Tag) and tag.parent is not None:
            tag.decompose()

    for hidden in soup.find_all(style=_HIDDEN_STYLE_RE):
        if isinstance(hidden, Tag) and hidden.parent is not None:
            hidden.decompose()

    for ix_tag in soup.find_all(_UNWRAP_IX_TAGS):
        if isinstance(ix_tag, Tag) and ix_tag.parent is not None:
            ix_tag.unwrap()

    return soup.body if soup.body is not None else soup


def _extract_inline_text(node: Tag) -> str:
    """Extract clean text from a block tag without splitting inline kerning <span>s."""
    parts: list[str] = []
    for desc in node.descendants:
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


def _is_boilerplate_line(text: str) -> bool:
    """Return True if a line is a running page number, ToC back-link, or divider rule."""
    if not text:
        return True
    if _DECORATIVE_RULE_RE.match(text):
        return True
    if len(text) <= 45 and (_TOC_LINK_RE.match(text) or _PAGE_NUMBER_RE.match(text)):
        return True
    return False


def _has_block_children(tag: Tag) -> bool:
    """Return True if tag contains nested block-level HTML descendants."""
    return tag.find(_BLOCK_DESCENDANT_SELECTOR) is not None


def _iter_flow_elements(node: Tag) -> Iterator[Tag | str]:
    """Yield leaf text blocks, bare inline runs, and leaf <table>s in exact document order."""
    for child in node.children:
        if isinstance(child, NavigableString):
            txt = re.sub(r"\s+", " ", str(child).replace("\xa0", " ")).strip()
            if txt:
                yield txt
            continue

        if not isinstance(child, Tag):
            continue

        name = (child.name or "").lower()
        if name == "table":
            if child.find("table") is not None:
                for tr in child.find_all("tr", recursive=False) or child.find_all("tr"):
                    if tr.find_parent("table") == child:
                        for cell in tr.find_all(["td", "th"], recursive=False):
                            yield from _iter_flow_elements(cell)
            else:
                yield child
            continue

        if name in _LEAF_TEXT_TAGS:
            if child.find("table") is not None:
                yield from _iter_flow_elements(child)
            else:
                yield child
            continue

        if name in _BLOCK_CONTAINERS:
            if _has_block_children(child):
                yield from _iter_flow_elements(child)
            else:
                yield child
            continue

        if _has_block_children(child):
            yield from _iter_flow_elements(child)
        else:
            txt = _extract_inline_text(child)
            if txt:
                yield txt


def parse_html_blocks(
    html_text: str,
    form_type: FormType,
    document_role: DocumentRole = DocumentRole.PRIMARY,
    filing_items: Sequence[str] = (),
) -> list[DocumentBlock]:
    """Parse an SEC HTML/iXBRL document into ordered, section-tagged DocumentBlocks."""
    soup = BeautifulSoup(
        html_text.encode("utf-8"),
        "lxml",
        from_encoding="utf-8",
    )
    root = _clean_dom(soup)

    current_section = default_section_for_filing(
        form_type=form_type,
        document_role=document_role,
        filing_items=filing_items,
    )
    current_raw_title = current_section.value.replace("_", " ").title()

    blocks: list[DocumentBlock] = []
    table_counter = 0
    last_short_text = ""

    def _append_narrative(text: str) -> None:
        nonlocal current_section, current_raw_title, last_short_text
        if _is_boilerplate_line(text):
            return

        heading = classify_heading(text, form_type=form_type, document_role=document_role)
        if heading is not None:
            current_section = heading.canonical_section
            current_raw_title = heading.raw_title
            last_short_text = ""
            if heading.match_source == "item":
                return

        if len(text) <= 180 and _CAPTION_HINT_RE.search(text):
            last_short_text = text
        elif len(text) > 180:
            last_short_text = ""

        blocks.append(
            DocumentBlock(
                block_index=len(blocks),
                block_type=ChunkType.NARRATIVE,
                canonical_section=current_section,
                raw_section_title=current_raw_title,
                text=text,
            )
        )

    for item in _iter_flow_elements(root):
        if isinstance(item, str):
            _append_narrative(item)
            continue

        if (item.name or "").lower() == "table":
            table_counter += 1
            result = extract_table(
                table_tag=item,
                table_id=f"tbl-{table_counter:04d}",
                form_type=form_type,
                document_role=document_role,
                current_section=current_section,
                preceding_text=last_short_text,
            )
            last_short_text = ""

            if result.kind == "skip":
                continue
            if result.kind == "heading" and result.heading_text:
                heading = classify_heading(
                    result.heading_text,
                    form_type=form_type,
                    document_role=document_role,
                )
                if heading is not None:
                    current_section = heading.canonical_section
                    current_raw_title = heading.raw_title
                continue
            if result.kind == "narrative" and result.narrative_text:
                for line in result.narrative_text.splitlines():
                    _append_narrative(line.strip())
                continue
            if result.kind == "table" and result.table is not None:
                blocks.append(
                    DocumentBlock(
                        block_index=len(blocks),
                        block_type=ChunkType.TABLE,
                        canonical_section=current_section,
                        raw_section_title=current_raw_title,
                        text=result.table.markdown,
                        table=result.table,
                    )
                )
            continue

        text = _extract_inline_text(item)
        _append_narrative(text)

    return blocks
