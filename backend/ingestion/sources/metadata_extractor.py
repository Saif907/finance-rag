from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag

from ingestion.schemas import (
    DocumentRole,
    FilingMetadata,
    FormType,
    format_accession_number,
    normalize_cik,
)

_EDGAR_URL_RE = re.compile(
    r"https?://(?:www\.)?sec\.gov/Archives/edgar/data/(\d+)/(\d{18})/([^\s\"'<>]+)",
    re.IGNORECASE,
)
_DEI_NAME_RE = re.compile(r"^dei:", re.IGNORECASE)
_FORM_TEXT_RE = re.compile(
    r"\bFORM\s+(10-K(?:/A)?|20-F(?:/A)?|8-K(?:/A)?|6-K(?:/A)?)\b",
    re.IGNORECASE,
)
_FORM_FILENAME_RE = re.compile(
    r"(?:^|[_-])(10k|10-k|20f|20-f|8k|8-k|6k|6-k)(?:[_-]|$)",
    re.IGNORECASE,
)
_ITEM_8K_RE = re.compile(r"(?:^|\n|\s)Item\s+(\d+\.\d{2})\b", re.IGNORECASE)
_EX_99_1_RE = re.compile(r"(?:ex(?:hibit)?[-_.]?99[-_.]?1|99[-_.]?1)", re.IGNORECASE)
_EX_99_2_RE = re.compile(r"(?:ex(?:hibit)?[-_.]?99[-_.]?2|99[-_.]?2)", re.IGNORECASE)
_EX_OTHER_RE = re.compile(r"(?:^|[_-])ex(?:hibit)?[-_.]?\d+", re.IGNORECASE)
_IGNORED_PARENTS = frozenset({"ix:header", "ix:hidden", "script", "style"})
_FILENAME_DATE_RE = re.compile(
    r"(?<!\d)(20\d{2})[_-]?(0[1-9]|1[0-2])[_-]?(0[1-9]|[12]\d|3[01])(?!\d)"
)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%b. %d, %Y",
    "%Y%m%d",
    "%m/%d/%Y",
)


def build_soup(html_text: str) -> BeautifulSoup:
    """Parse decoded HTML text into BeautifulSoup without lxml <meta> charset truncation."""
    return BeautifulSoup(
        html_text.encode("utf-8"),
        "lxml",
        from_encoding="utf-8",
    )


def compute_sha256(content: str | bytes) -> str:
    """Compute a lowercase hex SHA-256 digest for string or byte content."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


def parse_flexible_date(raw_value: str | None) -> date | None:
    """Parse common SEC date string formats into a date, returning None if unparseable."""
    if not raw_value:
        return None
    cleaned = re.sub(r"\s+", " ", raw_value.replace("\xa0", " ")).strip()
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _extract_context_end_date(soup: BeautifulSoup) -> date | None:
    """Fallback: read <xbrli:enddate> or <xbrli:instant> from the DEI context."""
    dei_doc = soup.find(
        attrs={"name": re.compile(r"^dei:(?:DocumentType|EntityCentralIndexKey)$", re.I)}
    )
    ctx_id = str(dei_doc.get("contextref", "")).strip() if isinstance(dei_doc, Tag) else ""
    ctx_tag = soup.find(id=ctx_id) if ctx_id else soup.find(re.compile(r"context$", re.I))
    if not isinstance(ctx_tag, Tag):
        return None
    for tag_re in (re.compile(r"enddate$", re.I), re.compile(r"instant$", re.I)):
        node = ctx_tag.find(tag_re)
        if node:
            parsed = parse_flexible_date(node.get_text(strip=True))
            if parsed is not None:
                return parsed
    return None


def _extract_filename_date(source_path: Path) -> date | None:
    """Fallback: parse YYYYMMDD or YYYY-MM-DD from filing filename when iXBRL dates are absent."""
    match = _FILENAME_DATE_RE.search(source_path.stem)
    if not match:
        return None
    return parse_flexible_date(f"{match.group(1)}-{match.group(2)}-{match.group(3)}")


def _extract_edgar_url_info(html_head: str) -> dict[str, str]:
    """Extract source_url, cik, and accession_number from an EDGAR archive URL comment."""
    match = _EDGAR_URL_RE.search(html_head)
    if not match:
        return {}
    raw_cik, raw_accession, _doc_name = match.groups()
    return {
        "source_url": match.group(0),
        "cik": normalize_cik(raw_cik),
        "accession_number": format_accession_number(raw_accession),
    }


def _extract_dei_tags(soup: BeautifulSoup) -> dict[str, str]:
    """Collect first non-empty text value for every iXBRL dei:* tag (case-insensitive)."""
    dei_map: dict[str, str] = {}
    for tag in soup.find_all(attrs={"name": _DEI_NAME_RE}):
        if not isinstance(tag, Tag):
            continue
        attr_name = str(tag.get("name", "")).strip().lower()
        if not attr_name or attr_name in dei_map:
            continue
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if text:
            dei_map[attr_name] = text
    return dei_map


def _is_hidden_node(tag: Tag) -> bool:
    """Return True if a tag resides inside non-visible metadata/script/style blocks."""
    for parent in tag.parents:
        if parent.name and parent.name.lower() in _IGNORED_PARENTS:
            return True
    return False


def _extract_visible_text_head(soup: BeautifulSoup, max_chars: int = 40_000) -> str:
    """Extract leading visible text from the document body without mutating soup."""
    root = soup.body or soup
    chunks: list[str] = []
    total = 0

    for text_node in root.find_all(string=True):
        parent = text_node.parent
        if isinstance(parent, Tag) and (
            (parent.name and parent.name.lower() in _IGNORED_PARENTS)
            or _is_hidden_node(parent)
        ):
            continue
        cleaned = re.sub(r"\s+", " ", str(text_node).replace("\xa0", " ")).strip()
        if not cleaned:
            continue
        chunks.append(cleaned)
        total += len(cleaned) + 1
        if total >= max_chars:
            break

    return "\n".join(chunks)[:max_chars]


def _infer_document_role(source_path: Path, overrides: dict[str, Any]) -> DocumentRole:
    """Determine whether a file is a primary filing or an attached exhibit."""
    raw_role = overrides.get("document_role")
    if isinstance(raw_role, DocumentRole):
        return raw_role
    if isinstance(raw_role, str) and raw_role in DocumentRole._value2member_map_:
        return DocumentRole(raw_role)

    stem = source_path.stem
    if _EX_99_1_RE.search(stem):
        return DocumentRole.EXHIBIT_99_1
    if _EX_99_2_RE.search(stem):
        return DocumentRole.EXHIBIT_99_2
    if _EX_OTHER_RE.search(stem):
        return DocumentRole.EXHIBIT_OTHER
    return DocumentRole.PRIMARY


def _infer_ticker(
    dei_map: dict[str, str],
    source_path: Path,
    overrides: dict[str, Any],
) -> str:
    """Resolve issuer ticker from overrides, dei:TradingSymbol, parent directory, or filename."""
    if overrides.get("ticker"):
        return str(overrides["ticker"]).strip().upper()
    if dei_map.get("dei:tradingsymbol"):
        first_symbol = re.split(r"[\s,;]+", dei_map["dei:tradingsymbol"])[0]
        if first_symbol:
            return first_symbol.upper()

    parent_name = source_path.parent.name.strip()
    if parent_name and parent_name.lower() not in {"data", "raw", "filings", "."}:
        return parent_name.upper()

    stem_token = source_path.stem.split("_")[0].split("-")[0]
    return stem_token.upper() or "UNKNOWN"


def _infer_form_type(
    dei_map: dict[str, str],
    soup: BeautifulSoup,
    visible_head: str,
    source_path: Path,
    overrides: dict[str, Any],
) -> tuple[FormType, bool]:
    """Resolve SEC FormType and amendment status across iXBRL, cover text, and filename."""
    if overrides.get("form_type"):
        form, is_amend = FormType.from_raw(str(overrides["form_type"]))
        return form, bool(overrides.get("is_amendment", is_amend))

    dei_form = dei_map.get("dei:documenttype")
    if dei_form:
        try:
            form, is_amend = FormType.from_raw(dei_form)
            amend_flag = dei_map.get("dei:amendmentflag", "").lower() == "true"
            return form, is_amend or amend_flag
        except ValueError:
            pass

    title_text = soup.title.get_text(" ", strip=True) if soup.title else ""
    for candidate in (title_text, visible_head[:8000]):
        match = _FORM_TEXT_RE.search(candidate)
        if match:
            return FormType.from_raw(match.group(1))

    file_match = _FORM_FILENAME_RE.search(source_path.stem)
    if file_match:
        return FormType.from_raw(file_match.group(1))

    raise ValueError(f"Unable to determine SEC FormType for '{source_path}'.")


def _extract_8k_items(
    visible_head: str,
    form_type: FormType,
    overrides: dict[str, Any],
) -> list[str]:
    """Extract deduplicated Form 8-K item codes (e.g., '1.01', '2.02', '5.02') in order."""
    if overrides.get("items"):
        return list(
            dict.fromkeys(str(i).strip() for i in overrides["items"] if str(i).strip())
        )
    if form_type != FormType.FORM_8K:
        return []

    seen: dict[str, None] = {}
    for match in _ITEM_8K_RE.finditer(visible_head):
        seen[match.group(1)] = None
    return list(seen.keys())


def _safe_int(raw_value: str | None) -> int | None:
    """Parse an integer if valid, otherwise return None."""
    if not raw_value:
        return None
    digits = raw_value.strip()
    return int(digits) if digits.isdigit() else None


def extract_filing_metadata(
    html_text: str,
    source_path: Path,
    sha256: str | None = None,
    soup: BeautifulSoup | None = None,
    overrides: dict[str, Any] | None = None,
) -> FilingMetadata:
    """Extract normalized FilingMetadata from an SEC HTML/iXBRL filing without hardcoding."""
    opts = overrides or {}
    digest = sha256 or compute_sha256(html_text)
    parsed_soup = soup or build_soup(html_text)

    url_info = _extract_edgar_url_info(html_text[:8192])
    dei_map = _extract_dei_tags(parsed_soup)
    visible_head = _extract_visible_text_head(parsed_soup)

    ticker = _infer_ticker(dei_map, source_path, opts)
    form_type, is_amendment = _infer_form_type(
        dei_map, parsed_soup, visible_head, source_path, opts
    )
    document_role = _infer_document_role(source_path, opts)

    cik = opts.get("cik") or dei_map.get("dei:entitycentralindexkey") or url_info.get("cik")
    accession = opts.get("accession_number") or url_info.get("accession_number")
    company_name = (
        opts.get("company_name")
        or dei_map.get("dei:entityregistrantname")
        or ticker
    )
    period_of_report = (
        opts.get("period_of_report")
        or parse_flexible_date(dei_map.get("dei:documentperiodenddate"))
        or _extract_context_end_date(parsed_soup)
        or _extract_filename_date(source_path)
    )
    filing_date = opts.get("filing_date")
    fiscal_year = opts.get("fiscal_year") or _safe_int(
        dei_map.get("dei:documentfiscalyearfocus")
    )
    if fiscal_year is None and period_of_report is not None:
        fiscal_year = period_of_report.year

    fiscal_period = opts.get("fiscal_period") or dei_map.get("dei:documentfiscalperiodfocus")
    items = _extract_8k_items(visible_head, form_type, opts)

    form_slug = form_type.value.lower().replace("-", "")
    document_key = (
        opts.get("document_key")
        or accession
        or f"{ticker.lower()}_{form_slug}_{digest[:12]}"
    )

    return FilingMetadata(
        ticker=ticker,
        cik=cik,
        company_name=str(company_name).strip(),
        form_type=form_type,
        is_amendment=is_amendment,
        accession_number=accession,
        document_key=document_key,
        document_role=document_role,
        source_file=source_path.as_posix(),
        source_url=opts.get("source_url") or url_info.get("source_url"),
        filing_date=filing_date,
        period_of_report=period_of_report,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        items=items,
        sha256=digest,
    )
