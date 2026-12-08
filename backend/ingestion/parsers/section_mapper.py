from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ingestion.schemas import CanonicalSection, DocumentRole, FormType 

_MAX_HEADING_LENGTH = 180

_ITEM_HEADING_RE = re.compile(
    r"^\s*(?:PART\s+[IVX]+\s*[-—:.,]?\s*)?"
    r"ITEM\s+(\d+[A-Z]?(?:\.(?:\d{1,2}[A-Z]?|[A-Z](?=\b|\s|\.)))?)"
    r"(?:\s*,\s*\d+[A-Z]?)*"
    r"\b[.\s:—-]*(.*)$",
    re.IGNORECASE,
)

# Reject prose cross-references like "Item 1A of this Form 10-K..."
_PROSE_CONTINUATION_RE = re.compile(
    r"^(?:of\s+this|in\s+this|above|below|hereof|thereto|is\s+hereby|are\s+incorporated|requires)\b",
    re.IGNORECASE,
)

# Detect Table of Contents lines ending in a page number (e.g., "Risk Factors 20" or "Business .... 3")
_TOC_TRAILING_PAGE_RE = re.compile(r"(?:\.{2,}|\s)\s*\d{1,3}\s*$")

_FORM_10K_ITEM_MAP: dict[str, CanonicalSection] = {
    "1": CanonicalSection.BUSINESS_OVERVIEW,
    "1A": CanonicalSection.RISK_FACTORS,
    "1B": CanonicalSection.RISK_FACTORS,
    "1C": CanonicalSection.RISK_FACTORS,
    "2": CanonicalSection.PROPERTIES_AND_FABS,
    "3": CanonicalSection.LEGAL_PROCEEDINGS,
    "4": CanonicalSection.OTHER_EVENT,
    "5": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "6": CanonicalSection.OTHER_EVENT,
    "7": CanonicalSection.MDA_OPERATING_REVIEW,
    "7A": CanonicalSection.MARKET_RISK,
    "8": CanonicalSection.FINANCIAL_STATEMENTS,
    "9": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "9A": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "9B": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "9C": CanonicalSection.OTHER_EVENT,
    "10": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "11": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "12": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "13": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "14": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "15": CanonicalSection.OTHER_EVENT,
    "16": CanonicalSection.OTHER_EVENT,
}

_FORM_20F_ITEM_MAP: dict[str, CanonicalSection] = {
    "1": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "2": CanonicalSection.OTHER_EVENT,
    "3": CanonicalSection.RISK_FACTORS,
    "3.D": CanonicalSection.RISK_FACTORS,
    "4": CanonicalSection.BUSINESS_OVERVIEW,
    "4.A": CanonicalSection.BUSINESS_OVERVIEW,
    "4.B": CanonicalSection.BUSINESS_OVERVIEW,
    "4.C": CanonicalSection.BUSINESS_OVERVIEW,
    "4.D": CanonicalSection.PROPERTIES_AND_FABS,
    "5": CanonicalSection.MDA_OPERATING_REVIEW,
    "6": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "7": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "8": CanonicalSection.LEGAL_PROCEEDINGS,
    "9": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "10": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "11": CanonicalSection.MARKET_RISK,
    "12": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "13": CanonicalSection.OTHER_EVENT,
    "14": CanonicalSection.OTHER_EVENT,
    "15": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "16": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16A": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16B": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16C": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16D": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16E": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "16F": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "16G": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16H": CanonicalSection.OTHER_EVENT,
    "16I": CanonicalSection.OTHER_EVENT,
    "16J": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "16K": CanonicalSection.RISK_FACTORS,
    "17": CanonicalSection.FINANCIAL_STATEMENTS,
    "18": CanonicalSection.FINANCIAL_STATEMENTS,
    "19": CanonicalSection.OTHER_EVENT,
}

_FORM_8K_ITEM_MAP: dict[str, CanonicalSection] = {
    "1.01": CanonicalSection.MA_TRANSACTION,
    "1.02": CanonicalSection.MA_TRANSACTION,
    "2.01": CanonicalSection.MA_TRANSACTION,
    "2.02": CanonicalSection.EARNINGS_RELEASE,
    "2.03": CanonicalSection.MDA_OPERATING_REVIEW,
    "2.04": CanonicalSection.MDA_OPERATING_REVIEW,
    "2.05": CanonicalSection.MDA_OPERATING_REVIEW,
    "2.06": CanonicalSection.MDA_OPERATING_REVIEW,
    "3.01": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "3.02": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "3.03": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "4.01": CanonicalSection.CONTROLS_AND_PROCEDURES,
    "4.02": CanonicalSection.FINANCIAL_STATEMENTS,
    "5.01": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "5.02": CanonicalSection.EXECUTIVE_CHANGE,
    "5.03": CanonicalSection.GOVERNANCE_AND_EXECUTIVES,
    "5.07": CanonicalSection.MARKET_AND_SHAREHOLDER,
    "7.01": CanonicalSection.OTHER_EVENT,
    "8.01": CanonicalSection.OTHER_EVENT,
    "9.01": CanonicalSection.OTHER_EVENT,
}

_KEYWORD_RULES: tuple[tuple[re.Pattern[str], CanonicalSection], ...] = (
    (re.compile(r"\bmonthly\s+(?:net\s+)?(?:revenue|sales)\b", re.IGNORECASE), CanonicalSection.MONTHLY_REVENUE),
    (re.compile(r"\b(?:financial\s+results|earnings\s+release|quarterly\s+results|cfo\s+commentary)\b", re.IGNORECASE), CanonicalSection.EARNINGS_RELEASE),
    (re.compile(r"\b(?:acquisition|merger|share\s+purchase\s+agreement|definitive\s+agreement)\b", re.IGNORECASE), CanonicalSection.MA_TRANSACTION),
    (re.compile(r"\b(?:appointment\s+of|departure\s+of|resignation\s+of|chief\s+executive|board\s+of\s+directors)\b", re.IGNORECASE), CanonicalSection.EXECUTIVE_CHANGE),
    (re.compile(r"\brisk\s+factors\b", re.IGNORECASE), CanonicalSection.RISK_FACTORS),
    (re.compile(r"\bmanagement['’]?s\s+discussion\s+and\s+analysis\b", re.IGNORECASE), CanonicalSection.MDA_OPERATING_REVIEW),
    (re.compile(r"\boperating\s+and\s+financial\s+review\b", re.IGNORECASE), CanonicalSection.MDA_OPERATING_REVIEW),
    (re.compile(r"\b(?:consolidated\s+)?(?:financial\s+statements|balance\s+sheets|statements\s+of\s+income)\b", re.IGNORECASE), CanonicalSection.FINANCIAL_STATEMENTS),
    (re.compile(r"\blegal\s+proceedings\b", re.IGNORECASE), CanonicalSection.LEGAL_PROCEEDINGS),
    (re.compile(r"\bcontrols\s+and\s+procedures\b", re.IGNORECASE), CanonicalSection.CONTROLS_AND_PROCEDURES),
)


@dataclass(frozen=True,slots=True)
class SectionMatch:
    """Result of classifying a document heading into a canonical section."""

    canonical_section: CanonicalSection
    raw_title: str
    item_code: str | None = None
    match_source: str = "item" 


def looks_like_toc_line(text: str) -> bool:
    """Return True if a short heading appears to be a Table of Contents row with a page number.""" 

    cleaned = text.strip()
    if not cleaned or len(cleaned) > _MAX_HEADING_LENGTH:    
        return False 
    
    return bool(_TOC_TRAILING_PAGE_RE.search(cleaned))


def _normalize_item_code(raw_code: str) -> str:
    """Normalize extracted item identifier (e.g. '3.d' -> '3.D', '1a' -> '1A')."""

    return raw_code.strip().upper()


def _lookup_item_section(item_code: str, form_type: FormType, title: str) -> CanonicalSection:
    """Resolve an item code to CanonicalSection based on FormType and optional title cues."""
   
    if form_type == FormType.FORM_10K:
        if item_code in _FORM_10K_ITEM_MAP:
            return _FORM_10K_ITEM_MAP[item_code]
    elif form_type == FormType.FORM_20F:
        if item_code in _FORM_20F_ITEM_MAP:
            return _FORM_20F_ITEM_MAP[item_code]
        base_num = item_code.split(".")[0]
        if base_num in _FORM_20F_ITEM_MAP:
            return _FORM_20F_ITEM_MAP[base_num]
    elif form_type == FormType.FORM_8K:
        if item_code in _FORM_8K_ITEM_MAP:
            return _FORM_8K_ITEM_MAP[item_code]

    for pattern, section in _KEYWORD_RULES:
        if pattern.search(title):
            return section
   
    return CanonicalSection.OTHER_EVENT


def default_section_for_filing(
    form_type: FormType,
    document_role: DocumentRole = DocumentRole.PRIMARY,
    filing_items: Sequence[str] = (),
) -> CanonicalSection:
    """Determine the initial CanonicalSection before any explicit section heading is seen."""
    if form_type in (FormType.FORM_10K, FormType.FORM_20F):
        return CanonicalSection.COVER_AND_TOC

    if document_role in (DocumentRole.EXHIBIT_99_1, DocumentRole.EXHIBIT_99_2):
        if "2.02" in filing_items or form_type == FormType.FORM_8K:
            return CanonicalSection.EARNINGS_RELEASE

    for item in filing_items:
        mapped = _FORM_8K_ITEM_MAP.get(item.strip())
        if mapped and mapped != CanonicalSection.OTHER_EVENT:
            return mapped

    return CanonicalSection.COVER_AND_TOC if document_role == DocumentRole.PRIMARY else CanonicalSection.OTHER_EVENT


def classify_heading(
    text: str,
    form_type: FormType,
    document_role: DocumentRole = DocumentRole.PRIMARY,
) -> SectionMatch | None:
    """Classify a candidate heading line into a SectionMatch, or return None if not a heading."""
    cleaned = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    if not cleaned or len(cleaned) > _MAX_HEADING_LENGTH:
        return None
    if looks_like_toc_line(cleaned):
        return None

    item_match = _ITEM_HEADING_RE.match(cleaned)
    if item_match:
        item_code = _normalize_item_code(item_match.group(1))
        trailing_title = item_match.group(2).strip()
        if trailing_title and _PROSE_CONTINUATION_RE.match(trailing_title):
            return None
        section = _lookup_item_section(item_code, form_type, trailing_title)
        return SectionMatch(
            canonical_section=section,
            raw_title=cleaned,
            item_code=item_code,
            match_source="item",
        )

    # Keyword-based heading detection for concise 6-K/Exhibit titles (never prose sentences)
    if (
        (
            form_type in (FormType.FORM_6K, FormType.FORM_8K)
            or document_role != DocumentRole.PRIMARY
        )
        and len(cleaned) <= 100
        and not cleaned.endswith((".", "!", "?"))
    ):
        for pattern, section in _KEYWORD_RULES:
            if pattern.search(cleaned):
                return SectionMatch(
                    canonical_section=section,
                    raw_title=cleaned,
                    item_code=None,
                    match_source="keyword",
                )

    return None