from __future__ import annotations

from enum import StrEnum


class FormType(StrEnum):
    """Supported SEC filing form types across corporate filings."""

    FORM_10K = "10-K"
    FORM_20F = "20-F"
    FORM_8K = "8-K"
    FORM_6K = "6-K"

    @classmethod
    def from_raw(cls, raw_form: str) -> tuple[FormType, bool]:
        """Normalize a raw SEC form string (including '/A' amendments) to (FormType, is_amendment)."""
        cleaned = raw_form.strip().upper().replace("FORM ", "")
        is_amendment = cleaned.endswith("/A")
        base = cleaned[:-2] if is_amendment else cleaned
        mapping = {
            "10-K": cls.FORM_10K,
            "10K": cls.FORM_10K,
            "20-F": cls.FORM_20F,
            "20F": cls.FORM_20F,
            "8-K": cls.FORM_8K,
            "8K": cls.FORM_8K,
            "6-K": cls.FORM_6K,
            "6K": cls.FORM_6K,
        }
        if base not in mapping:
            raise ValueError(f"Unsupported SEC form type: '{raw_form}'.")
        return mapping[base], is_amendment


class DocumentRole(StrEnum):
    """Role of an HTML document within an SEC filing submission."""

    PRIMARY = "primary"
    EXHIBIT_99_1 = "EX-99.1"
    EXHIBIT_99_2 = "EX-99.2"
    EXHIBIT_OTHER = "exhibit_other"


class CanonicalSection(StrEnum):
    """Unified section taxonomy normalizing 10-K, 20-F, 8-K, and 6-K structures."""

    COVER_AND_TOC = "cover_and_toc"
    BUSINESS_OVERVIEW = "business_overview"
    RISK_FACTORS = "risk_factors"
    PROPERTIES_AND_FABS = "properties_and_fabs"
    LEGAL_PROCEEDINGS = "legal_proceedings"
    MARKET_AND_SHAREHOLDER = "market_and_shareholder"
    MDA_OPERATING_REVIEW = "mda_operating_review"
    MARKET_RISK = "market_risk"
    FINANCIAL_STATEMENTS = "financial_statements"
    CONTROLS_AND_PROCEDURES = "controls_and_procedures"
    GOVERNANCE_AND_EXECUTIVES = "governance_and_executives"
    EARNINGS_RELEASE = "earnings_release"
    EXECUTIVE_CHANGE = "executive_change"
    MA_TRANSACTION = "ma_transaction"
    MONTHLY_REVENUE = "monthly_revenue"
    OTHER_EVENT = "other_event"


class ScaleUnit(StrEnum):
    """Numeric scale inferred from financial table headers or surrounding notes."""

    ONES = "ones"
    THOUSANDS = "thousands"
    MILLIONS = "millions"
    BILLIONS = "billions"
    PERCENT = "percent"
    UNKNOWN = "unknown"


class ChunkType(StrEnum):
    """Granularity type of an extracted block or indexed chunk."""

    NARRATIVE = "narrative"
    TABLE = "table"