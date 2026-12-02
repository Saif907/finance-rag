from ingestion.parsers.section_mapper import (
    classify_heading,
    default_section_for_filing,
    looks_like_toc_line,
)
from ingestion.schemas import CanonicalSection, DocumentRole, FormType


def test_10k_item_mapping_handles_standard_and_combined_headings() -> None:
    m1 = classify_heading("Item 1A. Risk Factors", FormType.FORM_10K)
    assert m1 is not None
    assert m1.canonical_section == CanonicalSection.RISK_FACTORS
    assert m1.item_code == "1A"

    m2 = classify_heading("PART II, ITEM 7. Management's Discussion and Analysis", FormType.FORM_10K)
    assert m2 is not None
    assert m2.canonical_section == CanonicalSection.MDA_OPERATING_REVIEW
    assert m2.item_code == "7"

    m3 = classify_heading("ITEM 1B, 1C. CYBERSECURITY", FormType.FORM_10K)
    assert m3 is not None
    assert m3.canonical_section == CanonicalSection.RISK_FACTORS
    assert m3.item_code == "1B"


def test_20f_item_mapping_handles_subitems() -> None:
    risk = classify_heading("Item 3.D. Risk Factors", FormType.FORM_20F)
    assert risk is not None
    assert risk.canonical_section == CanonicalSection.RISK_FACTORS

    fabs = classify_heading("Item 4.D. Property, Plants and Equipment", FormType.FORM_20F)
    assert fabs is not None
    assert fabs.canonical_section == CanonicalSection.PROPERTIES_AND_FABS

    mda = classify_heading("Item 5. Operating and Financial Review and Prospects", FormType.FORM_20F)
    assert mda is not None
    assert mda.canonical_section == CanonicalSection.MDA_OPERATING_REVIEW

    fin = classify_heading("Item 18. Financial Statements", FormType.FORM_20F)
    assert fin is not None
    assert fin.canonical_section == CanonicalSection.FINANCIAL_STATEMENTS


def test_8k_and_6k_and_exhibit_mapping() -> None:
    ma = classify_heading("Item 1.01 Entry into a Material Definitive Agreement.", FormType.FORM_8K)
    assert ma is not None
    assert ma.canonical_section == CanonicalSection.MA_TRANSACTION

    exec_chg = classify_heading("Item 5.02 Departure of Directors or Certain Officers", FormType.FORM_8K)
    assert exec_chg is not None
    assert exec_chg.canonical_section == CanonicalSection.EXECUTIVE_CHANGE

    ex99 = classify_heading(
        "NVIDIA Announces Financial Results for Third Quarter Fiscal 2027",
        FormType.FORM_8K,
        document_role=DocumentRole.EXHIBIT_99_1,
    )
    assert ex99 is not None
    assert ex99.canonical_section == CanonicalSection.EARNINGS_RELEASE

    tsm_6k = classify_heading("TSMC January 2025 Monthly Net Revenue Report", FormType.FORM_6K)
    assert tsm_6k is not None
    assert tsm_6k.canonical_section == CanonicalSection.MONTHLY_REVENUE


def test_rejects_toc_lines_prose_references_and_long_paragraphs() -> None:
    assert looks_like_toc_line("Item 1A. Risk Factors 20") is True
    assert classify_heading("Item 1A. Risk Factors 20", FormType.FORM_10K) is None
    assert classify_heading("Item 8 of this Form 10-K contains the financial statements.", FormType.FORM_10K) is None

    long_text = "Item 7 " + ("revenue growth " * 20)
    assert classify_heading(long_text, FormType.FORM_10K) is None


def test_default_section_for_filing() -> None:
    assert default_section_for_filing(FormType.FORM_10K) == CanonicalSection.COVER_AND_TOC
    assert (
        default_section_for_filing(FormType.FORM_8K, DocumentRole.EXHIBIT_99_1, ["2.02", "9.01"])
        == CanonicalSection.EARNINGS_RELEASE
    )
    assert (
        default_section_for_filing(FormType.FORM_8K, DocumentRole.PRIMARY, ["1.01"])
        == CanonicalSection.MA_TRANSACTION
    )