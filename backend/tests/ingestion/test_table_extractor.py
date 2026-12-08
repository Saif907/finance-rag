from bs4 import BeautifulSoup, Tag

from ingestion.parsers.table_extractor import extract_table
from ingestion.schemas import CanonicalSection, FormType, ScaleUnit


def _first_table(html: str) -> Tag:
    tag = BeautifulSoup(html, "lxml").find("table")
    assert isinstance(tag, Tag)
    return tag


def test_extracts_financial_table_with_colspan_headers_and_currency() -> None:
    html = """
    <table>
      <tr><td colspan="5">(In millions, except per share amounts)</td></tr>
      <tr>
        <td>Year Ended June 30,</td>
        <td colspan="2">2024</td>
        <td colspan="2">2023</td>
      </tr>
      <tr>
        <td>Revenue</td>
        <td>$</td><td>247,442</td>
        <td>$</td><td>219,790</td>
      </tr>
      <tr>
        <td>Operating loss</td>
        <td>(</td><td>1,362 )</td>
        <td>(</td><td>900 )</td>
      </tr>
    </table>
    """
    res = extract_table(
        _first_table(html),
        table_id="tbl-0001",
        form_type=FormType.FORM_10K,
        current_section=CanonicalSection.FINANCIAL_STATEMENTS,
    )
    assert res.kind == "table"
    assert res.table is not None
    assert res.table.scale_unit == ScaleUnit.MILLIONS
    assert res.table.currency == "USD"
    assert res.table.headers == ["Year Ended June 30,", "2024", "2023"]
    assert res.table.rows == [
        ["Revenue", "$247,442", "$219,790"],
        ["Operating loss", "(1,362)", "(900)"],
    ]


def test_keeps_mixed_unit_note_header_row_with_column_labels() -> None:
    html = """
    <table>
      <tr>
        <td>(In millions, except average life)</td>
        <td>Amount</td>
        <td>Weighted Average Life</td>
      </tr>
      <tr>
        <td>Marketing-related</td>
        <td>$11,619</td>
        <td>24 years</td>
      </tr>
      <tr>
        <td>Technology-based</td>
        <td>9,689</td>
        <td>4 years</td>
      </tr>
    </table>
    """
    res = extract_table(
        _first_table(html),
        table_id="tbl-0002",
        form_type=FormType.FORM_10K,
        current_section=CanonicalSection.FINANCIAL_STATEMENTS,
    )
    assert res.kind == "table"
    assert res.table is not None
    assert res.table.scale_unit == ScaleUnit.MILLIONS
    assert res.table.headers == [
        "(In millions, except average life)",
        "Amount",
        "Weighted Average Life",
    ]
    assert res.table.rows[0] == ["Marketing-related", "$11,619", "24 years"]


def test_collapses_body_colspan_without_repeating_label() -> None:
    html = """
    <table>
      <tr><td colspan="4">(In millions)</td><td></td></tr>
      <tr><td colspan="4">Cash and cash equivalents</td><td>$12,976</td></tr>
      <tr><td colspan="4">Goodwill</td><td>50,969</td></tr>
    </table>
    """
    res = extract_table(
        _first_table(html),
        table_id="tbl-0003",
        form_type=FormType.FORM_10K,
        current_section=CanonicalSection.FINANCIAL_STATEMENTS,
    )
    assert res.kind == "table"
    assert res.table is not None
    assert res.table.col_count == 2
    assert res.table.rows == [
        ["Cash and cash equivalents", "$12,976"],
        ["Goodwill", "50,969"],
    ]


def test_skips_toc_table_and_detects_8k_heading_table() -> None:
    toc_html = """
    <table>
      <tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
      <tr><td>Item 1A.</td><td>Risk Factors</td><td>20</td></tr>
      <tr><td>Item 7.</td><td>MD&amp;A</td><td>38</td></tr>
    </table>
    """
    assert extract_table(_first_table(toc_html), "t1", FormType.FORM_10K).kind == "skip"

    heading_html = """
    <table>
      <tr><td>Item 1.01</td><td>Entry into a Material Definitive Agreement.</td></tr>
    </table>
    """
    res = extract_table(_first_table(heading_html), "t2", FormType.FORM_8K)
    assert res.kind == "heading"
    assert "Item 1.01" in (res.heading_text or "")


def test_checkbox_and_cover_non_financial_tables_emit_narrative() -> None:
    checkbox_html = """
    <table>
      <tr><td>☐</td><td>Transition Report Pursuant to Section 13</td></tr>
      <tr><td>☒</td><td>Annual Report Pursuant to Section 13</td></tr>
    </table>
    """
    assert extract_table(_first_table(checkbox_html), "t3", FormType.FORM_10K).kind == "narrative"

    cover_grid_html = """
    <table>
      <tr><td>Washington</td><td>91-1144442</td></tr>
      <tr><td>(STATE OF INCORPORATION)</td><td>(I.R.S. ID)</td></tr>
    </table>
    """
    res = extract_table(
        _first_table(cover_grid_html),
        "t4",
        FormType.FORM_10K,
        current_section=CanonicalSection.COVER_AND_TOC,
    )
    assert res.kind == "narrative"
    assert "Washington 91-1144442" in (res.narrative_text or "")
