from datetime import date
from pathlib import Path

import pytest

from ingestion.schemas import DocumentRole, FormType
from ingestion.sources import (
    decode_html_bytes,
    discover_filing_paths,
    extract_filing_metadata,
    load_local_filing,
    parse_flexible_date,
)


def test_parse_flexible_date_supports_common_sec_formats() -> None:
    assert parse_flexible_date("2024-06-30") == date(2024, 6, 30)
    assert parse_flexible_date("December 28, 2024") == date(2024, 12, 28)
    assert parse_flexible_date("June 30 , 2025") == date(2025, 6, 30)
    assert parse_flexible_date("January\xa026 , 2025") == date(2025, 1, 26)
    assert parse_flexible_date("Sep. 13, 2020") == date(2020, 9, 13)
    assert parse_flexible_date("20250126") == date(2025, 1, 26)
    assert parse_flexible_date("not-a-date") is None


def test_extract_metadata_falls_back_to_xbrli_context_and_filename_date() -> None:
    html_ctx = """
    <html><body>
      <ix:header>
        <ix:hidden>
          <ix:nonnumeric contextref="c-1" name="dei:DocumentType">10-K</ix:nonnumeric>
          <ix:nonnumeric contextref="c-1" name="dei:EntityCentralIndexKey">0001045810</ix:nonnumeric>
        </ix:hidden>
        <ix:resources>
          <xbrli:context id="c-1"><xbrli:period><xbrli:enddate>2025-01-26</xbrli:enddate></xbrli:period></xbrli:context>
        </ix:resources>
      </ix:header>
    </body></html>
    """
    meta_ctx = extract_filing_metadata(html_ctx, Path("data/NVDA/nvda_10k.htm"))
    assert meta_ctx.period_of_report == date(2025, 1, 26)

    html_plain = "<html><body><p>Form 6-K Monthly Revenue</p></body></html>"
    meta_fname = extract_filing_metadata(html_plain, Path("data/TSMC/TSMC_6K_2026_10_15.htm"))
    assert meta_fname.period_of_report == date(2026, 10, 15)


def test_extract_metadata_from_ixbrl_hidden_and_visible_tags() -> None:
    html = """
    <!-- saved from url=(0080)https://www.sec.gov/Archives/edgar/data/2488/000000248825000012/amd-20241228.htm -->
    <html>
      <body>
        <div style="display:none">
          <ix:header><ix:hidden>
            <ix:nonnumeric name="dei:EntityCentralIndexKey">0000002488</ix:nonnumeric>
            <ix:nonnumeric name="dei:AmendmentFlag">false</ix:nonnumeric>
            <ix:nonnumeric name="dei:DocumentFiscalYearFocus">2024</ix:nonnumeric>
            <ix:nonnumeric name="dei:DocumentFiscalPeriodFocus">FY</ix:nonnumeric>
          </ix:hidden></ix:header>
        </div>
        <p>FORM <ix:nonnumeric name="dei:DocumentType">10-K</ix:nonnumeric></p>
        <p><ix:nonnumeric name="dei:EntityRegistrantName">ADVANCED MICRO DEVICES, INC.</ix:nonnumeric></p>
        <p>Period: <ix:nonnumeric name="dei:DocumentPeriodEndDate">December 28, 2024</ix:nonnumeric></p>
        <p>Symbol: <ix:nonnumeric name="dei:TradingSymbol">AMD</ix:nonnumeric></p>
      </body>
    </html>
    """
    meta = extract_filing_metadata(
        html_text=html,
        source_path=Path("data/AMD/AMD_10K_FY2025.htm"),
    )
    assert meta.ticker == "AMD"
    assert meta.cik == "0000002488"
    assert meta.accession_number == "0000002488-25-000012"
    assert meta.document_key == "0000002488-25-000012"
    assert meta.form_type == FormType.FORM_10K
    assert meta.is_amendment is False
    assert meta.company_name == "ADVANCED MICRO DEVICES, INC."
    assert meta.period_of_report == date(2024, 12, 28)
    assert meta.fiscal_year == 2024
    assert meta.fiscal_period == "FY"
    assert meta.document_role == DocumentRole.PRIMARY


def test_extract_metadata_8k_items_and_exhibit_fallback_without_ixbrl() -> None:
    html_8k = """
    <html>
      <head><title>8-K</title></head>
      <body>
        <p>FORM 8-K</p>
        <p>Item 1.01 Entry into a Material Definitive Agreement.</p>
        <p>Item 9.01 Financial Statements and Exhibits.</p>
      </body>
    </html>
    """
    meta_8k = extract_filing_metadata(
        html_text=html_8k,
        source_path=Path("data/NVDA/NVDA_8K.htm"),
    )
    assert meta_8k.ticker == "NVDA"
    assert meta_8k.form_type == FormType.FORM_8K
    assert meta_8k.items == ["1.01", "9.01"]
    assert meta_8k.accession_number is None
    assert meta_8k.document_key.startswith("nvda_8k_")

    html_exhibit = (
        "<html><head><title>Form 6-K</title></head>"
        "<body><p>Monthly revenue update</p></body></html>"
    )
    meta_ex = extract_filing_metadata(
        html_text=html_exhibit,
        source_path=Path("data/TSM/tsm_6k_ex99_1.htm"),
    )
    assert meta_ex.ticker == "TSM"
    assert meta_ex.form_type == FormType.FORM_6K
    assert meta_ex.document_role == DocumentRole.EXHIBIT_99_1


def test_decode_html_bytes_handles_windows_1252() -> None:
    raw = '<meta charset="windows-1252"><p>Company\u2019s Revenue \u2014 $10B</p>'.encode(
        "cp1252"
    )
    decoded = decode_html_bytes(raw)
    assert "Company’s Revenue — $10B" in decoded


def test_decode_html_bytes_strips_control_chars_on_mixed_bytes() -> None:
    raw = b'<meta charset="utf-8"><p>Section \xa7232.405 \x81 test</p>'
    decoded = decode_html_bytes(raw)
    assert "\x81" not in decoded
    assert "232.405" in decoded


def test_discover_and_load_local_filings_skips_saved_asset_dirs(tmp_path: Path) -> None:
    amd_dir = tmp_path / "AMD"
    amd_dir.mkdir()
    assets_dir = amd_dir / "AMD_10K_FY2025_files"
    assets_dir.mkdir()

    real_file = amd_dir / "AMD_10K_FY2025.htm"
    real_file.write_text(
        "<html><body><p>FORM 10-K</p></body></html>",
        encoding="utf-8",
    )
    ignored_asset = assets_dir / "chart.html"
    ignored_asset.write_text("<html><body>ignore me</body></html>", encoding="utf-8")

    nvda_dir = tmp_path / "NVDA"
    nvda_dir.mkdir()
    nvda_file = nvda_dir / "nvda_8k.htm"
    nvda_file.write_text("<html><body><p>FORM 8-K</p></body></html>", encoding="utf-8")

    all_paths = discover_filing_paths(tmp_path)
    assert all_paths == sorted([real_file, nvda_file])

    amd_only = discover_filing_paths(tmp_path, tickers={"amd"})
    assert amd_only == [real_file]

    loaded = load_local_filing(real_file)
    assert loaded.metadata.ticker == "AMD"
    assert loaded.metadata.form_type == FormType.FORM_10K


def test_discover_and_load_raise_on_missing_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_filing_paths(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        load_local_filing(tmp_path / "missing.htm")
