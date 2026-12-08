from ingestion.parsers import parse_html_blocks
from ingestion.schemas import CanonicalSection, ChunkType, FormType, ScaleUnit


def test_strips_hidden_ixbrl_scripts_and_unwraps_visible_tags() -> None:
    html = """
    <html>
      <body>
        <div style="display:none">
          <ix:header><ix:hidden>
            <ix:nonnumeric name="dei:EntityCentralIndexKey">0000789019</ix:nonnumeric>
            <ix:nonnumeric name="us-gaap:UsefulLife">P2Y</ix:nonnumeric>
          </ix:hidden></ix:header>
        </div>
        <script>window.__secret = "leak";</script>
        <style>.cls { color: red; }</style>
        <div>
          <p><span>ITEM 1. </span><span>B</span><span>USINESS</span></p>
          <p>Cloud revenue reached $<ix:nonfraction name="us-gaap:Revenues">105,000</ix:nonfraction> million.</p>
          <p>Table of Contents</p>
          <p>- 14 -</p>
        </div>
      </body>
    </html>
    """
    blocks = parse_html_blocks(html, form_type=FormType.FORM_10K)
    assert len(blocks) == 1
    assert blocks[0].canonical_section == CanonicalSection.BUSINESS_OVERVIEW
    assert blocks[0].block_type == ChunkType.NARRATIVE
    assert blocks[0].text == "Cloud revenue reached $105,000 million."
    assert "P2Y" not in blocks[0].text
    assert "window.__secret" not in blocks[0].text


def test_handles_div_only_layout_and_table_caption_context() -> None:
    html = """
    <html>
      <body>
        <div>
          <div>ITEM 8. FINANCIAL STATEMENTS</div>
          <div>(In millions, except per share data)</div>
          <table>
            <tr><td>Metric</td><td>2024</td><td>2023</td></tr>
            <tr><td>Revenue</td><td>$247,442</td><td>$219,790</td></tr>
          </table>
        </div>
      </body>
    </html>
    """
    blocks = parse_html_blocks(html, form_type=FormType.FORM_10K)
    table_blocks = [b for b in blocks if b.block_type == ChunkType.TABLE]
    assert len(table_blocks) == 1
    tbl = table_blocks[0]
    assert tbl.canonical_section == CanonicalSection.FINANCIAL_STATEMENTS
    assert tbl.table is not None
    assert tbl.table.scale_unit == ScaleUnit.MILLIONS
    assert tbl.table.rows == [["Revenue", "$247,442", "$219,790"]]


def test_handles_8k_heading_wrapper_table_transition() -> None:
    html = """
    <html>
      <body>
        <table>
          <tr><td>Item 1.01</td><td>Entry into a Material Definitive Agreement.</td></tr>
        </table>
        <p>NVIDIA entered into a definitive Share Purchase Agreement with SoftBank.</p>
      </body>
    </html>
    """
    blocks = parse_html_blocks(html, form_type=FormType.FORM_8K, filing_items=["1.01"])
    assert len(blocks) == 1
    assert blocks[0].canonical_section == CanonicalSection.MA_TRANSACTION
    assert "Share Purchase Agreement" in blocks[0].text


def test_windows_1252_meta_with_section_symbol_does_not_truncate_lxml() -> None:
    html = """
    <html>
      <head><meta http-equiv="Content-Type" content="text/html; charset=windows-1252"></head>
      <body>
        <p>ITEM 8. FINANCIAL STATEMENTS</p>
        <p>Pursuant to Regulation S-T (\u00a7232.405 of this chapter).</p>
        <table>
          <tr><td>Metric</td><td>2025</td><td>2024</td></tr>
          <tr><td>Revenue</td><td>$281,724</td><td>$245,122</td></tr>
        </table>
      </body>
    </html>
    """
    blocks = parse_html_blocks(html, form_type=FormType.FORM_10K)
    table_blocks = [b for b in blocks if b.block_type == ChunkType.TABLE]
    assert len(table_blocks) == 1
    assert table_blocks[0].table is not None
    assert table_blocks[0].table.rows == [["Revenue", "$281,724", "$245,122"]]
