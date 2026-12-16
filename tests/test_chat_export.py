"""Offline tests: Markdown answer -> Word / Excel export."""

import io

import pytest

from src.api import chat_export
from src.api.chat_export import (
    ExportError,
    export_filename,
    has_table,
    markdown_to_docx,
    markdown_to_pdf,
    markdown_to_pptx,
    markdown_to_xlsx,
    parse_blocks,
    plan_slides,
)

SAMPLE = """# Báo cáo sản lượng

Tổng quan: **tăng 12%** so với *tháng trước*, xem `KPI-7` và [tài liệu](https://example.com/doc).

## Chi tiết theo line

| Line | Sản lượng | Lỗi |
|---|---:|---|
| L1 | 1200 | 3 |
| L2 | 1,250.5 | 007 |
| L3 | =HYPERLINK("http://evil") | +cmd |

- Mục một
  - Mục con
- Mục hai

1. Bước đầu
2. Bước hai

> Lưu ý: kiểm tra lại số liệu.

```sql
SELECT * FROM lots;
```

---

Kết thúc.
"""


# ---------------------------------------------------------------- parsing

def test_blocks_cover_headings_paragraphs_lists_tables_code_quotes():
    kinds = [block["type"] for block in parse_blocks(SAMPLE)]
    assert kinds == ["heading", "paragraph", "heading", "table", "bullets", "numbers", "quote", "code", "rule", "paragraph"]


def test_table_block_has_header_alignment_free_rows():
    table = next(block for block in parse_blocks(SAMPLE) if block["type"] == "table")
    assert table["header"] == ["Line", "Sản lượng", "Lỗi"]
    assert table["rows"][0] == ["L1", "1200", "3"]
    assert len(table["rows"]) == 3


def test_nested_bullets_keep_their_level():
    bullets = next(block for block in parse_blocks(SAMPLE) if block["type"] == "bullets")
    assert [(item["level"], item["text"]) for item in bullets["items"]] == [(0, "Mục một"), (1, "Mục con"), (0, "Mục hai")]


def test_inline_runs_mark_bold_italic_code_and_flatten_links():
    runs = chat_export.inline_runs("a **b** *c* `d` [e](https://x.y)")
    assert [(r["text"], r["bold"], r["italic"], r["code"]) for r in runs] == [
        ("a ", False, False, False), ("b", True, False, False), (" ", False, False, False),
        ("c", False, True, False), (" ", False, False, False), ("d", False, False, True),
        (" ", False, False, False), ("e (https://x.y)", False, False, False),
    ]


def test_has_table_detects_only_real_tables():
    assert has_table(SAMPLE) is True
    assert has_table("Không có bảng\n- a\n- b") is False
    assert has_table("| chỉ một dòng |") is False


# ------------------------------------------------------------------- docx

def read_docx(data):
    import docx

    return docx.Document(io.BytesIO(data))


def test_docx_has_headings_runs_lists_table_and_code():
    document = read_docx(markdown_to_docx(SAMPLE, title="Báo cáo"))
    paragraphs = document.paragraphs
    texts = [p.text for p in paragraphs]
    assert "Báo cáo" in texts[0]
    assert any(p.style.name.startswith("Heading") and "Chi tiết theo line" in p.text for p in paragraphs)
    overview = next(p for p in paragraphs if p.text.startswith("Tổng quan"))
    assert any(run.bold and run.text == "tăng 12%" for run in overview.runs)
    assert any(run.italic and run.text == "tháng trước" for run in overview.runs)
    assert "https://example.com/doc" in overview.text
    assert any(p.style.name.startswith("List Bullet") and p.text == "Mục con" for p in paragraphs)
    assert any(p.style.name.startswith("List Number") and p.text == "Bước hai" for p in paragraphs)
    table = document.tables[0]
    assert [cell.text for cell in table.rows[0].cells] == ["Line", "Sản lượng", "Lỗi"]
    assert table.rows[1].cells[1].text == "1200"
    assert any("SELECT * FROM lots;" in p.text for p in paragraphs)


def test_docx_is_a_valid_openxml_package_without_external_links():
    import zipfile

    data = markdown_to_docx(SAMPLE, title="x")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        document_xml = archive.read("word/document.xml").decode("utf-8")
        assert "<w:hyperlink" not in document_xml, "links must stay plain text"
        for name in archive.namelist():
            if name.endswith(".rels"):
                assert 'TargetMode="External"' not in archive.read(name).decode("utf-8")


def test_docx_handles_japanese_and_empty_edge_cases():
    document = read_docx(markdown_to_docx("# 報告書\n\n本日の生産は**順調**です。", title=""))
    assert any("本日の生産は" in p.text for p in document.paragraphs)
    with pytest.raises(ExportError):
        markdown_to_docx("   \n  ", title="")


# ------------------------------------------------------------------- xlsx

def read_xlsx(data):
    import openpyxl

    return openpyxl.load_workbook(io.BytesIO(data))


def test_xlsx_writes_each_table_as_a_sheet_with_header_styling():
    workbook = read_xlsx(markdown_to_xlsx(SAMPLE, title="Báo cáo"))
    assert workbook.sheetnames == ["Bảng 1"]
    sheet = workbook["Bảng 1"]
    assert [c.value for c in sheet[1]] == ["Line", "Sản lượng", "Lỗi"]
    assert sheet["A1"].font.bold is True
    assert sheet.freeze_panes == "A2"
    assert sheet.auto_filter.ref


def test_xlsx_converts_unambiguous_numbers_and_keeps_ids_as_text():
    sheet = read_xlsx(markdown_to_xlsx(SAMPLE, title="")).worksheets[0]
    assert sheet["B2"].value == 1200 and isinstance(sheet["B2"].value, int)
    assert sheet["C3"].value == "007", "leading zeros are identifiers, not numbers"
    assert sheet["B3"].value == "1,250.5", "ambiguous thousands separators stay text"


def test_xlsx_never_creates_formulas_from_cell_text():
    sheet = read_xlsx(markdown_to_xlsx(SAMPLE, title="")).worksheets[0]
    assert sheet["B4"].data_type == "s" and sheet["B4"].value == '=HYPERLINK("http://evil")'
    assert sheet["C4"].data_type == "s" and sheet["C4"].value == "+cmd"


def test_xlsx_without_tables_falls_back_to_a_text_sheet():
    workbook = read_xlsx(markdown_to_xlsx("# Tiêu đề\n\nĐoạn văn.\n\n- a\n- b", title=""))
    assert workbook.sheetnames == ["Nội dung"]
    values = [row[0].value for row in workbook["Nội dung"].iter_rows()]
    assert values == ["Tiêu đề", "Đoạn văn.", "• a", "• b"]


def test_xlsx_sheet_names_are_valid_unique_and_short():
    md = "\n\n".join(f"| a | b |\n|---|---|\n| {i} | x |" for i in range(3))
    assert read_xlsx(markdown_to_xlsx(md, title="")).sheetnames == ["Bảng 1", "Bảng 2", "Bảng 3"]


def test_xlsx_caps_rows_and_columns():
    header = "| " + " | ".join(f"c{i}" for i in range(80)) + " |\n|" + "---|" * 80
    rows = "\n".join("| " + " | ".join("1" for _ in range(80)) + " |" for _ in range(chat_export.MAX_TABLE_ROWS + 50))
    sheet = read_xlsx(markdown_to_xlsx(header + "\n" + rows, title="")).worksheets[0]
    assert sheet.max_row <= chat_export.MAX_TABLE_ROWS + 1
    assert sheet.max_column <= chat_export.MAX_TABLE_COLS


# --------------------------------------------------------------- filenames

def test_filename_is_safe_dated_and_uses_the_title():
    name = export_filename("docx", "Báo cáo: sản lượng/tháng 11?*", date="20261210")
    assert name == "Báo-cáo-sản-lượng-tháng-11-20261210.docx"
    assert export_filename("xlsx", "", date="20261210") == "meibook-chat-20261210.xlsx"
    assert ".." not in export_filename("docx", "../../etc/passwd", date="20261210")
    assert "/" not in export_filename("docx", "../../etc/passwd", date="20261210")
    assert len(export_filename("docx", "x" * 500, date="20261210")) <= 90


# -------------------------------------------------------------------- pdf

def read_pdf(data):
    import fitz

    return fitz.open(stream=data, filetype="pdf")

def pdf_text(data):
    document = read_pdf(data)
    return "\n".join(page.get_text() for page in document)

def test_pdf_is_a_real_pdf_with_vietnamese_japanese_table_and_code():
    data = markdown_to_pdf(SAMPLE + "\n日本語：保守計画。\n\nChữ Việt: ế ơ ư đ Ặ ệ", title="Báo cáo tháng")
    assert data.startswith(b"%PDF")
    text = pdf_text(data)
    for needle in ("Báo cáo tháng", "Báo cáo sản lượng", "tăng 12%", "KPI-7", "L2", "1,250.5", "SELECT * FROM lots;",
                   "Mục con", "Bước hai", "保守計画", "ế ơ ư đ Ặ ệ"):
        assert needle in text, needle
    document = read_pdf(data)
    assert document.metadata["title"] == "Báo cáo tháng"
    assert f"1 / {document.page_count}" in document[0].get_text()

def test_pdf_uses_bundled_fonts_not_a_serif_fallback_for_vietnamese():
    fonts = {font[3] for page in read_pdf(markdown_to_pdf("# Chữ Việt ế ơ ư\n\nTiếng Việt có dấu: ệ ặ ổ")) for font in page.get_fonts()}
    assert any("DejaVu Sans" in name for name in fonts)
    assert not any("Serif" in name for name in fonts)

def test_pdf_embeds_only_the_glyphs_it_uses_so_files_stay_small():
    data = markdown_to_pdf(SAMPLE + "\n日本語：保守計画。", title="Nhỏ gọn")
    assert len(data) < 600_000, len(data)
    assert "Báo cáo sản lượng" in pdf_text(data) and "保守計画" in pdf_text(data)

def test_pdf_paginates_long_answers():
    long_text = "\n\n".join(f"Đoạn số {i}: " + "nội dung " * 40 for i in range(60))
    document = read_pdf(markdown_to_pdf(long_text))
    assert document.page_count >= 3
    assert "Đoạn số 59" in "\n".join(page.get_text() for page in document)

def test_pdf_escapes_markup_and_has_no_links_or_external_loads():
    data = markdown_to_pdf('<script>alert(1)</script> <img src="http://evil.example/x.png"> [x](https://evil.example)\n\n```\n<b>raw</b>\n```')
    text = pdf_text(data)
    assert "<script>alert(1)</script>" in text and "<b>raw</b>" in text.replace(" ", "")
    assert "x (https://" in text and "evil.example)" in text and "evil.example" not in "".join(
        link.get("uri", "") for page in read_pdf(data) for link in page.get_links())
    document = read_pdf(data)
    assert all(not page.get_links() for page in document)
    assert not any(page.get_images() for page in document)

def test_pdf_empty_content_is_rejected():
    with pytest.raises(ExportError):
        markdown_to_pdf("  \n ")

# ------------------------------------------------------------------- pptx

def read_pptx(data):
    from pptx import Presentation

    return Presentation(io.BytesIO(data))

def slide_titles(presentation):
    return [slide.shapes.title.text_frame.text for slide in presentation.slides]

def slide_text(slide):
    chunks = []
    for shape in slide.shapes:
        if shape.has_text_frame:
            chunks.append(shape.text_frame.text)
        if getattr(shape, "has_table", False) and shape.has_table:
            chunks.extend(cell.text for row in shape.table.rows for cell in row.cells)
    return "\n".join(chunks)

def test_pptx_has_cover_and_one_slide_per_section():
    deck = read_pptx(markdown_to_pptx(SAMPLE, title="Báo cáo sản lượng tháng 12"))
    titles = slide_titles(deck)
    assert titles[0] == "Báo cáo sản lượng tháng 12"
    assert "Chi tiết theo line" in titles
    assert deck.slide_width > deck.slide_height * 1.7, "16:9"
    detail = deck.slides[titles.index("Chi tiết theo line")]
    text = slide_text(detail)
    assert "Mục con" in text or "Sản lượng" in text

def test_pptx_table_becomes_a_native_table_and_code_stays_text():
    deck = read_pptx(markdown_to_pptx(SAMPLE, title="T"))
    tables = [shape for slide in deck.slides for shape in slide.shapes if getattr(shape, "has_table", False) and shape.has_table]
    assert tables and tables[0].table.cell(0, 1).text == "Sản lượng"
    assert any("SELECT * FROM lots;" in slide_text(slide) for slide in deck.slides)

def test_pptx_long_content_continues_on_extra_slides_without_losing_text():
    md = "## Danh sách\n\n" + "\n".join(f"- Mục số {i} " + "chữ " * 30 for i in range(40))
    deck = read_pptx(markdown_to_pptx(md, title="Dài"))
    titles = slide_titles(deck)
    assert len(titles) >= 4 and titles[1] == "Danh sách" and titles[2] == "Danh sách (2)"
    everything = "\n".join(slide_text(slide) for slide in deck.slides)
    assert "Mục số 0 " in everything and "Mục số 39 " in everything

def test_pptx_long_table_is_split_with_the_header_repeated():
    rows = "\n".join(f"| r{i} | {i} |" for i in range(25))
    deck = read_pptx(markdown_to_pptx(f"## Số liệu\n\n| Tên | Giá trị |\n|---|---|\n{rows}\n", title="Bảng"))
    tables = [shape.table for slide in deck.slides for shape in slide.shapes if getattr(shape, "has_table", False) and shape.has_table]
    assert len(tables) == 3
    assert all(table.cell(0, 0).text == "Tên" for table in tables)
    assert sum(len(table.rows) - 1 for table in tables) == 25

def test_pptx_without_a_title_uses_the_first_h1_and_handles_japanese():
    deck = read_pptx(markdown_to_pptx("# 報告書\n\n## 概要\n\n- 本日の生産は**順調**です。", title=""))
    titles = slide_titles(deck)
    assert titles[0] == "報告書" and "概要" in titles
    assert any("本日の生産は順調です。" in slide_text(slide) for slide in deck.slides)

def test_pptx_plain_text_with_no_headings_still_makes_slides():
    deck = read_pptx(markdown_to_pptx("Chỉ là một đoạn văn ngắn.", title=""))
    assert len(deck.slides) == 2 and "Chỉ là một đoạn văn" in slide_text(deck.slides[1])

def test_pptx_is_plain_content_without_links_or_formulas():
    data = markdown_to_pptx("## A\n\n[x](https://evil.example) =HYPERLINK(\"http://evil\")", title="T")
    import zipfile

    with zipfile.ZipFile(io.BytesIO(data)) as package:
        assert not any("vbaProject" in name or "oleObject" in name or "embeddings" in name for name in package.namelist())
        rels = "".join(package.read(name).decode("utf8", "ignore") for name in package.namelist() if name.endswith(".rels"))
    assert "evil.example" not in rels
    assert "x (https://evil.example)" in "\n".join(slide_text(slide) for slide in read_pptx(data).slides)

def test_pptx_slide_count_is_capped_and_empty_content_rejected():
    deck = read_pptx(markdown_to_pptx("\n".join(f"## S{i}\n\n- a" for i in range(200)), title="Nhiều"))
    assert len(deck.slides) <= chat_export.SLIDE_MAX + 1
    with pytest.raises(ExportError):
        markdown_to_pptx("   ", title="x")

def test_plan_slides_groups_by_h1_h2_only():
    slides = plan_slides(parse_blocks("# A\n\ntext\n\n### sub\n\n## B\n\n- x"), "")
    assert [slide["title"] for slide in slides] == ["A", "B"]
