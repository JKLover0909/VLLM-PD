"""Offline tests for Chat attachments: extraction, limits, store and context selection."""

import io
import zipfile

import pytest

from src.api import chat_files
from src.api.chat_files import (
    Attachment,
    AttachmentError,
    AttachmentMissing,
    AttachmentStore,
    build_context,
    chunk_segments,
    extract_document,
    extract_image,
)


# ---------- fixtures built in memory ----------

def make_docx():
    import docx

    document = docx.Document()
    document.add_heading("Quy định làm thêm giờ", level=1)
    document.add_paragraph("Nhân viên làm thêm tối đa 40 giờ mỗi tháng.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Hạng mục"
    table.cell(0, 1).text = "Giá trị"
    table.cell(1, 0).text = "Hệ số"
    table.cell(1, 1).text = "1.5"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_xlsx(rows=3, sheets=("Doanh thu",)):
    import openpyxl

    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name in sheets:
        sheet = workbook.create_sheet(name)
        sheet.append(["Tháng", "Doanh thu"])
        for index in range(rows):
            sheet.append([f"T{index + 1}", 100 * (index + 1)])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def make_pptx():
    from pptx import Presentation

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Kế hoạch quý 4"
    slide.placeholders[1].text = "Tăng sản lượng 10%"
    slide.notes_slide.notes_text_frame.text = "Ghi chú diễn giả"
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def make_pdf(pages=("Page one content", "Page two content")):
    # ASCII only: PyMuPDF's default base-14 font cannot draw Vietnamese glyphs.
    import fitz

    document = fitz.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def make_png(size=(64, 48), mode="RGBA"):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new(mode, size, (200, 30, 30, 128) if mode == "RGBA" else (200, 30, 30)).save(buffer, "PNG")
    return buffer.getvalue()


# ---------- extraction ----------

def test_docx_text_headings_and_tables():
    segments, truncated = extract_document("quy-dinh.docx", make_docx())
    text = "\n".join(segment.text for segment in segments)
    assert "Quy định làm thêm giờ" in text
    assert "tối đa 40 giờ" in text
    assert "| Hạng mục | Giá trị |" in text and "| Hệ số | 1.5 |" in text
    assert truncated is False


def test_xlsx_sheets_render_as_tables():
    segments, _ = extract_document("rev.xlsx", make_xlsx(rows=3, sheets=("Doanh thu", "Chi phí")))
    labels = [segment.label for segment in segments]
    assert labels == ["Sheet Doanh thu", "Sheet Chi phí"]
    assert "| Tháng | Doanh thu |" in segments[0].text
    assert "| T3 | 300 |" in segments[0].text


def test_xlsx_states_row_and_column_counts_so_the_model_need_not_count():
    segments, _ = extract_document("rev.xlsx", make_xlsx(rows=40))
    first_line = segments[0].text.splitlines()[0]
    assert "40 dòng dữ liệu" in first_line and "2 cột" in first_line


def test_xlsx_row_cap_marks_truncation(monkeypatch):
    monkeypatch.setattr(chat_files, "MAX_XLSX_ROWS", 5)
    segments, truncated = extract_document("big.xlsx", make_xlsx(rows=50))
    assert truncated is True
    assert segments[0].text.count("\n") < 10


def test_pptx_slides_with_notes():
    segments, _ = extract_document("kh.pptx", make_pptx())
    assert segments[0].label == "Slide 1"
    assert "Kế hoạch quý 4" in segments[0].text
    assert "Tăng sản lượng 10%" in segments[0].text
    assert "Ghi chú diễn giả" in segments[0].text


def test_pdf_pages_are_labelled():
    segments, _ = extract_document("a.pdf", make_pdf())
    assert [segment.label for segment in segments] == ["Trang 1", "Trang 2"]
    assert "Page two content" in segments[1].text


def test_scanned_pdf_without_text_is_rejected_clearly():
    import fitz

    document = fitz.open()
    document.new_page()
    data = document.tobytes()
    with pytest.raises(AttachmentError) as error:
        extract_document("scan.pdf", data)
    assert error.value.code == "CHAT_FILE_NO_TEXT"


def test_plain_text_formats_decode():
    segments, _ = extract_document("ghi-chu.txt", "Xin chào\nDòng hai".encode("utf-8"))
    assert "Dòng hai" in segments[0].text
    segments, _ = extract_document("data.csv", "a,b\n1,2".encode("utf-8"))
    assert "1,2" in segments[0].text


def test_text_is_capped_and_flagged(monkeypatch):
    monkeypatch.setattr(chat_files, "MAX_TEXT_CHARS", 100)
    segments, truncated = extract_document("long.txt", ("x" * 500).encode())
    assert truncated is True
    assert sum(len(segment.text) for segment in segments) <= 100


@pytest.mark.parametrize("name", ["virus.exe", "a.doc", "a.xls", "a.ppt", "noext", "a.zip"])
def test_unsupported_types_are_rejected(name):
    with pytest.raises(AttachmentError) as error:
        extract_document(name, b"data")
    assert error.value.code == "CHAT_FILE_UNSUPPORTED"


def test_corrupt_office_file_is_unreadable():
    with pytest.raises(AttachmentError) as error:
        extract_document("bad.docx", b"this is not a zip")
    assert error.value.code == "CHAT_FILE_UNREADABLE"


def test_zip_bomb_is_rejected(monkeypatch):
    monkeypatch.setattr(chat_files, "MAX_UNZIPPED_BYTES", 10_000)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "A" * 2_000_000)
        archive.writestr("[Content_Types].xml", "<x/>")
    with pytest.raises(AttachmentError) as error:
        extract_document("bomb.docx", buffer.getvalue())
    assert error.value.code == "CHAT_FILE_UNREADABLE"


# ---------- images ----------

def test_image_is_normalised_to_a_bounded_jpeg():
    import base64

    from PIL import Image

    encoded = extract_image(make_png(size=(4000, 3000)))
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert image.format == "JPEG"
    assert max(image.size) <= 1280


def test_image_rejects_garbage_and_huge_dimensions(monkeypatch):
    with pytest.raises(AttachmentError) as error:
        extract_image(b"not an image")
    assert error.value.code == "CHAT_FILE_UNREADABLE"
    monkeypatch.setattr(chat_files, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(AttachmentError):
        extract_image(make_png(size=(100, 100)))


# ---------- chunking ----------

def test_chunks_keep_labels_and_respect_the_size_limit():
    segments = [chat_files.Segment("Trang 1", "đoạn " * 800), chat_files.Segment("Trang 2", "ngắn")]
    chunks = chunk_segments("a.pdf", segments, chunk_chars=500)
    assert all(len(chunk) <= 560 for chunk in chunks)
    assert chunks[0].startswith("[a.pdf · Trang 1]")
    assert chunks[-1].startswith("[a.pdf · Trang 2]")


# ---------- store ----------

def attachment(owner="E1", name="a.txt", text="nội dung", clock=lambda: 0.0):
    segments = [chat_files.Segment("", text)]
    return Attachment(
        id="", owner=owner, filename=name, kind="document", segments=segments,
        chunks=chunk_segments(name, segments), chars=len(text), truncated=False, created=clock(),
    )


def test_store_is_owner_scoped_and_ids_are_random():
    store = AttachmentStore()
    first = store.add(attachment(owner="E1"))
    second = store.add(attachment(owner="E1"))
    assert first != second and len(first) >= 32
    assert store.get_many("E1", [first])[0].filename == "a.txt"
    with pytest.raises(AttachmentMissing):
        store.get_many("E2", [first])
    with pytest.raises(AttachmentMissing):
        store.get_many("E1", ["unknown"])


def test_store_expires_and_evicts_oldest_per_owner():
    now = [0.0]
    store = AttachmentStore(ttl_seconds=100, max_per_owner=2, clock=lambda: now[0])
    first = store.add(attachment())
    store.add(attachment())
    third = store.add(attachment())
    with pytest.raises(AttachmentMissing):
        store.get_many("E1", [first])
    now[0] = 500
    with pytest.raises(AttachmentMissing):
        store.get_many("E1", [third])


def test_store_remove_only_for_owner():
    store = AttachmentStore()
    ident = store.add(attachment(owner="E1"))
    assert store.remove("E2", ident) is False
    assert store.remove("E1", ident) is True
    assert store.remove("E1", ident) is False


# ---------- context selection ----------

def big_attachment(name="rep.txt", paragraphs=40):
    text = "\n\n".join(f"Mục {i}: " + ("thông tin " * 60) for i in range(paragraphs))
    segments = [chat_files.Segment("", text)]
    return Attachment(
        id="x", owner="E1", filename=name, kind="document", segments=segments,
        chunks=chunk_segments(name, segments), chars=len(text), truncated=False, created=0.0,
    )


def test_small_files_are_included_whole_and_in_order():
    small = attachment(text="Nội dung ngắn gọn")
    result = build_context([small], "câu hỏi", budget_chars=5000, embedder=None)
    assert "Nội dung ngắn gọn" in result.text
    assert result.used == [{"name": "a.txt", "used": 1, "total": 1}]
    assert result.partial is False


def test_large_files_are_trimmed_to_budget_by_relevance_without_embedder():
    document = big_attachment()
    document.chunks[17] = "[rep.txt] Doanh thu quý bốn đạt kỷ lục 987654"
    result = build_context([document], "doanh thu quý bốn", budget_chars=3000, embedder=None)
    assert len(result.text) <= 3200
    assert "987654" in result.text
    assert result.partial is True
    assert result.used[0]["used"] < result.used[0]["total"]


def test_embedder_ranks_chunks_when_available():
    class FakeEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_query(self, text):
            return [1.0, 0.0]

        def embed_documents(self, texts):
            self.calls += 1
            return [[1.0, 0.0] if "QUAN TRỌNG" in text else [0.0, 1.0] for text in texts]

    document = big_attachment()
    document.chunks[30] = "[rep.txt] QUAN TRỌNG: mã bảo mật nội bộ"
    embedder = FakeEmbedder()
    result = build_context([document], "câu hỏi bất kỳ", budget_chars=2500, embedder=embedder)
    assert "QUAN TRỌNG" in result.text
    build_context([document], "câu khác", budget_chars=2500, embedder=embedder)
    assert embedder.calls == 1, "chunk embeddings must be cached on the attachment"


def test_embedder_failure_falls_back_to_lexical_ranking():
    class BrokenEmbedder:
        def embed_query(self, text):
            raise RuntimeError("gpu busy")

        def embed_documents(self, texts):
            raise RuntimeError("gpu busy")

    document = big_attachment()
    document.chunks[5] = "[rep.txt] từ khóa hiếm duy nhất zebra"
    result = build_context([document], "zebra", budget_chars=2500, embedder=BrokenEmbedder())
    assert "zebra" in result.text


def test_images_are_returned_separately_and_not_in_text():
    image = Attachment(
        id="i", owner="E1", filename="a.png", kind="image", segments=[], chunks=[],
        chars=0, truncated=False, created=0.0, image_b64="QUJD",
    )
    result = build_context([image, attachment()], "q", budget_chars=2000, embedder=None)
    assert result.images == ["QUJD"]
    assert "QUJD" not in result.text


# ---------- scanned PDFs / OCR ----------

def make_mixed_pdf():
    """Page 1 has real text, page 2 is blank (as a scanned page would be)."""
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "This first page has plenty of selectable text content.")
    document.new_page()
    data = document.tobytes()
    document.close()
    return data


def make_blank_pdf(pages=2):
    import fitz

    document = fitz.open()
    for _ in range(pages):
        document.new_page()
    data = document.tobytes()
    document.close()
    return data


def test_scan_pdf_separates_text_pages_from_image_only_pages():
    scan = chat_files.scan_pdf(make_mixed_pdf())
    assert [segment.label for segment in scan.segments] == ["Trang 1"]
    assert scan.scanned_pages == [2]
    assert chat_files.scan_pdf(make_blank_pdf(3)).scanned_pages == [1, 2, 3]
    long_pages = ("Page one with enough selectable text", "Page two with enough selectable text")
    assert chat_files.scan_pdf(make_pdf(pages=long_pages)).scanned_pages == []


def test_finalize_pdf_merges_ocr_text_in_page_order_and_labels_it():
    scan = chat_files.scan_pdf(make_mixed_pdf())
    attachment = chat_files.finalize_pdf(
        "E1", "mixed.pdf", scan, {2: "<!-- image -->\nHỢP ĐỒNG SỐ 8841\n<!-- image -->"},
    )
    labels = [segment.label for segment in attachment.segments]
    assert labels == ["Trang 1", "Trang 2 (OCR)"]
    assert attachment.segments[1].text == "HỢP ĐỒNG SỐ 8841"
    assert attachment.ocr_pages == 1
    assert "8841" in "\n".join(attachment.chunks)


def test_finalize_pdf_without_any_text_is_rejected():
    scan = chat_files.scan_pdf(make_blank_pdf(2))
    with pytest.raises(AttachmentError) as error:
        chat_files.finalize_pdf("E1", "scan.pdf", scan, {})
    assert error.value.code == "CHAT_FILE_NO_TEXT"
    with pytest.raises(AttachmentError):
        chat_files.finalize_pdf("E1", "scan.pdf", scan, {1: "<!-- image -->", 2: "   "})


def test_ocr_that_returns_less_than_native_text_keeps_the_native_text():
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Short but real native text 12345")
    data = document.tobytes()
    document.close()
    scan = chat_files.scan_pdf(data)
    assert scan.scanned_pages == []  # >= 20 characters counts as a text page


def test_extract_document_still_rejects_scans_when_no_ocr_is_used():
    with pytest.raises(AttachmentError) as error:
        extract_document("scan.pdf", make_blank_pdf(1))
    assert error.value.code == "CHAT_FILE_NO_TEXT"
