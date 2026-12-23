"""Chat attachments: safe in-memory text/image extraction and context selection.

Stateless-on-disk by design: files are parsed from bytes, only the extracted
text (or a downscaled JPEG for images) is kept in a small TTL store owned by
the verified employee/guest. Nothing is written to disk, indexed in Qdrant or
shared with Work. Uploaded files are untrusted input: size, zip-expansion,
row/page/pixel caps are enforced before and during parsing.
"""

from __future__ import annotations

import base64
import io
import math
import re
import secrets
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Callable, Dict, List, Optional, Tuple

DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
OFFICE_ZIP_EXTENSIONS = {".docx", ".xlsx", ".pptx"}

MAX_TEXT_CHARS = 300_000
MAX_PDF_PAGES = 150
MAX_XLSX_ROWS = 2000
MAX_XLSX_COLS = 40
MAX_XLSX_SHEETS = 20
MAX_PPTX_SLIDES = 150
MAX_UNZIPPED_BYTES = 150 * 1024 * 1024
MAX_ZIP_ENTRIES = 5000
MAX_IMAGE_PIXELS = 40_000_000
IMAGE_MAX_SIDE = 1280
CHUNK_CHARS = 1200
MAX_CELL_CHARS = 300


class AttachmentError(Exception):
    """A user-correctable problem with an uploaded file."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


class AttachmentMissing(Exception):
    """Attachment ids unavailable to the requester, regardless of reason."""

    def __init__(self, ids: list[str]):
        super().__init__("Attachment unavailable")
        self.ids = ids


@dataclass
class Segment:
    label: str
    text: str


@dataclass
class Attachment:
    id: str
    owner: str
    filename: str
    kind: str  # "document" | "image"
    segments: List[Segment]
    chunks: List[str]
    chars: int
    truncated: bool
    created: float
    image_b64: Optional[str] = None
    embeddings: Optional[List[List[float]]] = field(default=None, repr=False)
    ocr_pages: int = 0


@dataclass
class ContextResult:
    text: str
    used: List[Dict[str, Any]]
    images: List[str]
    partial: bool


def file_extension(filename: str) -> str:
    return PurePath(str(filename or "")).suffix.lower()


def is_image_name(filename: str) -> bool:
    return file_extension(filename) in IMAGE_EXTENSIONS


def is_supported_name(filename: str) -> bool:
    return file_extension(filename) in DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS


# ---------------------------------------------------------------- extraction

class _Budget:
    """Tracks the global text cap while segments are produced."""

    def __init__(self) -> None:
        self.remaining = MAX_TEXT_CHARS
        self.truncated = False

    def take(self, text: str) -> str:
        if self.remaining <= 0:
            self.truncated = True
            return ""
        if len(text) > self.remaining:
            text = text[: self.remaining]
            self.truncated = True
        self.remaining -= len(text)
        return text


def _check_zip(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise AttachmentError("CHAT_FILE_UNREADABLE", "too many entries")
            if sum(info.file_size for info in infos) > MAX_UNZIPPED_BYTES:
                raise AttachmentError("CHAT_FILE_UNREADABLE", "expands too much")
    except zipfile.BadZipFile as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "not an Office file") from exc


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "/").strip()
    return text[:MAX_CELL_CHARS]


def _markdown_rows(rows: List[List[str]]) -> str:
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join(lines)


OCR_PAGE_MIN_CHARS = 20
_OCR_NOISE = re.compile(r"<!--.*?-->", re.S)


@dataclass
class PdfScan:
    segments: List[Segment]          # pages with selectable text
    scanned_pages: List[int]         # 1-based pages with (almost) no text
    short_text: Dict[int, str]       # whatever little native text scanned pages had
    truncated: bool


def scan_pdf(data: bytes) -> PdfScan:
    """Read native text per page and report which pages need OCR."""
    import fitz

    budget = _Budget()
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "cannot open pdf") from exc
    try:
        if document.needs_pass or document.is_encrypted:
            raise AttachmentError("CHAT_FILE_UNREADABLE", "password protected")
        segments: List[Segment] = []
        scanned: List[int] = []
        short: Dict[int, str] = {}
        for index in range(min(document.page_count, MAX_PDF_PAGES)):
            text = document[index].get_text("text").strip()
            if len(text) >= OCR_PAGE_MIN_CHARS:
                segments.append(Segment(f"Trang {index + 1}", budget.take(text)))
            else:
                scanned.append(index + 1)
                if text:
                    short[index + 1] = text
        if document.page_count > MAX_PDF_PAGES:
            budget.truncated = True
    finally:
        document.close()
    return PdfScan([s for s in segments if s.text], scanned, short, budget.truncated)


def _clean_ocr(text: str) -> str:
    return _OCR_NOISE.sub("", str(text or "")).strip()


def finalize_pdf(
    owner: str,
    filename: str,
    scan: PdfScan,
    ocr_text: Dict[int, str],
    *,
    truncated: bool = False,
    clock: Callable[[], float] = time.time,
) -> Attachment:
    """Merge native and OCR text in page order into a stored-ready Attachment."""
    pages: Dict[int, Segment] = {}
    for segment in scan.segments:
        pages[int(segment.label.split()[-1])] = segment
    ocr_used = 0
    for number in scan.scanned_pages:
        recognised = _clean_ocr(ocr_text.get(number, ""))
        native = scan.short_text.get(number, "")
        if recognised and len(recognised) > len(native):
            pages[number] = Segment(f"Trang {number} (OCR)", recognised)
            ocr_used += 1
        elif native:
            pages[number] = Segment(f"Trang {number}", native)
    segments = [pages[number] for number in sorted(pages)]
    # Re-apply the global text cap after merging OCR output.
    budget = _Budget()
    capped: List[Segment] = []
    for segment in segments:
        text = budget.take(segment.text)
        if text:
            capped.append(Segment(segment.label, text))
    if sum(len(segment.text) for segment in capped) < OCR_PAGE_MIN_CHARS:
        raise AttachmentError("CHAT_FILE_NO_TEXT", "pdf has no extractable text")
    safe_name = PurePath(str(filename or "file")).name[:120] or "file"
    return Attachment(
        id="", owner=owner, filename=safe_name, kind="document", segments=capped,
        chunks=chunk_segments(safe_name, capped),
        chars=sum(len(segment.text) for segment in capped),
        truncated=bool(scan.truncated or truncated or budget.truncated),
        created=clock(), ocr_pages=ocr_used,
    )


def _extract_pdf(data: bytes, budget: _Budget) -> List[Segment]:
    scan = scan_pdf(data)
    if scan.truncated:
        budget.truncated = True
    segments = list(scan.segments)
    for number, text in scan.short_text.items():
        segments.append(Segment(f"Trang {number}", text))
    segments.sort(key=lambda segment: int(segment.label.split()[-1]))
    if sum(len(segment.text) for segment in segments) < OCR_PAGE_MIN_CHARS:
        raise AttachmentError("CHAT_FILE_NO_TEXT", "pdf has no extractable text")
    return segments


def _extract_docx(data: bytes, budget: _Budget) -> List[Segment]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    _check_zip(data)
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "cannot open docx") from exc
    blocks: List[str] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            blocks.append(f"## {text}" if style.lower().startswith(("heading", "title")) else text)
        elif tag == "tbl":
            table = Table(child, document)
            rows = [[_clean_cell(cell.text) for cell in row.cells] for row in table.rows]
            rendered = _markdown_rows(rows)
            if rendered:
                blocks.append(rendered)
    text = budget.take("\n\n".join(blocks))
    return [Segment("", text)] if text else []


def _extract_xlsx(data: bytes, budget: _Budget) -> List[Segment]:
    import openpyxl

    _check_zip(data)
    try:
        workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "cannot open xlsx") from exc
    segments: List[Segment] = []
    try:
        names = workbook.sheetnames
        if len(names) > MAX_XLSX_SHEETS:
            budget.truncated = True
        for name in names[:MAX_XLSX_SHEETS]:
            rows: List[List[str]] = []
            cut = False
            for number, row in enumerate(workbook[name].iter_rows(values_only=True)):
                if number >= MAX_XLSX_ROWS:
                    budget.truncated = cut = True
                    break
                rows.append([_clean_cell(cell) for cell in row[:MAX_XLSX_COLS]])
            rendered = _markdown_rows(rows)
            if rendered:
                # Models miscount table rows; state the counts explicitly.
                filled = [row for row in rows if any(cell for cell in row)]
                summary = (
                    f"({max(0, len(filled) - 1)} dòng dữ liệu × "
                    f"{max(len(row) for row in filled)} cột"
                    f"{', đã cắt bớt vì quá dài' if cut else ''})"
                )
                segments.append(Segment(f"Sheet {name}", budget.take(f"{summary}\n{rendered}")))
    finally:
        workbook.close()
    return [segment for segment in segments if segment.text]


def _shape_texts(shape: Any, out: List[str]) -> None:
    if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
        out.append(shape.text_frame.text.strip())
    if getattr(shape, "has_table", False):
        rows = [[_clean_cell(cell.text) for cell in row.cells] for row in shape.table.rows]
        rendered = _markdown_rows(rows)
        if rendered:
            out.append(rendered)
    for child in getattr(shape, "shapes", []) or []:
        _shape_texts(child, out)


def _extract_pptx(data: bytes, budget: _Budget) -> List[Segment]:
    from pptx import Presentation

    _check_zip(data)
    try:
        presentation = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "cannot open pptx") from exc
    segments: List[Segment] = []
    for number, slide in enumerate(presentation.slides, 1):
        if number > MAX_PPTX_SLIDES:
            budget.truncated = True
            break
        parts: List[str] = []
        for shape in slide.shapes:
            _shape_texts(shape, parts)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("Ghi chú: " + slide.notes_slide.notes_text_frame.text.strip())
        text = budget.take("\n".join(parts))
        if text:
            segments.append(Segment(f"Slide {number}", text))
    return segments


def _extract_plain(data: bytes, budget: _Budget) -> List[Segment]:
    for encoding in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    text = budget.take(text.replace("\r\n", "\n").strip())
    return [Segment("", text)] if text else []


def extract_document(filename: str, data: bytes) -> Tuple[List[Segment], bool]:
    """Return (segments, truncated). Raises AttachmentError for user problems."""
    suffix = file_extension(filename)
    if suffix not in DOCUMENT_EXTENSIONS:
        raise AttachmentError("CHAT_FILE_UNSUPPORTED", f"unsupported type: {suffix or 'none'}")
    budget = _Budget()
    if suffix == ".pdf":
        segments = _extract_pdf(data, budget)
    elif suffix == ".docx":
        segments = _extract_docx(data, budget)
    elif suffix == ".xlsx":
        segments = _extract_xlsx(data, budget)
    elif suffix == ".pptx":
        segments = _extract_pptx(data, budget)
    else:
        segments = _extract_plain(data, budget)
    if not any(segment.text.strip() for segment in segments):
        raise AttachmentError("CHAT_FILE_NO_TEXT", "no text found")
    return segments, budget.truncated


def extract_image(data: bytes) -> str:
    """Validate and downscale an image to a bounded JPEG; return base64."""
    from PIL import Image, ImageOps

    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        if width * height > MAX_IMAGE_PIXELS:
            raise AttachmentError("CHAT_FILE_UNREADABLE", "image too large")
        image.load()
    except AttachmentError:
        raise
    except Exception as exc:
        raise AttachmentError("CHAT_FILE_UNREADABLE", "cannot decode image") from exc
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        flattened = Image.new("RGB", rgba.size, (255, 255, 255))
        flattened.paste(rgba, mask=rgba.split()[-1])
        image = flattened
    else:
        image = image.convert("RGB")
    image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# ------------------------------------------------------------------ chunking

def _split_long(text: str, limit: int) -> List[str]:
    pieces: List[str] = []
    current = ""
    for paragraph in re.split(r"\n{2,}", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > limit:
            cut = paragraph.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + len(paragraph) + 2 > limit:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces


def chunk_segments(filename: str, segments: List[Segment], chunk_chars: int = CHUNK_CHARS) -> List[str]:
    chunks: List[str] = []
    for segment in segments:
        header = f"[{filename} · {segment.label}]" if segment.label else f"[{filename}]"
        for piece in _split_long(segment.text, chunk_chars):
            chunks.append(f"{header}\n{piece}")
    return chunks


def build_attachment(owner: str, filename: str, data: bytes, clock: Callable[[], float] = time.time) -> Attachment:
    """Parse bytes into a stored-ready Attachment (no id yet)."""
    safe_name = PurePath(str(filename or "file")).name[:120] or "file"
    if is_image_name(safe_name):
        encoded = extract_image(data)
        return Attachment(
            id="", owner=owner, filename=safe_name, kind="image", segments=[], chunks=[],
            chars=0, truncated=False, created=clock(), image_b64=encoded,
        )
    if file_extension(safe_name) == ".pdf":
        return finalize_pdf(owner, safe_name, scan_pdf(data), {}, clock=clock)
    segments, truncated = extract_document(safe_name, data)
    return Attachment(
        id="", owner=owner, filename=safe_name, kind="document", segments=segments,
        chunks=chunk_segments(safe_name, segments),
        chars=sum(len(segment.text) for segment in segments),
        truncated=truncated, created=clock(),
    )


# --------------------------------------------------------------------- store

class AttachmentStore:
    """Small in-memory, TTL-bound, owner-scoped store. Lost on restart by design."""

    def __init__(
        self,
        ttl_seconds: float = 7200,
        max_per_owner: int = 8,
        max_total: int = 300,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ttl = ttl_seconds
        self.max_per_owner = max_per_owner
        self.max_total = max_total
        self._clock = clock
        self._items: Dict[str, Attachment] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = self._clock()
        for key in [k for k, item in self._items.items() if now - item.created > self.ttl]:
            del self._items[key]

    def add(self, attachment: Attachment) -> str:
        with self._lock:
            self._purge()
            attachment.id = secrets.token_urlsafe(24)
            attachment.created = self._clock()
            self._items[attachment.id] = attachment
            owned = [k for k, item in self._items.items() if item.owner == attachment.owner]
            for key in owned[: max(0, len(owned) - self.max_per_owner)]:
                del self._items[key]
            while len(self._items) > self.max_total:
                del self._items[next(iter(self._items))]
            return attachment.id

    def get_many(self, owner: str, ids: List[str]) -> List[Attachment]:
        with self._lock:
            self._purge()
            missing = [
                ident for ident in ids
                if ident not in self._items or self._items[ident].owner != owner
            ]
            if missing:
                raise AttachmentMissing(missing)
            return [self._items[ident] for ident in ids]

    def remove(self, owner: str, ident: str) -> bool:
        with self._lock:
            item = self._items.get(ident)
            if item is None or item.owner != owner:
                return False
            del self._items[ident]
            return True


# ----------------------------------------------------------- context selection

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> set:
    return {token for token in _TOKEN.findall(text.lower()) if len(token) > 1}


def _lexical_scores(question: str, chunks: List[str]) -> List[float]:
    wanted = _tokens(question)
    if not wanted:
        return [0.0] * len(chunks)
    scores = []
    for chunk in chunks:
        present = _tokens(chunk)
        scores.append(len(wanted & present) / math.sqrt(len(wanted)))
    return scores


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _embedding_scores(question: str, doc: Attachment, embedder: Any) -> List[float]:
    if doc.embeddings is None or len(doc.embeddings) != len(doc.chunks):
        doc.embeddings = list(embedder.embed_documents(doc.chunks))
    query = embedder.embed_query(question)
    return [_cosine(query, vector) for vector in doc.embeddings]


def build_context(
    attachments: List[Attachment],
    question: str,
    budget_chars: int,
    embedder: Any = None,
) -> ContextResult:
    """Pick the chunks that fit ``budget_chars``: everything if small, else the
    most relevant ones (embedding similarity, lexical fallback) in file order."""
    images = [item.image_b64 for item in attachments if item.kind == "image" and item.image_b64]
    docs = [item for item in attachments if item.kind == "document" and item.chunks]
    entries: List[Tuple[int, int, str, float]] = []  # (doc_idx, chunk_idx, text, score)
    for doc_index, doc in enumerate(docs):
        scores: Optional[List[float]] = None
        total = sum(len(chunk) for chunk in doc.chunks)
        if total > budget_chars:
            if embedder is not None:
                try:
                    scores = _embedding_scores(question, doc, embedder)
                except Exception:
                    scores = None
            if scores is None:
                scores = _lexical_scores(question, doc.chunks)
        for chunk_index, chunk in enumerate(doc.chunks):
            entries.append((doc_index, chunk_index, chunk, scores[chunk_index] if scores else 0.0))

    total_chars = sum(len(entry[2]) + 2 for entry in entries)
    if total_chars <= budget_chars:
        chosen = entries
    else:
        # The first chunk of each file (title / sheet header) keeps context.
        ranked = sorted(entries, key=lambda e: (-(e[1] == 0), -e[3], e[0], e[1]))
        chosen, used_chars = [], 0
        for entry in ranked:
            cost = len(entry[2]) + 2
            if used_chars + cost > budget_chars:
                continue
            chosen.append(entry)
            used_chars += cost
        chosen.sort(key=lambda e: (e[0], e[1]))

    used = []
    for doc_index, doc in enumerate(docs):
        count = sum(1 for entry in chosen if entry[0] == doc_index)
        used.append({"name": doc.filename, "used": count, "total": len(doc.chunks)})
    partial = any(item["used"] < item["total"] for item in used)
    return ContextResult(
        text="\n\n".join(entry[2] for entry in chosen),
        used=used, images=images, partial=partial,
    )
