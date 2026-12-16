"""Export a Chat answer (Markdown) to Word, Excel, PDF or PowerPoint.

Pure conversion code, no network and no server state: the answer text comes from
the caller (the only file reads are the bundled fonts). Output is plain document
content only: no macros, no external links or images (URLs are written as text)
and no formulas (cell text is always a string, so a model-written
``=HYPERLINK(...)`` can never execute in Excel).
"""

from __future__ import annotations

import html
import io
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_TABLE_ROWS = 2000
MAX_TABLE_COLS = 40
MAX_SHEET_NAME = 31
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class ExportError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


def _clean(text: str) -> str:
    return _CONTROL.sub("", str(text or ""))


# ------------------------------------------------------------------ parsing

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RULE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBER = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
_QUOTE = re.compile(r"^\s{0,3}>\s?(.*)$")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)\s*([\w+-]*)\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{1,}:?\s*\|\s*$")


def _split_row(line: str) -> List[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]
    cells = re.split(r"(?<!\\)\|", text)
    return [cell.replace("\\|", "|").strip() for cell in cells]


def _is_table_start(lines: List[str], index: int) -> bool:
    return (
        "|" in lines[index]
        and index + 1 < len(lines)
        and "|" in lines[index + 1]
        and bool(_TABLE_SEP.match(lines[index + 1]))
    )


def parse_blocks(markdown: str) -> List[Dict[str, Any]]:
    lines = _clean(markdown).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        fence = _FENCE.match(line)
        if fence:
            marker, language = fence.group(1), fence.group(2)
            body: List[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(marker):
                body.append(lines[i])
                i += 1
            i += 1  # closing fence (or end of input)
            blocks.append({"type": "code", "language": language, "text": "\n".join(body)})
            continue
        heading = _HEADING.match(line)
        if heading:
            blocks.append({"type": "heading", "level": len(heading.group(1)), "text": heading.group(2)})
            i += 1
            continue
        if _is_table_start(lines, i):
            header = _split_row(line)
            rows: List[List[str]] = []
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            blocks.append({"type": "table", "header": header, "rows": rows})
            continue
        if _RULE.match(line):
            blocks.append({"type": "rule"})
            i += 1
            continue
        bullet, number = _BULLET.match(line), _NUMBER.match(line)
        if bullet or number:
            pattern = _BULLET if bullet else _NUMBER
            items: List[Dict[str, Any]] = []
            while i < len(lines):
                match = pattern.match(lines[i])
                if not match:
                    break
                indent = len(match.group(1).replace("\t", "    "))
                items.append({"level": min(indent // 2, 2), "text": match.group(2).strip()})
                i += 1
            blocks.append({"type": "bullets" if bullet else "numbers", "items": items})
            continue
        if _QUOTE.match(line):
            quote: List[str] = []
            while i < len(lines) and _QUOTE.match(lines[i]):
                quote.append(_QUOTE.match(lines[i]).group(1))
                i += 1
            blocks.append({"type": "quote", "text": " ".join(part.strip() for part in quote if part.strip())})
            continue
        paragraph: List[str] = []
        while i < len(lines) and lines[i].strip():
            if (
                paragraph
                and (_HEADING.match(lines[i]) or _FENCE.match(lines[i]) or _BULLET.match(lines[i])
                     or _NUMBER.match(lines[i]) or _QUOTE.match(lines[i]) or _is_table_start(lines, i))
            ):
                break
            paragraph.append(lines[i].strip())
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(paragraph)})
    return blocks


_INLINE = re.compile(
    r"!\[([^\]]*)\]\([^)\s]*\)"              # image -> alt text
    r"|\[([^\]]+)\]\((https?://[^)\s]+)\)"   # link  -> text (url)
    r"|`([^`]+)`"                             # code
    r"|\*\*(.+?)\*\*"                         # bold
    r"|__(.+?)__"                             # bold
    r"|\*(?!\s)(.+?)(?<!\s)\*"                # italic
)


def inline_runs(text: str) -> List[Dict[str, Any]]:
    """Split inline Markdown into styled runs (links are flattened to text)."""
    runs: List[Dict[str, Any]] = []
    position = 0

    def add(value: str, **style: bool) -> None:
        if value:
            runs.append({"text": value, "bold": style.get("bold", False),
                         "italic": style.get("italic", False), "code": style.get("code", False)})

    for match in _INLINE.finditer(text):
        add(text[position:match.start()])
        image, label, url, code, bold1, bold2, italic = match.groups()
        if image is not None:
            add(image)
        elif label is not None:
            add(f"{label} ({url})")
        elif code is not None:
            add(code, code=True)
        elif bold1 is not None or bold2 is not None:
            add(bold1 or bold2, bold=True)
        else:
            add(italic, italic=True)
        position = match.end()
    add(text[position:])
    return runs


def plain_text(text: str) -> str:
    return "".join(run["text"] for run in inline_runs(text))


def has_table(markdown: str) -> bool:
    return any(block["type"] == "table" for block in parse_blocks(markdown))


# --------------------------------------------------------------------- docx

def _set_run_fonts(run: Any, name: str, east_asia: Optional[str] = None) -> None:
    from docx.oxml.ns import qn

    run.font.name = name
    properties = run._element.get_or_add_rPr()
    fonts = properties.find(qn("w:rFonts"))
    if fonts is not None and east_asia:
        fonts.set(qn("w:eastAsia"), east_asia)


def _add_runs(paragraph: Any, text: str, *, force_bold: bool = False) -> None:
    for run_spec in inline_runs(text):
        run = paragraph.add_run(run_spec["text"])
        run.bold = True if (run_spec["bold"] or force_bold) else None
        run.italic = True if run_spec["italic"] else None
        if run_spec["code"]:
            _set_run_fonts(run, "Consolas", "MS Gothic")


def _shade(paragraph: Any, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    paragraph._p.get_or_add_pPr().append(shading)


def _bottom_border(paragraph: Any) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "999999")):
        bottom.set(qn(key), value)
    borders.append(bottom)
    paragraph._p.get_or_add_pPr().append(borders)


def _list_style(kind: str, level: int) -> str:
    base = "List Bullet" if kind == "bullets" else "List Number"
    return base if level == 0 else f"{base} {level + 1}"


def markdown_to_docx(markdown: str, title: str = "") -> bytes:
    import docx
    from docx.shared import Pt

    blocks = parse_blocks(markdown)
    if not blocks:
        raise ExportError("CHAT_EXPORT_EMPTY", "nothing to export")
    document = docx.Document()
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    from docx.oxml.ns import qn

    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Yu Gothic")
    if title.strip():
        document.add_heading(plain_text(_clean(title).strip())[:150], 0)
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            document.add_heading(plain_text(block["text"]), min(block["level"], 4))
        elif kind == "paragraph":
            _add_runs(document.add_paragraph(), block["text"])
        elif kind in ("bullets", "numbers"):
            for item in block["items"]:
                _add_runs(document.add_paragraph(style=_list_style(kind, item["level"])), item["text"])
        elif kind == "table":
            columns = min(max([len(block["header"])] + [len(row) for row in block["rows"]]), MAX_TABLE_COLS)
            rows = block["rows"][:MAX_TABLE_ROWS]
            table = document.add_table(rows=1 + len(rows), cols=columns)
            table.style = "Table Grid"
            for column in range(columns):
                cell = table.rows[0].cells[column]
                _add_runs(cell.paragraphs[0], block["header"][column] if column < len(block["header"]) else "", force_bold=True)
            for row_index, row in enumerate(rows, 1):
                for column in range(columns):
                    _add_runs(table.rows[row_index].cells[column].paragraphs[0], row[column] if column < len(row) else "")
            document.add_paragraph()
        elif kind == "quote":
            _add_runs(document.add_paragraph(style="Quote"), block["text"])
        elif kind == "code":
            paragraph = document.add_paragraph()
            _shade(paragraph, "F2F2F2")
            run = paragraph.add_run(block["text"])
            _set_run_fonts(run, "Consolas", "MS Gothic")
            run.font.size = Pt(9)
        elif kind == "rule":
            _bottom_border(document.add_paragraph())
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# --------------------------------------------------------------------- xlsx

_INT = re.compile(r"^-?(0|[1-9]\d*)$")
_FLOAT = re.compile(r"^-?(0|[1-9]\d*)\.\d+$")


def _coerce(value: str) -> Any:
    """Only unambiguous numbers become numeric; ids, 007 and 1,250.5 stay text."""
    text = value.strip()
    if _INT.match(text) and len(text) <= 15:
        return int(text)
    if _FLOAT.match(text) and len(text) <= 17:
        return float(text)
    return value


def _put(sheet: Any, row: int, column: int, value: str, *, number: bool = True) -> Any:
    cell = sheet.cell(row=row, column=column)
    coerced = _coerce(value) if number else value
    cell.value = coerced
    if isinstance(coerced, str):
        # Force a text cell: an `=...` string must never become a formula.
        cell.data_type = "s"
    return cell


def _sheet_name(base: str, used: List[str]) -> str:
    name = re.sub(r"[\[\]\\*?/:]", " ", base).strip()[:MAX_SHEET_NAME] or "Sheet"
    candidate, counter = name, 2
    while candidate.lower() in (item.lower() for item in used):
        suffix = f" {counter}"
        candidate = f"{name[:MAX_SHEET_NAME - len(suffix)]}{suffix}"
        counter += 1
    used.append(candidate)
    return candidate


def _autosize(sheet: Any, widths: Dict[int, int]) -> None:
    from openpyxl.utils import get_column_letter

    for column, width in widths.items():
        sheet.column_dimensions[get_column_letter(column)].width = max(10, min(width + 2, 60))


def markdown_to_xlsx(markdown: str, title: str = "") -> bytes:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    blocks = parse_blocks(markdown)
    if not blocks:
        raise ExportError("CHAT_EXPORT_EMPTY", "nothing to export")
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    used: List[str] = []
    tables = [block for block in blocks if block["type"] == "table"]
    header_fill = PatternFill("solid", fgColor="E8EEF5")

    if tables:
        for number, block in enumerate(tables, 1):
            sheet = workbook.create_sheet(_sheet_name(f"Bảng {number}", used))
            columns = min(max([len(block["header"])] + [len(row) for row in block["rows"]]), MAX_TABLE_COLS)
            widths: Dict[int, int] = {}
            grid = [block["header"]] + block["rows"][:MAX_TABLE_ROWS]
            for row_index, row in enumerate(grid, 1):
                for column in range(1, columns + 1):
                    raw = plain_text(row[column - 1]) if column - 1 < len(row) else ""
                    cell = _put(sheet, row_index, column, raw, number=row_index > 1)
                    widths[column] = max(widths.get(column, 0), min(len(raw), 60))
                    if row_index == 1:
                        cell.font = Font(bold=True)
                        cell.fill = header_fill
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            _autosize(sheet, widths)
    else:
        sheet = workbook.create_sheet(_sheet_name("Nội dung", used))
        rows: List[str] = []
        if title.strip():
            rows.append(plain_text(_clean(title).strip())[:150])
        for block in blocks:
            kind = block["type"]
            if kind in ("heading", "paragraph", "quote"):
                rows.append(plain_text(block["text"]))
            elif kind == "bullets":
                rows += [f"{'  ' * item['level']}• {plain_text(item['text'])}" for item in block["items"]]
            elif kind == "numbers":
                rows += [f"{'  ' * item['level']}{n}. {plain_text(item['text'])}"
                         for n, item in enumerate(block["items"], 1)]
            elif kind == "code":
                rows += block["text"].split("\n")
        for row_index, text in enumerate(rows[: MAX_TABLE_ROWS], 1):
            cell = _put(sheet, row_index, 1, text, number=False)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if row_index == 1 and title.strip():
                cell.font = Font(bold=True)
        sheet.column_dimensions["A"].width = 100
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------- pdf

FONT_DIR = Path(__file__).resolve().parent / "export_fonts"
PDF_MAX_PAGES = 120
_PDF_CSS = """
@font-face { font-family: Body; src: url(DejaVuSans.ttf); }
@font-face { font-family: Body; font-weight: bold; src: url(DejaVuSans-Bold.ttf); }
@font-face { font-family: Body; font-style: italic; src: url(DejaVuSans-Oblique.ttf); }
@font-face { font-family: Mono; src: url(DejaVuSansMono.ttf); }
body { font-family: Body; font-size: 10.5pt; line-height: 1.4; }
h1 { font-size: 20pt; } h2 { font-size: 15pt; } h3 { font-size: 12.5pt; }
h4, h5, h6 { font-size: 11pt; }
p { margin-top: 4pt; margin-bottom: 4pt; }
li { margin-top: 2pt; }
.m { font-family: Mono; font-size: 9pt; }
.u { font-family: Body; font-size: 9pt; }
pre { background-color: #f2f2f2; padding: 6pt; margin-top: 6pt; margin-bottom: 6pt; }
blockquote { color: #555555; margin-left: 12pt; }
table { border-collapse: collapse; margin-top: 6pt; margin-bottom: 6pt; }
th, td { border: 1px solid #888888; padding: 3pt 5pt; font-size: 9.5pt; }
th { background-color: #e8eef5; }
"""

def _code_class(text: str) -> str:
    # The bundled monospace font has no Vietnamese glyphs; keep code that
    # contains them in the regular face rather than a mismatched fallback.
    return "m" if text.isascii() else "u"

def _html_inline(text: str) -> str:
    parts: List[str] = []
    for run in inline_runs(text):
        piece = html.escape(run["text"], quote=False)
        if run["code"]:
            piece = f'<span class="{_code_class(run["text"])}">{piece}</span>'
        if run["bold"]:
            piece = f"<b>{piece}</b>"
        if run["italic"]:
            piece = f"<i>{piece}</i>"
        parts.append(piece)
    return "".join(parts)

def _blocks_to_html(blocks: List[Dict[str, Any]], title: str) -> str:
    out: List[str] = []
    if title.strip():
        out.append(f"<h1>{html.escape(plain_text(_clean(title).strip())[:150], quote=False)}</h1>")
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            level = min(block["level"] + (1 if title.strip() else 0), 6)
            out.append(f"<h{level}>{_html_inline(block['text'])}</h{level}>")
        elif kind == "paragraph":
            out.append(f"<p>{_html_inline(block['text'])}</p>")
        elif kind in ("bullets", "numbers"):
            tag = "ul" if kind == "bullets" else "ol"
            items = "".join(
                f'<li style="margin-left: {item["level"] * 14}pt">{_html_inline(item["text"])}</li>'
                for item in block["items"]
            )
            out.append(f"<{tag}>{items}</{tag}>")
        elif kind == "quote":
            out.append(f"<blockquote><i>{_html_inline(block['text'])}</i></blockquote>")
        elif kind == "code":
            text = html.escape(block["text"], quote=False)
            out.append(f'<pre class="{_code_class(block["text"])}">{text}</pre>')
        elif kind == "table":
            columns = min(max([len(block["header"])] + [len(row) for row in block["rows"]]), MAX_TABLE_COLS)

            def cells(row: List[str], tag: str) -> str:
                return "".join(
                    f"<{tag}>{_html_inline(row[c]) if c < len(row) else ''}</{tag}>" for c in range(columns)
                )
            body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in block["rows"][:MAX_TABLE_ROWS])
            out.append(f"<table><tr>{cells(block['header'], 'th')}</tr>{body}</table>")
        elif kind == "rule":
            out.append("<hr>")
    return "<body>" + "".join(out) + "</body>"

def markdown_to_pdf(markdown: str, title: str = "") -> bytes:
    import fitz

    blocks = parse_blocks(markdown)
    if not blocks:
        raise ExportError("CHAT_EXPORT_EMPTY", "nothing to export")
    story = fitz.Story(
        html=_blocks_to_html(blocks, title), user_css=_PDF_CSS, archive=fitz.Archive(str(FONT_DIR)),
    )
    buffer = io.BytesIO()
    writer = fitz.DocumentWriter(buffer)
    media = fitz.paper_rect("a4")
    where = media + (54, 54, -54, -60)
    pages, more = 0, 1
    while more:
        device = writer.begin_page(media)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        pages += 1
        if pages >= PDF_MAX_PAGES:
            break
    writer.close()
    document = fitz.open(stream=buffer.getvalue(), filetype="pdf")
    try:
        total = document.page_count
        label_font = str(FONT_DIR / "DejaVuSans.ttf")
        for number, page in enumerate(document, 1):
            page.insert_text(
                (media.width / 2 - 14, media.height - 30), f"{number} / {total}",
                fontsize=8, fontname="dejavu", fontfile=label_font, color=(0.4, 0.4, 0.4),
            )
        heading = plain_text(_clean(title).strip())[:150] if title.strip() else "Meibook Chat"
        document.set_metadata({"title": heading, "producer": "Meibook Chat", "creator": "Meibook Chat"})
        try:
            document.subset_fonts()  # embed only the glyphs used (a full DejaVu set is ~3 MB)
        except Exception:
            pass
        return document.tobytes(deflate=True, garbage=3)
    finally:
        document.close()

# --------------------------------------------------------------------- pptx

SLIDE_W_IN, SLIDE_H_IN = 13.333, 7.5
SLIDE_LINE_BUDGET = 13        # body lines per slide at 20pt
SLIDE_CHARS_PER_LINE = 88
SLIDE_TABLE_ROWS = 9
SLIDE_CODE_LINES = 14
SLIDE_MAX = 80
SLIDE_TABLE_COLS = 8
_ACCENT = (0x03, 0x69, 0xA1)

def _lines_for(text: str, width: int = SLIDE_CHARS_PER_LINE) -> int:
    return max(1, math.ceil(len(text) / width))

def plan_slides(blocks: List[Dict[str, Any]], deck_title: str) -> List[Dict[str, Any]]:
    """Group blocks into slides: each H1/H2 starts one; long content continues on the next."""
    slides: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    title = deck_title.strip()

    def new_slide(slide_title: str, base: Optional[str] = None, part: int = 1) -> Dict[str, Any]:
        slide = {"title": slide_title, "base": base or slide_title, "part": part, "items": [], "lines": 0}
        slides.append(slide)
        return slide

    def room(extra: int) -> Dict[str, Any]:
        nonlocal current
        if current is None:
            current = new_slide(title or "Meibook Chat")
        elif current["items"] and current["lines"] + extra > SLIDE_LINE_BUDGET:
            part = current["part"] + 1
            current = new_slide(f"{current['base']} ({part})", current["base"], part)
        return current

    def add(item: Dict[str, Any], lines: int) -> None:
        slide = room(lines)
        slide["items"].append(item)
        slide["lines"] += lines

    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            text = plain_text(block["text"])
            if block["level"] <= 2:
                if block["level"] == 1 and not title and not slides and current is None:
                    title = text  # the answer's own H1 becomes the deck title
                current = new_slide(text)
            else:
                add({"kind": "text", "text": text, "bold": True}, _lines_for(text))
        elif kind == "paragraph":
            text = plain_text(block["text"])
            add({"kind": "text", "text": text}, _lines_for(text))
        elif kind in ("bullets", "numbers"):
            for number, item in enumerate(block["items"], 1):
                text = plain_text(item["text"])
                add({"kind": "bullet", "text": text, "level": item["level"],
                     "number": number if kind == "numbers" else 0}, _lines_for(text, SLIDE_CHARS_PER_LINE - 6 * item["level"]))
        elif kind == "quote":
            text = plain_text(block["text"])
            add({"kind": "text", "text": text, "italic": True}, _lines_for(text))
        elif kind == "code":
            code_lines = block["text"].split("\n")
            for start in range(0, max(len(code_lines), 1), SLIDE_CODE_LINES):
                chunk = code_lines[start:start + SLIDE_CODE_LINES]
                add({"kind": "code", "text": "\n".join(chunk)}, len(chunk) + 1)
        elif kind == "table":
            columns = min(max([len(block["header"])] + [len(row) for row in block["rows"]]), SLIDE_TABLE_COLS)

            def row_of(row: List[str]) -> List[str]:
                return [plain_text(row[c]) if c < len(row) else "" for c in range(columns)]

            body = [row_of(row) for row in block["rows"][:MAX_TABLE_ROWS]] or [[""] * columns]
            for start in range(0, len(body), SLIDE_TABLE_ROWS):
                if current is not None and current["items"]:
                    part = current["part"] + 1
                    current = new_slide(f"{current['base']} ({part})", current["base"], part)
                slide = room(SLIDE_LINE_BUDGET)
                slide["items"].append({"kind": "table", "header": row_of(block["header"]), "rows": body[start:start + SLIDE_TABLE_ROWS]})
                slide["lines"] = SLIDE_LINE_BUDGET
        # rules carry no content for slides
        if len(slides) > SLIDE_MAX:
            break
    return [slide for slide in slides[:SLIDE_MAX] if slide["items"]] or []

def _pptx_font(run: Any, size: int, *, bold: bool = False, italic: bool = False, mono: bool = False,
               color: Optional[tuple] = None) -> None:
    from pptx.dml.color import RGBColor
    from pptx.oxml.ns import qn
    from pptx.util import Pt

    run.font.size = Pt(size)
    run.font.bold = True if bold else None
    run.font.italic = True if italic else None
    run.font.name = "Consolas" if mono else "Calibri"
    properties = run._r.get_or_add_rPr()
    for old in properties.findall(qn("a:ea")):
        properties.remove(old)
    east = properties.makeelement(qn("a:ea"), {"typeface": "MS Gothic" if mono else "Yu Gothic"})
    latin = properties.find(qn("a:latin"))
    if latin is not None:
        latin.addnext(east)
    else:
        properties.append(east)
    if color:
        run.font.color.rgb = RGBColor(*color)

def _pptx_bullet(paragraph: Any, level: int, number: int) -> None:
    from pptx.oxml.ns import qn

    properties = paragraph._p.get_or_add_pPr()
    properties.set("marL", str(342900 + level * 342900))
    properties.set("indent", "-285750")
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for old in properties.findall(qn(tag)):
            properties.remove(old)
    if number:
        bullet = properties.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod", "startAt": str(number)})
    else:
        bullet = properties.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"})
    properties.append(bullet)

def _slide_title(slide: Any, text: str, *, width: float = SLIDE_W_IN - 1.4, size: int = 30) -> None:
    from pptx.util import Inches

    shape = slide.shapes.title
    shape.left, shape.top, shape.width, shape.height = Inches(0.7), Inches(0.4), Inches(width), Inches(1.0)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.alignment = 1  # left
    run = paragraph.add_run()
    run.text = text
    _pptx_font(run, size, bold=True, color=_ACCENT)

def markdown_to_pptx(markdown: str, title: str = "") -> bytes:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches, Pt

    blocks = parse_blocks(markdown)
    if not blocks:
        raise ExportError("CHAT_EXPORT_EMPTY", "nothing to export")
    deck_title = plain_text(_clean(title).strip())[:150] if title.strip() else ""
    plan_title = deck_title
    slides = plan_slides(blocks, deck_title)
    if not slides:
        raise ExportError("CHAT_EXPORT_EMPTY", "nothing to export")
    if not deck_title and blocks[0]["type"] == "heading" and blocks[0]["level"] == 1:
        plan_title = plain_text(blocks[0]["text"])

    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(SLIDE_W_IN), Inches(SLIDE_H_IN)
    title_layout, content_layout = presentation.slide_layouts[0], presentation.slide_layouts[5]

    # Cover slide: the chat/answer title, so the file is never untitled.
    cover = presentation.slides.add_slide(title_layout)
    cover_title = cover.shapes.title
    cover_title.left, cover_title.top, cover_title.width, cover_title.height = Inches(0.9), Inches(2.4), Inches(SLIDE_W_IN - 1.8), Inches(1.6)
    cover_title.text_frame.clear()
    cover_title.text_frame.word_wrap = True
    cover_title.text_frame.paragraphs[0].alignment = 1
    cover_run = cover_title.text_frame.paragraphs[0].add_run()
    cover_run.text = plan_title or "Meibook Chat"
    _pptx_font(cover_run, 40, bold=True, color=_ACCENT)
    subtitle = cover.placeholders[1]
    subtitle.left, subtitle.top, subtitle.width, subtitle.height = Inches(0.9), Inches(4.1), Inches(SLIDE_W_IN - 1.8), Inches(0.8)
    subtitle.text_frame.clear()
    subtitle.text_frame.paragraphs[0].alignment = 1
    subtitle_run = subtitle.text_frame.paragraphs[0].add_run()
    subtitle_run.text = "Meibook Chat"
    _pptx_font(subtitle_run, 20, color=(0x66, 0x70, 0x85))

    body_width = SLIDE_W_IN - 1.4
    for planned in slides:
        slide = presentation.slides.add_slide(content_layout)
        _slide_title(slide, planned["title"])
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.4), Inches(1.4), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor(*_ACCENT)
        bar.line.fill.background()
        size = 20 if planned["lines"] <= 9 else 18 if planned["lines"] <= SLIDE_LINE_BUDGET else 16
        cursor = {"top": 1.65}
        group: List[Dict[str, Any]] = []

        def flush_text() -> None:
            if not group:
                return
            top = cursor["top"]
            box = slide.shapes.add_textbox(Inches(0.7), Inches(top), Inches(body_width), Inches(SLIDE_H_IN - top - 0.4))
            frame = box.text_frame
            frame.word_wrap = True
            used = 0
            for index, item in enumerate(group):
                paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
                run = paragraph.add_run()
                run.text = item["text"]
                _pptx_font(run, size, bold=item.get("bold", False), italic=item.get("italic", False))
                if item["kind"] == "bullet":
                    _pptx_bullet(paragraph, item["level"], item["number"])
                paragraph.space_after = Pt(6)
                used += _lines_for(item["text"], SLIDE_CHARS_PER_LINE - 6 * item.get("level", 0))
            cursor["top"] = top + used * size * 1.45 / 72 + 0.12 * len(group) + 0.1
            group.clear()

        for item in planned["items"]:
            if item["kind"] in ("text", "bullet"):
                group.append(item)
                continue
            flush_text()
            top = cursor["top"]
            if item["kind"] == "table":
                columns = len(item["header"])
                rows = len(item["rows"]) + 1
                font = 16 if columns <= 4 else 13 if columns <= 6 else 11
                height = min(0.5 * rows, SLIDE_H_IN - top - 0.4)
                table = slide.shapes.add_table(rows, columns, Inches(0.7), Inches(top), Inches(body_width), Inches(height)).table
                for column in range(columns):
                    table.columns[column].width = Inches(body_width / columns)
                for row_index, values in enumerate([item["header"]] + item["rows"]):
                    for column, value in enumerate(values):
                        cell = table.cell(row_index, column)
                        cell.text_frame.clear()
                        cell.text_frame.word_wrap = True
                        run = cell.text_frame.paragraphs[0].add_run()
                        run.text = value
                        _pptx_font(run, font, bold=row_index == 0)
                cursor["top"] = top + height + 0.2
            else:  # code
                code_lines = item["text"].split("\n")
                height = min(0.27 * len(code_lines) + 0.3, SLIDE_H_IN - top - 0.4)
                box = slide.shapes.add_textbox(Inches(0.7), Inches(top), Inches(body_width), Inches(height))
                box.fill.solid()
                box.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2)
                box.text_frame.word_wrap = True
                for index, line in enumerate(code_lines):
                    paragraph = box.text_frame.paragraphs[0] if index == 0 else box.text_frame.add_paragraph()
                    run = paragraph.add_run()
                    run.text = line
                    _pptx_font(run, 14, mono=True)
                cursor["top"] = top + height + 0.15
        flush_text()
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()

# ---------------------------------------------------------------- filenames

def export_filename(fmt: str, title: str = "", date: Optional[str] = None) -> str:
    stamp = date or datetime.now().strftime("%Y%m%d")
    words = re.sub(r"[^\w\s-]", " ", _clean(title), flags=re.UNICODE)
    slug = re.sub(r"\s+", "-", words.strip()).strip("-_")[:60].strip("-_") or "meibook-chat"
    return f"{slug}-{stamp}.{fmt}"
