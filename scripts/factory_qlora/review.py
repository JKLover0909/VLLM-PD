"""Export a bilingual review workbook and read back decisions on unchanged topics."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .catalog import PRINCIPLES, ROOT, catalog
from .cases import EXPLAIN

DOMAINS = {"QA": "Chất lượng", "MES": "Sản xuất", "WMS": "Kho", "MMS": "Bảo trì"}
STATES = ("Chờ duyệt", "Duyệt", "Cần sửa", "Loại")
HEADERS = ("Mã", "Phạm vi", "Tiếng Việt", "日本語", "Quyết định", "Người duyệt",
           "Góp ý / căn cứ sửa", "Nguồn đối chiếu", "Phiên bản")
FIRST = 4


def fields(topic):
    """Tie the decision to both translations and the exact local evidence."""
    values = (topic.key, topic.kind, "\n\n".join(topic.vi), "\n\n".join(topic.ja), topic.source)
    evidence = ""
    if not topic.source.startswith("https://"):
        file, span = topic.source.rsplit(":", 1)
        first, *last = map(int, span.split("-"))
        end = last[0] if last else first
        lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
        if not 1 <= first <= end <= len(lines):
            raise ValueError(f"Invalid source for {topic.key}")
        evidence = "\n".join(lines[first - 1:end])
    revision = hashlib.sha256(json.dumps([values, evidence]).encode()).hexdigest()
    return (*values, revision)


def export_review(path):
    import xlsxwriter

    topics = catalog()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream, xlsxwriter.Workbook(stream, {"strings_to_urls": False}) as book:
        def style(fill, color="#15354A", size=11, bold=False, align="left"):
            return book.add_format(dict(font_name="Calibri", font_size=size, font_color=color,
                                        bg_color=fill, bold=bold, align=align, valign="vcenter",
                                        text_wrap=True, indent=int(align == "left"),
                                        bottom=1, bottom_color="#CBDDE4"))

        title = style("#113349", "#FFFFFF", 16, True)
        header = style("#136C73", "#FFFFFF", 11, True)
        note = style("#E0F2F1")
        body = [style("#FFFFFF"), style("#F4F8FB")]
        edit = style("#FFF4D8", "#743E07")
        number = style("#EEF5FA", align="center", bold=True)
        dash = book.add_worksheet("Hướng dẫn")
        dash.hide_gridlines(2)
        dash.set_column(0, 0, 29)
        dash.set_column(1, 5, 17)
        dash.set_row(0, 39)
        dash.merge_range("A1:F1", "Meibook   /   Duyệt kiến thức Việt – Nhật", title)
        instructions = (
            "Mở trang chuyên môn. Kiểm tra câu hỏi, câu trả lời của cả hai ngôn ngữ và đối chiếu nguồn ở cột H.",
            "Điền các ô vàng. Chọn Duyệt khi đồng ý cả hai bản và ghi tên ở cột F. Với Cần sửa, ghi đề xuất ở cột G.",
            "Nguyên lý dùng cho kiến thức nền. Mục Theo phiên bản gắn với tài liệu, cách tính hoặc hành vi của hệ thống.",
            "Giữ nguyên cột A–D và H–I để đối chiếu phiên bản. Lưu thành bản sao sau khi duyệt. Số Duyệt dưới đây cần có tên người duyệt.",
        )
        for i, text in enumerate(instructions, 1):
            dash.set_row(i, 38)
            dash.merge_range(i, 0, i, 5, text, note if i % 2 else body[0])
        dash.set_row(6, 27)
        dash.write_row(6, 0, ["Chuyên môn", "Tổng", "Chờ duyệt", "Duyệt", "Cần sửa", "Loại"], header)
        for offset, (domain, label) in enumerate(DOMAINS.items()):
            items = [topic for topic in topics if topic.domain == domain]
            end = FIRST + len(items) - 1
            line = 7 + offset
            dash.set_row(line, 29)
            dash.write(line, 0, f"{domain}  /  {label}", body[offset % 2])
            dash.write_formula(line, 1, f"=COUNTA({domain}!A{FIRST}:A{end})", number, len(items))
            for column, state in enumerate(STATES, 2):
                area = f"{domain}!E{FIRST}:E{end}"
                formula = f'=COUNTIF({area},"{state}")'
                if state == "Duyệt":
                    formula = f'=COUNTIFS({area},"Duyệt",{domain}!F{FIRST}:F{end},"<>")'
                dash.write_formula(line, column, formula, number, len(items) if column == 2 else 0)
            sheet = book.add_worksheet(domain)
            sheet.hide_gridlines(2)
            sheet.set_tab_color("#136C73")
            sheet.freeze_panes(FIRST - 1, 1)
            for col, width in enumerate((23, 17, 53, 53, 19, 21, 39, 49, 15)):
                sheet.set_column(col, col, width, None, {"hidden": col == 8})
            sheet.set_row(0, 36)
            sheet.merge_range("A1:H1", f"{domain}   /   {label}", title)
            sheet.set_row(1, 28)
            sheet.merge_range("A2:H2", "Duyệt cả hai ngôn ngữ ở cột E. Ghi tên ở F và nội dung cần sửa ở G. Nguồn nội bộ ghi đường dẫn và số dòng trong Meibook.", note)
            sheet.set_row(2, 27)
            sheet.write_row(2, 0, HEADERS, header)
            sheet.autofilter(f"A3:I{end}")
            for row, topic in enumerate(items, FIRST - 1):
                key, kind, vi, ja, source, revision = fields(topic)
                fmt = body[row % 2]
                sheet.set_row(row, 158)
                sheet.write_row(row, 0, (key, kind, vi, ja), fmt)
                sheet.write_row(row, 4, (STATES[0], "", ""), edit)
                if source.startswith("https://"):
                    sheet.write_url(row, 7, source, fmt)
                else:
                    sheet.write(row, 7, source, fmt)
                sheet.write(row, 8, revision)
            sheet.data_validation(f"E{FIRST}:E{end}", {"validate": "list", "source": list(STATES)})
            for col, limit in (("F", 80), ("G", 800)):
                sheet.data_validation(f"{col}{FIRST}:{col}{end}", {
                    "validate": "length", "criteria": "<=", "value": limit,
                })
            sheet.repeat_rows(0, 2)
            sheet.set_paper(8)
            sheet.set_landscape()
            sheet.fit_to_pages(1, 0)
        dash.set_row(11, 30)
        dash.write(11, 0, "Tổng cộng", header)
        for col, letter in enumerate("BCDEF", 1):
            total = len(topics) if col < 3 else 0
            dash.write_formula(11, col, f"=SUM({letter}8:{letter}11)", header, total)
        dash.set_landscape()
        dash.fit_to_pages(1, 1)


def decisions(path):
    """Reject stale, duplicate, missing, edited or formula-based review rows."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        topics = {t.key: t for t in catalog()}
        result = {}
        for domain in DOMAINS:
            sheet = book[domain]
            if tuple(cell.value for cell in sheet[FIRST - 1][:9]) != HEADERS:
                raise ValueError(f"Unexpected headers in {domain}")
            for row in sheet.iter_rows(min_row=FIRST, max_col=9, values_only=True):
                if all(value is None for value in row):
                    continue
                key, kind, vi, ja, state, reviewer, notes, source, revision = row
                if key not in topics or key in result or topics[key].domain != domain:
                    raise ValueError(f"Invalid or duplicate ID in {domain}: {key}")
                if (key, kind, vi, ja, source, revision) != fields(topics[key]):
                    raise ValueError(f"Changed content or evidence for {key}. Review the new version.")
                if state not in STATES:
                    raise ValueError(f"Invalid decision for {key}")
                for value, limit in ((reviewer, 80), (notes, 800)):
                    if value is not None and (not isinstance(value, str) or value.startswith("=") or len(value) > limit):
                        raise ValueError(f"Invalid review field for {key}")
                if state == "Duyệt" and not (reviewer or "").strip():
                    raise ValueError(f"Missing reviewer for {key}")
                if state == "Cần sửa" and not (notes or "").strip():
                    raise ValueError(f"Missing correction for {key}")
                result[key] = state
        if topics.keys() != result.keys():
            raise ValueError("Incomplete review workbook")
        return result
    finally:
        book.close()


def approved_topics(path):
    states = decisions(path)
    return [topic for topic in catalog() if states[topic.key] == "Duyệt"]


def export_seeds(path, output):
    """Only the reviewed wording of stable principles may seed future SFT."""
    seeds = []
    for topic in approved_topics(path):
        if topic.key not in PRINCIPLES:
            continue
        for lang in ("vi", "ja"):
            question, answer = topic.text(lang)
            messages = [{"role": "system", "content": EXPLAIN},
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer}]
            seeds.append(dict(id=topic.key, lang=lang, source=topic.source,
                              version=fields(topic)[-1], messages=messages))
    if not seeds:
        raise ValueError("No approved principles to export")
    with output.open("x", encoding="utf-8") as stream:
        for seed in seeds:
            stream.write(json.dumps(seed, ensure_ascii=False) + "\n")
    return len(seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "check", "seeds"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        export_review(args.file)
    elif args.action == "seeds":
        if not args.out:
            parser.error("Specify --out for the approved dataset")
        try:
            print(export_seeds(args.file, args.out), "approved examples")
        except ValueError as exc:
            parser.error(str(exc))
    print(dict(Counter(decisions(args.file).values())))
