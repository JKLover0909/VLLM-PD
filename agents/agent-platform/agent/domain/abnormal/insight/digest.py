"""Bản tin tổng hợp tình hình sự cố bất thường (Abnormal Digest)."""
from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING
from ..labels import level_label, step_label
from .stuck import get_stuck_reports

if TYPE_CHECKING:
    from ..client import AbnormalClient


def build_digest(client: AbnormalClient) -> dict:
    """Tạo bản tin tổng hợp sự cố bất thường phục vụ ca làm việc hoặc giao ban sáng."""
    now = dt.datetime.now()
    stuck = get_stuck_reports(client, max_limit=30)

    # Thống kê tổng quan sản phẩm
    try:
        raw_prod = client.get_product_reports(limit=100)
        active_prod = [r for r in raw_prod if (r.get("Progress") or "").strip() != "100%"]
    except Exception:
        active_prod = []

    level_counts = {"S": 0, "S-1": 0, "A": 0, "B-1": 0, "B-2": 0,
                    "C-1": 0, "C-2": 0, "other": 0}
    for r in active_prod:
        lvl = level_label((r.get("Abnormal_Level") or "other").strip())
        if lvl in level_counts:
            level_counts[lvl] += 1
        else:
            level_counts["other"] += 1

    return {
        "date": now.strftime("%d/%m/%Y %H:%M"),
        "total_active": len(active_prod),
        "level_counts": level_counts,
        "stuck_count": len(stuck),
        "stuck_items": [
            {
                **item,
                "level": level_label(item.get("level")),
                "step_name": step_label(item.get("step_name")),
            }
            for item in stuck[:10]
        ],
    }


def render_markdown(digest: dict) -> str:
    """Định dạng bản tin dạng Markdown sạch (không emoji)."""
    lines = [
        f"# BẢN TIN SỰ CỐ BẤT THƯỜNG — {digest.get('date')}",
        "",
        f"**Tổng số báo cáo đang xử lý:** {digest.get('total_active', 0)}",
        "",
        "### Phân bố theo cấp độ:",
    ]
    counts = digest.get("level_counts", {})
    for lvl, count in counts.items():
        if count > 0:
            lines.append(f"- Cấp {lvl}: {count} báo cáo")

    lines.append("")
    lines.append(f"### Các trường hợp tồn đọng cần ưu tiên ({digest.get('stuck_count', 0)}):")
    stuck_items = digest.get("stuck_items", [])
    if not stuck_items:
        lines.append("- Không có báo cáo nào bị tồn đọng quá hạn.")
    else:
        for idx, item in enumerate(stuck_items, 1):
            fid = item.get("form_id")
            lvl = level_label(item.get("level"))
            step = step_label(item.get("step_name"))
            pic = item.get("pic")
            days = item.get("days_open")
            lines.append(f"{idx}. [{lvl}] Form {fid} — Bước: {step} — Phụ trách: {pic} (Mở {days} ngày)")

    return "\n".join(lines)


def render_html(digest: dict) -> str:
    """Định dạng bản tin dạng HTML nhúng trực tiếp."""
    md_text = render_markdown(digest)
    html_lines = ["<div class='abnormal-digest' style='font-family:sans-serif;line-height:1.5;'>"]
    for l in md_text.split("\n"):
        if l.startswith("# "):
            html_lines.append(f"<h2>{l[2:]}</h2>")
        elif l.startswith("### "):
            html_lines.append(f"<h4>{l[4:]}</h4>")
        elif l.startswith("- "):
            html_lines.append(f"<li>{l[2:]}</li>")
        elif l.strip():
            html_lines.append(f"<p>{l}</p>")
    html_lines.append("</div>")
    return "\n".join(html_lines)
