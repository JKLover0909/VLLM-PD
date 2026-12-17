"""Server-side calendar facts for Work. The model never guesses today's date."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
_WEEKDAYS = {
    "vi": ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"),
    "ja": ("月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"),
}


def now() -> datetime:
    return datetime.now(TZ)


def _range(label: str, start: date, end: date) -> str:
    return f"{label}: {start.isoformat()} → {end.isoformat()}"


def context(moment: datetime, language: str = "vi") -> str:
    ja = language == "ja"
    today = moment.astimezone(TZ).date()
    month_start = today.replace(day=1)
    prev_end = month_start - timedelta(days=1)
    prev_start = prev_end.replace(day=1)
    week_start = today - timedelta(days=today.weekday())
    last_week_start = week_start - timedelta(days=7)
    labels = (
        ("今日", "昨日", "今週", "先週", "今月", "先月", "過去7日")
        if ja else
        ("hôm nay", "hôm qua", "tuần này", "tuần trước", "tháng này", "tháng trước", "7 ngày qua")
    )
    lines = [
        _range(labels[0], today, today),
        _range(labels[1], today - timedelta(days=1), today - timedelta(days=1)),
        _range(labels[2], week_start, today),
        _range(labels[3], last_week_start, week_start - timedelta(days=1)),
        _range(labels[4], month_start, today),
        _range(labels[5], prev_start, prev_end),
        _range(labels[6], today - timedelta(days=6), today),
    ]
    weekday = _WEEKDAYS["ja" if ja else "vi"][today.weekday()]
    if ja:
        return (
            f"現在: {today.isoformat()} ({weekday}) Asia/Ho_Chi_Minh。相対的な期間はサーバーが計算した次の範囲を使う。\n"
            + "\n".join(lines)
            + "\nデータ源ごとに最新のデータ時点がある。範囲がそれより新しい場合は、"
              "データ時点までしか確認できないことを回答に明記し、空の結果を「なし」と解釈しない。"
              "期間が明確なら聞き返さず、すぐにツールを呼ぶ。"
        )
    return (
        f"Hiện tại: {today.isoformat()} ({weekday}), múi giờ Asia/Ho_Chi_Minh. "
        "Khi người dùng nói thời gian tương đối, dùng đúng các khoảng do server tính sau:\n"
        + "\n".join(lines)
        + "\nMỗi nguồn có mốc dữ liệu riêng. Nếu khoảng thời gian vượt mốc dữ liệu của nguồn, "
          "chỉ truy vấn đến mốc đó, nêu rõ trong câu trả lời và không coi kết quả trống là không phát sinh. "
          "Khi khoảng thời gian đã rõ, không hỏi lại về tháng hay ngày cụ thể; gọi công cụ ngay."
    )
