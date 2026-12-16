from __future__ import annotations

from collections import defaultdict
import datetime as dt
from typing import Any, Callable


def _parse_date(val: Any) -> dt.date:
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return dt.date.fromisoformat(val.strip()[:10])
        except (ValueError, TypeError):
            pass
    return dt.date.today()


def compute_compliance_kpis(rows: list[dict], language: str = "vi") -> dict:
    eligible = [
        r for r in rows
        if r.get("IS_ACTIVE") == "Y"
        and r.get("IS_ARCHIVE") == "N"
        and r.get("CALIBRATION_STATUS_CALC") != "No need calibration"
    ]
    total_eligible = len(eligible)
    overdue = sum(1 for r in eligible if r.get("IS_OVERDUE") == "Y")
    compliant = sum(1 for r in eligible if r.get("IS_OVERDUE") == "N")

    if total_eligible == 0:
        compliance_rate = "—"
    else:
        rate = round((compliant * 100.0) / total_eligible, 1)
        if language == "vi":
            compliance_rate = f"{rate:.1f}".replace(".", ",") + "%"
        else:
            compliance_rate = f"{rate:.1f}%"

    return {
        "total_eligible": total_eligible,
        "compliant": compliant,
        "overdue": overdue,
        "compliance_rate": compliance_rate,
    }


def build_forecast_chart(
    rows: list[dict],
    current_month: str | None = None,
    language: str = "vi",
) -> dict:
    if current_month:
        try:
            start_year = int(current_month[:4])
            start_month = int(current_month[5:7])
        except (ValueError, TypeError):
            today = dt.date.today()
            start_year, start_month = today.year, today.month
    else:
        today = dt.date.today()
        start_year, start_month = today.year, today.month

    workload_by_month: dict[str, int] = defaultdict(int)
    carryover_by_month: dict[str, int] = defaultdict(int)
    due_by_month: dict[str, int] = defaultdict(int)
    for r in rows:
        fm = str(r.get("FORECAST_MONTH") or "")[:7]
        try:
            wl = int(r.get("EXPECTED_WORKLOAD") or 0)
        except (ValueError, TypeError):
            wl = 0
        try:
            co = int(r.get("OVERDUE_CARRYOVER") or 0)
        except (ValueError, TypeError):
            co = 0
        try:
            due = int(r.get("EXPECTED_DUE_COUNT") or 0)
        except (ValueError, TypeError):
            due = 0
        workload_by_month[fm] += wl
        carryover_by_month[fm] += co
        due_by_month[fm] += due

    chart_rows = []
    for i in range(12):
        total_m = (start_year * 12 + (start_month - 1)) + i
        y = total_m // 12
        m = (total_m % 12) + 1
        month_key = f"{y:04d}-{m:02d}"
        display_month = f"{m:02d}/{y:04d}"
        chart_rows.append({
            "month": display_month,
            "count": workload_by_month.get(month_key, 0),
            "carryover": carryover_by_month.get(month_key, 0),
            "due": due_by_month.get(month_key, 0),
        })

    title = (
        "Dự báo tải hiệu chuẩn 12 tháng tới (Số máy đến hạn)"
        if language == "vi"
        else "今後12ヶ月の校正負荷予測（対象機器数）"
    )

    return {
        "id": "workload_forecast_12m",
        "title": title,
        "label_key": "month",
        "value_key": "count",
        "rows": chart_rows,
    }


def build_department_matrix(rows: list[dict], language: str = "vi") -> dict:
    dept_totals: dict[str, int] = defaultdict(int)
    dept_overdue: dict[str, int] = defaultdict(int)

    for r in rows:
        if (
            r.get("IS_ACTIVE") == "Y"
            and r.get("IS_ARCHIVE") == "N"
            and r.get("CALIBRATION_STATUS_CALC") != "No need calibration"
        ):
            dept = str(r.get("DEPARTMENT_NAME") or "Unknown")
            dept_totals[dept] += 1
            if r.get("IS_OVERDUE") == "Y":
                dept_overdue[dept] += 1

    matrix_rows = []
    for dept, total in dept_totals.items():
        overdue = dept_overdue.get(dept, 0)
        pct = round((overdue * 100.0) / total, 1) if total > 0 else 0.0
        matrix_rows.append({"label": dept, "values": [pct], "_total": total})

    matrix_rows.sort(key=lambda r: (r["values"][0], r["_total"], r["label"]), reverse=True)
    cleaned_rows = [{"label": r["label"], "values": r["values"]} for r in matrix_rows]

    col_name = "% Quá hạn" if language == "vi" else "% 遅延"
    row_label = "Bộ phận" if language == "vi" else "部門"
    title = "Tỷ lệ quá hạn theo Bộ phận (%)" if language == "vi" else "部門別遅延率 (%)"

    return {
        "id": "dept_overdue_heatmap",
        "title": title,
        "row_label": row_label,
        "columns": [col_name],
        "max_value": 100,
        "heatmap": True,
        "rows": cleaned_rows,
    }


def _format_days_to_due(days_val, language: str = "vi") -> str:
    try:
        d = int(days_val if days_val is not None else 999999)
    except (ValueError, TypeError):
        return "—"
    if d == 999999:
        return "—"
    if d < 0:
        return f"quá hạn {abs(d)} ngày" if language == "vi" else f"{abs(d)}日超過"
    if d == 0:
        return "đến hạn hôm nay" if language == "vi" else "本日期限"
    return f"còn {d} ngày" if language == "vi" else f"残り{d}日"


def build_urgent_actions(
    rows: list[dict],
    language: str = "vi",
) -> tuple[dict, list[dict]]:
    risk_map = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}

    # Lọc bỏ các dòng không có mức độ rủi ro (NONE hoặc rỗng)
    valid_rows = [
        r for r in rows
        if str(r.get("RISK_LEVEL") or "").upper() in risk_map
    ]

    def _sort_key(r: dict) -> tuple[int, int]:
        risk = str(r.get("RISK_LEVEL") or "").upper()
        try:
            days = int(r.get("DAYS_TO_DUE") if r.get("DAYS_TO_DUE") is not None else 999999)
        except (ValueError, TypeError):
            days = 999999
        return (risk_map.get(risk, 99), days)

    sorted_actions = sorted(valid_rows, key=_sort_key)

    pills = []
    for r in sorted_actions[:3]:
        mid = str(r.get("INSTRUMENT_ID") or "")
        if not mid:
            continue
        code = str(r.get("ACTION_CODE") or "").upper()
        if language == "ja":
            if code == "ESCALATE":
                action = f"{mid}の校正結果を入力"
            elif code == "NO_PENDING_RECORD":
                action = f"{mid}の詳細を確認"
            elif code == "PREPARE_DOCS":
                action = f"{mid}の書類を補足"
            else:
                action = f"{mid}の詳細を確認"
        else:
            if code == "ESCALATE":
                action = f"Nhập hiệu chuẩn cho {mid}"
            elif code == "NO_PENDING_RECORD":
                action = f"Xem chi tiết máy {mid}"
            elif code == "PREPARE_DOCS":
                action = f"Bổ sung chứng từ cho {mid}"
            else:
                action = f"Xem chi tiết máy {mid}"
        pills.append({"mid": mid, "action": action})

    if language == "ja":
        columns = ["機器ID", "機器名", "部門", "重要度", "期日/遅延", "推奨アクション"]
        table_rows = [
            {
                "機器ID": r.get("INSTRUMENT_ID") or "",
                "機器名": r.get("INSTRUMENT_NAME") or "",
                "部門": r.get("DEPARTMENT_NAME") or "",
                "重要度": r.get("RISK_LEVEL") or "",
                "期日/遅延": _format_days_to_due(r.get("DAYS_TO_DUE"), "ja"),
                "推奨アクション": r.get("ACTION_TEXT") or "",
            }
            for r in sorted_actions[:50]
        ]
        title = "緊急アクションリスト（要対応）"
    else:
        columns = ["Mã máy", "Tên máy", "Bộ phận", "Mức độ", "Còn/quá hạn", "Hành động đề xuất"]
        table_rows = [
            {
                "Mã máy": r.get("INSTRUMENT_ID") or "",
                "Tên máy": r.get("INSTRUMENT_NAME") or "",
                "Bộ phận": r.get("DEPARTMENT_NAME") or "",
                "Mức độ": r.get("RISK_LEVEL") or "",
                "Còn/quá hạn": _format_days_to_due(r.get("DAYS_TO_DUE"), "vi"),
                "Hành động đề xuất": r.get("ACTION_TEXT") or "",
            }
            for r in sorted_actions[:50]
        ]
        title = "Danh mục hành động khẩn cấp (Cần xử lý)"

    table = {
        "id": "urgent_actions",
        "title": title,
        "columns": columns,
        "rows": table_rows,
    }

    return table, pills


def analyze_urgent_actions(rows: list[dict], language: str = "vi") -> str:
    """Suy luận, phân tích rủi ro và khuyến nghị hành động từ danh mục việc khẩn cấp."""
    valid_rows = [
        r for r in rows
        if str(r.get("RISK_LEVEL") or "").upper() in ("HIGH", "MEDIUM", "LOW")
    ]
    if not valid_rows:
        return "Hiện tại không có việc hiệu chuẩn nào trong danh mục khẩn cấp. Toàn bộ thiết bị đang đảm bảo tiến độ." if language == "vi" else "現在、緊急対応が必要な校正タスクはありません。すべての設備が正常に進捗しています。"

    high_items = [r for r in valid_rows if str(r.get("RISK_LEVEL") or "").upper() == "HIGH"]
    med_items = [r for r in valid_rows if str(r.get("RISK_LEVEL") or "").upper() == "MEDIUM"]
    low_items = [r for r in valid_rows if str(r.get("RISK_LEVEL") or "").upper() == "LOW"]

    # Phân nhóm theo bộ phận
    dept_counts: dict[str, int] = defaultdict(int)
    for r in high_items:
        dept = str(r.get("DEPARTMENT_NAME") or "Chưa rõ bộ phận").strip()
        dept_counts[dept] += 1
    top_depts = sorted(dept_counts.items(), key=lambda x: x[1], reverse=True)

    # Máy trễ hạn lâu nhất
    sorted_high = sorted(
        high_items,
        key=lambda r: int(r.get("DAYS_TO_DUE") if r.get("DAYS_TO_DUE") is not None else 0)
    )
    worst_delays = []
    for r in sorted_high[:3]:
        mid = r.get("INSTRUMENT_ID")
        name = r.get("INSTRUMENT_NAME") or mid
        try:
            days = int(r.get("DAYS_TO_DUE") or 0)
        except (ValueError, TypeError):
            days = 0
        days_label = f"quá hạn {abs(days)} ngày" if days < 0 else (f"còn {days} ngày" if days > 0 else "đến hạn hôm nay")
        dept = r.get("DEPARTMENT_NAME") or ""
        worst_delays.append(f"{mid} ({name} - {dept}, {days_label})")

    if language == "ja":
        lines = [
            f"【緊急校正分析】現在、至急対応が必要なタスクが合計{len(valid_rows)}件あります：",
            f"1. リスク評価・分類:",
            f"   - 深刻（HIGH / ESCALATE）: {len(high_items)}件（校正期限を超過し、エスカレーション要）",
            f"   - 警告（MEDIUM）: {len(med_items)}件（未処理データ、サイクル未登録）",
            f"   - 注意（LOW）: {len(low_items)}件（添付書類の不足）",
        ]
        if worst_delays:
            lines.append(f"2. 最も遅延が深刻な機器:\n   - " + "\n   - ".join(worst_delays))
        if top_depts:
            dept_str = ", ".join(f"{d} ({c}件)" for d, c in top_depts[:3])
            lines.append(f"3. 最も負荷が集中している部門: {dept_str}")
        lines.append("4. 推奨アクションプラン:")
        if high_items:
            lines.append("   - 直ちに対応: 長期遅延の機器に対して校正結果または判定結果を入力してください。")
        if med_items:
            med_mids = ", ".join(str(r.get("INSTRUMENT_ID") or "") for r in med_items[:3])
            lines.append(f"   - データ確認: 未登録データ（{med_mids}等）の保留中タスクを解消してください。")
        return "\n".join(lines)

    lines = [
        f"Phân tích chuyên sâu danh mục việc khẩn cấp (Tổng cộng {len(valid_rows)} việc):",
        f"\n1. Phân loại mức độ rủi ro:",
        f"• Mức độ HIGH (Cần escalate ngay): {len(high_items)} việc — Các thiết bị có nguy cơ cao, quá hạn hiệu chuẩn hoặc cần xử lý khẩn.",
        f"• Mức độ MEDIUM (Nghiệp vụ tồn đọng): {len(med_items)} việc — Chưa có dòng pending mở chu kỳ trong hệ thống.",
        f"• Mức độ LOW (Hồ sơ chứng từ): {len(low_items)} việc — Đang thiếu tài liệu hoặc phiếu ghi chép đính kèm.",
    ]
    if worst_delays:
        lines.append(f"\n2. Top thiết bị có độ trễ lớn nhất cần ưu tiên:\n• " + "\n• ".join(worst_delays))
    if top_depts:
        dept_str = ", ".join(f"{d} ({c} máy)" for d, c in top_depts[:3])
        lines.append(f"\n3. Bộ phận chịu ảnh hưởng tắc nghẽn lớn nhất: {dept_str}.")
    lines.append(f"\n4. Khuyến nghị lộ trình xử lý:")
    if high_items:
        lines.append(f"• Trong 24h: Khẩn cấp nhập kết quả và phán định cho các máy quá hạn kéo dài để tránh sai số đo lường trên chuyền.")
    if med_items:
        med_mids = ", ".join(str(r.get("INSTRUMENT_ID") or "") for r in med_items[:3])
        lines.append(f"• Trong tuần: Khởi tạo chu kỳ pending cho các máy nhóm MEDIUM ({med_mids}).")
    lines.append(f"• Rà soát: Kiểm tra lại hiện trạng các máy quá hạn lâu xem có đang ngừng sử dụng để chuyển sang trạng thái Unused/Scrap.")
    return "\n".join(lines)


def analyze_workload_forecast(chart: dict, language: str = "vi") -> str:
    """Suy luận, phân tích sóng tải và chiến lược cân bằng tải (Heijunka) 12 tháng."""
    rows = chart.get("rows") or []
    if not rows:
        return "Chưa có đủ số liệu dự báo tải 12 tháng." if language == "vi" else "12ヶ月の負荷予測データが不足しています。"

    m0 = rows[0]
    m0_count = int(m0.get("count") or 0)
    carryover = int(m0.get("carryover") or 0)
    due = int(m0.get("due") or 0)

    subsequent = rows[1:] if len(rows) > 1 else []
    
    # Tìm các tháng cao điểm tiếp theo (top 2 peaks)
    sorted_subsequent = sorted(subsequent, key=lambda r: int(r.get("count") or 0), reverse=True)
    peaks = [f"{r['month']} ({r['count']} máy)" for r in sorted_subsequent[:2] if int(r.get("count") or 0) > 0]
    
    # Tìm các tháng trũng tải (valleys)
    valleys = [f"{r['month']} ({r['count']} máy)" for r in sorted(subsequent, key=lambda r: int(r.get("count") or 0))[:2]]

    if language == "ja":
        lines = [
            f"【12ヶ月校正負荷予測・動態分析】",
            f"1. 滞留ピーク（当月 {m0.get('month')}）: {m0_count}台が集中" + (f"（過去の繰越 {carryover}台を含む）" if carryover > 0 else "") + "。",
        ]
        if peaks:
            lines.append(f"2. 今後のピーク月: " + ", ".join(peaks))
        if valleys:
            lines.append(f"3. 負荷の谷間（推奨対応期間）: " + ", ".join(valleys))
        lines.append("4. 負荷平準化（ヘイジュンカ）の推奨戦略:")
        lines.append(f"   - 当月（{m0.get('month')}）の滞留タスクを速やかに解消し、翌月以降への繰越蓄積を防止する。")
        if valleys and peaks:
            lines.append(f"   - 負荷の少ない谷間月を活用して次期ピーク機器の事前点検を進める。")
        return "\n".join(lines)

    lines = [
        f"Phân tích chuyên sâu dự báo tải hiệu chuẩn 12 tháng tới (Chiến lược Heijunka):",
        f"\n1. Đỉnh dồn toa tháng hiện tại ({m0.get('month')}): Có {m0_count} máy cần xử lý" + (f" (gồm dồn {carryover} máy quá hạn từ trước sang và {due} máy đến hạn trong kỳ)" if carryover > 0 else "") + ".",
    ]
    if peaks:
        lines.append(f"2. Các đợt sóng cao điểm chu kỳ tiếp theo: " + ", ".join(peaks) + ". Đây là các tháng máy đến hạn định kỳ đồng loạt.")
    if valleys:
        lines.append(f"3. Các khoảng trũng tải (Thời điểm vàng bảo dưỡng): " + ", ".join(valleys) + ". Khối lượng việc giảm rõ rệt.")
    lines.append(f"\n4. Khuyến nghị chiến lược cân bằng tải:")
    lines.append(f"• Giải phóng áp lực: Tập trung dứt điểm {m0_count} máy trong tháng {m0.get('month')}, không để dồn tiếp sang các tháng sau.")
    if valleys and peaks:
        lines.append(f"• Điều phối gối đầu: Tận dụng các tháng trũng ({', '.join(v.split(' ')[0] for v in valleys)}) để làm sớm cho các thiết bị đến hạn vào các đợt cao điểm tiếp theo.")
    lines.append(f"• Chủ động ngân sách: Liên hệ trước các đơn vị hiệu chuẩn bên ngoài để giữ lịch kiểm định cho các đợt cao điểm.")
    return "\n".join(lines)


def build_executive_report(
    *,
    fetcher: Callable[[], dict[str, list[dict]]] | None = None,
    language: str = "vi",
) -> tuple[dict, list[dict], str]:
    if fetcher is None:
        from domain.msm.insight.oracle_views import fetch_all_views
        fetcher = fetch_all_views

    views_data = fetcher()
    data_as_of = views_data.get("data_as_of") or []
    equipment_status = views_data.get("equipment_status") or []
    calibration_action = views_data.get("calibration_action") or []
    calibration_forecast = views_data.get("calibration_forecast") or []

    as_of_val = data_as_of[0].get("AS_OF_DATE") if data_as_of else None
    as_of_dt = _parse_date(as_of_val)
    period_m = as_of_dt.month
    period_y = as_of_dt.year
    current_month_str = f"{period_y:04d}-{period_m:02d}"
    source = views_data.get("_source", "oracle")
    as_of_str = as_of_dt.strftime("%Y-%m-%d")

    kpis_data = compute_compliance_kpis(equipment_status, language=language)
    compliance_rate = kpis_data["compliance_rate"]
    overdue_count = kpis_data["overdue"]
    total_eligible = kpis_data["total_eligible"]

    urgent_count = sum(
        1 for r in calibration_action
        if str(r.get("RISK_LEVEL") or "").upper() == "HIGH"
    )
    table, pills = build_urgent_actions(calibration_action, language=language)

    chart = build_forecast_chart(
        calibration_forecast,
        current_month=current_month_str,
        language=language,
    )
    forecast_peak = max((r["count"] for r in chart["rows"]), default=0)
    peak_row = max(chart["rows"], key=lambda r: r["count"], default=None) if chart["rows"] else None
    peak_month = peak_row["month"] if peak_row else f"{period_m:02d}/{period_y:04d}"

    matrix = build_department_matrix(equipment_status, language=language)

    if language == "ja":
        kpi_list = [
            {"key": "compliance", "label": "遵守率", "value": compliance_rate},
            {"key": "overdue", "label": "遅延機器数", "value": overdue_count},
            {"key": "urgent", "label": "緊急タスク (HIGH)", "value": urgent_count},
            {"key": "forecast_peak", "label": "12ヶ月ピーク負荷", "value": forecast_peak},
        ]
        period_label = f"評価期間: {period_y:04d}年{period_m:02d}月 · MKAC全工場"
        report_title = "機器校正・測定能力エグゼクティブレポート"
    else:
        kpi_list = [
            {"key": "compliance", "label": "Tỷ lệ tuân thủ", "value": compliance_rate},
            {"key": "overdue", "label": "Máy quá hạn", "value": overdue_count},
            {"key": "urgent", "label": "Việc khẩn cấp (HIGH)", "value": urgent_count},
            {"key": "forecast_peak", "label": "Đỉnh tải 12 tháng", "value": forecast_peak},
        ]
        period_label = f"Kỳ đánh giá: Tháng {period_m:02d}/{period_y:04d} · Toàn xưởng MKAC"
        report_title = "Báo cáo điều hành Hiệu chuẩn & Năng lực đo lường"

    dept_100 = [
        r["label"] for r in matrix.get("rows", [])
        if r.get("values") and r["values"][0] >= 100.0
    ]

    if language == "ja":
        observations = []
        if total_eligible > 0:
            observations.append(
                f"現在の遵守率は{compliance_rate}です（稼働中の{total_eligible}台中{overdue_count}台が校正遅延）。"
            )
        else:
            observations.append("評価対象となる稼働機器はありません。")

        if dept_100:
            dept_str = ", ".join(dept_100[:4]) + ("..." if len(dept_100) > 4 else "")
            observations.append(
                f"遅延率100%の部門が{len(dept_100)}箇所あります（{dept_str}）、至急対応が必要です。"
            )
        else:
            observations.append("遅延率100%の部門はありません。")

        if forecast_peak > 0:
            observations.append(f"{peak_month}がピーク負荷（{forecast_peak}台）となります。")
        else:
            observations.append("12ヶ月の負荷データはありません。")

        governance = [
            f"出典: QA-ETL Views API（{as_of_str}時点のデータ）" if source == "api"
            else "レポート時点のOracle FREEPDB1 (schema MSM_MKHC) から直接同期されたデータです。",
            "データ変更操作（校正結果入力、判定）はPendingActionカードによる確認が必須です。",
        ]
        limitations = [
            f"12ヶ月予測はV_MSM_CALIBRATION_FORECASTに基づき、遅延{overdue_count}台を当月に繰り入れ済みです。",
        ]
        digest_text = (
            f"MSM機器校正エグゼクティブレポート ({period_label}): 遵守率 {compliance_rate}、"
            f"遅延 {overdue_count}台、緊急タスク(HIGH) {urgent_count}件。"
            f"12ヶ月ピーク負荷: {peak_month}に{forecast_peak}台。"
        )
    else:
        observations = []
        if total_eligible > 0:
            observations.append(
                f"Tỷ lệ tuân thủ hiện tại đạt {compliance_rate} "
                f"(có {overdue_count}/{total_eligible} máy đang hoạt động bị quá hạn hiệu chuẩn)."
            )
        else:
            observations.append("Hiện không có thiết bị đủ điều kiện đánh giá tuân thủ hiệu chuẩn.")

        if dept_100:
            dept_str = ", ".join(dept_100[:4]) + ("..." if len(dept_100) > 4 else "")
            observations.append(
                f"Có {len(dept_100)} bộ phận đạt tỷ lệ quá hạn 100% ({dept_str}) cần xử lý ngay."
            )
        else:
            observations.append("Không có bộ phận nào đạt tỷ lệ quá hạn 100%.")

        if forecast_peak > 0:
            observations.append(
                f"Tháng {peak_month} là đỉnh điểm tải với {forecast_peak} máy dồn đọng."
            )
        else:
            observations.append("Chưa có dữ liệu dự báo tải 12 tháng.")

        governance = [
            f"Nguồn: QA-ETL Views API, dữ liệu tới {as_of_str}." if source == "api"
            else "Dữ liệu đồng bộ trực tiếp từ Oracle FREEPDB1 (schema MSM_MKHC) tại thời điểm báo cáo.",
            "Mọi thao tác can thiệp dữ liệu (nhập hiệu chuẩn, phán định) bắt buộc xác nhận qua thẻ PendingAction.",
        ]
        limitations = [
            f"Dự báo 12 tháng lấy từ V_MSM_CALIBRATION_FORECAST, đã bao gồm dồn {overdue_count} máy quá hạn vào tháng hiện tại.",
        ]
        digest_text = (
            f"Báo cáo điều hành Hiệu chuẩn MSM ({period_label}): Tỷ lệ tuân thủ {compliance_rate}, "
            f"{overdue_count} máy quá hạn, {urgent_count} việc khẩn cấp (HIGH). "
            f"Đỉnh tải 12 tháng: {forecast_peak} máy vào {peak_month}."
        )

    now = dt.datetime.now()
    artifact = {
        "id": f"msm-exec-{now.strftime('%Y-%m-%d-%H%M%S')}",
        "report_type": "msm_executive_report",
        "title": report_title,
        "generated_at": (
            now.strftime("%d/%m/%Y %H:%M:%S")
            if language == "vi"
            else now.strftime("%Y/%m/%d %H:%M:%S")
        ),
        "period_label": period_label,
        "kpis": kpi_list,
        "charts": [chart],
        "matrices": [matrix],
        "sections": [table],
        "governance": governance,
        "observations": observations,
        "limitations": limitations,
    }

    return artifact, pills, digest_text
