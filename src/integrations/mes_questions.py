"""Bilingual MES intent rules and extraction of snapshot query parameters."""

import re
import unicodedata


def normalize_mes_text(value: str) -> str:
    original = value or ""
    normalized = unicodedata.normalize("NFD", original.lower().replace("đ", "d"))
    normalized = "".join(
        char for char in normalized if unicodedata.category(char) != "Mn"
    )
    normalized = re.sub(r"[^a-z0-9_-]+", " ", normalized).strip()
    normalized = re.sub(r"\bnhiu\b", "nhieu", normalized)

    # UI tiếng Nhật được dịch nhẹ ở tầng giữa, nhưng các câu MES đơn giản nên
    # vẫn tự route được khi translation tắt hoặc dịch chưa ổn định. Ta append
    # các marker Việt/Anh để tái sử dụng bộ rule deterministic hiện có.
    jp_tokens: list[str] = []
    top_match = re.search(r"(?:上位|トップ)\s*(\d+)", original)
    if top_match:
        jp_tokens.append(f"top {top_match.group(1)}")
    if re.search(r"(ロット|Lot)", original):
        jp_tokens.append("lot")
    if re.search(r"(品番|製品|製品コード)", original):
        jp_tokens.append("ma hang san pham product")
    if re.search(r"(エラー|不良|欠陥)", original):
        jp_tokens.append("loi error defect")
    if re.search(r"(記録|件数|何件)", original):
        jp_tokens.append("ban ghi record bao nhieu")
    if re.search(r"(種類|異なる|エラーID|エラーコード)", original):
        jp_tokens.append("loai loi ma loi distinct")
    if re.search(r"(総|合計|総数)", original):
        jp_tokens.append("tong total sum")
    if re.search(r"(いくつ|何ロット|何種類|何人|何個)", original):
        jp_tokens.append("bao nhieu")
    if re.search(r"(全ロット|全て|すべて|全部|全体)", original):
        jp_tokens.append("tat ca all")
    if re.search(r"(数え|カウント)", original):
        jp_tokens.append("dem count")
    if re.search(r"(最も|一番|最大|多い|最高)", original):
        jp_tokens.append("nhieu nhat cao nhat top most highest")
    if re.search(r"(少ない|最小|最低)", original):
        jp_tokens.append("it loi nhat thap nhat lowest")
    if re.search(r"(平均|1ロットあたり|ロットあたり)", original):
        jp_tokens.append("trung binh moi lot average per lot")
    if re.search(r"(比較|比べ|差)", original):
        jp_tokens.append("so sanh compare")
    if re.search(r"(一覧|列挙|リスト|すべて)", original):
        jp_tokens.append("liet ke danh sach list")
    if re.search(r"(工程|プロセス)", original):
        jp_tokens.append("process cong doan")
    if re.search(r"(進捗|現在の工程|最新の工程|どの工程)", original):
        jp_tokens.append("tien do dang o cong doan moi nhat")
    if re.search(r"(工程履歴|通過した工程|工程一覧)", original):
        jp_tokens.append("lich su liet ke cong doan da qua")
    if re.search(r"(数量|数はいくつ)", original):
        jp_tokens.append("so luong quantity")
    if re.search(r"(表形式|表で)", original):
        jp_tokens.append("bang table")
    if re.search(r"(作業者|作業員|生産者|生産しました)", original):
        jp_tokens.append("cong nhan nguoi san xuat operator worker")
    if re.search(r"(費用|修理費|コスト)", original):
        jp_tokens.append("chi phi cost expense")
    if re.search(r"(顧客|客先|お客様)", original):
        jp_tokens.append("khach hang customer")
    if re.search(r"(予測|予想|来月|将来)", original):
        jp_tokens.append("du doan du bao thang sau tuong lai forecast predict")
    if re.search(r"(一度も.*エラー.*ない|エラー.*ない製品|不良.*ない製品)", original):
        jp_tokens.append("chua tung bi loi khong bi loi never had error no error")
    if re.search(r"(数字.*1つ|1つの数字|数字だけ)", original):
        jp_tokens.append("mot so duy nhat one number only")

    if jp_tokens:
        normalized = " ".join(part for part in (normalized, *jp_tokens) if part)
    return normalized


class MesQuestionRules:
    LOT_PATTERN = re.compile(r"(?<!\d)\d{6}(?:-\d{2})?-\d{3}(?:-\d{2})?(?!\d)")
    SNAPSHOT_MARKERS = (
        "snapshot",
        "database",
        "co so du lieu",
        "du lieu cuc bo",
        "du lieu da luu",
    )

    def is_snapshot_question(self, question: str) -> bool:
        normalized = normalize_mes_text(question)
        return any(marker in normalized for marker in self.SNAPSHOT_MARKERS)

    @classmethod
    def _extract_lot_id(cls, question: str) -> str | None:
        match = cls.LOT_PATTERN.search(question)
        return match.group(0) if match else None

    @staticmethod
    def _extract_quoted_error_name(question: str) -> str | None:
        match = re.search(r"[\"“”'「」『』]([^\"“”'「」『』]+)[\"“”'「」『』]", question or "")
        if not match:
            return None
        candidate = match.group(1).strip()
        if not candidate or re.search(r"\d{6}(?:-\d{2})?-\d{3}", candidate):
            return None
        if normalize_mes_text(candidate) in {
            "co loi",
            "khong co loi",
            "has error",
            "has errors",
            "with error",
            "with errors",
            "loi",
            "error",
            "errors",
        }:
            return None
        return candidate

    @staticmethod
    def _extract_code_after(question: str, label_pattern: str) -> str | None:
        match = re.search(
            rf"{label_pattern}\s*(?:là|:|#)?\s*([A-Za-z0-9_Đđ-]+)",
            question,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        code = match.group(1).strip()
        normalized_code = normalize_mes_text(code)
        natural_language_tokens = {
            "nao",
            "gi",
            "co",
            "la",
            "cua",
            "xuat",
            "hien",
            "nhieu",
            "cao",
            "lon",
            "trong",
            "voi",
            "the",
            "a",
            "an",
            "by",
            "for",
            "of",
            "with",
            "quantity",
            "quantities",
            "name",
            "names",
            "top",
            "highest",
            "largest",
            "greatest",
            "most",
            "production",
            "real",
            "lots",
            "lot",
        }
        if normalized_code in natural_language_tokens:
            return None
        if not re.search(r"\d|[_-]", code):
            return None
        return code

    @classmethod
    def _extract_product_candidates(cls, question: str) -> list[str]:
        candidates = re.findall(
            r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+(?![A-Za-z0-9])",
            question or "",
        )
        products: list[str] = []
        for candidate in candidates:
            if cls.LOT_PATTERN.fullmatch(candidate):
                continue
            if normalize_mes_text(candidate) in {"error_events", "v_error_details"}:
                continue
            if candidate not in products:
                products.append(candidate)
        return products

    @staticmethod
    def _extract_process_id(question: str) -> str | None:
        match = re.search(
            r"(?<![A-Za-z0-9])\d{3}-[A-Za-z0-9]+-[A-Za-z](?![A-Za-z0-9])",
            question or "",
        )
        return match.group(0) if match else None

    @staticmethod
    def _has_error_marker(normalized: str) -> bool:
        return bool(re.search(r"\b(ng|loi|error|errors|defect|defects)\b", normalized))

    @staticmethod
    def _asks_breakdown(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in ("nhung loi", "cac loi", "loi nao", "chi tiet loi", "pho bien")
        ) or any(
            marker in normalized
            for marker in (
                "breakdown",
                "error breakdown",
                "error code",
                "error codes",
                "defect code",
                "defect codes",
                "top error",
                "top errors",
                "by error",
            )
        )

    @staticmethod
    def _asks_lots_for_error(normalized: str) -> bool:
        return bool(re.search(r"\b(lot|lots|lo)\b", normalized)) and any(
            marker in normalized
            for marker in (
                "nao",
                "danh sach",
                "top",
                "nhieu nhat",
                "list",
                "show",
                "which",
            )
        )

    @staticmethod
    def _asks_count(normalized: str) -> bool:
        return any(
            marker in normalized for marker in ("bao nhieu", "may", "tong so")
        ) or bool(re.search(r"\b(how many|total|number of)\b", normalized))

    @staticmethod
    def _asks_quantity(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in (
                "quantity",
                "so luong",
                "tong",
                "tong so",
                "bao nhieu",
                "total",
                "sum",
            )
        )

    @staticmethod
    def _asks_total_quantity(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in ("tong", "tong so", "total", "sum")
        )

    @staticmethod
    def _asks_number_only(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in (
                "chi tra loi bang 1 so",
                "mot so duy nhat",
                "1 so duy nhat",
                "only one number",
                "one number only",
                "just one number",
            )
        )

    @staticmethod
    def _asks_compare(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in ("so sanh", "compare", "comparison")
        )

    @staticmethod
    def _is_lot_process_question(normalized: str) -> bool:
        if MesQuestionRules._asks_process_metrics(normalized):
            return True
        has_process = any(
            marker in normalized
            for marker in (
                "cong doan",
                "process step",
                "process steps",
                "process history",
                "process progress",
                "tien do process",
                "lich su process",
                "工程",
                "プロセス",
            )
        )
        has_progress = any(
            marker in normalized
            for marker in (
                "tien do",
                "dang o",
                "hien tai",
                "moi nhat",
                "da qua",
                "lich su",
                "liet ke",
                "danh sach",
                "step count",
                "latest",
                "current",
                "history",
                "list",
            )
        ) or MesQuestionRules._asks_process_step_count(normalized)
        return has_process and has_progress

    @staticmethod
    def _asks_process_history(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in (
                "da qua",
                "lich su",
                "liet ke",
                "danh sach",
                "process history",
                "list process",
                "工程履歴",
                "工程一覧",
            )
        )

    @staticmethod
    def _asks_process_metrics(normalized: str) -> bool:
        metric_text = normalized.replace("_", " ").replace("-", " ")
        return any(
            marker in metric_text
            for marker in (
                "p ok",
                "p ng",
                "s ok",
                "s ng",
                "b ok",
                "b ng",
                "ok ng",
                "ng defect",
                "ng scrap",
                "output max",
                "so lieu p s b",
                "process metrics",
            )
        )

    @staticmethod
    def _asks_process_step_count(normalized: str) -> bool:
        asks_count = MesQuestionRules._asks_count(normalized) or bool(
            re.search(r"\b(may|step count|process step count)\b", normalized)
        )
        has_step = any(
            marker in normalized
            for marker in (
                "cong doan",
                "process step",
                "process steps",
            )
        )
        return asks_count and has_step

    @staticmethod
    def _is_lot_error_record_count_question(normalized: str) -> bool:
        return MesQuestionRules._asks_count(normalized) and any(
            marker in normalized
            for marker in ("ban ghi", "record", "records", "su kien")
        )

    @staticmethod
    def _is_lot_distinct_error_count_question(normalized: str) -> bool:
        return MesQuestionRules._asks_count(normalized) and any(
            marker in normalized
            for marker in (
                "loai loi",
                "ma loi khac nhau",
                "distinct",
                "different error",
                "different errors",
            )
        )

    @staticmethod
    def _has_additional_count_filter(normalized: str) -> bool:
        """Detect explicit filter or grouping conditions that global counters ignore."""
        if re.search(
            r"\b(trang thai|status|pcs_lot|produce_date|error_date|"
            r"cong doan|process_id|theo tung|nhom theo|phan theo|group by)\b",
            normalized,
        ):
            return True
        if re.search(
            r"\b(thang\s+\d|nam\s+20\d{2}|ngay\s+\d|tuan\s+\d|quy\s+\d|"
            r"hom nay|hom qua|month|year|20\d{2})\b|\d{4}-\d{2}",
            normalized,
        ):
            return True
        return bool(
            re.search(
                r"\b(lon hon|nho hon|nhieu hon|it hon|tren \d|duoi \d|equals?)\b|[=<>]",
                normalized,
            )
        )

    @staticmethod
    def _is_count_error_records_question(normalized: str) -> bool:
        if MesQuestionRules._has_additional_count_filter(normalized):
            return False
        if re.search(
            r"\b(so luong|quantity|qty|total error|tong loi|tong so loi)\b",
            normalized,
        ):
            return False
        return MesQuestionRules._asks_count(normalized) and (
            "ban ghi" in normalized
            or any(
                marker in normalized
                for marker in ("error record", "error records", "su kien loi")
            )
        )

    @staticmethod
    def _asks_lot_count(normalized: str) -> bool:
        # "đếm"/"count" chỉ được nhận cho nhóm câu đếm Lot; _asks_count dùng
        # chung cho nhiều intent khác nên giữ nguyên.
        return MesQuestionRules._asks_count(normalized) or bool(
            re.search(r"\b(dem|count)\b", normalized)
        )

    @staticmethod
    def _has_all_lots_scope(normalized: str) -> bool:
        return bool(
            re.search(
                r"\b(tat ca|toan bo|tong cong|tong so|all|total|entire)\b",
                normalized,
            )
        )

    @staticmethod
    def _doubts_lot_count_scope(normalized: str) -> bool:
        """The user states the scope is unclear or offers alternatives ("A hay B")."""
        if any(
            marker in normalized
            for marker in ("khong noi ro", "chua ro", "mo ho", "not specify", "unclear")
        ):
            return True
        return bool(re.search(r"\b(hay|hoac|or)\b", normalized)) and (
            MesQuestionRules._has_all_lots_scope(normalized)
        )

    @staticmethod
    def _is_count_all_lots_question(normalized: str) -> bool:
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        if not has_lot or not MesQuestionRules._asks_lot_count(normalized):
            return False
        if MesQuestionRules._has_additional_count_filter(normalized):
            return False
        if re.search(r"\b(trung binh|average)\b", normalized):
            return False
        if MesQuestionRules._has_error_marker(normalized):
            return False
        if MesQuestionRules._doubts_lot_count_scope(normalized):
            return False
        return MesQuestionRules._has_all_lots_scope(normalized)

    @staticmethod
    def _is_count_lots_with_errors_question(normalized: str) -> bool:
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        if MesQuestionRules._has_additional_count_filter(normalized):
            return False
        is_average = bool(re.search(r"\b(trung binh|average)\b", normalized))
        if is_average:
            return False
        return (
            MesQuestionRules._asks_lot_count(normalized)
            and has_lot
            and MesQuestionRules._has_error_marker(normalized)
        )

    @staticmethod
    def _is_ambiguous_lot_count_question(normalized: str) -> bool:
        compact = re.sub(r"\s+", " ", normalized or "").strip(" ?.!。")
        if compact in {
            "co bao nhieu lot",
            "bao nhieu lot",
            "co may lot",
            "may lot",
            "how many lots",
        }:
            return True
        if MesQuestionRules._has_additional_count_filter(normalized):
            return False
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        asks_count = MesQuestionRules._asks_lot_count(normalized)
        if has_lot and asks_count and MesQuestionRules._doubts_lot_count_scope(normalized):
            return True
        return (
            has_lot
            and asks_count
            and not MesQuestionRules._has_error_marker(normalized)
        )

    @staticmethod
    def _is_lot_listing_question(normalized: str) -> bool:
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        has_listing = any(
            marker in normalized
            for marker in (
                "liet ke",
                "danh sach",
                "nhung lot nao",
                "cac lot",
                "lot nao dang co",
                "lot hien co",
                "list",
                "show",
                "which lots",
                "current lots",
                "available lots",
            )
        )
        return has_lot and has_listing

    @staticmethod
    def _is_lowest_lot_error_question(normalized: str) -> bool:
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        has_error = MesQuestionRules._has_error_marker(normalized)
        has_minimum = bool(
            re.search(r"\b(it|thap|nho)\b(?:\s+\w+){0,3}\s+nhat\b", normalized)
        ) or any(
            marker in normalized
            for marker in (
                "it loi nhat",
                "thap nhat",
                "nho nhat",
                "min",
                "minimum",
                "least",
                "lowest",
                "smallest",
            )
        )
        return has_lot and has_error and has_minimum

    @staticmethod
    def _is_highest_lot_error_question(normalized: str) -> bool:
        has_lot = bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        has_error = MesQuestionRules._has_error_marker(normalized)
        has_maximum = bool(
            re.search(r"\b(nhieu|cao|lon)\b(?:\s+\w+){0,3}\s+nhat\b", normalized)
        ) or any(
            marker in normalized
            for marker in (
                "nhieu nhat",
                "cao nhat",
                "lon nhat",
                "dung dau",
                "top",
                "max",
                "maximum",
                "most",
                "highest",
                "largest",
                "greatest",
            )
        )
        return has_lot and has_error and has_maximum

    @staticmethod
    def _extract_top_limit(
        normalized: str,
        default: int = 1,
        maximum: int = 50,
        *,
        unit_pattern: str = r"lot|lots|lo",
    ) -> int:
        match = re.search(
            rf"\btop\s*(\d+)(?:\s+\w+){{0,5}}\s+(?:{unit_pattern})\b",
            normalized,
        )
        if not match:
            match = re.search(rf"\b(\d+)\s+(?:{unit_pattern})\b", normalized)
        if not match:
            word_numbers = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
            }
            word_match = re.search(
                (
                    r"\btop\s+(one|two|three|four|five|six|seven|eight|nine|ten)"
                    rf"(?:\s+\w+){{0,5}}\s+(?:{unit_pattern})\b"
                ),
                normalized,
            )
            if word_match:
                return word_numbers[word_match.group(1)]
        if not match:
            return default
        return max(1, min(maximum, int(match.group(1))))

    PRODUCT_UNIT_PATTERN = r"ma hang|san pham|product|products|item|items|part|parts"

    @staticmethod
    def _is_highest_product_error_question(normalized: str) -> bool:
        has_product = any(
            marker in normalized
            for marker in (
                "san pham",
                "ma hang",
                "product code",
                "product id",
                "part number",
                "item code",
            )
        )
        has_maximum = any(
            marker in normalized
            for marker in (
                "nhieu nhat",
                "cao nhat",
                "lon nhat",
                "dung dau",
                "top 1",
                "max",
                "most",
                "highest",
                "largest",
                "greatest",
            )
        )
        return has_product and MesQuestionRules._has_error_marker(normalized) and has_maximum

    @staticmethod
    def _is_ranked_product_error_question(normalized: str, original_question: str = "") -> bool:
        has_product = any(
            marker in normalized
            for marker in (
                "san pham",
                "ma hang",
                "product code",
                "product id",
                "part number",
                "item code",
            )
        ) or bool(re.search(r"(品番|製品|製品コード)", original_question or ""))
        return has_product and MesQuestionRules._has_error_marker(normalized)

    @staticmethod
    def _extract_rank_position(
        normalized: str,
        original_question: str = "",
        maximum: int = 50,
    ) -> int | None:
        rank_words = {
            "mot": 1,
            "nhat": 1,
            "hai": 2,
            "ba": 3,
            "bon": 4,
            "tu": 4,
            "nam": 5,
            "sau": 6,
            "bay": 7,
            "tam": 8,
            "chin": 9,
            "muoi": 10,
            "one": 1,
            "first": 1,
            "two": 2,
            "second": 2,
            "three": 3,
            "third": 3,
            "four": 4,
            "fourth": 4,
            "five": 5,
            "fifth": 5,
        }
        match = re.search(
            r"\b(?:dung\s+)?thu\s+(\d+)\b|\b(?:rank|ranking|position)\s+(\d+)\b|\b(\d+)(?:st|nd|rd|th)\b",
            normalized,
        )
        if match:
            for group in match.groups():
                if group:
                    return max(1, min(maximum, int(group)))
        word_match = re.search(
            r"\b(?:dung\s+)?thu\s+(mot|nhat|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b|\b(second|third|fourth|fifth|first)\b",
            normalized,
        )
        if word_match:
            for group in word_match.groups():
                if group:
                    return rank_words.get(group)
        jp_match = re.search(r"(\d+)\s*番目|第\s*(\d+)", original_question or "")
        if jp_match:
            for group in jp_match.groups():
                if group:
                    return max(1, min(maximum, int(group)))
        if re.search(r"(二番目|2番目|第2)", original_question or ""):
            return 2
        return None

    @staticmethod
    def _asks_product_lot_count(normalized: str) -> bool:
        return (
            MesQuestionRules._asks_count(normalized)
            and bool(re.search(r"\b(lot|lots|lo)\b", normalized))
        )

    @staticmethod
    def _asks_average_per_lot(normalized: str) -> bool:
        return any(
            marker in normalized
            for marker in (
                "trung binh",
                "binh quan",
                "moi lot",
                "per lot",
                "average",
                "avg",
            )
        )

    @staticmethod
    def _unsupported_scope_reason(normalized: str) -> str:
        if any(
            marker in normalized
            for marker in (
                "cong nhan",
                "nguoi san xuat",
                "nguoi van hanh",
                "operator",
                "worker",
            )
        ):
            return (
                "MES snapshot không cung cấp danh tính công nhân/người vận hành "
                "cho chức năng hỏi đáp vì đây là dữ liệu nhân sự nhạy cảm."
            )
        if any(
            marker in normalized
            for marker in ("chi phi", "gia tien", "bao nhieu tien", "cost", "expense")
        ):
            return "MES snapshot hiện không có cột chi phí sửa lỗi, nên không thể tính chi phí."
        if any(
            marker in normalized
            for marker in (
                "du doan",
                "du bao",
                "thang sau",
                "tuong lai",
                "forecast",
                "predict",
                "prediction",
                "next month",
            )
        ):
            return (
                "MES snapshot là dữ liệu đã ghi nhận, không phải mô hình dự báo; "
                "không thể dự đoán lỗi tương lai từ dữ liệu này."
            )
        if any(marker in normalized for marker in ("khach hang", "customer", "client")):
            return "MES snapshot hiện không có thông tin khách hàng, nên không thể xác định khách hàng của sản phẩm."
        if any(
            marker in normalized
            for marker in (
                "chua tung bi loi",
                "khong bi loi",
                "khong co loi",
                "never had error",
                "never defective",
                "without error",
                "no error",
            )
        ):
            return (
                "MES snapshot hiện là view dữ liệu lỗi; không đủ cơ sở để liệt kê "
                "sản phẩm chưa từng bị lỗi."
            )
        return ""
