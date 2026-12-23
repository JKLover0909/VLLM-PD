"""Bilingual WMS intent rules, identifiers and archive query parameters."""

import re
import unicodedata
from datetime import datetime

from src.integrations.mes_wms_contract import KPI_SUPPRESSION_REASONS


def normalize_wms_text(value: str) -> str:
    original = value or ""
    normalized = unicodedata.normalize("NFD", original.lower().replace("đ", "d"))
    normalized = "".join(
        char for char in normalized if unicodedata.category(char) != "Mn"
    )
    normalized = re.sub(r"[^a-z0-9_-]+", " ", normalized).strip()

    japanese_tokens: list[str] = []
    if re.search(r"(在庫|倉庫|保管)", original):
        japanese_tokens.append("ton kho wms")
    if re.search(r"(資材|品目|品番|材料コード|資材コード)", original):
        japanese_tokens.append("vat tu")
    if re.search(r"(工程|プロセス)", original):
        japanese_tokens.append("cong doan process")
    if re.search(r"(品目|品番|材料コード|資材コード)", original):
        japanese_tokens.append("ma vat tu item code")
    if re.search(r"(総合|概要|全体|状況|レポート|報告書)", original):
        japanese_tokens.append("tong quan tinh trang bao cao")
    if re.search(r"(数量|いくつ|どのくらい)", original):
        japanese_tokens.append("so luong bao nhieu")
    if re.search(r"(仕掛品|製造中|生産中|WIP)", original, flags=re.IGNORECASE):
        japanese_tokens.append("wip dang san xuat")
    if japanese_tokens:
        normalized = " ".join((normalized, *japanese_tokens)).strip()
    return normalized


class WmsQuestionRules:
    ITEM_LABEL = (
        r"(?:mã\s+(?:vật\s+tư|nguyên\s+vật\s+liệu)|"
        r"vật\s+tư|nguyên\s+vật\s+liệu|item\s+code|material\s+(?:id|code)|"
        r"品目|品番|材料コード|資材コード|資材(?!ロット))"
    )
    PROCESS_LABEL = (
        r"(?:công\s+đoạn|kho\s+công\s+đoạn|"
        r"(?<![A-Za-z0-9_])process(?:[_\s]+id)?(?![A-Za-z0-9_])|工程|プロセス)"
    )
    ITEM_LOT_LABEL = (
        r"(?:lot\s+vật\s+tư|material\s+lot|"
        r"(?<![A-Za-z0-9_])item[_\s]+lot(?:[_\s]+id)?(?![A-Za-z0-9_])|"
        r"ロット(?:ID)?|資材ロット)"
    )
    # Separator between a label and its code. Vietnamese/English use spaces,
    # "là", ":" or "#"; Japanese glues the code to the label or joins it with a
    # full-width colon or a topic/subject particle. Keeping both families in one
    # optional group avoids per-language extraction paths.
    LABEL_CODE_CONNECTOR = (
        r"(?:\s|　)*(?:là|は|が|の|:|：|=|#)?(?:\s|　)*"
    )
    NON_CODE_TOKENS = frozenset(
        {
            "nao",
            "gi",
            "bao nhieu",
            "co",
            "cua",
            "hien tai",
            "ton",
            "ton kho",
        }
    )
    # Units of measure seen in MKHC material master and everyday phrasing.
    # Used only to reject "<number><unit>" captures, never to convert values.
    MEASUREMENT_UNITS = frozenset(
        {
            "kg",
            "g",
            "mg",
            "tan",
            "t",
            "m",
            "mm",
            "cm",
            "km",
            "m2",
            "m3",
            "l",
            "ml",
            "pcs",
            "pc",
            "piece",
            "set",
            "box",
            "hop",
            "thung",
            "cuon",
            "cai",
            "chiec",
            "tui",
            "goi",
            "bo",
            "tam",
            "to",
            "ngay",
            "gio",
            "phut",
            "thang",
            "nam",
            "tuan",
            "個",
            "本",
            "枚",
            "箱",
            "袋",
            "台",
        }
    )
    TRANSACTION_LABEL = (
        r"(?:mã\s+giao\s+dịch|"
        r"(?<![A-Za-z0-9_])transaction(?:[_\s]+id)?(?![A-Za-z0-9_])|"
        r"(?<![A-Za-z0-9_])trans(?:[_\s]+id)?(?![A-Za-z0-9_])|"
        r"取引ID|トランザクションID)"
    )
    SNAPSHOT_MARKERS = (
        "snapshot",
        "lich su snapshot",
        "ban ghi snapshot",
        "snapshot history",
        "legacy archive",
        "archive history",
        "archive",
        "luu tru lich su",
        "アーカイブ",
        "履歴",
    )
    AUDIT_MARKERS = (
        "audit",
        "giao dich",
        "transaction",
        "lich su giao dich",
    )
    PRESENCE_MARKERS = (
        "con trong current",
        "co trong current",
        "hien dien",
        "presence",
        "still present",
    )
    WMS_MARKERS = (
        "ton kho",
        "kho cong doan",
        "wms",
        "kho vat tu",
        "nguyen vat lieu",
        "warehouse stock",
        "process warehouse",
        "inventory",
    )
    WIP_MARKERS = (
        "wip",
        "hang do dang",
        "dang gia cong",
        "dang san xuat",
        "tren chuyen",
        "production wip",
    )
    PROCESS_CATALOG_MARKERS = (
        "danh sach cong doan",
        "danh sach ma cong doan",
        "danh sach macongdoan",
        "liet ke cong doan",
        "liet ke ma cong doan",
        "liet ke cac cong doan",
        "liet ke cac ma cong doan",
        "liet ke tat ca cong doan",
        "liet ke tat ca ma cong doan",
        "liet ke tat ca cac cong doan",
        "liet ke tat ca cac ma cong doan",
        "co nhung cong doan nao",
        "gom cac cong doan nao",
        "danh sach cac cong doan",
        "danh sach cac ma cong doan",
        "process list",
        "list processes",
    )
    PROCESS_CATALOG_MARKERS_JA = (
        "工程一覧",
        "工程リスト",
        "どのような工程",
        "どんな工程",
    )
    EXECUTIVE_MARKERS = (
        "tinh trang",
        "tong quan",
        "tong hop",
        "bao cao",
        "toan nha may",
        "overview",
        "summary",
    )
    SNAPSHOT_COUNT_MARKERS = (
        "bao nhieu ma vat tu",
        "bao nhieu ma cong doan",
        "so ma vat tu",
        "so ma cong doan",
        "how many material codes",
        "how many process codes",
    )
    SNAPSHOT_COUNT_MARKERS_JA = (
        "いくつの資材コード",
        "資材コードはいくつ",
        "いくつの工程コード",
        "工程コードはいくつ",
    )
    AGGREGATE_REQUEST_MARKERS = (
        "tong luong ton",
        "tong so luong ton",
        "tong ton kho",
        "total inventory",
        "total stock",
        "tong cong",
    )
    RANKING_REQUEST_MARKERS = (
        "nhieu nhat",
        "it nhat",
        "top",
        "xep hang",
        "cao nhat",
        "thap nhat",
        "most inventory",
        "least inventory",
        "ranking",
    )
    AGGREGATE_REQUEST_MARKERS_JA = (
        "在庫合計",
        "総在庫",
        "総在庫数",
        "合計在庫",
    )
    RANKING_REQUEST_MARKERS_JA = (
        "在庫が最も多",
        "在庫が最も少な",
        "ランキング",
        "上位",
    )
    UNSUPPORTED_KPI_MARKERS = {
        "MIN_STOCK": (
            "ton toi thieu",
            "duoi min",
            "safety stock",
            "minimum stock",
        ),
        "EXPIRY": ("han su dung", "het han", "expiry", "expired"),
        "WINDOW_TIME": (
            "window time",
            "thoi gian luu kho",
            "holding time",
        ),
        "TREND": (
            "xu huong",
            "dien bien",
            "bien dong",
            "tang hay giam",
            "tang",
            "giam",
            "thay doi",
            "chenh lech",
            "so sanh snapshot",
            "delta",
            "net movement",
            "trend",
            "increase",
            "decrease",
            "change",
            "difference",
            "snapshot comparison",
        ),
        "PRODUCTION_WIP": WIP_MARKERS,
        "BOTTLENECK": ("bottleneck", "nut that", "nghen cong doan"),
    }
    UNSUPPORTED_KPI_MARKERS_JA = {
        "MIN_STOCK": ("最低在庫", "安全在庫"),
        "EXPIRY": ("使用期限", "消費期限", "有効期限", "期限切れ"),
        "WINDOW_TIME": ("ウィンドウタイム", "保管時間", "滞留時間"),
        "TREND": (
            "在庫推移",
            "在庫傾向",
            "在庫変動",
            "増加",
            "減少",
            "増減",
            "差分",
            "デルタ",
            "スナップショット比較",
            "比較",
            "入出庫",
        ),
        "PRODUCTION_WIP": ("仕掛品", "製造中", "生産中", "WIP"),
        "BOTTLENECK": ("ボトルネック",),
    }
    COMPLETED_MOVEMENT_MARKERS = (
        "completed movement",
        "completed movements",
        "giao dich hoan thanh",
        "nhap xuat hoan thanh",
        "movement completed",
    )
    COMPLETED_MOVEMENT_MARKERS_JA = (
        "完了済み移動",
        "完了済み入出庫",
        "完了取引",
    )
    SUPPRESSION_CODES = tuple(KPI_SUPPRESSION_REASONS.values())

    @classmethod
    def is_wms_question(cls, question: str) -> bool:
        normalized = normalize_wms_text(question)
        return any(marker in normalized for marker in cls.WMS_MARKERS)

    @classmethod
    def is_wip_ambiguous_question(cls, question: str) -> bool:
        normalized = normalize_wms_text(question)
        has_wms = any(marker in normalized for marker in cls.WMS_MARKERS)
        has_wip = any(marker in normalized for marker in cls.WIP_MARKERS)
        return has_wms and has_wip

    @classmethod
    def is_cross_item_aggregate_question(cls, question: str) -> bool:
        original = question or ""
        normalized = normalize_wms_text(original)
        return any(
            marker in normalized
            for marker in cls.AGGREGATE_REQUEST_MARKERS
            + cls.RANKING_REQUEST_MARKERS
        ) or any(
            marker in original
            for marker in cls.AGGREGATE_REQUEST_MARKERS_JA
            + cls.RANKING_REQUEST_MARKERS_JA
        )

    @classmethod
    def is_snapshot_count_question(cls, question: str) -> bool:
        original = question or ""
        normalized = normalize_wms_text(original)
        return any(
            marker in normalized for marker in cls.SNAPSHOT_COUNT_MARKERS
        ) or any(
            marker in original for marker in cls.SNAPSHOT_COUNT_MARKERS_JA
        )

    @classmethod
    def unsupported_kpi(cls, question: str) -> tuple[str, str] | None:
        original = question or ""
        normalized = normalize_wms_text(original)
        has_wms_context = cls.is_wms_question(original)
        for capability, markers in cls.UNSUPPORTED_KPI_MARKERS.items():
            if has_wms_context and any(marker in normalized for marker in markers):
                return capability, KPI_SUPPRESSION_REASONS[capability]
            japanese_markers = cls.UNSUPPORTED_KPI_MARKERS_JA[capability]
            if any(marker in original for marker in japanese_markers):
                return capability, KPI_SUPPRESSION_REASONS[capability]
        return None

    @staticmethod
    def _archive_page(question: str) -> tuple[int, int] | None:
        normalized = normalize_wms_text(question)
        page_match = re.search(r"(?:trang|page)\s*(-?\d+)", normalized)
        ja_page = re.search(r"第\s*(-?\d+)\s*ページ", question or "")
        page_text = (
            page_match.group(1)
            if page_match
            else ja_page.group(1)
            if ja_page
            else "1"
        )
        size_match = re.search(
            r"(?:moi trang|page size|per page)\s*(-?\d+)", normalized
        )
        page_size = int(size_match.group(1)) if size_match else 20
        page = int(page_text)
        if page < 1 or page_size < 1 or page_size > 50:
            return None
        return page, page_size

    @staticmethod
    def _archive_date_range(question: str) -> tuple[str, str] | None:
        values = re.findall(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", question or "")
        if not values:
            return "", ""
        if len(values) > 2:
            return None
        try:
            parsed = [datetime.fromisoformat(value) for value in values]
        except ValueError:
            return None
        start = parsed[0].date().isoformat()
        end = parsed[-1].date().isoformat()
        if start > end:
            return None
        return start, end

    @classmethod
    def _extract_code_after(
        cls,
        question: str,
        label_pattern: str,
        *,
        stop_label_pattern: str | None = None,
    ) -> str | None:
        allow_spaces = stop_label_pattern is not None
        code_chars = r"[A-Za-z0-9_Đđ .-]+" if allow_spaces else r"[A-Za-z0-9_Đđ.-]+"
        match = re.search(
            rf"{label_pattern}{cls.LABEL_CODE_CONNECTOR}({code_chars})",
            question or "",
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        candidate = match.group(1)
        if stop_label_pattern:
            # Bound a space-tolerant capture at the next label in the ORIGINAL
            # text: Vietnamese/Japanese label words carry diacritics or kana
            # outside the code charset, so the capture itself already stopped
            # mid-label and cannot be searched for the boundary.
            remainder = (question or "")[match.start(1):]
            stop = re.search(stop_label_pattern, remainder, flags=re.IGNORECASE)
            if stop:
                candidate = remainder[: stop.start()].rstrip()
        candidate = candidate.strip(".,;:?!。、 ")
        if not candidate or candidate[0] in "_-":
            return None
        normalized = normalize_wms_text(candidate)
        if normalized in cls.NON_CODE_TOKENS:
            return None
        if cls._looks_like_measurement(candidate):
            return None
        return candidate if re.search(r"\d|[_-]", candidate) else None

    @classmethod
    def _looks_like_measurement(cls, candidate: str) -> bool:
        """Reject quantities, units and bare years captured after a label.

        WMS identifiers are never a bare number of four digits or fewer, and
        never a number glued to a unit of measure, so questions such as
        "vật tư 10kg" or "vật tư 2026" must not be read as an item code.
        """
        collapsed = candidate.replace(" ", "")
        if re.fullmatch(r"\d{1,4}", collapsed):
            return True
        measurement = re.fullmatch(
            r"(\d+(?:[.,]\d+)?)([A-Za-zĐđ]+)", collapsed
        )
        if measurement is None:
            return False
        return normalize_wms_text(measurement.group(2)) in cls.MEASUREMENT_UNITS
