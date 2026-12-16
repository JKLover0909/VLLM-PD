"""Guard/guardrail cho Abnormal Agent."""
from __future__ import annotations

import re

from .rules import _fold

ACTION_WORDS = (
    "tra cứu", "báo cáo", "bất thường", "tiến độ", "mã lot", "mã hàng",
    "công đoạn", "người duyệt", "5 whys", "đối sách", "case tương tự",
    "danh sách", "xem form", "chi tiết", "mới nhất"
)

HOWTO_MARKERS = (
    "nhập gì", "là gì", "ràng buộc gì", "thế nào", "ra sao", "như nào", "quy trình",
    "quy tắc", "cần làm gì", "phải làm gì", "nút nào", "bấm vào đâu", "tạo mới",
    "phê duyệt", "cấp độ", "phân quyền"
)

DOC_QUESTION_MARKERS = (
    "ở đâu", "chỗ nào", "màn hình nào", "menu nào", "tại sao", "vì sao", "làm sao",
    "hướng dẫn", "quy trình", "quy tắc", "nhập gì", "ràng buộc gì", "cần làm gì",
    "phải làm gì", "7 bước", "bước 1", "bước 2", "bước 3", "bước 4", "bước 5",
    "bước 6", "bước 7", "cell grant", "grantinput"
)

ARBITRARY_WORDS = (
    "bất kỳ", "bất kì", "ngẫu nhiên", "nào cũng được", "gì cũng được", "sao cũng được",
    "đại một", "đại 1", "tuỳ ý", "tùy ý", "tiêu chí nào cũng được"
)

NUDGE_ARBITRARY = (
    "[HỆ THỐNG] Người dùng yêu cầu tra cứu báo cáo bất thường chung chung hoặc nói 'bất kỳ', 'tiêu chí nào cũng được': "
    "bắt buộc gọi ngay tool search_reports(limit=5) để lấy danh sách báo cáo mới nhất, "
    "tuyệt đối KHÔNG hỏi lại người dùng đòi thêm tiêu chí."
)

NUDGE = (
    "[HỆ THỐNG] Bạn CHƯA gọi tool nào. Dữ liệu thực tế và thông tin báo cáo bất thường "
    "chỉ có được qua tool: gọi ngay search_reports (để tìm báo cáo), get_report_detail (để xem chi tiết), "
    "hoặc lookup_process (để tra mã công đoạn)."
)


def has_doc_question(text: str) -> bool:
    t = _fold(text)
    return any(re.search(rf"\b{re.escape(_fold(m))}\b", t) for m in DOC_QUESTION_MARKERS)


def is_arbitrary_request(text: str) -> bool:
    t = _fold(text)
    return any(_fold(w) in t for w in ARBITRARY_WORDS)
