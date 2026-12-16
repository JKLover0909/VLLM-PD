"""Approved labels for the 5M1E Department and Change_Type fields.

``DEPARTMENTS`` maps the web ``Department`` codes (``manageSelectByElement`` key
``01_015_select``); these are production process steps (công đoạn: B01/C04/...),
not organisational divisions (bộ phận: FE/MA/PD from ``V_5M1E_DEPARTMENT``).
"""
from __future__ import annotations

from .text import fold

DEPARTMENTS: dict[str, str] = {
    "A00": "Cắt nguyên vật liệu / Material cutting",
    "B01": "Khoan laser, X-Via / Laser X-Via drilling",
    "B02": "Tiền xử lý khoan laser / Laser Pre-treatment",
    "B03": "Hậu Xử lý  khoan laser / Laser post-treatment",
    "C01": "Tiền xử lý ép lớp / Pre-treatment for lamination",
    "P01": "Khoan NC/ NC drilling X-ray inspection",
    "P02": "Đóng tổ hợp / Tháo tổ hợp / Panel stacking / Panel unstacking",
    "P03": "Rửa nước NC / Washing NC",
    "C02": "Hàn điểm / Spot welding",
    "C03": "Xếp lớp tự động / Automatic lamination",
    "C04": "Ép / Pressing",
    "C05": "Tách tổ hợp / Disassembly",
    "C06": "Cắt viền, khoan X-ray, rửa nước, đo độ dày / Edge trimming, X-ray drilling, washing, thickness measurement",
    "C07": "Mài SUS / SUS grinding",
    "C08": "Mã vạch  /  barcode",
    "D01": "Mạ đồng Electroless và Flash / Electroless Cu and Flash plating",
    "D02": "Mạ lấp lỗ / Filled plating",
    "D03": "Mạ pattern / Pattern plating",
    "D04": "Desmear / Desmear",
    "E01": "Tạo mạch / Circuit",
    "E02": "Tiền xử lý tạo mạch/ Pre-treatment Pattern",
    "E03": "Dán màng / Lamination",
    "E04": "Chụp sáng / Exposing",
    "E05": "Ăn mòn / Etching",
    "G01": "MSAP",
    "H01": "Kiểm tra trung gian lớp ngoài / Outer layer AOI",
    "H02": "Sửa chữa / Repair",
    "I01": "Phủ sơn / Coating",
    "I02": "Tiền xử lý phủ sơn / Pre-treatment Coating",
    "I03": "Phủ sơn / Printing",
    "I04": "Pre-cure / Pre-cure",
    "I05": "Chụp sáng / Exposing",
    "I06": "Hiện ảnh / Develop",
    "J01": "Plasma / Plasma",
    "J02": "OSP (Flux) / OSP (Flux)",
    "J03": "Mạ vàng / Au plating",
    "J04": "Tiền xử lý mạ vàng/ Pre-platin treatment",
    "J05": "Hậu xử lý mạ vàng / Post-plating Treatment",
    "K01": "Half etching / Half etching",
    "L01": "Cắt / Router",
    "L02": "Rửa nước gia công ngoại hình / Washing router",
    "M01": "Kiểm tra đầu vào / Incoming inspection",
    "M02": "FQC / FQC",
    "M03": "E-test / E-test",
    "M04": "Kiểm tra xuất hàng / Outgoing inspection",
    "M06": "Kiểm tra Khác / Other Inspection",
    "N01": "Đóng gói / Packing",
    "O01": "Công đoạn khác / Other process",
    "I07": "Sấy toàn cố hóa / Post cure",
    "M05": "Sấy",
}

# C1: the codes above name công đoạn (process steps), not bộ phận (divisions).
# ``PROCESSES`` is the honest alias; ``DEPARTMENTS`` stays for back-compat.
PROCESSES = DEPARTMENTS

CHANGE_TYPES: dict[str, str] = {
    "1": "Con người / Man",
    "2": "Thiết bị, máy kiểm tra, đồ gá, Công cụ / Khuôn mẫu/ 設備・検査機・治具・ 工具・金型",
    "3": "Nguyên vật liệu/ 材料",
    "4": "Phương pháp gia công, điều kiện sản xuất, Nội dung quản lý/ 工法・生産条件・ 管理内容",
    "5": "Đo lường 測定",
    "6": "Môi trường, địa điểm sản xuất/ 製造場所・環境",
    "7": "Phát triển/  発展",
    "0.271210878900886": "Thay đổi khác/ 他の変更",
    "0.08995053842966072": "Quản lý thiết bị mới (lần đầu) 初期設備投入",
}

UNKNOWN_LABEL = "Chưa có trong danh mục"


def _raw(value) -> str:
    return str(value or "").strip()


def department_name(value) -> str:
    code = _raw(value).upper()
    if not code:
        return ""
    return DEPARTMENTS.get(code, UNKNOWN_LABEL)


def change_type_name(value) -> str:
    raw = _raw(value)
    if not raw:
        return ""
    if raw in CHANGE_TYPES:
        return CHANGE_TYPES[raw]
    try:
        number = float(raw)
    except ValueError:
        return UNKNOWN_LABEL
    if number.is_integer() and str(int(number)) in CHANGE_TYPES:
        return CHANGE_TYPES[str(int(number))]
    for key, name in CHANGE_TYPES.items():
        try:
            if abs(float(key) - number) < 1e-9:
                return name
        except ValueError:
            continue
    return UNKNOWN_LABEL


def _norm(text) -> str:
    """Folded text with runs of whitespace collapsed ("Mã vạch  /  barcode" -> "ma vach / barcode")."""
    return " ".join(fold(text).split())


def _codes(table: dict[str, str], keyword) -> list[str]:
    """Codes a keyword names: exact code, else exact name or name part, else substring of the name."""
    needle = _norm(keyword)
    if not needle:
        return []
    exact = [code for code in table if needle == _norm(code)]
    if exact:
        return exact
    named = [code for code, name in table.items()
             if needle == _norm(name) or needle in {_norm(part) for part in name.split("/")}]
    if named:
        return named
    return [code for code, name in table.items() if needle in _norm(name)]


def department_codes(keyword) -> list[str]:
    return _codes(DEPARTMENTS, keyword)


def change_type_codes(keyword) -> list[str]:
    return _codes(CHANGE_TYPES, keyword)


def matches_department(value, keyword: str) -> bool:
    code = _raw(value)
    return _norm(code) == _norm(keyword) or code.upper() in department_codes(keyword)


def matches_change_type(value, keyword: str) -> bool:
    raw = _raw(value)
    if _norm(raw) == _norm(keyword):
        return True
    name = change_type_name(raw)
    return any(CHANGE_TYPES[code] == name for code in change_type_codes(keyword))


def lookup_departments(keyword: str = "") -> list[dict]:
    needle = fold(keyword)
    rows = [
        {"code": code, "name": name}
        for code, name in DEPARTMENTS.items()
        if not needle or needle in fold(code) or needle in fold(name)
    ]
    return rows


def lookup_change_types(keyword: str = "") -> list[dict]:
    needle = fold(keyword)
    return [
        {"code": code, "name": name}
        for code, name in CHANGE_TYPES.items()
        if not needle or needle in fold(code) or needle in fold(name)
    ]
