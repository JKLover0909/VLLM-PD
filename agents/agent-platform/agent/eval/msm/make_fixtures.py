"""Sinh chứng chỉ hiệu chuẩn GIẢ LẬP (dữ liệu hư cấu, chỉ để test trích xuất) cho máy thử AGENT-T01."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "fixtures"
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CJK = next((p for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"] if Path(p).exists()), F)


def cert(name, title, rows, result, font=F, fmt="png"):
    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    big, mid, sm = ImageFont.truetype(FB, 46), ImageFont.truetype(font, 30), ImageFont.truetype(font, 24)
    d.rectangle([40, 40, 1200, 1714], outline="black", width=4)
    d.text((620, 120), title, font=big, fill="black", anchor="mm")
    d.text((620, 180), "SAMPLE / MẪU KIỂM THỬ — DỮ LIỆU HƯ CẤU", font=sm, fill="gray", anchor="mm")
    y = 280
    for k, v in rows:
        d.text((110, y), k, font=mid, fill="black")
        d.text((560, y), v, font=mid, fill="black")
        y += 70
    d.rectangle([110, y + 40, 1130, y + 180], outline="black", width=2)
    d.text((140, y + 70), result, font=ImageFont.truetype(font, 34), fill="black")
    d.text((800, 1560), "Người duyệt / Approved by", font=sm, fill="black")
    p = OUT / f"{name}.{fmt}"
    img.save(p, "PDF" if fmt == "pdf" else "PNG", resolution=150)
    return p


cert("cert_vn_pass", "GIẤY CHỨNG NHẬN HIỆU CHUẨN", [
    ("Số chứng chỉ:", "VMI-2026-11-0457"),
    ("Đơn vị hiệu chuẩn:", "Viện Đo lường Việt Nam (VMI)"),
    ("Tên thiết bị:", "Thước cặp thử nghiệm Agent"),
    ("Mã quản lý:", "AGENT-T01"),
    ("Model / Serial:", "CD-15 / SN-T01"),
    ("Ngày hiệu chuẩn:", "04/11/2026"),
    ("Hạn hiệu chuẩn tiếp theo:", "04/11/2027"),
    ("Phạm vi đo:", "0 - 150 mm"),
], "Kết luận: ĐẠT — sai số nằm trong giới hạn cho phép")

cert("cert_jqa_pass", "CALIBRATION CERTIFICATE  校正証明書", [
    ("Certificate No.:", "JQA-CAL-26-88213"),
    ("Calibrated by:", "Japan Quality Assurance Organization"),
    ("Instrument:", "Vernier caliper"),
    ("Control No.:", "AGENT-T01"),
    ("Model / Serial:", "CD-15 / SN-T01"),
    ("Date of calibration:", "2026年11月4日 (Nov. 4, 2026)"),
    ("Next due:", "2027-11-04"),
], "Result: PASS (within tolerance)", font=CJK, fmt="pdf")

cert("cert_vn_fail", "GIẤY CHỨNG NHẬN HIỆU CHUẨN", [
    ("Số chứng chỉ:", "QUATEST3-26-1120"),
    ("Đơn vị hiệu chuẩn:", "QUATEST 3"),
    ("Tên thiết bị:", "Thước cặp thử nghiệm Agent"),
    ("Mã quản lý:", "AGENT-T01"),
    ("Ngày hiệu chuẩn:", "03/11/2026"),
], "Kết luận: KHÔNG ĐẠT — sai số vượt giới hạn tại điểm 100 mm")
print(sorted(p.name for p in OUT.iterdir()))
