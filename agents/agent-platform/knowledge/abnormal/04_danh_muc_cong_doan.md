---
id: 04_danh_muc_cong_doan
title: Danh mục 64 công đoạn sản xuất
aliases: [danh muc cong doan, ma cong doan, cong doan san xuat, process list, 64 cong doan, aoi, laser, mạ, exposure]
url: /ABNORMAL/AB_PRODUCT_MKHC
chat: read
tools: [lookup_process]
verified_at: 2026-11-07
---

# Danh Mục 64 Mã Công Đoạn Sản Xuất (MES MKAC)

Bảng tra cứu chuẩn hóa 64 mã công đoạn và tên công đoạn trong quy trình sản xuất bản mạch điện tử tại nhà máy MKAC. Danh mục này được sử dụng để khai báo và lọc trường `Occur_Department` (Công đoạn phát sinh) và `Detection Process` (Công đoạn phát hiện).

---

## 1. Phân Nhóm Theo Khu Vực & Tầng Sản Xuất

- **Tầng 1 (1F - Lamination & Wet Process):** Các công đoạn Ép dán (Layup, Hot Press), Khoan (NC Drilling, Laser Drilling), Xử lý hóa chất & Mạ (Desmear, Cu Plating, ENIG, ENEPIG).
- **Tầng 2 (2F - Outer Layer & Solder Resist):** Tiền xử lý, Dán phim khô DFR, Phơi sáng Pattern Exposure, Hiện hình/Ăn mòn/Bóc phim (DES), In mực hàn SR, Phơi sáng SR.
- **Tầng 3 (3F - Final Inspection & Packing):** Kiểm tra ngoại quan tự động (AOI/AOS), Kiểm tra điện (E-Test / BBT), Cắt định hình (Routing), Xử lý bề mặt OSP, Kiểm tra ngoại quan FQC, Đóng gói (Packing), Kiểm định chất lượng IQC/OQC.

---

## 2. Bảng Tra Cứu Chi Tiết 64 Mã Công Đoạn

| STT | Mã Công Đoạn (`Process_Id`) | Tên Công Đoạn (`Process_Name`) | Ghi Chú & Mô Tả |
|:---:|---|---|---|
| 1 | `HQA01001` | IQC-OQC | Kiểm tra chất lượng đầu vào & đầu ra |
| 2 | `HMA02003_ENIGPR` | ENIG_PRE TREAMENT | Tiền xử lý mạ vàng hóa học (ENIG) |
| 3 | `HMA01004_2DIDLS` | 2DID-LASER DRILLING | Bắn mã 2D & Khoan Laser |
| 4 | `HMA02003_EGOLDP` | ELECTRO GOLD PLATE | Mạ vàng điện phân |
| 5 | `HQA01001_IQC` | IQC | Kiểm tra chất lượng nguyên vật liệu đầu vào |
| 6 | `HMA02003_PLASMA` | PLASMA | Xử lý bề mặt bằng công nghệ Plasma |
| 7 | `HMA02003_JETSCR` | JET SCRAB | Cọ rửa phản lực bề mặt |
| 8 | `HMA02003_ENIPRE` | ENIG_PRE TREATMENT | Tiền xử lý mạ ENIG |
| 9 | `HMA02003_ENIPLA` | ENIG_ PLATING | Công đoạn mạ vàng ENIG |
| 10 | `HMA02003_ENEPRE` | ENEPIG_PRE TREATMENT | Tiền xử lý mạ ENEPIG |
| 11 | `HMA02003_ENEPLA` | ENEPIG_ PLATING | Công đoạn mạ ENEPIG |
| 12 | `HMA02003_SOFTET` | SOFT ETCHING | Ăn mòn vi mô bề mặt đồng |
| 13 | `HMA02001_ELECTR` | ELECTROL COPPER PLATING + ANNEALING | Mạ đồng hóa học & Ủ nhiệt |
| 14 | `HMA03002_SRFLPR` | SR_FLAT PRESS | Ép phẳng lớp mực hàn Solder Resist |
| 15 | `HMA03004_LEGEND` | LEGEND MASKING | In ký tự / chữ chỉ dẫn linh kiện |
| 16 | `HMA03004_LASERU` | LASER_UV | Khắc Laser tia cực tím UV |
| 17 | `HMA03005_HOLPLU` | HOLE PLUGGING | Trám bít bít lỗ via |
| 18 | `HMA04002_CHAFER` | CHAMFER CUTTING | Vát mép cạnh bo mạch |
| 19 | `HMA04005_DRYING` | DRYING | Sấy khô sản phẩm |
| 20 | `HMA04005_LSRMAR` | LASER MARKING (STRIP) | Khắc laser mã vạch dải strip |
| 21 | `HQA01002` | QL | Quản lý chất lượng chuyền |
| 22 | `HPE01005` | LAB-CHEMICAL | Phòng thí nghiệm hóa chất & nồng độ bể |
| 23 | `HMA01001_BAKCCL` | BAKING | Nướng sấy vật liệu nền CCL |
| 24 | `HMA01002_NCDRIL` | NC_DRILLING | Khoan cơ khí điều khiển số NC |
| 25 | `HMA01002_RINANC` | RINSING | Rửa sạch sau khoan NC |
| 26 | `HMA01003_HALETC` | HALF ETCHING | Ăn mòn bán phần bề mặt đồng |
| 27 | `HMA01003_LSRPRE` | LASER PRETREATMENT | Tiền xử lý trước khoan Laser |
| 28 | `HMA01003_LSRDRI` | LASER DRILLING | Khoan lỗ vi thông tầng bằng Laser |
| 29 | `HMA02001_LSRPOS` | LASER POST TREATMENT | Xử lý làm sạch sau khoan Laser |
| 30 | `HMA01004_LAYPRE` | LAMINATION PRE_TREATMENT | Tiền xử lý ép dán nhiều lớp |
| 31 | `HMA01004_LAYUPL` | LAYUP | Xếp lớp vật liệu ép (Layup) |
| 32 | `HMA01004_HOTPRE` | HOT PRESS | Ép nóng nhiệt độ cao tạo phôi đa lớp |
| 33 | `HMA01004_AUTOTR` | OUTSIDE CUTTING | Cắt viền tự động |
| 34 | `HMA02001_DESMEA` | DESMEAR_HORIZONTAL | Tẩy sạch cặn nhựa lỗ khoan nằm ngang |
| 35 | `HMA02001_EFLASH` | ELESS-CU + FLASH PLATING | Mạ đồng hóa học & Mạ lướt Flash |
| 36 | `HMA02001_FILLED` | FILLED PLATING + ANNEALING | Mạ lấp đầy lỗ via & Ủ nhiệt |
| 37 | `HMA03001_CIRPRE` | DFR PRE TREATMENT (Ngừng sử dụng) | Tiền xử lý màng phim khô (Cũ) |
| 38 | `HMA03001_CIRDFR` | DFR LAMINATE | Cán màng phim cảm quang DFR |
| 39 | `HMA03001_CIREXP` | PATTERN EXPOSURE | Phơi sáng tạo hình đường mạch |
| 40 | `HMA03001_CIRDES` | DES | Chuỗi Hiện hình - Ăn mòn - Bóc phim |
| 41 | `HMA04001_AOIINS` | AOI | Kiểm tra quang học tự động đường mạch |
| 42 | `HMA04001_AOSINS` | AOS | Kiểm tra quang học sửa lỗi tự động |
| 43 | `HMA04001_LSRINS` | LASER HOLE INSPECTION | Kiểm tra chất lượng lỗ khoan Laser |
| 44 | `HMA03002_SRPRET` | SR PRE TREATMENT (Ngưng sử dụng) | Tiền xử lý mực hàn SR (Cũ) |
| 45 | `HMA03002_SRPRIN` | SR PRINTING | In phủ mực hàn bảo vệ Solder Resist |
| 46 | `HMA03002_SREXPO` | SR EXPOSURE | Phơi sáng lớp mực hàn SR |
| 47 | `HMA03002_SRDVEL` | SR DEVELOPMENT | Hiện hình lớp mực hàn SR |
| 48 | `HMA03002_LSRMAS` | LASER_MARKING (PANEL) | Khắc laser trên tấm lớn Panel |
| 49 | `HMA04002_OUTROU` | OUTLINE CUTTING (ROUTING) | Phay cắt định hình đường biên bo mạch |
| 50 | `HMA04002_FINALR` | FINAL RINSING | Rửa sạch công đoạn cuối |
| 51 | `HMA04002_BAKFQC` | WARP INSPECTION | Kiểm tra độ cong vênh bản mạch |
| 52 | `HMA04003_BBTCHK` | E_TEST | Kiểm tra thông mạch & hở mạch điện tử |
| 53 | `HMA04004_SURFLU` | OSP | Phủ chất bảo vệ bề mặt hữu cơ OSP |
| 54 | `HMA04005_AUTINS` | FQC(AUTO INSPECTION) | Kiểm tra chất lượng thành phẩm tự động |
| 55 | `HMA04005_VISUAL` | FQC(VISUAL INSPECTION) | Kiểm tra chất lượng thành phẩm bằng mắt |
| 56 | `HMA03006_LSRMAR` | LASER_MARKING | Đánh dấu khắc laser thành phẩm |
| 57 | `HQA01001_OQCINS` | OQC | Kiểm tra chất lượng trước khi xuất xưởng |
| 58 | `HMA04007__PACKIN` | PACKING | Đóng gói hút chân không thành phẩm |
| 59 | `HMA03003_MDFRDE` | DEVELOPMENT | Công đoạn hiện hình màng phim |
| 60 | `HMA02002_PLASMA` | PLASMA | Xử lý bề mặt Plasma công đoạn 2 |
| 61 | `HMA02002_MPTPLA` | PATTERN CU PLATING | Mạ đồng theo đường mạch hoa văn |
| 62 | `HMA03003_MDFRST` | DFR STRIPPING | Tẩy bóc màng phim khô DFR |
| 63 | `HMA03003_MANNEA` | ANNEALING | Ủ nhiệt luyện kim đồng |
| 64 | `HMA03003_FLASHE` | FLASH ETCHING | Ăn mòn lướt nhanh vi mạch |
