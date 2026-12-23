"""Unseen applications of the teaching cards, with independently specified choices."""

from .cases import Case

# Each example is a new situation. Answer letter positions are balanced.
EXERCISES = [
    ("QA", "vi", "Lấy mẫu 50 sản phẩm. Có 3 sản phẩm mỗi cái 2 vết xước, còn lại đạt. Tỷ lệ sản phẩm lỗi? A 12% B 6% C 3% D 2%", "B"),
    ("QA", "ja", "安定工程の規格は0〜12、平均9、σ=1。Cpkは？ A 2 B 3 C 1 D 0.5", "C"),
    ("QA", "vi", "Một điểm vượt UCL nhưng còn dưới USL và trên LSL. Kết luận nào đúng? A Điều tra tín hiệu quá trình B Chắc chắn phế C Bỏ qua tín hiệu D Tăng USL", "A"),
    ("QA", "ja", "同じ測定者が同じゲージで同じ部品を連続測定したときのばらつきは？ A 工程能力 B 直行率 C 測定者間の差 D 繰返し性", "D"),
    ("MES", "vi", "200 chiếc đưa vào công đoạn, 180 chiếc đạt ngay, 15 chiếc sửa mới đạt. FPY bằng? A 97,5% B 7,5% C 90% D 92,5%", "C"),
    ("MES", "ja", "一台の組立に必要なねじの標準数量を調べたい。どの表？ A 部品表 B 在庫残高 C 工程順序表 D 故障履歴", "A"),
    ("MES", "vi", "Đã đưa 90 chi tiết vào, 65 hoàn tất, 5 đã loại bỏ, không có tồn đầu kỳ. WIP còn bao nhiêu? A 90 B 25 C 65 D 20", "D"),
    ("MES", "ja", "ロットPをQとRに分割。Rから原料を追跡するのに重要な情報は？ A 工場面積 B PとRの親子関係 C 販売価格 D 保全周期", "B"),
    ("WMS", "vi", "Lô X nhập 01/03 hết hạn 01/06, lô Y nhập 05/03 hết hạn 01/05. Cả hai xuất được ngày 10/03. FEFO chọn? A X B Cả hai bằng nhau C Thiếu giá D Y", "D"),
    ("WMS", "ja", "実在庫120個、引当済み30個、別に保留10個。他の制約なし。新規引当可能数は？ A 120 B 90 C 80 D 110", "C"),
    ("WMS", "vi", "Tồn đầu kỳ 20, cuối kỳ 26, xuất 9, chỉ có nhập và xuất. Số nhập? A 6 B 15 C 46 D 35", "B"),
    ("WMS", "ja", "毎週異なる棚を順に数え、帳簿と照合する方法は？ A 循環棚卸 B 一斉棚卸 C FEFO D 先入先出", "A"),
    ("MMS", "vi", "Máy có A=90%, P=80%, Q=95% cùng ca. OEE? A 68,4% B 88,3% C 72% D 85,5%", "A"),
    ("MMS", "ja", "設備の実稼働時間は240時間、故障6件。MTBFは？ A 1440時間 B 40時間 C 6時間 D 24時間", "B"),
    ("MMS", "vi", "Ba ca sửa chữa hoàn tất lần lượt trong 1, 2 và 6 giờ. MTTR? A 9 giờ B 2 giờ C 6 giờ D 3 giờ", "D"),
    ("MMS", "ja", "まだ正常に動く部品をメーカーの指定周期で交換する保全は？ A 事後保全 B 故障修理 C 予防保全 D 棚卸", "C"),
]


def exercises():
    for domain, lang, question, answer in EXERCISES:
        instruction = "Chỉ trả lời một chữ cái A, B, C hoặc D. " if lang == "vi" else "A、B、C、Dの一文字のみで回答。"
        yield Case(domain, lang, instruction + question, answer, (f"^{answer}[.。]?$",), "transfer")
