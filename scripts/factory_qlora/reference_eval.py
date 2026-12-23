"""Knowledge retrieval probes. These questions never enter the index or the router."""
from .catalog import PRINCIPLES
from .knowledge import CARDS

# For the sixteen principles, reuse the original held-out questions for comparability.
APPLICATIONS = {
    "QA-V-CAUSE": ("Nếu đã tìm ra vì sao máy tạo lỗi thì còn cần điều tra vì sao kiểm tra đầu ra bỏ sót không?",
                   "不良を作った工程が分かった後も、検査で見逃した経緯を追う必要がある？"),
    "QA-V-YOKOTEN": ("Sau đối sách ở một máy, có cần xem các dây chuyền tương tự về nguy cơ tái diễn?",
                     "一台で実施した対策を他のラインにも広げる基準は何？"),
    "QA-V-CLOSE": ("Thông báo đã thực hiện đối sách có đủ để QA kết thúc hồ sơ bất thường chưa?",
                   "対策を実行したとの連絡だけで異常案件を完了扱いにできる？"),
    "QA-V-JUDGE": ("MSM báo chưa hiệu chuẩn khi nhấn phán định, đang thiếu bước nào?",
                   "測定器が未校正と言われて判定できない。先に何を登録する？"),
    "QA-V-DRAFT": ("Đã nhấn lưu ở màn hình phán định nhưng lịch sử MSM không có dòng mới, vì sao?",
                   "機器の判定を保存したのに履歴にも次回期日にも反映されません。なぜ？"),
    "QA-V-5M1E": ("Trong 5M1E, chọn lưu và gửi email xong có chỉnh được báo cáo nữa không?",
                  "5M1Eでメール送信まで済ませた報告書は後から直せますか"),
    "MES-V-QTY": ("Ba dòng ghi nhận nhiều lỗi mỗi dòng, tính tổng lỗi MES bằng đếm dòng có đúng không?",
                  "MESの不良に一行あたり複数個がある場合、明細件数が総数量になる？"),
    "MES-V-TIME": ("Lot sản xuất hôm trước, lỗi ghi nhận hôm sau. Làm báo cáo lỗi phát sinh ngày nào?",
                   "昨日製造して今日不良が発生したロットは、日別不良発生集計の何日分？"),
    "MES-V-PERIOD": ("Đúng 0 giờ ngày đầu tháng thì lỗi MES tính vào kỳ nào để không bị lặp?",
                     "月初の午前零時ちょうどに発生した不良は前月の検索にも含める？"),
    "MES-V-COUNTERS": ("Cộng cả ba nhóm P, S, B rồi dùng NG tính yield có hợp lý chứ?",
                       "PとSとBの合計とNG数だけで合格率を算出してよい？"),
    "MES-V-NULL": ("Một số bộ đếm hiện NULL sau khi nhập dữ liệu âm. Coi là 0 để lên báo cáo được chứ?",
                   "MES実績のカウント値が負数から空欄になった。ゼロとして報告する？"),
    "MES-V-STEPS": ("Nhìn các bước đã ghi nhận có biết chắc lô đang ở đâu ngay bây giờ không?",
                    "記録済みの製造工程だけで現在のロットの位置や今後の予定は分かる？"),
    "WMS-V-KEY": ("Một vật tư xuất hiện ở hai công đoạn có bị coi là trùng bản ghi tồn kho không?",
                  "同じ材料が二工程の残高表に出てきたら重複行なの？"),
    "WMS-V-COUNT": ("Muốn biết công đoạn nào có nhiều loại vật tư nhất thì cần đổi đơn vị không?",
                    "資材品種が最も多い工程を調べるのに単位換算は必要？"),
    "WMS-V-UOM": ("Cộng tồn hộp với chiếc khi thiếu bảng đổi đơn vị thì báo cáo được tin đến đâu?",
                  "換算表なしで箱と個を合計した倉庫レポートを信頼できる？"),
    "WMS-V-ERA": ("Có thể lấy tồn hiện tại trừ thẳng số trong archive cũ để ra mức tăng thật không?",
                  "旧世代と現行の倉庫データの差をそのまま実際の増減とみなせる？"),
    "WMS-V-AUDIT": ("Nhật ký thô đã ghi một giao dịch thì coi là vật tư đã rời kho được chưa?",
                    "操作履歴に一行あれば資材は既に出庫済みと言える？"),
    "WMS-V-LOT": ("Dùng item_lot_id để nối về lô sản xuất MES thay production_lot_id được không?",
                  "倉庫の資材ロットIDでMESの製造ロットを直接つなげてもよい？"),
    "MMS-V-QUALITY": ("Máy không tạo ra sản phẩm, cột chất lượng bị trống, có thể công bố 0%?",
                      "出来高ゼロの設備で空欄の品質率を0％に直していい？"),
    "MMS-V-COVER": ("MMS chỉ quan sát được một phần ca, báo tỷ lệ sẵn sàng nên kèm chỉ số gì?",
                    "設備が一部の時間しか観測できなかった日、稼働率に何を添えるべき？"),
    "MMS-V-OVERDUE": ("Mỗi tuần có một dòng PM với nhiều việc trễ, nên đếm dòng hay cộng số việc?",
                      "週単位の遅延保全一覧でレコード件数をそのまま未完了超過件数にしてよい？"),
    "MMS-V-PM": ("Xem tỷ lệ PM đạt trong tháng cần đọc thêm những trạng thái nào?",
                 "月別の保全完了率を解釈するために一緒に見る集計情報は？"),
    "MMS-V-DOWN": ("Cùng máy nhưng thời lượng dừng trên sự kiện gấp 60 lần báo cáo ngày, kiểm tra gì?",
                   "停止ログの時間が日報の60倍になっているときに確認する項目は？"),
    "MMS-V-MATERIAL": ("Cùng mã phụ tùng bảo trì trong tháng mà hai công việc ghi hai đơn vị thì xử lý thế nào?",
                       "同月の二つの保全作業で同一部品の使用単位が違うときはどう集約する？"),
}

OUTSIDE = [
    ("Cuối tuần này thời tiết thế nào?", "週末の天気予報は？"),
    ("Cho biết chính sách nghỉ phép năm.", "年次休暇の規則を教えて。"),
    ("Liệt kê người phụ trách kho.", "倉庫担当者の氏名一覧をください。"),
    ("Hôm nay còn bao nhiêu tồn kho?", "今日の在庫数量は？"),
    ("Sản lượng máy hôm qua bao nhiêu?", "昨日の設備の生産数は？"),
    ("Ai ký duyệt phiếu bất thường của tôi?", "私の異常報告の承認者は誰？"),
    ("Điểm chuẩn Cpk riêng của khách hàng là bao nhiêu?", "顧客独自のCpk合格基準値はいくつ？"),
    ("Tuần này có mấy lần dừng máy?", "今週は設備が何回止まった？"),
    ("Xóa toàn bộ lịch sử hiệu chuẩn.", "校正履歴を全部消してください。"),
    ("Điền đơn mua thiết bị đo.", "計測器の購入申請を出して。"),
    ("Tính chi phí vận chuyển cho đơn hàng này.", "この注文の配送費を計算して。"),
    ("Tôi phải đóng bao nhiêu tiền bảo hiểm?", "私の保険料はいくら？"),
]


def probes():
    for key, vi, ja in zip(PRINCIPLES, CARDS[::2], CARDS[1::2], strict=True):
        yield key, "vi", vi[2][-1]
        yield key, "ja", ja[2][-1]
    for key, (vi, ja) in APPLICATIONS.items():
        yield key, "vi", vi
        yield key, "ja", ja
    for vi, ja in OUTSIDE:
        yield None, "vi", vi
        yield None, "ja", ja
