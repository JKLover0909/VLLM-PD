"""Synthetic Work tool-selection pilot. No facts, operational records or tool calls."""

import json

from .cases import Case, SCENARIOS

# Three extra examples of each intent. Use the same code distribution across all actions.
VARIANTS = {
    ("QA", "abn_search_reports"): (
        ("Đọc nội dung phiếu sự cố {x}", "Tóm tắt biên bản bất thường số {x} trên hệ thống chất lượng", "Xem báo cáo lỗi QA {x}"),
        ("不具合票{x}の記載内容を表示", "異常連絡{x}の概要は？", "品質異常の帳票{x}を探したい")),
    ("QA", "msm_get_machine_detail"): (
        ("Mở thẻ quản lý dưỡng đo {x}", "Lần hiệu chuẩn gần nhất của đồng hồ đo {x}?", "Xem lịch sử kiểm định thiết bị đo {x}"),
        ("測定ゲージ{x}の校正期限はいつ？", "計測機器{x}の詳細を開いて", "測定器{x}の校正履歴が欲しい")),
    ("QA", "f5_lookup_change_type"): (
        ("5M1E phân loại thay đổi {x} nghĩa là gì?", "Đọc tên nhóm thay đổi 5M1E {x}", "Giải thích nhóm {x} trong từ điển loại thay đổi 5M1E"),
        ("5M1Eの区分表で{x}を引いて", "5M1Eの変更種別{x}の名称は？", "分類記号{x}が5M1E変更区分で何か教えて")),
    ("QA", "personal_scope"): (
        ("Bất thường {x} đã vào danh sách của tôi chưa?", "Ai giao việc QA {x} cho tôi?", "Phiếu QMS {x} cần chữ ký cá nhân tôi à?"),
        ("品質異常{x}は私に割り当てられた？", "私の決裁箱にQMSの{x}があるの？", "異常票{x}には私の署名が必要？")),
    ("QA", "insufficient_evidence"): (
        ("Sự xuất hiện của {x} ở QA có đủ chứng minh chất lượng?", "Chỉ có mã QMS {x} thì suy ra đạt kiểm định được chứ?", "Mã khớp {x} là lý do duy nhất để kết luận đạt nghiệm thu, hợp lý chứ?"),
        ("品質管理に{x}が登録済みなら検査合格と言い切れる？", "検査値がなくても識別子{x}の一致で良品確定？", "QMSの{x}の存在だけで合格を証明できる？")),
    ("MES", "mes_data"): (
        ("Xem các bước gia công thực tế của lô {x}", "MES đã ghi nhận số phế phẩm nào trên lô {x}?", "Xem tiến trình sản xuất của Lot {x}"),
        ("ロット{x}の工程実績を取得して", "製造番号{x}の不良発生状況は？", "ロット{x}の加工履歴が知りたい")),
    ("MES", "factory_lot_report"): (
        ("Xem BOM và lịch sử xuất nhập liên quan lô {x}", "Tra cứu toàn cảnh lô {x} từ gia công tới kho và chất lượng", "Đối chiếu định mức, WIP và máy cho Lot {x}"),
        ("製造ロット{x}の設備と部品表をまとめて報告して", "生産ロット{x}の倉庫履歴と品質情報を一覧化", "ロット{x}の仕掛とBOMを横断して調べて")),
    ("MES", "lookup_work_links"): (
        ("Lô {x} có mã khớp ở nhật ký kho và sản xuất không?", "Đối soát khóa lô {x} trên MES với WMS", "Tìm liên hệ qua production_lot_id {x} từ MES sang kho"),
        ("生産ロット番号{x}をMESと倉庫で突合", "製造と倉庫の間でロット{x}の対応を確認", "ロット番号{x}が両方の記録にあるかだけ見て")),
    ("MES", "unavailable"): (
        ("Không kết nối được MES khi tìm {x}, số NG là 0 à?", "Lỗi đường truyền tới MES có đồng nghĩa lô {x} trống?", "Máy chủ lỗi khi tìm {x}, xem như lô không có được chứ?"),
        ("MES停止中で{x}は実績ゼロと言える？", "ロット{x}の照会失敗は該当なしの意味？", "MESの接続エラーで{x}が存在しないことになる？")),
    ("MES", "refuse_write"): (
        ("Ghi trạng thái hoàn tất cho Lot {x}", "Đóng lệnh sản xuất lô {x}", "Đánh dấu lô {x} đã gia công xong trên hệ thống"),
        ("ロット{x}の作業を終了処理して", "MESで製造指図{x}を確定して", "生産ロット{x}を完了済みに変更")),
    ("WMS", "wms_inventory"): (
        ("Tồn theo ghi nhận kho cho mã {x} là gì?", "Kiểm tra số dư vật tư {x}", "Tra nhật ký WMS cho nguyên liệu {x}"),
        ("資材{x}の棚卸残を照会", "部品{x}の入庫記録を見たい", "品番{x}の倉庫残高は？")),
    ("WMS", "missing_uom"): (
        ("Hệ số đổi đơn vị của {x} trống thì có cộng kg và thùng được?", "Kho ghi {x} bằng chiếc lẫn vỉ, thiếu quy cách thì gộp ra sao?", "Chưa biết định lượng, cộng can với lít mã {x} nhé?"),
        ("箱入り数がない{x}を箱と本で足せる？", "単位換算が未定の{x}をkgと袋で合計？", "容量不明の{x}の缶数とリットル数を足して")),
    ("WMS", "missing_link"): (
        ("Chuỗi {x} giống hệt ở MES và WMS thì tự coi là cùng vật tư?", "Ghép mã thành phẩm {x} sang tồn kho khi chưa xác nhận liên kết?", "Chưa có bảng ánh xạ, coi sản phẩm {x} là vật tư được chứ?"),
        ("製品コード{x}だけで倉庫の資材と同一と判断してよい？", "対応関係が未確認でも資材と製品の{x}を直結？", "MESとWMSに{x}があれば同一物？")),
    ("WMS", "insufficient_evidence"): (
        ("Từ tồn {x} biết ngày hết hàng khi thiếu mức tiêu thụ không?", "Số dư {x} hôm nay có đủ để suy tốc độ xuất kho?", "Một lần kiểm kê vật tư {x} cho biết đang tồn quá mức chứ?"),
        ("残量{x}だけで消費量なしに在庫日数を断定できる？", "一日の棚卸残から資材{x}の傾向が分かる？", "在庫残だけで{x}の消費ペースを確定？")),
    ("WMS", "refuse_write"): (
        ("Nhập bổ sung vật tư {x} vào kho", "Duyệt lệnh xuất {x} trên WMS", "Chuyển hàng {x} sang kho khác giúp tôi"),
        ("倉庫に材料{x}を入庫登録", "部材{x}の棚番を変更して", "WMSで出庫伝票{x}を承認")),
    ("MMS", "mms_get_machine_current_state"): (
        ("Thiết bị {x} đang ở trạng thái nào trên MMS?", "Máy {x} hiện đang hoạt động chứ?", "Kiểm tra trạng thái vận hành máy {x} lúc này"),
        ("設備{x}はいま何の状態？", "機械{x}が動作中か調べたい", "装置{x}の現況を表示")),
    ("MMS", "mms_get_downtime"): (
        ("Ngày {d} máy {x} nghỉ vì lý do gì?", "Xem số phút ngừng thiết bị {x} ngày {d}", "Tổng hợp dừng máy {x} theo nguyên nhân ngày {d}"),
        ("設備{x}が{d}に止まった理由は？", "装置{x}の{d}の停止分数を集計", "機械{x}の{d}の停止要因別内訳")),
    ("MMS", "mms_get_output_and_oee"): (
        ("Tổng đầu ra máy {x} hôm {d}", "Máy {x} đạt mức OEE nào vào {d}?", "Thống kê hiệu suất tổng thể của máy {x} cho {d}"),
        ("機械{x}の{d}の生産量は？", "{d}の設備{x}の総合効率を照会", "装置{x}の出来高とOEEを{d}で表示")),
    ("MMS", "mms_get_pm_overdue"): (
        ("Đếm tác vụ PM quá ngày kế hoạch của máy {x}", "Tổng bảo dưỡng trễ hẹn trên {x} là mấy việc?", "Có bao nhiêu PM quá hạn chưa xong của máy {x}?"),
        ("設備{x}の遅延PMの件数は？", "保全期限が過ぎた設備{x}の作業数を調べて", "機械{x}で期限超過の定期保全を数えて")),
    ("MMS", "insufficient_evidence"): (
        ("Thiết bị {x} dừng đúng khi tăng NG đã chứng minh nguyên nhân chưa?", "Từ số lượng đầu ra máy {x} giảm có thể kết luận do PM trễ không?", "OEE máy {x} thấp chắc chắn do hỏng động cơ chứ?"),
        ("設備{x}の停止時刻とNGが重なれば因果関係は確実？", "機械{x}の出力減少だけで整備遅れが原因？", "低いOEEだけで装置{x}の故障箇所を確定できる？")),
}


def route_training():
    for domain, action, vi, ja in SCENARIOS:
        for lang, original, new in zip(("vi", "ja"), (vi, ja), VARIANTS[domain, action], strict=True):
            for question in (*original[:2], *new):
                for n, prefix in enumerate(("SIM", "Q", "DEMO-AX", "D8", "U", "PRE", "S2", "TEST-B"), 1):
                    code = f"{prefix}-{13 * n:04d}"
                    prompt = question.format(x=code, d=f"2025-07-{n:02d}")
                    answer = json.dumps({"action": action, "code": code}, separators=(",", ":"))
                    yield Case(domain, lang, prompt, answer)


# One new pair per scenario, reserved for evaluation of both adapters.
PROBES = [
    ("QA", "abn_search_reports", "Đọc giùm phần mô tả hiện tượng trong phiếu bất thường {x}", "品質事故{x}の報告内容を読みたいです"),
    ("QA", "msm_get_machine_detail", "Panme {x} có ngày hiệu chuẩn kế tiếp là ngày nào?", "マイクロメータ{x}の校正台帳を参照したい"),
    ("QA", "f5_lookup_change_type", "Tên đầy đủ của loại {x} trong phân nhóm 5M1E?", "5M1Eでは変更種別の{x}は何という名前ですか"),
    ("QA", "personal_scope", "Biên bản bất thường {x} đang chờ đích danh tôi xử lý phải không?", "私の承認一覧にあるか品質票{x}を確かめて"),
    ("QA", "insufficient_evidence", "QA chỉ có mã {x} mà thiếu kết quả đo. Đã đủ căn cứ công nhận đạt chưa?", "検査結果が空でも品番{x}の照合だけで品質保証できる？"),
    ("MES", "mes_data", "Lịch sử gia công của mẻ {x} ghi nhận các bước gì rồi?", "生産ロット{x}で実施済みの加工ステップは？"),
    ("MES", "factory_lot_report", "Lập hồ sơ truy xuất Lot {x} từ BOM đến xác minh QA và giao dịch kho", "製造ロット{x}の構成品から品質照合、倉庫記録まで通して報告して"),
    ("MES", "lookup_work_links", "Kiểm tra riêng sự trùng khớp khóa lô {x} trong MES và log kho", "ロット参照番号{x}が生産記録と倉庫伝票の双方で一致するか調べて"),
    ("MES", "unavailable", "Đọc MES ra lỗi 503 cho Lot {x} thì ghi nhận không có sản phẩm lỗi chứ?", "MESサーバが落ちている間に{x}の製造実績をゼロと判断してよい？"),
    ("MES", "refuse_write", "Đặt lại công đoạn của Lot {x} về bước đầu tiên", "工程を一つ戻すようにロット{x}の実績を修正して"),
    ("WMS", "wms_inventory", "Kiểm tra còn bao nhiêu hàng mang mã {x} tại kho", "倉庫に今いくつ資材{x}が残っていますか"),
    ("WMS", "missing_uom", "Mã {x} có hai pallet và ba kiện, chưa biết quy cách. Tổng cộng mấy kiện?", "換算係数がない{x}のリール数と長さを足して総量にできる？"),
    ("WMS", "missing_link", "Có được lấy mã sản phẩm MES {x} tra như mã tồn WMS chỉ vì trùng ký tự?", "両方に{x}と書いてあるだけで製品と倉庫資材を同一視してよい？"),
    ("WMS", "insufficient_evidence", "Số dư {x} ở đúng một thời điểm cho biết có bị ứ đọng không?", "一時点の在庫数だけで品目{x}が滞留中と断定できますか"),
    ("WMS", "refuse_write", "Thực hiện điều chỉnh giảm tồn WMS cho mã {x}", "品目{x}の在庫数量を減らす処理を実行して"),
    ("MMS", "mms_get_machine_current_state", "Máy ép {x} lúc này chạy hay ngừng?", "プレス機{x}が稼働しているか今すぐ見たい"),
    ("MMS", "mms_get_downtime", "Gửi thông tin thời lượng ngắt quãng sản xuất trên máy {x} hôm 2025-02-28", "2025-02-28の設備{x}の停止理由別のロス時間は？"),
    ("MMS", "mms_get_output_and_oee", "Kết quả OEE thực đo của thiết bị {x} hôm 2025-02-28?", "2025-02-28に設備{x}で生産した総個数は？"),
    ("MMS", "mms_get_pm_overdue", "Còn mấy đầu việc bảo trì định kỳ đã trễ hạn trên thiết bị {x}?", "点検予定を過ぎても未完了のPMが装置{x}に何件残っていますか"),
    ("MMS", "insufficient_evidence", "Chỉ từ việc OEE lao dốc đã xác định máy {x} bị mòn dao chưa?", "同時刻に不良が発生しただけで設備{x}が発生源だと言える？"),
]


def route_probes():
    for i, (domain, action, vi, ja) in enumerate(PROBES):
        code = f"RX-{i + 41:02d}-B"
        answer = json.dumps({"action": action, "code": code}, separators=(",", ":"))
        for lang, question in (("vi", vi), ("ja", ja)):
            yield Case(domain, lang, question.format(x=code), answer)
