"""Draft bilingual references. Evaluation questions are kept outside the search corpus."""
from dataclasses import dataclass
from pathlib import Path

from .knowledge import CARDS

ROOT = Path(__file__).resolve().parents[2]
GUIDES = "agents/agent-platform/knowledge"
ABNORMAL = f"{GUIDES}/abnormal/02_quy_trinh_7_buoc.md"
MES = "config/mes_semantic_model.json"
WMS = "config/wms_semantic_model.json"
MMS = "agents/agent-platform/agent/domain/mms/tools/read.py"


@dataclass(frozen=True)
class Topic:
    key: str
    source: str
    vi: tuple[str, str]
    ja: tuple[str, str]

    @property
    def domain(self):
        return self.key.split("-")[0]

    @property
    def kind(self):
        return "Nguyên lý" if self.key.split("-")[1] == "P" else "Theo phiên bản"

    def text(self, lang):
        if lang not in ("vi", "ja"):
            raise ValueError("Expected vi or ja")
        return self.vi if lang == "vi" else self.ja


# These references support the principles. The local data contract can differ.
PRINCIPLES = {
    "QA-P-CPK": "https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm",
    "QA-P-UCL": "https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc32.htm",
    "QA-P-GRR": "https://www.itl.nist.gov/div898/handbook/mpc/section4/mpc4.htm",
    "QA-P-NG": "https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc331.htm",
    "MES-P-FPY": "https://www.oee.com/calculating-oee/",
    "MES-P-BOM": "https://learn.microsoft.com/en-us/dynamics365/supply-chain/production-control/bill-of-material-bom",
    "MES-P-LOT": "https://docs.oracle.com/cd/E26401_01/doc.122/e48820/T291651T427993.htm",
    "MES-P-WIP": "https://www.lean.org/lexicon-terms/inventory/",
    "WMS-P-FEFO": "https://learn.microsoft.com/en-us/dynamics365/business-central/warehouse-picking-by-fefo",
    "WMS-P-FREE": "https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/inventory-on-hand-list",
    "WMS-P-CYCLE": "https://learn.microsoft.com/en-us/dynamics365/supply-chain/warehousing/cycle-counting",
    "WMS-P-STOCK": WMS + ":6-9",
    "MMS-P-OEE": "https://www.oee.com/calculating-oee/",
    "MMS-P-MTBF": "https://www.ibm.com/think/topics/mtbf",
    "MMS-P-MTTR": "https://www.ibm.com/think/topics/mttr",
    "MMS-P-PM": "https://www.ibm.com/think/topics/what-is-preventive-maintenance",
}


def principles():
    for (key, source), vi, ja in zip(PRINCIPLES.items(), CARDS[::2], CARDS[1::2], strict=True):
        if (vi[0], ja[0], vi[1], ja[1]) != (key.split("-")[0], key.split("-")[0], "vi", "ja"):
            raise ValueError(f"Incorrect language or domain for {key}")
        yield Topic(key, source, (vi[2][0], vi[3]), (ja[2][0], ja[3]))


PROCEDURES = (
    Topic("QA-V-CAUSE", ABNORMAL + ":81-87",
          ("Phân biệt nguyên nhân phát sinh với nguyên nhân lọt lỗi trong báo cáo bất thường.",
           "Điều tra riêng cơ chế tạo ra lỗi ở công đoạn và lỗ hổng khiến kiểm soát trước đó bỏ sót lỗi. Mỗi nhánh cần bằng chứng riêng."),
          ("異常報告で発生原因と流出原因をどう区別する？",
           "工程で不良が生じた仕組みと、既存の管理で検出できなかった理由を分け、それぞれの根拠を確認する。")),
    Topic("QA-V-YOKOTEN", ABNORMAL + ":117-125",
          ("Xác định phạm vi triển khai ngang Yokoten như thế nào?",
           "Rà các sản phẩm, máy và công đoạn có cùng cơ chế gây lỗi. Xác định đối tượng có nguy cơ tái diễn và thời hạn kiểm tra đối sách."),
          ("異常対策の横展開の範囲はどう決める？",
           "同じ不良の仕組みを持つ製品、類似設備、工程を洗い出す。再発の恐れがある対象と点検期限を決める。")),
    Topic("QA-V-CLOSE", ABNORMAL + ":133-139",
          ("Bằng chứng nào cần cho bước nghiệm thu hiệu quả đối sách?",
           "QA cần dữ liệu thực tế cho thấy hiệu quả ổn định. Việc đã triển khai hành động chỉ xác nhận tiến độ, cần đánh giá kết quả trước khi đóng báo cáo."),
          ("異常報告を閉じる際の効果確認には何が必要？",
           "対策の効果が安定していることを示す実績データを品質保証部門が確認する。実施済みという進捗情報だけでは効果を判断できない。")),
    Topic("QA-V-JUDGE", f"{GUIDES}/msm/faq/judge-before-calibration.md:13",
          ("Điều kiện để phán định thiết bị đo trong MSM là gì?",
           "Trước khi phán định, phải lưu hồ sơ hiệu chuẩn có đơn vị thực hiện và ngày hiệu chuẩn của thiết bị đo."),
          ("MSMで測定器の判定を行う前提は？",
           "判定前に、校正機関と校正日を含む測定器の校正情報を登録して保存する。")),
    Topic("QA-V-DRAFT", f"{GUIDES}/msm/faq/judge-draft-not-in-history.md:13",
          ("Vì sao lưu nháp phán định MSM chưa đổi hạn hiệu chuẩn?",
           "Bản nháp chỉ giữ tạm. Khi phán định được lưu chính thức, hệ thống mới ghi lịch sử và tạo kỳ hiệu chuẩn mới."),
          ("MSMの判定を下書き保存しても次の校正期限が変わらないのはなぜ？",
           "下書きは一時保存である。判定を正式に保存すると履歴に反映され、次の校正周期が作成される。")),
    Topic("QA-V-5M1E", f"{GUIDES}/fivem1e/01_quy_trinh_bao_cao.md:18-23",
          ("Khi nào người lập còn sửa được nội dung báo cáo 5M1E?",
           "Ở bước lập báo cáo, thao tác Lưu giữ bản có thể sửa. Lưu và gửi email chốt nội dung và chuyển cho trưởng bộ phận duyệt."),
          ("5M1E報告の作成者が編集できるのはいつまで？",
           "作成段階で保存だけなら編集できる。保存してメールを送信すると内容が確定し、部門長の承認に進む。")),
    Topic("MES-V-QTY", MES + ":130-133",
          ("Tổng lỗi MES khác số dòng ghi lỗi thế nào?",
           "Cộng số lượng lỗi trên các dòng chi tiết cùng phạm vi. Đếm dòng chỉ cho biết số bản ghi. Khi dùng bảng tổng hợp, cộng số lượng lỗi đã tổng hợp đúng một lần."),
          ("MESの不良総数と不良明細の行数はどう違う？",
           "同じ範囲の明細の不良数量を合計する。行数は記録の件数を表す。集計済みの数量を使う場合は二重に加算しない。")),
    Topic("MES-V-TIME", MES + ":133-139",
          ("Chọn ngày nào khi kỳ phát sinh lỗi khác ngày sản xuất lô?",
           "Thống kê lỗi phát sinh dùng thời điểm lỗi. Chỉ lọc theo ngày sản xuất khi cần tập lô sản xuất trong kỳ. Nêu mốc thời gian dùng cho báo cáo."),
          ("不良発生日と製造ロットの生産日が異なるときはどちらで集計する？",
           "不良発生の集計は不良発生日時を使う。期間中に製造したロットを選ぶ場合は生産日を使い、基準日を明記する。")),
    Topic("MES-V-PERIOD", MES + ":136-137",
          ("Cách lọc lỗi sát ranh giới ngày hoặc tháng trong MES?",
           "Lấy từ đầu kỳ, gồm đúng thời điểm bắt đầu, tới trước đầu kỳ tiếp theo. Mốc đầu kỳ sau thuộc riêng kỳ sau, kể cả khi dữ liệu có phần lẻ của giây."),
          ("月末や日付変更時の不良記録の抽出範囲は？",
           "期間の開始時刻を含め、次の期間の開始時刻を除外する。秒未満の記録も扱え、境界の二重計上を防げる。")),
    Topic("MES-V-COUNTERS", MES + ":144-145",
          ("Có thể gộp các bộ đếm P/S/B thành một tỷ lệ đạt không?",
           "Giữ riêng ba nhóm P/S/B. Cần xác nhận đơn vị và quy tắc tính tỷ lệ. Số NG trong bộ đếm cũng khác đại lượng tổng lỗi của lô."),
          ("P/S/Bカウンタを合算して歩留まりを出せる？",
           "P/S/Bの三群を分け、単位と計算規則を確認する。カウンタのNG数量とロットの不良総数も別の指標である。")),
    Topic("MES-V-NULL", MES + ":144",
          ("Số âm và giá trị trống ở bộ đếm công đoạn MES được hiểu ra sao?",
           "Dữ liệu hiển thị chuyển giá trị âm của bộ đếm thành NULL. Báo là chưa rõ và nêu phần thiếu khi tổng hợp. Thay bằng 0 sẽ làm mất thông tin về độ đầy đủ."),
          ("工程カウンタの負数やNULLはどう扱う？",
           "表示用データでは負数はNULLになる。不明として集計の欠損を明示する。ゼロに置き換えると欠損を見落とす。")),
    Topic("MES-V-STEPS", MES + ":141-142",
          ("Lịch sử công đoạn có phản ánh kế hoạch và vị trí hiện tại của lô không?",
           "Lịch sử thể hiện bước đã ghi nhận tại mốc dữ liệu. Muốn biết kế hoạch hoặc vị trí theo thời gian thực cần nguồn tương ứng và bảng giải nghĩa trạng thái."),
          ("工程履歴から製造計画やロットの現在位置を確定できる？",
           "履歴は取得時点までに記録された工程を示す。計画やリアルタイムの位置には対応する情報源と状態コードの定義が必要である。")),
    Topic("WMS-V-KEY", WMS + ":6",
          ("Khóa xác định một số dư tồn hiện tại trong WMS gồm gì?",
           "Mỗi dòng tồn hiện tại ứng với một cặp mã công đoạn và mã vật tư. Một mã vật tư ở hai công đoạn có hai số dư riêng."),
          ("WMSで現在庫残高の一行を識別するキーは？",
           "工程コードと資材コードの組み合わせで一行を識別する。同じ資材でも工程が二つなら残高は別々に扱う。")),
    Topic("WMS-V-COUNT", WMS + ":88-89",
          ("Xếp hạng công đoạn theo độ đa dạng mã vật tư khi thiếu đơn vị thế nào?",
           "Trong từng công đoạn, đếm số mã vật tư phân biệt rồi xếp theo số mã. Chỉ tiêu này đo độ đa dạng danh mục, không đo khối lượng hàng."),
          ("単位がない場合、資材の種類の多さで工程を順位付けするには？",
           "工程ごとに重複を除いた資材コード数を数え、その数で順位付けする。品種の多さと在庫数量は別の指標である。")),
    Topic("WMS-V-UOM", WMS + ":7",
          ("Tổng số lượng nhiều mã vật tư khi thiếu quy đổi UOM có ý nghĩa gì?",
           "Giữ số lượng riêng theo mã và đơn vị. Nếu có tổng thô từ truy vấn suy luận, ghi rõ chưa chuẩn hóa và chưa kiểm chứng. Cần hệ số quy đổi hợp lệ để báo tổng có ý nghĩa."),
          ("単位換算のない複数品目の数量合計をどう扱う？",
           "品目と単位ごとに分ける。推定の単純合計には未換算、未検証と明記する。意味のある合計には有効な換算係数が必要である。")),
    Topic("WMS-V-ERA", WMS + ":8",
          ("So sánh số dư WMS hiện hành với kho dữ liệu lịch sử cũ cần lưu ý gì?",
           "Ghi rõ nguồn và kỳ dữ liệu. Hai nguồn khác khóa, mức chi tiết và thời điểm cập nhật. Cần đối soát các khác biệt trước khi xem chênh lệch là biến động thực."),
          ("現行残高と旧アーカイブの比較で確認する点は？",
           "出所と期間を明記する。キー、粒度、更新時点が異なるため、差を実際の増減と判断する前に整合性を確認する。")),
    Topic("WMS-V-AUDIT", WMS + ":9",
          ("Có thể xác nhận xuất kho hoàn tất chỉ từ nhật ký giao dịch thô không?",
           "Một dòng nhật ký chỉ chứng minh đã có bản ghi. Cần chứng cứ về trạng thái hoàn tất và chiều giao dịch trước khi tính xuất, nhập hoặc biến động ròng."),
          ("倉庫の生ログだけで出庫完了と判断できる？",
           "ログは記録の存在を示す。入庫、出庫、純増減を計算するには完了状態と取引方向を確認する根拠が必要である。")),
    Topic("WMS-V-LOT", "Markdowns/MMS_SCHEMA_SURVEY.md:42-43",
          ("Nối lô sản xuất MES sang nhật ký kho dùng mã lô nào?",
           "Đối chiếu lô sản xuất với production_lot_id. Trường item_lot_id chỉ lô nguyên vật liệu. Muốn tra tồn cần xác minh thêm mã vật tư kho tương ứng."),
          ("製造ロットを倉庫ログと照合する際に使うロット番号は？",
           "製造ロットはproduction_lot_idと照合する。item_lot_idは資材ロットを指す。在庫照会では対応する倉庫の資材コードも確認する。")),
    Topic("MMS-V-QUALITY", MMS + ":230-234",
          ("Sản lượng bằng 0 và tỷ lệ chất lượng máy để trống thì báo thế nào?",
           "Báo sản lượng bằng 0 và ghi tỷ lệ chất lượng chưa xác định vì thiếu mẫu số dương. Giữ trống tỷ lệ khi nguồn để trống."),
          ("設備の生産数がゼロで良品率が空欄の場合は？",
           "生産数はゼロ、良品率は分母がゼロのため未定義と示す。元データの空欄を維持する。")),
    Topic("MMS-V-COVER", MMS + ":272-276",
          ("Độ bao phủ quan sát khác tỷ lệ sẵn sàng của máy như thế nào?",
           "Độ bao phủ cho biết phần thời gian có quan sát. Báo kèm tỷ lệ sẵn sàng và phạm vi đo. Khoảng mất quan sát cần được nêu riêng."),
          ("設備の観測カバー率と時間稼働率の違いは？",
           "カバー率は観測できた時間の割合を示す。時間稼働率には観測範囲を添え、観測できなかった期間を別に示す。")),
    Topic("MMS-V-OVERDUE", MMS + ":459-469",
          ("Đếm PM quá hạn khác đếm số dòng theo tuần thế nào?",
           "Mỗi dòng gộp một máy và một tuần. Dùng số công việc quá hạn trên các dòng và tổng do công cụ trả về. Đếm dòng chỉ cho số nhóm máy và tuần."),
          ("期限超過PM件数と週別レコード数の違いは？",
           "一行は設備と週の組み合わせである。各行の超過作業数と集計済みの合計を使う。行数は設備と週の組み合わせの数を示す。")),
    Topic("MMS-V-PM", MMS + ":550-555",
          ("Đọc tỷ lệ hoàn thành OK của PM theo tháng như thế nào?",
           "Nêu tháng, máy, cơ sở phân loại trạng thái và các số đếm đi kèm tỷ lệ hoàn thành OK. Tỷ lệ để trống phải được phân biệt với tỷ lệ bằng 0."),
          ("月次の予防保全の完了OK率はどう読む？",
           "月と設備、ステータスによる集計基準、状態別件数を完了OK率に添える。空欄とゼロを区別する。")),
    Topic("MMS-V-DOWN", "Markdowns/MMS_SCHEMA_SURVEY.md:13-14",
          ("Đối chiếu sự kiện dừng máy với bảng lý do dừng theo ngày cần đổi đơn vị nào?",
           "Thời lượng sự kiện dùng giây, bảng theo ngày dùng phút và số lượt. Đồng nhất máy, khoảng thời gian và đơn vị trước khi đối chiếu, tránh cộng cả hai nguồn."),
          ("停止イベントと日別停止理由の時間単位をどうそろえる？",
           "イベントは秒、日別表は分と発生回数である。設備、対象期間、単位をそろえて照合し、両方を加算しない。")),
    Topic("MMS-V-MATERIAL", MMS + ":636-649",
          ("Gộp vật tư đã dùng cho bảo trì theo tháng ra sao?",
           "Chọn tháng rồi phân nhóm theo vật tư và đơn vị của từng công việc. Cùng mã nhưng khác đơn vị phải tách riêng khi tổng hợp."),
          ("保全作業で使用した資材を月別に集計するには？",
           "対象月を選び、作業ごとの使用量を資材と単位で分ける。同一コードでも単位が異なる数量は別々に集計する。")),
)


def catalog():
    topics = sorted((*principles(), *PROCEDURES), key=lambda item: item.key)
    if len({topic.key for topic in topics}) != len(topics):
        raise ValueError("Duplicate topic ID")
    return topics
