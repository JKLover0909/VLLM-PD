# QLoRA nhà máy trên Dev

Chạy trong `services/meibook` trên máy Dev. Ba lệnh `train`, `eval`, `ask` dùng model trên đĩa. Lệnh `ask` đăng ký provider `factory/qwen3` trong tiến trình LiteLLM Python của CLI. `--route` chỉ hiển thị đề xuất cho câu hỏi có một mã dạng `DM-731`. Ứng dụng Work quản lý quyền và thực thi công cụ riêng.

## Work trên Meibook Dev

Work dùng `router-v2` để gợi ý công cụ hoặc lưu ý nghiệp vụ trước khi gọi model trả lời. Gợi ý chỉ áp dụng cho câu hỏi nhà máy tối đa 512 ký tự có một mã dạng `DM-731` trong phạm vi công ty. Luồng chọn mẫu, kế hoạch liên kết Lot, tệp đính kèm và tìm web tường minh có cách xử lý riêng. Router chỉ nhận câu hỏi hiện tại. Work đối chiếu mã, danh sách công cụ và quyền truy cập, rồi kiểm tra đối số của từng lệnh như thường lệ. Sự kiện SSE `status` có `router: "router-v2"` khi Work dùng gợi ý. Khi worker bận, phản hồi sai định dạng hoặc quá hạn 3 giây, Work tiếp tục bằng model đã chọn.

Chuẩn bị image `meibook-web:dev`, hai gói trong `.cache/factory-qlora/lib` theo phần tái lập, adapter tại `eval/results/factory-qlora/router-v2/adapter` và cache Hugging Face của Qwen3-4B-Instruct-2507 ở revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Có thể đặt `FACTORY_QWEN_CACHE` trỏ tới thư mục model chứa cả `blobs` và `snapshots`.

Để bật trên máy Dev, đặt `COMPOSE_PROFILES=factory-router` và `FACTORY_ROUTER_ENABLED=true` trong `.env` cục bộ của Compose. Sau khi kiểm tra đích theo AGENTS.md, chạy từ `services/meibook` với image Dev đã chuẩn bị.

```bash
docker compose -f docker-compose.dev.yml up -d --no-build --no-deps factory-router app
docker compose -f docker-compose.dev.yml exec -T app curl -fsS http://factory-router:8080/health
```

Worker chỉ phục vụ mạng Compose, nạp trọng số ngoại tuyến và xử lý từng yêu cầu một. Để tắt, đặt `FACTORY_ROUTER_ENABLED=false`, tạo lại `app` bằng lệnh trên với riêng `app`, dừng `factory-router` rồi bỏ profile khỏi cấu hình cục bộ.

## Vòng 2 · Chọn công cụ và duyệt kiến thức

Trên RTX 5070 Ti, `router-v2` dùng Qwen3-4B-Instruct-2507, NF4 và 1.600 mẫu định tuyến tổng hợp. Bộ này gồm 20 tình huống, mỗi tình huống có 5 cách hỏi mỗi ngôn ngữ và 8 biến thể mã đối tượng. Mỗi câu chỉ có một đối tượng. Mô hình học dự đoán hành động đầu tiên và mã. Thử nghiệm dùng phiên bản CLI, chưa kiểm tra gọi công cụ thật hoặc truy vấn số liệu.

| Adapter | 80 câu cũ | 40 câu mới | QA | MES | WMS | MMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qlora4-low | 68 | 37 | 22/30 | 24/30 | 29/30 | 30/30 |
| router-v2 | 74 | 38 | 25/30 | 28/30 | 29/30 | 30/30 |

80 câu cũ đã được dùng để phân tích lỗi. 40 câu mới dùng cách hỏi và mã mới trong cùng nhóm tình huống. Dự đoán còn nhầm giữa kiểm chuẩn panme, tra cứu loại thay đổi 5M1E và báo cáo bất thường. Xem kết quả từng câu tại `bench-router-v1/predictions.jsonl` và `bench-router-v2/predictions.jsonl` trong thư mục kết quả.

### Duyệt theo chủ đề

Mở `eval/results/factory-qlora/Meibook-review.xlsx` và lưu bản sao. Mỗi trang chuyên môn có 4 nguyên lý chung và 6 quy tắc theo phiên bản, mỗi dòng gồm cả tiếng Việt và tiếng Nhật. Chọn quyết định ở E, nhập người duyệt ở F và đề xuất sửa ở G. Quyết định Duyệt áp dụng cho cả hai ngôn ngữ. Khi sửa đáp án hoặc trích đoạn nội bộ, tạo sổ mới và đối chiếu lại. Kiểm tra phiên bản bao gồm văn bản tham chiếu cục bộ và địa chỉ URL đối với tài liệu bên ngoài. Người duyệt cần đối chiếu nội dung tại URL.

Lệnh `create` dùng XlsxWriter 3.2.9, `check` và `seeds` dùng openpyxl 3.1.5 trong môi trường Dev. Có thể kiểm tra ngay sổ đang chờ duyệt. Lệnh `seeds` xuất các cặp hỏi đáp nguyên lý đã duyệt kèm nguồn và phiên bản. Mỗi lần xuất dùng một tên tệp mới.

```bash
ft_runs=eval/results/factory-qlora
scripts/meibook-python -B -m scripts.factory_qlora.review check "$ft_runs/Meibook-review.xlsx"
scripts/meibook-python -B -m scripts.factory_qlora.review create "$ft_runs/review-next.xlsx"
scripts/meibook-python -B -m scripts.factory_qlora.review seeds "$ft_runs/review-next.xlsx" --out "$ft_runs/seeds.jsonl"
```

Tra cứu dùng BGE-M3 cục bộ trên CPU. Khi chủ đề đứng đầu đã được duyệt và vượt ngưỡng, CLI trả nguyên văn kèm nguồn. Câu hỏi có độ tương đồng dưới 0,58 hoặc chênh lệch dưới 0,05 so với ứng viên kế tiếp cần làm rõ. Trạng thái `pending_review` nghĩa là cần duyệt chủ đề phù hợp nhất. Khi chưa có mục được duyệt, CLI trả `no_approved_topics`.

```bash
env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 scripts/meibook-python -B -m scripts.factory_qlora.references \
  --review "$ft_runs/review-next.xlsx" --lang vi --question 'FPY là gì?'
env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 scripts/meibook-python -B -m scripts.factory_qlora.references \
  --benchmark "$ft_runs/references-guarded.json"
```

Phép đo ngoại tuyến trên bản nháp kiểm tra mã chủ đề, không đánh giá độ đúng của câu trả lời. Trong 80 câu có nguồn, chủ đề đầu đúng 75 lần. Sau khi áp ngưỡng, hệ thống chọn đúng 59 và đề nghị làm rõ 21. Bộ lọc đã được điều chỉnh sau khi kiểm tra lỗi lạc đề. Cả 24 câu ngoài phạm vi trong bộ phát triển đều bị loại sau điều chỉnh.

## Vòng 1 · Kết quả trên RTX 5070 Ti ngày 22/12/2026

| Bản chạy | Đúng hành động và mã /80 | Đủ từ khóa /32 | Đáp án đầu /16 | Đúng cả định dạng /16 |
| --- | ---: | ---: | ---: | ---: |
| chat-vtea qua proxy Dev | 60 | 20 | 15 | 15 |
| Qwen3-4B-Instruct-2507 gốc | 14 | 15 | 12 | 12 |
| qlora4 | 67 | 16 | 8 | 8 |
| qlora4-low | 68 | 11 | 11 | 11 |
| Qwen3-8B gốc NF4 | 25 | 10 | 12 | 12 |
| qlora8 | 64 | 11 | 13 | 4 |

Ưu tiên thử `qlora4-low` khi chọn công cụ. Kết quả trên từng nhóm là QA 14/20, MES 15/20, WMS 19/20 và MMS 20/20. Bản này từng nhầm yêu cầu tra hạn hiệu chuẩn với bảo trì quá hạn. Bản 8B có trường hợp chọn đúng đáp án tồn kho nhưng viết sai phương trình. Dùng `chat-vtea` cho câu giải thích trong thời gian thử nghiệm. Các số đo dựa trên câu hỏi ngắn, một lượt. Xem từng câu trong `eval/results/factory-qlora/<tên lượt đánh giá>/predictions.jsonl` và bảng tổng hợp `comparison.json`.

## Thử adapter đã tạo

```bash
ft_cache="$PWD/.cache/factory-qlora"
ft_runs=eval/results/factory-qlora
ft_4b="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
ft_8b="$ft_cache/qwen3-8b-nf4"

factory() {
  env MEIBOOK_ALLOW_GPU=1 PYTHONPATH="$ft_cache/lib" HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
    scripts/meibook-python -B -u -m scripts.factory_qlora.local "$@"
}

factory ask --model "$ft_4b" --adapter "$ft_runs/router-v2/adapter" \
  --route --question 'Tra tồn kho WMS cho vật tư DM-731?'

factory ask --model "$ft_8b" --adapter "$ft_runs/qlora8/adapter" \
  --question 'FIFOとFEFOの違いは？'
```

## Tái lập thử nghiệm

Để lặp lại vòng 2, dùng hàm `factory` và các đường dẫn ở trên. Dùng `--routing-only` khi so sánh với adapter vòng 1.

```bash
factory train --routing-only --model "$ft_4b" --out "$ft_runs/router-replay" --batch 8 --lr 0.00008
factory eval --routing-only --model "$ft_4b" --adapter "$ft_runs/router-replay/adapter" --out "$ft_runs/bench-replay" --batch 16
factory eval --routing-only --model "$ft_4b" --adapter "$ft_runs/qlora4-low/adapter" --out "$ft_runs/bench-old" --batch 16
```

Môi trường đã chạy dùng Torch 2.11.0+cu128, Transformers 4.57.6, Accelerate 1.14.0 và LiteLLM 1.83.0. Khi tạo cache mới, cài hai gói vào thư mục riêng bằng `scripts/meibook-python -m pip install --no-deps --target "$ft_cache/lib" peft==0.17.1 bitsandbytes==0.49.2`.

- Model 4B dùng snapshot [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554), lượng tử hóa NF4 lúc nạp.
- Model 8B dùng [Qwen3-8B-bnb-4bit](https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit/tree/1deaf68f694c40dbce295da300851729d759b21a). File `model.safetensors` có SHA-256 `2d7930212c1a43efade360fa2d66cc0188ebda793b08fb4f8ec1143299147381`.

```bash
scripts/meibook-python -B -m scripts.factory_qlora.evaluate --export
factory eval --model "$ft_4b" --out "$ft_runs/replay-base" --batch 16
factory train --model "$ft_4b" --out "$ft_runs/replay" --batch 8 --lr 0.0002
factory eval --model "$ft_4b" --adapter "$ft_runs/replay/adapter" --out "$ft_runs/replay-eval" --batch 16
scripts/meibook-python -B -m scripts.factory_qlora.evaluate "$ft_runs/replay-eval/predictions.jsonl"
```

Mỗi lượt train dùng thư mục mới. Các lượt `qlora4-low` và `qlora8` dùng `--lr 0.00008`. Một epoch, seed 42, rank 16, alpha 32, dropout 0,05, bốn projection attention, loss chỉ tính câu trả lời và EOS. Adapter phụ thuộc đúng model gốc. Thống kê trong `train.json` và `eval.json` ghi số MiB PyTorch cấp phát cho tiến trình. Khi so sánh trên CPU chỉ cần đọc lại các file dự đoán.

Để đo lại dịch vụ LAN sau bước kiểm tra Compose Dev theo AGENTS.md, dùng alias `chat-vtea` tuần tự với toàn bộ đề tổng hợp.

```bash
docker compose -f docker-compose.dev.yml exec -T app python -B -m scripts.factory_qlora.evaluate --dev-baseline > "$ft_runs/vtea.jsonl"
docker compose -f docker-compose.dev.yml exec -T app python -B -m scripts.factory_qlora.evaluate --dev-transfer > "$ft_runs/vtea-transfer.jsonl"
```

## Cách đọc kết quả

Tập train gồm 1.280 mẫu chọn hành động từ 20 tình huống và 192 mẫu giải thích từ 16 chủ đề song ngữ. Mẫu lặp có biến đổi câu hỏi hoặc mã giả. Đề kiểm tra giữ riêng cách hỏi, mã và ngày. Các khái niệm ở phần giải thích cũng được dạy trong tập train.

- `routing` chấm khớp JSON gồm hành động và mã cho 80 câu. Đây là dự đoán bước đầu, chưa kiểm tra đủ tham số hay kết quả nghiệp vụ.
- `concepts` tìm các nhóm từ khóa trên 32 câu tự luận. Cần đọc lại để phát hiện cách diễn đạt tương đương và lập luận sai dù có đủ từ khóa.
- `transfer` chấm 16 câu trắc nghiệm vận dụng, yêu cầu một chữ cái và cho phép dấu chấm cuối. `first_choice` chấm riêng chữ cái đứng đầu, kể cả khi mô hình viết thêm lời giải. Đọc phần giải thích riêng để kiểm tra phép tính.

Câu hỏi vận hành dựa trên quy tắc Work trong `src/api/work_agent.py` cùng danh mục QA, MMS và Factory. Một số tài liệu đối chiếu cho các thẻ chuyên môn gồm [NIST về Cp/Cpk](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm), [Microsoft về FEFO](https://learn.microsoft.com/en-us/dynamics365/business-central/warehouse-picking-by-fefo), [Vorne về OEE](https://www.oee.com/calculating-oee/) và [IBM về MTTR](https://www.ibm.com/think/topics/mttr).
