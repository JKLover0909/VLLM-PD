# Brief dựng slide: Meibook — Trợ lý AI nội bộ, dữ liệu ở lại trong nhà máy

> **Dành cho người dựng slide (Claude/AI):** đây là nội dung nguồn. Hãy dựng bộ slide
> tiếng Việt khoảng 12–14 slide, phong cách doanh nghiệp, sạch, nhiều sơ đồ, ít chữ.
> Chỉ dùng các dữ kiện trong file này; không tự thêm số liệu, chứng nhận hay tính năng.
> Đọc kỹ mục **"Nguyên tắc khi viết"** ở cuối trước khi dựng.

---

## Thông điệp chính (một câu)

**Model AI, tài liệu, vector database và dữ liệu nghiệp vụ đều nằm trên máy chủ nội bộ;
mỗi lớp đều có cơ chế khóa riêng để dữ liệu không rò rỉ.**

Ba ý phụ xuyên suốt bộ slide:
1. **Sở hữu:** model được tải về một lần và chạy hoàn toàn trên GPU của công ty.
2. **Cô lập:** mỗi dịch vụ chỉ mở cổng trong máy, không mở ra mạng ngoài.
3. **Kiểm soát:** mọi câu hỏi và câu trả lời đi qua các lớp kiểm tra trước khi tới người dùng.

---

## Đối tượng và giọng văn

- Người xem: ban lãnh đạo, phòng IT/an ninh thông tin, đối tác.
- Giọng: tự tin, cụ thể, có bằng chứng kỹ thuật; tránh thuật ngữ quá sâu ở slide chính,
  đưa chi tiết kỹ thuật xuống ghi chú (speaker notes).
- Màu gợi ý: xanh Meiko (`#0369a1`) làm chủ đạo, vàng an toàn (`#f59e0b`) để nhấn,
  nền sáng `#f7f9fc`. Biểu tượng ổ khóa/khiên cho các lớp bảo mật.

---

## Cấu trúc slide đề xuất

### Slide 1 — Tiêu đề
- **Meibook: Trợ lý AI nội bộ an toàn**
- Phụ đề: "Model, tài liệu và dữ liệu vận hành trên hạ tầng của chúng ta"

### Slide 2 — Vấn đề cần giải quyết
- Dùng chatbot AI công cộng nghĩa là đưa quy định nội bộ, dữ liệu nhân sự và sản xuất
  lên máy chủ của bên thứ ba.
- Rủi ro: lộ bí mật kinh doanh, vi phạm quy định bảo vệ dữ liệu cá nhân, mất kiểm soát
  dữ liệu đã gửi đi.
- **Mục tiêu:** tận dụng AI nhưng dữ liệu không rời hạ tầng công ty.

### Slide 3 — Kiến trúc tổng quan (sơ đồ chính)
Vẽ một khối lớn "Máy chủ nội bộ" chứa các khối nhỏ, mũi tên chỉ đi bên trong:

```
Người dùng (trình duyệt trong mạng nội bộ)
        │
        ▼
┌──────────────────── MÁY CHỦ NỘI BỘ ────────────────────┐
│  Web + API (FastAPI)  ── các lớp kiểm tra bảo mật       │
│        │                                                │
│        ├──► Cổng LLM (LiteLLM, chỉ mở trong máy)        │
│        │        └──► Model Qwen 3.5 9B trên GPU (Ollama) │
│        ├──► Vector DB (Qdrant, chỉ mở trong máy)        │
│        ├──► Embedding BGE-M3 + OCR Docling (trên máy)    │
│        └──► CSDL SQLite: nhân sự, MES, kho (chỉ đọc)    │
└─────────────────────────────────────────────────────────┘
```

Chú thích dưới sơ đồ: "Toàn bộ xử lý AI cốt lõi diễn ra trong khối này."

### Slide 4 — Bước 1: Tải và kiểm soát model
- Model ngôn ngữ **Qwen 3.5 9B** (bản lượng tử hóa Q4_K_M, ~6,6 GB) được tải **một lần**
  từ kho chính thức, sau đó lưu trên ổ đĩa máy chủ.
- Mỗi file model được định danh bằng **mã băm SHA-256**: file bị thay đổi hay hỏng đều
  phát hiện được.
- Model embedding **BAAI/bge-m3** (vector 1024 chiều) và model OCR/layout **Docling** được
  tải sẵn vào bộ nhớ đệm cục bộ.
- Sau khi tải, mọi lần suy luận dùng file trên máy, **không gửi câu hỏi hay tài liệu đi đâu
  để model trả lời**.
- Có chủ đích dùng một model duy nhất để tiết kiệm GPU và đơn giản hóa kiểm soát.

Hình gợi ý: luồng "Kho chính thức → Kiểm tra SHA-256 → Ổ đĩa máy chủ → GPU".

### Slide 5 — Bước 2: Triển khai model trên máy chủ local
- Model chạy bằng **Ollama** trên GPU nội bộ (NVIDIA RTX 5070 Ti, 16 GB).
- Ollama **chỉ lắng nghe ở `127.0.0.1`** (chính máy chủ). Container ứng dụng đi qua một cầu
  nối gắn vào mạng Docker nội bộ, không mở ra mạng LAN.
- **LiteLLM** đóng vai trò cổng duy nhất tới model:
  - Chỉ mở ở `127.0.0.1`, yêu cầu khóa truy cập.
  - Ứng dụng gọi model qua tên logic, không gọi thẳng vào model.
  - Giới hạn **1 yêu cầu đồng thời**, context 8.192 token: ngăn quá tải và giữ hiệu năng ổn định.
- Tắt chế độ "suy nghĩ" (thinking) của model để câu trả lời ngắn gọn, không lộ chuỗi suy luận nội bộ.

### Slide 6 — Bước 3: Nạp tài liệu (ingestion) an toàn
Luồng: **Tài liệu → OCR/Parse → Cắt đoạn → Embedding → Lưu vector + ảnh trang**

- OCR và phân tích bố cục bằng **Docling / PyMuPDF**, chạy trên máy chủ.
- Văn bản được cắt thành các đoạn có chồng lấp, sau đó **BGE-M3 tạo vector ngay trên máy**.
- Ảnh từng trang được sinh và lưu cục bộ để làm bằng chứng trích dẫn.
- Kiểm soát đầu vào khi người dùng tải tài liệu lên:
  - Chỉ chấp nhận danh sách định dạng cho phép.
  - Giới hạn dung lượng (25 MB/file) và số trang.
  - Giới hạn 10 lần tải/giờ.
- Tài liệu người dùng tải lên được **cô lập theo phiên**: phiên khác không truy xuất được.

### Slide 7 — Bước 4: Lưu trữ dữ liệu local
| Kho dữ liệu | Nội dung | Bảo vệ |
|---|---|---|
| **Qdrant** (vector DB) | Kho quy định nhân sự, kho tài liệu nghiên cứu, tài liệu tải lên theo phiên | Chỉ mở ở `127.0.0.1`; lưu trên ổ đĩa máy chủ |
| **SQLite nhân sự** | Danh bạ, phòng ban | File cục bộ; dùng để xác minh mã nhân viên |
| **SQLite MES / Kho** | Snapshot dữ liệu sản xuất và tồn kho | Mở **chỉ đọc** (read-only) |
| **Ảnh trang tài liệu** | Bằng chứng trích dẫn | Chỉ phục vụ file trong thư mục cho phép |

- Thư mục dữ liệu (CSDL, vector, tài liệu, token, log) **không bao giờ đưa vào Git**.
- Môi trường **Dev và Production tách biệt hoàn toàn về dữ liệu**: thử nghiệm không chạm
  dữ liệu thật; chỉ code đã kiểm tra mới được đưa lên Production.

### Slide 8 — Bước 5: RAG — trả lời có nguồn, không bịa
Luồng: **Câu hỏi → Vector hóa (local) → Tìm đoạn liên quan trong Qdrant → Model local
tổng hợp → Trả lời kèm nguồn**

- Câu trả lời **bám tài liệu nội bộ** và **kèm trích dẫn**; bấm vào xem được ảnh trang gốc.
- Khi tài liệu không có thông tin, hệ thống **nói rõ "không tìm thấy thông tin"** thay vì
  tự suy diễn quy định công ty.
- Câu hỏi tiếng Nhật được xử lý song ngữ Việt–Nhật bằng chính model nội bộ.

### Slide 9 — Truy vấn dữ liệu sản xuất an toàn
- Ưu tiên **truy vấn xác định (deterministic)**: câu hỏi phổ biến chạy SQL viết sẵn,
  kiểm chứng được, AI không tự tạo số liệu.
- Với câu hỏi phức tạp, AI được phép sinh SQL nhưng phải qua lớp kiểm soát:
  - Phân tích cú pháp và kiểm tra bằng **sqlglot** trước khi chạy.
  - Chỉ cho phép `SELECT` trên **danh sách view được duyệt**.
  - Chặn `INSERT/UPDATE/DELETE/DROP/ALTER/ATTACH/PRAGMA` và nhiều câu lệnh nối nhau.
  - Kết nối **chỉ đọc**, có giới hạn số dòng và thời gian chạy.
- Kết quả do AI sinh SQL được **gắn nhãn "độ tin cậy thấp"**, phân biệt với số liệu đã kiểm chứng.

### Slide 10 — Các lớp bảo vệ khi người dùng hỏi (sơ đồ "nhiều lớp")
Vẽ dạng phễu/khiên nhiều tầng, câu hỏi đi từ ngoài vào trong:

1. **Xác minh mã nhân viên** trước khi dùng các chế độ nghiệp vụ.
2. **Giới hạn tần suất**: 15 câu hỏi/phút, chống lạm dụng.
3. **Chặn prompt nguy hiểm** (prompt guard): phát hiện yêu cầu lấy cấu hình, mật khẩu,
   thay đổi dữ liệu hoặc vượt phạm vi.
4. **Giới hạn phạm vi** (scope guard): mỗi chế độ chỉ trả lời đúng mảng của mình.
5. **Làm sạch lịch sử hội thoại**: lượt bị từ chối không được đưa vào ngữ cảnh lần sau.
6. **Lọc câu trả lời trước khi hiển thị** (output guard): chặn câu trả lời chứa SQL thô,
   đường dẫn nội bộ hoặc dấu hiệu lộ dữ liệu, kể cả khi đang stream.

Câu chốt: "Kể cả khi model trả lời sai, lớp lọc cuối vẫn chặn dữ liệu nhạy cảm."

### Slide 11 — Dữ liệu nhạy cảm đặc biệt: xử lý không cần AI
- Thông số phần cứng máy chủ (CPU, RAM, GPU, ổ đĩa) được **hiển thị trực tiếp bằng mẫu
  xác định, không đưa vào model**.
- Câu hỏi và câu trả lời về phần cứng **bị loại khỏi lịch sử hội thoại** trước khi gửi
  câu hỏi tiếp theo tới model.
- Hành động có tác động ra ngoài (ví dụ soạn email) theo mô hình **Nháp → Xác nhận → Thực
  thi**: không có gì được gửi nếu người dùng chưa xác nhận.

### Slide 12 — Quản lý bí mật và vận hành
- Khóa và mật khẩu chỉ nằm trong file cấu hình **bị loại khỏi Git**, không viết cứng trong code.
- Token đăng nhập dịch vụ lưu với quyền chỉ chủ sở hữu đọc được.
- Trình duyệt **không bao giờ nhận** khóa của dịch vụ phía sau; máy chủ giữ và dùng thay.
- Log không ghi câu hỏi, mã nhân viên hay số liệu nhân sự/sản xuất thật.
- Coding Agent (công cụ tự sửa code) **tắt** trên môi trường web.
- Hơn **900 bài kiểm thử tự động** chạy trước mỗi lần cập nhật Production.

### Slide 13 — Tóm tắt: Dữ liệu ở đâu, ai chạm được
Bảng 3 cột "Thành phần | Nằm ở đâu | Ai truy cập được":

| Thành phần | Nằm ở đâu | Ai truy cập được |
|---|---|---|
| Model AI | GPU máy chủ nội bộ | Chỉ ứng dụng, qua cổng có khóa |
| Tài liệu và vector | Ổ đĩa máy chủ (Qdrant) | Chỉ ứng dụng; tài liệu tải lên tách theo phiên |
| Dữ liệu sản xuất | SQLite chỉ đọc trên máy chủ | Chỉ ứng dụng, qua SQL đã kiểm duyệt |
| Khóa, mật khẩu | File cấu hình ngoài Git | Quản trị viên máy chủ |

### Slide 14 — Lộ trình tăng cường (tùy chọn)
Thể hiện tinh thần cải tiến liên tục:
- Đăng nhập tập trung (SSO) thay cho mã nhân viên.
- HTTPS nội bộ cho toàn bộ kết nối trình duyệt.
- Mã hóa dữ liệu khi lưu trữ (encryption at rest).
- Nhật ký kiểm toán (audit log) cho thao tác quản trị.

---

## Nguyên tắc khi viết (bắt buộc)

Để bộ slide **chính xác và không bị phản bác** khi phòng IT kiểm tra:

1. **Không dùng các cụm:** "100% offline", "air-gapped", "không bao giờ có dữ liệu rời
   khỏi hệ thống", "không thể bị tấn công", "đạt chuẩn ISO/SOC". Hệ thống chưa được
   chứng nhận và vẫn có kết nối mạng.
2. Dùng cách diễn đạt có phạm vi rõ ràng, ví dụ "**xử lý AI cốt lõi** diễn ra trên máy chủ
   nội bộ", "model **chạy** trên GPU nội bộ", "dịch vụ **chỉ mở trong máy**".
3. "Xác minh mã nhân viên" là **cổng kiểm soát truy cập**, chưa phải đăng nhập mạnh (không
   gọi là "xác thực hai lớp" hay "SSO").
4. Không đưa vào slide: địa chỉ IP, tên máy, mật khẩu, mã nhân viên, tên người hay số liệu
   nhân sự/sản xuất thật. Ảnh minh họa dùng dữ liệu giả.
5. Số liệu chỉ dùng đúng các con số có trong file này (9B, ~6,6 GB, 1024 chiều, 8.192 token,
   1 yêu cầu đồng thời, 25 MB, 10 lần tải/giờ, 15 câu hỏi/phút, 900+ bài kiểm thử, GPU 16 GB).
