# knowledge/

Tri thức đã kiểm cho agent; agent chỉ đọc thư mục này; tài liệu gốc `reference/msm/website-kb/` không sửa.

## Bố cục

- `README.md` — cách thêm/sửa một chủ đề, schema frontmatter, quy tắc review.
- `routes.txt` — danh sách đóng các đường dẫn màn hình hợp lệ, mỗi dòng `<route><TAB><bằng chứng file:dòng>`.
- `topics/` — 19 chủ đề, mỗi file một màn hình hoặc một nhóm chủ đề.
- `faq/` — 11 câu hỏi thường gặp, mỗi file một câu hỏi.

## Frontmatter (mỗi file, mỗi khóa một dòng, danh sách viết trên một dòng)

- `id` — trùng tên file, không đuôi `.md`.
- `title` — tên hiển thị tiếng Việt của chủ đề hoặc của câu hỏi (FAQ).
- `aliases` — danh sách cách gọi khác để truy xuất; FAQ dùng thêm để khớp câu hỏi.
- `url` — đường dẫn màn hình lấy từ `routes.txt`, để trống nếu không có một màn hình duy nhất.
- `chat` — `none`, `read` hoặc `write`: chủ đề chỉ giải thích, chỉ tra cứu, hay có thao tác.
- `tools` — tên tool trong `msm_agent.tools.REGISTRY` liên quan đến chủ đề, chỉ để tài liệu.
- `sources` — danh sách nguồn: mục tài liệu gốc hoặc file mã nguồn giao diện.
- `verified_at` — ngày kiểm nội dung so với nguồn giao diện.
- `topic` (chỉ FAQ) — id của chủ đề mà câu hỏi thuộc về.

## Quy tắc viết

- Một H2 cho một nội dung; nội dung viết lại bằng lời, không dán nguyên văn.
- Không emoji, không ký tự trang trí.
- Không ghi `http`; đường dẫn màn hình viết trong backticks.
- Không số liệu đếm hay dữ liệu thời gian thực.
- `verified_at` là ngày đã đối chiếu với nguồn giao diện.
- Alias: chỉ thêm alias cho cách gọi đã gặp trong góp ý/eval hoặc từ đồng nghĩa thật, kể cả không dấu và tiếng Anh.
- Mọi thay đổi phải được review so với mã nguồn giao diện trước khi merge.
