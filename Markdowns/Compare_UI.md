# So sánh hiệu năng và trải nghiệm giao diện: Meibook UI vs Open WebUI

_Ngày đo: 2026-12-08 — Máy Dev `/home/jkl/Code/VLLM-PD` (Intel Core Ultra 7 265KF, NVIDIA RTX 5070 Ti, Chromium headless qua Playwright + Chrome DevTools Protocol)._

## 1. Bối cảnh và phương pháp đo

Cả hai giao diện đều nhận **cùng một luồng câu trả lời tổng hợp** (2.830 ký tự tiếng Việt có bảng Markdown và danh sách có số thứ tự, chia thành **158 mảnh** gửi cách nhau **30 ms**, tổng thời gian stream ~5 giây). Mạng và backend LLM được cố định bằng dữ liệu giả lập:
- **Meibook UI** (`frontend/dist` trên nhánh `dev`): phục vụ từ static server cục bộ, `POST /query/stream` trả SSE từng mảnh theo đúng nhịp 30 ms. Đo ở cả hai trạng thái **bật hiệu ứng** (`motion=on`) và **tắt hiệu ứng** (`prefers-reduced-motion` + tắt toggle).
- **Open WebUI** (`v0.14.0`, container `meibook-openwebui-dev` ở cổng `3000`): gọi qua một Pipe Function tạm chạy trên đúng luồng WebSocket/Svelte thật của Open WebUI với cùng 158 mảnh × 30 ms (pipe tạm đã gỡ ngay sau khi đo).

Mỗi cấu hình được đo 2 pha:
- **Idle (3 giây)** trên màn hình mở đầu, không tương tác.
- **Stream (~5 giây)** từ lúc nhấn Enter gửi câu hỏi tới khi mảnh cuối `[END-BENCH]` hiển thị trên trang.

Các chỉ số đọc trực tiếp từ `requestAnimationFrame`, `PerformanceObserver("longtask")` và CDP `Performance.getMetrics`: FPS, khung hình p95/lớn nhất, số khung hình chậm hơn 33,4 ms (`jank33`), số tác vụ nghẽn > 50 ms (`longTasks`), thời gian JS (`scriptMs`), tính lại layout (`layoutMs`, `layouts`), tính lại style (`styleMs`, `styleRecalcs`), bộ nhớ JS (`heapMB`) và số nút DOM (`domNodes`).

---

## 2. Kết quả đo trước khi tối ưu

### 2.1. Máy bình thường (1× CPU, GPU thật RTX 5070 Ti — trung vị 3 lần chạy)

| Chỉ số | Meibook (bật hiệu ứng) | Meibook (tắt hiệu ứng) | Open WebUI v0.14.0 |
|---|---:|---:|---:|
| **Idle 3 s — FPS** | 59,9 | 60,2 | 60,3 |
| **Idle 3 s — số lần Layout / Layout ms** | **180** / 4 ms | 0 / 0 ms | 0 / 0 ms |
| **Idle 3 s — số nút DOM / JS Heap** | 289 / 5,1 MB | 296 / 4,9 MB | 8.616 / 30,2 MB |
| **Stream — FPS** | 59,9 | 60,0 | 60,0 |
| **Stream — khung hình chậm (>33 ms) / longTasks** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Stream — JS scriptMs** | 236 ms | 190 ms | 317 ms |
| **Stream — styleMs / styleRecalcs** | 67 ms / 371 | 7 ms / 42 | 185 ms / 736 |
| **Stream — layoutMs / số lần Layout** | **98 ms / 475** | **44 ms / 169** | 58 ms / 313 |
| **Stream — số nút DOM / JS Heap** | 519 / 6,2 MB | 524 / 7,4 MB | 8.604 / 32,4 MB |

### 2.2. Giả lập máy văn phòng yếu (6× CPU throttle — trung vị 2 lần chạy)

| Chỉ số khi đang stream | Meibook (bật hiệu ứng) | Meibook (tắt hiệu ứng) | Open WebUI v0.14.0 |
|---|---:|---:|---:|
| **FPS** (GPU thật / WebGL phần mềm SwiftShader) | **59,3 / 59,1** | **59,6 / 59,2** | **49,5 / 46,9** |
| **Khung hình p95** | 16,8 / 16,8 ms | 16,8 / 16,7 ms | 33,4 / 33,4 ms |
| **Khung hình chậm nhất (`maxFrameMs`)** | 66,7 / 83,4 ms | 50,0 / 66,7 ms | **183,3 / 200,0 ms** |
| **Khung hình giật (>33 ms)** | 1,0 / 1,5 | 1,0 / 1,0 | **9,5 / 17,0** |
| **Tác vụ nghẽn >50 ms (`longTasks` / tổng ms)** | 1 (69–77 ms) | 1 (68 ms) | **3,5 (341–347 ms)** |
| **JS scriptMs** | 999–1.186 ms | 831–950 ms | 1.636–1.728 ms |
| **styleMs** | 230–352 ms | 37–39 ms | 1.034–1.071 ms |
| **layoutMs / số lần Layout** | **360–456 ms / 474–476** | **189–220 ms / 167–168** | 331–338 ms / 297–299 |

### 2.3. Phân tích nguyên nhân gốc

1. **Về mặt hiệu năng thuần, Meibook nhẹ hơn Open WebUI rõ rệt** ở số lượng DOM (519 vs 8.604), bộ nhớ JS (6,2 MB vs 32,4 MB), thời gian chạy JS và tính style; trên máy CPU yếu Open WebUI tụt xuống 47–49 FPS với khung hình nghẽn 183–200 ms, trong khi Meibook vẫn giữ ~59 FPS.
2. **Điểm yếu kỹ thuật thật sự của Meibook nằm ở số lần tính lại Layout** (180 lần/3 s lúc đứng yên và ~475 lần lúc stream). Phân tích cô lập từng hoạt ảnh bằng CDP xác định chính xác 4 nguồn gây layout:
   - `.robot-floating` (phần tử `<g>` bên trong SVG) dùng `@keyframes robot-hover { transform: translateY(-4px) }`. Chromium không đưa hoạt ảnh `<g>` trong SVG lên GPU compositor riêng → gây **60 lần layout/giây** liên tục ngay cả khi đứng yên.
   - `@keyframes presence-eq` (`styles.css`) và `@keyframes waiting-bar` (`intro.css`) hoạt ảnh thuộc tính **`height`** thay vì `transform: scaleY(...)` → gây layout lại mỗi khung hình khi hiển thị chip đang xử lý/trả lời.
   - `MutationObserver` theo dõi toàn bộ subtree trong `RoamingRobot.jsx` chạy mỗi lần có token mới, kéo theo `getBoundingClientRect()` (forced synchronous layout) trong suốt quá trình stream.
   - `useEffect` gọi `scrollTo({ behavior: "smooth" })` ở mỗi cập nhật `messages` khi đang stream → vừa chồng hàng trăm animation cuộn mượt, vừa kéo trang ngược lại khi người dùng cuộn lên đọc phần trên.
3. **Vì sao mắt người vẫn cảm thấy Open WebUI "mượt" hơn:** không phải do FPS mà do **tính tiết chế thị giác** (nền phẳng, ít yếu tố chuyển động cùng lúc, khung chat trung tâm quen thuộc, cuộn bám đáy tôn trọng thao tác tay người dùng).

---

## 3. Tối ưu layout đã triển khai trên Meibook và số đo sau tối ưu

### 3.1. Các thay đổi kỹ thuật (không làm mất tính năng)

- **Đưa hoạt ảnh lơ lửng của robot lên phần tử HTML bao ngoài** (`.agent-robot` với `will-change: transform`) thay vì `<g class="robot-floating">` trong SVG → GPU composite hoàn toàn.
- **Đổi `@keyframes presence-eq` và `@keyframes waiting-bar`** từ hoạt ảnh `height` sang `transform: scaleY(...)` (`transform-origin: bottom center`).
- **Tạm dừng `MutationObserver` của `RoamingRobot` khi đang `answering`** trong hội thoại (`frontend/src/scroll-follow.js` + `RoamingRobot.jsx`); `ResizeObserver` và `scroll` vẫn đảm bảo robot bám đúng vị trí.
- **Cuộn bám đáy thông minh kiểu ChatGPT (`scroll-follow.js` + `main.jsx`):** khi đang stream dùng cuộn tức thì (`behavior: "auto"`) và **dừng kéo xuống nếu người dùng đã cuộn ngược lên đọc**, đồng thời hiện nút tròn **cuộn xuống cuối** (`.scroll-to-bottom-btn`) ở góc dưới phải.
- **Cô lập layout cho từng tin nhắn** bằng `content-visibility: auto; contain-intrinsic-size: auto 120px;` để hội thoại dài không làm nặng các tin nhắn ngoài màn hình.

### 3.2. So sánh trước / sau tối ưu (trên đúng cùng bộ đo)

| Tình huống & chỉ số | Meibook trước | Meibook sau | Giảm | So với Open WebUI |
|---|---:|---:|---:|---:|
| **Idle 3 s (1× CPU) — số lần Layout** | 180 | **15** | **-92%** | Open WebUI: 0 |
| **Idle 3 s (1× CPU) — layoutMs** | 4 ms | **0 ms** | **-100%** | Open WebUI: 0 ms |
| **Idle 3 s (6× CPU, SW) — layoutMs** | 22,5 ms | **0,0 ms** | **-100%** | Open WebUI: 0 ms |
| **Stream (1× CPU) — số lần Layout** | 475 | **251** | **-47%** | **Tốt hơn Open WebUI (313)** |
| **Stream (1× CPU) — layoutMs** | 98 ms | **44 ms** | **-55%** | **Tốt hơn Open WebUI (58 ms)** |
| **Stream (1× CPU) — scriptMs** | 236 ms | **182 ms** | **-23%** | **Tốt hơn Open WebUI (317 ms)** |
| **Stream (6× CPU, GPU) — layoutMs / layouts** | 360 ms / 474 | **201 ms / 248** | **-44% / -48%** | **Tốt hơn Open WebUI (331 ms / 297)** |
| **Stream (6× CPU, SW) — layoutMs / layouts** | 456 ms / 476 | **257 ms / 243** | **-44% / -49%** | **Tốt hơn Open WebUI (338 ms / 299)** |

_(8–15 layout còn lại trong 3 s idle đến từ một nhịp chớp mắt SVG `robot-blink` 6 giây/lần — không đáng kể, `layoutMs = 0 ms`.)_

---

## 4. Các mẫu thiết kế quen thuộc kiểu ChatGPT có thể tận dụng cho Meibook

Người dùng phổ thông trong nhà máy và văn phòng đã quen với mô hình tương tác của ChatGPT / Claude Web. Tận dụng đúng các quy ước quen thuộc này giúp giảm thời gian làm quen mà vẫn giữ được lợi thế nghiệp vụ của Meibook (chế độ MES/WMS/HR/QA/Research, trích dẫn ảnh trang, cổng mã nhân viên):

| Mẫu quen thuộc từ ChatGPT | Giá trị với người dùng phổ thông | Đánh giá áp dụng cho Meibook |
|---|---|---|
| **1. Nút cuộn xuống cuối + không giật cuộn khi đang đọc** | Đang stream câu trả lời dài vẫn kéo lên đọc phần đầu được, bấm 1 nút mũi tên để về cuối. | **Đã triển khai trong phiên này.** |
| **2. Ô nhập chat luôn sẵn sàng ngay ở giữa màn hình mở đầu** | Thấy ô nhập là gõ được ngay — không phải tìm và bấm nút "Tự nhập" trước. Các thẻ tác vụ ngắn đặt thành 1 hàng chip gọn ngay dưới ô nhập (kiểu ChatGPT/Claude). | **Nên cân nhắc (tác động cao nhất về độ thân thiện).** Cần thống nhất vì màn hình hiện tại chủ đích ẩn ô nhập để nhấn mạnh chọn tác vụ. |
| **3. Nút "Cuộc trò chuyện mới" (`+` / cây bút) thay cho biểu tượng thùng rác** | Người dùng phổ thông sợ bấm "Thùng rác" (cảm giác phá hủy dữ liệu) dù thực chất chỉ muốn hỏi chủ đề mới. | **Dễ làm, ít rủi ro:** đổi nhãn/icon hoặc thêm nút `+ Cuộc trò chuyện mới` cạnh nút xóa. |
| **4. Thanh công cụ nhẹ dưới mỗi câu trả lời (Sao chép, Hỏi lại / Tạo lại)** | Nút "Thử lại" (Regenerate) và "Sửa câu hỏi vừa gửi" là hai thao tác rất quen khi câu trả lời chưa đúng ý. | **Khả thi (trung bình):** tái sử dụng `sendMessage` cho nút "Hỏi lại"; lưu ý không tự chạy lại các hành động gửi mail / đặt lịch. |
| **5. Khối code / bảng dữ liệu có nút "Sao chép" riêng** | Nhân viên thường muốn copy nhanh một bảng số liệu MES/WMS hoặc một đoạn hướng dẫn IT sang Excel/email. | **Dễ làm (tác động tốt):** thêm nút Copy góc trên bảng / `<pre>` trong `MessageMarkdown`. |
| **6. Dòng trạng thái gọn 1 dòng có thể bấm mở chi tiết** | Lúc chờ chỉ hiện một dòng mảnh (như "Đang tra cứu MES…"); ai muốn xem chi tiết các bước mới bấm mở. Đỡ rối mắt hơn nhiều huy hiệu cùng nhấp nháy. | **Dễ tinh chỉnh:** thu gọn `LivePresencePill` / chip trạng thái theo hướng tối giản khi đang trả lời. |
| **7. Câu trả lời trải thẳng trên nền sạch (hoặc giảm viền đậm của bóng thoại)** | Kiểu ChatGPT/Claude để câu trả lời của AI không đóng khung viền đậm 2px + bóng cứng, nên đọc bảng và tài liệu dài dễ chịu hơn nhiều; chỉ giữ bong bóng nhẹ cho câu hỏi của người dùng. | **Tùy gu thẩm mỹ:** nếu muốn giữ bản sắc robot + truyện tranh thì giữ bóng thoại; nếu ưu tiên cảm giác hiện đại, dễ đọc tài liệu dài như ChatGPT thì nên làm phẳng khung câu trả lời AI. |
| **8. Lịch sử các cuộc trò chuyện ở thanh bên trái** | Cho phép quay lại câu hỏi hôm qua mà không phải hỏi lại từ đầu (Open WebUI và ChatGPT đều có). | **Nặng hơn (cần backend):** hiện Meibook chỉ lưu 1 phiên/mode ở `localStorage`; làm thật cần API lưu danh sách phiên theo `employee_id`. |

### Đề xuất lộ trình áp dụng (nếu làm tiếp)
1. **Nhóm nhanh, giữ nguyên kiến trúc (1 phiên):** (2) đặt ô nhập ngay trên màn hình mở đầu kèm hàng chip tác vụ gọn; (3) nút "Cuộc trò chuyện mới" thân thiện; (5) nút Copy cho từng bảng/khối code; (4) nút "Hỏi lại" (không áp dụng cho Gmail/Calendar).
2. **Nhóm thẩm mỹ (tùy chọn của bạn):** làm phẳng khung câu trả lời AI cho dễ đọc báo cáo/bảng dài, chỉ giữ bong bóng nhẹ cho tin nhắn người dùng, đồng thời giữ robot ở chế độ nhẹ nhàng (không bật nhiều hoạt ảnh nền cùng lúc).
3. **Nhóm nâng cấp lớn (nếu cần dùng lâu dài):** bổ sung danh sách lịch sử hội thoại theo người dùng ở backend (hoặc chuyển sang LibreChat nếu muốn có sẵn quản trị người dùng + lịch sử + đổi thương hiệu MIT).

---

## 5. Giới hạn của phép đo

- Chỉ đo kịch bản **1 lượt hỏi–đáp** (2.830 ký tự); chưa đo hội thoại dài 20–30 lượt (nơi `content-visibility: auto` mới phát huy mạnh nhất).
- Đo trong Chromium headless trên Linux; chưa đo trên Safari/iOS hoặc máy Windows thực tế của nhân viên.
- Không đo cảm nhận trễ mạng thật từ LLM (cố ý giữ cố định 30 ms/mảnh để tách riêng chi phí giao diện).
