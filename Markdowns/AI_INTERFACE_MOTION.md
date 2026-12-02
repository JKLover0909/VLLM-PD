# Chuyển động giao diện AI cho ứng dụng React song ngữ doanh nghiệp

Ngày nghiên cứu: 2026-11-25. Tài liệu này kế thừa ghi chú ngày 2026-11-18 và đã đối chiếu lại với tài liệu gốc (primary docs).

Quy ước nhãn:
- **[Bằng chứng]**: nội dung đã kiểm tra trực tiếp trên tài liệu chính thức, đặc tả hoặc nghiên cứu được dẫn.
- **[Thứ cấp]**: số liệu do bên thứ ba đo; phải đo lại bằng build của mình trước khi dùng.
- **[Mục tiêu thiết kế]**: đề xuất của tài liệu này, không phải chuẩn đã công bố.

Bối cảnh codebase (đã kiểm tra trong Dev): `frontend/package.json` dùng React 18 + Vite 6, chưa có thư viện animation và cũng chưa có Tailwind. `styles.css` đã có 8 khối `prefers-reduced-motion`, và `frontend/src/motion.js` đã gọi `startViewTransition`.

## 1. "8 giây" và ấn tượng đầu tiên

- **[Bằng chứng]** Lindgaard và cộng sự (2006) cho người tham gia xem trang web trong 50 ms. Đánh giá độ hấp dẫn thị giác sau 50 ms khớp với đánh giá sau thời gian xem lâu hơn. Nguồn: [Nature news](https://www.nature.com/news/2006/060109/full/news060109-13.html), bài gốc tại [Behaviour & IT](https://www.tandfonline.com/doi/abs/10.1080/01449290500330448). Hệ quả: khung hình tĩnh đầu tiên quan trọng hơn mọi animation đến sau.
- **[Bằng chứng]** NN/g ghi nhận người dùng thường rời trang sau 10–20 s. 10 s đầu là giai đoạn quyết định, và đường cong chỉ phẳng dần sau khoảng 30 s. NN/g khuyên truyền đạt giá trị trong 10 s. Nguồn: [NN/g](https://www.nngroup.com/articles/how-long-do-users-stay-on-web-pages/).
- **[Bằng chứng]** Ba ngưỡng phản hồi: 0,1 s cho cảm giác tức thời; 1 s là giới hạn giữ mạch suy nghĩ (vượt quá thì cần chỉ báo đang xử lý); 10 s là giới hạn giữ chú ý. Với tác vụ trên 10 s, cần cho biết khi nào xong, có chỉ báo tiến độ và có cách hủy rõ ràng. Nguồn: [NN/g](https://www.nngroup.com/articles/response-times-3-important-limits/).
- **[Bằng chứng, từ phiên trước]** Con số "attention span 8 giây / cá vàng" không có nguồn gốc kiểm chứng được. Không nên dùng nó khi trình bày với stakeholder. Nguồn: [WSJ qua UW–Madison (PDF)](https://internet.psych.wisc.edu/wp-content/uploads/532-Master/532-UnitPages/Unit-09/Goldfish_MythBusting.pdf).
- **[Mục tiêu thiết kế]** Dùng "8 giây" làm khung kịch bản nội bộ, không phải luận cứ khoa học:
  - 0–0,1 s: lần paint đầu tiên đã có nhận diện thương hiệu (nền và mascot tĩnh, CSS inline).
  - 0,1–0,5 s: đúng một chuyển động "thức dậy".
  - 0,5–2 s: lời chào theo ngôn ngữ người dùng (vi/ja) và các thẻ tác vụ xuất hiện. Ô nhập phải focus được ngay.
  - 2–8 s: không thêm chuyển động có kịch bản. Từ đây mọi chuyển động phải xuất phát từ trạng thái thật.
  - Intro không được chặn tương tác. Chỉ phát bản đầy đủ một lần mỗi ngày hoặc phiên; các lần sau chỉ fade ngắn.

## 2. So sánh công nghệ

| Lựa chọn | Dữ kiện đã kiểm chứng | Phù hợp với ứng dụng này |
|---|---|---|
| **CSS transitions/keyframes + SVG inline** | **[Bằng chứng]** Nên giới hạn animation ở `opacity` và `transform` để ở compositor, tránh layout/paint. Chỉ dùng `will-change` khi đã gặp vấn đề hiệu năng. [web.dev](https://web.dev/articles/animations-guide) | **Mặc định.** Không thêm dependency, chạy offline, dễ tôn trọng reduced motion. |
| **View Transitions (same-document)** | **[Bằng chứng]** Đạt Baseline Newly Available ngày 14/10/2025 (Firefox 144). Bản Firefox đầu tiên chưa có *view transition types*. [web.dev](https://web.dev/blog/same-document-view-transitions-are-now-baseline-newly-available). Cần feature-detect `document.startViewTransition`, nếu thiếu thì cập nhật DOM trực tiếp. `skipTransition()` bỏ phần animation nhưng vẫn cập nhật DOM. Không nên phụ thuộc vào `ready` (promise này có thể reject dù DOM đã cập nhật); hãy chờ `updateCallbackDone`/`finished`. [Chrome Developers](https://developer.chrome.com/docs/web-platform/view-transitions/same-document) | **Nên dùng** cho chuyển mode (HR/MES/Research), mở panel nguồn và chuyển từ intro sang launcher. Codebase đã có `motion.js`. |
| **Motion (framer-motion)** | **[Bằng chứng]** Docs (đo bằng Rollup): `motion` component tối thiểu 43 kb; `m` + `LazyMotion` hơn 5 kb, thêm `domAnimation` +24 kb hoặc `domMax` +38 kb; `useAnimate` mini 3,3 kb (bản hybrid 23 kb). [motion.dev](https://motion.dev/docs/react-reduce-bundle-size). `MotionConfig reducedMotion="user"` tắt animation transform/layout nhưng giữ opacity và màu nền. `useReducedMotion` chỉ trả về boolean. [motion.dev](https://motion.dev/docs/react-accessibility) | Chỉ nên thêm khi cần layout animation, gesture hoặc exit animation phức tạp cho danh sách. Ưu tiên `LazyMotion` hoặc `useAnimate` mini. |
| **GSAP** | **[Bằng chứng]** Miễn phí, kể cả dùng thương mại và các plugin trước đây chỉ dành cho thành viên (SplitText, MorphSVG). License cấm dùng trong công cụ dựng animation trực quan cạnh tranh với Webflow. [GSAP license](https://gsap.com/community/standard-license/). `useGSAP()` tự revert khi unmount; handler tạo sau đó phải bọc bằng `contextSafe`; StrictMode khiến effect chạy hai lần. [GSAP React](https://gsap.com/resources/React/). `gsap.matchMedia()` hỗ trợ điều kiện `prefers-reduced-motion` và tự revert khi điều kiện đổi. [GSAP docs](https://gsap.com/docs/v3/GSAP/gsap.matchMedia()/) | Hợp với timeline dài hoặc nhiều bước. Với một intro 2–3 s thì quá mức cần thiết. Kích thước core chưa được xác minh từ nguồn gốc. |
| **Three.js / React Three Fiber** | **[Bằng chứng]** R3F: `frameloop="demand"` chỉ render khi có thay đổi. Mutation trực tiếp cần gọi `invalidate()`. Nên giữ draw call ở mức vài trăm. Adaptive DPR qua `regress`/`PerformanceMonitor` phải tự opt-in. [R3F docs](https://r3f.docs.pmnd.rs/advanced/scaling-performance). **[Thứ cấp]** three khoảng 131–139 KB gzip; R3F + drei + three khoảng 237–269 KB ([frapx-bench](https://github.com/kramhash/frapx-bench), [void](https://void.parthkapoor.me/docs/motion/3d-scenes)). | **Không nên** dùng cho hiệu ứng trang trí. Chỉ cân nhắc khi có nội dung 3D thật, ví dụ mô hình thiết bị, và phải lazy-load sau lần paint đầu. |
| **Rive** | **[Bằng chứng]** Runtime web (WASM, brotli -9): canvas-lite 707 KB thô / 222 KB nén; canvas 1728/567 KB; webgl2 2179/648 KB. [Rive runtime sizes](https://rive.app/docs/runtimes/runtime-sizes). React hooks điều khiển state machine và data binding (view model). [Rive React](https://rive.app/docs/runtimes/react/react) | Mạnh cho mascot có state machine do designer làm. Tuy nhiên ít nhất khoảng 222 KB nén chỉ cho runtime, nên chỉ đáng dùng nếu có designer Rive và mascot là tính năng lõi. |
| **Spline** | **[Bằng chứng]** Bản export self-hosted (dự án, asset và runtime trong một ZIP) chỉ có ở gói Enterprise. [Spline docs](https://docs.spline.design/exporting-your-scene/web/exporting-as-self-hosted-project). Nếu không self-host, scene/runtime tải từ hạ tầng Spline, nên mất khả năng chạy offline trong mạng nội bộ. **[Thứ cấp]** Runtime khoảng 520 KB+ ([void](https://void.parthkapoor.me/docs/motion/3d-scenes)). | **Không nên** dùng cho ứng dụng nội bộ cần offline/LAN. |
| **AI Elements (shadcn)** | **[Bằng chứng]** Đây không phải package npm: code được copy vào dự án ("The code is yours"). Có các pattern Chat, Message, Prompt Input, Reasoning, Chain of Thought, Tool, Task, Plan, Queue, Sources, Inline Citation, Confirmation, Context. `shimmer` là utility, không phải pattern. Thành phần dựng trên shadcn/ui (Trace, Code Block, Hover Card). [shadcn AI Elements](https://ui.shadcn.com/docs/ai-elements) | **Dùng làm mẫu tham chiếu, không cài nguyên khối**, vì codebase dùng CSS thuần, không có shadcn/Tailwind. Nên mô phỏng cấu trúc của Reasoning, Tool, Sources và Confirmation bằng component React và CSS sẵn có. |

## 3. UI gắn với sự kiện thật (real-event UI)

- **[Bằng chứng]** Theo AI Elements, các bước của agent nên tách thành đơn vị riêng: Reasoning, Tool, Task, Plan, Queue. Nguồn gốc câu trả lời là Sources/Inline Citation; xác nhận trước hành động là Confirmation. [shadcn AI Elements](https://ui.shadcn.com/docs/ai-elements)
- **[Mục tiêu thiết kế]** Ánh xạ vào Meibook. Mỗi trạng thái hiển thị phải đến từ một sự kiện SSE có thật:
  1. Nhãn động từ cụ thể theo stage backend thật, ví dụ "Đang tìm tài liệu" / 「資料を検索中」 hoặc "Đang truy vấn MES". Không dùng spinner trơn.
  2. Timeline từng bước (retrieval, dịch, MES SQL, Report Agent) có trạng thái queued/running/done/failed và thời lượng đo thật.
  3. Đồng hồ thời gian trôi; khi xong thu gọn thành "Đã xử lý trong N s". Không đặt đồng hồ đang chạy vào `aria-live`; chỉ thông báo khi trạng thái đổi.
  4. Với chờ trên 10 s, hiển thị đang làm gì và nút Hủy (theo NN/g ở trên). NN/g khuyên có thanh phần trăm, nhưng LLM streaming không biết trước tổng thời lượng. Vì vậy chỉ hiển thị phần trăm khi backend có tiến độ thật, ví dụ số trang đã index; tuyệt đối không bịa phần trăm.
  5. Văn bản stream chỉ mọc xuống dưới, không animate từng token. Ngừng auto-scroll khi người dùng cuộn lên.
  6. Kết quả có độ tin cậy thấp (WMS SQL do LLM sinh) phải có nhãn khác hẳn kết quả deterministic, theo quy định tại AGENTS.md §4.2b.
  7. Glow/orb chỉ sáng khi có trạng thái thật và tắt khi stream dừng. Không hiển thị "reasoning" giả.

## 4. Giảm chuyển động (reduced motion) và khả năng tiếp cận

- **[Bằng chứng]** `prefers-reduced-motion` có giá trị `no-preference` và `reduce`, đạt Baseline Widely available từ 01/2020. MDN mô tả mục đích là giảm chuyển động *không thiết yếu*. Ví dụ của MDN thay animation pulse bằng fade nhẹ chứ không xóa hẳn. [MDN](https://developer.mozilla.org/en-US/docs/Web/CSS/@media/prefers-reduced-motion)
- **[Bằng chứng]** Chrome lưu ý "reduced motion" không có nghĩa là không chuyển động. Có thể giữ hiệu ứng nhẹ còn diễn đạt quan hệ giữa các phần tử. [Chrome Developers](https://developer.chrome.com/docs/web-platform/view-transitions/same-document)
- **[Bằng chứng]** WCAG 2.2.2 Pause, Stop, Hide (Level A): nội dung chuyển động tự khởi động, kéo dài quá 5 s và hiển thị song song với nội dung khác phải có cách tạm dừng, dừng hoặc ẩn, trừ khi thiết yếu ([W3C WCAG source](https://github.com/w3c/wcag/blob/main/guidelines/sc/20/pause-stop-hide.html)). WCAG 2.3.3 Animation from Interactions (Level AAA): animation chuyển động do tương tác kích hoạt phải tắt được, trừ khi thiết yếu ([W3C WCAG source](https://github.com/w3c/wcag/blob/main/guidelines/sc/21/animation-from-interactions.html)). Không nhấp nháy quá 3 lần mỗi giây. [web.dev Learn Accessibility](https://web.dev/learn/accessibility/motion)
- **[Bằng chứng]** web.dev gợi ý vẫn cho người dùng tự chọn trong app thay vì chỉ dựa vào cài đặt hệ điều hành. [web.dev](https://web.dev/learn/accessibility/motion)
- **[Mục tiêu thiết kế]**
  - Ở chế độ `reduce`, intro chỉ còn tư thế tĩnh; chuyển cảnh đổi thành crossfade ngắn hoặc `skipTransition()`.
  - Trạng thái cuối luôn hiển thị; không để nội dung kẹt ở `opacity: 0`.
  - Thêm tùy chọn "Giảm chuyển động / 動きを減らす" trong app, mặc định theo hệ điều hành.
  - Ambient motion lặp quá 5 s (glow, mascot đi lại) cần nút tạm dừng, hoặc phải tự dừng trước 5 s.

## 5. Độ trễ tương tác

- **[Bằng chứng]** INP đo độ trễ từ click, tap hoặc phím đến khung hình kế tiếp, gồm input delay, processing và presentation delay. Ngưỡng tốt là ≤ 200 ms, cần cải thiện là ≤ 500 ms, kém là > 500 ms, xét ở phân vị 75. [web.dev INP](https://web.dev/articles/inp)
- **[Bằng chứng]** Trong handler, chỉ chạy phần cần cho khung hình kế tiếp và đẩy phần còn lại sang task sau (ví dụ `setTimeout` lồng trong `requestAnimationFrame`). Việc chia nhỏ để tránh long task chặn main thread. [web.dev Optimize INP](https://web.dev/articles/optimize-inp)
- **[Mục tiêu thiết kế]**
  - Phản hồi bấm và bong bóng tin nhắn lạc quan phải vẽ ở khung hình kế tiếp, mục tiêu dưới 0,1 s theo NN/g.
  - Animation không được làm chậm việc gửi request.
  - Parse markdown khi stream nên gộp theo frame.
  - Chunk WebGL hoặc Rive (nếu có) chỉ `import()` động sau lần paint đầu tiên và tắt khi `document.hidden`.
  - Đo INP thật trên máy văn phòng đích trước khi kết luận; tài liệu này không có số đo nào cho Meibook.

## 6. Khuyến nghị

1. **Nền tảng:** CSS/SVG + View Transitions sẵn có, không thêm dependency. Đây là lựa chọn duy nhất đáp ứng cùng lúc chạy offline/LAN, bundle nhỏ và kiểm soát reduced motion.
2. **Mẫu UI agent:** học cấu trúc AI Elements (Reasoning, Tool, Sources, Confirmation) và tự dựng bằng CSS thuần. Mọi trạng thái đều gắn với sự kiện SSE thật.
3. **Chỉ thêm khi có nhu cầu cụ thể:** Motion (`LazyMotion`/`useAnimate` mini) cho layout animation phức tạp; GSAP cho timeline nhiều bước.
4. **Tránh** Three.js/R3F, Rive và Spline cho hiệu ứng trang trí. Chỉ xem xét khi có nội dung 3D/mascot là tính năng lõi, có designer và đã đo bundle/INP thực tế.
5. **Kiểm chứng trước khi phát hành:** đo bundle (`npm run build`), INP và hành vi `reduce`/Firefox (thiếu view transition types) ngay trên stack Dev.

## 7. Bổ sung nghiên cứu 2026 & triển khai thực tế trên Meibook (2026-12-02)

### 7.1 Nghiên cứu mới đã đối chiếu

- **[Bằng chứng — Procedural WebGL2 vs. Engine 3D]** Khảo sát kỹ thuật 3D hero năm 2026 chỉ ra chênh lệch kích thước bundle rất lớn cho cùng một cảnh 3D trung tâm: raw WebGL2 shader thuần chỉ tốn ~0,7–3 KB (không dependency), OGL ~14 KB gzip, trong khi Three.js tối thiểu ~131 KB gzip và React Three Fiber + drei ~262–269 KB gzip ([void 3D scenes benchmark](https://void.parthkapoor.me/docs/motion/3d-scenes), [Alan Basilio — Building the Neural Field](https://www.alanbasilio.com/blog/building-the-neural-field-hero), [Originkit Glowing Sphere](https://www.originkit.dev/components/glowing-sphere), [shadcn WebGL Orb](https://www.shadcn.io/background/orb)). Quy tắc cốt lõi để đạt 60fps và không ảnh hưởng LCP:
  1. Vẽ bằng **một fullscreen triangle duy nhất** (`3` đỉnh, `1` draw call) với mặt cầu giải tích $z = \sqrt{1 - r^2}$, nhiễu dòng chảy fBm 3D uốn miền (domain-warped fBm) và vành con quay hồi chuyển 3D có che khuất độ sâu thật.
  2. Khởi tạo ngữ cảnh WebGL2 **sau khung hình đầu tiên** (`requestAnimationFrame`), giới hạn `DPR ≤ 1.5`, dùng giảm chấn độc lập tần số quét `1 - Math.exp(-lambda * dt)` (clamp `dt ≤ 0.05s` khi quay lại tab).
  3. Gọi `cancelAnimationFrame` khi tab ẩn (`visibilitychange`), khi ra khỏi khung nhìn (`IntersectionObserver`), hoặc khi người dùng bật `prefers-reduced-motion` / tắt nút chuyển động; giải phóng ngữ cảnh bằng `WEBGL_lose_context.loseContext()` khi unmount để không rò rỉ giới hạn ~16 WebGL context của trình duyệt.
- **[Bằng chứng — Micro-waits & Agentic Event Telemetry]** Nghiên cứu HCI *Too Long to Watch, Too Short to Leave: Designing for Agent Micro-Waits* ([Pu et al., arXiv:2610.27170](https://doi.org/10.48550/arxiv.2610.27170)) cùng các mẫu giao diện AG-UI / AgentSurface ([AgentSurface](https://agentsurface.dev/docs/agentic-ui), [Kanopy Labs Agentic UI Patterns](https://kanopylabs.com/blog/agentic-ui-patterns-designing-ai-agent-interfaces)) cho thấy:
  - Không bao giờ để người dùng nhìn màn hình đứng yên quá 3 giây hoặc chỉ thấy một chữ "thinking" chung chung ("mystery work").
  - Không dùng LLM đoán thời gian chờ vì sai lệch lớn; thay vào đó dùng **đồng hồ thời gian thực đo được** kết hợp **dấu vết các bước sự kiện thật đã hoàn thành** (completed step trail) để người dùng thấy tiến triển tích lũy của pipeline thay vì chữ trạng thái cũ bị ghi đè biến mất.

### 7.2 Áp dụng vào Meibook (không thêm dependency npm, 100% offline/LAN)

1. **Kịch bản 2 hồi cho 8 giây đầu tiên:**
   - **Hồi 1 (`0 – 2,6s` + `0,6s` bay bàn giao — `IntroSplash.jsx` + `NeuralCore.jsx`):** Khung CSS tĩnh vẽ ngay ở `0 ms`; sau first paint, lõi cầu thần kinh 3D WebGL2 (`neural-core.js`) cùng hai vành quỹ đạo 3D và hiệu ứng nghiêng parallax theo chuột (`introStageTilt`, giới hạn `±8°`) thức dậy phía sau robot. Mọi phím/click/cuộn đều cho phép bỏ qua tức thì; khi kết thúc, robot bay khớp tọa độ (`handoffTransform`) vào bệ đón.
   - **Hồi 2 (`2,6 – 8,0s+` — `AgentPresence.jsx`):** Robot đáp xuống bệ quỹ đạo 3D sống (`neural-core-dock`) ngay trên màn hình chào, tiếp tục thở nhẹ, nhìn theo con trỏ, phản ứng khi gõ câu hỏi (`composing`) hoặc di chuột qua thẻ tác vụ 3D.
2. **Cảm giác "model sống mỗi giây" dựa trên sự kiện thật (`live-telemetry.js`):**
   - **Header `LivePresencePill` + dải năng lượng `.workspace-header::after`:** phản ánh tức thì trạng thái thật (`Đang kết nối` → `Trực tuyến` có nhịp thở → `Đang lắng nghe` khi gõ → `Đang xử lý` kèm bộ đếm giây thật → `Đang trả lời` khi nhận luồng token). Tự thu gọn trên màn hình hẹp (`≤ 780px`) để không tràn ngang ở điện thoại `320px`.
   - **Dấu vết các bước SSE thật (`.waiting-steps` trong `MessageList.jsx`):** giữ lại các trạng thái SSE thật đã đi qua với dấu kiểm `✓` phía trên bước đang chạy, tuyệt đối không bịa bước giả khi backend chưa gửi `status`.
   - **Huy hiệu thời gian xử lý thực đo (`.message-duration`) & nhịp gõ `.composer`:** đo thời gian thực từ lúc gửi đến khi luồng kết thúc (`3.9s` / `3.9秒`), trì hoãn gợi ý tiếp theo cho đến khi stream xong để không giật bố cục giữa chừng.
3. **Số đo kiểm chứng trên nhánh `dev` (2026-12-02):**
   - Bundle sản xuất chỉ tăng **~6,3 KB gzip JS** (`151,14 KB` → `157,42 KB`) và **~1,66 KB gzip CSS** (`23,58 KB` → `25,24 KB`), 0 dependency mới.
   - `195/195` bài test đơn vị Node pass; `897/897` phép kiểm tra Playwright Chromium headless qua 3 vòng liên tiếp (6 cỡ màn hình kể cả `320×568` và `844×390`, 2 giao diện sáng/tối, 2 ngôn ngữ Việt/Nhật, chuyển nhanh qua mọi chế độ, `prefers-reduced-motion` và nút tắt chuyển động) đạt tuyệt đối với 0 lỗi console/page và 0 tràn ngang.

## Giới hạn của nghiên cứu

- Không lấy được trực tiếp trang W3C Understanding (lỗi 403). Văn bản WCAG được lấy từ mã nguồn chính thức trên GitHub của W3C.
- Kích thước Three.js, R3F và Spline là số đo công bố của bên thứ ba ([Thứ cấp]); kích thước WebGL2 shader thuần của Meibook được đo trực tiếp bằng `vite build`.
- Chưa đo INP trên phần cứng máy trạm văn phòng yếu của người dùng cuối; cần đo thực địa trên server mới sau cutover.