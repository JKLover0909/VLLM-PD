# Runbook: chuyển Meibook (VLLM-PD) sang server Ubuntu mới

> **Dành cho Claude chạy trên server mới.** Người dùng sẽ đưa file này cho bạn cùng
> yêu cầu "triển khai Meibook lên server này". Tài liệu viết từ máy cũ, ngày 2026-12-01,
> dựa trên số liệu đo trực tiếp tại máy cũ. Mọi điều **chưa xác minh** được đánh dấu
> `[CẦN XÁC MINH]`: hãy đo thật trên server mới, đừng giả định.

---

## 0. Quy tắc làm việc (đọc trước)

1. **Không in, không ghi log, không dán vào chat** nội dung `.env.docker`, API key, mật khẩu,
   token OAuth, file `data/*credentials*`, `data/*token*`. Khi cần kiểm tra biến, chỉ in
   **tên biến** hoặc `set/unset`. Che luôn cả biến có `PASS`, `PASSWORD`, `TOKEN`, `KEY`, `SECRET`.
2. **Không** gửi email, tạo Calendar event, reindex toàn bộ, xóa collection/volume
   (`down -v`, `docker system prune`, `rm -rf` dữ liệu), `git push`, hay sửa code khi chưa
   được người dùng đồng ý. Đây là việc *triển khai*, không phải việc *phát triển*.
3. Hỏi người dùng ở mỗi **cổng quyết định** đánh dấu 🚦 bên dưới.
4. Repo có `AGENTS.md`/`CLAUDE.md` mô tả topology **máy cũ** (Dev + Production cùng một máy).
   **Server mới chỉ chạy một stack Production** (`docker-compose.web.yml`). Các hook trong
   `.claude/hooks/` sẽ hỏi quyền cho thao tác nhắm Production: đó là bình thường, hãy xin
   người dùng duyệt chứ đừng né bằng cách đổi lệnh. Hook có đường dẫn cứng
   `/home/jkl/Code/VLLM-PD` và conda env `meibook-dev`; nếu clone ở đường dẫn khác,
   hook có thể phân loại sai. Kiểm tra, báo người dùng, không tự sửa hook.
5. Ghi lại từng bước đã làm và kết quả đo vào một file ghi chú tạm (không chứa secret).
6. Máy cũ **không được tắt, không được sửa** cho tới khi server mới qua hết mục 9.

## 1. Bối cảnh và giả định

| Mục | Nội dung |
|---|---|
| Hệ thống | Meibook: chatbot nội bộ song ngữ Việt–Nhật (FastAPI + React, Qdrant, LiteLLM, SQLite) |
| Máy cũ | Ubuntu, 1 GPU RTX 5070 Ti 16 GB, 20 core, 30 GB RAM, chạy cả Dev lẫn Production |
| Server mới | Ubuntu; **chính là máy đang chạy API model vLLM `nemotron-3.5-super-vl`** (LAN, cổng 8080, đường dẫn `/v1`) |
| Mục tiêu | Chạy toàn bộ Production stack trên server mới; LLM là dịch vụ **cùng máy** thay vì qua LAN |
| Chỉ máy khác | Các agent MSM/5M1E/Abnormal (máy agent riêng), MES live API, CCTVAI, QA agent: **vẫn ở ngoài**, server mới chỉ cần kết nối tới |

`[CẦN XÁC MINH]` Phiên bản Ubuntu, GPU/VRAM/RAM/đĩa của server mới, vLLM đang chạy bằng
cách nào (Docker, systemd, tmux), nó bind vào địa chỉ nào. Làm ở Pha 1.

Hệ thống gồm 4 container (đo tại máy cũ):

| Service | Image | Vai trò | Cổng host |
|---|---|---|---|
| `app` | build từ `Dockerfile` (≈12 GB) | FastAPI + React + RAG + BGE-M3 + Docling (dùng GPU: `gpus: all`) | `8001` (LAN, 0.0.0.0) |
| `qdrant` | `qdrant/qdrant:latest` (máy cũ đang chạy **1.18.2**) | vector DB | `127.0.0.1:6333` |
| `litellm` | build từ `Dockerfile.litellm` (≈0,9 GB) | cổng LLM, 4 alias, 2 key chia tải, fallback Azure | `127.0.0.1:${LITELLM_PROXY_PORT:-4000}` |
| `ollama-proxy` | `alpine/socat` | cầu tới Ollama host; **không còn cần** vì LLM đã chuyển sang vLLM | host network |

## 2. Cái gì nằm ở đâu (quan trọng nhất)

Clone repo **không** đủ để chạy. Các thứ sau bị `.gitignore` bỏ qua nên phải mang riêng:

| Thành phần | Kích thước (máy cũ) | Cách có được trên server mới | Nếu thiếu |
|---|---:|---|---|
| Code, `config/`, `database/schema/`, Dockerfile, Compose | nhỏ | `git clone` | – |
| `.env.docker` (key, URL, mật khẩu) | nhỏ | **sao chép an toàn từ máy cũ**, rồi chỉnh (Pha 5). Mẫu: `.env.docker.example` | LiteLLM/app không chạy |
| `data/` (SQLite nhân sự, MES, token Gmail/Calendar) | 2,4 MB | sao chép từ máy cũ | mất nhân sự/MES; **bind-mount file token sẽ tạo thư mục rỗng** |
| `documents/MKAC`, `MKAC-md`, `Research` | 371 MB (19+19+159 file) | sao chép | mất tài liệu gốc, preview và reindex |
| `qdrant_storage/` (3 collection) | 86 MB | **snapshot Qdrant** (Pha 0), không copy nóng | mất toàn bộ RAG |
| `mkac_processed/`, `docjp_processed/` (ảnh preview) | 96 MB + 126 MB | sao chép | nguồn trích dẫn không hiện ảnh |
| `uploads/` | 109 MB | sao chép (đi cùng collection `docmind_documents`) | preview tài liệu upload/demo Research hỏng |
| `frontend/dist` | 0,5 MB | **build trên host** (Pha 4): Compose mount `./frontend/dist` đè lên bản trong image | **giao diện trắng** |
| `src/agent/node_modules` | 140 MB | `npm ci --omit=dev` trên host (Pha 4): mount `./src` đè bản trong image | Calendar MCP lỗi |
| Cache model (volume `hf_cache` 5,1 GB, `easyocr_cache` 99 MB) | ≈5,2 GB | tự tải lần đầu (cần internet tới Hugging Face) hoặc chép volume | khởi động chậm/lỗi nếu không có mạng |

Sự thật đã kiểm tra tại máy cũ (2026-12-01), ảnh hưởng trực tiếp:

- Trên nhánh `main`, `docjp_processed/` **không còn file nào được Git track** (592 ảnh PNG bị `.gitignore`).
  Bản clone mới sẽ **không có ảnh preview**: phải chép từ máy cũ.
- `documents/` chỉ có 3 file tracked (`cho.png`, `meo.png`, `test1.pdf`); tài liệu thật không có trong Git.
- Payload Qdrant lưu `image_path` dạng `/app/mkac_processed/...`, `/app/docjp_processed/...` (đường dẫn trong
  container), nên **không phụ thuộc đường dẫn host**. Chỉ cần mount đúng thư mục.
- `database/raw_mkac/` (dump MES thô) cũng bị ignore. Chỉ cần nếu muốn **dựng lại** `mes.sqlite`
  bằng `scripts/import_mes_database.py`; chép thẳng `data/mes.sqlite` là đủ.
- Số liệu "đúng" để đối chiếu (máy cũ, 2026-12-01): `mkac_knowledge` 192 điểm, `docjp_knowledge` 938,
  `docmind_documents` 104; nhân sự 154; MES 1.325 lot. **Đo lại ngay trước cutover**, đừng tin số này.

## 3. Quyết định kiến trúc cần chốt 🚦

Trình bày lựa chọn và khuyến nghị cho người dùng trước khi bắt đầu Pha 5.

### 3.1 Địa chỉ LLM mà container dùng (`REMOTE_LLM_API_BASE`)

| Lựa chọn | Khi nào dùng | Ghi chú |
|---|---|---|
| **A. Giữ nguyên** `http://<IP LAN của chính server>:8080/v1` | IP LAN của server mới đúng bằng host đang có trong `REMOTE_LLM_API_BASE` của máy cũ `[CẦN XÁC MINH bằng ip addr]` | **Đổi ít nhất.** Container gọi ra IP LAN của host rồi quay lại. Cần firewall (ufw) cho phép bridge Docker → host cổng 8080. Phải test (Pha 3). |
| B. `http://host.docker.internal:8080/v1` | vLLM bind `0.0.0.0` hoặc IP docker0 | Compose đã có `extra_hosts: host.docker.internal:host-gateway` cho `litellm`. Không chạy được nếu vLLM chỉ bind `127.0.0.1`. |
| C. Đưa vLLM vào cùng Compose network | muốn gọn nhất, về sau | Cần đổi code/Compose → ngoài phạm vi, chỉ đề xuất. |

Khuyến nghị: **A** lúc cutover (không đổi thứ khác cùng lúc), tính tới B/C sau.

### 3.2 Chia GPU giữa vLLM và Meibook

- vLLM thường **chiếm sẵn phần lớn VRAM** (`--gpu-memory-utilization`). BGE-M3 + Docling của Meibook
  đo được ≈2,7 GiB trên máy cũ (hai tiến trình Python), chạy `cuda`.
- Đo VRAM trống khi vLLM đang chạy (`nvidia-smi`). Nếu trống **dưới ≈4 GiB** (ước lượng, không phải số
  chính thức): đặt trong `.env.docker`: `EMBEDDING_DEVICE=cpu`, `DOCLING_DEVICE=cpu`,
  `MKAC_INDEX_EMBEDDING_DEVICE=cpu`, `RESEARCH_INDEX_EMBEDDING_DEVICE=cpu`. Truy vấn vẫn chạy được
  (embed 1 câu hỏi trên CPU là nhanh); chỉ index/OCR tài liệu mới chậm.
- **Không** để OOM làm chết vLLM đang phục vụ người khác. Nếu phải giảm bộ nhớ vLLM, đó là quyết định
  của người dùng, đừng tự đổi.
- Máy cũ đang dùng `EMBEDDING_DEVICE=cuda` (đọc từ container Production). Compose có `gpus: all`, nên
  Docker cần `nvidia-container-toolkit` (Pha 2) ngay cả khi embedding chạy CPU.

### 3.3 `ollama-proxy`

LiteLLM `depends_on: ollama-proxy` và có test `tests/test_compose_ollama_routing.py` bảo vệ nó. Trên server
mới socat chỉ listen ở `172.17.0.1:11435`, vô hại dù không có Ollama. **Giữ nguyên, đừng xóa** trong lần
chuyển này; việc bỏ nó (kèm sửa test) để sau.

### 3.4 Các việc khác cần người dùng chốt

- Server mới có **IP/hostname khác** máy cũ? Người dùng đang vào `http://<IP máy cũ>:8001`. Cần: đổi
  DNS/bookmark, hoặc chuyển IP, hoặc để cả hai chạy một thời gian.
- Múi giờ máy cũ là `Asia/Ho_Chi_Minh`: đặt giống nhau (MES, Calendar dùng mốc giờ).
- Server mới có ra **internet** không? Build cần (apt, pip, npm, Docker Hub, Hugging Face). Lúc chạy,
  internet chỉ dùng cho: tải model lần đầu, Azure fallback, web search DuckDuckGo
  (`MKAC_WEB_SEARCH_ENABLED=true`), Gmail/Calendar API. Tắt cái nào là quyết định của người dùng.
- Dev stack có chuyển không? **Mặc định không**: Dev ở lại máy cũ.

## 4. Các phụ thuộc ra ngoài server mới (phải với tới được)

Đối chiếu bằng **tên biến** (đừng in giá trị) trong `.env.docker`, rồi kiểm tra kết nối từ server mới:

| Biến | Dịch vụ | Nếu không với tới |
|---|---|---|
| `REMOTE_LLM_API_BASE` (+ `REMOTE_LLM_API_KEY[_2]`) | LLM vLLM | LiteLLM chuyển sang Azure fallback (kiểm tra có bị dùng ngoài ý muốn không) |
| `MSM_AGENT_BASE/USER/PASS`, `FIVEM1E_AGENT_BASE/USER/PASS`, `ABNORMAL_AGENT_BASE/USER/PASS` | agent LangGraph ở máy khác (cổng 8700, 8703, …) | chế độ MSM/5M1E/Abnormal báo "Không kết nối được agent" (đang xảy ra ở máy cũ vì máy agent tắt) |
| `MES_API_URL`, `MES_API_TOKEN` | MES live API | câu hỏi MES live lỗi; snapshot `mes.sqlite` vẫn dùng được |
| `CCTVAI_*`, `QA_AGENT_*` | CCTVAI PostgreSQL / host metrics / QA agent | mặc định `false`, bỏ qua nếu tắt |
| `AZURE_OPENAI_*` | fallback LLM | không có fallback |

Lưu ý: `.env.docker.example` **thiếu** `MSM_AGENT_USER/PASS` và `ABNORMAL_AGENT_USER/PASS`, trong khi code
(`src/api/msm_agent.py`, `abnormal_agent.py`) yêu cầu. Lấy từ `.env.docker` của máy cũ. Mẫu cũng đang chứa một
địa chỉ LAN thật cho `FIVEM1E_AGENT_BASE`; báo người dùng, đừng tự sửa.

## 5. Các Pha thực hiện

### Pha 0: Xuất dữ liệu từ MÁY CŨ (người dùng, hoặc Claude ở máy cũ khi được duyệt) 🚦

Việc này chạm Production ở máy cũ (tạo snapshot Qdrant ghi vào storage). Cần người dùng duyệt.
Qdrant ở máy cũ chỉ lắng nghe `127.0.0.1:6333`, nên phải chạy tại máy cũ.

```bash
cd /home/jkl/Code/VLLM-PD
mkdir -p /tmp/meibook-export && cd /tmp/meibook-export

# 1) Snapshot nhất quán từng collection (KHÔNG copy nóng qdrant_storage)
for c in mkac_knowledge docjp_knowledge docmind_documents; do
  name=$(curl -fsS -X POST "http://127.0.0.1:6333/collections/$c/snapshots" | sed -E 's/.*"name":"([^"]+)".*/\1/')
  curl -fsS -o "$c.snapshot" "http://127.0.0.1:6333/collections/$c/snapshots/$name"
  echo "$c -> $name"
done

# 2) Đếm điểm để đối chiếu sau
for c in mkac_knowledge docjp_knowledge docmind_documents; do
  printf "%s " $c; curl -fsS "http://127.0.0.1:6333/collections/$c" | grep -o '"points_count":[0-9]*'
done | tee counts.txt

# 3) Gói dữ liệu runtime (chỉ file cần thiết, bỏ *.bak*)
cd /home/jkl/Code/VLLM-PD
tar --exclude='*.bak*' -czf /tmp/meibook-export/runtime.tgz \
  data/employee_directory.sqlite data/mes.sqlite \
  data/gmail_credentials.json data/gmail_token.json data/calendar_token.json \
  documents/MKAC documents/MKAC-md documents/Research \
  mkac_processed docjp_processed uploads
cd /tmp/meibook-export && sha256sum *.snapshot runtime.tgz > SHA256SUMS
```

Ghi chú:
- `data/client_secret_*.json` chỉ cần để chạy lại OAuth tương tác; bỏ qua trừ khi người dùng muốn.
- Tên snapshot do Qdrant tạo; lệnh trên lấy tên từ phản hồi. Nếu `sed` không khớp, đọc phản hồi bằng tay.
- Chuyển `/tmp/meibook-export` sang server mới bằng `rsync -av --progress` qua SSH hoặc ổ USB. Đây là dữ liệu
  nhạy cảm (nhân sự, token): dùng kênh mã hóa, `chmod 600`/`700` ở đích, xóa bản tạm ở máy trung gian sau khi xong.
- Chép `.env.docker` riêng bằng kênh an toàn. **Đừng** đưa nó vào cùng gói tar nếu gói đi qua chỗ chia sẻ.
- Phương án thay snapshot: dừng `meibook-qdrant` vài phút (downtime Production), chép `qdrant_storage/`, bật lại.
  Phương án này cần người dùng đồng ý riêng.

### Pha 1: Khảo sát server mới (chỉ đọc)

```bash
lsb_release -ds; uname -r; nproc; free -g | sed -n 2p; df -h / /var/lib/docker 2>/dev/null
timedatectl show -p Timezone --value
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
docker --version 2>&1; docker compose version 2>&1
ss -ltnp | grep -E ':(8080|8001|6333|4000|4002)\b'    # cổng nào đang bị chiếm, vLLM bind ở đâu
```

Ghi lại: VRAM trống khi vLLM đang chạy, vLLM bind `127.0.0.1`/`0.0.0.0`/IP nào, dung lượng đĩa.
Ước lượng cần ≥ **40 GB trống** cho image (≈13 GB), cache model (≈5 GB), dữ liệu và bộ đệm build.
Xác định **vLLM chạy bằng gì** (`docker ps`, `systemctl status`, `ps aux | grep vllm`): đây là hệ thống đang phục vụ
người khác, **không dừng, không restart, không đổi cấu hình** khi chưa hỏi.

Cổng nào đã bị chiếm → báo người dùng trước khi chọn `MACHINE2_API_PORT`/`LITELLM_PROXY_PORT`.

### Pha 2: Cài nền tảng (nếu thiếu) 🚦

Cài từ nguồn chính thức; hỏi người dùng nếu thay đổi gì ảnh hưởng dịch vụ đang chạy (đặc biệt cấu hình Docker
daemon, vì vLLM có thể đang chạy trong Docker).

1. Docker Engine + Compose plugin (kho apt chính thức của Docker). `sudo systemctl enable --now docker`.
2. `nvidia-container-toolkit`, rồi `sudo nvidia-ctk runtime configure --runtime=docker`.
   **Cảnh báo:** bước này sửa `/etc/docker/daemon.json` và cần restart Docker, mà **restart Docker có thể làm
   container vLLM dừng**. Nếu vLLM chạy trong Docker và toolkit đã có sẵn, **bỏ qua bước này**. Nếu chưa có,
   xin người dùng chọn thời điểm.
3. Kiểm tra: `docker run --rm --gpus all ubuntu:24.04 nvidia-smi` (tải image nhỏ, không đụng vLLM).
4. Đặt múi giờ: `sudo timedatectl set-timezone Asia/Ho_Chi_Minh` (nếu người dùng đồng ý).
5. Người dùng chạy vận hành thuộc nhóm `docker` (hoặc dùng `sudo`).

### Pha 3: Kiểm tra đường tới LLM trước khi dựng gì cả (không cần key)

Từ **trong mạng bridge Docker** (đúng vị trí container LiteLLM sẽ đứng):

```bash
docker run --rm curlimages/curl -sS -m 5 -o /dev/null -w '%{http_code}\n' http://<REMOTE_LLM_API_BASE>/models
```

Kết quả `401` là **tốt** (server sống, thiếu key). `000`/timeout nghĩa là sai địa chỉ hoặc firewall chặn bridge→host
(thường là ufw). Nếu lựa chọn A (mục 3.1) bị chặn, báo người dùng và đề xuất rule ufw hẹp cho subnet bridge →
cổng 8080 (không mở ra ngoài LAN).

### Pha 4: Lấy code, dựng frontend và dependency host

```bash
mkdir -p ~/Code && cd ~/Code
git clone git@github.com:JKLover0909/VLLM-PD.git && cd VLLM-PD
git checkout main && git log -1 --format='%h %s'     # kỳ vọng >= 966d3d2
```

Tạo sẵn thư mục bind-mount **trước** `docker compose up` (nếu thiếu, Docker tạo thư mục rỗng thuộc root):

```bash
mkdir -p data logs uploads qdrant_storage mkac_processed docjp_processed \
         documents/MKAC documents/MKAC-md documents/Research
```

Build frontend trên host bằng container Node (không cần cài Node trên host, và file thuộc user hiện tại):

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/frontend":/app -w /app node:20-bookworm-slim npm ci
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/frontend":/app -w /app node:20-bookworm-slim npm run build
test -f frontend/dist/index.html && echo dist-ok

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/src/agent":/app -w /app node:20-bookworm-slim npm ci --omit=dev
test -d src/agent/node_modules && echo agent-deps-ok
```

(Cố ý tách từng lệnh, không dùng `sh -c`/`bash -c`.)

### Pha 5: Đặt dữ liệu và cấu hình 🚦

1. Giải nén `runtime.tgz` vào gốc repo; kiểm tra `sha256sum -c SHA256SUMS` trước.
2. Quyền: `chmod 600 data/*token* data/*credentials* .env.docker`; `ls -l` để kiểm tra, **không `cat`**.
3. Bảo đảm đủ `data/gmail_credentials.json` và `data/calendar_token.json`: Compose bind-mount hai file này vào
   container; thiếu file thì Docker tạo **thư mục** cùng tên và làm hỏng Calendar. Nếu người dùng không muốn
   Gmail/Calendar trên server mới, hỏi họ cách xử lý, đừng tự tạo file giả.
4. Đặt `.env.docker` (chép từ máy cũ). So sánh với `.env.docker.example` **chỉ theo tên biến**:
   `diff <(grep -o '^[A-Z0-9_]*=' .env.docker | sort -u) <(grep -o '^[A-Z0-9_]*=' .env.docker.example | sort -u)`
5. Chỉnh theo quyết định ở mục 3 (dùng trình soạn thảo, không in file):

| Biến | Việc cần làm |
|---|---|
| `REMOTE_LLM_API_BASE` | theo lựa chọn 3.1 |
| `REMOTE_LLM_MODEL`, `REMOTE_LLM_API_KEY`, `REMOTE_LLM_API_KEY_2` | giữ nguyên |
| `EMBEDDING_DEVICE`, `DOCLING_DEVICE`, `*_INDEX_EMBEDDING_DEVICE` | theo mục 3.2 |
| `MACHINE2_API_PORT`, `LITELLM_PROXY_PORT` | đổi nếu cổng bị chiếm; `QDRANT_PORT` luôn bind loopback |
| `MSM_AGENT_*`, `FIVEM1E_AGENT_*`, `ABNORMAL_AGENT_*`, `MES_API_*` | giữ nếu server mới với tới được (Pha 6) |
| `GMAIL_SEND_ENABLED` | giữ nguyên giá trị cũ; **không gửi thử email** |

6. Kiểm tra cú pháp Compose (không in cấu hình đã resolve, vì chứa secret):
   `MEIBOOK_ENV_FILE=.env.docker docker compose -f docker-compose.web.yml config -q`

### Pha 6: Kiểm tra kết nối tới các máy ngoài (chỉ lấy mã HTTP)

Từ server mới, với từng địa chỉ trong `.env.docker`, chạy `curl -sS -m 5 -o /dev/null -w '%{http_code}\n' <url>`.
Ghi lại cái nào không với tới. Máy agent MSM/5M1E đã **không với tới** từ máy cũ tại thời điểm 2026-11-29/12-01;
nếu server mới cũng vậy, đó **không** phải lỗi của lần chuyển này. Báo cáo rõ.

### Pha 7: Dựng stack và khôi phục Qdrant 🚦

Thứ tự: Qdrant trước, khôi phục dữ liệu, rồi mới bật phần còn lại.

```bash
export MEIBOOK_ENV_FILE=.env.docker
docker compose -f docker-compose.web.yml build           # lâu (torch, docling), cần internet
docker compose -f docker-compose.web.yml up -d qdrant
curl -fsS http://127.0.0.1:6333/ | head -c 200            # ghi lại version; so với 1.18.2 của máy cũ

for c in mkac_knowledge docjp_knowledge docmind_documents; do
  curl -fsS -X POST "http://127.0.0.1:6333/collections/$c/snapshots/upload?priority=snapshot" \
       -F "snapshot=@/path/to/$c.snapshot"
done
curl -fsS http://127.0.0.1:6333/collections
```

- Compose dùng `qdrant/qdrant:latest`; nếu server mới kéo bản **cũ hơn** 1.18.2 thì có thể không khôi phục được
  snapshot của bản mới hơn. Kiểm tra version. Nếu cần, báo người dùng để ghim tag (đây là thay đổi Compose).
- `[CẦN XÁC MINH]` việc tải snapshot lên tự tạo collection chưa tồn tại: dùng `GET /collections` để chắc chắn.
- So `points_count` từng collection với `counts.txt`. Sai lệch → **dừng và báo**, không "sửa" bằng reindex.

Sau đó: `docker compose -f docker-compose.web.yml up -d` (hoặc `scripts/docker-deploy.sh`, script này
`up -d --build`, đợi `/health` và in URL LAN). Lần đầu app sẽ tải BGE-M3 (~vài GB) vào volume `hf_cache`:
theo dõi `docker logs meibook-web --tail 50` (không dán log nhạy cảm).

### Pha 8: Kiểm chứng (bắt buộc, trước cutover)

Dùng danh tính khách `000000` và câu hỏi tổng hợp, **không** dùng dữ liệu thật trong báo cáo.

- [ ] `docker compose -f docker-compose.web.yml ps`: 4 container `Up`; `app` là `healthy`.
- [ ] `curl -fsS http://localhost:8001/health`: `status: healthy`; `mkac_chunks`, số nhân sự, số lot MES khớp máy cũ.
- [ ] `curl -fsS http://127.0.0.1:${LITELLM_PROXY_PORT:-4000}/health/liveliness` → 200.
- [ ] Qdrant: 3 collection, số điểm khớp `counts.txt`.
- [ ] Mở `http://<server mới>:8001` từ một máy khác trong LAN: giao diện hiện, không trắng.
- [ ] Hỏi một câu **HR/MKAC** (tiếng Việt) và một câu **tiếng Nhật**: có trích dẫn; bấm nguồn thấy **ảnh preview**.
- [ ] Hỏi một câu **MES** deterministic (ví dụ thống kê lot): có số liệu, không báo lỗi DB.
- [ ] Một câu Research trên topic DocJP: có nguồn.
- [ ] **LLM đang dùng model vLLM chứ không phải Azure:** xem log LiteLLM (`docker logs meibook-litellm --tail 30`) tìm
      dòng gọi tới đúng host vLLM, không có dòng fallback Azure. Nếu có fallback, tìm nguyên nhân.
- [ ] Câu trả lời **không chứa** chuỗi suy nghĩ (thinking); nếu có, kiểm tra `reasoning_effort: none` còn trong `litellm_config.yaml`.
- [ ] Thông số phần cứng: câu hỏi về phần cứng được trả lời deterministic hoặc từ chối đúng (không gọi LLM).
- [ ] Chế độ MSM/5M1E/Abnormal: ghi nhận trạng thái thật (hoạt động hoặc "không kết nối agent"), kèm lý do.
- [ ] Không có email/Calendar nào bị gửi/tạo.
- [ ] `docker stats --no-stream` và `nvidia-smi`: bộ nhớ và VRAM ổn định; vLLM vẫn phục vụ bình thường.
- [ ] Khởi động lại máy (hoặc `systemctl restart docker` nếu người dùng đồng ý và vLLM không bị ảnh hưởng): các container tự lên (`restart: unless-stopped`).

### Pha 9: Cutover và quay lui 🚦

1. Đo lại số liệu ở máy cũ; nếu dữ liệu đã đổi kể từ Pha 0 (tài liệu mới, MES import mới), lặp Pha 0/7 cho phần đổi.
2. Báo người dùng địa chỉ mới; họ quyết định đổi DNS/IP/bookmark. Chạy song song vài ngày nếu được.
3. **Quay lui:** máy cũ giữ nguyên Production; chỉ cần trỏ người dùng về địa chỉ cũ. Không xóa gì ở máy cũ.
4. Chỉ khi người dùng xác nhận ổn định (đề xuất ≥ 7 ngày) mới bàn việc tắt Production cũ. Không tự làm.

## 6. Khuyến nghị tăng cường (không bắt buộc cho cutover; cần người dùng duyệt)

- Firewall (ufw): cổng `8001` chỉ cho subnet LAN. Lưu ý cổng do Docker publish có thể **bỏ qua ufw**; muốn chặn thật
  phải dùng chuỗi `DOCKER-USER`.
- Qdrant và LiteLLM đã bind `127.0.0.1`: giữ nguyên.
- Sau khi LLM ở cùng máy, có thể thu hẹp vLLM chỉ lắng nghe docker0/loopback **nếu** đã xác minh không còn máy
  nào khác dùng nó (`ss`, log truy cập). Việc này tác động người dùng khác của vLLM: phải hỏi.
- Hai API key đã từng xuất hiện trong chat: nên **xin cấp lại** và cập nhật `.env.docker`.
- Mật khẩu tài khoản agent (đặc biệt tài khoản quản trị của proxy MSM) đang rất yếu: đổi ở phía agent.
- `web.yml` mở `0.0.0.0:8001` bằng HTTP không TLS, cổng truy cập chỉ là mã nhân viên (không phải xác thực mạnh), CORS `*`.
  Đây là hiện trạng đã được chấp nhận cho môi trường nội bộ; không phải việc của lần chuyển này.
- Sao lưu định kỳ: `data/` + snapshot Qdrant ra nơi khác máy này.

## 7. Bẫy thường gặp

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| Giao diện trắng/404 | `frontend/dist` thiếu hoặc là thư mục rỗng của root | Pha 4; nếu Docker đã tạo thư mục root, dừng, xin người dùng rồi sửa quyền có chủ đích |
| Preview ảnh "not found" | thiếu `mkac_processed`/`docjp_processed`/`uploads` | chép lại từ máy cũ |
| Calendar lỗi / `gmail_credentials.json` là thư mục | file bind-mount không tồn tại lúc `up` | Pha 5 mục 3; dừng container, xóa **thư mục rỗng** do Docker tạo (kiểm tra trước), chép file thật |
| `docker compose up` báo lỗi GPU | thiếu `nvidia-container-toolkit` hoặc runtime chưa cấu hình | Pha 2 |
| `app` OOM CUDA hoặc làm vLLM lỗi | VRAM không đủ cho BGE-M3/Docling | mục 3.2, đặt CPU |
| `401` từ LiteLLM | key sai hoặc `REMOTE_LLM_API_KEY[_2]` thiếu | kiểm tra tên biến (không in giá trị) |
| `000`/timeout tới vLLM từ container | ufw chặn bridge→host hoặc vLLM bind loopback | Pha 3 |
| Mọi câu trả lời đến từ Azure | model chính lỗi → fallback | đọc log LiteLLM, sửa nguyên nhân |
| Chế độ MSM/5M1E/Abnormal báo lỗi kết nối | máy agent tắt/không route được | không do chuyển server; báo cáo |
| Hook của repo chặn/hỏi liên tục | đường dẫn cứng `/home/jkl/...`, conda env `meibook-dev` | xin người dùng; đừng sửa hook |
| Test `tests/test_msm_agent.py`... lỗi | thiếu `pytest-asyncio` + test phụ thuộc thứ tự (đã biết, có từ trước) | không liên quan triển khai |

## 7b. Trạng thái triển khai tại máy cũ (chụp ngày 2026-12-01, đo thật)

Dùng để đối chiếu; đo lại trên server mới, đừng coi là bất biến.

**Model LLM**
- Git (`main` và `dev`) đã trỏ mọi alias tới model `nemotron-3.5-super-vl` trên API vLLM LAN
  (`REMOTE_LLM_MODEL` trong `.env.docker`). Tên model **không** nằm trong YAML.
- **Dev (máy cũ):** đã chạy model mới, đã kiểm chứng: 2 alias gọi trực tiếp (không fallback) trả lời
  đúng, 0 reasoning token, MKAC tiếng Việt và tiếng Nhật có trích dẫn, MES trả lời.
- **Production (máy cũ):** **đã chuyển sang `nemotron-3.5-super-vl` ngày 2026-12-01.** Đã kiểm chứng
  sau khi recreate riêng container `meibook-litellm`: liveness cổng 4002 = 200; container có đủ 4 biến
  `REMOTE_LLM_*`; 4 alias (`auto-model`, `local-qwen-chat`, `local-qwen-coder`, `coding-model`) gọi
  trực tiếp với `fallbacks: []` đều 200, 0 reasoning token (≈0,2 đến 0,8 giây); qua app: MKAC tiếng
  Việt và tiếng Nhật có câu trả lời, MES trả lời, `/health` healthy. Frontend và code app đã deploy
  trước đó (commit `c593033`). Ollama và `ollama-proxy` vẫn chạy nhưng không còn là route chính.
  → Khi dựng server mới, đặt đủ 4 biến `REMOTE_LLM_*` ngay từ đầu (Pha 5).
- **Bẫy khi recreate LiteLLM Production:** `docker compose ... up -d` mà **không** có
  `LITELLM_PROXY_PORT=4002` sẽ bind host port `4000`; trên máy cũ cổng `4000` đang bị một tiến trình khác
  chiếm (`0.0.0.0:4000`) nên container **không khởi động** (lỗi "address already in use"). Máy cũ chạy
  với `LITELLM_PROXY_PORT=4002`. Trên server mới hãy ghi cổng này vào `.env.docker` để mọi lệnh
  `compose up` đều đúng, và kiểm tra `ss -ltnp` trước khi chọn cổng.

**Hai vấn đề chất lượng đã quan sát với model này (chưa sửa, đã ghi nhận)**
- **Production, MKAC tiếng Nhật:** câu trả lời mở đầu bằng một câu "lộ suy luận":
  「ユーザーは日本語で質問しているため、日本語で回答します。」 (4/4 lần thử). Dev thì không lặp lại
  câu này nhưng 4/4 lần thử đều trả lời bằng **tiếng Trung phồn thể** ("以下是 MKAC … 關於加班") dù câu
  hỏi tiếng Nhật. Cả hai dùng cùng model, cùng `reasoning_effort: none`, **cùng mã nguồn** (`src/`,
  `frontend/`, `litellm_config.yaml` giống hệt giữa `dev` và `main`, đã kiểm tra bằng `git diff`) và cùng
  các biến môi trường không bí mật liên quan (`TRANSLATION_MODEL`, `MKAC_*_MAX_TOKENS`). Nên khác biệt
  không đến từ code hay các biến đó; có thể do dữ liệu/collection khác nhau giữa hai stack hoặc do tính
  ngẫu nhiên của model. Chưa rõ nguyên nhân: đo lại ở Pha 8 bằng bộ câu hỏi tiếng Nhật, nhiều lần thử.
- **Agent MSM/5M1E/Abnormal** vẫn không kiểm chứng được vì máy agent không với tới.

**Cách tắt thinking (đã thử trên model này)**
- `reasoning_effort: "none"` và `chat_template_kwargs.enable_thinking=false` đều tắt được thinking
  (≈0,2 giây/câu ngắn, 0 reasoning token). `reasoning_effort: "low"` **không** tắt.
- Mặc định model có thinking (≥100 token suy luận cho câu đơn giản). Cấu hình hiện tại dùng
  `reasoning_effort: none` kèm `allowed_openai_params: ["reasoning_effort"]`: giữ nguyên.

**Giới hạn đồng thời của API model (đo từ máy cũ)**
- 8 request song song: đều 200 (≈1,8 giây). 24 request song song: **15 bị HTTP 429**, 9 thành công.
  Giới hạn thật nằm giữa 9 và 23, chưa xác định chính xác.
- Cấu hình hiện tại `max_parallel_requests: 4` mỗi key (2 key) và `global_max_parallel_requests: 8`
  nằm dưới mức này. **Đừng nâng** các số này khi chưa đo lại.
- Khi vLLM chạy cùng máy, giới hạn có thể khác (không còn qua mạng, nhưng vLLM vẫn có hàng đợi riêng).
  Đo lại ở Pha 8 bằng vài chục request song song với prompt giả, không dùng dữ liệu thật.

**Các năng lực đã xác minh trên model**
- Tiếng Việt và tiếng Nhật đúng; dịch Việt↔Nhật; xuất JSON cho SQL planner; tuân thủ luật
  "Không tìm thấy thông tin"; streaming; nhận ảnh; tìm đúng thông tin trong prompt ≈14,5 nghìn token.
- `litellm_config.yaml` đang đặt `max_input_tokens: 8192`: chưa tận dụng ngữ cảnh dài của model.

**Agent MSM/5M1E/Abnormal**
- Các route đã có trong code (đã deploy). Production trả 503 vì chưa cấu hình `*_AGENT_*`.
  Máy agent `.171` không với tới được từ máy cũ (ping và cổng 8700/8703 đều không phản hồi).

**Bảo mật còn tồn đọng**
- Hai API key của model đã xuất hiện trong lịch sử chat: nên xin cấp lại trước khi đưa vào server mới.
- Tài khoản agent dùng mật khẩu rất yếu; đổi ở phía agent.
- Repo là **public** và đã chứa file `database/schema/MES_HOABINH_MSM_MSA_SCHEMA.sql` có mật khẩu Oracle
  viết cứng và hash MD5 tài khoản `admin` (người dùng đã chọn push nguyên văn). Coi hai thứ đó là đã lộ.

## 8. Những điều tài liệu này chưa xác minh

- Cấu hình thật của server mới (OS, GPU, VRAM trống, đĩa, mạng, firewall) và cách vLLM đang chạy.
- Thời gian build image và dung lượng đĩa thực dùng (con số 40 GB là ước lượng).
- Việc tải snapshot Qdrant tạo được collection mới; khả năng tương thích nếu version Qdrant khác 1.18.2.
- Các máy agent (MSM/5M1E/Abnormal) có còn tồn tại và route được từ server mới không.
- Phiên bản Ubuntu có gói `nvidia-container-toolkit`/Docker khớp hay không.

## 9. Báo cáo cuối cho người dùng (bằng tiếng Việt)

Gồm: kết quả khảo sát (Pha 1), quyết định đã chốt (mục 3), danh sách dữ liệu đã chuyển kèm checksum/số điểm,
bảng kết quả kiểm chứng (Pha 8, đạt/không), các phụ thuộc ngoài không với tới được, việc **chưa làm** (cutover,
tắt máy cũ, hardening) và rủi ro còn lại. Nêu rõ mọi bước đã bỏ qua và lý do.
