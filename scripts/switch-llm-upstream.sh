#!/usr/bin/env bash
# Switch the shared primary LLM upstream (REMOTE_LLM_*) for ONE Meibook stack.
#
#   switch-llm-upstream.sh dev  [options]   Dev machine,   docker-compose.dev.yml
#   switch-llm-upstream.sh prod [options]   Production,    docker-compose.web.yml
#   switch-llm-upstream.sh <dev|prod> --rollback
#
# The API key is read from a hidden prompt (or the LLM_API_KEY variable) and is
# written only to the untracked env file (default .env.docker, mode 600). Only
# the LiteLLM container is recreated; app, Qdrant and the Ollama bridge are not.
set -Eeuo pipefail
umask 077

DEFAULT_BASE_URL="http://192.168.10.253:8080/v1"
DEFAULT_MODEL="vtea-1.2"

usage() {
  cat <<'EOF'
Cách dùng:
  switch-llm-upstream.sh <dev|prod> [tùy chọn]
  switch-llm-upstream.sh <dev|prod> --rollback

Tùy chọn:
  --base-url URL          Mặc định http://192.168.10.253:8080/v1 (tự thêm http:// nếu thiếu)
  --model NAME            Mặc định vtea-1.2
  --env-file PATH         Mặc định $MEIBOOK_ENV_FILE hoặc .env.docker trong repo
  --dry-run               Chỉ kiểm tra và in kế hoạch, không ghi gì
  --no-restart            Chỉ sửa env file, không recreate LiteLLM
  --smoke-only            Chỉ gọi thử qua LiteLLM đang chạy (không sửa env, không recreate)
  --skip-endpoint-check   Bỏ qua bước thử API (chỉ dùng khi kiểm thử script)
  --yes, -y               Không hỏi xác nhận
  --rollback              Khôi phục bản sao lưu env mới nhất rồi recreate LiteLLM

Chạy trong thư mục repo trên từng máy, ví dụ:
  cd /home/jkl/Code/meiwork/services/meibook && scripts/switch-llm-upstream.sh dev
  cd /home/mkacai/Code/VLLM-PD && bash /tmp/switch-llm-upstream.sh prod
EOF
}

info() { printf '\033[1;34m[INFO]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[ OK ]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[FAIL]\033[0m %s\n' "$*" >&2; exit 1; }

TMP_FILES=()
KEY=""
cleanup() { rm -f "${TMP_FILES[@]:-}" 2>/dev/null || true; KEY=""; }
trap cleanup EXIT

# ---- arguments -------------------------------------------------------------
TARGET="${1:-}"
[ $# -gt 0 ] && shift
BASE_URL="$DEFAULT_BASE_URL"
MODEL="$DEFAULT_MODEL"
ENV_FILE_ARG=""
DRY_RUN=0; NO_RESTART=0; SMOKE_ONLY=0; SKIP_ENDPOINT=0; ASSUME_YES=0; ROLLBACK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --base-url) BASE_URL="${2:?--base-url cần một giá trị}"; shift 2 ;;
    --model)    MODEL="${2:?--model cần một giá trị}"; shift 2 ;;
    --env-file) ENV_FILE_ARG="${2:?--env-file cần một giá trị}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-restart) NO_RESTART=1; shift ;;
    --smoke-only) SMOKE_ONLY=1; shift ;;
    --skip-endpoint-check) SKIP_ENDPOINT=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    --rollback) ROLLBACK=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage; die "Tham số không hợp lệ: $1" ;;
  esac
done

case "$TARGET" in
  dev)  COMPOSE_FILE="docker-compose.dev.yml"; EXPECT_PROJECT="meibook-dev"; CONTAINER="meibook-litellm-dev" ;;
  prod) COMPOSE_FILE="docker-compose.web.yml"; EXPECT_PROJECT="vllm-pd";     CONTAINER="meibook-litellm" ;;
  *) usage; exit 2 ;;
esac
SERVICE="litellm"

# ---- locate repo root (script dir first, then the current directory) -------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if [ -f "$SCRIPT_DIR/../$COMPOSE_FILE" ]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
elif [ -f "$PWD/$COMPOSE_FILE" ]; then
  ROOT="$PWD"
else
  die "Không thấy $COMPOSE_FILE. Hãy cd vào thư mục repo rồi chạy lại."
fi
cd "$ROOT"

ENV_FILE="${ENV_FILE_ARG:-${MEIBOOK_ENV_FILE:-.env.docker}}"
case "$ENV_FILE" in /*) ;; *) ENV_FILE="$ROOT/$ENV_FILE" ;; esac
export MEIBOOK_ENV_FILE="$ENV_FILE"

for cmd in docker curl awk grep sed; do
  command -v "$cmd" >/dev/null 2>&1 || die "Thiếu lệnh '$cmd'."
done
docker info >/dev/null 2>&1 || die "Không chạy được docker (kiểm tra quyền docker của user hiện tại)."

confirm() {
  [ "$ASSUME_YES" = 1 ] && return 0
  [ -r /dev/tty ] || die "Không có terminal để xác nhận; thêm --yes nếu chắc chắn."
  local answer
  printf '%s [y/N] ' "$1" >/dev/tty
  IFS= read -r answer </dev/tty
  [ "$answer" = y ] || [ "$answer" = Y ] || die "Đã hủy, chưa thay đổi gì."
}

# ---- target preflight ------------------------------------------------------
info "Môi trường: $TARGET | repo: $ROOT | compose: $COMPOSE_FILE | project: $EXPECT_PROJECT"
[ -f "$ENV_FILE" ] || die "Không thấy env file: $ENV_FILE"
[ -w "$ENV_FILE" ] && [ -w "$(dirname "$ENV_FILE")" ] || die "Không có quyền ghi $ENV_FILE (chạy bằng user sở hữu file)."
docker compose -f "$ROOT/$COMPOSE_FILE" config -q || die "Compose file không hợp lệ."

STATE="$(docker inspect -f '{{.State.Status}}' "$CONTAINER" 2>/dev/null)" \
  || die "Không thấy container $CONTAINER. Sai môi trường hoặc stack chưa chạy."
[ "$STATE" = running ] || die "Container $CONTAINER đang ở trạng thái '$STATE', không phải 'running'."
PROJECT="$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$CONTAINER")"
[ "$PROJECT" = "$EXPECT_PROJECT" ] || die "Container $CONTAINER thuộc project '$PROJECT', cần '$EXPECT_PROJECT'. Dừng để tránh nhầm môi trường."
HOST_PORT="$(docker inspect -f '{{with index .NetworkSettings.Ports "4000/tcp"}}{{(index . 0).HostPort}}{{end}}' "$CONTAINER")"
[ -n "$HOST_PORT" ] || die "Không xác định được cổng host của $CONTAINER."
ok "Target đúng: container $CONTAINER, cổng host $HOST_PORT."

wait_liveliness() {
  local i
  for i in $(seq 1 45); do
    if curl -fsS --max-time 3 "http://127.0.0.1:${HOST_PORT}/health/liveliness" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

recreate_litellm() {
  info "Recreate riêng $SERVICE (không đụng app/qdrant/ollama-proxy)..."
  LITELLM_PROXY_PORT="$HOST_PORT" docker compose -f "$ROOT/$COMPOSE_FILE" up -d --no-deps --force-recreate "$SERVICE"
  wait_liveliness || die "LiteLLM không sẵn sàng sau 90 giây. Xem: docker logs $CONTAINER --tail 50 ; khôi phục: $0 $TARGET --rollback"
  ok "LiteLLM sẵn sàng trên cổng $HOST_PORT."
}

run_litellm_smoke() {
  local want_base="$1"
  info "Gọi thử qua LiteLLM (alias auto-model, tắt fallback Azure cho riêng request này)..."
  local hdr body master_key http upstream want_host reply_model reply_text
  hdr="$(mktemp)"; body="$(mktemp)"; TMP_FILES+=("$hdr" "$body")
  master_key="$(awk -F= '/^[ \t]*(export[ \t]+)?LITELLM_MASTER_KEY=/{sub(/^[^=]*=/,""); gsub(/^[ \t"\x27]+|[ \t"\x27\r]+$/,""); v=$0} END{print v}' "$ENV_FILE" 2>/dev/null || true)"
  if [ -n "$master_key" ]; then
    http="$(printf 'header = "Authorization: Bearer %s"\n' "$master_key" \
      | curl -sS -K - --max-time 90 -D "$hdr" -o "$body" -w '%{http_code}' \
        -H 'Content-Type: application/json' \
        -d '{"model":"auto-model","messages":[{"role":"user","content":"Reply with the single word OK."}],"max_tokens":16,"temperature":0,"fallbacks":[]}' \
        "http://127.0.0.1:${HOST_PORT}/v1/chat/completions" 2>/dev/null || true)"
  else
    http="$(curl -sS --max-time 90 -D "$hdr" -o "$body" -w '%{http_code}' \
      -H 'Content-Type: application/json' \
      -d '{"model":"auto-model","messages":[{"role":"user","content":"Reply with the single word OK."}],"max_tokens":16,"temperature":0,"fallbacks":[]}' \
      "http://127.0.0.1:${HOST_PORT}/v1/chat/completions" 2>/dev/null || true)"
  fi
  master_key=""
  if [ "$http" != 200 ]; then
    warn "HTTP $http. Nội dung phản hồi (rút gọn):"
    head -c 600 "$body" >&2; printf '\n' >&2
    die "Gọi thử thất bại. Khôi phục cấu hình cũ: $0 $TARGET --rollback"
  fi
  upstream="$(grep -i '^x-litellm-model-api-base:' "$hdr" | tr -d '\r' | cut -d: -f2- | tr -d ' ' || true)"
  want_host="${want_base#*://}"; want_host="${want_host%%/*}"
  if command -v jq >/dev/null 2>&1; then
    reply_model="$(jq -r '.model // empty' "$body" 2>/dev/null || true)"
    reply_text="$(jq -r '.choices[0].message.content // empty' "$body" 2>/dev/null | head -c 80 || true)"
  else
    reply_model="(cài jq để xem)"; reply_text="$(head -c 200 "$body")"
  fi
  printf '        HTTP 200 | model trả về: %s | nội dung: %s\n' "${reply_model:-?}" "${reply_text:-?}"
  if [ -n "$upstream" ]; then
    case "$upstream" in
      *"$want_host"*) ok "Upstream thực tế: $upstream (đúng API mới)." ;;
      *) die "Upstream thực tế là '$upstream', không phải $want_host. Khôi phục: $0 $TARGET --rollback" ;;
    esac
  else
    warn "Phản hồi không có header upstream; vì fallback đã tắt cho request này nên HTTP 200 vẫn nghĩa là API mới trả lời."
  fi
}

# ---- smoke-only ------------------------------------------------------------
if [ "$SMOKE_ONLY" = 1 ]; then
  CUR_BASE="$(awk -F= '/^[ \t]*(export[ \t]+)?REMOTE_LLM_API_BASE=/{sub(/^[^=]*=/,""); gsub(/^[ \t"\x27]+|[ \t"\x27\r]+$/,""); v=$0} END{print v}' "$ENV_FILE" 2>/dev/null || true)"
  run_litellm_smoke "${CUR_BASE:-$BASE_URL}"
  exit 0
fi

# ---- rollback --------------------------------------------------------------
if [ "$ROLLBACK" = 1 ]; then
  LATEST="$(ls -1t "$ENV_FILE".bak-* 2>/dev/null | head -n 1 || true)"
  [ -n "$LATEST" ] || die "Không có bản sao lưu nào dạng $ENV_FILE.bak-*"
  info "Bản sao lưu mới nhất: $LATEST"
  confirm "Khôi phục $ENV_FILE từ bản sao lưu này?"
  cp -p "$LATEST" "$ENV_FILE"; chmod 600 "$ENV_FILE"
  ok "Đã khôi phục env file."
  if [ "$NO_RESTART" = 1 ]; then warn "--no-restart: chưa recreate LiteLLM."; exit 0; fi
  recreate_litellm
  exit 0
fi

# ---- inputs ----------------------------------------------------------------
case "$BASE_URL" in http://*|https://*) ;; *) BASE_URL="http://$BASE_URL" ;; esac
BASE_URL="${BASE_URL%/}"
[[ "$BASE_URL" =~ ^https?://[^[:space:]\"\'\\]+$ ]] || die "Base URL không hợp lệ."
[[ "$MODEL" =~ ^[A-Za-z0-9._:/-]+$ ]] || die "Tên model không hợp lệ."

if [ -n "${LLM_API_KEY:-}" ]; then
  KEY="$LLM_API_KEY"
else
  [ -r /dev/tty ] || die "Không có terminal để nhập key; chạy trong terminal hoặc đặt biến LLM_API_KEY."
  printf 'Nhập API key (ẩn khi gõ): ' >/dev/tty
  IFS= read -rs KEY </dev/tty
  printf '\n' >/dev/tty
fi
unset LLM_API_KEY
KEY="${KEY//[[:space:]]/}"
[[ "$KEY" =~ ^[A-Za-z0-9._~+/=-]{8,}$ ]] || die "API key rỗng, dưới 8 ký tự hoặc có ký tự ngoài tập cho phép (chữ, số và . _ ~ + / = -). Kiểm tra lại lúc dán key."

# ---- endpoint check (key goes through stdin, never through argv) -----------
if [ "$SKIP_ENDPOINT" = 1 ]; then
  warn "Bỏ qua kiểm tra endpoint (--skip-endpoint-check)."
else
  info "Thử API: $BASE_URL/models"
  MODELS_JSON="$(mktemp)"; TMP_FILES+=("$MODELS_JSON")
  CODE="$(printf 'header = "Authorization: Bearer %s"\n' "$KEY" \
    | curl -sS -K - --connect-timeout 5 --max-time 20 -o "$MODELS_JSON" -w '%{http_code}' "$BASE_URL/models" 2>/dev/null || true)"
  case "$CODE" in
    200) ;;
    401|403) die "API từ chối key (HTTP $CODE). Chưa thay đổi gì." ;;
    000) die "Không kết nối được $BASE_URL (mạng/firewall/IP). Chưa thay đổi gì." ;;
    *) die "API trả HTTP $CODE cho /models. Chưa thay đổi gì." ;;
  esac
  if command -v jq >/dev/null 2>&1; then
    IDS="$(jq -r '.data[]?.id' "$MODELS_JSON" 2>/dev/null || true)"
  else
    IDS="$(grep -o '"id" *: *"[^"]*"' "$MODELS_JSON" | sed -E 's/.*: *"([^"]*)"/\1/' || true)"
  fi
  ok "Key hợp lệ. Model API đang cung cấp:"
  printf '%s\n' "$IDS" | sed 's/^/        - /'
  printf '%s\n' "$IDS" | grep -qxF "$MODEL" || die "Model '$MODEL' không có trong danh sách trên. Chưa thay đổi gì (dùng --model để chọn đúng tên)."
  ok "Model '$MODEL' có trong API."
fi

# ---- plan ------------------------------------------------------------------
info "Kế hoạch:"
printf '        env file : %s (sẽ sao lưu trước)\n' "$ENV_FILE"
printf '        base URL : %s\n' "$BASE_URL"
printf '        model    : %s\n' "$MODEL"
printf '        API key  : (đã nhập, %s ký tự) -> REMOTE_LLM_API_KEY và REMOTE_LLM_API_KEY_2\n' "${#KEY}"
printf '        restart  : chỉ %s (%s)\n' "$CONTAINER" "$([ "$NO_RESTART" = 1 ] && echo 'BỎ QUA' || echo 'recreate')"
if [ "$DRY_RUN" = 1 ]; then ok "Dry-run: không ghi gì."; exit 0; fi
confirm "Tiến hành?"

# ---- backup + edit env file ------------------------------------------------
BACKUP="$ENV_FILE.bak-$(date +%Y%m%d-%H%M%S)"
cp -p "$ENV_FILE" "$BACKUP"; chmod 600 "$BACKUP"
ok "Đã sao lưu: $BACKUP (chứa key cũ, xóa khi không cần nữa)."

NEW_TMP="$(mktemp "$ENV_FILE.tmp.XXXXXX")"; TMP_FILES+=("$NEW_TMP")
NEW_REMOTE_LLM_API_BASE="$BASE_URL" NEW_REMOTE_LLM_MODEL="$MODEL" \
NEW_REMOTE_LLM_API_KEY="$KEY" NEW_REMOTE_LLM_API_KEY_2="$KEY" \
awk '
BEGIN {
  n = split("REMOTE_LLM_API_BASE REMOTE_LLM_MODEL REMOTE_LLM_API_KEY REMOTE_LLM_API_KEY_2", K, " ")
  for (i = 1; i <= n; i++) { V[K[i]] = ENVIRON["NEW_" K[i]]; seen[K[i]] = 0 }
}
{
  if (match($0, /^[ \t]*(export[ \t]+)?[A-Za-z_][A-Za-z0-9_]*=/)) {
    name = $0
    sub(/^[ \t]*(export[ \t]+)?/, "", name)
    sub(/=.*/, "", name)
    if (name in V) {
      if (!seen[name]) { print name "=" V[name]; seen[name] = 1 }
      next
    }
  }
  print $0
}
END { for (i = 1; i <= n; i++) if (!seen[K[i]]) print K[i] "=" V[K[i]] }
' "$ENV_FILE" > "$NEW_TMP"
chmod --reference="$ENV_FILE" "$NEW_TMP" 2>/dev/null || chmod 600 "$NEW_TMP"
mv -f "$NEW_TMP" "$ENV_FILE"

for name in REMOTE_LLM_API_BASE REMOTE_LLM_MODEL REMOTE_LLM_API_KEY REMOTE_LLM_API_KEY_2; do
  COUNT="$(grep -cE "^${name}=" "$ENV_FILE" || true)"
  [ "$COUNT" = 1 ] || die "Biến $name xuất hiện $COUNT lần trong env file (cần đúng 1). Khôi phục: $0 $TARGET --rollback"
done
[ "$(grep -E '^REMOTE_LLM_API_BASE=' "$ENV_FILE" | cut -d= -f2-)" = "$BASE_URL" ] || die "REMOTE_LLM_API_BASE ghi sai."
[ "$(grep -E '^REMOTE_LLM_MODEL=' "$ENV_FILE" | cut -d= -f2-)" = "$MODEL" ] || die "REMOTE_LLM_MODEL ghi sai."
[ "$(grep -E '^REMOTE_LLM_API_KEY=' "$ENV_FILE" | cut -d= -f2-)" = "$KEY" ] || die "REMOTE_LLM_API_KEY ghi sai."
[ "$(grep -E '^REMOTE_LLM_API_KEY_2=' "$ENV_FILE" | cut -d= -f2-)" = "$KEY" ] || die "REMOTE_LLM_API_KEY_2 ghi sai."
ok "Env file đã cập nhật (4 biến, mỗi biến đúng 1 dòng; key không được in ra)."

if [ "$NO_RESTART" = 1 ]; then
  warn "--no-restart: LiteLLM chưa nạp cấu hình mới."
  exit 0
fi

# ---- recreate + smoke test through LiteLLM (fallbacks disabled) ------------
recreate_litellm
run_litellm_smoke "$BASE_URL"

ok "Hoàn tất cho môi trường '$TARGET'. Azure vẫn là fallback khi API mới lỗi; vtea-1.2-mini dùng cùng gateway và khóa."
printf '        Khôi phục nếu cần: %s %s --rollback\n' "$0" "$TARGET"
