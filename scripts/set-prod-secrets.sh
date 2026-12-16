#!/usr/bin/env bash
# Nhập khóa MMS và khóa tìm web cho một stack Meibook, rồi (tùy chọn) recreate app.
#
#   scripts/set-prod-secrets.sh            # nhập, kiểm tra, ghi, hỏi recreate
#   scripts/set-prod-secrets.sh --status   # chỉ cho biết biến nào đã có giá trị
#   scripts/set-prod-secrets.sh --help
#
# Khóa được nhập qua ô ẩn (hoặc stdin) và chỉ ghi vào tệp môi trường không theo dõi
# bởi Git (mặc định .env.docker, quyền 600). Script không bao giờ in giá trị khóa.
# Để trống một mục = giữ nguyên giá trị hiện tại. Tệp được sao lưu trước khi sửa.
set -Eeuo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENV_FILE="${MEIBOOK_ENV_FILE:-.env.docker}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.web.yml}"
APP_CONTAINER="${APP_CONTAINER:-meibook-web}"
APP_PORT="${APP_PORT:-8001}"
DEFAULT_MMS_URL="http://192.168.10.139:8766"

VALIDATE=1
RESTART=ask
MODE=set

usage() {
  cat <<'EOF'
Cách dùng: scripts/set-prod-secrets.sh [tùy chọn]

  --status          Chỉ hiển thị biến nào đã được đặt (không in giá trị).
  --skip-validate   Không gọi thử dịch vụ để kiểm tra khóa.
  --restart         Recreate app luôn, không hỏi.
  --no-restart      Chỉ ghi tệp, không recreate app.
  -h, --help        Hiển thị trợ giúp này.

Biến môi trường tùy chọn: MEIBOOK_ENV_FILE, COMPOSE_FILE, APP_CONTAINER, APP_PORT.
Các khóa lưu trong: MMS_VIEW_API_URL, MMS_VIEW_API_KEY, CHAT_WEB_PROVIDER, CHAT_WEB_API_KEY.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) MODE=status ;;
    --skip-validate) VALIDATE=0 ;;
    --restart) RESTART=yes ;;
    --no-restart) RESTART=no ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Tùy chọn không hợp lệ: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

say()  { printf '%s\n' "$*"; }
ok()   { printf '  [OK]   %s\n' "$*"; }
warn() { printf '  [CHÚ Ý] %s\n' "$*" >&2; }
die()  { printf '  [LỖI]  %s\n' "$*" >&2; exit 1; }

[[ -f "$COMPOSE_FILE" ]] || die "Không thấy $COMPOSE_FILE. Hãy chạy script trong thư mục dự án (đang ở $ROOT)."
[[ -f "$ENV_FILE" ]] || die "Không thấy $ENV_FILE. Tạo tệp từ .env.docker.example trước."

has_value() {  # tên biến -> 0 nếu đã có giá trị không rỗng
  grep -Eq "^$1=.+" "$ENV_FILE"
}

status_line() {
  if has_value "$1"; then ok "$1: đã đặt"; else warn "$1: chưa đặt"; fi
}

show_status() {
  say "Trạng thái trong $ENV_FILE (không hiển thị giá trị):"
  for name in MMS_VIEW_API_URL MMS_VIEW_API_KEY CHAT_WEB_PROVIDER CHAT_WEB_API_KEY; do
    status_line "$name"
  done
}

if [[ "$MODE" == status ]]; then
  show_status
  exit 0
fi

BACKUP=""
backup_once() {
  if [[ -z "$BACKUP" ]]; then
    BACKUP="${ENV_FILE}.bak-$(date +%Y%m%d-%H%M%S)"
    cp -p "$ENV_FILE" "$BACKUP"
    chmod 600 "$BACKUP"
    say "Đã sao lưu: $BACKUP"
  fi
}

# Chỉ nhận ký tự an toàn để không phá vỡ định dạng tệp env hoặc lệnh.
valid_secret() { [[ "$1" =~ ^[A-Za-z0-9._~+/=:@-]{8,256}$ ]]; }
valid_url()    { [[ "$1" =~ ^https?://[A-Za-z0-9._:-]+(:[0-9]{2,5})?(/[A-Za-z0-9._/-]*)?$ ]]; }

set_var() {  # tên giá trị -> ghi/ghi đè một dòng, giữ nguyên các dòng khác
  local name="$1" value="$2" tmp
  backup_once
  tmp="$(mktemp "${ENV_FILE}.tmp.XXXXXX")"
  NEWVAL="$value" awk -v name="$name" 'BEGIN { FS = OFS = "="; found = 0 }
    $1 == name { print name "=" ENVIRON["NEWVAL"]; found = 1; next }
    { print }
    END { if (!found) print name "=" ENVIRON["NEWVAL"] }' "$ENV_FILE" > "$tmp"
  chmod 600 "$tmp"
  mv "$tmp" "$ENV_FILE"
  ok "Đã ghi $name"
}

# Header chứa khóa được đưa qua stdin (-K -) để không lộ trong danh sách tiến trình.
http_code_get() {  # url header-name key
  printf 'header = "%s: %s"\n' "$2" "$3" \
    | curl -sS -o /dev/null -w '%{http_code}' --max-time 12 -K - "$1" 2>/dev/null || true
}

validate_mms() {  # url key
  local code
  code="$(http_code_get "${1%/}/api/v1/data-as-of" "X-API-Key" "$2")"
  case "$code" in
    200) ok "MMS: khóa hợp lệ (data-as-of trả 200)"; return 0 ;;
    401|403) warn "MMS: máy chủ từ chối khóa (HTTP $code)"; return 1 ;;
    000|"") warn "MMS: không kết nối được ${1%/} (mạng/URL sai?)"; return 2 ;;
    *) warn "MMS: phản hồi bất thường HTTP $code"; return 2 ;;
  esac
}

validate_web() {  # provider key
  local code
  case "$1" in
    tavily)
      code="$(printf 'header = "Authorization: Bearer %s"\nheader = "Content-Type: application/json"\n' "$2" \
        | curl -sS -o /dev/null -w '%{http_code}' --max-time 15 -K - \
            -d '{"query":"ping","max_results":1}' https://api.tavily.com/search 2>/dev/null || true)" ;;
    brave)
      code="$(http_code_get "https://api.search.brave.com/res/v1/web/search?q=ping&count=1" "X-Subscription-Token" "$2")" ;;
    *) return 0 ;;
  esac
  case "$code" in
    200) ok "Tìm web ($1): khóa hợp lệ"; return 0 ;;
    401|403) warn "Tìm web ($1): khóa bị từ chối (HTTP $code)"; return 1 ;;
    000|"") warn "Tìm web ($1): không kết nối được dịch vụ"; return 2 ;;
    *) warn "Tìm web ($1): phản hồi HTTP $code"; return 2 ;;
  esac
}

confirm() {  # câu hỏi -> 0 nếu trả lời y/Y
  local answer
  read -r -p "$1 [y/N] " answer || answer=""
  [[ "$answer" =~ ^[yY]$ ]]
}

accept_after_check() {  # kết quả kiểm tra -> 0 nếu nên ghi
  local result="$1" what="$2"
  [[ "$result" -eq 0 ]] && return 0
  if [[ "$result" -eq 1 ]]; then
    confirm "  $what bị từ chối. Vẫn ghi giá trị này?"
  else
    confirm "  Không kiểm tra được $what. Vẫn ghi giá trị này?"
  fi
}

changed=0

say "== Cấu hình MMS (bật 11 công cụ MMS trong Work) =="
status_line MMS_VIEW_API_URL
status_line MMS_VIEW_API_KEY
read -r -p "MMS_VIEW_API_URL [Enter = giữ nguyên hoặc mặc định $DEFAULT_MMS_URL]: " mms_url || mms_url=""
read -r -s -p "MMS_VIEW_API_KEY (ẩn, Enter = giữ nguyên): " mms_key || mms_key=""
echo
if [[ -n "$mms_key" ]]; then
  valid_secret "$mms_key" || die "MMS_VIEW_API_KEY chứa ký tự không hợp lệ hoặc quá ngắn/dài."
fi
if [[ -n "$mms_url" ]]; then
  valid_url "$mms_url" || die "MMS_VIEW_API_URL không hợp lệ (ví dụ $DEFAULT_MMS_URL)."
fi
if [[ -n "$mms_key" || -n "$mms_url" ]]; then
  use_url="${mms_url:-}"
  if [[ -z "$use_url" ]]; then
    use_url="$(grep -E '^MMS_VIEW_API_URL=.+' "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
    use_url="${use_url:-$DEFAULT_MMS_URL}"
  fi
  write_mms=1
  if [[ -n "$mms_key" && "$VALIDATE" -eq 1 ]]; then
    result=0
    validate_mms "$use_url" "$mms_key" || result=$?
    accept_after_check "$result" "khóa MMS" || write_mms=0
  fi
  if [[ "$write_mms" -eq 1 ]]; then
    [[ -n "$mms_url" ]] && { set_var MMS_VIEW_API_URL "$mms_url"; changed=1; }
    [[ -n "$mms_key" ]] && { set_var MMS_VIEW_API_KEY "$mms_key"; changed=1; }
    if ! has_value MMS_VIEW_API_URL; then
      set_var MMS_VIEW_API_URL "$use_url"; changed=1
    fi
  else
    warn "Bỏ qua MMS."
  fi
fi
unset mms_key

say
say "== Cấu hình tìm web (CHAT_WEB_*) =="
status_line CHAT_WEB_PROVIDER
status_line CHAT_WEB_API_KEY
read -r -p "Nhà cung cấp tavily | brave | ddgs (ddgs không cần khóa) [Enter = giữ nguyên]: " provider || provider=""
provider="$(printf '%s' "$provider" | tr '[:upper:]' '[:lower:]')"
if [[ -n "$provider" && ! "$provider" =~ ^(tavily|brave|ddgs)$ ]]; then
  die "Nhà cung cấp phải là tavily, brave hoặc ddgs."
fi
current_provider="$(grep -E '^CHAT_WEB_PROVIDER=.+' "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
effective_provider="${provider:-${current_provider:-tavily}}"
web_key=""
if [[ "$effective_provider" != ddgs ]]; then
  read -r -s -p "CHAT_WEB_API_KEY cho $effective_provider (ẩn, Enter = giữ nguyên): " web_key || web_key=""
  echo
  if [[ -n "$web_key" ]]; then
    valid_secret "$web_key" || die "CHAT_WEB_API_KEY chứa ký tự không hợp lệ hoặc quá ngắn/dài."
  fi
fi
if [[ -n "$provider" || -n "$web_key" ]]; then
  write_web=1
  if [[ -n "$web_key" && "$VALIDATE" -eq 1 ]]; then
    result=0
    validate_web "$effective_provider" "$web_key" || result=$?
    accept_after_check "$result" "khóa tìm web" || write_web=0
  fi
  if [[ "$write_web" -eq 1 ]]; then
    [[ -n "$provider" ]] && { set_var CHAT_WEB_PROVIDER "$provider"; changed=1; }
    [[ -n "$web_key" ]] && { set_var CHAT_WEB_API_KEY "$web_key"; changed=1; }
  else
    warn "Bỏ qua tìm web."
  fi
fi
unset web_key

say
if [[ "$changed" -eq 0 ]]; then
  say "Không có thay đổi nào được ghi."
  exit 0
fi

show_status
say
say "Lưu ý: đổi biến môi trường chỉ có hiệu lực sau khi recreate app (restart không đủ)."
do_restart=0
case "$RESTART" in
  yes) do_restart=1 ;;
  ask) confirm "Recreate container $APP_CONTAINER ngay bây giờ? (gián đoạn khoảng 20-60 giây)" && do_restart=1 ;;
esac

if [[ "$do_restart" -eq 0 ]]; then
  say "Chưa recreate. Khi sẵn sàng chạy:"
  say "  docker compose -f $COMPOSE_FILE up -d --force-recreate --no-deps app"
  exit 0
fi

command -v docker >/dev/null 2>&1 || die "Không thấy lệnh docker."
docker compose -f "$COMPOSE_FILE" config -q || die "$COMPOSE_FILE không hợp lệ; không recreate."
docker compose -f "$COMPOSE_FILE" up -d --force-recreate --no-deps app

health="starting"
for _ in $(seq 1 60); do
  health="$(docker inspect -f '{{.State.Health.Status}}' "$APP_CONTAINER" 2>/dev/null || echo missing)"
  [[ "$health" == healthy ]] && break
  sleep 3
done
say "Trạng thái app: $health (số lần khởi động lại: $(docker inspect -f '{{.RestartCount}}' "$APP_CONTAINER" 2>/dev/null || echo ?))"
if [[ "$health" != healthy ]]; then
  warn "App chưa healthy. Xem log: docker logs --tail 40 $APP_CONTAINER"
  warn "Nếu lỗi CUDA out of memory: thêm -f ~/meibook-prod-cpu-override.yml vào lệnh compose."
  exit 1
fi

mms_flag="$(curl -fsS --max-time 8 "http://127.0.0.1:${APP_PORT}/health" 2>/dev/null | grep -o '"mms_tools":[a-z]*' || true)"
web_flag="$(curl -fsS --max-time 8 "http://127.0.0.1:${APP_PORT}/ui/config" 2>/dev/null | grep -o '"web_search":[a-z]*' | head -n1 || true)"
say "Kết quả: ${mms_flag:-"mms_tools: không đọc được"} ; ${web_flag:-"web_search: không đọc được"}"
say "Mong đợi: \"mms_tools\":true (nếu đã đặt MMS) và \"web_search\":true (nếu đã đặt khóa tìm web)."
