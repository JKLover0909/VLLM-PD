#!/usr/bin/env bash
# Sao lưu Meibook Production ra HDD: snapshot Qdrant nhất quán, bản sao SQLite nhất quán
# (sqlite backup API), và các thư mục runtime (rsync --link-dest: file không đổi được hard-link,
# mỗi bản chỉ tốn dung lượng phần thay đổi). Chạy hằng ngày bằng cron của mkacai.
# Chỉ ĐỌC dữ liệu Production; chỉ XÓA: snapshot Qdrant do chính nó tạo, và bản sao lưu cũ quá hạn.
set -euo pipefail
umask 077

REPO=/home/mkacai/Code/VLLM-PD
MOUNT=/mnt/hdd10t
DEST_ROOT=$MOUNT/backup/meibook
KEEP_DAYS=30          # giữ bản trong 30 ngày ...
KEEP_MIN=7            # ... nhưng luôn giữ ít nhất 7 bản mới nhất
QDRANT=http://127.0.0.1:6333
COLLECTIONS=(mkac_knowledge docjp_knowledge docmind_documents)
FILE_SOURCES=(data uploads documents mkac_processed docjp_processed .env.docker)
LOCK=/home/mkacai/.cache/meibook-backup.lock

log() { echo "[$(date '+%F %T')] $*"; }
CREATED_SNAPSHOTS=()
TMP=""
cleanup() {
  local rc=$?
  for item in "${CREATED_SNAPSHOTS[@]}"; do   # dọn snapshot Qdrant tạm nếu còn sót
    curl -fsS -m 30 -X DELETE "$QDRANT/collections/${item%%|*}/snapshots/${item#*|}" >/dev/null 2>&1 || true
  done
  if (( rc != 0 )); then
    [[ -n "$TMP" && "$TMP" == "$DEST_ROOT"/*.partial ]] && rm -rf -- "$TMP"
    log "FAIL (exit $rc)"
    [[ -d "$DEST_ROOT" ]] && echo "FAIL $(date '+%F %T') exit=$rc" > "$DEST_ROOT/LAST_STATUS" || true
  fi
}
trap cleanup EXIT
fail() { log "LỖI: $*"; exit 1; }

mkdir -p "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -n 9 || { log "bản sao lưu khác đang chạy, bỏ qua"; trap - EXIT; exit 0; }

mountpoint -q "$MOUNT" || fail "$MOUNT chưa mount (không ghi vào ổ hệ thống)"
mkdir -p "$DEST_ROOT"
STAMP=$(date +%Y-%m-%d_%H%M)
DEST="$DEST_ROOT/$STAMP"
TMP="$DEST.partial"
[[ -e "$DEST" ]] && fail "$DEST đã tồn tại"
rm -rf -- "$TMP"
mkdir -p "$TMP/qdrant" "$TMP/sqlite" "$TMP/files"
PREV=$(find "$DEST_ROOT" -maxdepth 1 -type d -name '20??-??-??_????' | sort | tail -1)
log "bắt đầu → $DEST (link-dest: ${PREV:-không có})"

# 1. Qdrant: snapshot từng collection qua API (nhất quán, không copy nóng storage)
curl -fsS -m 5 "$QDRANT/healthz" >/dev/null || fail "Qdrant không phản hồi"
curl -fsS "$QDRANT/" | python3 -I -c 'import sys,json;print(json.load(sys.stdin)["version"])' > "$TMP/qdrant/VERSION"
for c in "${COLLECTIONS[@]}"; do
  name=$(curl -fsS -m 600 -X POST "$QDRANT/collections/$c/snapshots?wait=true" \
         | python3 -I -c 'import sys,json;print(json.load(sys.stdin)["result"]["name"])')
  CREATED_SNAPSHOTS+=("$c|$name")
  curl -fsS -m 1800 -o "$TMP/qdrant/$c.snapshot" "$QDRANT/collections/$c/snapshots/$name"
  curl -fsS -m 60 -X DELETE "$QDRANT/collections/$c/snapshots/$name" >/dev/null
  CREATED_SNAPSHOTS=()   # đã xóa snapshot tạm của collection này
  pts=$(curl -fsS "$QDRANT/collections/$c" | python3 -I -c 'import sys,json;print(json.load(sys.stdin)["result"]["points_count"])')
  [[ -s "$TMP/qdrant/$c.snapshot" ]] || fail "snapshot $c rỗng"
  echo "$c $pts" >> "$TMP/qdrant/counts.txt"
  log "qdrant $c: $pts điểm, $(du -h "$TMP/qdrant/$c.snapshot" | cut -f1)"
done

# 2. SQLite: sqlite backup API (an toàn khi app đang mở DB) + integrity_check
# File do container app (uid 0) tạo có thể thuộc root:root 600 — user chạy cron
# không đọc được; khi đó chạy backup API trong chính container rồi copy ra.
backup_sqlite_in_container() {
  local name="$1" out="$2" cpath="/tmp/meibook-backup-$$-$1"
  docker exec -i meibook-web python3 -I - "/app/data/$name" "$cpath" <<'PY'
import sqlite3, sys
src = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
print(dst.execute("PRAGMA integrity_check").fetchone()[0])
dst.close(); src.close()
PY
  local rc=$?
  if (( rc == 0 )); then docker cp "meibook-web:$cpath" "$out" >/dev/null; rc=$?; fi
  docker exec meibook-web rm -f "$cpath" >/dev/null 2>&1 || true
  return $rc
}
for db in "$REPO"/data/*.sqlite; do
  [[ -f "$db" ]] || continue
  base=$(basename "$db")
  out="$TMP/sqlite/$base"
  res=""
  if [[ -r "$db" ]]; then
    res=$(python3 -I - "$db" "$out" 2>/dev/null <<'PY'
import sqlite3, sys
src = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
print(dst.execute("PRAGMA integrity_check").fetchone()[0])
dst.close(); src.close()
PY
) || res=""
  fi
  if [[ "$res" != ok ]]; then
    log "sqlite $base: host user không đọc được, chạy backup API trong container meibook-web"
    res=$(backup_sqlite_in_container "$base" "$out" 2>/dev/null) || res=""
  fi
  [[ "$res" == ok ]] || fail "integrity_check $(basename "$db"): ${res:-không đọc được}"
  log "sqlite $(basename "$db"): ok"
done

# 3. Thư mục/file runtime (SQLite đang dùng đã chép ở bước 2 nên loại ở đây)
cd "$REPO"
# Một số file/thư mục dưới data/ do container app (uid 0) tạo nên root:root 600/700,
# user chạy cron không đọc được. Loại chúng khỏi rsync rồi copy riêng qua
# `docker exec` (uid 0, cùng bind-mount /app/data).
# Chỉ lấy các gốc cao nhất không đọc được (không liệt kê con của chúng);
# bỏ qua *.sqlite vì bước 2 đã sao lưu riêng bằng backup API.
mapfile -t roots < <(find data -mindepth 1 ! -readable -not -name '*.sqlite' -not -name '*.sqlite-*' -printf '%p\n' 2>/dev/null | awk '!seen[$0]++')
blocked=()
while IFS= read -r p; do
  [[ -z "$p" ]] && continue
  parent=0
  for q in "${blocked[@]}"; do [[ "$p" == "$q"/* ]] && parent=1 && break; done
  (( parent == 0 )) && blocked+=("$p")
done < <(printf '%s\n' "${roots[@]}" | sort)
excludes=()
for p in "${blocked[@]}"; do
  excludes+=(--exclude="/$p" --exclude="/$p/**")
  log "rsync: $p không đọc được bằng host user, sẽ copy qua container"
done
link=()
[[ -n "$PREV" && -d "$PREV/files" ]] && link=(--link-dest="$PREV/files")
rsync -aR "${link[@]}" --exclude='data/*.sqlite' --exclude='data/*.sqlite-journal' \
      --exclude='data/*.sqlite-wal' --exclude='data/*.sqlite-shm' \
      "${excludes[@]}" "${FILE_SOURCES[@]}" "$TMP/files/"
# Copy các đường dẫn root-only qua container (giữ đúng cây data/... như rsync)
for p in "${blocked[@]}"; do
  rel=${p#data/}
  dest="$TMP/files/$p"
  if [[ -d "$p" ]]; then
    mkdir -p "$dest" "$TMP/files/data"
    docker exec meibook-web tar -C /app/data -cf - "$rel" 2>/dev/null | tar -C "$TMP/files/data" -xf - 2>/dev/null \
      || fail "copy $p qua container thất bại"
  else
    mkdir -p "$(dirname "$dest")"
    docker cp "meibook-web:/app/data/$rel" "$dest" >/dev/null || fail "copy $p qua container thất bại"
  fi
done
log "files: $(find "$TMP/files" -type f | wc -l) file"

# 4. Manifest + checksum
{
  echo "created: $(date -Iseconds)"
  echo "host: $(hostname)"
  echo "repo_head: $(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" branch --show-current))"
  echo "qdrant_version: $(cat "$TMP/qdrant/VERSION")"
  echo "link_dest: ${PREV:-none}"
} > "$TMP/MANIFEST"
(cd "$TMP" && sha256sum qdrant/*.snapshot sqlite/*.sqlite > SHA256SUMS)

mv -- "$TMP" "$DEST"
TMP=""
ln -sfn "$STAMP" "$DEST_ROOT/latest"

# 5. Dọn bản cũ: chỉ thư mục đúng mẫu tên, quá KEEP_DAYS, và luôn giữ KEEP_MIN bản mới nhất
mapfile -t all < <(find "$DEST_ROOT" -maxdepth 1 -type d -name '20??-??-??_????' | sort)
cutoff=$(date -d "-$KEEP_DAYS days" +%Y-%m-%d_%H%M)
for (( i = 0; i < ${#all[@]} - KEEP_MIN; i++ )); do
  d=${all[$i]}
  if [[ "$(basename "$d")" < "$cutoff" ]]; then
    rm -rf -- "$d"
    log "xóa bản cũ $(basename "$d")"
  fi
done

total=$(du -sh "$DEST_ROOT" | cut -f1)   # hard-link chỉ được tính một lần
echo "OK $(date '+%F %T') $STAMP total=$total" > "$DEST_ROOT/LAST_STATUS"
log "OK: $DEST, tổng các bản sao lưu $total, HDD còn $(df -h --output=avail "$MOUNT" | tail -1 | tr -d ' ')"
