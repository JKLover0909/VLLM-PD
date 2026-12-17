#!/usr/bin/env bash
# Dev staging only. Does not use a production checkout or restart containers.
set -euo pipefail
umask 077
root="$HOME/meibook-sync"
cd "$root"
[[ $(hostname) == mkacai-server && $(stat -c %a .) == 700 ]]
exec 9>.nightly.lock
flock -n 9 || exit 75
log=$(mktemp .nightly.XXXXXXXX)
finish() {
    local status=$?
    printf '%s exit=%d\n' "$(date -Is)" "$status" >>"$log"
    mv -f -- "$log" last-nightly.log
}
trap finish EXIT
if [[ ! -f reader.json ]]; then
    printf 'WAITING_FOR_READER\n' >>"$log"
    exit 0
fi
if [[ $(df -Pk . | tail -1 | tr -s ' ' | cut -d' ' -f4) -lt 2097152 ]]; then
    printf 'LOW_DISK_SPACE\n' >>"$log"
    exit 1
fi
timeout 600 "$HOME/Code/QA-Agent/Agent/agent/.venv/bin/python" -I "$root/ops-v1/scripts/oracle_ops.py" --nightly >>"$log" 2>&1
