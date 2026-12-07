#!/usr/bin/env bash
set -euo pipefail
# Called inside a VRAMorama GPU lease. A fresh WSL cgroup enforces the host
# memory budget on the actual Linux worker, not merely on the Windows wsl.exe.
cg=/sys/fs/cgroup/codex-dory-q4-lens-engineering
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out="$root/outputs/q4-lens-engineering"
if [[ $(id -u) != 0 || -e "$cg" ]]; then
  echo 'cgroup unavailable or already exists' >&2
  exit 1
fi
original_cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() {
  cat "$cg/memory.events" > "$out/cgroup-memory-events.txt" || true
  echo $$ > "/sys/fs/cgroup${original_cgroup}/cgroup.procs" || true
  rmdir "$cg" || true
}
trap cleanup EXIT
echo 8589934592 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
cd "$root"
exec_status=0
runuser -u duganist -- python3 -u "$root/work/BPD-lens/tournament/storyworld_sae/phase2/trn08_supervisor.py" \
  --out "$out/supervisor.jsonl" --heartbeat "$out/heartbeat.json" --timeout 2700 --reserve-gib 3 -- \
  python3 -u "$root/work/q4_engineering.py" run || exec_status=$?
exit "$exec_status"
