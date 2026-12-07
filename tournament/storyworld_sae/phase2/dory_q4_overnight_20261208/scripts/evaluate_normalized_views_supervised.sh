#!/usr/bin/env bash
set -euo pipefail
cg=/sys/fs/cgroup/codex-dory-q4-normalized-unspoken
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out="$root/outputs/q4-boolean-normalized-unspoken-readout"
if [[ $(id -u) != 0 || -e "$cg" ]]; then echo 'cgroup unavailable or already exists' >&2; exit 1; fi
original_cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() { cat "$cg/memory.events" > "$out/cgroup-memory-events.txt" || true; echo $$ > "/sys/fs/cgroup${original_cgroup}/cgroup.procs" || true; rmdir "$cg" || true; }
trap cleanup EXIT
echo 8589934592 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
cd "$root"
runid=$(date -u +%Y%m%dT%H%M%SZ)-$$
heartbeat="$out/heartbeat-$runid.json"
status=0
runuser -u duganist -- env Q4_READOUT_HEARTBEAT="$heartbeat" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -u "$root/work/thermal_supervisor.py" \
  --out "$out/supervisor-$runid.jsonl" --heartbeat "$heartbeat" --timeout 2700 --reserve-gib 3 -- \
  python3 -u "$root/work/evaluate_normalized_views.py" run || status=$?
exit "$status"
