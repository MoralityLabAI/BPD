#!/usr/bin/env bash
set -euo pipefail
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out=/mnt/d/Codex/fdn07-dory-component-20261208
cg=/sys/fs/cgroup/codex-fdn07-dory-feature
if [[ $(id -u) != 0 || -e "$cg" ]]; then echo 'cgroup unavailable or already exists' >&2; exit 1; fi
original=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() { cat "$cg/memory.events" > "$out/capture-cgroup-memory-events.txt" || true; echo $$ > "/sys/fs/cgroup${original}/cgroup.procs" || true; rmdir "$cg" || true; }
trap cleanup EXIT
echo 8589934592 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
mkdir -p "$out/tmp"
runuser -u duganist -- env Q4_CAPTURE_HEARTBEAT="$out/capture-heartbeat.json" TMPDIR="$out/tmp" \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -u "$root/work/thermal_supervisor_balanced.py" --out "$out/capture-supervisor.jsonl" \
  --heartbeat "$out/capture-heartbeat.json" --timeout 3600 --reserve-gib 3 --disk-reserve-gib 1.5 \
  -- python3 -u "$root/work/capture_fdn07_dory_component.py"
