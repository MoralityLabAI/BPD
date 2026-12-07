#!/usr/bin/env bash
set -euo pipefail
cg=/sys/fs/cgroup/codex-q4-four-loop-cpu
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out="$root/outputs/q4-four-loop-cpu-engineering"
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
status=0
runid=$(date -u +%Y%m%dT%H%M%SZ)-$$
heartbeat="$out/heartbeat-$runid.json"
# One generation can run for a long time without token-level RPC telemetry.
# CPU work keeps a 1.5 GiB output reserve; the separate GPU reserve is 2 GiB.
runuser -u duganist -- env Q4_CAPTURE_HEARTBEAT="$heartbeat" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python3 -u "$root/work/thermal_supervisor.py" --out "$out/supervisor-$runid.jsonl" --heartbeat "$heartbeat" \
  --timeout 10800 --reserve-gib 3 --disk-reserve-gib 1.5 -- python3 -u "$root/work/q4_four_loop_cpu_engineering.py" run || status=$?
exit "$status"
