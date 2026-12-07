#!/usr/bin/env bash
set -euo pipefail
cg=/sys/fs/cgroup/codex-q4-full-head-cpu
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
if [[ $(id -u) != 0 || -e "$cg" ]]; then echo 'cgroup unavailable or already exists' >&2; exit 1; fi
original_cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() { echo $$ > "/sys/fs/cgroup${original_cgroup}/cgroup.procs" || true; rmdir "$cg" || true; }
trap cleanup EXIT
echo 4294967296 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
cd "$root"
runuser -u duganist -- env CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python3 -u "$root/work/q4_cpu_full_head_preflight.py"
