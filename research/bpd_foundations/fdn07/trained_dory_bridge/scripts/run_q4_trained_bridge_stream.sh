#!/usr/bin/env bash
set -euo pipefail
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out=/mnt/d/Codex/fdn07-trained-dory-bridge-20261208
scratch=/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce
cg=/sys/fs/cgroup/codex-fdn07-trained-bridge
if [[ $(id -u) != 0 || -e "$cg" ]]; then echo 'cgroup unavailable or already exists' >&2; exit 1; fi
original=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() { cat "$cg/memory.events" > "$out/cgroup-memory-events.txt" || true; echo $$ > "/sys/fs/cgroup${original}/cgroup.procs" || true; rmdir "$cg" || true; }
trap cleanup EXIT
echo 8589934592 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
mkdir -p "$out/tmp"
runuser -u duganist -- env CUDA_VISIBLE_DEVICES=0 GGML_CUDA_DISABLE_GRAPHS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 LD_LIBRARY_PATH="$scratch/cuda/lib:/usr/lib/wsl/lib" TMPDIR="$out/tmp" \
 "$root/work/q4_dory_live_stream" "$scratch/storyworld/sprite-dory-Q4_K_M.gguf" 2 4 - 512
