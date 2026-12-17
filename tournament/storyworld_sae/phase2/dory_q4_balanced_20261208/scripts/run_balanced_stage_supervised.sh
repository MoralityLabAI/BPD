#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  head) stage=head; runner=capture_balanced_head_parity.py ;;
  df) stage=df; runner=train_balanced_df.py ;;
  transfer) stage=transfer; runner=train_balanced_transfer.py ;;
  sitebaseline) stage=sitebaseline; runner=evaluate_balanced_site_baseline.py ;;
  *) echo 'Expected stage head, df, transfer or sitebaseline' >&2; exit 2 ;;
esac
cg="/sys/fs/cgroup/codex-q4-balanced-$stage"
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
out=/mnt/d/Codex/q4-balanced-boolean-agn02-20261208
if [[ $(id -u) != 0 || -e "$cg" ]]; then echo 'cgroup unavailable or already exists' >&2; exit 1; fi
original_cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
mkdir "$cg"
cleanup() { cat "$cg/memory.events" > "$out/$stage-cgroup-memory-events.txt" || true; echo $$ > "/sys/fs/cgroup${original_cgroup}/cgroup.procs" || true; rmdir "$cg" || true; }
trap cleanup EXIT
echo 8589934592 > "$cg/memory.max"
echo 0 > "$cg/memory.swap.max"
echo 1 > "$cg/memory.oom.group"
echo $$ > "$cg/cgroup.procs"
mkdir -p "$out/tmp"
cd "$root"
runid=$(date -u +%Y%m%dT%H%M%SZ)-$$
heartbeat="$out/$stage-heartbeat-$runid.json"
status=0
runuser -u duganist -- env Q4_CAPTURE_HEARTBEAT="$heartbeat" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python3 -u "$root/work/thermal_supervisor_balanced.py" --out "$out/$stage-supervisor-$runid.jsonl" --heartbeat "$heartbeat" \
  --timeout 3600 --reserve-gib 3 --disk-reserve-gib 1.5 -- python3 -u "$root/work/$runner" || status=$?
exit "$status"
