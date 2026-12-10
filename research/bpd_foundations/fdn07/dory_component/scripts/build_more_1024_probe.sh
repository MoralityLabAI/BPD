#!/usr/bin/env bash
set -euo pipefail
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
scratch=/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce
src="$scratch/llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
base="$scratch/build/bin"
export LD_LIBRARY_PATH="$scratch/cuda/lib:/usr/lib/wsl/lib"
nice -n 10 g++ -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$root/work/q4_more_1024_probe.cpp" -L"$base" -Wl,-rpath,"$base" \
    -Wl,-rpath-link,"$scratch/cuda/lib" -lllama -lggml -lggml-base -o "$root/work/q4_more_1024_probe"
