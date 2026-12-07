#!/usr/bin/env bash
set -euo pipefail
root=/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p
scratch=/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce
src="$scratch/llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
lib="$scratch/build/bin"
export LD_LIBRARY_PATH="$scratch/cuda/lib:/usr/lib/wsl/lib"
g++ -std=c++17 -O1 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$root/work/q4_long_boolean_cpu.cpp" -Wl,-rpath,"$lib" -Wl,-rpath-link,"$lib" \
    -Wl,-rpath-link,"$scratch/cuda/lib" "$lib/libllama.so.0" "$lib/libggml.so.0" "$lib/libggml-base.so.0" \
    -o "$root/work/q4_long_boolean_cpu"
echo 'Built token-journalled CPU probe.'
