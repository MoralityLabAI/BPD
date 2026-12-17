#!/usr/bin/env bash
# Run from any directory. Use a new or resumable scratch directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
out="$(realpath -m -- "${1:?usage: reproduce_hosted.sh OUTPUT_DIRECTORY}")"
py="${BLC07_PYTHON:-python}"
mkdir -p -- "$out"
"$py" -m unittest -v test_runner.py
"$py" hosted.py main --out "$out/main"
"$py" analyze_hosted.py "$out/main" --out "$out/main-report.json" --pilot "$out/behavioral-pilot.json"
if "$py" - "$out/main-report.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_bytes())
passed = (
    result["complete_main_roots"] == 64
    and result["train_roots"] == 16
    and result["terminal"] == 1648
    and result["http_attempt_statuses"].get("429", 0) <= 16
    and all(
        result["bands"][band]["forward_vs_uniform"]["ci95"][0] > .125
        for band in ("2-3-4", "5-6")
    )
)
print("Deeper extension gate:", passed)
raise SystemExit(0 if passed else 1)
PY
then
    "$py" hosted.py extension --out "$out/extension"
    "$py" hosted.py direct-extension --out "$out/direct-extension"
    "$py" analyze_hosted.py "$out/extension" --direct-checkpoint "$out/direct-extension" --out "$out/extension-report.json"
fi
"$py" hosted.py direct-main --out "$out/direct-main"
"$py" analyze_hosted.py "$out/main" --direct-checkpoint "$out/direct-main" \
  --out "$out/main-report.json" --pilot "$out/behavioral-pilot.json"
