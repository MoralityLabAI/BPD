#!/usr/bin/env bash
# Resume recorded requests under the same source and request budget.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$(realpath -m -- "${1:?usage: run_campaign.sh OUTPUT_DIRECTORY}")"
py="${BLC09_PYTHON:-python}"
mkdir -p -- "$root"
"$py" -m unittest -v test_transpose.py
"$py" transpose.py --roots 64 --depths 4 8 --caps 512 1024 --out "$root/reference"
"$py" -u run_hosted.py --roots 64 --depths 4 --caps 512 --max-requests 256 --out "$root/primary"
status=0
"$py" preflight.py --pilot "$root/primary/behavioral_pilot.json" --strict \
    --out "$root/primary/behavioral_preflight.json" || status=$?
printf 'EvalMath strict exit code %s\n' "$status"
case "$status" in 0|2) ;; *) exit "$status";; esac
gate=$("$py" - "$root/primary/summary.json" <<'PY'
import json
import sys
from pathlib import Path

arms = {g["arm"]: g for g in json.loads(Path(sys.argv[1]).read_bytes())["groups"]}
if any(g["capped"] >= 8 for g in arms.values()):
    print("cap_and_depth")
elif abs(arms["inverse_indexed"]["exact"] - arms["inverse_search"]["exact"]) / 64 >= .08:
    print("depth")
else:
    print("stop")
PY
)
printf 'Extension rule outcome %s\n' "$gate"
inputs=("$root/primary")
case "$gate" in
    cap_and_depth)
        "$py" -u run_hosted.py --roots 32 --depths 4 --caps 1024 --max-requests 128 --out "$root/depth4-cap1024"
        "$py" -u run_hosted.py --roots 32 --depths 8 --caps 512 1024 --max-requests 256 --out "$root/depth8"
        inputs+=("$root/depth4-cap1024" "$root/depth8")
        if "$py" - "$root/depth8/summary.json" <<'PY'
import json
import sys
from pathlib import Path

arms = json.loads(Path(sys.argv[1]).read_bytes())["groups"]
raise SystemExit(0 if any(g["cap"] == 1024 and g["capped"] >= 8 for g in arms) else 1)
PY
        then
            "$py" -u run_hosted.py --roots 16 --depths 8 --caps 2048 --max-requests 64 --out "$root/depth8-cap2048"
            inputs+=("$root/depth8-cap2048")
        fi
        ;;
    depth)
        "$py" -u run_hosted.py --roots 32 --depths 8 --caps 512 --max-requests 128 --out "$root/depth8"
        inputs+=("$root/depth8")
        ;;
esac
"$py" analyze_hosted.py "${inputs[@]}" --out "$root/results.json"
