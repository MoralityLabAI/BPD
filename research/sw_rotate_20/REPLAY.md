# Replay

From this directory, run:

    node verify.cjs
    node verify.cjs --replay
    python preflight.py --pilot pilot.json --strict --out /tmp/sw20_preflight.json
    cmp /tmp/sw20_preflight.json PREFLIGHT.json

The strict preflight is expected to exit 2. Default Node verifier checks SHA-256 for all listed artifacts, reconstructs all independent score receipts and reproduces the three originally regenerated shards. The optional flag regenerates every raw shard. The connector V8 runs and local Python preflight were executed; standalone Node verifier and cross-host replay have not been run. Source and raw archive encoding are fixed; do not create confirmation data or change registered estimates.
