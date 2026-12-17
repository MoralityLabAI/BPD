# Replay commands

From this folder:

    node verify.cjs
    node verify.cjs --replay
    python preflight.py --pilot pilot.json --strict --out /tmp/sw21_preflight.json
    cmp /tmp/sw21_preflight.json PREFLIGHT.json

Default Node verifier rechecks all receipt hashes and score reconstructions and the three originally regenerated shards. Optional flag regenerates all 17 shards. Strict Python preflight expected exit 2. The connector V8 runs and local hash-matched Python preflight were executed. Standalone Node wrapper, hosted CI and cross-host replay have not been executed. No confirmation release.
