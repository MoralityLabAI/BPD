# Hosted evidence

- [Main analysis](main-report.json) and [deeper extension analysis](extension-report.json) contain the full accuracy, token, latency and paired-outcome tables. The underlying per-root JSONL logs include request prompts, graph hashes, raw API bodies, response times and terminal scores.
- [Raw checkpoints and replay files](receipts.tar.gz) hold the main and extension campaigns, the answer-only supplement, the earlier capped effort pilot and its nine probes, the exact-solver replays and their manifests. The effort pilot was stopped while requests were in flight. All completed receipts are archived. The interrupted client did not have response bodies for those unfinished calls.
- [Smoke](smoke.json) preserves the authenticated completion and the unsuccessful API probes. The model list includes unrelated checkpoint identifiers, so the index retains its response status and matching base-model count.
- [Exact reference audit](reference-audit.json) checks the two replay cohorts and the train export against the original checked-in manifests. Only the two latency-bearing receipt hashes vary. [Regression transcript](regression.log) records the original six tests.
- [Behavioral preflight input](behavioral-pilot.json) and [strict EvalMath result](behavioral-preflight.json) use paired development effects and a nuisance-edit sham surrogate. The separate [native request](native-pilot.json) and [native exit log](native-preflight.log) preserve the missing-pilot result.
- [DataGoblin train-only bundle](datagoblin-train.zip), its [manifest](datagoblin-manifest.json) and [independent intake receipt](datagoblin-intake-receipt.json) preserve chat SFT targets, verified repairs and record lineage. [Checksums](SHA256SUMS.txt) cover the published artifacts.

The EvalMath pin is commit `3c9afc089d4e3ef57b876d19952a270fe44944dc`
and script blob `0ff062f76f5534d9f18425f986ae3e750397f50c`.
The script is byte-identical to
[the copy already present in BPD](../../nc09_fixed12/calibration/evalmath_preflight.py).
Only the script was used from that directory.

## Replay

Run from the BLC-07 directory with Python 3.11 or later, curl and
`tml-renderers==0.5.0` installed. The analysis and packaging stages are
offline. The API campaign requires a configured `TINKER_API_KEY`.
Use the three CPU reference and train commands in [the gym README](../README.md)
to independently regenerate those receipts.

```sh
mkdir -p /tmp/blc07-replay
tar -xzf hosted_results/receipts.tar.gz -C /tmp/blc07-replay
python audit_reference.py /tmp/blc07-replay
python analyze_hosted.py /tmp/blc07-replay/main --direct-checkpoint /tmp/blc07-replay/direct-main --out /tmp/main.json --pilot /tmp/blc07-pilot.json
python analyze_hosted.py /tmp/blc07-replay/extension --direct-checkpoint /tmp/blc07-replay/direct-extension --out /tmp/extension.json
python ../nc09_fixed12/calibration/evalmath_preflight.py --pilot /tmp/blc07-pilot.json --strict
python export_datagoblin.py --checkpoint /tmp/blc07-replay/main --out /tmp/blc07-train \
  --exclude-checkpoint /tmp/blc07-replay/extension \
  --exclude-checkpoint /tmp/blc07-replay/effort-pilot \
  --exclude-cases /tmp/blc07-replay/reference/cases.jsonl \
  --exclude-cases /tmp/blc07-replay/same_depth/cases.jsonl
```

Run a fresh or resumed live campaign with
`./reproduce_hosted.sh /path/to/scratch`. Model serving can vary across
replays even at temperature zero. Each completed request is retained under
its root, including failed and capped outcomes.
