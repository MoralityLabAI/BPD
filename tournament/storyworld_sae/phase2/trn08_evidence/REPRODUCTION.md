# Reproduction and evidence custody

The development bundle is under `trn08_evidence/`. `native-tournament/` holds
the discovery bank, every raw signed panel, the frozen maps and 16 lenses,
the clean training/evaluation banks, labels, scores and a resume provenance
receipt. `coda/`, `ablation/`, `retraining/` and `hosted-new-payoff/` hold the
corresponding completed controls. Separate directories preserve failed
instrument and supervisor attempts. No local model weights or credentials are
included. The saved npz and pt files are intentionally committed evidence.

The checkpoint SHA-256 is
`65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`;
the component-factor file SHA-256 is
`c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3`;
the tokenizer SHA-256 is
`7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`.
Capture source, direct-reader and resume source snapshots are archived. The
first 11 training states were saved before a heartbeat-file lock interrupted
the original run; the rest were captured after checking the same model, factor,
head, task-plan and partial-bank hashes. Two of the original 11 training roots
were independently rerun and matched at both target visits exactly.

From `tournament/storyworld_sae`, with the repository root and this directory
on `PYTHONPATH`, CPU/PyTorch/NumPy and the pinned tokenizer available:

```text
python phase2/trn08_verify_cases.py phase2/trn08_evidence/native-tournament/case_plan.json TOKENIZER_JSON /tmp/cases.json
python phase2/trn08_audit.py phase2/trn08_evidence/native-first/panel-000.json phase2/trn08_evidence/native-first/raw.npz /tmp/first-audit.json
python phase2/trn08_audit.py phase2/trn08_evidence/native-retry/panel-000.json phase2/trn08_evidence/native-retry/raw.npz /tmp/repair-audit.json
python phase2/trn08_aggregate.py phase2/trn08_evidence/native-tournament /tmp/aggregate.json
python phase2/trn08_compare_coda.py phase2/trn08_evidence/native-tournament phase2/trn08_evidence/coda /tmp/coda-comparison.json
python phase2/trn08_plot_atlas.py phase2/trn08_evidence/native-tournament/frozen /tmp/atlas.png
python phase2/trn08_plot_responses.py phase2/trn08_evidence/native-tournament /tmp/responses.png
```

Run the strict root-level planning check with the pinned EvalMath
`skills/evalmath-mechinterp-power/scripts/preflight.py` and
`native-tournament/evaluation-results/preflight-input.json`; exit code 2 is
expected for `REDESIGN_OR_PILOT_ONLY`. `preflight-cli-replay.json` records the
exact CLI output. The control used there is explicitly not a calibrated sham.

For the full raw-bank audit, use `phase2.constrained_lens.centered_effect_bank`
with `native-tournament/map/manifest.json` and the frozen `monitor_ids`. It
replays raw arrays and source locks. Source locks hash physical source bytes,
and the original checkout used Windows CRLF. Archive downloads or clones with
different line-ending conversion will not pass those byte checks even if code
is semantically unchanged. In a disposable copy, restore the exact files from
`native-tournament/locked-sources/` to their corresponding `phase2/` and `gym/`
locations, then run the audit; do not silently weaken a source-lock failure.
The evidence directory sets `-text` so Git preserves the attested bytes.

`trn08_direct_parity.py` compares nine selected real packed expert slices from
the pinned shard with the direct reader. The saved parity receipt is a sample,
not an exhaustive proof over the entire checkpoint. Two complete clean native
state replays, raw-panel replay, full-head parity, and exact frozen-lens replay
provide additional checks. The GPU runner and supervisor use explicit local
workspace paths, offline loading, and a fresh output directory; they must be
adapted to the target machine rather than overwriting this evidence. Hosted
replay also needs the original SWL01 sampler/oracle workspace; its exact sampler
and orchestration source snapshots and seven redacted responses are archived.
No replay requires an API key unless new hosted queries are requested.
