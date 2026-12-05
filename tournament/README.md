# BPD family tournament

The tournament registers BPD's four method families and supplies a common receipt
format, budget checks and paired scoring. BPD-T01 checks source and constructed
records. Its global native adapters remain pending.

The [BPD-T02 CI-trained TRM comparison](trm_ci/README.md) rebuilds the historical
Sudoku4, ARC-style and storyworld gyms with corrected task contracts. Its
[registered protocol](trm_ci/PROTOCOL.md) compares concrete references from all
four families on shared native-teacher edits through study-scoped adapters.
Its [completed results](trm_ci/RESULTS.md) include native task scores and audited
predictions from the first registered CI run.

| Family | Method | Lanes |
|---|---|---|
| [v1](../v1/) | Existing shared-parameter BPD engine | `frozen_model`, `training` |
| [v2](../v2/) | Composition and observable-state quotients | `frozen_model`, `training` |
| [v2b](../v2b/) | Counterfactual edit-response prediction | `frozen_model`, `training` |
| [v2c](../v2c/) | Mechanisms learned during model training | `training` |

[`../versions.json`](../versions.json) supplies family readiness. The exact finite
v2 kernel and the fitted v2b/v2c references can be tested independently. Native
entry requires a common adapter and the registered evidence described in
[PROTOCOL.md](PROTOCOL.md).

## Commands

Run from the repository root with Python 3.11 or newer. The harness uses the
standard library.

```sh
python -m tournament list
python -m tournament plan
python -m tournament plan --lane training
python -m tournament self-test
python -m unittest discover -s tournament/tests -v
```

`plan` prints the pending contract. Each unregistered checkpoint, budget and
development measurement is `null`. Its development cohort remains unallocated.
The harness has no model runner or confirmation command.

After future adapters and a development registration are complete, validate
receipts and compare the declared entrants:

```sh
python -m tournament validate --plan registered_plan.json v1_receipt.json
python -m tournament score --plan registered_plan.json \
  v1_receipt.json v2_receipt.json v2b_receipt.json --output paired_scores.json
```

`validate` checks each supplied receipt and reports any missing entrants. `score`
requires exactly one receipt for every planned entrant and applies cross-method
identity checks. Both commands fail admission while native adapters or measured
preflight remain pending. A receipt cannot change registry readiness.

`self-test --output runs/bpd_t01/stage0.json` writes a source receipt
with file hashes and test counts. Its constructed records exercise the scorer;
the family labels serve as schema fields during those tests. That receipt records
zero native-model runs and zero trained-model scores.

## What gets scored

Each row predicts a fixed teacher's change in readout probabilities after a finite
intervention. Both target and prediction vectors lie in `[-1, 1]`. The scorer
computes mean squared error across vector entries, averages cases within each
independent model root, then weights model roots equally.

A failed case receives loss **4.0**, the maximum possible loss under these bounds.
Its case and model root stay in the denominator. Every supplied receipt must cover
the complete case manifest. The resource ledger includes failed attempts.

The frozen-model lane uses the same checkpoints and case targets across entrants.
In the training lane, all entrants learn to predict the **same fixed teacher's
intervention effects** under the same data and optimizer-update allowances.
Their learned checkpoints can differ and are recorded by model root. This primary
metric measures transfer of the teacher's response behavior. Verified task gains
and interventions on each learned model need their own endpoints.

Output includes per-root losses and paired differences for every entrant pair.
Positive `right_minus_left_root_loss` favors the left entrant. Native development
receipts receive a descriptive order by mean root loss. `scientific_winner` remains
`null`, and fixture output carries `SOURCE_FIXTURE_ONLY` with `ranking: null`.

## Public interface

[`receipt.schema.json`](receipt.schema.json) documents entrant records.
[`harness.py`](harness.py) performs the additional semantic checks:

```python
from tournament.harness import (
    load_json, validate_plan, validate_receipt, score_receipts,
)

plan = load_json("tournament/plan.json")
validate_plan(plan)  # accepts an explicitly pending planning document
# validate_plan(plan, require_runnable=True) also requires native readiness.
```

`validate_receipt(receipt, plan)` checks one entry. `score_receipts(receipts, plan)`
enforces a complete round robin. A plan hash uses UTF-8 JSON with sorted keys,
separators `(',', ':')`, and finite JSON numbers. Receipt identity must equal the
plan identity exactly. Native evidence fields contain SHA-256 references for the
execution manifest, controls, full-head parity, physical-dose audit and committed
predictions. Source hashes and actual checkpoint hashes accompany each entry.

The validator checks the records supplied to it. Establishing their provenance
requires auditing the referenced artifacts and adapter execution. Artifact hashes
alone carry no measurement claim.

Every receipt lists the case and model-root identifiers exposed during fitting,
calibration and selection. Evaluation-case overlap fails admission. A registered
`within_checkpoint_new_cases` study can reuse a model root with fresh cases;
`across_model_roots` requires disjoint exposed and evaluation model roots.

## SWL01 storyworld and SAE tracing gym

[Relay Audit](storyworld_sae/README.md) adds a five-variable examination world with graduated evidence and exact belief/planning targets. Its [registration](storyworld_sae/REGISTRATION.json) separates source checks, observational native captures and causal intervention receipts. The [Astra runbook](storyworld_sae/ASTRA_RUNBOOK.md) supplies commands for public-only capture, frozen SAE/PCA/random probes, loop maps and dose-matched native interventions.

Run its source checks from `tournament/storyworld_sae` with `python validate.py --out reports/local-validation.json`. Its per-gym native BPD family adapters and measured EvalMath preflight remain pending. The T01 global admission contract retains its existing status.
