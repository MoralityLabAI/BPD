# Sources and measurement notes

The two local repositories preserve the original experiments. The
[evidence snapshot](evidence.json) contains the measurements used in
the report and 13 canonical SHA-256 receipt digests. The archive provides
the named JSON files needed by [evidence.py](evidence.py). Arithmetic
replay and content hashes check consistency with the recorded evidence.
They cannot verify private model execution or hosted service identity.

## Evidence by study

| Evidence and selection | Unit and sample | Measurement and decision |
|---|---|---|
| PKNT native, e111ec2 | 32 fit worlds, 64 final calibration worlds, 64 fresh pairs | First-boundary value interchange and learned prefix steering changed the downstream verdict margin. Both crossed their matched floors. No strict repairs. The selected individual component interventions closed at calibration. |
| PKNT behavioral join, e111ec2 | 432 exposed roots, 864 cases, 800 unique texts | Diagnostic first and final head preferences on Nanbeige, with ties retained. Preserved API answer scoring has a different readout. |
| BPD tracking, e21e05f | 64 calibration and 64 confirmation worlds | Fixed one-bit instrument. Rank 8 cue accuracy and energy refer to sender layer 17 visit three. All 12 power-law extrapolations to ranks 256, 512 and 1,024 missed the five-point tolerance. |
| Blind study, 4c91e23 | 128 fresh worlds conditional on one adapter | Two planned views. Only the measured residual cleared a simultaneous lower bound above 60%. The detached endpoint coincides with live half the time, capping single-observation balanced accuracy at 75%. |
| Meter transfer, f697c23 | 96 fits with matched control refits | The old detector scored 48.49% on new directions, with a 95% interval of 41.56% to 55.42%. These exposed directions became development inputs for the next study. |
| Multidirection, 5f86c1a | 96 new fits with 96 matched controls | Two prespecified observation budgets. Both were unresolved at the practical 60% lower-bound target. The eight-prompt behavior comparison used 48 disjoint pairs of fits. |
| Horizon, 4b513a3 | 100 new fits, 64 shared worlds, 800 eight-observation windows | Six prespecified directional contrasts, two endpoints across three length comparisons. All 100 directional wins per contrast. Pairs and switch permutations are repeated measurements. |
| Gym, protocol 9003b95 | Same exposed horizon data | Nine switch settings, reported completely. The equal-weight comparison was added afterward. Descriptive results only. No new independent cases, confidence claims, training or GPU runs. |

PKNT is PianoKeyNeckTie at
`e111ec26ea76a1c82f767af22b8e7216e8c0b51c`. Its receipts are under
`research/nanbeige43_bitagent`. BPD is the local
`research/inkling-nanbeige-tracking` branch. The pre-gym head was
`4b513a3e5c96fa911efc3b97ea4eec96c74ea5ba`. The report uses BPD's
`research/loop_tracking` subtree. All study commits listed above are
local. The gym bundle does not include the PKNT Git history.

## Native controls and resolution

The native receiver runs in BF16 on the RTX 5080 Laptop GPU with the
same 22 decoder blocks twice. PKNT held the final state fixed and
tested edits before and after the last opportunity for token mixing.
Mean L2 displacements were 16.35 for the one-position exchange and
22.66 for the learned 40-position intervention. Each had a separate
same-label control and six random controls. With a 0.25-logit scientific
and measurement floor, the 95/95 matched-control calibration set floors
of 0.500 and 0.625 logits. The 80% planning resolutions were about
0.589 and 0.725 logits. The 12 comparison slots included closed arms
and the calibrated direction correction. The earlier wrong polarity
and a batched replay with a 0.25-logit identity discrepancy were
excluded from the final estimate and documented by PKNT.

For the horizon study, EvalMath revision
`641088594873f15eb01d3880449c56867b6d788a` used 64 independent receiver
development worlds with six sham pairs each. We reran the pinned
preflight and matched the [locked report](../horizon/lock.json).
Multiply its normalized logit quantities by 32. For one receiver
contrast with a target of 2 logits, the pilot mean was 3.551, the
scientific and measurement floor was 0.25 and the 95/95 sham floor
was 1.000. The approximate 80% planning resolution was 1.122 logits.
This checks the instrument only. The fresh receiver contrast of 4.070
logits exceeded the strongest sham by 3.520 on average. Its dose
was 22.6611 L2. No strict reference-link repair occurred.

The gym reuses those same exposures. Its 256 plans by 256 masks
per fit and stratum are counterfactual table entries, with no newly
delivered physical dose. Independent fair-bit performance, response
to a prearranged schedule and sensitivity to the learned weights
answer separate questions. The 500-fit test and all new native
interventions in [DESIGN.md](DESIGN.md) are future proposals.

## Files for verification

The new gym's default replay reads archived component-pair scores.
The optional full rescore also needs the rank-32 projected observations
and frozen detector. [The run instructions](README.md) explain both
paths. The two native source aggregates copied into the ZIP are
`baseline.json` and `local-results.json`. The original BPD horizon
proofs are documented in [the proof specification](../horizon/HYPOTHESES.md).
Use the earlier BPD-horizon-100 archive for the full proof build and
its dependencies.

The report can be regenerated on Windows using Python, ReportLab 5.0.1
and the installed Georgia, Segoe UI and Consolas fonts. Edit REPORT.md
and run `python render.py` from this directory. The seven sections,
table order and headers determine the typesetting. Review page layout
after editing. The renderer is independent of the numerical replay.
