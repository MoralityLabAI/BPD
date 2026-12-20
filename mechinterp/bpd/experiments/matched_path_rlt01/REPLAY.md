# Reproduce matched path RLT 01

## Source and provenance

The BPD base was `f0b81303995b429b9d60b3f73bf88cec59145df2`. The study uses the unmodified [BLC-05 generator and scorer](../blc05/gym.py), the public [BLC-07 train archive](../blc07/hosted_results/datagoblin-train.zip), and the [Distillfall snapshot](https://github.com/patrickdugan/Distillfall/tree/a2727407b30103bc1fec8fc866595d866309644e). The [input lock](receipts/lock.json) pins their bytes and those of the instrument, treatment code, graph bank and three capture manifests. The teacher snapshot includes 352 measurements of public synthetic tasks. Each record contains scalar summaries and the eight first-token logits per condition. No teacher checkpoint is needed for offline training.

The operator rechecked the BLC-07 release through DataGoblin's intake. Of 3,584 SFT records, 77 are verified model responses. The fit uses 48 from Inkling-2-Mini that supply a complete forward trace and answer on base, causal or nuisance prompts. It checks the source, train partition, graph digest, disjointness and target trace again. No evaluation replies are used. The 192 new groups contribute 576 distinct graph presentations in the matched training pool.

## Commands

Use the [recorded Python dependencies](receipts/environment.json). Capture-only dependencies are optional. Use a fresh working directory for outputs. Define BPD, DF and DATA as absolute paths to the study checkout, Distillfall checkout and a new output directory. From Distillfall run the following commands.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/matched_path_rlt01"
cd "$DF"
mkdir -p "$DATA"
cp -R runs/matched-path-rlt-01/teacher "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
python "$BP/path_gym.py" "$DATA/bank"
python -m gym.rlts --bpd "$BP" --data "$DATA" --lock "$BP/receipts/lock.json" \
  --lock-sha 92a5856deea1c8878256d4006bf7f81661be2be1df27968e3e51130676c532cd \
  --out "$DATA/run" --workers 3
python "$BP/audit.py" "$DATA" "$DATA/run/predictions"
python "$BP/warmup.py" --bank "$DATA/bank" --anchors "$DATA/blc07.zip" \
  --stage "$DATA/run/staged/train" \
  --stage-sha 2e635de259a05915ac486e7df65a4f16c74b87491530408d20e0217f28980921 \
  --original "$DATA/run/distill" --out "$DATA/warm"
python "$BP/audit_warmup.py" "$DATA/warm" "$DATA/fresh.csv"
python "$BP/exam_transfer.py" "$DATA/warm" "$BP/receipts/exam.json" "$DATA/exam.csv"
cmp "$DATA/run/predictions/scores.csv" "$BP/receipts/scores.csv"
cmp "$DATA/fresh.csv" "$BP/receipts/warmup.csv"
cmp "$DATA/exam.csv" "$BP/receipts/exam-warm.csv"
(cd "$BP" && python -m unittest -v test_paths)
(cd "$BP/../blc05" && python -m unittest -v test_gym)
```

The published [Distillfall guide](https://github.com/patrickdugan/Distillfall/blob/a2727407b30103bc1fec8fc866595d866309644e/docs/MATCHED_PATH_RLT.md) includes optional recapture instructions. A new execution on different hardware may change numerical results. The original operator used four CPU equivalents and 16 GiB of memory. All 248 student fits were replayed locally. GPU, live Inkling, external training jobs, CI, sealed confirmation and model promotion were outside this run.

## Audit and interpretation

- `seeds.csv` contains the 192 original and localization fits across four panels. Each row includes the checkpoint and prediction SHA-256. `scores.csv` aggregates the repeated measurements across the eight seeds. Blank fields do not apply. The teacher response cosine is stored as a sum. Divide by n for the mean.
- `warmup-seeds.csv` and `warmup.csv` compare 56 new warm-up fits with their 56 original counterparts on three fresh panels. The per-seed order is 7, 19, 91, 137, 311, 419, 557, 661. The count reaching 80/96 is descriptive.
- The GRADER transfer file contains public query text, source hashes, tables, endpoints and truth values. DataGoblin's independent readout generated `exam-controls.csv`. The `sha256` column there identifies the prediction archive. In `exam-warm.csv` it identifies the checkpoint. `exam_transfer.py` uses the table, start and target in the same order. Truth is only for checking.
- `effects.json` contains the two planned contrasts and seed differences. The [EvalMath preflight](https://github.com/MoralityLabAI/EvalMath/blob/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power/scripts/preflight.py) used the archived historical, teacher and paired pilot files. Run `python preflight.py --pilot INPUT --report --strict --out OUTPUT` for each of `historical-planning.json`, `flan-pilot.json`, `matched-vs-repeated-pilot.json` and `patch-vs-input-pilot.json`. Each strict run exited 2, as expected for a failed resolution gate. The 64 historical data and initialization roots are from [BLC-05](../blc05/primary_receipts.csv), with trace minus endpoint and sham1 minus sham2 on depth transfer, divided by 96.
- `audit.py` independently walks the graphs and recounts 768 records and 96 aggregates. The first version of the two-swap evaluator read the last padded column for five-layer inputs. The audit rejected those results. The correction selected each true length and added a mixed-depth regression test. The original evaluator SHA-256 was `de484da15a63c605b9b2971ef5dfa09a4325a2be3250d24a87e5613d90fda9b1`. Its superseded score digest was `87b8f8f2db3ee621fc6d83705a98d53cbeda0f83d9b9b9be176bac130e224f1c`. The correction changed only the two-swap evaluation. The primary effect file was byte-identical and all published scores use the corrected evaluator.
