# Reproduce random keys 03

Use an x86-64 Linux CPU with Python 3.12.14, NumPy 2.5.5 and PyTorch 2.10.0+cpu. The original host had four CPU equivalents and 16 GiB. The BPD base was `7efbffdcc99c04b140be1c416a9559c1dd0299dc` and the Distillfall base was `ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0`. Use this BPD checkout and [Distillfall 9f7a897](https://github.com/patrickdugan/Distillfall/tree/9f7a897ea41fff6b90c8587510142776252e8eb1). The [reviewed input lock](receipts/lock.json) binds the protocol, graph generator, trainer, evaluator, teacher staging code, captures via manifest and public datasets. No new teacher inference, GPU, hosted CI, paid job, promotion or sealed confirmation occurred.

## Commands

Define BPD and DF as absolute checkout paths and DATA as a fresh directory. The [runner guide](https://github.com/patrickdugan/Distillfall/blob/9f7a897ea41fff6b90c8587510142776252e8eb1/docs/RANDOM_KEYS.md) describes the stage boundary. Use a fresh process for the bank generator, which temporarily restricts the previous sampler to whole-row exchanges.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/random_key_rlt03"
(cd "$BP" && sha256sum -c SHA256SUMS && python -m unittest -v test_keys)
mkdir "$DATA"
cp "$BP/../matched_path_rlt01/receipts/exam.json" "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
python "$BP/keys.py" "$DATA/bank"
cd "$DF"
python -m gym.random_keys --data "$DATA" --bpd "$BP" --workers 3 \
 --lock "$BP/receipts/lock.json" --sha 2f18efe0ba6769e605b9e649ac34139fbc225ff3cad5262c9e9986a7505c793a
python "$BP/audit.py" "$DATA"
python "$BP/diagnose.py" "$DATA" "$DATA/models" "$DATA/diag"
cmp "$DATA/diag/diagnostic.csv" "$BP/receipts/diagnostic.csv"
for name in scores.csv seeds.csv effects.json input-pilot.json shuffle-pilot.json
do
  cmp "$DATA/results/$name" "$BP/receipts/$name"
done
python -m unittest discover -s tests -v
```

Replay [EvalMath](https://github.com/MoralityLabAI/EvalMath/blob/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power/scripts/preflight.py) with `python preflight.py --pilot FILE --strict --report --out REPORT`. The prior study's input-pilot.json and calibration-pilot.json reproduce prior-input.json and prior-calibration.json. The new input-pilot.json and shuffle-pilot.json reproduce the corresponding preflight files. All four strict runs exited 2. The shuffle contrast lacked sealed confirmation and the input contrast had no positive signal. These are statistical gates only.

## Verification and file meanings

The first sampler filtered pairs after generation and exhausted its dense draw allowance before fitting. Its partial bank was discarded. The final generator restricted swaps before drawing the bank. A first import-order error stopped execution before any fit. It was fixed and the trainer was run from scratch. The initial successful trainer hash was `fe77e020d43b76bf68d39602217701a8ede81ce627881a83eabe074b7a530096`. Whitespace around imports changed before the complete replay via the pinned runner. Both executions produced identical stage files, 88 loss logs, 352 snapshots, 88 prediction archives and score files. No trained fit was excluded.

- `receipts/seeds.csv` contains 616 model-panel records, including the three early long-panel checkpoints. `scores.csv` aggregates the eight seeds. Complete requires the full set in all three views. Trace requires every intermediate set too. Questions has denominator 4n and bits has denominator 24n. Read counts all first-choice row hits across views, layers and sources. Invariant compares every predicted bit under two encodings. Joint requires a complete terminal pass under both. Exam totals appear only on the final long rows.
- `diagnostic.csv` contains 704 post-result records. Shared = 1 adds the common component. Center = 1 centers and normalizes. Confidence is mean softmax probability at the correct address on the first read. Accuracy measures the argmax.
- `audit.py` independently reconstructs Boolean reachability from the physical arrays by exact dot-product lookup. It reevaluates every checkpoint with NumPy, including the exam at step 320, and checks every forecast and address against PyTorch. [Audit counts](receipts/audit.json) include 10,745,856 membership bits and 10,137,600 row selections with zero discrepancies. Three BPD and 45 Distillfall tests passed locally. New hardware or dependency versions may change floating-point results.
- `receipts/run.sha256` pins the local weights and generated predictions in the offline archive. From the archive's data directory use `sha256sum -c ../BPD/mechinterp/bpd/experiments/random_key_rlt03/receipts/run.sha256`. Weights stay out of version control.
