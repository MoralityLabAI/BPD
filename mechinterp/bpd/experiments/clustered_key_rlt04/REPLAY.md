# Replaying clustered keys 04

Use this BPD checkout with [Distillfall 6b52c5e](https://github.com/patrickdugan/Distillfall/tree/6b52c5e9097656d22e63bfbd8a4bbe5ca0962dc4). Both use the research/clustered-key-rlt-04 branch. Source parents were BPD `27e45022db17de4800428df86ae39cc745d12ea9` and Distillfall `9f7a897ea41fff6b90c8587510142776252e8eb1`. The reference run used Python 3.12.14, PyTorch 2.10.0+cpu, NumPy 2.5.5, x86-64 Linux, four CPU equivalents and 16 GiB RAM. No external inference, hosted training, GPU, CI, sealed data, model promotion or merge was used.

## Inputs and pinned checks

[The inventory](receipts/lock.json) covers the protocol, source files, original exam and 24 final study 03 readers. The runner also verifies all input weights against [study 03 hashes](../random_key_rlt03/receipts/run.sha256). MODELS can point to the current archive's data/base, the study 03 archive's data/models or the analogous output from [retraining study 03](https://github.com/patrickdugan/Distillfall/blob/9f7a897ea41fff6b90c8587510142776252e8eb1/docs/RANDOM_KEYS.md). Exact array files are required. Do not silently substitute a numerically similar checkpoint. The study ZIP carries the new arrays and all files needed for offline replay.

Set BPD, DF, MODELS and OUT to absolute paths, with OUT a new directory. Then run the following commands.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/clustered_key_rlt04"
(cd "$BP" && sha256sum -c SHA256SUMS && python -m unittest -v test_cluster)
cd "$DF"
python -m gym.clustered_keys --bpd "$BP" --models "$MODELS" \
  --exam "$BP/../matched_path_rlt01/receipts/exam.json" \
  --lock "$BP/receipts/lock.json" --out "$OUT" --workers 3 \
  --sha bc6a618154c07baf65a1c41e2ea7e007ce160f0852710465fec11489d6280b87
(cd "$OUT" && sha256sum -c "$BP/receipts/run.sha256")
python "$BP/audit04.py" "$OUT" "$OUT/recheck.json"
cmp "$OUT/recheck.json" "$BP/receipts/audit.json"
python -m unittest discover -s tests -v
```

## Interpretation of receipts

- The [protocol](PROTOCOL.md) was hashed before the fits. Study 04 replays 02 and 03 bank generation to exclude the earlier graphs. It reuses the matched sampler with 04 seeds. Each weight file in base is frozen. Each of the 24 controls JSON files records the four learned coefficients, scalar parameter, training-mean gain and both loss histories. Gain is 1 + 15 sigmoid(w₀ − ln 14 + w₁·gap + w₂·entropy + w₃·visit). Entropy is divided by ln 8. The scalar drops the last three terms. The controllers share batches and base weights and their gradients are separate.
- [Seeds](receipts/seeds.csv) gives 1,200 reader, panel and setting rows. [Totals](receipts/scores.csv) sums case counts and averages masses, gains and within-fit standard deviations equally over seeds. The hard selector has no finite gain parameter. Its correct-row mass equals its hit rate. Each mode has n families, 4n binary questions and 24n terminal bits. First and last hits have denominator reads. Each visit's mass is measured at the physically correct key. The [exam](receipts/exam.csv) records 72 families and 288 questions per seed. Missing links in the public GRADER exercise go to a sink. The four associated variants share a key assignment.
- The per-model result archives pack eight membership bits into bytes with the low bit indicating vertex 0. Each ordinary array has axes family, view, depth and packed byte. Views are base, flip and off. Exam arrays have axes question, depth and packed byte. [Run hashes](receipts/run.sha256) cover the models, fits, graphs, exam, raw decisions and all tabular results.
- The first scorer invocation stopped before producing any predictions. An import and lint cleanup had removed the assignment recording adaptive gains for the two rotations. Restoring that assignment fixed the empty gain list. The superseded script digest was `7799252edb74077287e9087cc9f977183f6f12d7cee82f28681758a9b6701d07`. A regression test checks exact reassignment of each realized gain. No reader or controller was discarded or selected. A fresh pipeline replay reproduced all files byte for byte.
- The initial strict NumPy equality check failed on two membership bits. The [expanded audit](receipts/audit.json) preserves every discrepancy and reruns the affected examples in PyTorch. The extreme roll5 patch reader at seed 137 disagreed at vertex 7 after layer five on the original and off-path views of family index 16. The absolute logits were below 0.000015. The extreme roll1 input reader at seed 311 had a last-visit near tie between slots 6 and 3, separated by about 0.00000048. The published values use the original PyTorch outputs. All complete-family and trace pass indicators agree. The audit reports numerical differences explicitly, and the comparison with the saved audit is part of replay. Hard-rank counts were a descriptive analysis after scoring, using the exact active frontier at the start of each layer.
- [EvalMath 6410885](https://github.com/MoralityLabAI/EvalMath/blob/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power/scripts/preflight.py) was run on the previous study's input and shuffle pilots before this design. Run `python preflight.py --pilot FILE --report --strict --out REPORT` with study 03's input-pilot.json and shuffle-pilot.json to reproduce prior-input.json and prior-shuffle.json. Use the current scalar-pilot.json and roll-pilot.json for scalar-preflight.json and roll-preflight.json. All four strict runs exited 2. No sealed sample was opened. The two primary comparisons use exactly 128 development units and two alternatives. All other analyses are descriptive.
