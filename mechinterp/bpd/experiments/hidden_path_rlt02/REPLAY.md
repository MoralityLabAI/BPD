# Reproduce hidden paths 02

Use the BPD checkout containing this directory, its sibling studies and the Distillfall snapshot `ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0` provided in the study archive. The source bases were BPD `4f554f84d7088407e1c25fc5067632db4e61dfa1` and Distillfall `a2727407b30103bc1fec8fc866595d866309644e`. The [input lock](receipts/lock.json) covers both readers, scoring, task code, the frozen protocol, the two upstream BPD modules and original gym, graphs, exam, archive and measurement manifest. The manifest pins the full captures. Verify the source and receipts with `sha256sum -c SHA256SUMS` inside this folder. The study ZIP also has its own SHA-256 inventory including all local student arrays and forecasts.

## Offline reproduction

On an x86-64 CPU use Python 3.12.14, NumPy 2.5.5 and PyTorch 2.10.0+cpu. Define BPD and DF as the absolute repo paths and DATA as a fresh output directory. The training command runs both the independent controls and the teacher arms. The original operator started the 32 controls while the capture was in progress using the same code, then passed that directory as `--controls`. Omit this flag to train everything from scratch. A small timing or hardware difference can change floating point results.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/hidden_path_rlt02"
mkdir "$DATA"
cp "$BP/../matched_path_rlt01/receipts/exam.json" "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
cp -R "$DF/runs/hidden-path-rlt-02/teacher" "$DATA/"
python "$BP/branch_gym.py" "$DATA/bank"
cd "$DF"
python -m gym.hidden_paths --bpd "$BP" --data "$DATA" --out "$DATA/run" \
  --lock "$BP/receipts/lock.json" --lock-sha 9700bf5c2ab9eb9b61ebcdd75a100c2b2d8104a56db36ce589e55c93baa284c2 --workers 3
python "$BP/audit.py" "$DATA" "$DATA/run"
python "$BP/explore.py" "$DATA" "$DATA/run" "$DATA/graphs.html"
for name in scores.csv seeds.csv single.csv effects.json input-pilot.json shuffle-pilot.json
do
  cmp "$DATA/run/predictions/$name" "$BP/receipts/$name"
done
cmp "$DATA/run/stage/summary.json" "$BP/receipts/teacher.json"
(cd "$BP" && python -m unittest -v test_hidden)
python -m unittest discover -s tests -v
```

The local teacher was captured with the optional [Distillfall instrument](https://github.com/patrickdugan/Distillfall/blob/ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0/docs/HIDDEN_PATHS.md). Its raw weights and all model checkpoints stay out of version control. The [BLC-07 inputs](../blc07/hosted_results/README.md) consist of the same 48 train-only verified InkyMini forward, causal and nuisance answers as study 01. Their traces and final answers are independently recomputed. They are two-layer singleton paths. The old reader provides the schedule and archive validation. No previously trained student initializes these runs. The [structured GRADER-01 exam](../matched_path_rlt01/receipts/exam.json) is the development exercise used in the first study.

## Evidence and audit

[EvalMath 6410885](https://github.com/MoralityLabAI/EvalMath/blob/641088594873f15eb01d3880449c56867b6d788a/skills/evalmath-mechinterp-power/scripts/preflight.py) consumed four public development files. Run `python preflight.py --pilot FILE --strict --report --out REPORT` on receipts/historical.json and each of calibration-pilot.json, input-pilot.json and shuffle-pilot.json. Compare with the corresponding preflight JSON files. All four returned strict exit 2. Historical planning reproduces the previous experiment's end-to-end patch versus input effects. It is separate from the new experiment. The 64 calibration tables were checked before fitting controls. The two six-layer pilot files are computed from the new measurements and are for planning only.

- `seeds.csv` has 80 fits × 3 panels. The final columns for exam and local addresses repeat across the three panels. Count these only once per fit.
- `scores.csv` sums over eight seeds. For n families the denominators are n for complete terminal sets, trace, individual views and both query pairs, 4n for questions and 24n for terminal bits. Each seed has 72 exam families, 288 individual questions and eight initial attention addresses. Address accuracy measures the argmax of the first read on each source ID. The trace and terminal controls have already taken 80 graph steps at their first address snapshot.
- `single.csv` follows one deterministic path per graph by taking the smallest destination. At most one node can be returned. This is an intentionally restricted comparator.
- `effects.json` gives paired marginal graph bootstrap intervals and two-sided sign results with Holm adjustment for the two planned comparisons. Repeated graphs across conditions, steps and seeds are never additional independent units.
- `audit.py` reconstructs all reachable sets using Boolean matrix propagation. It separately reimplements the learned reader in NumPy and checks every predicted binary set, including all exam layers, checkpoint identities, summaries and primary effects. `explore.py` writes an offline HTML viewer with the three exposed panels and forecast masks.

The run used four CPU equivalents and 16 GiB memory. No hosted teacher calls, remote training, GPU, hosted CI, sealed evaluation or model promotion were part of the experiment.
