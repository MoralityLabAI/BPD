# SR-03: controlled extraneous load and recurrent repair

Stacked on [SR-02](https://github.com/MoralityLabAI/BPD/tree/6b2caf24d5770b0ad48faf1638d1b6584b6316d4/mechinterp/bpd/experiments/sr02_marginal_loop_value). Synthetic CPU development instrument only. The absolute signed load decoder is a proposed proxy, not a reproduction of the published ELS. No native traces or checkpoints were accessed.

## Model and controls

Ground truth is the sign of five summed terms. Clean and distracted variants share all semantic terms, noise and background. In an orthogonal 24D state with evidence m, anchor a and nuisance n, recurrence is m'=0.45m+0.55a+c*n; n'=0.55n; a'=a. Coupling c=0.5 or c=0 (decoupled control); initial m=a+noise+c*n. Visits 17/29/41 are synthetic labels for initial/first/second pass. Each fixture has 64 train and 80 development pseudorandom worlds of 32 cases each, conditional on a fixed system. Ridge lambda 8 is fit only on train visit-29 clean/distracted states with signed nuisance target. Absolute decoder score measures load. Public signed/absolute margin predicts next-pass correctness delta; augmented ridge adds current absolute load. Report root-mean squared-error gain. No future features.

Intervention at visit 29: subtract sign-adjusted unit decoder direction with 1% state-norm displacement; apply identical final pass. Primary: learned vs analytical normalized mean signed clean/distracted displacement from training, oriented by current-state projection centered on training clean mean. Controls: no-op, reverse, eight fixed random unit vectors with learned sign, and privileged true nuisance axis (descriptive). Clean and decoupled controls. Eleven nonprivileged comparisons including primary, no-op, reverse, eight random; privileged axis is a separate descriptive diagnostic. Gate: +8pp over analytical, no-op and all random arms. Physical dose, radius, scalar readout replay and repair/corruption accounting audited. No native full-head parity here. All intervals are marginal world-bootstrap diagnostics. No confirmation set has been generated; heldout_sealed=false in preflight specs. Native roots/comparisons/dose zero; native sham floor and power unavailable. No GPU spend.

## Replay and evidence

```sh
node load.mjs --selftest > replay.json
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot results/PILOT_coupled.json --strict
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot results/PILOT_decoupled.json --strict
```

Direct V8 source execution passed eleven assertions. Node CLI/hosted CI not run. Official Python planner source blob 0ff062f76f5534d9f18425f986ae3e750397f50c; skill blob c1c60a502e0e512b77387056da4e1036c68b09dc. The strict planner input specs are supplied; native causal preflight cannot run without native data. Packed receipts retain each case's three natural correctness bits and all final intervention bits, encoded as natural:arms for clean|distracted, ordered by armOrder. Root load sums and MSE gain, fitted parameters and matched sham deltas included. All input states regenerable from source/seed; no external inputs. No protected data or confirmation release. Native SR-04 must satisfy registered EvalMath gate on actual effects and physically matched sham data, not these synthetic rows.

Synthetic summary:
```json
{
  "coupled": {
    "accuracy": [
      0.62421875,
      0.552734375,
      0.585546875
    ],
    "clean_accuracy": [
      0.91875,
      0.96875,
      0.983984375
    ],
    "load": [
      0.8975433478854656,
      0.6311338772320563,
      0.40899111061351634
    ],
    "clean_load": [
      0.024812023734439727,
      0.01122110313871457,
      0.0051661868995225724
    ],
    "learned": {
      "accuracy": 0.58671875,
      "repair": 0.001171875,
      "corruption": 0
    },
    "analytical": {
      "accuracy": 0.58828125,
      "repair": 0.002734375,
      "corruption": 0
    },
    "noop": {
      "accuracy": 0.585546875,
      "repair": 0,
      "corruption": 0
    },
    "best_random": 0.585546875,
    "contrast_analytic": {
      "mean": -0.0015625,
      "interval": [
        -0.003515625,
        -0.000390625
      ]
    },
    "contrast_noop": {
      "mean": 0.001171875,
      "interval": [
        0,
        0.002734375
      ]
    },
    "pairLoad": [
      1,
      1,
      1
    ],
    "repairMSE": {
      "mean": 0.000040966866840549536,
      "interval": [
        -0.00006024836032604135,
        0.00013980172559479947
      ]
    },
    "alignment": {
      "learned_nuisance": 0.8662178609630494,
      "analytical_nuisance": 0.6043864813742319,
      "learned_analytical": 0.8066007165967961
    },
    "doseError": 5.204170427930421e-17,
    "radiusError": 0.009639009867217996,
    "worstSham": 0.03125,
    "screen": false
  },
  "decoupled": {
    "accuracy": [
      0.910546875,
      0.9625,
      0.98203125
    ],
    "clean_accuracy": [
      0.910546875,
      0.9625,
      0.98203125
    ],
    "load": [
      1.136671161658855,
      0.6251660566917134,
      0.34383823892855536
    ],
    "clean_load": [
      0.0002126211832379375,
      0.00021267943857494718,
      0.00021271083568962225
    ],
    "learned": {
      "accuracy": 0.98203125,
      "repair": 0,
      "corruption": 0
    },
    "analytical": {
      "accuracy": 0.98203125,
      "repair": 0,
      "corruption": 0
    },
    "noop": {
      "accuracy": 0.98203125,
      "repair": 0,
      "corruption": 0
    },
    "best_random": 0.9828125,
    "contrast_analytic": {
      "mean": 0,
      "interval": [
        0,
        0
      ]
    },
    "contrast_noop": {
      "mean": 0,
      "interval": [
        0,
        0
      ]
    },
    "pairLoad": [
      1,
      1,
      1
    ],
    "repairMSE": {
      "mean": 3.6387131047100953e-7,
      "interval": [
        -2.7591804212356854e-7,
        0.0000010141206803832504
      ]
    },
    "alignment": {
      "learned_nuisance": 0.9999978861595482,
      "analytical_nuisance": 1.0000000000000002,
      "learned_analytical": 0.9999978861595482
    },
    "doseError": 5.0306980803327406e-17,
    "radiusError": 0.00893670780924527,
    "worstSham": 0.03125,
    "screen": false
  }
}
```
