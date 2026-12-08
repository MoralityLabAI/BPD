# SR-04: downstream sensitivity and fixed-dose reachability

Registration was committed before development execution at e53840587c7371303edb449e8eb593bda3b05ca8. Stacked on SR-03; synthetic CPU fixed-model development only. No native checkpoint, activation, or BPD implementation was run. The exact rank-four nuisance subspace is supplied by construction to every subspace arm; this deliberately isolates geometry, not feature learning.

## Controlled system

Ground truth is the sign of five summed generated terms. Clean and distracted states share the evidence m, anchor a, and orthogonal background; distraction adds four nuisance coordinates n. One downstream pass has scalar margin F(h)=0.45m+0.55a+c(a) dot tanh(n). Coefficients c and their derivatives are fixed in source; decoupled fixture sets c=0. The projected nuisance gradient is c(a) elementwise multiplied by 1-tanh(n)^2. All arms can compute the current state, exact downstream margin, gradient and model-derived clean-proxy margin F(h-P_Q h); no task labels at decision time. Synthetic nuisance span and clean proxy are favorable assumptions requiring native validation. 80 independent pseudorandom generator worlds per fixture, each 64 cases; conditional on one fixed toy model. Both clean/distracted groups share each case. No train split since no fitted parameters; no development tuning or confirmation data.

## Primary and controls

At radius r=0.01*||h||, weighted removal is -r*normalize(|P_Q grad F| elementwise n) in the Q basis; unweighted removes n directly. Strong comparator is -r*sign(F(h)-F(h-P_Q h))*normalize(P_Q grad F). Cauchy-Schwarz proves this is the first-order optimal signed margin-bias descent at equal dose in the supplied nuisance span. The full gradient diagnostic has a larger admissible subspace. Eight random rank-one directions lie in the same rank-four nuisance span, with equal delivered norm and bias orientation. Reverse and no-op also retained. Degenerate gradient or zero nuisance uses a fixed deterministic fallback to preserve dose; this can perturb clean states and is disclosed. Record accuracy, repair, corruption and absolute deviation from the model-derived clean-proxy margin. Primary +8pp scientific threshold over projected gradient. Comparisons: 13 alternatives in each of two distracted fixtures, 26 total for planning; clean arms descriptive. Four paired random-vs-random sham contrasts per world for the pilot. Marginal root bootstrap intervals only. Physical dose, scalar parity, finite-difference gradient, and linear-optimality checks included; no native full-head parity.

## Exact mathematical ceiling

For any nuisance-only displacement d with ||d||<=r, since tanh is 1-Lipschitz, |F(h+d)-F(h)|<=r*||c(a)||. Thus an incorrect case whose |F(h)| exceeds this bound cannot be repaired by any policy in this fixed span at this dose. Count potentially reachable wrong cases (including boundary tolerance); initial correctness plus that count is an upper bound on final accuracy, even for an oracle policy. This bound is conditional on this model/span, and does not cover full-gradient, multiple passes or larger doses. Numerical checks verify no out-of-bound flips, and Cauchy-Schwarz linear optimality; theorem follows from elementary inequalities, no formal Lean proof.

## Replay

```sh
node sensitivity.mjs --selftest > replay.json
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot results/PILOT_coupled.json --strict
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot results/PILOT_decoupled.json --strict
```

Direct V8 execution passed 15 assertions; Node wrapper and hosted CI not run. All outcomes and root bias sums in compact case receipts; arm order in receipt, case encoding clean|distracted, each arm bit string followed by ':' and reachability bit. Source inputs generated deterministically from seeds. Strict preflight inputs supplied; heldout_sealed=false because no confirmation population is generated. Native root count, comparisons and physical dose zero; native sham floor and power unavailable; no GPU spend. Git blob manifest for all files. Exact planner execution status recorded separately.

Summary:

```json
{
  "coupled": {
    "metrics": {
      "clean": {
        "arms": {
          "noop": {
            "accuracy": 0.9486328125,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 9.107968825989185e-17
          },
          "unweighted": {
            "accuracy": 0.950390625,
            "repair": 0.0029296875,
            "corruption": 0.001171875,
            "mean_abs_bias": 0.0066594161882750965
          },
          "weighted": {
            "accuracy": 0.950390625,
            "repair": 0.0029296875,
            "corruption": 0.001171875,
            "mean_abs_bias": 0.0066594161882750965
          },
          "projected_gradient": {
            "accuracy": 0.9498046875,
            "repair": 0.0029296875,
            "corruption": 0.0017578125,
            "mean_abs_bias": 0.008519659859381353
          },
          "reverse_weighted": {
            "accuracy": 0.9478515625,
            "repair": 0.0015625,
            "corruption": 0.00234375,
            "mean_abs_bias": 0.0066594161882750705
          },
          "full_gradient": {
            "accuracy": 0.9498046875,
            "repair": 0.0033203125,
            "corruption": 0.0021484375,
            "mean_abs_bias": 0.010179730345338808
          },
          "sham_0": {
            "accuracy": 0.949609375,
            "repair": 0.0013671875,
            "corruption": 0.000390625,
            "mean_abs_bias": 0.0031245821549835116
          },
          "sham_1": {
            "accuracy": 0.948828125,
            "repair": 0.0005859375,
            "corruption": 0.000390625,
            "mean_abs_bias": 0.0019424293407597926
          },
          "sham_2": {
            "accuracy": 0.9486328125,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 0.0006874001169577123
          },
          "sham_3": {
            "accuracy": 0.94765625,
            "repair": 0.0009765625,
            "corruption": 0.001953125,
            "mean_abs_bias": 0.004644295752576929
          },
          "sham_4": {
            "accuracy": 0.9478515625,
            "repair": 0.0017578125,
            "corruption": 0.0025390625,
            "mean_abs_bias": 0.007384435532918264
          },
          "sham_5": {
            "accuracy": 0.948828125,
            "repair": 0.0001953125,
            "corruption": 0,
            "mean_abs_bias": 0.0011853750007592835
          },
          "sham_6": {
            "accuracy": 0.9478515625,
            "repair": 0.0015625,
            "corruption": 0.00234375,
            "mean_abs_bias": 0.006307655819056217
          },
          "sham_7": {
            "accuracy": 0.949609375,
            "repair": 0.0013671875,
            "corruption": 0.000390625,
            "mean_abs_bias": 0.003361139339898252
          }
        },
        "reachable_wrong_fraction": 0.005078125,
        "accuracy_ceiling": 0.9537109375,
        "max_gain_vs_projected_gradient": 0.00390625
      },
      "distracted": {
        "arms": {
          "noop": {
            "accuracy": 0.656640625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 0.594502780253843
          },
          "unweighted": {
            "accuracy": 0.6587890625,
            "repair": 0.00234375,
            "corruption": 0.0001953125,
            "mean_abs_bias": 0.5911064220226566
          },
          "weighted": {
            "accuracy": 0.657421875,
            "repair": 0.0021484375,
            "corruption": 0.0013671875,
            "mean_abs_bias": 0.5889428279957476
          },
          "projected_gradient": {
            "accuracy": 0.6623046875,
            "repair": 0.0056640625,
            "corruption": 0,
            "mean_abs_bias": 0.5821215317324926
          },
          "reverse_weighted": {
            "accuracy": 0.65703125,
            "repair": 0.0015625,
            "corruption": 0.001171875,
            "mean_abs_bias": 0.5999734900321431
          },
          "full_gradient": {
            "accuracy": 0.66484375,
            "repair": 0.008203125,
            "corruption": 0,
            "mean_abs_bias": 0.5754345136216557
          },
          "sham_0": {
            "accuracy": 0.659375,
            "repair": 0.002734375,
            "corruption": 0,
            "mean_abs_bias": 0.5901987500718312
          },
          "sham_1": {
            "accuracy": 0.65546875,
            "repair": 0.000390625,
            "corruption": 0.0015625,
            "mean_abs_bias": 0.5971647782502293
          },
          "sham_2": {
            "accuracy": 0.6568359375,
            "repair": 0.00078125,
            "corruption": 0.0005859375,
            "mean_abs_bias": 0.593590196530336
          },
          "sham_3": {
            "accuracy": 0.653125,
            "repair": 0.0001953125,
            "corruption": 0.0037109375,
            "mean_abs_bias": 0.6009442197231076
          },
          "sham_4": {
            "accuracy": 0.6521484375,
            "repair": 0.000390625,
            "corruption": 0.0048828125,
            "mean_abs_bias": 0.604686051447504
          },
          "sham_5": {
            "accuracy": 0.6576171875,
            "repair": 0.001171875,
            "corruption": 0.0001953125,
            "mean_abs_bias": 0.592873264519843
          },
          "sham_6": {
            "accuracy": 0.65234375,
            "repair": 0.0001953125,
            "corruption": 0.0044921875,
            "mean_abs_bias": 0.6032129284295557
          },
          "sham_7": {
            "accuracy": 0.6591796875,
            "repair": 0.0025390625,
            "corruption": 0,
            "mean_abs_bias": 0.589808374327448
          }
        },
        "reachable_wrong_fraction": 0.0091796875,
        "accuracy_ceiling": 0.6658203125,
        "max_gain_vs_projected_gradient": 0.003515624999999911
      }
    },
    "contrasts": {
      "noop": {
        "mean": 0.00078125,
        "interval": [
          -0.0009765625,
          0.0029296875
        ]
      },
      "unweighted": {
        "mean": -0.0013671875,
        "interval": [
          -0.002734375,
          0
        ]
      },
      "projected_gradient": {
        "mean": -0.0048828125,
        "interval": [
          -0.006640625,
          -0.003125
        ]
      },
      "reverse_weighted": {
        "mean": 0.000390625,
        "interval": [
          -0.0017578125,
          0.002734375
        ]
      },
      "full_gradient": {
        "mean": -0.007421875,
        "interval": [
          -0.009765625,
          -0.005078125
        ]
      },
      "sham_0": {
        "mean": -0.001953125,
        "interval": [
          -0.0037109375,
          -0.000390625
        ]
      },
      "sham_1": {
        "mean": 0.001953125,
        "interval": [
          0.0001953125,
          0.00390625
        ]
      },
      "sham_2": {
        "mean": 0.0005859375,
        "interval": [
          -0.0013671875,
          0.002734375
        ]
      },
      "sham_3": {
        "mean": 0.004296875,
        "interval": [
          0.0025390625,
          0.0064453125
        ]
      },
      "sham_4": {
        "mean": 0.0052734375,
        "interval": [
          0.003125,
          0.0078125
        ]
      },
      "sham_5": {
        "mean": -0.0001953125,
        "interval": [
          -0.001953125,
          0.0017578125
        ]
      },
      "sham_6": {
        "mean": 0.005078125,
        "interval": [
          0.0029296875,
          0.007421875
        ]
      },
      "sham_7": {
        "mean": -0.0017578125,
        "interval": [
          -0.0037109375,
          0.0001953125
        ]
      }
    },
    "sham_floor_max": 0.03125,
    "screen": false,
    "checks": {
      "doseError": 4.683753385137379e-17,
      "subspaceError": 2.0002563385517408e-16,
      "radiusError": 0.009879793440377815,
      "gradientError": 4.053180013841029e-11,
      "proxyError": 1.5543122344752192e-15,
      "optError": 0,
      "reachViolations": 0,
      "parityError": 0
    }
  },
  "decoupled": {
    "metrics": {
      "clean": {
        "arms": {
          "noop": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 0
          },
          "unweighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.1366548045058266e-17
          },
          "weighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.1366548045058266e-17
          },
          "projected_gradient": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.1366548045058266e-17
          },
          "reverse_weighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.2514023578703664e-17
          },
          "full_gradient": {
            "accuracy": 0.94765625,
            "repair": 0.0015625,
            "corruption": 0.0033203125,
            "mean_abs_bias": 0.005534802016962782
          },
          "sham_0": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.399150314859934e-17
          },
          "sham_1": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.466489434166651e-17
          },
          "sham_2": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.4447969203874686e-17
          },
          "sham_3": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.374700708837439e-17
          },
          "sham_4": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.3958977083424776e-17
          },
          "sham_5": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.538322063258552e-17
          },
          "sham_6": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.485238508454125e-17
          },
          "sham_7": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 4.3986082137736914e-17
          }
        },
        "reachable_wrong_fraction": 0,
        "accuracy_ceiling": 0.9494140625,
        "max_gain_vs_projected_gradient": 0
      },
      "distracted": {
        "arms": {
          "noop": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 0
          },
          "unweighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.774095173689431e-17
          },
          "weighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.774095173689431e-17
          },
          "projected_gradient": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.44243942319201e-17
          },
          "reverse_weighted": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.823472959349622e-17
          },
          "full_gradient": {
            "accuracy": 0.9458984375,
            "repair": 0.0048828125,
            "corruption": 0.0083984375,
            "mean_abs_bias": 0.014103061731544084
          },
          "sham_0": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.846046387393949e-17
          },
          "sham_1": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.861148984843492e-17
          },
          "sham_2": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.652393479827934e-17
          },
          "sham_3": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.761245683879584e-17
          },
          "sham_4": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.751047407194642e-17
          },
          "sham_5": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.642644130605037e-17
          },
          "sham_6": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.798756537948741e-17
          },
          "sham_7": {
            "accuracy": 0.9494140625,
            "repair": 0,
            "corruption": 0,
            "mean_abs_bias": 6.765912835418955e-17
          }
        },
        "reachable_wrong_fraction": 0,
        "accuracy_ceiling": 0.9494140625,
        "max_gain_vs_projected_gradient": 0
      }
    },
    "contrasts": {
      "noop": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "unweighted": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "projected_gradient": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "reverse_weighted": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "full_gradient": {
        "mean": 0.003515625,
        "interval": [
          0.0005859375,
          0.0064453125
        ]
      },
      "sham_0": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_1": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_2": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_3": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_4": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_5": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_6": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      },
      "sham_7": {
        "mean": 0,
        "interval": [
          0,
          0
        ]
      }
    },
    "sham_floor_max": 0,
    "screen": false,
    "checks": {
      "doseError": 4.85722573273506e-17,
      "subspaceError": 1.970152571331674e-16,
      "radiusError": 0.009930522430858346,
      "gradientError": 2.1366575175818525e-11,
      "proxyError": 8.881784197001252e-16,
      "optError": 5.100087019371813e-16,
      "reachViolations": 0,
      "parityError": 0
    }
  }
}
```
