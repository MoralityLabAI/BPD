# MD-02 Algebra Gym

CPU-only finite-group composition tasks for recurrence and manifold distillation. The evaluator and reference require Python and NumPy. Optional token training uses CPU PyTorch.

| Domain | Operation | Supplied coordinates |
| --- | --- | --- |
| C23 | Addition modulo 23 | Unit circle |
| XOR4 | Four-bit XOR | Sign vector |
| D11 | Ordered rotation/reflection composition | Flattened 2x2 orthogonal matrix |

The reference transfer domains are C29, C31, and D13. Reversal orbits are assigned to one split; training paths contain only training transitions; development paths exclude every confirmation transition. Confirmation examples contain at least one confirmation transition. Check both final accuracy and complete-trace accuracy at lengths 2, 4, 8, 16, 32. The fitted bilinear model propagates continuous states without snapping to the codebook; the token model uses discrete symbol feedback. Its hidden recurrence depth is measured separately.

## Install and test (Linux/WSL)

From the repository root:

```sh
cd Manifold/gym
python -m pip install -e .
python -m unittest discover -s tests -p test_environment.py -v
python -m unittest discover -s tests -p test_independent_audit.py -v
python -m unittest discover -s tests -p test_adapter.py -v
```

The campaign runners use the Unix resource module for peak RSS; use Linux or WSL for these runners.

## Reproduce the historical finite-reference qualification

```sh
python -m algebra_gym freeze --output runs/local-check --steps 1280 --seeds 5
python -m algebra_gym qualify --campaign runs/local-check > runs/local-check/qualification.log
python scripts/check_results.py --campaign runs/local-check
```

The freeze records the source, settings and all 15 split manifests. Use a new output directory for any new freeze. This is a replay of a public synthetic qualification; the split names in this package do not designate any protected BPD confirmation cohort.

## External candidates and procedural training exports

```sh
python -m algebra_gym export --campaign runs/local-check --output runs/train-export --partition train
python -m algebra_gym export --campaign runs/local-check --output runs/dev-export --partition dev
python -m algebra_gym predict --tasks runs/dev-export/tasks.jsonl --output runs/dev-predictions.jsonl --reference exact
python -m algebra_gym score --export runs/dev-export --predictions runs/dev-predictions.jsonl
```

Give external candidates only tasks.jsonl. Keep manifest.json and references.jsonl with the evaluator. The scorer demands exactly one integer prediction per ID and reconstructs all reference records. Only train exports contain generic verified procedural records; these require an explicit importer for other projects.

```python
from algebra_gym.groups import make_group
from algebra_gym.splits import make_split
from algebra_gym.adapters import MD02Env

group = make_group("dihedral", 11)
env = MD02Env(group, make_split(group, seed=20261203), partition="train")
observation, info = env.reset(seed=9)
# candidate(observation) must return a single valid integer state ID.
# observation, reward, terminated, truncated, info = env.step(candidate(observation))
```

## Optional token-track historical replay

Install CPU torch with its official CPU wheel index, then run the complete tests:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
```

The original 105-fit configuration used five initialization seeds, 1,280 updates, seven arms, and the three base groups. The original source exposes train and confirm as separate CLI stages. Training must freeze all fits before evaluation. A replay of previously exposed outcomes provides no new independent scientific evidence. Before a new research campaign, follow BPD's root AGENTS.md and EvalMath preflight.

```sh
python -m algebra_gym train --campaign runs/local-check --workers 4
python -m algebra_gym confirm --campaign runs/local-check > runs/local-check/token-confirmation.log
```

## Historical result

See [qualification.json](results/qualification.json) and [provenance](PROVENANCE.md). All 15 supplied-coordinate fits passed; all 105 learned-token fits failed. No native model or causal BPD mechanism was established. Keep source, raw evidence and aggregate verdicts distinguishable. Checkpoints and answer-bearing exports from the original campaign are kept in the original archive outside this source-only port. Deterministic generation allows exact evaluation records to be regenerated. A future protected test requires new custody and authorization.
