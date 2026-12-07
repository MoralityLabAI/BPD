# v1: shared-parameter BPD

This directory names the existing BPD method as the tournament baseline.
Its implementation remains in [mechinterp/bpd](../mechinterp/bpd/README.md).
The baseline snapshot is commit
`6a7eca333f635c79b0f25f74d51c46c2fab9ea38`.

The [manifest](manifest.json) locks the engine files with SHA-256. It also
records the existing experiment directories. Published study names, source
paths, receipt hashes and cohort instructions retain their original meaning.
The [experiment index](EXPERIMENT_INDEX.md) groups the earlier work by where
it can inform the new methods.

## Python entry point

```python
from v1 import load_legacy

bpd = load_legacy()
config = bpd.BPDConfig(c_per_module={"proj": 8}, n_passes=4)
```

`from v1 import BPDConfig` also resolves to the existing class. Loading the
engine requires the repository's `neural` dependencies. Importing `v1` alone
works in the NumPy-only reference environment.

The existing runners remain available through their original paths:

| Runner | Scope |
|---|---|
| [run_trm_bpd.py](../mechinterp/bpd/scripts/run_trm_bpd.py) | TRM decomposition and editing |
| [run_looped_chase_bpd.py](../mechinterp/bpd/scripts/run_looped_chase_bpd.py) | Recurrent pointer chase |
| [bench_unrolled_vs_tied.py](../mechinterp/bpd/scripts/bench_unrolled_vs_tied.py) | Shared and unrolled components |

## Tournament status

The engine exists and has its own archived tests and studies. Admission to
the new tournament requires an adapter that exports its predictions under
the common receipt contract. That adapter is pending. Archived scores stay
attached to their original protocols.

The older [v3 directory](../mechinterp/bpd/v3/README.md) contains the
FLOOR-01 / BASIS-01 studies. Its historical label is independent of the new
four-family naming scheme. The same applies to earlier files with `v2` in
their receipt names and to `bpd_lean_curriculum_v2`.
