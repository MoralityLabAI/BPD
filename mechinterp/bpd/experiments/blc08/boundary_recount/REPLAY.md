# Replay the archived boundary recount

This bundle reproduces the CPU-only recount reviewed in local commit
`d972d9ac80a89cdf7bb51f2790312aed69ab95c8` against the BLC-07 and BLC-08
archives present at campaign commit `bf5bbc657e4d51b2c787533cb9874c15c6733308`.
The [manifest](manifest.json) pins the archive paths, commit and SHA-256
values. The publication output includes scores, counts, costs, verified
boundary nodes, and archived cell and graph hashes. Provider payloads,
response text, and provider request IDs are omitted.

Use Python 3.11 or later and run from the BPD repository root. The recount
checks both archive hashes and reads only archived development receipts.
The commands use the CPU and perform zero model calls.

```sh
bundle=mechinterp/bpd/experiments/blc08/boundary_recount
replay=$(mktemp)
env -u TINKER_API_KEY python "$bundle/recount_boundaries.py" --out "$replay"
cmp "$replay" "$bundle/boundary_recount.json"
rm "$replay"

(cd "$bundle" && env -u TINKER_API_KEY python -m unittest -v test_recount_boundaries)
(cd "$bundle/.." && env -u TINKER_API_KEY python -m unittest -v test_run)
```

To verify the input archive and published bundle hashes, run from the
repository root.

```sh
python - <<'PY'
import hashlib
import json
from pathlib import Path

bundle = Path("mechinterp/bpd/experiments/blc08/boundary_recount")
manifest = json.loads((bundle / "manifest.json").read_text())
files = {item["path"]: item["sha256"] for item in manifest["inputs"]}
files.update(manifest["replay_dependencies_sha256"])
files.update({str(bundle / name): digest for name, digest in manifest["artifacts_sha256"].items()})
for name, expected in files.items():
    actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {name}")
    print(f"{name} OK")
PY
```

The [handoff](BOUNDARY_HANDOFF.md) reports the negative aggregate comparison
and both cap-limited compact wins. It presents the data as development
evidence about external boundary states.
