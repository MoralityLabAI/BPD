# Full-sequence coda with a frozen BPD readout

The L5 and L6 recipes add one probability mixture at each of visits 17, 29 and 41. Both component lenses use the state from that visit and report on the same designated token position. Each component applies float32 softmax over text token IDs 0 through 200057. The recipe averages the two distributions in float32 and returns the ten highest-scoring tokens. Coda readouts at visits 12, 24 and 36 and native logit readouts at visits 42, 44, 46 and 47 follow the byte-verified 32/72 development entry. The organizer allows native coda attention and same-visit, same-position probability ensembles. [Official clarifications](https://ndif.us/looped-lens-challenge/#rule-clarifications)

| Frozen layer-17 recipe | Safetensors bytes | Weight SHA-256 |
|---|---:|---|
| L5 | 323,216 | `c3e6342431f65ace70b28b8f938c9999a431b14d63676cb1c80a2c5980714ab0` |
| L6 | 544,744 | `f0d20890e744eab9992ba38d6f921825d207c90df6b0eeaa4a99e2902b2e105a` |

The cold local audit checked 216 captured residuals per recipe against the frozen transforms. It ran each entry through a simulated NDIF request and checked identical direct readouts, exact mixed token rankings and the weight checksum. The audit includes the archived coda source, frozen layer-17 file and individual tensor hashes. [Audit](audit.json)

The builder requires an authorized Hugging Face model repository, immutable commit, and filename for the matching weight payload to emit a host-bound ZIP. It compiles the entry locally and neither publishes nor downloads files. No authorized host was configured for these recipes, so live NDIF execution is unverified. A separate export option emits the exact stage-only safetensors file when needed. Preserve the archived Apache 2.0 checkpoint attribution and license with that derived payload. [Builder](build.py) | [Readout](hybrid.py) | [Cold audit source](check.py)
