# Inky Mini checkpoint at the December 5 operator stop

The local RTX 5080 Laptop GPU ran from 08:44:50 to 10:17:05 Taipei. The operator requested an early stop. The run saved 69 new updates in 92 minutes and 16 seconds, bringing the total to 70 of 96 registered optimizer updates. A CPU audit produced byte-identical results from the working directory and a separate local backup. The three fits share the same ordered curriculum of 32 training worlds. [Update timestamps](window.json) · [Checkpoint audit](checkpoint.json) · [Starting checkpoint](../travel_pause/checkpoint.json)

| Seed | Completed updates | First 8 updates, seconds | Largest BPD angle from SVD at step 32 | Largest reconstruction-only angle at step 32 | Max clean-logit difference at saved factor checks |
|---:|---:|---:|---:|---:|---:|
| 151, primary | 32/32 | 617.3 | 0.683° | 2.643° | 0 at steps 0, 8, 32 |
| 163 | 32/32 | 551.0 | 1.139° | 2.643° | 0 at steps 0, 8, 32 |
| 167 | 6/32 | Pending | Pending | Pending | 0 at step 0 |

The angles compare the eight-dimensional input subspaces of the layer 17 query projection with their initial SVD subspace. The parity check compares the clean final vocabulary logits with dense inference on the registered fit prompt. The 96-world pilot remains unscored. At shutdown there were zero frozen readout selections, zero pilot captures and zero per-family comparisons. The readout gain over SVD and full affine and the intermediate-supervision gate both remain unresolved. [Endpoint and controls](../PROTOCOL.md)

| Saved artifact | SHA-256 |
|---|---|
| Seed 151 optimizer restart | `9692f3c86db11974a2c9f52b391ffb3d6225416f13640200e4ce456032bcd224` |
| Seed 163 optimizer restart | `9cec15210b6cde9ce6d3abe2c7ce9a0465b1102ef600705d5af999098310d65c` |
| Seed 167 optimizer restart | `e6289fab98273d7a4b75f526c8f506c6bfa04942b24150dd9a5a6481abafeac3` |
| CPU audit JSON | `f5692570b70e14923a817d466fe3c0dc1b3348625670fe89e01edfe2adde27ee` |
| Allocation and update timestamps JSON | `fd1410b2dc2edc3a6a683e3a297caf5401d445b91a71eedbe099695279800859` |

To reproduce the audit from the operator workspace, run the following with the native PyTorch environment. It checks both completed seed receipts, factor snapshots, the registered root order, optimizer moments, adversarial state, random-generator state and fit/tuning capture hashes. The restart files and model tensors are retained in operator storage.

```powershell
python -B outputs/BPD-CL-01/mechinterp/bpd/experiments/bpd_cl_01/native_pilot/analysis/audit_pause.py work/bpd-cl01-native work/cl01-stop-recheck.json
Get-FileHash -Algorithm SHA256 work/cl01-stop-recheck.json
```

For a future GPU slot, the registered runner skips the two finished fits and resumes seed 167 at update 7. It needs 26 more optimizer updates before tuning the readouts and scoring the pilot. [Operator commands](../RUN.md) · [Original local model and tokenizer paths](../travel_pause/README.md)
