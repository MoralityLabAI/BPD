# BAE-01 Resource Qualification Receipt

- **Timestamp (UTC):** `2026-12-24T21:52:52.641085+00:00`
- **Qualification Verdict:** `PASS — QUALIFIED FOR VRAMORAMA BF16 PILOT`
- **Checkpoint:** Frozen BF16 `Rhine-AI/basil-1b` (`P2 R5^4 C7`, 29 executed blocks/pass)
- **Safetensors SHA-256:** `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` (matches expected: `True`)
- **Config SHA-256:** `5092b9e905c428d40bd3decf76ee5f214ee2fab266b2e9613ec82405ad40dacc`
- **Exact Tier-I Output Norm `||W_out||_{2->inf}`:** `1.882632`

## 1. Host & GPU Queue Qualification

| Resource | Measured | Gate | Status |
| --- | ---: | ---: | :---: |
| Host RAM available | `17.32 GB` / `47.12 GB` | `>= 6.0 GB` | `PASS` |
| Disk `C:` free | `16.82 GB` | `>= 5.0 GB` | `PASS` |
| Disk `D:` free | `21.18 GB` | `>= 5.0 GB` | `PASS` |
| GPU power status | `NVIDIA GeForce RTX 5080 Laptop GPU: drawing 110 W at 94% use; enforced limit 110 W, default limit 80 W: ok` | Not power-capped | `PASS` |
| CPU BF16 load RSS / time | `3.24 GB` / `13.85 s` | Fits in RAM | `PASS` |
| Estimated BF16 GPU peak VRAM | `2902 MiB` | Lease `3800 MiB` | `PASS` |

## 2. Exact 6-Site Zero-Distortion Identity Replay Parity (CPU BF16)

Verifies that passing the unperturbed clean hidden state into `replay_from_site` reproduces the full clean forward logits and next recurrent visit state to `< 1e-4` (zero schedule-index, KV-cache, `DiagonalWrite`, or `s0_noise` bugs):

| Site | Max Logit `L_inf` | Max TV | Max Coda Diff | Max Next-Visit Diff | Pass |
| --- | ---: | ---: | ---: | ---: | :---: |
| `prelude` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |
| `core_v0` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |
| `core_v1` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |
| `core_v2` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |
| `core_v3` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |
| `coda` | `0.0` | `0.0` | `0.0` | `0.0` | `PASS` |

## 3. Fresh Task Split Manifest (Zero Content/Root Overlap Verified)

| Split | Items | Independent Roots | Arith / Logic / Storyworld | SHA-256 (prefix) |
| --- | ---: | ---: | :---: | --- |
| `qual` | `18` | `15` | `6 / 6 / 6` | `7342e6b09957e0cd` |
| `train` | `108` | `90` | `36 / 36 / 36` | `ab3844c0a867f3d8` |
| `cal` | `72` | `60` | `24 / 24 / 24` | `d5a22801f431b479` |
| `dev` | `72` | `60` | `24 / 24 / 24` | `914a5600a24d7155` |
| `sealed_confirm` | `144` | `120` | `48 / 48 / 48` | `e7ce39e202f415bb` |

## 4. VRAMorama Queuing Command

```powershell
vramorama run --vram 3800M --owner bae01-pilot --max-commit 92 --guard-power 60 --restart 3 -- <python_cmd>
```
