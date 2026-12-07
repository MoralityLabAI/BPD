# CIM-01 standalone replay supplement

The initial bundle is pinned at [f2ff4a3a](https://github.com/MoralityLabAI/BPD/tree/f2ff4a3aefcfff9024c2def25cbe1fd239fed668/research/workstreams/fusion-and-runtime/cim_01_residency). No original file or receipt changed.

Verified independently in the CPU-only Linux container with Node v22.16.0. Git CLI could not resolve github.com (network DNS blocked in this environment); the source was retrieved via the GitHub connector and reconstructed byte-for-byte locally. The SHA-256 check on the retrieved source passed before execution. Command: `node cim.mjs > receipt.json`. The output SHA-256 equals the original manifest and all 2,016 arms, 2,548 exhaustive reference checks, and seven hand checks replayed exactly. Wall time 0.48 s, peak RSS 51,712 KiB, a single host run (not hardware latency evidence).

- Source SHA-256: `a555a4f2e3aba0fc9314ec1d4d71269a101b3fd00f1215f6a9212e74b81080bf`
- Receipt SHA-256: `b6380d0363d4b37bb9c96fa716ce17c34922d7f9326120232f9ff987625e511d`
- Native model inference: never run. Hosted/repository-wide CI: not run here. No protected data or accelerator use.
