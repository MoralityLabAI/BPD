# JINN-VILLAGE-BPD-01: Recurrent Weightprint Atlas & Causal Preference Sculpting

Dissects frozen local Jinn village recurrent modules (`Dual-LDT-06 ValueStudent`, `JINN-GYM-02 router_trm`, `HB02 NativeLoopedJinnLDT`, and static additive `JinnHead` baselines) using weight-tied `TiedComponentLinear` BPD instrumentation, exact `32×32` GRU Jacobians, JVP/VJP sketches, counterfactual factorization on fresh discovery roots, a 64-root causal tournament with pinned EvalMath v2 preflight, and paired Stage A / Stage F village rollouts on local RTX 5080 `Qwen3-4B` under `vramorama`.

- [Registration](REGISTRATION.md) · [registration.json](registration.json)
- [Results Report](RESULTS.md)
- [Weightprint Atlas Schema](schemas/weightprint_atlas_v1.schema.json)
- [Interactive Offline HTML Weightprint Explorer](results/jinn_village_weightprint_explorer.html)
- [SHA256 Manifest](SHA256SUMS.txt)

## Quick CPU Verification

```bash
python -m pytest mechinterp/bpd/experiments/jinn_village_bpd01/tests/test_jinn_village_bpd01.py -v
```

No pretrained checkpoints, private prompts, hidden seeds, or raw resident conversations are committed to Git. All historical sealed partitions remain untouched.
