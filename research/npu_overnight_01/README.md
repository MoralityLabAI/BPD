# NPU-OVERNIGHT-01: CentiBeige x NanBeholder Corpus Foundry + DataGoblin Qualification

Unattended AMD Ryzen AI XDNA2 NPU campaign (`0 MiB` discrete GPU VRAM, `$0.00` paid compute, `0` sealed reserve reads, `>= 2.0 GB` RAM headroom) running a weighted 75%/25% NPU service-time dispatcher:

- **Track A (75%)**: Frozen `Nanbeige/Nanbeige4.3-3B @ 1839e48b` Centipede (`P0 R22^2 C0 + InterLoopRMSNorm`) streaming `68 B/visit` BPD #474 (`f199d47a`) wire shards with genuine verifier-bound BPD #477 (`b981a860`) `pos_scalar` EBR interventions + matched vanilla controls across 6 environments, emitting a 50M `P2(R6)^2 C2` NanBeholder pretraining manifest.
- **Track B (25%)**: Matched natural-decoding qualification of latest banked DataGoblin post-training checkpoint (`aleph_sft_scale_04_v2_h100_final.safetensors`) vs its direct parent (`aleph_sft_scale_03_muon_final.safetensors`) and H100 BF16 reference receipts across terminal, annotation, custody, MRMB, accounting, and retention suites.
