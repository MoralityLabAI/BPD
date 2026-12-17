# LENS-CAT-NATIVE-01 execution record

The Cloud run stopped at native resource and checkpoint admission. It had zero visible CUDA devices, no `nvidia-smi`, no local pinned packed shard or dense snapshot, and no pinned tokenizer. The local Python had CPU PyTorch 2.15.0, Transformers 5.26.0 and no `psutil`. The final preflight recorded 15,758,770,176 bytes of host and cgroup headroom. Native forward/backward counts were both zero. Peak native RAM/VRAM, parity, finite differences and rollback are unmeasured. This is an availability block ahead of packed-expert backward execution. [Pinned implementation and source record](LENS_NATIVE_GYM.md)

## Measured hosted behavior

The exact free `thinkingmachines/Inkling-2-Mini:peft:65536:free` alias completed six requests on three separate engineering roots. All six passed their oracle with a normal stop. Permutation and Boolean affine each passed one forward and one inverse query. Relay Audit chose inspection and, when supplied the exact measurement, submitted the code accepted by the goal-conditioned secret-ending oracle. The two Relay requests were separate stateless calls with the same registered root. The receipts record 915 prompt and 4,446 completion tokens, 0 USD incremental paid spend, and exact response IDs. These checks qualify the hosted prompts as a small engineering readout. Native competence, native tokenizer alignment and actual visit behavior remain unmeasured.

## Source and stage custody

The entry point reuses the TRN08 GPU supervisor and packed direct reader from #256 and the hash-locked LoopedTransformers checkpoint module. It uses one FP32 rank-four LoRA at `model.layers.17.self_attn.q_proj.linear`, with the same two parameter leaves at visits 17, 29 and 41. Full native calls disable the KV cache. The instrument compares the official full vocabulary logits with the trunk/head path and with zero-adapter logits. It checks the VJP through the resident frozen packed expert, checkpoints actual layers with their sequence-wide arguments and message carriers, compares complete recorded site arguments and replay outputs, and tests a three-point finite-difference ladder. CUDA allocation and reservation peaks come from the worker, and process-tree RSS and device usage come from the TRN08 supervisor. The CUDA allocator cap is 12 GiB with 2 GiB of starting headroom. Finite-difference trials require two resolved pairs within 25% of the full-tape directional derivative. Both adapter leaves and CPU/CUDA RNG are checked after rollback. The reference uses the pinned checkpoint on the same native path and exposes any packed backward failure before proposing a replacement implementation.

The generated curriculum has 88 grouped development roots, plus three hosted-only engineering roots. The independent units are operator libraries or normalized Relay payoff regimes. Relabelings, initial states, forward/inverse queries, direct prefix queries, and Relay counterfactuals stay inside one root. Discovery, lens training, calibration, loop update, final development, and combined retention/long/held-grammar counts are 16, 16, 8, 16, 16, and 16. The combined pool has four long permutation, eight Boolean affine, and four Relay roots. Each file has a private digest. Native context-sensitive one-token label and prompt-length matching must pass before capture. The saved exact traces and admissible state sets establish task labels, with the physical visit alignment left for discovery captures.

Both lens fits, map qualification, gradient utility, loop retraining, and the alternating feedback round are blocked behind native admission. There are zero new fitted lens checkpoints or native evaluation tables. The historical TRN08 atlas failed its semantic/effect entry gate. Historical LENS-CAT CI reached the terminal ceiling or tied the task-only comparator at short budgets. Its 1.6595% and 2.7724% figures are triangle bounds on initial weighted auxiliary-gradient norms. [CI results](LENS_RETRAIN_RESULTS.md) · [TRN09 gate](TRN09_ENTRY_GATE.md)

## Prospective utility registration

For an eligible checkpoint, measure task, forward-lens, reversible-lens and shuffled-credit gradients separately at the same tied adapter state. Use exact chain and edge pullbacks from `lens_adjoint.py` after replay and semantic alignment qualification. A cross-prompt consistency loss differentiates through both clean members. For admissible sets, minimize negative log mass. Fit matched forward and reversible translators with the common full-vocabulary CE target, shared frozen native head, initialization, samples, and optimizer budget. BPD–SAE and independently seeded random-source maps enter only together after TRN09 qualification.

Register auxiliary ratios 0.1 and 0.3, coefficient cap 10, and reject auxiliary norms below `max(1e-8, 1e-4 * ||g_task||)`. Report actual achieved ratios, signed dot products, cosine, orthogonal norm and per-visit contributions. Match each candidate with task-only and shuffled controls using the realized Frobenius norm of `(B + ΔB)(A + ΔA) - BA`. Use radius fractions 0.25, 0.5 and 1 of the prospective task-only calibration step. Restore exact adapter bytes, optimizer and RNG state for every finite trial, and verify cache state. Admission uses the smallest registered radius with at least 0.02 nat mean terminal NLL improvement over both task-only and shuffled credit on calibration roots and no exact correct-count loss on calibration or separate retention. The native final endpoint is lens-free exact correctness with a five-point meaningful-effect floor. Freeze checkpoints at 0, 1, 2, 4, 8 and 16 updates before scoring.

Run the EvalMath planner on actual paired development-root effects and independently measured matched shams. The reviewed skill is Git blob `c1c60a502e0e512b77387056da4e1036c68b09dc`, and the planner is `0ff062f76f5534d9f18425f986ae3e750397f50c` at EvalMath commit `3c9afc089d4e3ef57b876d19952a270fe44944dc`. This run has no eligible native effects or shams for the planner and no confirmation result. Repeated visits, renders and SGD trials remain nested in root.

## Reproduction

From `tournament/storyworld_sae`, choose empty private output paths. The optional metadata directory contains the official pinned config, index and tokenizer when the local dense snapshot lives separately. The checkpoint source argument points to the pinned LoopedTransformers `research_gym/inkling_routing_01/checkpoint.py` blob `1d3757cbc2f837fa8462f9c31137e9679c4d7cb7`.

```sh
python -m phase2.lens_native_semantics --out "$PRIVATE/curriculum"
python -m phase2.lens_native_hosted --curriculum "$PRIVATE/curriculum" --out "$PRIVATE/hosted.jsonl"
python -m phase2.lens_native_qualify --out "$PRIVATE/native-qualification" \
  --checkpoint-source "$CHECKPOINT_SOURCE" --weights "$PACKED_SHARD" \
  --snapshot "$DENSE_SNAPSHOT" --metadata "$OFFICIAL_METADATA"
python "$EVALMATH/skills/evalmath-mechinterp-power/scripts/preflight.py" \
  --pilot "$PRIVATE/actual-native-pilot.json" --strict --out "$PRIVATE/evalmath.json"
```

The final command requires independently measured native development inputs. In an environment without the native prerequisites, the qualification command writes `qualification.json` and exits 2 before launching the GPU supervisor. All raw responses, task seeds, GPU logs and checkpoints stay outside Git.
