# Qwen LAPE collection prerequisites

Availability statements below describe the earlier engineering run; see
[README.md](README.md) for later provisioned-checkpoint results.

The original collector's CUDA path accepted any nonempty lease string. It
now requires an inherited ID matched to the live VRAMorama ledger, and it
checks the pinned tokenizer's attended terminal token at the last position. The Qwen model
and Theta preprocessing store each require an exact local SHA-256 inventory.
No real model has been loaded or evaluated by this change.

Before collection, freeze the architecture-disjoint metadata manifest and
run `qwen_parity.py` under an actual 3 GiB lease and external watchdog.
It selects the first 16 sorted fit-family strings without using scores,
compares the same last-token normalized 512-prefix embeddings from CPU FP32
and CUDA FP16, and binds its receipt to the metadata, model inventory and
parity source. CUDA collection requires every cosine >=.995 and finite
outputs. If GPU comparison fails after a finite CPU result, its receipt
permits CPU FP32 collection only. A thermal or process stop with no receipt
does not establish parity or authorize a collection. Do not use a receipt
from a different manifest, checkpoint or source.

The [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
describes last-token pooling and normalization. Its
[tokenizer revision 97b0c61](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json)
describes its automatic `<|endoftext|>` terminal token (ID 151643), which is
also the pad token. The separately configured conversation EOS is `<|im_end|>`
(ID 151645). A real-tokenizer audit confirmed the terminal token is attended.
The collector checks both token identities and requires the final position's
attention mask to be one; it refuses a different behavior rather than silently
substituting vectors. See `QWEN_TOKENIZER_AMENDMENT.md`.

After preparing the approved local files and an externally supervised lease,
the amended command shapes are:

```text
python -m research.bpd_foundations.overnight3050.qwen_parity --manifest LAYERS.json --qwen LOCAL_QWEN --qwen-manifest QWEN_SHA.json --vramorama VRAMORAMA_EXE --lease-id ACTUAL_LEASE --out PARITY_OUT
python -m research.bpd_foundations.overnight3050.collect_pairs --manifest LAYERS.json --family-provenance FAMILY_PROVENANCE.json --qwen LOCAL_QWEN --qwen-manifest QWEN_SHA.json --store LOCAL_THETA_PREPROCESSING --store-manifest STORE_SHA.json --parity-receipt PARITY_OUT/report.json --device cuda --vramorama VRAMORAMA_EXE --lease-id ACTUAL_LEASE --batch 2 --out PAIRS_OUT
```

The parity process must exit and release its lease before the collection
process acquires its own fresh lease. If CUDA parity fails but leaves a finite
CPU receipt, select `--device cpu` for the collector and retain the failure.
The command examples in the original protocol predate these extra guards.
See `ARCHITECTURE_PROVENANCE.md` for the separate family-evidence contract.

The genuine Theta preprocessing store, approved local checkpoints, upstream
Theta runtime, 16-prompt parity and architecture-provenance manifest were
not available during this run. These code guards and synthetic unit tests
do not establish model compatibility or a useful translator.
