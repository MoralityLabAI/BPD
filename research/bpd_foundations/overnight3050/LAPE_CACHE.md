# LAPE bridge controls and native tensor caches

The availability statements at the end describe the earlier engineering
run; see [README.md](README.md) for later provisioned-checkpoint results.

The bridge now saves the fit-only ridge map, the shuffled-correspondence ridge
map and the family-weighted fit-target mean alongside its alignment report.
`cache_lape.py` converts the collector's custom small-Qwen vectors into
normalized FP32 per-tensor PyTorch dictionaries for direct small-Qwen,
translated ridge, shuffled-correspondence ridge and mean controls. It also
creates a deterministic within-family shuffled-key control when a family has
at least two tensors. A singleton family's shuffled-key control is explicitly
unavailable; it is never replaced by the original vector.

The cache checks collector, metadata, parity, checkpoint/store manifest,
paired-data and bridge hashes; replays the fit and family-balanced scores;
and checks the exact floating-tensor keys and shapes against one supplied
native state dictionary per custom family. Output uses numbered directories
and a receipt maps them back to the original family names. If the observed
alignment gate fails, translated vectors are marked diagnostic only.
Passing that gate does not itself establish architecture provenance, Theta
compatibility, or behavioral improvement. The fit/dev family identities and
their original sources still require an independent architecture-provenance
audit; arbitrary labels are not evidence.

After the genuine collector completes and the metadata provenance has been
audited, use fresh directories:

```text
python -m research.bpd_foundations.overnight3050.lape_bridge --input PAIRS.npz --out BRIDGE_DIR
python -m research.bpd_foundations.overnight3050.cache_lape --metadata LAYERS.json --family-provenance FAMILY_PROVENANCE.json --collector-receipt COLLECTOR/receipt.json --pairs COLLECTOR/pairs.npz --custom COLLECTOR/custom.npz --bridge-dir BRIDGE_DIR --qwen-manifest QWEN_SHA.json --store-manifest STORE_SHA.json --parity-receipt PARITY/report.json --state rlt RLT_STATE.pt RLT_STATE_SHA256 --state trm TRM_STATE.pt TRM_STATE_SHA256 --out CACHE_DIR
```

The `--state` family names must exactly match the custom metadata families. Supply each independently recorded lowercase SHA-256; the state is checked before loading.
Each file must be a raw, locally authorized state dictionary loadable with
`torch.load(..., weights_only=True)`; nested checkpoints must first be
converted under an approved, hash-recorded workflow. Non-floating or empty
state entries do not need LAPE vectors. Run the cache under the registered
CPU resource watchdog; it loads no pretrained model and performs no download.

Synthetic end-to-end tests use a known rotation, three model schemas, an
unmatchable singleton control, a deliberately failed alignment gate, and
tampered inputs. Those tests establish the file and guard path only. No real
Qwen embeddings, target store, translator score or native cache was produced
while the required approved assets were unavailable.
