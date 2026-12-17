# Architecture-family provenance contract

The availability statement at the end describes the earlier engineering
run. The later frozen family evidence is in
`receipts/family_translation_input/`.

The paired split must not rely on arbitrary key prefixes. Before collection,
place a provenance JSON file and its local, shareable source evidence in one
directory. Each metadata family needs one unique canonical architecture ID,
one split, a pinned GitHub or Hugging Face source URL and revision, a local
copy of the referenced evidence with its SHA-256, an audited tensor-schema
JSON with its SHA-256, and the auditor identity. For example:

```json
{
  "schema_version": 1,
  "metadata_sha256": "<SHA-256 of LAYERS.json>",
  "families": [{
    "family": "example-family",
    "split": "fit",
    "architecture_id": "canonical-architecture-id",
    "auditor": "name-or-audit-receipt",
    "source_url": "https://github.com/owner/repo/blob/<40-hex-commit>/path",
    "source_revision": "<40-hex-commit>",
    "source_file": "evidence/source.txt",
    "source_sha256": "<SHA-256 of source.txt>",
    "tensor_manifest": "evidence/tensors.json",
    "tensor_manifest_sha256": "<SHA-256 of tensors.json>"
  }]
}
```

The tensor-schema file has the form
`{"schema_version":1,"architecture_id":"canonical-architecture-id",
"tensors":[{"key":"layer.weight","shape":[4,64]}]}`.
List every selected key/shape for the family. The validator checks metadata
binding, complete family coverage, unique architecture IDs across splits,
pinned source URLs, local source and schema hashes, and tensor membership.
It refuses paths outside the provenance directory. It does not independently
prove that an auditor chose the right canonical architecture identity, that
the source URL serves the local bytes, or that the schema was faithfully
derived from that source. Those are explicit source-review tasks and their
receipts must be retained before interpreting a family-heldout score.

The same provenance file is bound into the collector receipt and rechecked
before generating native tensor caches. A Qwen parity smoke or retrieval
index does not use the Theta target store and does not certify architecture
families. No genuine family manifest, model/store or heldout result was
available during this run.
