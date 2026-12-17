# Complete archive publication

The full 29-member synthetic receipt archive is now in this research directory as [KCCL08_full_receipts.tar.gz](KCCL08_full_receipts.tar.gz). Its exact Git blob matches the locally verified archive: `f86abab1df8a99fe3961355938501571dfc9766c`. SHA-256: `2df5836d676da481823cba18c7fc630a73e7d66d112547948c9382fedaf4a88c` (669,305 bytes).

This resolves the original binary transfer blocker recorded in the immutable README report and archived provenance. The original report and archive are preserved byte-for-byte; the current ARCHIVE.json supersedes only the earlier publication-status statement. Direct container DNS to GitHub remains unavailable. The authorized connector accepted an exact base64 transfer of the archive.

To audit, from this directory:

    sha256sum KCCL08_full_receipts.tar.gz
    mkdir -p unpacked
    tar -xzf KCCL08_full_receipts.tar.gz -C unpacked
    cd unpacked
    python audit_published.py
    python summarize.py
    python preflight.py --pilot pilot.json --strict --report --out preflight.json

Expected strict preflight exit is 2 (heldout_unsealed); this is the registered development gate and does not authorize confirmation. Local full replay of all 64 roots was byte-identical across all five receipt shards. Hosted CI, repository-wide tests, native TRM training and scientific confirmation remain unrun.
