# Provisioning continuation under the amended thermal limit

After the original 82 C stop, the user explicitly set an 87 C stop and asked
to continue. The [amendment](THERMAL_87_AMENDMENT.md) records the reported
hardware thresholds and preserves every other resource and scientific gate.

The resumed transfer completed all six selected files of official
weightspacelabs/theta-200M revision `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5`.
Every file matched the publisher's Git or LFS hash, including Theta weights
SHA-256 `b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc`
and genuine LAPE tensor store SHA-256
`cec11468762c75ee42fb50ecc1a275e3705b546671613ec472113d44dc173178`.
The transfer completed in 516.235 seconds, with peak sampled temperature
84 C, and left 2,610,539,427 bytes of SHA-locked checkpoint inputs locally.
Publisher inventory, local manifests, source and telemetry are in
`receipts/provision_restart/`; the weights remain outside Git.

Together with the previously verified Qwen files and isolated runtime, this
resolves the local provisioning blocker. The real tokenizer revealed and
resolved a pre-inference guard mismatch, documented in
`QWEN_TOKENIZER_AMENDMENT.md`; sixteen guard and cache tests passed. Import
and tokenizer checks alone do not establish actual model parity or scientific
results. Family-provenance, real parity, geometry and behavioral gates remain
separate requirements.
