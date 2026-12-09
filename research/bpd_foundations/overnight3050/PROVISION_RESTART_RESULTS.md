# Provisioning restart: thermal stop and partial inputs

The user explicitly requested local provisioning and resumption under the
same resource limits. The [restart registration](PROVISION_RESTART_REGISTRATION.md)
fixed the new bounded session, named the two public model revisions, and
kept the existing 82 C stop and other resource limits.

The selected Qwen/Qwen3-Embedding-0.6B files were downloaded from official
revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. The downloader checked
each selected file against the publisher's Git or LFS hash; all eight passed,
including model.safetensors SHA-256
`0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`.
The 1,207,486,594 bytes are local checkpoint inputs, not committed artifacts.
The exact local inventory and source receipt are in
`receipts/provision_restart/qwen/`. The CPU-supervised transfer exited 0;
maximum sampled temperature was 79 C.
The inventory hash in that receipt refers to the original Windows bytes;
the committed inventory is their verified CRLF-to-LF Git normalization.

An isolated workspace runtime was installed with Transformers 4.57.6 and
Diffusers 0.35.2, using the existing PyTorch 2.10.0+cu128 environment. In an
offline, CUDA-hidden process it successfully imported the pinned Theta source
and Qwen3 model class. This is an import check only: neither checkpoint was
loaded and no model parity or scientific evaluation occurred. The package
install and import logs and resource receipts are retained.

Theta-200M revision `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` was being
downloaded in bounded ranges. Its genuine `preprocessing/lape_index.json`
was completely received and verified against the publisher LFS SHA-256
`b654ac413a57ae8324119bc1677ed066efb83c6dc8bc9f43325d25a91784d535`.
The model weights and LAPE tensor store were not downloaded. The transfer
had voluntarily paused at 78 C, waiting for 74 C, but the sensor continued
upward and the external supervisor stopped its child at **82 C** after
283.047 seconds. The child exited 15; no GPU memory was in use. All telemetry
and the verified index were preserved. No further model or scientific compute
was started after the thermal stop.

An attempted lightweight tokenizer check before the stop failed with
`KeyError: PROVISION_ROOT` because the invocation omitted that environment
variable; it did not tokenize any input. Inspection of the verified tokenizer
files suggests its postprocessor appends `<|endoftext|>` while the configured
EOS token is `<|im_end|>`. The existing collector guard compares its last
token against the configured EOS. This potential mismatch needs a real
tokenizer check and, if confirmed, a source-reviewed guard amendment before
any parity or held-out LAPE run. It is not an embedding or model result.

After cooling and a separately initiated bounded continuation, complete and
verify the remaining named Theta files, check the actual tokenizer behavior,
prepare and independently audit the family-disjoint metadata, then run the
registered parity and scientific gates. The stopped Dory pilot's original
no-restart rule remains in force. No checkpoint weights, protected data or
credentials are committed.
