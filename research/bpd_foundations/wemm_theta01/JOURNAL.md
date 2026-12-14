# Journal

## 2026-12-14 — G0, partial

Located BPD checkout at e738b09ec2862f085e8b0ea93ca10c4df8860cba and read its AGENTS.md. Created an isolated sparse clone and branch research/wemm-theta-01. Inspected prior Theta and native Qwen LAPE work. Resolved upstream source and model revision IDs. Measured initial GPU, WSL and disk availability. Q8 download was deliberately not started because the physical backing volume had less free space than the language file alone. No checkpoint inference, throughput sweep, functional experiment or four-hour compute campaign was run.

At user request, ran `wsl -d Ubuntu-24.04 -u root -- fstrim -v /`; it printed `/: 411.2 GiB (441552433152 bytes) trimmed`. D: remained at 37,153,198,080 free bytes and the sparse VHD allocation remained approximately 663,875,878,912 bytes. Windows DiskPart was attempted from a non-administrator session but produced no verifiable compaction; no success is claimed. The user was given the administrator offline compaction procedure. Recheck actual space and filesystem before proceeding.
