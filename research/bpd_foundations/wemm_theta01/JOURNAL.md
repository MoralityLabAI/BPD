# Journal

## 2026-12-14 — G0, partial

Located BPD checkout at e738b09ec2862f085e8b0ea93ca10c4df8860cba and read its AGENTS.md. Created an isolated sparse clone and branch research/wemm-theta-01. Inspected prior Theta and native Qwen LAPE work. Resolved upstream source and model revision IDs. Measured initial GPU, WSL and disk availability. Q8 download was deliberately not started because the physical backing volume had less free space than the language file alone. No checkpoint inference, throughput sweep, functional experiment or four-hour compute campaign was run.

At user request, ran `wsl -d Ubuntu-24.04 -u root -- fstrim -v /`; it printed `/: 411.2 GiB (441552433152 bytes) trimmed`. D: remained at 37,153,198,080 free bytes and the sparse VHD allocation remained approximately 663,875,878,912 bytes. Windows DiskPart was attempted from a non-administrator session but produced no verifiable compaction; no success is claimed. The user was given the administrator offline compaction procedure. Recheck actual space and filesystem before proceeding.

## 2026-12-14 — storage follow-up and new stop

User authorized deletion of a local Harrier model after a private upload. Recomputed its local SHA-256, verified it against the remote committed object, then removed only that exact file. D: free space rose to 53,650,239,488 bytes. Resolved official Q8 and mmproj size and SHA-256 from the pinned model metadata; inspected official native and hybrid source paths and existing CUDA tooling. A guarded download was attempted but stopped before creating the destination or starting any transfer because Ubuntu returned EROFS. Kernel logs show an ext4 directory checksum error, aborted journal and read-only remount; Windows D: reports NTFS Scan Needed. An unprivileged online `chkdsk D: /scan` failed with access denied. No filesystem repair or model transfer has been run. Administrator scan result remains pending. The four-hour inference campaign has not started.
