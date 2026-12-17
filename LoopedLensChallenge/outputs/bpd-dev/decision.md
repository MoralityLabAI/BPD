# Inkling BPD development decision

**Retain accepted submission `20261204T034750-fd39d045`.** The unchanged incumbent scored 25/72 in a fresh NDIF run and 24/72 in the earlier run. The three highest BPD-specific results tied the fresh incumbent. Each gained two roots and lost two. The code-only singleton coda and the ordinary shared affine L3 lens reached 27/72. Two extra passes equal 2.78 percentage points, below the five-point promotion threshold. The previously tested full-sequence coda scored 32/72 on development, then missed its frozen comparison thresholds. This round used the 72 development roots only. [Fresh incumbent receipt](fresh-incumbent.json) · [Earlier decision](../decision.md)

| Frozen method | Six adapted visits alone | Six adapted + four native visits | Wins / losses / ties against fresh incumbent |
|---|---:|---:|---|
| BPD L4, shared linear correction | 0 | 24 | 1 / 2 / 69 |
| BPD L5, pass-specific linear correction | 1 | 25 | 2 / 2 / 68 |
| BPD L6, pass-specific quadratic features | 1 | 25 | 2 / 2 / 68 |
| BPD acquisition round one | 1 | 25 | 2 / 2 / 68 |
| BPD acquisition round two | 0 | 24 | 1 / 2 / 69 |
| Native logit lens on the same schedule | 5 | 24 | 1 / 2 / 69 |
| Ordinary shared affine L3 | 4 | 27 | 4 / 2 / 66 |
| Code-only singleton coda L1 | 13 | 27 | 3 / 1 / 68 |

All counts are out of 72. The four late native visits alone passed 24 roots. BPD L5, L6 and acquisition round one each added one pass to that schedule with no losses. For L1, the paired two-sided exact p-value against the fresh incumbent was 0.625. Two incumbent outcomes improved and one regressed across its two runs. These results use the organizer's local string matcher. The organizer uses a semantic judge for the public leaderboard. [Paired root outcomes](paired.jsonl) · [All 23 frozen readouts, singleton coda, controls, families and ties](scores.json)

## Which contenders qualify as lenses

The five BPD-specific methods above have frozen Inkling readouts. Each maps one 2,304-wide residual entering one actual layer visit at the designated token into vocabulary scores. Each was evaluated with its original coefficients. The four TRM tournament families (v1, v2, v2b and v2c) predict the effects of teacher-model interventions and supply no corresponding frozen Inkling vocabulary decoder. The SQUID query replacements and read-edge deletion arms change model computation and measure downstream behavior. The singleton L1 coda is a separate weight-free method in the Inkling ladder. [Eligibility and provenance](eligibility.md) · [Organizer readout rules](https://ndif.us/looped-lens-challenge/#rule-clarifications)

NDIF supplied the six early visit states and four native late readouts for the trained cohort in 65.89 seconds. The five BPD-specific transforms and the verified local Inkling normalization and vocabulary head then ran one activation at a time on the RTX 5080. The 2,160 full-vocabulary outputs were finite. A batched replay and an alternative fixed tie order gave the same five ten-visit development scores. The full trained packages were not served end to end on NDIF. Their exact frozen weight files were available locally, and public Hub hosting and MIT release terms remain unverified. The singleton coda ran end to end on NDIF. Its raw top-ten IDs and its packaged decoded-string filter produced identical pass/fail outcomes on all 72 roots. [Standalone GPU receipt](standalone-ids-receipt.json) · [NDIF singleton package and receipts](singleton-l1.md)

The matched native late readouts differed between NDIF sessions. Replacing the singleton run's four late readouts with the trained cohort's four late readouts yielded the same 27/72. The accepted incumbent remains the official entry. [Accepted submission directory](../submission/) · [Server acceptance](../server-status.json)
