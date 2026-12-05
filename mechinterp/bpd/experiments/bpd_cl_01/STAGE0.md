# Inkling-2-Mini dense cap replay

Raising the greedy generation cap from 384 to 1,536 tokens recovered **161 verified solves and lost zero** on the same 768 worlds. Dense Inkling-2-Mini rose from **564/768 (73.44%) to 725/768 (94.40%)**, a gain of 20.96 percentage points. SQUID reproduced all 207 original capped prefixes token for token. All 12 EOS controls reproduced every token, stop reason and parsed answer. These are previously opened worlds and the model weights were fixed throughout. [Frozen auditor output](stage0_evidence/replay_audit.json) · [All 219 paired root outcomes](stage0_evidence/root_outcomes.jsonl)

| Family | Verified at 384 | Verified at 1,536 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 128/128 | 128/128 | 0 | 0 |
| Boolean world repair | 28/128 | 128/128 | 100 | 0 |
| Lean | 128/128 | 128/128 | 0 | 0 |
| Multihop | 24/128 | 85/128 | 61 | 0 |
| Nullspace | 128/128 | 128/128 | 0 | 0 |
| Pointer chase | 128/128 | 128/128 | 0 | 0 |

At 1,536 tokens, **163 of the 207 original cap events ended at EOS with a correct answer**. Zero ended at EOS with a wrong answer and zero ended at EOS with malformed output. All three answers already correct at 384 were preserved and reached EOS. The remaining 44 trajectories reached the new cap. These were all multihop. One had already produced its verified integer, 64, and the original parser returned no integer on the other 43. The extra budget accounts for 100 Boolean and 61 multihop recoveries in this dense control. A future behavioral intervention on these worlds has to be compared at the same inference budget.

At the intermediate 512-token budget, the same dense model had already gained 117 of the 161 solves recovered by 1,536. [Fixed-budget accuracy curve](DENSE_BUDGET.md)

## Tokens and observed time

The following totals compare the same 219 replayed roots. Each family includes its two EOS controls. Only the 207 capped rows could extend. The 549 remaining original EOS trajectories contribute their verified outcomes and original token counts to the full 768-world result.

| Family | Replayed | Tokens at 384 | Tokens at 1,536 | Added | Replay prefill, s | Replay decode, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 2 | 140 | 140 | 0 | 2.58 | 24.07 |
| Boolean world repair | 105 | 40,290 | 47,374 | 7,084 | 88.54 | 3,679.12 |
| Lean | 2 | 117 | 117 | 0 | 2.63 | 18.97 |
| Multihop | 106 | 40,539 | 113,783 | 73,244 | 117.41 | 11,286.15 |
| Nullspace | 2 | 343 | 343 | 0 | 3.21 | 57.77 |
| Pointer chase | 2 | 322 | 322 | 0 | 3.29 | 53.70 |
| **Total** | **219** | **81,751** | **162,079** | **80,328** | **217.67** | **15,119.79** |

Over all 768 worlds the corresponding token totals were 152,301 and 232,629. The replay ran in one local native process and took 15,590.51 seconds of wall time, including a 244.49-second weight load. Per-family latency reflects changing GPU power states. During this run the card reported P8 at 180 MHz with a 15 W enforced limit and P2 at 1,500 MHz with a 74.49 W limit. Measured elapsed differences between sessions include that throughput variation. The token counts and paired solves use the same fixed greedy settings and verified prefixes. [Per-family timing, input and stdout hashes](stage0_evidence/replay_provenance.json)

## Original cohort

The original greedy run solved **564 of 768 worlds at 384 tokens**. It reached EOS on 561 worlds and the cap on 207. Three Boolean-world answers already graded correct at the cap. The registered longer-budget comparison includes all three, as each can lose a correct solve. The unit is a distinct generated world. The known-positive prompt and the duplicate control in the 770-row collection are excluded from scoring.

| Family | Assigned | Correct | Hit cap | Correct at cap | EOS replay controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 128 | 128 | 0 | 0 | 2 |
| Boolean world repair | 128 | 28 | 103 | 3 | 2 |
| Lean | 128 | 128 | 0 | 0 | 2 |
| Multihop | 128 | 24 | 104 | 0 | 2 |
| Nullspace | 128 | 128 | 0 | 0 | 2 |
| Pointer chase | 128 | 128 | 0 | 0 | 2 |

## Provenance

The raw batch stdout contains the generated integer token IDs, prefill duration and decode duration for every row. Preparation compared all 770 rows with the original per-row journals and the committed archive. It checked input token IDs against the original runner input, root prompt bytes against the tokenizer, the first token against the archived activation capture, and the decoded answer against the original parser output. Regenerating the worlds from their seeds reproduced their targets, intermediate values and verifier statement hashes. The duplicate control reproduced the entire same-root trajectory.

A separate evaluator recomputed the intermediate and final values directly from the archived world descriptions. Both values agreed on all 768 worlds. Lean 4.19.0 also accepted the original 128 per-world theorems. Run `check_stage0_targets.py --archive "$LENS/evidence/pilot.zip" --lean "$LEAN" --output "$WORK/target_check.json"` to repeat both checks. [Independent verification receipt](stage0_evidence/target_check.json)

The original SQUID executable is pinned at source commit `ba58895e9630a8e2728e08a29b1c5e607ee97367`, binary SHA-256 `9ec0f26f88d3ad8409fb8ea1f672b40268a88747ad89a1da0f488fe32cf8d177`. The original archive identifies native shard SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` and tokenizer SHA-256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`. The complete source and input checksums accompany the frozen schedule. [Original preparation](stage0_evidence/original_preparation.json) · [Frozen replay manifest](stage0_evidence/replay_manifest.json)

The scientific base is `5e703153d2296ed12bdaff81eb7c0ab542766975`. The standalone auditor at `a8a80e75a8eebf6f444ecf99a00a9225260cbbce` has Git blob `5577a7ca95dbc95c02811192dc857231dc749765`. It selects all caps and two deterministic EOS controls per family. Its registered test requires exact 384-token prefixes and full EOS trajectories, including parsed value and stop reason. The first scheduled capped root serves as the live smoke test. The runner records and retains disagreements independently for every scheduled root. A strict gate failure precludes attributing an overall solve-rate change to the extended budget.

## Reproduction

Run the commands from this experiment directory. Set `WORK` to persistent scratch storage, `SQUID` to the historical Linux executable, `MODEL` to its native model directory and `TOK` to the original tokenizer JSON. `LENS` is the historical BPD `inkling_loop_lens` source directory, `BEHAVIOR` the original SQUID completion journal directory and `ACT` the original SQUID activation index JSONL. The RTX 5080 process must have the card exclusively. Preparation and scoring use Python 3.11+ with Hugging Face Tokenizers. Generation uses Linux Python 3.11+.

```sh
python stage0_native.py prepare --work "$WORK" --binary "$SQUID" --tokenizer "$TOK" \
  --lens-sources "$LENS" --original-run "$BEHAVIOR" --activation-index "$ACT"
python cap_replay.py --original "$WORK/original.jsonl" > "$WORK/auditor-manifest.json"
python stage0_native.py generate --work "$WORK" --binary "$SQUID" --model "$MODEL"
python stage0_native.py score --work "$WORK" --tokenizer "$TOK" --lens-sources "$LENS"
python cap_replay.py --original "$WORK/original.jsonl" --replay "$WORK/replay.jsonl"
```

Generation keeps the original NVFP4/FP8 settings, context 4096, MTP off, greedy temperature zero and seed 7124. The cap is 1536. Repeating the generation command resumes unjournaled roots and preserves previous outputs, including prefix failures. Scoring checks literal replay IDs and timings against the raw SQUID stdout and checks all prompt IDs against the original inputs. Operator-local scratch contains the full token IDs and runtime logs. The compact shared receipts identify roots by corpus hash.
