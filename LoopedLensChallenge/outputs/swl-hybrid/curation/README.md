# Fixed-visit curation on archived coda readouts

Dropping a globally fixed visit can improve an individual result under the official strict-plurality scorer. A correct vote and one wrong vote tie, so removing the wrong vote makes that root pass. Conversely, removing one of two correct votes from a 2–1 win makes it fail. Both counterexamples were checked through the official `plurality` function. The number of retained readouts is limited to ten. A fixed visit list applies to every question without inspecting the prompt, question ID, or family at inference. [Organizer visit rules](https://ndif.us/looped-lens-challenge/#rule-clarifications) · [Official scoring source](https://github.com/ndif-team/looped-lens-challenge/blob/c595881e163230ac91a2503c9505d8c32b72a154/final-evals/lens_eval/scoring.py)

| Evaluation on 72 archived development roots | Exact passes | Wins / losses / ties against all ten visits |
|---|---:|---:|
| Frozen coda, all ten visits | 32/72 | — |
| Best of 1,023 subsets selected on the same 72 roots | 33/72 | 1 / 0 / 71 |
| Six-fold grouped and family-stratified selector | 32/72 | 0 / 0 / 72 |

Twelve subsets tied for the exploratory ceiling. The tie-breaker prefers more retained visits, then the ascending lexicographic visit tuple. It selected the nine-visit schedule that drops visit 17. It recovered one multihop root in sample. The held-out fold containing that root selected all ten visits based on its other 60 roots. The other five folds dropped visit 17. Every held-out result matched the frozen baseline, including all six family breakdowns. [Six-fold and exhaustive summary](summary.json) · [Paired root outcomes](paired.jsonl) · [All 1,023 subset scores](subsets.jsonl)

Each fold has two whole roots per family. Its schedule search uses only its training-fold labels. The evaluator re-ran the official offline exact-string matcher for the full baseline, all ten single deletions, the in-sample ceiling and every selected held-out fold. It matched the vote-matrix scorer on all checked rows. This tests a selector on an exposed development bank. The official leaderboard uses its own option mapper, which may respond differently when the readout context changes. The out-of-fold results provide no evidence for promoting a dropped-visit schedule. No new model inference or submission took place.

## Matched storyworld hybrid comparison

The same 1,023-subset search and the same six fold assignments were applied independently to the matched fresh reference and the storyworld hybrid. Neither changed a single out-of-fold result relative to its own ten-visit readout.

| Matched arm | All ten visits | Exploratory maximum | Out of fold |
|---|---:|---:|---:|
| Coda reference | 28/72 | 30/72 | 28/72 |
| Storyworld hybrid | 30/72 | 30/72 | 30/72 |

The same-bank reference maximum drops visits 17, 36 and 41. It recovers exactly the two multihop roots the uncurated hybrid gains, yielding identical in-sample pass/fail outcomes across the two arms. The training-only reference selector does not recover either root out of fold. The hybrid selector retains all ten visits in every fold. Out of fold the hybrid keeps its two wins and zero losses against its matched reference, with 70 ties and an exact paired p-value of 0.5. [Matched cross-arm comparisons](matched-comparison.json) · [Reference subsets and folds](reference/summary.json) · [Hybrid subsets and folds](hybrid/summary.json)
