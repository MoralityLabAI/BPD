# Does the storyworld BPD trace improve coda?

The earlier L5/L6 trials used the BPD ladder translators. This experiment used the layer-17 component that had the largest query write on the two measured storyworlds. The new hybrid passed **30/72**, compared with **28/72** for coda alone on identical cached NDIF forwards. It gained two roots, lost none and tied on 70. Both gains were multihop. The two-sided exact paired p-value was 0.50. [Paired outcomes for all 72 roots](paired.jsonl) · [Scores and complete discordant ID lists](scores.json)

**The storyworld component contributed zero additional passing roots.** Setting its residual edit to zero left a 50:50 blend of coda and the ordinary native logit lens. That control also passed **30/72**, with the identical pass/fail outcome for every root. Adding component 3 changed the ordered top-ten lists on 47, 52 and 37 of the 72 roots at visits 17, 29 and 41 respectively. None of those ranking changes altered a root's score. [Zero-component control and exact root differences](ablation/README.md)

| Root | Same-forward coda | Storyworld hybrid |
|---|---|---|
| `multihop_st/birthstone-emerald-month` | Fail | Pass |
| `multihop_st/multihop-au-t1-w101c2-mh-v6-tungsten-74` | Fail | Pass |

The historical 32/72 coda came from a different capture. Against that version the hybrid gained tungsten/74, lost the day-after-Saturday, arithmetic 7+2 and rugby/scrum/try roots, and tied on 68. This comparison cannot isolate a readout effect. The primary comparison holds the activations constant. [Hybrid and same-forward coda readouts](readouts)

## How the trace entered the readout

Component 3 received the largest write in the original two-world BPD measurement. For each of visits 17, 29 and 41, a linear map learned to estimate the centered component coefficient from the last-token residual. Its 48 training examples were the four evidence stages of 12 separate SWL01 training worlds. No answer labels were supplied. A fixed direction from the checkpoint query weights projected the estimated component back into residual coordinates. The native vocabulary head decoded the resulting residual. The hybrid averaged its probabilities with full-sequence coda's probabilities at that same visit and position before taking the top ten tokens. The seven other visit lists were identical on every root. The trace-derived coefficient used on competition roots was an estimate from the allowed activation. [Frozen formula, training IDs and hashes](freeze.json) · [GPU receipt](receipt.json) · [Organizer’s same-visit ensemble rule](https://ndif.us/looped-lens-challenge/#rule-clarifications)

The official local string matcher accepted every question for both arms. The additional string-format audit found repeated decoded strings in 12 hybrid readouts and three coda readouts. Each emitted top-ten list still contained ten distinct vocabulary IDs. This was a local replay of NDIF captures, with no leaderboard run of the hybrid.

## Can a fixed schedule drop the losses?

Selecting the best of all 1,023 nonempty global visit subsets on the same 72 roots raised matched coda from **28 to 30**. Dropping visits 17, 36 and 41 recovered the same two multihop roots. Selecting the schedule on 60 roots and applying it to the other 12 in each of six balanced folds gave **28/72** for coda and **30/72** for the hybrid, exactly their original results. For the historical coda the in-sample maximum was **33/72**, while out-of-fold selection gave **32/72**. [Subset scores, root-level changes and fold assignments](curation/README.md)

Keeping all ten visits and choosing between coda and the hybrid independently at the three eligible *visit numbers* yields eight fixed policies. Using the hybrid at all three yielded the best same-bank score, **30/72**. Choosing the policy on the other 60 roots in each fold produced **29/72**, with tungsten/74 as the only gain over coda. No policy used a root ID, the answer, or another visit to select its output during inference. [All eight policies and fold results](visit-choices.json)
