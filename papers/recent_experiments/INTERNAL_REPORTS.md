# Internal manuscripts and candidate paper threads

This index connects existing papers to the newer experiments collected on 11 December 2026. A campaign report can support a later manuscript after its evidence gaps are resolved. The rows labelled candidate synthesis are editorial groupings inferred from the repository. They describe no newly completed paper or model experiment.

## Existing paper files

| Paper or report | Role | Evidence to preserve |
|---|---|---|
| [Shared Weights, Dark Fibers](../shared_weights_dark_fibers/PAPER.md) and its [compiled manuscript](../shared_weights_dark_fibers/main.pdf) | Existing manuscript | Its source-specific scope, quotient definitions and historical limitations remain in the source and addenda. |
| [ECA cross-program synthesis](../BPD_ECA_CROSS_PROGRAM_SYNTHESIS_20261118.md) | Existing research synthesis | Keep the differences between observability, intervention and behavioral improvement. |
| [ECA-01/02 causal mechanism report](../BPD_ECA01_02_CAUSAL_MECHANISM_REPORT_20261118.md) | Existing empirical report | Preserve failure controls and the sufficient-statistic explanation. |
| [ECA-03 task-grounded report](../BPD_ECA03_TASK_GROUNDED_CAUSAL_REPORT_20261118.md) | Existing empirical report | Preserve the native steering null and headroom limit. |
| [ECA-04 posterior headroom report](../BPD_ECA04_TWO_STATISTIC_POSTERIOR_HEADROOM_20261118.md) | Existing empirical report | Retain the two-statistic and saturation boundaries. |

## Candidate syntheses from recent campaigns

| Candidate thread | Enumerated campaigns | Main question for a manuscript | Evidence boundary |
|---|---|---|---|
| Observable state under recurrence | CQ, OUT, SUB, EFD, FDN-01 through FDN-08; MLT-01 through MLT-03 | Which state distinctions survive a complete continuation? | Native transport needs clean fidelity, semantic controls and matched dose. The FDN-08 raw-source blocker remains open. |
| Learned control at a fixed physical dose | AMM-01 through AMM-11; SCCG-01 through SCCG-10; CM-01 through CM-04; SR-01 through SR-04 | What does learning add once the strongest analytic control receives the same information and edit budget? | Several nominal gains fail the registered effect or sham floor. AMM confirmation populations remain sealed. |
| Recurrent training and numerical reproducibility | BPD-RLT, RLT-MAXIMIN, DORY-RLT-GPU-01 through GPU-04, SGD-01 through SGD-03 | Which training changes produce repeatable, useful state edits? | The GPU-04 cross-host difference and failed exact replay are part of the result. |
| Cache transport in MoLT | MOLT-BPD and MLT-01 through MLT-03 | How does KV memory carry task state under matched continuations? | MLT-03 supplies a stronger semantic control; the trained-root count and uncalibrated sham envelope still limit inference. |
| Geometry for compact reasoning | CURV, MD, NFM, IKEY, PDG, THETA and LoopTrace | Which coordinate changes preserve behavior, and which require extra supervision? | Observational alignment, exact synthetic witnesses and native causal effects need separate claims. |
| Research control through exact environments | SW-ROTATE-01 through SW-ROTATE-23; BLC; LDT-COMP-12 through LDT-COMP-35 | Can a controller choose useful evidence, cache a verified policy and stop when further computation has low value? | Most exact-policy results establish a finite environment. Learned generalization needs a separately scored model. |
| Model-to-proof experiments | LVMI01, QMA-BPD, CTC and formal companions | How far can a checked contract cover the actual learned implementation? | LVMI's integer, uniform-attention, two-visit theorem has an explicit scope. Its completed feedback arm changed no weights. |
| Harness effects and authorization | AUTH-BPD, GRADER-01/02, MRD-01/02, HARNESS-01/02 and HB01 | How do the model and its execution wrapper jointly affect recovery and authorization? | Synthetic enforcement counts cannot establish operational-agent reliability. |
| Capability amplification and student transfer | CAPSPIKE-01/02, DISTILL-04, the Inkling atlas and DataGoblin's GoblinBench campaigns | Which teacher gains survive smaller models, quantization and unfamiliar tasks? | Separate direct model accuracy, verified routing performance, compute cost and retention. |
| Memory, precision and compilation cost | CIM, FUSE, SDA-BPD, MMS and LDT-COMP | Which compact representation reduces measured execution cost while preserving the declared task contract? | Cost models, CPU measurements and native hardware results have different evidence scopes. |

Every campaign above is linked by PR and recorded source head in the [complete inventory](../../research/workstreams/20261211_inventory/README.md). [Reviewed findings](../../research/workstreams/20261211_inventory/reviewed_findings.json) provide 16 source-pinned examples that informed the next GoblinBench design. The [upstream paper crosswalk](README.md) supplies explicit citations and separately marked inferred links.

## Cross-repository continuation

DataGoblin owns the operator benchmark and provider-facing runner. BPD supplies the causal contracts, matched controls, exact environments and reusable evidence formats. The [DataGoblin repository](https://github.com/MoralityLabAI/DataGoblin) has a parallel experiment and paper inventory from this pass. Keep benchmark tasks derived from these exposed reports in the development lane; construct independent task instances for later generalization measurements.
