# BPD-FIBER-02 results (2026-12-14)

**Conditional sparse spectral transfer works on the constructed structural families. Derivative-augmented fitting fails the primary gain gate.** Strict EvalMath verdict TARGET_BELOW_EFFECT_FLOOR, pilot observation PILOT_EFFECT_BELOW_FLOOR, statistical gate BLOCKED. Do not escalate this contrast to confirmation or GPU training.

Registration committed before scoring at ab03227627ad517fb6abdd57c92f465f66cb1537. Base FIBER-01 e83058590e6eb519e1b70c10f07b444360e39318. 64 fresh constructed independent pseudorandom seeds, four balanced families, 8,192 development target cases on two unseen contexts per root, 5,536 source calibration target cases. Every arm uses identical available source labels, physical candidate states and context descriptors (except declared context-swap control). All 64 fits completed; source support selection audited. Learned axes are recovered by clustering idealized unlabeled source intervention displacement directions; this is not neural factor learning. Exact orthogonal planted embedding and noiseless axis-aligned interventions favor the method. No held-context labels enter fitting; the cohort is exposed development, not sealed confirmation.

| Policy | Post-edit accuracy | Conditional recovery | Conditional corruption |
| --- | ---: | ---: | ---: |
| Edge-augmented joint spectral | 81.1890% | 79.0771% | 16.6992% |
| Source-CV selected baseline | 80.8105% | 78.5645% | 16.9434% |
| Direct joint spectral OMP | 81.3110% | 79.1504% | 16.5283% |
| Pooled spectral OMP | 60.7544% | 59.9854% | 38.4766% |
| Raw context-affine OMP | 59.5093% | 60.3516% | 41.3330% |
| Rotated extracted factors | 75.9766% | 75.9033% | 23.9502% |
| Context swap | 52.5391% | 51.3672% | 46.2891% |
| Oracle (audit only) | 95.2759% | 92.9932% | 2.4414% |
| No-op (unmatched dose) | 50.0000% | 0% | 0% |

Eight random control arms fully recorded in receipt.json. Primary +0.3784 pp; 5 positive, 6 negative, 53 ties; post hoc descriptive root bootstrap 95% interval -0.586 to 1.477 pp, 20,000 resamples seed 0x67140299. Direct joint OMP is +0.1221 pp above edge-augmented; this is a descriptive contrast, not an equivalence test. CV chose joint in 57, pooled in 4 and raw in 3 worlds.

| Family | Edge | Selected baseline | Direct joint | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Switched parity | 85.9375% | 85.9375% | 85.9375% | 98.4375% |
| Composed parity | 98.4375% | 98.4375% | 98.4375% | 98.4375% |
| Low-order majority | 87.5000% | 87.5000% | 87.5000% | 87.5000% |
| Random lookup | 52.8809% | 51.3672% | 53.3691% | 96.7285% |

All observed aggregate primary gain comes from random lookup, not the structural families. Both sparse joint fits reach the legal intervention oracle on composed and low-order majority families. The roughly +20 pp gaps over pooled/raw are exploratory and partly built into the teacher and information geometry. Edge labels are deterministic differences of existing state labels; their addition changes the weighting of the fit, supplies zero extra information in this protocol, and has no observed advantage in the structured families.

## Exact context-identifiability obstruction

For held contexts a,b in F2^3, let d=a xor b and H={m:m dot d=0}. H has four elements. For every c,

    sum_{m in H} chi_m(a) chi_m(c) = 4 * 1_{c in {a,b}}.

Partition H into any two pairs. The sum over the first pair and the negative sum over the second pair are two-term signed Walsh polynomials that agree on all six observed contexts and differ by four on both unseen contexts. Multiplying by any common latent character preserves the collision. Thus even a two-sparse context model may be unidentifiable from the source contexts under the unrestricted joint basis; this is a real-valued score counterexample, not a claim of nonidentifiability in every binary teacher family. The held-context transfer depends on the assumed structural prior. A source-fit nullspace/alias check is a necessary diagnostic before using a conditional spectral model for unseen-context intervention ranking. This finite proof is independent of Twin/Gold and the empirical outcomes. Exhaustive exact checks: all 28 missing pairs x 8 context values (224), alongside 5,120 one-bit character derivative identities.

## Gate and limitations

Scientific min 8 pp; random-pair 95/95 upper tolerance floor 15.625 pp, larger than hypothetical target 15 pp. Approximate resolvable effect at 64 roots 17.1275 pp. Four matched random pairs per root, which do not measure learned fit-seed repeatability. No future cohort sealed. Python 3.13.5 executed source-pinned EvalMath with strict exit 2. Script pinned at EvalMath 814bc8f4bdac895f13c2811a204ba711503b8516; blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Exact local pilot transfer checked against remote SHA256. Development campaign and independent audit executed in CPU V8 isolate. Standalone Node host and hosted CI not run. No GPU, pretrained checkpoint, protected data, or native BPD decomposition; no neural full-head parity claim. All equal-dose candidates checked at norm 2 and preserved radius; max recorded axis magnitude error 2.221e-15. 139,264 action entries independently recounted, including 8,192 unmatched no-ops, 8,192 baseline aliases and 8,192 oracle choices. The audit verifies discrete decisions and selection receipts; geometry and fit values are verified by source replay, not independently reconstructed by the audit.

## Next decision

Keep direct joint spectral OMP as the reference; retire the derivative-supervision advantage claim for this design. FIBER-03 should focus on identifiability under imperfect learned representations: compare a source-only restricted context dictionary with unrestricted joint OMP and strong nonlinear baselines on fresh roots; use exact alias detection and abstention or robust action rankings where multiple source-compatible sparse functions disagree. Measure unconditional recovery/corruption and separately report coverage. Native small recurrent model stage needs real learned factors, physical donor interventions, full-head parity, radius/displacement, root and fit-seed separation, calibrated matched shams, and a new prospective registration. Do not launch GPU training under the current gate.

Replay:

```sh
node experiment.cjs --test
node experiment.cjs --run > replay.json
cmp receipt.json replay.json
node audit.cjs receipt.json
sha256sum -c SHA256SUMS
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out replay-preflight.json
# expected strict exit 2
cmp PREFLIGHT.json replay-preflight.json
```

Floating-point replay can depend on engine/platform; no cross-host portability asserted.
