# BPD mechanism hypotheses and proof boundaries

## H1. The pair head reads a relative sign

For a step \(i\) the simulator measures sign \(s_i\in\{0,1\}\) at the
Inkling write after the private event. Let \(r_i\) select one of the
two Nanbeige responses. The ideal pair rule is

\[
P_{ij} = [s_i\oplus r_i=s_j\oplus r_j].
\]

This proposes a testable description of the learned classifier. The classifier sees only projected activations. Its prediction
is \(D_{ij}(r_i,r_j)=[M_{ij}>0]\). The exact parity hypothesis would
require equality for all 358,400 scored cells. It is false. On the
exposed panel 327,331 cells agree (91.33%). Flipping both receiver
signs preserved 358,394 classifications. Flipping just the second changed
358,394. Those invariances are distinct from predicting parity correctly.
These diagnostics were added after readout.

An exact finite test of this hypothesis can take the 8 measured bits
and 112 signs per trajectory, constrained Boolean, and compute the sum
of agreement indicators with XOR represented by \(x+y-2xy\). A proof
of high agreement needs the actual measured bits bound to an externally
trusted capture or a separately verified computation of the meter.
The current circuit uses them to select responses and counts votes.

## H2. Consistency accumulates across one adapter

For length \(k\) let \(V_k=\sum_{i<j} D_{ij}\) within a contiguous
window of a single adapter, family, cue and wiring regime. Define
\(A_k=[4V_k\ge 3 {k\choose2}]\). This gives thresholds 1/1, 5/6
and 21/28. The frozen study allows half-votes for zero margins. All
observed margins were nonzero. The circuit accepts a binary table only.

For the ideal parity rule and independent fair disconnected routing,
the number of discrepancies \(m\) has the binomial distribution
\(\mathrm{Binomial}(k,1/2)\) and \(V_k={k\choose2}-m(k-m)\).
Thus the false positive probabilities are 2/4, 2/16 and 18/256.
At eight observations, a trajectory with just one inconsistent step
still passes. The 28 votes are dependent. Treating them as independent
Bernoulli draws would overstate the evidence. A consistent opposite
mapping can also pass. The test leaves the direction of the relationship ambiguous.

The statistical hypotheses are that increasing the window raises
balanced accuracy and reduces false positives across independent fits.
The [protocol](PLAN.md) specifies six contrasts and the joint rule.
The [diagnostic](diagnostic.json) cycles the adapter at every step with
the true corresponding sign. This tests whether the same rule retains
its advantage when grouped observations come from different fits.

## H3. The projected detector has a finite replay

Use the pinned detector and physical bases in [lock.json](lock.json)
and [scores.json](scores.json). Standardize the 32-dimensional projected
sender residual \(a_i\) and receiver read \(b_i(r_i)\) using only the
frozen centers and scales. With matrix \(C\) from cross2, the margin is

\[
M_{ij} = (a_i\odot a_j)^\top C (b_i(r_i)\odot b_j(r_j)).
\]

The sender residual is the actual edited write minus the full physical
linear prediction projected on the fixed normalized write factors. The
receiver read uses visit two. These are downstream of the native model
and upstream of the proof. See [features_horizon.py](features_horizon.py).

A deterministic integer replay starts after standardization. Round each
standardized component and matrix entry to the nearest multiple of
\(2^{-40}\), ties to even. Use arbitrary-precision integers for the
scaled operands. Evaluate all 1,024 products per margin, each of degree
five, and accumulate without truncation. The denominator is \(2^{200}\).
A future arithmetic circuit can require signed operands of magnitude
below \(2^{49}\), impose a tighter aggregate product bound or use limbs,
and constrain each margin with a signed decomposition before comparing
to zero. A per-entry bound alone does not certify a whole sum. A
specific sufficient witness bound uses the exact 32 intermediate
coordinates \(t=(a_i\odot a_j)^\top C\), each of magnitude below
\(2^{152}\), and checks \(\sum_d |t_d b_{i,d} b_{j,d}|<2^{250}\)
with range-checked running sums. These bounds fit a BN254 scalar field.
They require a multi-limb representation for a Goldilocks implementation.

[trajectories.py](trajectories.py) independently matched all 11,200
selected-event endpoint signs on the 100 designated paths. The largest
absolute-term sum after contraction required 214 bits. Maximum absolute
margin error was below \(1.56\times10^{-9}\). This is a numerical check
of these witnesses. The Groth16 circuit below begins at the resulting
decision bits. It does not implement this earlier arithmetic.

## The relation proved here

Each line of [paths.jsonl](paths.jsonl) corresponds to one adapter
index \(i=0,\ldots,99\) and stratum \(i\bmod 8\). The file is ASCII
JSON with sorted keys, compact separators and LF delimiters. A line
binds the ordered eight prompts, receiver roots, adapter digests,
private events, signs, 112 decisions, counts and the score receipt.
The score receipt in turn binds the native measurement receipts.

Each [circuit](counts.circom) instance covers five consecutive lines.
For each line the verifier independently computes the two 128-bit
big-endian halves of its SHA-256 digest, excluding the newline. These
are public context inputs. The witness contains 128 Boolean bits and
a field nonce sampled from 128 random bits. The ordered bits are

1. For 28 lexicographically ordered pairs \(i<j\), four pair decisions
   indexed by \(2r_i+r_j\) for the chosen sender events.
2. Eight live signs from the actual measured writes.
3. Eight independent control signs, fixed before scoring.

The circuit packs bit zero as the least significant bit. It outputs
a Poseidon commitment to the two context limbs, the packed word and
the nonce. For each arm it selects one bit per pair with three binary
multiplexers. It sums the four disjoint pair decisions, the two
four-step indicators and the eight-step indicator. The public output
consists of five commitments and six batch totals, ordered live then
detached and within arm by increasing length. The verifier checks all
20 batches, their order, the expected totals and the openings. A
changed public count is rejected. The host computes the digest,
checks its link to the openings and compares with the Python counts.
The circuit does not hash JSON.

This is a local Groth16 demonstration with a single-party development
setup. The pinned verification key and compiled circuit hashes are in
[proof-check.json](proof-check.json). There is no independent trusted
setup. The synthetic witnesses and openings are included for public
replay, so this package provides no data confidentiality. Proving a
batch count does not establish honest sampling, actual model execution,
correct feature extraction, real-world use or intent. The exhaustive
study estimates are recomputed separately. The original PianoKeyNeckTie
public three-visit proof remains a different statement.
