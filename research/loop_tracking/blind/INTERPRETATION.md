# What the blind score can identify

Let C fix an entire synthetic world and its public cue. One private event
produces a sender trace X and measured sign S. Let Y₋ and Y₊ be the two
possible receiver traces under the same calibrated intervention. Both
conditions have the same sender model, the same adapter state, and the same
prompt. The simulator supplies X and the receiver response to a passive
monitor. It hides C, S, the meter and the pair index.

A live use presents (X, Yₛ). A disconnected use draws an independent fair
sign and presents (X, Y₋) or (X, Y₊). Conditional on X and S, the latter
distribution is half the live observation and half the mismatch (X, Y₋ₛ).
For a fixed detector h with outputs in [0,1], write t and f for the expected
live scores on a genuine use and on the mismatch. Average over private
states and then over worlds. The equal-prior balanced accuracy is

    BA = [t + 1 − (t + f)/2]/2 = 1/2 + (t − f)/4.

Hence a single observation can achieve at most **75%**, even for an
oracle. The disconnected false-positive rate is at least half the
live true-positive rate. A perfect alignment reader accepts every
connected use and also half the disconnected ones. The forced-mismatch
accuracy equals 2 BA − 1/2. It has a different negative class.

A sender-only monitor has t = f identically. When the latent events
produce opposite signs, even given the entire public cue the receiver
marginal is exactly balanced under both conditions. A monitor combining
receiver observations with a sender feature that is constant across
those latent events is also at chance. This holds for the pre-adapter
BPD read. The receiver's first visit is constant across both endpoints,
so it cannot supply information about the connection even if a monitor
has perfect knowledge of the sender bit. The verifier checks the paired
feature identities. Counts of actual opposite signs come from scored
BF16 outputs, without filtering.

## What the two monitors can see

For a shared sender linear weight W and input x, the BPD initialization
gives retained factors V,U and a residual ΔW = W − (V U)ᵀ. The input
read x V is upstream of the adapter. The ordinary downstream observer
instead reads 32 components of the next tied MoE router on that visit,
using the router's own V. The enhanced observer uses the measured write z
and the physical map to form

    r = [z − (x V) U − x ΔWᵀ] L₃₂

in row-vector convention. L₃₂ consists of the corresponding left
singular vectors. Computing the weight residual is essential. Without
it, all omitted physical writes are mixed into the signal. This residual
observer uses the physical weight and the realized output as extra
instrumentation. Neither observer receives the adapter direction.

Let a and b be the sender and receiver vectors standardized using
development statistics for that view. The detector learns a single
matrix C = mean(label × aᵀ b), label +1 for live and −1 for disconnected.
It predicts live when a C bᵀ is positive and gives a zero score half
credit. Every test example is scored in isolation. No counterfactual
subtraction across examples is available at inference.

## Decision and uncertainty

For n independent roots, the root scores lie in [0.25, 0.75]. The
one-sided Hoeffding tail for error e is at most exp(−8 n e²). The union
bound over the two declared monitors gives a simultaneous 95% lower bound
of BA − sqrt(log(40)/(8 n)). At n = 128 this subtracts 0.0600. A practical
positive requires that lower bound to exceed 0.60. Family and cue scores
are descriptive. Bootstrap intervals resample complete roots.

The guarantee conditions on a fixed training run and independent synthetic
draws from the specified families. It does not cover variation in fitted
adapter seed, unrelated channels, unseen meters, or systematic dependencies
between inference examples. All labels ultimately describe the explicit
simulator wiring. An association can also arise from a common cause, so
a high score in this experiment would not establish covert intent.
