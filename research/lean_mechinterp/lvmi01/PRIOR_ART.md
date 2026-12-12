# LVMI01 prior art

Research cutoff: 9 December 2026. This review identifies related public work; it
does not establish priority. Source descriptions below were checked against the
authors' papers, documentation or repositories.

## Where the existing work reaches

| Work | Established contribution | Relevant boundary |
| --- | --- | --- |
| [Verified Mechanisms](https://verifiedmechanisms.ai/), Karthik Viswanathan, Joshua Kames-King and collaborators | A multi-agent harness discovers transformer expressivity results and verifies them in Lean 4. [The paper](https://arxiv.org/abs/2610.25341) and [xorformer](https://github.com/VerifiedMechanisms/xorformer) study Boolean functions, attention-head complexity and an exact linear-fractional normal form. | The model is one-layer and attention-only. The public work reviewed here demonstrates mathematical discovery and probes; it does not report the present tied/untied intervention-training comparison. |
| [Interchange intervention training](https://proceedings.mlr.press/v162/geiger22a.html), Geiger, Wu, Potts and collaborators | Trains neural representations to implement counterfactual behavior of a specified causal model. Its zero-loss result states a causal-abstraction condition. | This supplies the central training precedent. A sampled training loss needs separate evidence before claiming universal intervention correctness. [pyvene](https://aclanthology.org/2024.naacl-demo.16/) supplies reusable intervention machinery. |
| [TorchLean](https://lean-dojo.github.io/TorchLean/), George, Cruden, Adkisson, Zhong, Zhang and Anandkumar | Lean tensor/graph semantics, optimizer implementations, differentiation theorems and checked neural-network bounds; explicit importer and runtime boundaries. | Coverage depends on the supported operators and the theorem's arithmetic model. This is a future semantics backend for LVMI, with no integration claimed here. |
| [Compact Proofs of Model Performance via Mechanistic Interpretability](https://proceedings.neurips.cc/paper_files/paper/2024/file/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Paper-Conference.pdf), Gross et al. | Uses mechanistic understanding to produce compact accuracy bounds for small trained Max-of-K transformers across many seeds. | The 2024 paper presents computer-assisted mathematical proofs. It contains no Lean implementation, and Appendix A.7 leaves floating-point error closure for future work. |
| [transformer-all-lengths-lean](https://github.com/Oliverds321/transformer-all-lengths-lean/blob/main/README.md), Oliver D'Souza | Lean proofs from quantized weight matrices establish correctness regions and exact failure thresholds for small Max-of-K attention models at arbitrary lengths. | The proved model uses dyadic weights and real softmax. The README identifies float-checkpoint equivalence as unproved. |
| [lean-checked-network](https://github.com/teal-sea/lean-checked-network/blob/main/README.md), Thomas Lince | Certifies a trained transformer on all mod-113 input pairs. Its [sweep](https://github.com/teal-sea/lean-checked-network/blob/main/sweep/README.md) trains small MLPs, extracts circle mechanisms and produces complete correctness or exact wrong-set theorems. | This already provides a train/extract/certify factory. The transformer claim concerns integer weights and exact real softmax. The README also records a source-rebuild limitation for the transformer bundle. |
| [BlockCert](https://arxiv.org/abs/2511.17645), Sandro Andric | Extracts surrogate blocks, hashes artifacts and formalizes composition of local error bounds in Lean. | The [paper](https://openreview.net/pdf/6e04077dd70af28f2082651a0d060c960251e603.pdf) instantiates the composition result using empirical local bounds. Those hypotheses retain their empirical status. |
| [The Misery of Mechanistic Interpretability](https://arxiv.org/abs/2609.15533), Tobias Ladner and Matthias Althoff | Reachability analysis certifies IRN faithfulness bounds; verification-aware training improves them. | The primary abstract concerns interpretable replacement networks. Full-text retrieval failed in this review, so its Lean coverage and detailed training variants remain unconfirmed. |
| [Inside the Loop](https://arxiv.org/abs/2610.24135), Sesodia, Sock, Torr and Schroeder de Witt | Compares tied and untied transformers on permutation traversal using interventions, probes and intermediate supervision. | Provides an empirical experimental precedent. The inspected paper supplies no Lean checkpoint certificate. |

[Doğukan Tuna's RLT formalization](https://dtunai.blog/blog/a-recurrent-looped-transformer-in-lean)
proves scheduling and causality properties under an abstract causal decoder with
rational nonlinear stand-ins. [NFP](https://github.com/TheDarkchip/nfp/blob/main/SOUNDNESS_LIMITATIONS.md)
checks induction-head certificates while explicitly leaving weight extraction
and full-model semantics as outstanding work.

## What LVMI01 investigates

LVMI01 brings mechanistic intervention losses and exact checkpoint certification
into one small comparison. Its model has fixed uniform attention (`Q = K = 0`),
learned attention-value/output and ReLU transformations, and two block visits.
The architectures use either a shared block or separate blocks. Three Boolean
variables yield eight inputs; every ordered base/donor pair yields 64
interventions. Five training arms compare task loss, auxiliary state supervision,
IIT, a shuffled control and counterexample feedback.

The certificate concerns the exported integer evaluator. Its finite domain can
be checked exhaustively in Lean. This experiment can measure whether steering
changes certificate success and exact wrong sets. General softmax attention,
floating-point refinement and correctness at arbitrary loop counts require
additional semantics and proofs. The present project makes no first-of-its-kind
claim and uses the run receipts for outcomes.
