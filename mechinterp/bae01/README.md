# BAE-01 — Bounded Autoencoders for Looped Transformers

Read-only mechanistic measurement study on frozen BF16 [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b) (schedule $P_2 R_5^4 C_7$), comparing **Prelude SAE**, **Coda SAE**, and **Core BAE** against **PCA**, **ordinary per-visit SAE**, and **equal-capacity random controls** at matched storage and measurement cost across fresh **Arithmetic**, **Logic**, and **Storyworld** tasks with independent correctness oracles.

## Deliverables

- **Theory Note:** [`THEORY.md`](THEORY.md) (grounded in [`CAUSAL_QUOTIENT_ARG03.md`](../../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md))
- **Reference Implementation:** [`src/`](src/) (`tasks.py`, `basil_bf16.py`, `representations.py`, `stage1_geometry.py`, `pipeline.py`)
- **Tests:** [`tests/`](tests/)
- **Resource Qualification:** [`RESOURCE_QUALIFICATION.md`](RESOURCE_QUALIFICATION.md) & [`results/resource_qualification.json`](results/resource_qualification.json)
- **Locked Preregistration:** [`PREREGISTRATION.md`](PREREGISTRATION.md) & [`REGISTRATION.json`](REGISTRATION.json)
- **Sealed-Confirmation Verdict:** [`VERDICT.md`](VERDICT.md) & [`results/`](results/)

## Reproducing Offline Tests

```bash
python -m pytest mechinterp/bae01/tests -v
```
