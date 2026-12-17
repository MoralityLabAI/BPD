"""Build the CTC-01 report and exportable figure from retained receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FINITE_LABELS = {
    "A_forward": "A: forward, 256 steps",
    "B_cesaro": "B: Cesaro average",
    "C_abel_restart": "C: Abel restart iteration",
    "D_resolvent": "D: finite-z direct solve",
    "E_anderson": "E: Anderson",
    "F_learned": "F: fitted predictor",
    "C0_abel_truncated": "C0: truncated-series diagnostic",
}
GRAD_LABELS = {
    "unroll": "Eight-step BPTT", "implicit": "Exact implicit",
    "restart_implicit": "Restarted objective, z=0.1",
    "regularized_surrogate": "Damped adjoint surrogate",
    "matched_random_direction": "Matched random direction",
}


def figure(root: Path, finite: dict, grad: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold"})
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.6), constrained_layout=True)
    eps = np.logspace(-11, -1, 250)
    z = 1e-3
    wrong = z / (z + (1-z)*eps)
    axs[0, 0].loglog(eps, wrong, color="#b45309", lw=2.5, label="Distance to stationary target (TV)")
    axs[0, 0].loglog(eps, eps*wrong, color="#0f766e", lw=2.5, label="Stationary residual (TV)")
    axs[0, 0].set(xlabel="Absorption probability epsilon", ylabel="Error / residual",
                  title="A tiny residual can accompany a wrong state")
    axs[0, 0].legend(loc="lower right", fontsize=8)
    axs[0, 0].grid(alpha=.15)
    zz = np.logspace(-5, -1, 250)
    for length, color in zip((4, 16, 64, 256), ("#2563eb", "#0f766e", "#b45309", "#7c3aed")):
        axs[0, 1].semilogx(zz, (1-zz)**length, color=color, lw=2, label=f"L={length}")
    axs[0, 1].set(xlabel="Restart probability z", ylabel="Mass at the terminal state",
                  title="Long transients survive a zero transient spectrum", ylim=(-.02, 1.04))
    axs[0, 1].legend(fontsize=8, ncol=2)
    axs[0, 1].grid(alpha=.15)
    arms = list(FINITE_LABELS)[:6]
    data = finite["aggregates"]["all"]
    xx = np.arange(len(arms))
    axs[1, 0].bar(xx-.19, [data[a]["task_correct"] for a in arms], width=.38,
                  color="#0f766e", label="Task readout correct")
    axs[1, 0].bar(xx+.19, [data[a]["selected_limit_recovered"] for a in arms], width=.38,
                  color="#64748b", label="Selected limit within 1e-6 TV")
    axs[1, 0].axhline(157, color="#b45309", ls="--", lw=1.5,
                     label="Selected limit task-correct: 157")
    axs[1, 0].set(xticks=xx, xticklabels=[a.split('_')[0] for a in arms], ylabel="Roots out of 192",
                  title="Task success and limit recovery measure different goals", ylim=(0, 195))
    axs[1, 0].legend(fontsize=8)
    methods = list(GRAD_LABELS)[:4]
    xx = np.arange(len(methods))
    summary = grad["summary"]["methods"]
    axs[1, 1].bar(xx, [summary[m]["mean_original_equilibrium_loss"] for m in methods],
                  color=["#64748b", "#2563eb", "#b45309", "#0f766e"])
    axs[1, 1].set(xticks=xx, xticklabels=["BPTT-8", "Implicit", "Restart", "Surrogate"],
                  ylabel="Mean held-out original-equilibrium loss",
                  title="Eight model roots per training method")
    axs[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("CTC-01 | Finite-state computation and implicit-gradient diagnostics", fontsize=15)
    for suffix in ("png", "svg"):
        destination = root / f"CTC01_results.{suffix}"
        fig.savefig(destination, dpi=170)
        if suffix == "svg":
            destination.write_text("\n".join(line.rstrip() for line in
                                             destination.read_text().splitlines()) + "\n")
    plt.close(fig)


def build(root: Path) -> None:
    results = root / "results"
    finite = json.loads((results / "finite_summary.json").read_text())
    grad = json.loads((results / "implicit.json").read_text())
    replay = json.loads((results / "finite_replay_audit.json").read_text())
    witness = json.loads((results / "witnesses.json").read_text())
    rows = finite["aggregates"]["all"]
    ftable = ["| Arm | Task correct /192 | Selected limit within 1e-6 TV /192 | Low-residual wrong |",
              "|---|---:|---:|---:|"]
    for arm, label in FINITE_LABELS.items():
        row = rows[arm]
        ftable.append(f"| {label} | {row['task_correct']} | {row['selected_limit_recovered']} | {row['low_residual_wrong']} |")
    gtable = ["| Training method | Mean held-out loss | Mean forward calls | Mean VJP calls | Estimated solver workspace |",
              "|---|---:|---:|---:|---:|"]
    for method, label in GRAD_LABELS.items():
        row = grad["summary"]["methods"][method]
        gtable.append(f"| {label} | {row['mean_original_equilibrium_loss']:.8f} | {row['mean_forward_calls']:.1f} | {row['mean_vjp_calls']:.1f} | {row['mean_solver_workspace_bytes'] / 1024:.2f} KiB |")
    ftext, gtext = "\n".join(ftable), "\n".join(gtable)
    slow = witness["classical"]["slow_absorption"]
    ratio = grad["summary"]["methods"]["implicit"]["mean_training_seconds"] / grad["summary"]["methods"]["unroll"]["mean_training_seconds"]
    text = f"""# CTC-01 results

5 December 2026. CPU, float64. The run implements all six finite-state solver
arms and the G implicit-gradient experiment. The accompanying derivations
and counterexamples are in [THEORY.md](docs/THEORY.md).

The finite suite scored **{finite['scored_roots']} generated roots**, producing
**{finite['scored_rows']:,} solver rows**. Its fitted predictor used 80 training
roots. Eight independent model roots supplied 40 paired training runs for G.
The source and configuration hashes were recorded before each primary run.
These are finite and synthetic development results.

## Finite systems

Each matrix has 32 states. The generators cover long pointer chains, periodic
Boolean counters, several absorbing states, near-degenerate absorption,
finite programs with an answer register, and fresh Sudoku propagation traces.
There are 16 roots per family in development and 16 in evaluation; both groups
are now exposed. The training partition contains 96 roots, with the 16 finite
programs excluded from F's fitting.

{ftext}

The original selected stationary state itself passes the task criterion on
**157 of 192** roots. Sixteen roots deliberately assign too much mass to a wrong
attractor; another 19 contain unfinished Sudoku boards where propagation stalls.
The receipts expose those strata. Task success uses each family's declared
readout rule, including a 2/3 answer-mass threshold for mass readouts. Selected
limit recovery requires TV distance at most 1e-6.

The direct and Anderson methods recover the **restarted** equation at z=0.001.
Their median restart residuals were {rows['D_resolvent']['median_restart_l1_residual']:.3g}
and {rows['E_anderson']['median_restart_l1_residual']:.3g}. The finite restart
changes the state, which explains their limited recovery of the z-to-zero
target at the strict 1e-6 threshold. All six main arms return valid probability
vectors on this run.

C0 preserves the raw partial sum as a diagnostic. Its omitted geometric tail
has mass (1-0.001)^256, about 0.774, so every C0 output fails probability validity.
The main C recurrence retains that tail at its final iterate.

### Structural limit addendum

After the primary run, an explicit-state structural solver recovered the selected
limit on **192/192** already-exposed cases. Maximum TV error was 2.55e-16, and
maximum original-matrix L1 residual was 3.89e-16. Its task score was **157/192**;
the 35 stationary wrong-task controls remain visible.

This D_limit baseline finds closed communicating classes, solves the invariant
law in each class, and computes absorption weights from the initial distribution.
It reads only P and p0. The implementation forms a generator from off-diagonal
transition rates to avoid cancellation in a tiny escape probability. Its own
diagnostics quantify the floating-point difference from I-P.

All 192 solves completed in 0.117 seconds on this host, using about 4.72 million
estimated solver FLOPs plus 0.77 million diagnostic FLOPs. Class discovery read
196,608 matrix entries. These are costs for explicitly supplied 32-state
matrices. Seven tests cover independent cycle and absorption formulas, including
epsilon=1e-16. [Full addendum receipt](results/stationary_addendum.json).

The addendum establishes the structural ceiling for this exposed finite domain.
Its post-primary timing and source hashes are retained separately from the
registered A-F results.

F reads only the matrix, initial distribution and four charged transitions.
Its ridge fit uses training-only normalization. It scores 1/32 on the finite
program family held out from fitting, and recovers zero selected limits within
the declared TV threshold. Full failed outcomes remain available.

### What the Sudoku rows mean

All 288 legal 4x4 solutions are enumerated for an independent verifier. Newly
generated 9x9 puzzles reuse LoopScope02's synchronous singles rule and a valid
solution witness; uniqueness is unchecked there. A content hash assigns each
puzzle to one split. The 9x9 solutions share the symmetry orbit of a base grid.

The matrix constructor first executes each propagation trace. The ledger charges
that work as preprocessing. Solvers then place probability on boards from the
materialized trace. Thirteen of 32 scored traces reach a completed board.
Nineteen stop unfinished, which supplies a concrete stationary-but-unsolved
control. This experiment measures recovery within an explicit trace representation.

## Implicit gradients and paired training

G trains six-dimensional tanh recurrences on synthetic teacher outputs. Every
method receives the same batches and 48 updates per root. Requested parameter
displacement is 0.05 each update, and actual displacements agree within
4.86e-17. The recurrent operator norm is capped at 0.85.

The table evaluates every trained model using its original equilibrium, which
puts the results on one task objective. Each arm's own inference objective and
a separate OOD input distribution are also retained in the raw receipts.

{gtext}

All 40 fits completed. Initial mean loss was 0.18465013. The damped surrogate
improved over exact implicit by {grad['summary']['mean_primary_effect']:.8g} in
mean loss, below G's declared 0.01 loss-scale floor. All eight paired differences
had that sign. Their magnitude remains a descriptive development result.

Exact implicit used about twice the counted multiply-add work of eight-step
BPTT and {ratio:.2f} times its measured training wall time on this small CPU
problem. The reported memory values estimate the retained tape or Krylov
arrays; model, dataset and runtime allocations are outside those estimates.
G's full training phase took {grad['runtime_seconds']:.3f} seconds on this host.

### Derivative checks

The largest relative finite-difference error across two nonlinear and six linear
checks was 6.77e-11. Nonlinear implicit gradients agreed with 256-step BPTT below
1e-12. Removing the restart factors and the initializer derivative produced
14.82% relative error; the damped surrogate had 5.24% bias on its tanh fixture.

At eigenvalue 0.9999, the 512-step gradient retained 99.75% relative error.
GMRES reached 3.72e-13 relative error in three iterations on that linear fixture.
The small representation dimension makes this a useful mechanism test for
long effective depth. Its extrapolation to larger model blocks requires their
own conditioning and operator-cost measurements.

## Exact failure witness and quantum checks

With absorption epsilon=1e-9 and restart z=0.001, the rational two-state witness
has selected-target TV distance **{slow['selected_target_tv']:.9f}** and stationary
L1 residual **{slow['stationary_residual_l1']:.9g}**. Its restart residual is exactly
zero. The wrong state's probability is also the TV error in this construction.

Twelve finite quantum-channel checks cover a unitary bit flip, dephasing and two
amplitude-damping rates. All outputs pass density-matrix validity and their
restarted equations. Slow amplitude damping retains a large distance to the
stationary target alongside a small stationary residual.

## Cost and evidence

The finite run took {finite['wall_seconds_including_generation_training_scoring']:.3f}
seconds including generation, fitting and scoring. Its process high-water mark
was {finite['process_max_rss_kib_linux'] / 1024:.2f} MiB. F's fit used approximately
23.28 million estimated dense FLOPs, with a further 17.27 million for all scored
predictions. Exact label generation and matrix construction have separate costs.

A executes its full registered 256-step budget. A cost-to-accuracy claim would
need stopping rules and matched quality for both methods. The compactification
metric in THEORY.md includes preprocessing and fitting, and records failed
quality thresholds as censored costs.

The independent source review checked the restarted gradient, predictor inputs,
Anderson budgets and task scoring. Its findings led to the mass-preserving C
arm, a split-alias repair and stable case hashes. The startup failure occurred
before fitting or scoring and remains in the receipts.

Same-host replay matched **{replay['scored_rows_primary']:,} numerical rows**, all
{replay['case_count']} generated case hashes and the fitted parameter arrays.
The semantic manifest is `{replay['semantic_manifest_sha256']}`. Timing fields
retain their run-specific identities. Cross-host equality has a separate scope.

The EvalMath instrument calibration used 64 independent linear operators and
eight matched sham pairs within each operator. Its exact-adjoint direction is
optimal by construction, so its nonpositive comparison with damping is an
expected negative control. The planner returned `REDESIGN_OR_PILOT_ONLY`.
That bounded-readout calibration and G's 0.01 loss-scale floor measure different
outcomes. CTC-01 creates no confirmation population.

## Integration

[IMPLICIT.md](docs/IMPLICIT.md) documents the matrix-free VJP kernel.
[INTEGRATION.md](docs/INTEGRATION.md) describes the callable block and tournament
receipt bridge. The native interface binds a checkpoint identity and input to
each run. A native transformer measurement needs its recurrent block and
derivative access. This execution used finite systems and small trained tanh
models; its 9x9 transition is reused from the existing LoopScope code.

![CTC-01 results](CTC01_results.png)

## Receipts

- [Finite summary](results/finite_summary.json), [all rows](results/finite_results.jsonl)
  and [case definitions](results/finite_cases.jsonl).
- [Fitted predictor costs](results/finite_learned_training.json) and
  [same-host replay audit](results/finite_replay_audit.json).
- [All G fits](results/implicit.json), [gradient checks](results/implicit_gradchecks.json)
  and [frozen G configuration](results/implicit_registration.json).
- [Rational and quantum witnesses](results/witnesses.json) and
  [EvalMath preflight](results/preflight.json).
- [Structural stationary-limit addendum](results/stationary_addendum.json).

The mathematical source papers are listed in [THEORY.md](docs/THEORY.md).
"""
    (root / "RESULTS.md").write_text(text)
    figure(root, finite, grad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    build(parser.parse_args().root)
