# Matched delivered-dose sham, before fresh native runs

The scale-search replay failed on all four roots because it chose a component
slightly below the nominal dose while still constructing shams at the nominal
dose. The full `offline-v3` and chart receipts are retained. This is a
geometry implementation error, not a reason to change thresholds.

The sham construction now targets the measured snapped component norm and its
radial projection, before lattice snapping, while all admission comparisons
remain against the original frozen 0.05 nominal dose and unchanged thresholds.
The result remains adaptively designed on exposed 08B states, and must pass
the unchanged four-root calibration gate before any fresh native run.
