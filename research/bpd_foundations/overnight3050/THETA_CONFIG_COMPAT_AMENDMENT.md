# Theta configuration compatibility amendment

The first real Theta-200M smoke failed before model weights loaded: the pinned
`ThetaConfig` has required `d_model` and `num_layers` arguments, whereas the
installed Transformers 4.57.6 configuration serializer attempted to create
the class without arguments while formatting its log message. The failure,
exit status, resource telemetry and released lease are retained.

The probe now sets Transformers' documented `has_no_defaults_at_init` flag
on that pinned configuration class before calling the upstream loader. This
only changes configuration-difference serialization; it does not replace
checkpoint data, alter the architecture or modify the pinned upstream source.
The compatibility flag is recorded in each subsequent probe receipt. Before
retrying, check the actual local configuration still reports d_model 1024
and eight layers and serializes successfully. The same smoke, parity,
finite-difference, VJP, resource and diagnostic-only gates remain binding.

The real local configuration passed that serialization check with the stated
dimensions, and six configuration, lease and thermal guard tests passed.
The failed smoke and subsequent checks are retained in
`receipts/theta_real_smoke/`. No checkpoint weights were loaded by the
configuration-only check.
