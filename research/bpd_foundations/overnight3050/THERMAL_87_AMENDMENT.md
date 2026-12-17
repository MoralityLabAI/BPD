# User-authorized 87 C thermal amendment

On 2026-12-09 the user explicitly directed increasing the stop limit to
87 C and resuming. This amends the 82 C software threshold for the current
bounded provisioning and research session only. It does not change the
hardware temperature target, fan settings, power limits, clock settings or
any other resource or scientific gate. The existing absolute 18:44:06
Asia/Taipei session end and 17:44:06 audit cutoff remain unchanged.

At registration the RTX 3050 reported 65 C current, 87 C target, 97 C
slowdown, 100 C shutdown and 105 C maximum operating temperature. The target
is a hardware control target, not a damage threshold. Supervisors must stop
at the minimum of 87 C and any lower reported applicable GPU temperature
threshold, refuse to start when no relevant hardware threshold can be read,
retain telemetry, and continue enforcing the live 3 GiB lease where required,
2 GiB PyTorch allocator, >=2 GiB free host RAM, process-tree and output caps.
Their default remains 82 C unless this amendment is explicitly selected.

Resume only the interrupted, hash-verified model provisioning from retained
partial inputs. A transfer may pause below the stop to reduce the chance of
hitting it. The prior stopped Dory pilot's no-restart registration remains
in force; no confirmation, cloud inference, additional models, or merge is
authorized. All earlier thermal stops and partial outcomes remain recorded.
