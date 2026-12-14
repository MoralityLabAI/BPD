# Native Nanbeige feedback replay

Run from the repository root with Python 3.12 and the pinned runtime overlays in the [original Windows replay](../nan_theta01/WORKSTATION_REPLAY.md). Use the hash-verified Nanbeige4.3-3B snapshot at `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`, its original native Qwen LAPE witness, the Theta-200M snapshot at `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` and its upstream source, and the same 24-vector WeMM output as in the [embedding replay](NAN_THETA01_REPLAY_WINDOWS.md). Use fresh output directories below an existing scratch root.

Set `PYTHONPATH` to the Qwen runtime, Nanbeige runtime and Theta source `src` during CPU preparation. Give every variable below its local absolute path. With the CUDA overlay before the Nanbeige runtime on `PYTHONPATH`, rerun the two GPU workers in sequence. The recorded runtime was Transformers 4.51.1 and PyTorch 2.10.0+cu128. The supervisor checks the RTX 5080 admission conditions and stops at the same thermal or memory limits as the original Nanbeige runs.

```powershell
$module = "research.bpd_foundations.wemm_theta01"
$prep = Join-Path $scratch "nan-native-prep"
$final = Join-Path $scratch "nan-native-final"
$boundary = Join-Path $scratch "nan-native-boundary"
$env:PYTHONPATH = "$qwenRuntime;$nanRuntime;$thetaSource/src"
python -B -m "$module.prepare_nan_native_feedback" --snapshot $snapshot --theta-checkpoint $theta --theta-source $thetaSource --wemm $wemm --out $prep

$env:PYTHONPATH = "$cudaOverlay;$nanRuntime"
python -B -m "$module.supervise_nan_native_feedback" --snapshot $snapshot --preparation $prep --out $final
python -B -m "$module.audit_nan_native_feedback" $final "$final/audit.json" "$final/preflight_input.json"
python -B $evalmath --pilot "$final/preflight_input.json" --strict --report --out "$final/preflight.json"

python -B -m "$module.supervise_nan_native_feedback" --calibrate-boundary --snapshot $snapshot --preparation $prep --out $boundary
python -B -m "$module.audit_nan_boundary" $boundary "$boundary/audit.json"
python -B -m unittest discover -s research/bpd_foundations/wemm_theta01 -v
```

Use EvalMath commit `814bc8f`. The recorded strict preflight script hash was `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`. A nonzero strict exit is expected for the recorded final-visit pilot. The workers and audits write numerical bundles locally. The repository includes the aggregate metrics, registered prompt inputs, and content hashes for those bundles.

## Answer-sensitive first-visit BPD selection

Use a fresh calibration output and the same `$prep` and runtime pins. The component run uses activation recomputation during backward to stay under the same GPU limit. It selects the native weight window and component mask exclusively from its own fit roster. Build the three Theta bases on CPU after the independent audit, using the original full V coordinates when encoding and decoding the selected window.

```powershell
$calibration = Join-Path $scratch "nan-native-bpd-calibration"
$componentTheta = Join-Path $scratch "nan-native-bpd-theta"
$env:PYTHONPATH = "$cudaOverlay;$nanRuntime"
python -B -m "$module.supervise_nan_native_feedback" --calibrate-components --snapshot $snapshot --preparation $prep --out $calibration
python -B -m "$module.audit_nan_components" $calibration "$calibration/audit.json"

$env:PYTHONPATH = "$qwenRuntime;$nanRuntime;$thetaSource/src"
python -B -m "$module.prepare_nan_component_theta" --calibration $calibration --snapshot $snapshot --theta-checkpoint $theta --theta-source $thetaSource --wemm $wemm --out $componentTheta
python -B -m "$module.audit_nan_components" $calibration "$componentTheta/audit.json" --theta $componentTheta
```

## Repair with the frozen direct lesion

Use the exact calibration and Theta readout bundles recorded in the [repair protocol](NAN_BOUNDARY_REPAIR_PROTOCOL.md). The runner validates both hashes before materializing the native model. It streams only the token embedding for capture, runs in groups of 16, and recomputes second-visit activations during fit backpropagation. It scores the development prompts after all nine proposals finish fitting.

```powershell
$repair = Join-Path $scratch "nan-native-direct-lesion-repair"
$env:PYTHONPATH = "$cudaOverlay;$nanRuntime"
python -B -m "$module.supervise_nan_native_feedback" --repair-boundary --snapshot $snapshot --calibration $calibration --preparation $componentTheta --out $repair
python -B -m "$module.audit_nan_boundary_repair" $repair $calibration $componentTheta "$repair/audit.json" "$repair/preflight_input.json"
python -B $evalmath --pilot "$repair/preflight_input.json" --strict --report --out "$repair/preflight.json"
```
