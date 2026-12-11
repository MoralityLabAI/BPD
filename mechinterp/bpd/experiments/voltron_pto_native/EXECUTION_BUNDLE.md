# EXECUTION BUNDLE — `BPD/mechinterp/bpd/experiments/voltron_pto_native`

## Unit Tests
```powershell
python test_stage_ef_unit.py
```

## Executed Stage Commands
```powershell
# Stage E: Cross-model BPD translators and Goblin recurrence interventions
python stage_e_cross_bpd.py `
  --voltron-dir D:\models\voltron-1.2-mini `
  --goblin-weights C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors `
  --goblin-tok C:\Users\patri\aleph-100m-export\llama24 `
  --max-new-tokens 96 --alpha 0.25 `
  --out receipts\stage_e_cross_bpd.json

# Stage F: Native PTO real-trace subspace tuning & DataGoblin Thermo-RL sweep
python stage_f_pto.py `
  --voltron-dir D:\models\voltron-1.2-mini `
  --goblin-weights C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors `
  --goblin-tok C:\Users\patri\aleph-100m-export\llama24 `
  --steps 20 `
  --out receipts\stage_f_pto.json
```
