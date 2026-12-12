import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from run import base, old, overlays, sha, work

name = "model.llm.layers.17.attn.wq_du.weight"
source = Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors")
factors = old / "work/native-gpu-fit/fit.safetensors"
source_meta = json.loads(factors.with_suffix(".json").read_bytes())
checkpoint_sha256 = json.loads((base / "run.json").read_bytes())["model_sha256_prior"]
assert source_meta["identity"]["checkpoint_sha256"] == checkpoint_sha256
assert source_meta["fit_sha256"] == sha(factors)
torch.set_num_threads(4)
with source.open("rb") as stream:
    size = int.from_bytes(stream.read(8), "little")
    record = json.loads(stream.read(size))[name]
    start, stop = record["data_offsets"]
    stream.seek(8 + size + start)
    data = bytearray(stream.read(stop - start))
assert record["dtype"] == "BF16" and record["shape"] == [3072, 2304]
dense = torch.frombuffer(data, dtype=torch.bfloat16).reshape(record["shape"]).float()
learned = load_file(overlays["learned"])[name].float()
controls = load_file(factors)
key = "model.layers.17.self_attn.q_proj.linear."
read, write = (controls[key+v].float() for v in ("V", "U"))
assert (tuple(read.shape), tuple(write.shape)) == ((2304, 8), (8, 3072))
bpd = (read @ write).T.contiguous()
save_file({name: bpd.bfloat16()}, str(overlays["bpd-static"]))
gen = torch.Generator().manual_seed(7124)
perm = torch.randperm(dense.shape[0], generator=gen)
sign = torch.randint(2, (dense.shape[0],), generator=gen).float() * 2 - 1
meta = dict(source_checkpoint_sha256=checkpoint_sha256, factor_file_sha256=sha(factors), rotation_seed=7124,
            companion_dose="||R(W_edit-W_dense)x||_2 matches unrotated dose for any x before BF16/FP16 runtime rounding",
            bpd_static="Site-17 VU only, with residual, dynamic masking and normalization omitted for this diagnostic")
calendar = old / "work/inky-calendar-long/factors-32.safetensors"
calendar_history = json.loads(calendar.with_name("training.json").read_bytes())
calendar_meta = next(c for c in calendar_history["checkpoints"] if c["step"] == 32)
cl01 = old / "work/bpd-cl01-native/seed-151/ck-32.safetensors"
cl01_history = json.loads(cl01.with_name("receipt.json").read_bytes())
assert cl01_history["cfg"]["c_per_module"] == {"model.layers.17.self_attn.q_proj.linear": 8}
sources = {
    "calendar-32": (calendar, calendar_meta["sha256"]),
    "cl01-32": (cl01, cl01_history["snapshots"]["32"]["sha256"]),
}
shams = {"sham": learned, "bpd-static-sham": bpd.bfloat16().float()}
svd = load_file(overlays["svd"])[name].float()
meta["additional_static_diagnostics"] = {}
for arm, (source, expected) in sources.items():
    assert sha(source) == expected
    f = load_file(source)
    assert tuple(f["V"].shape) == (2304, 8) and tuple(f["U"].shape) == (8, 3072)
    # Retain the frozen factors, omitting the original intervention-specific gate and residual.
    weight = (f["V"].float() @ f["U"].float()).T.bfloat16().contiguous()
    save_file({name: weight}, str(overlays[arm]))
    shams[arm + "-sham"] = weight.float()
    meta["additional_static_diagnostics"][arm] = dict(
        factors_sha256=expected,
        encoded_overlay_sha256=sha(overlays[arm]),
        relative_operator_frobenius_distance_to_rank8_SVD=float((weight.float()-svd).norm()/svd.norm()),
    )
meta["bpd_static_relative_operator_frobenius_distance_to_rank8_SVD"] = float(
    (bpd.bfloat16().float()-svd).norm()/svd.norm())
for arm, weight in shams.items():
    delta = weight - dense
    rotated = delta[perm, :] * sign[:, None]
    native_sham = (dense + rotated).bfloat16().contiguous()
    save_file({name: native_sham}, str(overlays[arm]))
    meta[arm] = dict(
        encoded_overlay_sha256=sha(overlays[arm]),
        delta_frobenius_f32=float(delta.norm()),
        sham_delta_frobenius_bf16=float((native_sham.float()-dense).norm()),
        rounding_relative_frobenius_error=float((native_sham.float()-dense-rotated).norm()/rotated.norm()))
meta["bpd_static_overlay_sha256"] = sha(overlays["bpd-static"])
(work / "preparation.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(meta)



