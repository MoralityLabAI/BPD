"""Token-aligned, read-only native residual captures for future Lens training."""

from pathlib import Path
from sys import byteorder

from .native_semantic_gate import dump, read, sha

LAYER = 17
VISITS = (17, 29, 41)
WIDTH = 2304
SCHEMA = "lens-cat/online-native-activations/v1"
FILES = ("native_trace_activations.py", "native_trace_collection.py", "native_semantic_gate.py", "lens_native_semantics.py")


def register_capture(plan, out):
    if out.exists():
        raise FileExistsError(out)
    dump(out, {"schema": SCHEMA, "original_plan_sha256": sha(plan / "plan.json"),
               "source_sha256": {name: sha(Path(__file__).with_name(name)) for name in FILES},
               "site": "model.layers.17 input residual stream", "visits_zero_indexed": VISITS,
               "dtype": "bfloat16", "byte_order": "little", "hidden_width": WIDTH,
               "alignment": "Joined by case_id and output ordinal. Ordinal 0 captures every prompt position. "
                            "Later ordinals capture the previously emitted token as it is consumed. "
                            "EOS is recorded as output and never fed back as input.",
               "scope": "Read-only capture. Previously committed tokens are matched exactly before backfilling."})


def capture_registration(path, plan):
    registration = read(path)
    expected = (SCHEMA, sha(plan / "plan.json"), list(VISITS), "bfloat16", "little", WIDTH)
    actual = tuple(registration[key] for key in ("schema", "original_plan_sha256", "visits_zero_indexed",
                                                  "dtype", "byte_order", "hidden_width"))
    if actual != expected or set(registration["source_sha256"]) != set(FILES):
        raise ValueError("activation registration differs from the original trace contract")
    return registration


class VisitCapture:
    def __init__(self, model):
        cfg = model.model.config
        geometry = (cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes, cfg.hidden_size)
        if geometry != (6, 18, 3, WIDTH) or not 6 <= LAYER < 18 or byteorder != "little":
            raise ValueError("unexpected native visit geometry or byte order")
        self.layer = model.model.layers[LAYER]
        self.frames = None

    def __enter__(self):
        self.handle = self.layer.register_forward_pre_hook(self.hook, with_kwargs=True)
        return self

    def __exit__(self, *_):
        self.handle.remove()

    def hook(self, _layer, args, kwargs):
        import torch

        if self.frames is None:
            return
        if args and "hidden_states" in kwargs:
            raise ValueError("ambiguous native layer input")
        state = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(state) or state.dtype != torch.bfloat16 or state.shape != (1, self.positions, WIDTH):
            raise ValueError("unexpected native residual dtype or shape")
        if len(self.frames) >= len(VISITS):
            raise ValueError("extra layer-17 invocation")
        bits = state[0].detach().to("cpu", copy=True).contiguous().view(torch.uint8).numpy().tobytes()
        self.frames.append(bits)

    def advance(self, decoder, ordinal):
        prompt_length = len(decoder.prompt_ids)
        start = 0 if ordinal == 0 else prompt_length + ordinal - 1
        self.positions = prompt_length if ordinal == 0 else 1
        self.frames = []
        try:
            token = decoder.advance()
            if len(self.frames) != len(VISITS):
                raise ValueError("expected the three actual layer-17 invocations")
            return token, (start, self.positions, self.frames)
        finally:
            self.frames = None
