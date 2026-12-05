"""Fixed-rank v1 dictionary reconstruction on the native TRM recurrence.

This reference uses the public v1 ``BPDModel`` factor machinery on a private
copy of the supplied trained teacher. Only the two selected dictionaries are
fitted. Every dictionary component remains active, the residual bypass is zero,
and a learned CI network is absent. Targets come from supplied discovery edges;
fitting and prediction never query a teacher continuation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from mechinterp.bpd.components import BPDModel, PassMaskSchedule
from mechinterp.bpd.config import AblationConfig
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM


SELECTED_MODULES = ("layers.0.o_proj", "layers.0.down_proj")
REFERENCE_NAME = "v1 fixed-rank native dictionary reconstruction"


@dataclass(frozen=True)
class NativeEdge:
    """One supplied discovery transition, with an edit applied before its ACT.

    Tokens have shape ``[L]`` and each native state has shape ``[P,H]``.
    ``next_prob`` has shape ``[Q,11]``. Query indices refer to input positions,
    excluding the model's prefix. The stored initial states precede the edit.
    """

    inputs: Tensor
    z_h: Tensor
    z_l: Tensor
    action: str
    next_h: Tensor
    next_l: Tensor
    next_prob: Tensor
    query_positions: tuple[int, ...]


class V1FitError(RuntimeError):
    """A failed fit carrying the work already spent on that attempt."""

    def __init__(self, message: str, summary: dict):
        super().__init__(message)
        self.summary = summary


class V1Adapter:
    """A frozen native backbone with fitted, tied v1 factor dictionaries."""

    def __init__(
        self,
        teacher: PureSudokuTRM,
        action_deltas: Mapping[str, tuple[Tensor, Tensor]],
        *,
        rank: int,
    ) -> None:
        if len(teacher.layers) != 1 or teacher.h_cycles != 1 or teacher.l_cycles != 1:
            raise ValueError("This reference requires one block and h_cycles=l_cycles=1")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= teacher.hidden_size:
            raise ValueError("rank must be an integer in [1, hidden_size]")
        self.teacher_parameter_count = sum(p.numel() for p in teacher.parameters())
        self.rank = rank
        # BPDModel freezes its input module in place, so the copy is essential.
        self.model = deepcopy(teacher)
        self.bpd = BPDModel(
            self.model,
            {name: rank for name in SELECTED_MODULES},
            max_passes=64,
            ablation=AblationConfig(mode="zero", sphere_rescale=False),
            init_svd=True,
        )
        self.model.eval()
        self.device = self.model.embed_tokens.weight.device
        self.dtype = self.model.embed_tokens.weight.dtype
        self.state_shape = (self.model.total_len, self.model.hidden_size)
        self.action_deltas: dict[str, tuple[Tensor, Tensor]] = {}
        for action, pair in action_deltas.items():
            if not isinstance(action, str) or len(pair) != 2:
                raise ValueError("Each action must name an (H delta, L delta) pair")
            copies = []
            for delta in pair:
                value = torch.as_tensor(delta, device=self.device, dtype=self.dtype).detach().clone()
                if value.shape != self.state_shape or not torch.isfinite(value).all():
                    raise ValueError(f"Action {action!r} must contain finite deltas of shape {self.state_shape}")
                copies.append(value)
            self.action_deltas[action] = (copies[0], copies[1])
        zeros = torch.zeros(self.state_shape, device=self.device, dtype=self.dtype)
        if "clean" in self.action_deltas:
            if any(torch.count_nonzero(delta) for delta in self.action_deltas["clean"]):
                raise ValueError("The clean action must have zero displacement")
        else:
            self.action_deltas["clean"] = (zeros.clone(), zeros.clone())
        self.counters = {
            "fit_forward_calls": 0,
            "fit_act_example_steps": 0,
            "fit_input_encoding_calls": 0,
            "fit_input_encoding_examples": 0,
            "fit_full_head_forward_calls": 0,
            "fit_full_head_examples": 0,
            "fit_backward_calls": 0,
            "fit_optimizer_updates": 0,
            "prediction_requests": 0,
            "prediction_forward_calls": 0,
            "prediction_act_example_steps": 0,
            "prediction_full_head_forward_calls": 0,
            "prediction_full_head_examples": 0,
        }
        self.fit_losses: list[float] = []
        self.fit_settings: dict = {}
        self.fit_failed = False

    def _queries(self, positions: Sequence[int]) -> tuple[int, ...]:
        result = tuple(int(position) for position in positions)
        if (
            not result
            or len(set(result)) != len(result)
            or any(isinstance(p, bool) or int(p) != p for p in positions)
            or min(result) < 0
            or max(result) >= self.model.seq_len
        ):
            raise ValueError("Query positions must be distinct input indices within the sequence")
        return result

    def _initial(self, x_emb: Tensor, z_h: Tensor, z_l: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        result = []
        for value in (x_emb, z_h, z_l):
            value = torch.as_tensor(value, device=self.device, dtype=self.dtype).detach()
            if value.ndim == 2:
                value = value.unsqueeze(0)
            if value.ndim != 3 or tuple(value.shape[1:]) != self.state_shape or value.shape[0] < 1:
                raise ValueError(f"Expected [B,{self.state_shape[0]},{self.state_shape[1]}] native tensors")
            if not torch.isfinite(value).all():
                raise ValueError("Native initial tensors must be finite")
            result.append(value)
        if len({value.shape[0] for value in result}) != 1:
            raise ValueError("Native input and state batch sizes must match")
        return result[0], result[1], result[2]

    @staticmethod
    def _horizon(horizon: int) -> int:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive number of outer ACT steps")
        return horizon

    def _schedules(self, batch: int, horizon: int) -> dict[str, PassMaskSchedule]:
        """Two invocations of each selected physical matrix per outer ACT."""
        positions, _ = self.state_shape
        return {
            name: PassMaskSchedule(
                comp_mask=torch.ones(batch, 2 * horizon, positions, self.rank, device=self.device),
                delta_mask=torch.zeros(batch, 2 * horizon, positions, device=self.device),
            )
            for name in SELECTED_MODULES
        }

    def _rollout(
        self, x_emb: Tensor, z_h: Tensor, z_l: Tensor, horizon: int, *, phase: str
    ) -> tuple[Tensor, Tensor]:
        with self.bpd.masked_components(self._schedules(z_h.shape[0], horizon)):
            for _ in range(horizon):
                # Increment before execution so a failed attempt remains charged.
                self.counters[f"{phase}_forward_calls"] += 1
                self.counters[f"{phase}_act_example_steps"] += z_h.shape[0]
                z_h, z_l = self.model.act_step(z_h, z_l, x_emb, grad_last_only=False)
            if any(wrapper.calls != 2 * horizon for wrapper in self.bpd.wrappers.values()):
                raise RuntimeError("Native physical invocation count changed")
        return z_h, z_l

    def _probabilities(self, z_h: Tensor, positions: tuple[int, ...], *, phase: str) -> Tensor:
        self.counters[f"{phase}_full_head_forward_calls"] += 1
        self.counters[f"{phase}_full_head_examples"] += z_h.shape[0]
        logits = self.model.lm_head(z_h)[:, self.model.puzzle_emb_len :, :]
        return logits[:, positions, :].float().softmax(dim=-1)

    @torch.no_grad()
    def predict_probabilities(
        self,
        x_emb: Tensor,
        z_h: Tensor,
        z_l: Tensor,
        action: str,
        horizon: int,
        query_positions: Sequence[int],
    ) -> Tensor:
        """Return ``[B,Q,11]`` probabilities from an edited native continuation."""
        horizon = self._horizon(horizon)
        positions = self._queries(query_positions)
        x_emb, z_h, z_l = self._initial(x_emb, z_h, z_l)
        delta_h, delta_l = self.action_deltas[action]
        self.counters["prediction_requests"] += 1
        out_h, _ = self._rollout(x_emb, z_h + delta_h, z_l + delta_l, horizon, phase="prediction")
        return self._probabilities(out_h, positions, phase="prediction")

    @torch.no_grad()
    def predict(
        self,
        x_emb: Tensor,
        z_h: Tensor,
        z_l: Tensor,
        action: str,
        horizon: int,
        query_positions: Sequence[int],
    ) -> np.ndarray:
        """Predict edited-minus-clean full-head effects through own recurrence.

        The edit occurs once at the initial boundary. Both continuations share
        a batch and free-run for ``horizon`` ACT steps. A single example returns
        ``[Q*11]``; larger batches return ``[B,Q*11]``.
        """
        horizon = self._horizon(horizon)
        positions = self._queries(query_positions)
        x_emb, z_h, z_l = self._initial(x_emb, z_h, z_l)
        delta_h, delta_l = self.action_deltas[action]
        batch = z_h.shape[0]
        self.counters["prediction_requests"] += 1
        out_h, _ = self._rollout(
            torch.cat((x_emb, x_emb)),
            torch.cat((z_h, z_h + delta_h)),
            torch.cat((z_l, z_l + delta_l)),
            horizon,
            phase="prediction",
        )
        probabilities = self._probabilities(out_h, positions, phase="prediction")
        effect = (probabilities[batch:] - probabilities[:batch]).reshape(batch, -1).cpu().numpy()
        return effect[0] if batch == 1 else effect

    def summary(self) -> dict:
        """JSON-safe counts distinguish batch calls from per-example work."""
        params = list(self.bpd.parameters())
        buffers = list(self.bpd.buffers())
        counts = dict(self.counters)
        for phase in ("fit", "prediction"):
            counts[f"{phase}_shared_block_forward_calls"] = 2 * counts[f"{phase}_forward_calls"]
            counts[f"{phase}_shared_block_example_invocations"] = 2 * counts[f"{phase}_act_example_steps"]
            counts[f"{phase}_selected_linear_forward_calls"] = 4 * counts[f"{phase}_forward_calls"]
            counts[f"{phase}_selected_linear_example_invocations"] = 4 * counts[f"{phase}_act_example_steps"]
        return {
            "method": "v1",
            "reference": REFERENCE_NAME,
            "implementation": "mechinterp.bpd.components.BPDModel",
            "selected_modules": list(SELECTED_MODULES),
            "rank_per_module": self.rank,
            "active_components_per_module": self.rank,
            "learned_ci_network": False,
            "residual_bypass": 0.0,
            "ordinary_teacher_oracle_used": False,
            "teacher_continuation_calls": 0,
            "residual_dense_computation_occurs_with_zero_multiplier": True,
            "teacher_parameter_count": self.teacher_parameter_count,
            "adapter_parameters": sum(p.numel() for p in params if p.requires_grad),
            "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
            "frozen_native_parameters": sum(p.numel() for p in params if not p.requires_grad),
            "stored_target_weight_elements": sum(w.W_target.numel() for w in self.bpd.wrappers.values()),
            "native_model_copy_count": 1,
            "retained_teacher_object_count": 0,
            "total_unique_stored_model_tensor_elements": sum(t.numel() for t in params + buffers),
            "fixed_action_delta_elements": sum(d.numel() for pair in self.action_deltas.values() for d in pair),
            "fit_settings": dict(self.fit_settings),
            "fit_failed": self.fit_failed,
            "fit_loss_first": self.fit_losses[0] if self.fit_losses else None,
            "fit_loss_last": self.fit_losses[-1] if self.fit_losses else None,
            **counts,
        }

    def export_state(self) -> dict:
        """Return a portable tensor checkpoint suitable for ``torch.save``.

        ``model_state_dict`` uses the native model registration once, avoiding
        the alias registration that BPDModel additionally keeps for wrappers.
        """
        return {
            "format": "bpd-t02-v1-native-reference-v1",
            "native_model_config": {
                "hidden_size": self.model.hidden_size,
                "num_heads": self.model.layers[0].num_heads,
                "l_layers": len(self.model.layers),
                "h_cycles": self.model.h_cycles,
                "l_cycles": self.model.l_cycles,
                "puzzle_emb_len": self.model.puzzle_emb_len,
                "seq_len": self.model.seq_len,
            },
            "rank_per_module": self.rank,
            "selected_modules": list(SELECTED_MODULES),
            "model_state_dict": {
                name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()
            },
            "action_deltas": {
                action: tuple(delta.detach().cpu().clone() for delta in pair)
                for action, pair in self.action_deltas.items()
            },
            "summary": self.summary(),
        }


def fit_v1(
    teacher: PureSudokuTRM,
    edges: Sequence[NativeEdge],
    action_deltas: Mapping[str, tuple[Tensor, Tensor]],
    *,
    steps: int = 64,
    batch_size: int = 8,
    rank: int = 8,
    seed: int = 0,
) -> V1Adapter:
    """Fit tied native factors using supplied one-ACT discovery targets."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not edges:
        raise ValueError("At least one discovery edge is required")
    adapter = V1Adapter(teacher, action_deltas, rank=rank)
    query_positions = adapter._queries(edges[0].query_positions)
    for edge in edges:
        if adapter._queries(edge.query_positions) != query_positions:
            raise ValueError("Every discovery edge must use the same query positions")
        if edge.action not in adapter.action_deltas:
            raise ValueError(f"Unknown discovery action {edge.action!r}")
        if tuple(edge.inputs.shape) != (teacher.seq_len,) or edge.inputs.dtype != torch.long:
            raise ValueError("Discovery inputs must be one sequence of integer tokens")
        for state in (edge.z_h, edge.z_l, edge.next_h, edge.next_l):
            if tuple(state.shape) != adapter.state_shape or not torch.isfinite(state).all():
                raise ValueError("Discovery states must be finite native state tensors")
        if tuple(edge.next_prob.shape) != (len(query_positions), 11) or not torch.isfinite(edge.next_prob).all():
            raise ValueError("Discovery targets must contain finite full-head probabilities")
        if (edge.next_prob < 0).any() or (edge.next_prob > 1).any() or not torch.allclose(
            edge.next_prob.sum(dim=-1), torch.ones_like(edge.next_prob[..., 0]), atol=1e-5
        ):
            raise ValueError("Discovery full-head probabilities must sum to one")
    adapter.fit_settings = {
        "updates": steps,
        "batch_size": batch_size,
        "seed": seed,
        "optimizer": "AdamW",
        "learning_rate": 0.003,
        "weight_decay": 0.0,
        "gradient_clip_norm": 1.0,
        "initialization": "SVD",
        "loss": "0.5 * (H_MSE + L_MSE) + full_11_head_probability_MSE",
        "discovery_edges": len(edges),
        "replacement_sampling": True,
    }
    generator = torch.Generator(device="cpu").manual_seed(seed)
    parameters = adapter.bpd.component_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.0)
    try:
        for _ in range(steps):
            selected = [edges[i] for i in torch.randint(len(edges), (batch_size,), generator=generator).tolist()]

            def stack(field: str) -> Tensor:
                return torch.stack([getattr(edge, field).detach() for edge in selected]).to(adapter.device)

            inputs = stack("inputs")
            z_h, z_l = stack("z_h").to(adapter.dtype), stack("z_l").to(adapter.dtype)
            deltas_h = torch.stack([adapter.action_deltas[edge.action][0] for edge in selected])
            deltas_l = torch.stack([adapter.action_deltas[edge.action][1] for edge in selected])
            with torch.no_grad():
                adapter.counters["fit_input_encoding_calls"] += 1
                adapter.counters["fit_input_encoding_examples"] += batch_size
                x_emb = adapter.model.encode_inputs(inputs)
            optimizer.zero_grad(set_to_none=True)
            next_h, next_l = adapter._rollout(x_emb, z_h + deltas_h, z_l + deltas_l, 1, phase="fit")
            next_prob = adapter._probabilities(next_h, query_positions, phase="fit")
            loss = 0.5 * (
                F.mse_loss(next_h.float(), stack("next_h").float())
                + F.mse_loss(next_l.float(), stack("next_l").float())
            ) + F.mse_loss(next_prob, stack("next_prob").float())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite native reconstruction loss")
            adapter.fit_losses.append(float(loss.detach()))
            adapter.counters["fit_backward_calls"] += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            adapter.counters["fit_optimizer_updates"] += 1
    except (RuntimeError, FloatingPointError) as error:
        adapter.fit_failed = True
        raise V1FitError(str(error), adapter.summary()) from error
    return adapter
