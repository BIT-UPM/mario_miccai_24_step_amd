"""Automatic mixed-precision gradient scaler with gradient norm computation and clipping."""

from __future__ import annotations

import torch
from torch import inf


class NativeScalerWithGradNormCount:
    """Wrapper around ``torch.cuda.amp.GradScaler`` supporting gradient clipping and logging."""

    state_dict_key = "amp_scaler"

    def __init__(self, use_amp: bool = False) -> None:
        self.use_amp = use_amp
        self._scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def __call__(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        model: torch.nn.Module,
        clip_grad: float | None = None,
        print_norms: bool = False,
    ) -> torch.Tensor:
        self._scaler.scale(loss).backward()
        parameters = list(model.parameters())
        self._scaler.unscale_(optimizer)

        if clip_grad is not None and clip_grad > 0:
            norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            if print_norms:
                print_norm_grads(model)
        else:
            norm = get_grad_norm_(parameters)

        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self) -> dict:
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    """Compute the total gradient norm across parameters with non-None gradients."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.0)
    device = parameters[0].grad.device
    if norm_type == inf:
        return max(p.grad.detach().abs().max().to(device) for p in parameters)
    return torch.norm(
        torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
        norm_type,
    )


def print_norm_grads(model: torch.nn.Module) -> None:
    """Print overall and backbone encoder gradient norms."""
    all_params = list(model.parameters())
    norm_grad_net = get_grad_norm_(all_params).item()
    encoder = getattr(model, "net", None)
    if encoder is not None:
        norm_grad_enc = get_grad_norm_(list(encoder.parameters())).item()
        print(f"Norm grad net: {norm_grad_net:.4f}, Norm grad enc: {norm_grad_enc:.4f}")
    else:
        print(f"Norm grad net: {norm_grad_net:.4f}")
