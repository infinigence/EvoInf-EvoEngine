"""Experimental strict-BF16 gate/up row packing for the Pi05 compact L stage.

The fixed compact workload has 18 Gemma-2B layers and, in each layer, two
independent projections with the same input:

    M=650, K=2048, N_gate=N_up=16384

``ENGINETAILOR_PI05_L_GATE_UP_PACK=1`` concatenates the frozen gate/up rows once per
layer and changes the two projection calls into one ``F.linear`` with
``N=32768`` followed by zero-copy views.  The default is OFF.

This deliberately swaps only the two projection leaves, not the whole MLP.
The original HF MLP forward, GELU and the accepted custom ``down_proj`` remain
unchanged.  The wrappers and packed weights are cached with stable identities
so Dynamo can trace the first/second leaf pair as one GEMM without a per-call
module-identity guard miss.  They also work in eager CUDA-graph capture.

The packed copies add 2.25 GiB for all 18 BF16 layers.  They are non-persistent
runtime buffers: checkpoint/state-dict semantics and the eager oracle remain
unchanged, and the original leaves are restored in ``finally`` after every
candidate call.
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


_ENV = "ENGINETAILOR_PI05_L_GATE_UP_PACK"
_CACHE_ATTR = "_omoe_pi05_l_gate_up_pack_v1"
_OFF = frozenset(("", "0", "off", "false", "no"))
_ON = frozenset(("1", "on", "true", "yes", "gate_up", "gateup"))


def l_gate_up_pack_mode() -> str:
    """Return ``off`` or ``gate_up`` for the default-OFF environment knob."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    if raw in _OFF:
        return "off"
    if raw in _ON:
        return "gate_up"
    raise ValueError(f"{_ENV}={raw!r} not in {{off,gate_up}}")


def l_gate_up_pack_enabled() -> bool:
    return l_gate_up_pack_mode() == "gate_up"


def _weight_signature(gate_proj: nn.Module, up_proj: nn.Module) -> tuple:
    return tuple(
        (
            weight.data_ptr(),
            tuple(weight.shape),
            weight.dtype,
            weight.device.type,
            weight.device.index,
            getattr(weight, "_version", None),
        )
        for weight in (gate_proj.weight, up_proj.weight)
    )


class _PackedGateUp(nn.Module):
    """Shared one-GEMM implementation behind two ordered projection leaves.

    Gemma calls ``gate_proj(x)`` immediately before ``up_proj(x)``.  The gate
    leaf computes and retains the packed result; the up leaf returns its second
    view and clears the transient Python references.  Dynamo observes the same
    input object at both calls and emits one linear plus two slices.  A changed
    order fails loudly in eager/capture rather than reusing stale activation.
    """

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module):
        super().__init__()
        if (
            getattr(gate_proj, "bias", None) is not None
            or getattr(up_proj, "bias", None) is not None
        ):
            raise ValueError("Pi05 L gate/up projections unexpectedly have bias")
        gate_weight = gate_proj.weight
        up_weight = up_proj.weight
        if (
            gate_weight.ndim != 2
            or tuple(gate_weight.shape) != tuple(up_weight.shape)
            or gate_weight.dtype != up_weight.dtype
            or gate_weight.device != up_weight.device
        ):
            raise ValueError("Pi05 L gate/up projection weights are incompatible")

        # Keep originals reachable without registering duplicate checkpoint
        # parameters under this non-persistent runtime cache.
        object.__setattr__(self, "_gate_proj", gate_proj)
        object.__setattr__(self, "_up_proj", up_proj)
        self.in_features = int(gate_weight.shape[1])
        self.out_features = int(gate_weight.shape[0])
        self.signature = _weight_signature(gate_proj, up_proj)
        with torch.no_grad():
            packed = torch.cat(
                (gate_weight.detach(), up_weight.detach()), dim=0
            ).contiguous()
        self.register_buffer("packed_weight", packed, persistent=False)
        self._pending_input = None
        self._pending_output = None

    @property
    def extra_bytes(self) -> int:
        return self.packed_weight.numel() * self.packed_weight.element_size()

    def is_current(self, gate_proj: nn.Module, up_proj: nn.Module) -> bool:
        return self.signature == _weight_signature(gate_proj, up_proj)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        if self._pending_output is not None:
            raise RuntimeError("Pi05 packed L gate called twice before up")
        output = F.linear(x, self.packed_weight)
        self._pending_input = x
        self._pending_output = output
        return output.narrow(-1, 0, self.out_features)

    def up(self, x: torch.Tensor) -> torch.Tensor:
        if self._pending_output is None or self._pending_input is not x:
            raise RuntimeError(
                "Pi05 packed L up projection called without its matching gate"
            )
        output = self._pending_output
        result = output.narrow(-1, self.out_features, self.out_features)
        self._pending_input = None
        self._pending_output = None
        return result


class _PackedGateLeaf(nn.Module):
    def __init__(self, group: _PackedGateUp, original: nn.Module):
        super().__init__()
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_original", original)
        self.in_features = int(original.in_features)
        self.out_features = int(original.out_features)

    @property
    def weight(self):
        return self._original.weight

    @property
    def bias(self):
        return self._original.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._group.gate(x)


class _PackedUpLeaf(nn.Module):
    def __init__(self, group: _PackedGateUp, original: nn.Module):
        super().__init__()
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_original", original)
        self.in_features = int(original.in_features)
        self.out_features = int(original.out_features)

    @property
    def weight(self):
        return self._original.weight

    @property
    def bias(self):
        return self._original.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._group.up(x)


def _cached_pack(mlp: nn.Module) -> tuple[_PackedGateUp, nn.Module, nn.Module]:
    gate_proj = mlp.gate_proj
    up_proj = mlp.up_proj
    cached = getattr(mlp, _CACHE_ATTR, None)
    if (
        not isinstance(cached, tuple)
        or len(cached) != 3
        or not isinstance(cached[0], _PackedGateUp)
        or not cached[0].is_current(gate_proj, up_proj)
    ):
        group = _PackedGateUp(gate_proj, up_proj)
        cached = (
            group,
            _PackedGateLeaf(group, gate_proj),
            _PackedUpLeaf(group, up_proj),
        )
        # Runtime cache only: do not add the packed copy to state_dict().
        object.__setattr__(mlp, _CACHE_ATTR, cached)
    return cached


def _l_layers(net):
    return net.paligemma_with_expert.paligemma.language_model.layers


@contextlib.contextmanager
def install_l_gate_up_pack(net, *, mode: str | None = None, keepalive=None):
    """Temporarily install cached packed leaves on the 18 L-stage MLPs.

    The context is candidate-only and safe for both an eager CUDA-graph capture
    and the first Dynamo/Inductor trace.  Original leaves are always restored.
    ``keepalive`` can be a caller-owned list when a captured/compiled runtime
    wants to document and pin the exact cached objects it references.
    """

    selected = l_gate_up_pack_mode() if mode is None else mode
    if selected == "off":
        yield ()
        return
    if selected != "gate_up":
        raise ValueError(f"unsupported Pi05 L gate/up pack mode {selected!r}")

    from .pi05_quant_l import quant_l_mode

    if quant_l_mode() not in _OFF:
        raise RuntimeError(
            f"{_ENV}=gate_up is strict-BF16 and requires ENGINETAILOR_PI05_QUANT_L=off"
        )

    saved = []
    pinned = []
    try:
        for layer in _l_layers(net):
            mlp = layer.mlp
            if isinstance(mlp.gate_proj, _PackedGateLeaf):
                continue
            gate_proj = mlp.gate_proj
            up_proj = mlp.up_proj
            group, gate_leaf, up_leaf = _cached_pack(mlp)
            saved.append((mlp, gate_proj, up_proj))
            mlp.gate_proj = gate_leaf
            mlp.up_proj = up_leaf
            pinned.extend((group, gate_leaf, up_leaf))
        if keepalive is not None:
            keepalive.clear()
            keepalive.extend(pinned)
        yield tuple(pinned)
    finally:
        for mlp, gate_proj, up_proj in reversed(saved):
            mlp.gate_proj = gate_proj
            mlp.up_proj = up_proj
        for item in pinned:
            if isinstance(item, _PackedGateUp):
                item._pending_input = None
                item._pending_output = None


def packed_cache_bytes(net) -> int:
    """Return resident packed bytes already cached on the L-stage MLPs."""

    total = 0
    for layer in _l_layers(net):
        cached = getattr(layer.mlp, _CACHE_ATTR, None)
        if (
            isinstance(cached, tuple)
            and cached
            and isinstance(cached[0], _PackedGateUp)
        ):
            total += cached[0].extra_bytes
    return total
