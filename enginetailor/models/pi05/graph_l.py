"""Outer CUDA-graph replay for the already-compiled Pi05 L-prefix.

``torch.compile`` fuses the fixed-shape Gemma L-prefix, but Inductor does not
apply its own CUDA graph because ``_KVBuffer.update`` mutates the persistent KV
inputs.  The opt-in ``ENGINETAILOR_PI05_L_OUTER_GRAPH=1`` path therefore captures the
*warmed compiled callable* manually.  It preserves the two properties the
existing Pi05 A graph relies on:

* prefix embeddings, mask, position ids, and every KV tensor have stable
  addresses during capture and replay;
* every request refreshes the embedding contents before replay, while invariant
  orchestration-cache mask/position tensors avoid redundant copies when their
  source object and version are unchanged.

The fixed FlashInfer-L plan is prepared and warmed by ``Pi05Compiled`` before
this helper runs.  Its 18 distinct output buffers remain owned by that plan, so
capturing the opaque custom-op calls does not change their functional aliasing
contract.  The final compiled-L output is also retained here because CUDA graph
outputs must stay alive for the graph lifetime, even though Pi05 only consumes
the graph-written KV.

This module performs no CUDA work at import time.  Capture is lazy, default OFF,
and failures are handled by ``Pi05Compiled`` by falling back to the ordinary
compiled callable.
"""
from __future__ import annotations

import os
from typing import Any

import torch


_OFF = frozenset(("", "0", "false", "no", "off"))


def l_outer_graph_enabled() -> bool:
    """Whether the default-OFF compiled-L outer graph is requested."""

    return os.environ.get("ENGINETAILOR_PI05_L_OUTER_GRAPH", "0").strip().lower() not in _OFF


def l_outer_graph_strict() -> bool:
    """Whether capture/replay failures should raise instead of falling back."""

    return (
        os.environ.get("ENGINETAILOR_PI05_L_OUTER_GRAPH_STRICT", "0").strip().lower()
        not in _OFF
    )


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Return a mutation version when PyTorch tracks one.

    Inference tensors deliberately have no version counter.  They therefore
    never take the metadata-copy elision path: fail-safe copying is cheaper than
    risking a stale captured mask.
    """

    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _input_signature(*tensors: torch.Tensor) -> tuple[Any, ...]:
    """Shape/dtype/device contract seen by the static compiled-L buffers."""

    return tuple(
        (tuple(tensor.shape), tensor.dtype, tensor.layout, str(tensor.device))
        for tensor in tensors
    )


def _kv_address_signature(kv) -> tuple[Any, ...] | None:
    """Addresses and tensor contracts the captured KV writes target."""

    if not hasattr(kv, "key_cache") or not hasattr(kv, "value_cache"):
        return None
    return tuple(
        (
            tensor.data_ptr(),
            tuple(tensor.shape),
            tensor.dtype,
            str(tensor.device),
        )
        for tensors in (kv.key_cache, kv.value_cache)
        for tensor in tensors
    )


class Pi05CompiledLGraph:
    """Own static L inputs and one CUDA graph around a compiled L callable."""

    warmup_iters = 3

    def __init__(
        self,
        compiled_l,
        kv,
        device,
        *,
        execution_signature=None,
    ):
        self.compiled_l = compiled_l
        self.kv = kv
        self.device = torch.device(device)
        # Includes opaque runtime state not represented by tensor metadata, most
        # importantly the FlashInfer split-KV plan captured by compiled L.
        self.execution_signature = execution_signature
        self.graph = None
        self.output_static = None
        self.prefix_embs_static = None
        self.mask_static = None
        self.position_ids_static = None
        self.signature = None
        self._mask_source = None
        self._mask_source_version = None
        self._position_source = None
        self._position_source_version = None
        # Lightweight diagnostics consumed by the GPU probe.
        self.capture_count = 0
        self.replay_count = 0
        self.mask_copy_count = 0
        self.position_copy_count = 0

    @staticmethod
    def signature_for(
        prefix_embs,
        mask,
        position_ids,
        *,
        kv=None,
        execution_signature=None,
    ) -> tuple[Any, ...]:
        signature = _input_signature(prefix_embs, mask, position_ids)
        if kv is not None:
            signature = (signature, ("kv_addresses", _kv_address_signature(kv)))
        if execution_signature is not None:
            signature = (signature, ("execution", execution_signature))
        return signature

    @staticmethod
    def _source_unchanged(tensor, source, version) -> bool:
        if tensor is not source or version is None:
            return False
        return _tensor_version(tensor) == version

    def _remember_metadata_sources(self, mask, position_ids) -> None:
        # Strong references prevent Python id reuse from ever qualifying as a
        # same-source cache hit.
        self._mask_source = mask
        self._mask_source_version = _tensor_version(mask)
        self._position_source = position_ids
        self._position_source_version = _tensor_version(position_ids)

    def _capture(self, prefix_embs, mask, position_ids) -> None:
        """Compile/warm first, then capture exactly one fixed-address call."""

        self.prefix_embs_static = prefix_embs.clone().contiguous()
        self.mask_static = mask.clone().contiguous()
        self.position_ids_static = position_ids.clone().contiguous()
        self.signature = self.signature_for(
            prefix_embs,
            mask,
            position_ids,
            kv=self.kv,
            execution_signature=self.execution_signature,
        )
        self._remember_metadata_sources(mask, position_ids)

        # The first invocation performs any Dynamo/Inductor compilation outside
        # capture.  A side-stream warmup then materializes exact-shape runtime
        # workspaces/autotune state, matching the proven Pi05 A-graph substrate.
        self.output_static = self.compiled_l(
            self.prefix_embs_static,
            self.mask_static,
            self.position_ids_static,
        )
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(self.warmup_iters):
                self.output_static = self.compiled_l(
                    self.prefix_embs_static,
                    self.mask_static,
                    self.position_ids_static,
                )
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.output_static = self.compiled_l(
                self.prefix_embs_static,
                self.mask_static,
                self.position_ids_static,
            )
        self.graph = graph
        self.capture_count += 1

    def _rebuild(self, prefix_embs, mask, position_ids) -> None:
        # Shape/signature changes are rare.  Synchronize before releasing the old
        # graph's allocations so an in-flight replay cannot lose its buffers.
        if self.graph is not None:
            torch.cuda.synchronize()
        self.graph = None
        self.output_static = None
        self.prefix_embs_static = None
        self.mask_static = None
        self.position_ids_static = None
        self._capture(prefix_embs, mask, position_ids)

    def run(self, prefix_embs, mask, position_ids) -> None:
        """Refresh current request contents and fill the persistent KV.

        The capture invocation itself serves the first request.  Later calls
        always copy content-varying embeddings, selectively refresh metadata,
        and replay.  A changed shape/dtype/device contract rebuilds the graph.
        """

        signature = self.signature_for(
            prefix_embs,
            mask,
            position_ids,
            kv=self.kv,
            execution_signature=self.execution_signature,
        )
        if self.graph is None or self.signature != signature:
            self._rebuild(prefix_embs, mask, position_ids)
            return

        self.prefix_embs_static.copy_(prefix_embs)
        if not self._source_unchanged(
            mask, self._mask_source, self._mask_source_version
        ):
            self.mask_static.copy_(mask)
            self.mask_copy_count += 1
            self._mask_source = mask
            self._mask_source_version = _tensor_version(mask)
        if not self._source_unchanged(
            position_ids,
            self._position_source,
            self._position_source_version,
        ):
            self.position_ids_static.copy_(position_ids)
            self.position_copy_count += 1
            self._position_source = position_ids
            self._position_source_version = _tensor_version(position_ids)
        self.graph.replay()
        self.replay_count += 1
