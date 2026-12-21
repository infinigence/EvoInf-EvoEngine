"""One fixed-shape CUDA graph for compiled-L followed by all ten A steps.

The established Pi05 candidate launches a compiled L graph and then replays a
one-step A graph ten times from Python.  ``ENGINETAILOR_PI05_FULL_OUTER_GRAPH=1`` removes
those L→A and A→A launch seams by recording the warmed compiled-L callable and
the ten *raw* A kernel sequences into one parent CUDA graph.

This deliberately does not replay an already-instantiated child graph while a
parent stream capture is active.  ``cudaGraphLaunch``-during-capture support is
version-dependent in CUDA/PyTorch and fails on some deployed stacks.  Instead,
``Pi05DenoiseGraph.prepare_capture`` and ``capture_scope`` expose the exact
accepted A fusion, AdaRMS-table, and FlashInfer setup without creating the
one-step child graph.  The result is a flat graph and has no nested child-graph
requirement.

Version 1 begins after V: current-request prefix embeddings and noise are copied
into stable buffers, then L and exactly ten A steps replay as one unit.  It is
default OFF, CUDA-only, and requires the invariant orchestration cache.  The
owner falls back to the unchanged compiled-L/manual-A route after any capture or
replay failure unless ``ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT=1``.

VERDICT (2026-07-28, Jetson AGX Orin sm_87): KEPT / REJECTED.  The one allowed
capture repair adds an initial replay because capture left ``output_static``
zeroed until replay on the target.  That made the configured gate pass at
7.812e-3 relative error, but the exact product probe rejected the candidate
before timing: graph ON changed the reproduced checkpoint output by 3.906e-3
on seed 0 and 5.882e-3 on fresh seed 1.  It therefore has no accepted e2e
speedup or SLA result and remains default OFF.  Reopen only if a flat replay can
preserve the compiled-L/manual-A arithmetic order closely enough to satisfy the
probe's ON/OFF stability contract.
"""
from __future__ import annotations

import contextlib
import os
from typing import Any

import torch


_OFF = frozenset(("", "0", "false", "no", "off"))
FULL_OUTER_FLOW_STEPS = 10


def full_outer_graph_enabled() -> bool:
    """Whether the default-OFF L→10×A graph is requested."""

    return (
        os.environ.get("ENGINETAILOR_PI05_FULL_OUTER_GRAPH", "0").strip().lower()
        not in _OFF
    )


def full_outer_graph_strict() -> bool:
    """Whether an ineligible contract or capture failure must raise."""

    return (
        os.environ.get("ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT", "0").strip().lower()
        not in _OFF
    )


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _tensor_signature(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.layout,
        str(tensor.device),
    )


def _kv_address_signature(kv) -> tuple[Any, ...] | None:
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


def _denoise_tensors(denoise_cache):
    mask, position_ids, (cos, sin) = denoise_cache
    return mask, position_ids, cos, sin


class Pi05FullOuterGraph:
    """Own stable V outputs/noise and one flat compiled-L→10×A CUDA graph."""

    warmup_iters = 3
    flow_steps = FULL_OUTER_FLOW_STEPS

    def __init__(
        self,
        compiled_l,
        a_graph,
        device,
        *,
        flashinfer_l=None,
        execution_signature=None,
    ):
        self.compiled_l = compiled_l
        self.a_graph = a_graph
        self.net = a_graph.net
        self.kv = a_graph.kv
        self.device = torch.device(device)
        self.flashinfer_l = flashinfer_l
        self.execution_signature = execution_signature

        self.graph = None
        self.l_output_static = None
        self.output_static = None
        self.prefix_embs_static = None
        self.mask_static = None
        self.position_ids_static = None
        self.x_static = None
        self.signature = None

        self._mask_source = None
        self._mask_source_version = None
        self._position_source = None
        self._position_source_version = None
        self._denoise_sources = None
        self._denoise_versions = None
        self._all_conds_source = None
        self._all_conds_version = None
        self._a_keepalive = None

        self.capture_count = 0
        self.replay_count = 0
        self.prefix_copy_count = 0
        self.noise_copy_count = 0
        self.mask_copy_count = 0
        self.position_copy_count = 0

    @staticmethod
    def signature_for(
        prefix_embs,
        mask,
        position_ids,
        x0,
        all_conds,
        *,
        kv=None,
        execution_signature=None,
    ) -> tuple[Any, ...]:
        signature = tuple(
            _tensor_signature(t)
            for t in (prefix_embs, mask, position_ids, x0, all_conds)
        )
        if kv is not None:
            signature = (signature, ("kv_addresses", _kv_address_signature(kv)))
        if execution_signature is not None:
            signature = (signature, ("execution", execution_signature))
        return signature

    @staticmethod
    def _source_unchanged(tensor, source, version) -> bool:
        return (
            tensor is source
            and version is not None
            and _tensor_version(tensor) == version
        )

    def _remember_sources(
        self, mask, position_ids, denoise_cache, all_conds
    ) -> None:
        self._mask_source = mask
        self._mask_source_version = _tensor_version(mask)
        self._position_source = position_ids
        self._position_source_version = _tensor_version(position_ids)
        self._denoise_sources = tuple(_denoise_tensors(denoise_cache))
        self._denoise_versions = tuple(
            _tensor_version(tensor) for tensor in self._denoise_sources
        )
        self._all_conds_source = all_conds
        self._all_conds_version = _tensor_version(all_conds)

    def _l_scope(self):
        if self.flashinfer_l is None:
            return contextlib.nullcontext()
        from enginetailor.backends.pi05_flashinfer_attn import activate_l_compiled_prefill

        return activate_l_compiled_prefill(self.flashinfer_l)

    def _a_raw_step(self, x, all_conds, step):
        a_graph = self.a_graph
        if a_graph.step_idx is not None:
            last_row = a_graph._adarms_steps - 1
            a_graph.step_idx.fill_(step if step <= last_row else last_row)
            cond = a_graph.cond_static
        else:
            a_graph.cond_static.copy_(all_conds[step : step + 1])
            cond = a_graph.cond_static
        return self.net.denoise_step(
            self.kv, x, a_graph.denoise_cache, cond
        )

    def _capture(
        self,
        prefix_embs,
        mask,
        position_ids,
        x0,
        denoise_cache,
        all_conds,
    ) -> None:
        if int(all_conds.shape[0]) != self.flow_steps:
            raise ValueError(
                f"full outer graph requires exactly {self.flow_steps} "
                f"conditioning rows, got {int(all_conds.shape[0])}"
            )
        if self.a_graph.graph is not None:
            raise RuntimeError(
                "full outer graph must capture before the one-step A child graph"
            )

        self.prefix_embs_static = prefix_embs.clone().contiguous()
        self.mask_static = mask.clone().contiguous()
        self.position_ids_static = position_ids.clone().contiguous()
        self.x_static = x0.clone().contiguous()
        self.signature = self.signature_for(
            prefix_embs,
            mask,
            position_ids,
            x0,
            all_conds,
            kv=self.kv,
            execution_signature=self.execution_signature,
        )
        self._remember_sources(mask, position_ids, denoise_cache, all_conds)

        # Compile and execute L once before constructing the A resources: the
        # KV-cat fuser must snapshot real, freshly-filled prefix KV.
        with self._l_scope():
            _ = self.compiled_l(
                self.prefix_embs_static,
                self.mask_static,
                self.position_ids_static,
            )
        self.kv._actual_seq_len = self.a_graph.prefix_len
        self.a_graph.refresh_denoise_cache(denoise_cache)
        self.a_graph.prepare_capture(
            self.x_static, all_conds[0:1], all_conds
        )

        # Both ContextVars may be active together: L and A use distinct custom
        # ops, while the module substitutions in capture_scope touch only the
        # action expert.  All Python state is restored when capture finishes.
        with self._l_scope(), self.a_graph.capture_scope():
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                for _ in range(self.warmup_iters):
                    _ = self.compiled_l(
                        self.prefix_embs_static,
                        self.mask_static,
                        self.position_ids_static,
                    )
                if self.a_graph._kvcat_fuser is not None:
                    self.a_graph._kvcat_fuser.refill_prefix()
                for _ in range(self.warmup_iters):
                    _ = self._a_raw_step(self.x_static, all_conds, 0)
            torch.cuda.current_stream().wait_stream(side_stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.l_output_static = self.compiled_l(
                    self.prefix_embs_static,
                    self.mask_static,
                    self.position_ids_static,
                )
                if self.a_graph._kvcat_fuser is not None:
                    self.a_graph._kvcat_fuser.refill_prefix()
                x = self.x_static
                for step in range(self.flow_steps):
                    v = self._a_raw_step(x, all_conds, step)
                    x = x - v / self.flow_steps
                self.output_static = x
            self.graph = graph

        # A/B probes may temporarily take the ordinary one-step-A route, whose
        # preparation overwrites these attributes.  Pin every allocation read by
        # this already-captured graph so returning to the ON arm stays valid.
        self._a_keepalive = (
            self.a_graph.step_idx,
            self.a_graph._adarms_built,
            self.a_graph._kvcat_fuser,
            self.a_graph._quant_wraps,
            self.a_graph._a_megakernel_wraps,
            self.a_graph._a_seam_wraps,
            self.a_graph._flashinfer_a,
            self.a_graph.denoise_cache,
        )
        self.capture_count += 1

    def _denoise_sources_unchanged(self, denoise_cache) -> bool:
        tensors = tuple(_denoise_tensors(denoise_cache))
        if self._denoise_sources is None or self._denoise_versions is None:
            return False
        return all(
            self._source_unchanged(tensor, source, version)
            for tensor, source, version in zip(
                tensors, self._denoise_sources, self._denoise_versions
            )
        )

    def _refresh_inputs(
        self,
        prefix_embs,
        mask,
        position_ids,
        x0,
        denoise_cache,
        all_conds,
    ) -> None:
        # Every request carries fresh V output and noise.
        self.prefix_embs_static.copy_(prefix_embs)
        self.prefix_copy_count += 1
        self.x_static.copy_(x0)
        self.noise_copy_count += 1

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

        # The full graph is intentionally coupled to the invariant orchestration
        # cache.  Recapturing a changed FlashInfer packed mask or AdaRMS table in
        # place would be unsafe and would hide a contract drift.
        if not self._denoise_sources_unchanged(denoise_cache):
            raise RuntimeError(
                "full outer graph orchestration tensors changed after capture"
            )
        if not self._source_unchanged(
            all_conds, self._all_conds_source, self._all_conds_version
        ):
            raise RuntimeError(
                "full outer graph conditioning table changed after capture"
            )

    def run(
        self,
        prefix_embs,
        mask,
        position_ids,
        x0,
        denoise_cache,
        all_conds,
    ):
        """Capture once, then refresh current V/noise inputs and replay."""

        signature = self.signature_for(
            prefix_embs,
            mask,
            position_ids,
            x0,
            all_conds,
            kv=self.kv,
            execution_signature=self.execution_signature,
        )
        if self.graph is None:
            self._capture(
                prefix_embs,
                mask,
                position_ids,
                x0,
                denoise_cache,
                all_conds,
            )
            # PyTorch/CUDA capture records the flat launch sequence but does not
            # guarantee that graph-owned result storage contains the recorded
            # computation's output.  On sm_87 the freshly captured
            # ``output_static`` remained all zeros until the first replay.
            # Execute the just-recorded graph once before exposing the first
            # request's result; the static V/noise buffers already contain that
            # request, so this is the same work every later replay performs.
            self.graph.replay()
            self.replay_count += 1
            self.kv._actual_seq_len = self.a_graph.prefix_len
            # Never expose graph-owned output storage: a later replay mutates it.
            return self.output_static.clone()
        if self.signature != signature:
            raise RuntimeError("full outer graph fixed tensor contract changed")

        self._refresh_inputs(
            prefix_embs,
            mask,
            position_ids,
            x0,
            denoise_cache,
            all_conds,
        )
        self.graph.replay()
        self.replay_count += 1
        self.kv._actual_seq_len = self.a_graph.prefix_len
        return self.output_static.clone()
