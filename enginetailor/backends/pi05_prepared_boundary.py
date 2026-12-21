"""Certified fixed-layout boundary for the Pi05 strict-BF16 target.

VERDICT: KEPT / WIN (2026-07-29, Orin sm_87).  The candidate admits the exact
B=1, three-camera, M=650 layout on a cold call through the existing dynamic
helpers.  The same-process strict-BF16 gate stayed green at 3.906e-3 relative
error while the task metric moved 204.141 -> 199.044 ms (-2.50%, absolute
<200 ms SLA PASS).  A fresh 18-call node trace contained zero D2H copies and
zero ``cudaStreamSynchronize`` calls; rollback ``ENGINETAILOR_PI05_PREPARED_BOUNDARY=0``
retains the exact dynamic path.

Later calls may reuse only the admitted view indices and orchestration metadata.
Fresh image tensors, language-token tensors, noise, V, L, KV contents, all ten
A steps, and output are still recomputed.

The hot certificate is fail-closed.  Camera masks and the language-validity
mask are held by strong reference and checked by identity, storage pointer,
shape/stride/dtype/device, and PyTorch mutation version.  Cached artifacts are
guarded the same way.  Unsupported targets, inference tensors without a version
counter, replacements, mutations, shape drift, capability drift, and internal
artifact drift all route to the existing dynamic path.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch


_ON = frozenset(("1", "on", "true", "yes"))
_OFF = frozenset(("", "0", "off", "false", "no"))
_CAPABILITY_VERSION = "pi05-prepared-layout-v1"


def prepared_boundary_enabled() -> bool:
    """Whether the certified prepared boundary is requested (default OFF)."""

    return (
        os.environ.get("ENGINETAILOR_PI05_PREPARED_BOUNDARY", "0").strip().lower()
        in _ON
    )


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


@dataclass(frozen=True)
class _TensorContract:
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    layout: torch.layout
    device_type: str
    device_index: int | None

    @classmethod
    def capture(cls, tensor: torch.Tensor) -> "_TensorContract":
        return cls(
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.layout,
            tensor.device.type,
            tensor.device.index,
        )

    def matches(self, tensor: Any) -> bool:
        return (
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == self.shape
            and tuple(tensor.stride()) == self.stride
            and tensor.dtype == self.dtype
            and tensor.layout == self.layout
            and tensor.device.type == self.device_type
            and tensor.device.index == self.device_index
        )


@dataclass(frozen=True)
class _IdentityToken:
    """Host-readable identity/mutation token for one layout tensor."""

    tensor: torch.Tensor
    contract: _TensorContract
    data_ptr: int
    version: int

    @classmethod
    def capture(cls, tensor: Any) -> "_IdentityToken | None":
        if not isinstance(tensor, torch.Tensor):
            return None
        version = _tensor_version(tensor)
        if version is None:
            return None
        return cls(
            tensor=tensor,
            contract=_TensorContract.capture(tensor),
            data_ptr=int(tensor.data_ptr()),
            version=version,
        )

    def matches(self, tensor: Any) -> bool:
        return (
            tensor is self.tensor
            and self.contract.matches(tensor)
            and int(tensor.data_ptr()) == self.data_ptr
            and _tensor_version(tensor) == self.version
        )


def _capture_tokens(tensors) -> tuple[_IdentityToken, ...] | None:
    captured = tuple(_IdentityToken.capture(tensor) for tensor in tensors)
    if any(token is None for token in captured):
        return None
    return captured  # type: ignore[return-value]


def _tokens_match(tokens, tensors) -> bool:
    try:
        values = tuple(tensors)
    except TypeError:
        return False
    return len(tokens) == len(values) and all(
        token.matches(tensor)
        for token, tensor in zip(tokens, values, strict=True)
    )


def _artifact_tokens(tensors) -> tuple[_IdentityToken, ...] | None:
    return _capture_tokens(tuple(tensors))


@dataclass(frozen=True)
class PreparedLayoutCertificate:
    """One complete, immutable admission record."""

    capability_token: object
    generation: int
    source_tokens: tuple[_IdentityToken, ...]
    image_contracts: tuple[_TensorContract, ...]
    lang_tokens_contract: _TensorContract
    keep_views: tuple[int, ...]
    dense_prefix_contracts: tuple[_TensorContract, ...]
    valid_indices: torch.Tensor
    compact_pad_masks: torch.Tensor
    compact_att_masks: torch.Tensor
    prefix_mask_4d: torch.Tensor
    prefix_position_ids: torch.Tensor
    denoise_cache: tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    all_conds: torch.Tensor
    kv_max_len: int
    denoise_ref_contract: _TensorContract
    num_flow_steps: int
    artifact_tokens: tuple[_IdentityToken, ...]

    @property
    def compact_len(self) -> int:
        return int(self.compact_pad_masks.shape[1])

    def source_matches(
        self,
        capability_token,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
    ) -> bool:
        return (
            capability_token is self.capability_token
            and len(images) == len(self.image_contracts)
            and all(
                contract.matches(image)
                for contract, image in zip(
                    self.image_contracts, images, strict=True
                )
            )
            and self.lang_tokens_contract.matches(lang_tokens)
            and _tokens_match(
                self.source_tokens,
                (*tuple(img_masks), lang_masks),
            )
        )

    def artifacts_match(self) -> bool:
        tensors = (
            self.valid_indices,
            self.compact_pad_masks,
            self.compact_att_masks,
            self.prefix_mask_4d,
            self.prefix_position_ids,
            self.denoise_cache[0],
            self.denoise_cache[1],
            self.denoise_cache[2][0],
            self.denoise_cache[2][1],
            self.all_conds,
        )
        return _tokens_match(self.artifact_tokens, tensors)


class PreparedBoundaryCall:
    """Per-call state: either one certified hot hit or one dynamic admission."""

    def __init__(
        self,
        owner: "Pi05PreparedBoundary",
        *,
        source_tokens: tuple[_IdentityToken, ...],
        image_contracts: tuple[_TensorContract, ...],
        lang_tokens_contract: _TensorContract,
        certificate: PreparedLayoutCertificate | None,
    ):
        self.owner = owner
        self.source_tokens = source_tokens
        self.image_contracts = image_contracts
        self.lang_tokens_contract = lang_tokens_contract
        self.certificate = certificate
        self.hot = certificate is not None
        self.fallback_reason = ""
        self._keep_views = None
        self._dense_prefix_contracts = None
        self._valid_indices = None
        self._compact_pad_masks = None
        self._compact_att_masks = None
        self._prefix_mask_4d = None
        self._prefix_position_ids = None
        self._denoise_cache = None
        self._all_conds = None
        self._kv_max_len = None
        self._denoise_ref_contract = None
        self._num_flow_steps = None
        self._counted_hot = False

    def _source_stable(self) -> bool:
        return _tokens_match(
            self.source_tokens,
            tuple(token.tensor for token in self.source_tokens),
        )

    def _fallback(self, reason: str) -> None:
        if self.hot:
            self.owner.late_fallbacks += 1
        self.hot = False
        self.certificate = None
        self.fallback_reason = reason
        self.owner.last_fallback_reason = reason

    def select_views(
        self,
        images,
        img_masks,
        *,
        view_has_attention_markers,
        allow_skip: bool,
        v_compile_active: bool,
        v_compile_shape_safe: bool,
    ):
        """Use certified host indices, or execute the existing dynamic helper."""

        cert = self.certificate
        if self.hot and cert is not None:
            if (
                not self._source_stable()
                or len(images) != len(cert.image_contracts)
                or not all(
                    contract.matches(image)
                    for contract, image in zip(
                        cert.image_contracts, images, strict=True
                    )
                )
            ):
                self._fallback("camera source metadata changed after begin")
            elif (
                not allow_skip
                or not v_compile_shape_safe
                or tuple(view_has_attention_markers) != (False, False, False)
            ):
                self._fallback("camera capability changed")
            else:
                keep = cert.keep_views
                return (
                    [images[index] for index in keep],
                    [img_masks[index] for index in keep],
                )

        from .pi05_skip_masked_views import maybe_skip_masked_views

        selected_images, selected_masks = maybe_skip_masked_views(
            images,
            img_masks,
            view_has_attention_markers=view_has_attention_markers,
            allow_skip=allow_skip,
            v_compile_active=v_compile_active,
            v_compile_shape_safe=v_compile_shape_safe,
        )
        if selected_images is not images:
            keep = []
            for selected in selected_images:
                for index, image in enumerate(images):
                    if selected is image:
                        keep.append(index)
                        break
                else:
                    keep = []
                    break
            self._keep_views = tuple(keep)
        return selected_images, selected_masks

    def compact_prefix(
        self,
        prefix_embs,
        prefix_pad_masks,
        prefix_att_masks,
        *,
        allow_compaction: bool,
    ):
        """Apply admitted indices without scalar reads, or run exact dynamic code."""

        dense_contracts = tuple(
            _TensorContract.capture(tensor)
            for tensor in (prefix_embs, prefix_pad_masks, prefix_att_masks)
        )
        cert = self.certificate
        if self.hot and cert is not None:
            if not self._source_stable():
                self._fallback("layout source mutated after V admission")
            elif dense_contracts != cert.dense_prefix_contracts:
                self._fallback("dense prefix tensor contract changed")
            elif not cert.artifacts_match():
                self._fallback("prepared artifact identity/version changed")
            elif not allow_compaction:
                self._fallback("prefix compaction capability changed")
            else:
                compact_embs = prefix_embs.index_select(
                    1, cert.valid_indices
                ).contiguous()
                return (
                    compact_embs,
                    cert.compact_pad_masks,
                    cert.compact_att_masks,
                )

        from .pi05_prefix_compact import maybe_compact_prefix

        compact = maybe_compact_prefix(
            prefix_embs,
            prefix_pad_masks,
            prefix_att_masks,
            allow_compaction=allow_compaction,
        )
        if compact[0] is not prefix_embs:
            # Admission-only.  The existing helper already performed this exact
            # nonzero; retaining a second cold copy avoids changing its public API
            # or dynamic fallback semantics.
            self._valid_indices = torch.nonzero(
                prefix_pad_masks[0], as_tuple=False
            ).flatten()
            self._dense_prefix_contracts = dense_contracts
            self._compact_pad_masks = compact[1]
            self._compact_att_masks = compact[2]
        return compact

    def prefix_metadata(self):
        """Return certified L metadata, or ``None`` for dynamic orchestration."""

        cert = self.certificate
        if not self.hot or cert is None:
            return None
        if not self._source_stable() or not cert.artifacts_match():
            self._fallback("prefix certificate changed before use")
            return None
        return cert.prefix_mask_4d, cert.prefix_position_ids

    def record_prefix(self, prefix_mask_4d, prefix_position_ids) -> None:
        if not self.hot:
            self._prefix_mask_4d = prefix_mask_4d
            self._prefix_position_ids = prefix_position_ids

    def denoise_metadata(
        self,
        prefix_pad_masks,
        kv_buffer,
        ref_tensor,
        num_flow_steps,
    ):
        """Return certified A metadata, or ``None`` for exact dynamic rebuild."""

        cert = self.certificate
        if not self.hot or cert is None:
            return None
        if not self._source_stable() or not cert.artifacts_match():
            self._fallback("denoise certificate changed before use")
            return None
        if (
            prefix_pad_masks is not cert.compact_pad_masks
            or int(kv_buffer._max_seq_len) != cert.kv_max_len
            or not cert.denoise_ref_contract.matches(ref_tensor)
            or int(num_flow_steps) != cert.num_flow_steps
        ):
            self._fallback("denoise runtime contract changed")
            return None
        if not self._counted_hot:
            self.owner.completed_hot_calls += 1
            self._counted_hot = True
        return cert.denoise_cache, cert.all_conds

    def record_denoise(
        self,
        denoise_cache,
        all_conds,
        *,
        kv_buffer,
        ref_tensor,
        num_flow_steps,
    ) -> None:
        if self.hot:
            return
        self._denoise_cache = denoise_cache
        self._all_conds = all_conds
        self._kv_max_len = int(kv_buffer._max_seq_len)
        self._denoise_ref_contract = _TensorContract.capture(ref_tensor)
        self._num_flow_steps = int(num_flow_steps)
        self.owner._admit(self)


class Pi05PreparedBoundary:
    """Own one target-specific prepared-layout certificate."""

    def __init__(
        self,
        *,
        require_cuda: bool = True,
        expected_keep_views: tuple[int, ...] = (0, 1),
        expected_compact_len: int = 650,
    ):
        self.require_cuda = bool(require_cuda)
        self.expected_keep_views = tuple(expected_keep_views)
        self.expected_compact_len = int(expected_compact_len)
        self._capability_token = object()
        self.certificate = None
        self.generation = 0
        self.admissions = 0
        self.cold_calls = 0
        self.begin_hot_hits = 0
        self.completed_hot_calls = 0
        self.late_fallbacks = 0
        self.last_fallback_reason = ""

    def _capable(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        num_flow_steps,
    ) -> bool:
        try:
            images = tuple(images)
            img_masks = tuple(img_masks)
        except TypeError:
            return False
        if len(images) != 3 or len(img_masks) != 3 or int(num_flow_steps) != 10:
            return False
        if not all(isinstance(tensor, torch.Tensor) for tensor in images):
            return False
        if not all(
            isinstance(mask, torch.Tensor)
            and tuple(mask.shape) == (1,)
            and mask.dtype == torch.bool
            for mask in img_masks
        ):
            return False
        first = images[0]
        if (
            first.ndim < 1
            or int(first.shape[0]) != 1
            or not all(
                image.ndim == first.ndim
                and int(image.shape[0]) == 1
                and image.dtype == first.dtype
                and image.device == first.device
                for image in images
            )
            or not all(mask.device == first.device for mask in img_masks)
        ):
            return False
        if (
            not isinstance(lang_tokens, torch.Tensor)
            or not isinstance(lang_masks, torch.Tensor)
            or lang_tokens.ndim != 2
            or tuple(lang_tokens.shape) != tuple(lang_masks.shape)
            or int(lang_tokens.shape[0]) != 1
            or lang_masks.dtype != torch.bool
            or lang_tokens.device != first.device
            or lang_masks.device != first.device
        ):
            return False

        from .pi05_prefix_compact import compact_prefix_enabled
        from .pi05_skip_masked_views import skip_masked_views_enabled
        from .pi05_orch_cache import orch_cache_enabled

        if (
            not compact_prefix_enabled()
            or not skip_masked_views_enabled()
            or not orch_cache_enabled()
            or os.environ.get("ENGINETAILOR_PI05_FULL_OUTER_GRAPH", "0").strip().lower()
            not in _OFF
        ):
            return False
        if not self.require_cuda:
            return True
        if first.device.type != "cuda" or first.dtype != torch.bfloat16:
            return False
        if (
            os.environ.get("ENGINETAILOR_PI05_QUANT", "off").strip().lower() != "off"
            or os.environ.get("ENGINETAILOR_PI05_QUANT_L", "off").strip().lower()
            != "off"
        ):
            return False
        try:
            if tuple(torch.cuda.get_device_capability(first.device)) != (8, 7):
                return False
            from ..models.pi05.compile import compile_enabled, compile_stages

            if not compile_enabled() or "V" not in compile_stages():
                return False
        except (RuntimeError, ValueError):
            return False
        return True

    def begin(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        num_flow_steps,
    ) -> PreparedBoundaryCall | None:
        """Validate host-resident metadata and select hot or dynamic execution."""

        if not prepared_boundary_enabled() or not self._capable(
            images, img_masks, lang_tokens, lang_masks, num_flow_steps
        ):
            return None
        source_tokens = _capture_tokens((*tuple(img_masks), lang_masks))
        if source_tokens is None:
            self.last_fallback_reason = "layout tensor has no mutation version"
            return None
        image_contracts = tuple(
            _TensorContract.capture(image) for image in images
        )
        lang_tokens_contract = _TensorContract.capture(lang_tokens)
        cert = self.certificate
        if cert is not None and cert.source_matches(
            self._capability_token,
            images,
            img_masks,
            lang_tokens,
            lang_masks,
        ):
            self.begin_hot_hits += 1
            return PreparedBoundaryCall(
                self,
                source_tokens=source_tokens,
                image_contracts=image_contracts,
                lang_tokens_contract=lang_tokens_contract,
                certificate=cert,
            )

        self.cold_calls += 1
        self.last_fallback_reason = (
            "cold admission" if cert is None else "layout identity/version miss"
        )
        return PreparedBoundaryCall(
            self,
            source_tokens=source_tokens,
            image_contracts=image_contracts,
            lang_tokens_contract=lang_tokens_contract,
            certificate=None,
        )

    def _admit(self, call: PreparedBoundaryCall) -> None:
        """Commit a certificate only after every dynamic stage succeeded."""

        if (
            not call._source_stable()
            or call._keep_views != self.expected_keep_views
            or call._dense_prefix_contracts is None
            or call._valid_indices is None
            or int(call._valid_indices.numel()) != self.expected_compact_len
            or call._compact_pad_masks is None
            or call._compact_att_masks is None
            or tuple(call._compact_pad_masks.shape)
            != (1, self.expected_compact_len)
            or tuple(call._compact_att_masks.shape)
            != (1, self.expected_compact_len)
            or call._prefix_mask_4d is None
            or call._prefix_position_ids is None
            or call._denoise_cache is None
            or call._all_conds is None
            or call._kv_max_len != self.expected_compact_len
            or call._denoise_ref_contract is None
            or call._num_flow_steps != 10
        ):
            self.last_fallback_reason = "dynamic result was not the fixed target"
            return

        # The compact masks are produced under forward_candidate's inference
        # context.  Retain normal copies so compile can consume them directly.
        with torch.inference_mode(False), torch.no_grad():
            valid_indices = call._valid_indices.clone().contiguous()
            compact_pad_masks = call._compact_pad_masks.clone().contiguous()
            compact_att_masks = call._compact_att_masks.clone().contiguous()

        tensors = (
            valid_indices,
            compact_pad_masks,
            compact_att_masks,
            call._prefix_mask_4d,
            call._prefix_position_ids,
            call._denoise_cache[0],
            call._denoise_cache[1],
            call._denoise_cache[2][0],
            call._denoise_cache[2][1],
            call._all_conds,
        )
        artifact_tokens = _artifact_tokens(tensors)
        if artifact_tokens is None or not call._source_stable():
            self.last_fallback_reason = "prepared artifact lacks mutation version"
            return

        self.generation += 1
        self.certificate = PreparedLayoutCertificate(
            capability_token=self._capability_token,
            generation=self.generation,
            source_tokens=call.source_tokens,
            image_contracts=call.image_contracts,
            lang_tokens_contract=call.lang_tokens_contract,
            keep_views=call._keep_views,
            dense_prefix_contracts=call._dense_prefix_contracts,
            valid_indices=valid_indices,
            compact_pad_masks=compact_pad_masks,
            compact_att_masks=compact_att_masks,
            prefix_mask_4d=call._prefix_mask_4d,
            prefix_position_ids=call._prefix_position_ids,
            denoise_cache=call._denoise_cache,
            all_conds=call._all_conds,
            kv_max_len=call._kv_max_len,
            denoise_ref_contract=call._denoise_ref_contract,
            num_flow_steps=call._num_flow_steps,
            artifact_tokens=artifact_tokens,
        )
        self.admissions += 1
        self.last_fallback_reason = ""

    def snapshot(self) -> dict[str, Any]:
        cert = self.certificate
        return {
            "enabled": prepared_boundary_enabled(),
            "generation": self.generation,
            "certified": cert is not None,
            "compact_len": None if cert is None else cert.compact_len,
            "keep_views": None if cert is None else cert.keep_views,
            "admissions": self.admissions,
            "cold_calls": self.cold_calls,
            "begin_hot_hits": self.begin_hot_hits,
            "completed_hot_calls": self.completed_hot_calls,
            "late_fallbacks": self.late_fallbacks,
            "last_fallback_reason": self.last_fallback_reason,
            "capability_version": _CAPABILITY_VERSION,
        }


def get_prepared_boundary(net) -> Pi05PreparedBoundary:
    boundary = getattr(net, "_pi05_prepared_boundary", None)
    if boundary is None:
        boundary = Pi05PreparedBoundary()
        net._pi05_prepared_boundary = boundary
    return boundary


def maybe_begin_prepared_boundary(
    net,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    num_flow_steps,
) -> PreparedBoundaryCall | None:
    """Return a per-call prepared state, or ``None`` for literal rollback."""

    if not prepared_boundary_enabled():
        return None
    return get_prepared_boundary(net).begin(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        num_flow_steps,
    )
