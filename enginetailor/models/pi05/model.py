# SPDX-License-Identifier: Apache-2.0
# Contains reference helpers derived from the openpi / LeRobot reference
# implementation (Apache-2.0), including `make_att_2d_masks`.
# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.
# See NOTICE.
"""π₀.₅ (Pi05) eager ORACLE for enginetailor — the new VLA model family on the substrate.

enginetailor was decoder-LLM shaped (Qwen3 / Qwen3.5 / Llama). Pi05 is a
Vision-Language-Action model: SigLIP-400M vision + Gemma-2B language (PaliGemma,
the **V**+**L** prefix) feeding a Gemma-300M action expert that runs
flow-matching denoising (the **A** stage) to emit a chunk of continuous robot
actions. This file is the frozen eager ORACLE — the obviously-correct reference
`forward` the Pi05 gate (`enginetailor.models.pi05.gate`) trusts. Never optimize it.

Design (mirrors `model_llama.py`'s "thin, legible vertical slice" intent):

  * The heavy Gemma/SigLIP compute is **reused** from the shared pinned env's
    patched `transformers==4.53.2` via the vendored `enginetailor.pi05_gemma`
    wrapper — the same reference stack openpi / LeRobot / mizar-robo use. enginetailor
    owns the loader, the V→L→A staging, the flow-matching loop, the KV plumbing
    and the gate; it does not import mizar-robo at runtime (mizar was read for
    architecture reference only and is never modified).
  * The dual-expert attention (the action expert attends to the prefix KV
    produced by the language model **plus** its own suffix keys) is the
    genuinely-custom part — both Gemma stacks have identical KV geometry
    (1 kv-head × head_dim 256 × 18 layers), so a single `_KVBuffer` is shared:
    the L-stage writes 968 prefix positions, each A-stage denoise step reads
    them and concatenates its own 50 suffix positions behind an explicit mask.
  * enginetailor `ops/` (rmsnorm/rope) are NOT reused here: Gemma uses `(1 + weight)`
    RMSNorm and its own RoPE, which differ from the Qwen-family reference ops;
    reusing them would be wrong, not thrifty. The reuse boundary is the whole
    HF Gemma/SigLIP layer stack instead.

Prefix layout (B=1, libero): 3 image views × 256 SigLIP tokens + 200 language
tokens = 968 prefix tokens. Output actions: (B, action_horizon=50, action_dim=32).
"""

from __future__ import annotations

import dataclasses
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

from enginetailor.models.pi05.gemma import PaliGemmaWithExpertModel


# ---- small reference helpers (copied from the openpi/LeRobot reference) ---- #
def get_safe_dtype(target_dtype, device_type):
    """CPU can't do bf16 well; fall back to fp32. fp64 kept where requested."""
    if device_type == "cpu":
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(time, dimension, min_period, max_period, device="cpu"):
    """Sinusoidal timestep embedding for the flow-matching schedule (reference)."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("time tensor must be shape (batch_size,)")
    dtype = get_safe_dtype(torch.float64, device.type if hasattr(device, "type") else str(device))
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


@dataclasses.dataclass
class _GemmaConfig:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


_GEMMA_CONFIGS = {
    "gemma_2b":   _GemmaConfig(2048, 18, 16384, 8, 1, 256),
    "gemma_300m": _GemmaConfig(1024, 18,  4096, 8, 1, 256),
    "dummy":      _GemmaConfig(  64,  4,   128, 8, 1,  16),
}


def _get_gemma_config(variant: str) -> _GemmaConfig:
    base = variant.removesuffix("_lora")
    if base not in _GEMMA_CONFIGS:
        raise ValueError(f"unknown gemma variant: {variant!r}. available: {list(_GEMMA_CONFIGS)}")
    return _GEMMA_CONFIGS[base]


def make_att_2d_masks(pad_masks, att_masks):
    """Block-causal 2D attention mask from a padding mask + a per-token att mask.

    A token attends to earlier tokens in the same attention block (cumsum of
    att_masks), gated by padding validity. Reference-faithful.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class _KVBuffer:
    """Shared prefix/suffix KV store, duck-typed to the HF Cache interface.

    Both Gemma stacks have identical KV geometry, so one buffer serves both: the
    L-stage `update()`s the prefix KV, and each A-stage denoise step reads it
    (read-only, `use_cache=False`, so suffix keys are concatenated for the
    attention math but never persisted — the buffer stays prefix-only across all
    denoise steps). Eager reference; no CUDA-graph static-address marking.
    """

    def __init__(self, num_layers, num_kv_heads, head_dim, max_seq_len, device, dtype):
        self._max_seq_len = max_seq_len
        self._actual_seq_len = 0
        self.key_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.value_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._actual_seq_len

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self._actual_seq_len

    def __getitem__(self, layer_idx: int):
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def __len__(self) -> int:
        return len(self.key_cache)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        actual_seq_len = key_states.shape[2]
        self.key_cache[layer_idx][:, :, :actual_seq_len, :].copy_(key_states)
        self.value_cache[layer_idx][:, :, :actual_seq_len, :].copy_(value_states)
        if layer_idx == 0:
            self._actual_seq_len = actual_seq_len
        return (
            self.key_cache[layer_idx][:, :, :actual_seq_len, :],
            self.value_cache[layer_idx][:, :, :actual_seq_len, :],
        )


def _candidate_attn_impl():
    """Compatibility entry into the model-local candidate runtime."""
    from . import runtime
    return runtime._candidate_attn_impl()


class Pi0Network(nn.Module):
    """Eager π₀.₅ network. `forward` is the frozen oracle (V→L→A→actions).

    Parameter tree matches the released checkpoint exactly, so
    `safetensors.torch.load_model(net, path)` loads with no key remapping.
    """

    def __init__(self, action_dim=32, action_horizon=50,
                 paligemma_variant="gemma_2b", action_expert_variant="gemma_300m",
                 torch_dtype=torch.bfloat16):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.paligemma_variant = paligemma_variant
        self.action_expert_variant = action_expert_variant
        self._torch_dtype = torch_dtype

        paligemma_config = _get_gemma_config(paligemma_variant)
        action_expert_config = _get_gemma_config(action_expert_variant)

        precision = "bfloat16" if torch_dtype == torch.bfloat16 else "float32"
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config, action_expert_config,
            use_adarms=[False, True], precision=precision,
        )

        self.action_in_proj = nn.Linear(action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, action_dim)
        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")

        # Oracle uses explicit (eager) attention for determinism/legibility.
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

    # ---- masks / positions -------------------------------------------------- #
    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38).to(self._torch_dtype)

    def sample_noise(self, shape, device, generator=None):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=self._torch_dtype,
                            device=device, generator=generator)

    # ---- V-stage: embed images + language ----------------------------------- #
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        embs, pad_masks, att_masks = [], [], []
        bsize = images[0].shape[0]
        stacked = torch.cat(images, dim=0)                              # [N*B, C, H, W]
        all_img_embs = self.paligemma_with_expert.embed_image(stacked)  # [N*B, tok, dim]
        img_emb_list = all_img_embs.split(bsize, dim=0)

        for img_emb, img_mask in zip(img_emb_list, img_masks, strict=True):
            num_img_embs = img_emb.shape[1]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    # ---- A-stage: embed suffix (noisy actions + time) ----------------------- #
    def embed_suffix(self, noisy_actions, timestep):
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=timestep.device,
        ).type(dtype=timestep.dtype)
        action_emb = self.action_in_proj(noisy_actions)

        x = self.time_mlp_in(time_emb)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        adarms_cond = F.silu(x)

        bsize, action_time_dim = action_emb.shape[:2]
        pad_masks = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        att_masks = torch.tensor([1] + [0] * (self.action_horizon - 1),
                                 dtype=torch.bool, device=action_emb.device)
        att_masks = att_masks[None, :].expand(bsize, self.action_horizon)
        return action_emb, pad_masks, att_masks, adarms_cond

    # ---- L-stage: Gemma-2B prefix forward (writes shared KV) ---------------- #
    def run_language_model_prefix(self, prefix_embs, attention_mask, position_ids, kv_buffer):
        lm_model = self.paligemma_with_expert.paligemma.language_model
        hidden_states = prefix_embs.to(self._torch_dtype)
        position_embeddings = lm_model.rotary_emb(hidden_states, position_ids)
        cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        for layer in lm_model.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=kv_buffer, use_cache=True, cache_position=cache_position,
                position_embeddings=position_embeddings,
            )[0]
        hidden_states, _ = lm_model.norm(hidden_states)
        return hidden_states

    # ---- A-stage: Gemma-300M expert forward (reads shared KV) --------------- #
    def run_action_expert_forward(self, suffix_embs, attention_mask, position_ids,
                                  kv_buffer, adarms_cond, position_embeddings):
        expert_model = self.paligemma_with_expert.gemma_expert.model
        hidden_states = suffix_embs.to(self._torch_dtype)
        cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        for layer in expert_model.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=kv_buffer, use_cache=False, cache_position=cache_position,
                position_embeddings=position_embeddings, adarms_cond=adarms_cond,
            )[0]
        hidden_states, _ = expert_model.norm(hidden_states, cond=adarms_cond)
        return hidden_states

    def _denoise_cache(self, prefix_pad_masks, kv_buffer, ref_tensor):
        """Step-independent A-stage tensors (masks/positions/RoPE are constant
        across denoise steps because the suffix layout never changes)."""
        batch_size = prefix_pad_masks.shape[0]
        suffix_len = self.action_horizon
        kv_max_len = kv_buffer._max_seq_len
        actual_prefix_len = prefix_pad_masks.shape[1]
        if kv_max_len > actual_prefix_len:
            padding = torch.zeros(batch_size, kv_max_len - actual_prefix_len,
                                  dtype=prefix_pad_masks.dtype, device=prefix_pad_masks.device)
            prefix_pad_masks_ext = torch.cat([prefix_pad_masks, padding], dim=1)
        else:
            prefix_pad_masks_ext = prefix_pad_masks
        prefix_pad_2d = prefix_pad_masks_ext[:, None, :].expand(batch_size, suffix_len, kv_max_len)

        suffix_pad_masks = torch.ones(batch_size, suffix_len, dtype=torch.bool, device=prefix_pad_masks.device)
        suffix_att_masks = torch.zeros(suffix_len, dtype=torch.bool, device=prefix_pad_masks.device)
        suffix_att_masks[0] = True
        suffix_att_masks = suffix_att_masks[None, :].expand(batch_size, suffix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        full_att_2d_4d = self._prepare_attention_masks_4d(full_att_2d)

        expert_model = self.paligemma_with_expert.gemma_expert.model
        position_embeddings = expert_model.rotary_emb(ref_tensor.to(self._torch_dtype), position_ids)
        return full_att_2d_4d, position_ids, position_embeddings

    def _all_conds(self, num_steps, device):
        """Batch all timestep→AdaRMSNorm conditionings (one GEMM, not N)."""
        time_vals = torch.tensor([1.0 - i / num_steps for i in range(num_steps)],
                                 dtype=self._torch_dtype, device=device)
        all_time_embs = create_sinusoidal_pos_embedding(
            time_vals, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=device,
        ).type(dtype=self._torch_dtype)
        x = self.time_mlp_in(all_time_embs)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        return F.silu(x)

    def denoise_step(self, kv_buffer, x_t, denoise_cache, adarms_cond):
        suffix_embs = self.action_in_proj(x_t)
        full_att_2d_4d, position_ids, position_embeddings = denoise_cache
        suffix_out = self.run_action_expert_forward(
            suffix_embs, full_att_2d_4d, position_ids, kv_buffer, adarms_cond, position_embeddings)
        suffix_out = suffix_out[:, -self.action_horizon:]
        return self.action_out_proj(suffix_out)

    # ---- ORACLE forward (THE correctness authority; never optimize) --------- #
    @torch.inference_mode()
    def forward(self, images, img_masks, lang_tokens, lang_masks, num_flow_steps=10, noise=None):
        """Eager V→L→A. Returns denoised actions (B, action_horizon, action_dim).

        `noise` (fixed seeded initial x_t) makes the run deterministic — the gate
        passes identical noise to two runs to prove self-consistency, and drives
        the negative control through the same path.
        """
        device = images[0].device
        bsize = images[0].shape[0]

        # V-stage
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_mask_4d = self._prepare_attention_masks_4d(prefix_att_2d)

        # L-stage: fill the shared prefix KV
        prefix_len = prefix_embs.shape[1]
        expert_cfg = _get_gemma_config(self.action_expert_variant)
        kv_buffer = _KVBuffer(
            num_layers=expert_cfg.depth, num_kv_heads=expert_cfg.num_kv_heads,
            head_dim=expert_cfg.head_dim, max_seq_len=prefix_len, device=device,
            dtype=self._torch_dtype)
        self.run_language_model_prefix(prefix_embs, prefix_mask_4d, prefix_position_ids, kv_buffer)

        # A-stage: flow-matching denoise
        actions_shape = (bsize, self.action_horizon, self.action_dim)
        x_t = noise.to(device=device, dtype=self._torch_dtype) if noise is not None \
            else self.sample_noise(actions_shape, device)
        denoise_cache = self._denoise_cache(prefix_pad_masks, kv_buffer, x_t)
        all_conds = self._all_conds(num_flow_steps, device)
        for step in range(num_flow_steps):
            v_t = self.denoise_step(kv_buffer, x_t, denoise_cache, all_conds[step:step + 1])
            x_t = x_t - v_t / num_flow_steps
        return x_t

    # ---- CANDIDATE forward (gate validates this vs the oracle) -------------- #
    @torch.inference_mode()
    def forward_candidate(self, images, img_masks, lang_tokens, lang_masks,
                          num_flow_steps=10, noise=None, break_stage=None):
        """Compatibility entry into the model-local candidate runtime."""
        from . import runtime
        import sys
        return runtime.forward_candidate(self, images, img_masks, lang_tokens, lang_masks, num_flow_steps, noise, break_stage, _model=sys.modules[__name__])

    # ---- V-stage compile helper (candidate slot; oracle `embed_prefix` frozen) #
    def _embed_prefix_candidate(self, images, img_masks, lang_tokens, lang_masks,
                                device, break_stage, *, prepared_call=None):
        """Compatibility entry into the model-local candidate runtime."""
        from . import runtime
        import sys
        return runtime._embed_prefix_candidate(self, images, img_masks, lang_tokens, lang_masks, device, break_stage, prepared_call=prepared_call, _model=sys.modules[__name__])

    def _embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks):
        """Compatibility entry into the model-local candidate runtime."""
        from . import runtime
        import sys
        return runtime._embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks, _model=sys.modules[__name__])

    # ---- CUDA-graph denoise helper (candidate slot; oracle `forward` frozen) - #
    def _denoise_graph_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d,
                               prefix_position_ids, prefix_len, num_flow_steps,
                               noise, device, bsize):
        """Compatibility entry into the model-local candidate runtime."""
        from . import runtime
        import sys
        return runtime._denoise_graph_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d, prefix_position_ids, prefix_len, num_flow_steps, noise, device, bsize, _model=sys.modules[__name__])

    # ---- torch.compile denoise helper (candidate slot; oracle frozen) ------- #
    def _denoise_compile_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d,
                                 prefix_position_ids, prefix_len, num_flow_steps,
                                 noise, device, bsize, *, prepared_call=None):
        """Compatibility entry into the model-local candidate runtime."""
        from . import runtime
        import sys
        return runtime._denoise_compile_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d, prefix_position_ids, prefix_len, num_flow_steps, noise, device, bsize, prepared_call=prepared_call, _model=sys.modules[__name__])
