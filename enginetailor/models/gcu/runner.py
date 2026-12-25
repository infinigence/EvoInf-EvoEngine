from __future__ import annotations

import statistics
import time
from typing import Sequence

import torch

from enginetailor.checkpoint import load_safetensors_checkpoint
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.model import Qwen3

from .contracts import AGREE_THRESHOLD, Agreement, BenchmarkResult, INT64_PROBE_VALUE, PrecisionProbe
from .runtime import greedy_step, synchronize
from .snapshot import Snapshot, load_tokenizer


def build_prompt_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text).ids)


def load_session(snapshot: Snapshot, device: str):
    tokenizer = load_tokenizer(snapshot.path)
    cfg, weights = load_safetensors_checkpoint(
        str(snapshot.path), device=device, dtype=torch.bfloat16
    )
    model = Qwen3(cfg, weights, device)
    return model, tokenizer


def new_cache(model, max_len: int, device: str) -> KVCache:
    return KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, device, model.dtype)


def _prefill(model, cache, prompt_ids: Sequence[int], device: str) -> torch.Tensor:
    ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)
    with torch.no_grad():
        return model.forward(ids, cache)[-1]


def _step(model, cache, token: int, device: str) -> torch.Tensor:
    ids = torch.tensor([token], dtype=torch.long, device=device)
    with torch.no_grad():
        return model.forward(ids, cache)[-1]


def teacher_forced_agreement(
    reference_model,
    candidate_model,
    prompt_ids: Sequence[int],
    steps: int,
    max_context: int,
    max_len: int | None = None,
) -> Agreement:
    limit = max_len or max_context
    ref_cache = new_cache(reference_model, limit, "cpu")
    cand_cache = new_cache(candidate_model, limit, "gcu")
    ref_logits = _prefill(reference_model, ref_cache, prompt_ids, "cpu")
    expected = greedy_step(ref_logits)
    cand_logits = _prefill(candidate_model, cand_cache, prompt_ids, "gcu")
    predicted = greedy_step(cand_logits)
    agree = int(predicted == expected)
    total = 1
    teacher_token = expected
    for _ in range(steps - 1):
        ref_logits = _step(reference_model, ref_cache, teacher_token, "cpu")
        cand_logits = _step(candidate_model, cand_cache, teacher_token, "gcu")
        expected = greedy_step(ref_logits)
        predicted = greedy_step(cand_logits)
        agree += int(predicted == expected)
        total += 1
        teacher_token = expected
    return Agreement(
        stage="cpu-eager-vs-gcu",
        agree=agree,
        total=total,
        passed=(total > 0 and agree / total >= AGREE_THRESHOLD),
    )


def precision_probe() -> PrecisionProbe:
    cpu_value = int(torch.tensor([INT64_PROBE_VALUE], dtype=torch.int64, device="cpu").item())
    gcu_value = int(
        torch.tensor([INT64_PROBE_VALUE], dtype=torch.int64, device="gcu").cpu().item()
    )
    return PrecisionProbe(
        input_value=INT64_PROBE_VALUE,
        cpu_value=cpu_value,
        gcu_value=gcu_value,
        passed=(gcu_value == cpu_value),
    )


def negative_control_convicted(agreement: Agreement) -> bool:
    return not agreement.passed


def benchmark_decode(
    model,
    prompt_ids: Sequence[int],
    steps: int,
    warmup: int,
    repeats: int,
    max_context: int,
) -> BenchmarkResult:
    for _ in range(warmup):
        cache = new_cache(model, max_context, "gcu")
        first_logits = _prefill(model, cache, prompt_ids, "gcu")
        token = greedy_step(first_logits)
        for _ in range(max(1, steps - 1)):
            logits = _step(model, cache, token, "gcu")
            token = greedy_step(logits)
        synchronize("gcu")
    samples: list[float] = []
    for _ in range(repeats):
        cache = new_cache(model, max_context, "gcu")
        first_logits = _prefill(model, cache, prompt_ids, "gcu")
        token = greedy_step(first_logits)
        synchronize("gcu")
        t0 = time.perf_counter()
        for _ in range(steps - 1):
            logits = _step(model, cache, token, "gcu")
            token = greedy_step(logits)
        synchronize("gcu")
        elapsed = time.perf_counter() - t0
        samples.append(elapsed / max(1, steps - 1))
    return BenchmarkResult(
        median_ms_per_token=float(statistics.median(samples) * 1000.0),
        samples_ms_per_token=tuple(s * 1000.0 for s in samples),
        warmup=warmup,
    )


def available(device: str) -> bool:
    from .runtime import available as _available

    return _available(device)


def environment_manifest(device: str) -> list[str]:
    from .runtime import environment_manifest as _manifest

    return _manifest(device)
