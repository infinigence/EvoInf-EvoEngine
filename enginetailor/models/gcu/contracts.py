from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-8B"

DEFAULT_STEPS = 32

DEFAULT_MAX_CONTEXT = 2048

DEFAULT_WARMUP = 2

DEFAULT_REPEATS = 5

AGREE_THRESHOLD = 0.98

INT64_PROBE_VALUE = 2**40 + 1


@dataclass(frozen=True)
class GcuWorkload:
    model: str = DEFAULT_MODEL
    model_dir: str = ""
    steps: int = DEFAULT_STEPS
    max_context: int = DEFAULT_MAX_CONTEXT
    warmup: int = DEFAULT_WARMUP
    repeats: int = DEFAULT_REPEATS

    def validate(self) -> "GcuWorkload":
        if not self.model:
            raise ValueError("model must not be empty")
        if self.steps < 2:
            raise ValueError("steps must be >= 2")
        if self.max_context < self.steps:
            raise ValueError("max_context must cover steps")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        return self


@dataclass(frozen=True)
class Snapshot:
    repo: str
    path: Path
    revision: str
    size_bytes: int
    manifest_sha256: str
    manifest_file_count: int
    identity_policy: str
    weight_dtypes: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class Agreement:
    stage: str
    agree: int
    total: int
    passed: bool

    @property
    def ratio(self) -> float:
        return self.agree / self.total if self.total else 0.0

    @property
    def threshold(self) -> float:
        return AGREE_THRESHOLD


@dataclass(frozen=True)
class PrecisionProbe:
    input_value: int
    cpu_value: int
    gcu_value: int
    passed: bool


@dataclass(frozen=True)
class BenchmarkResult:
    median_ms_per_token: float
    samples_ms_per_token: tuple[float, ...]
    warmup: int

    @property
    def min_ms_per_token(self) -> float:
        return min(self.samples_ms_per_token)

    @property
    def max_ms_per_token(self) -> float:
        return max(self.samples_ms_per_token)
