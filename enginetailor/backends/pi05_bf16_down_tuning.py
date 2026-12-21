"""Pure-Python launch-config helpers for the Pi05 BF16 ``down_proj`` kernel.

This module deliberately imports neither torch nor Triton.  It keeps the
M=650 sweep matrix and the opt-in fixed-config parser testable on a CPU-only
host, without compiling or launching a GPU kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Mapping


DOWN_CONFIG_ENV = "ENGINETAILOR_PI05_DOWN_CONFIG"
M650 = 650
K16384 = 16_384
N2048 = 2_048
L_DOWN_SITES = 18
# Current compact-prefix nsys attribution supplied by the campaign owner.
M650_DOWN_ATTRIBUTION_MS = 33.804
M650_ACTION_WIN_MS = 3.0

# CUDA's compute-capability table gives sm_87 163 KiB of shared memory per
# thread block.  Leave 8 KiB for compiler padding/bookkeeping in the static
# sweep prefilter; the compiled kernel remains the final resource authority.
SM87_SHARED_MEMORY_PER_BLOCK_BYTES = 163 * 1024
SM87_SWEEP_SMEM_BUDGET_BYTES = SM87_SHARED_MEMORY_PER_BLOCK_BYTES - 8 * 1024
_BF16_BYTES = 2
_SMEM_ALIGNMENT_BYTES = 128


@dataclass(frozen=True)
class DownConfig:
    """One fixed launch configuration for ``_linear_nt_kernel``."""

    BM: int
    BN: int
    BK: int
    GM: int
    num_warps: int
    num_stages: int

    def kernel_kwargs(self) -> dict[str, int]:
        return {
            "BM": self.BM,
            "BN": self.BN,
            "BK": self.BK,
            "GM": self.GM,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
        }

    def label(self) -> str:
        return (
            f"BM{self.BM}_BN{self.BN}_BK{self.BK}_GM{self.GM}"
            f"_W{self.num_warps}_S{self.num_stages}"
        )


def _align_up(value: int, alignment: int = _SMEM_ALIGNMENT_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def estimated_smem_bytes(config: DownConfig) -> int:
    """Conservative BF16 operand-staging estimate used before compilation.

    Triton decides the exact allocation after lowering.  For a bounded offline
    matrix, charge every requested software-pipeline stage for aligned A and W
    tiles.  This intentionally over-filters some configurations that Triton may
    optimize down; it prevents obviously oversized candidates from reaching an
    sm_87 run.
    """

    a_stage = _align_up(config.BM * config.BK * _BF16_BYTES)
    w_stage = _align_up(config.BN * config.BK * _BF16_BYTES)
    return config.num_stages * (a_stage + w_stage)


def validate_down_config(config: DownConfig) -> DownConfig:
    """Validate the bounded sm_87 search domain and its shared-memory budget."""

    allowed = {
        "BM": {32, 64, 128},
        "BN": {64, 128, 256},
        "BK": {32, 64, 128},
        "GM": {4, 8},
        "num_warps": {4, 8},
        "num_stages": {2, 3, 4},
    }
    for field, choices in allowed.items():
        value = getattr(config, field)
        if value not in choices:
            raise ValueError(
                f"{field}={value} is outside the bounded sweep domain "
                f"{sorted(choices)}"
            )
    if config.BM * config.BN > 128 * 256:
        raise ValueError("output tile exceeds the bounded accumulator footprint")

    estimated = estimated_smem_bytes(config)
    if estimated > SM87_SWEEP_SMEM_BUDGET_BYTES:
        raise ValueError(
            f"{config.label()} estimates {estimated} shared-memory bytes, above "
            f"the sm_87 sweep budget {SM87_SWEEP_SMEM_BUDGET_BYTES} "
            f"(hardware limit {SM87_SHARED_MEMORY_PER_BLOCK_BYTES})"
        )
    return config


_NAMED_TOKEN = re.compile(
    r"(?i)(num_warps|num_stages|BM|BN|BK|GM|W|S)\s*=?\s*(\d+)"
)
_FIELD_ALIASES = {
    "bm": "BM",
    "bn": "BN",
    "bk": "BK",
    "gm": "GM",
    "w": "num_warps",
    "num_warps": "num_warps",
    "s": "num_stages",
    "num_stages": "num_stages",
}


def parse_down_config(spec: str) -> DownConfig:
    """Parse and validate a CLI/env fixed config.

    Accepted forms are either six integers in ``BM,BN,BK,GM,W,S`` order, or
    named tokens such as ``BM64_BN256_BK64_GM8_W8_S3``.
    """

    value = spec.strip()
    if not value:
        raise ValueError("down config must not be empty")

    positional = [piece for piece in re.split(r"[,/:xX]+", value) if piece]
    if len(positional) == 6 and all(piece.strip().isdigit() for piece in positional):
        numbers = [int(piece) for piece in positional]
        return validate_down_config(DownConfig(*numbers))

    parsed: dict[str, int] = {}
    for match in _NAMED_TOKEN.finditer(value):
        field = _FIELD_ALIASES[match.group(1).lower()]
        if field in parsed:
            raise ValueError(f"duplicate {field} in down config {spec!r}")
        parsed[field] = int(match.group(2))

    residue = _NAMED_TOKEN.sub("", value)
    if residue.strip(" \t,_:/-") or set(parsed) != set(_FIELD_ALIASES.values()):
        raise ValueError(
            "down config must be BM,BN,BK,GM,W,S integers or named tokens "
            "BM64_BN256_BK64_GM8_W8_S3"
        )
    return validate_down_config(DownConfig(**parsed))


def down_config_from_env(
    environ: Mapping[str, str] | None = None,
) -> DownConfig | None:
    """Return the explicit candidate config, or ``None`` to keep the default."""

    source = os.environ if environ is None else environ
    raw = source.get(DOWN_CONFIG_ENV)
    if raw is None or not raw.strip():
        return None
    return parse_down_config(raw)


def down_config_signature(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Stable compile/cache key for the default or one explicit fixed config.

    The product default is deliberately represented as ``"default"`` rather
    than the current launch label.  That keeps the experiment default-OFF while
    still forcing a fresh compiled-L callable and outer CUDA graph for every
    explicit A/B arm.
    """

    config = down_config_from_env(environ)
    return ("down_config", "default" if config is None else config.label())


def required_kernel_speedup(
    *,
    attributed_ms: float = M650_DOWN_ATTRIBUTION_MS,
    saving_ms: float = M650_ACTION_WIN_MS,
) -> float:
    """Return the minimum per-site speedup implied by an action saving target."""

    if attributed_ms <= 0:
        raise ValueError("attributed_ms must be positive")
    if saving_ms < 0 or saving_ms >= attributed_ms:
        raise ValueError("saving_ms must be non-negative and below attributed_ms")
    return 1.0 / (1.0 - saving_ms / attributed_ms)


# Bounded on purpose: the M=650 run should rank a small, hypothesis-driven
# matrix, not spend board time autotuning a Cartesian product.  BM64 is the
# leading family because it pads 650 rows to 704 rather than BM128's 768.
_RAW_M650_CONFIGS = (
    DownConfig(64, 256, 64, 8, 8, 3),  # recommended first measurement
    DownConfig(64, 256, 64, 4, 8, 3),
    DownConfig(64, 256, 64, 8, 8, 2),
    DownConfig(64, 128, 128, 8, 4, 2),
    DownConfig(64, 128, 128, 4, 8, 2),
    DownConfig(64, 128, 64, 8, 4, 3),
    DownConfig(64, 64, 128, 8, 4, 3),
    DownConfig(128, 256, 64, 8, 8, 2),
    DownConfig(128, 256, 64, 4, 8, 2),
    DownConfig(128, 128, 64, 8, 8, 3),
    DownConfig(128, 128, 128, 8, 8, 2),
    DownConfig(32, 256, 64, 8, 8, 3),
    DownConfig(32, 128, 128, 8, 4, 3),
    DownConfig(32, 128, 64, 8, 4, 3),
)

M650_SWEEP_CONFIGS = tuple(
    validate_down_config(config) for config in _RAW_M650_CONFIGS
)
