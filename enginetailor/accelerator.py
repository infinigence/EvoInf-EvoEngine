"""Single source of truth for accelerator backends across control plane and targets.

Pure standard library: safe to import during manifest discovery, task contract
compilation, CLI option parsing, and base-substrate projections without pulling
in ``torch``, ``mlx``, or any vendor SDK.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class AcceleratorBackend:
    """Static metadata describing one accelerator backend class."""

    name: str
    visible_devices_env: str | None = None
    cpu_shield_value: str | None = None
    recipe_pattern: str | None = None
    hardware_identity_tokens: tuple[str, ...] = ()
    triage_supported: bool = True

    def compiled_recipe_pattern(self) -> re.Pattern[str] | None:
        if not self.recipe_pattern:
            return None
        return re.compile(self.recipe_pattern, re.IGNORECASE)


_BACKEND_SPECS: tuple[AcceleratorBackend, ...] = (
    AcceleratorBackend(
        name="cuda",
        visible_devices_env="CUDA_VISIBLE_DEVICES",
        cpu_shield_value="-1",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:cuda|sm90|sm100|sm103|h[128]00|a100|rtx\s*\d{4}|"
            r"sm_\d{2,3}|blackwell|hopper|orin|thor|jetson|triton|flashinfer|"
            r"deepgemm|cutlass|cublas|cubin|nvcc|nsys|ncu|sgl-kernel|sglang|vllm|pdl)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("nvidia", "cuda"),
    ),
    AcceleratorBackend(
        name="metal",
        visible_devices_env=None,
        cpu_shield_value=None,
        recipe_pattern=(
            r"(?<![a-z0-9])(?:metal|mlx|msl|apple\s*silicon|applegpu|m[1-5]\s*(?:pro|max|ultra)?|"
            r"core\s*ml|coreml|ane|xctrace|simdgroup|threadgroup|mpsgraph|omlx)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("apple",),
    ),
    AcceleratorBackend(
        name="gcu",
        visible_devices_env="ENFLAME_VISIBLE_DEVICES",
        cpu_shield_value="",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:enflame|gcu|torch_gcu|topsrider|eccl|efsmi|l600|s60)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("enflame", "gcu"),
    ),
    AcceleratorBackend(
        name="ascend",
        visible_devices_env="ASCEND_RT_VISIBLE_DEVICES",
        cpu_shield_value="",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:ascend|cann|torch_npu|hccl|910[bc]|atlas\s*\d+)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("huawei", "ascend", "npu"),
    ),
    AcceleratorBackend(
        name="metax",
        visible_devices_env="MACA_VISIBLE_DEVICES",
        cpu_shield_value="",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:metax|maca|mccl|c500|c550)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("metax",),
    ),
    AcceleratorBackend(
        name="rocm",
        visible_devices_env="HIP_VISIBLE_DEVICES",
        cpu_shield_value="-1",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:rocm|hip|mi300x?|mi325x?|rocblas|ck-tile|rccl)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("amd", "rocm"),
    ),
    AcceleratorBackend(
        name="musa",
        visible_devices_env="MUSA_VISIBLE_DEVICES",
        cpu_shield_value="",
        recipe_pattern=(
            r"(?<![a-z0-9])(?:musa|torch_musa|mccl-musa|mtt\s*s\d+)(?![a-z0-9])"
        ),
        hardware_identity_tokens=("moore", "musa"),
    ),
    AcceleratorBackend(
        name="cpu",
        visible_devices_env=None,
        cpu_shield_value=None,
        recipe_pattern=None,
        hardware_identity_tokens=(),
    ),
    AcceleratorBackend(
        name="other",
        visible_devices_env=None,
        cpu_shield_value=None,
        recipe_pattern=None,
        hardware_identity_tokens=(),
        triage_supported=False,
    ),
)

ACCELERATOR_BACKENDS: dict[str, AcceleratorBackend] = {
    spec.name: spec for spec in _BACKEND_SPECS
}

DEVICE_KINDS: frozenset[str] = frozenset(ACCELERATOR_BACKENDS)

EXECUTION_PLATFORMS: frozenset[str] = frozenset(
    name for name, spec in ACCELERATOR_BACKENDS.items() if spec.triage_supported
)

TRIAGE_BACKENDS: tuple[str, ...] = tuple(sorted(EXECUTION_PLATFORMS))

_BASE_IDENTITY_GENERIC_TOKENS: frozenset[str] = frozenset(
    {"accelerator", "device", "gpu"}
)

HARDWARE_IDENTITY_GENERIC_TOKENS: frozenset[str] = _BASE_IDENTITY_GENERIC_TOKENS | frozenset(
    token
    for spec in _BACKEND_SPECS
    for token in spec.hardware_identity_tokens
)

RECIPE_BACKEND_PATTERNS: dict[str, re.Pattern[str]] = {
    spec.name: compiled
    for spec in _BACKEND_SPECS
    if (compiled := spec.compiled_recipe_pattern()) is not None
}


def normalize_backend_name(kind: str) -> str:
    return kind.strip().lower()


def get_backend(kind: str) -> AcceleratorBackend:
    normalized = normalize_backend_name(kind)
    try:
        return ACCELERATOR_BACKENDS[normalized]
    except KeyError:
        allowed = ", ".join(sorted(ACCELERATOR_BACKENDS))
        raise ValueError(f"unknown accelerator backend {kind!r}; expected one of: {allowed}") from None


def visible_devices_env(kind: str) -> str | None:
    """Return the vendor visibility environment variable name for ``kind``, if any."""
    return get_backend(kind).visible_devices_env


def device_visibility_exports(
    kind: str,
    devices: str,
    *,
    shield: bool = False,
) -> dict[str, str]:
    """Build environment variable assignments controlling physical device visibility.

    For backends with a visibility variable (e.g. ``CUDA_VISIBLE_DEVICES`` or
    ``ENFLAME_VISIBLE_DEVICES``), returns ``{env_var: value}``. For backends
    without one (e.g. ``metal`` or ``cpu``), returns an empty dict.
    """
    spec = get_backend(kind)
    if not spec.visible_devices_env:
        return {}
    if shield:
        value = "" if spec.cpu_shield_value is None else spec.cpu_shield_value
    else:
        value = devices
    return {spec.visible_devices_env: value}
