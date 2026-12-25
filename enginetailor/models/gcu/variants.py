from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class _VariantSpec:
    name: str
    verdict: str
    description: str
    device: str = "gcu"
    env: dict[str, str] = field(default_factory=dict)


_VARIANT_PUBLIC = _VariantSpec(
    name="public",
    verdict="accepted",
    description="torch_gcu public backend, device='gcu', no candidate patching",
)

_VARIANT_TOPS_MALLOC = _VariantSpec(
    name="tops-malloc-async",
    verdict="prospective",
    description="public backend with PYTORCH_GCU_ALLOC_CONF=backend:topsMallocAsync",
    env={"PYTORCH_GCU_ALLOC_CONF": "backend:topsMallocAsync"},
)

REGISTRY: dict[str, _VariantSpec] = {
    spec.name: spec
    for spec in (_VARIANT_PUBLIC, _VARIANT_TOPS_MALLOC)
}

DEFAULT_GCU_VARIANT = "public"


def registered_names() -> tuple[str, ...]:
    return tuple(sorted(REGISTRY))


def resolve_variant(name: str) -> _VariantSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown gcu variant {name!r}; available: {sorted(REGISTRY)}") from None


def apply_variant(name: str | _VariantSpec) -> _VariantSpec:
    spec = name if isinstance(name, _VariantSpec) else resolve_variant(name)
    os.environ.update(spec.env)
    return spec


def accepted_names() -> tuple[str, ...]:
    return tuple(sorted(name for name, spec in REGISTRY.items() if spec.verdict == "accepted"))
