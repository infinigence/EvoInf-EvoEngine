from __future__ import annotations

from enginetailor.models._manifest import FamilyManifest, GateCapability
from enginetailor.models.gcu.variants import registered_names

MANIFEST = FamilyManifest(
    name="gcu",
    gates=(
        (
            "enginetailor.models.gcu.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset({"--variant", "--model-dir", "--steps", "--max-context"}),
                value_flags=(
                    ("--variant", frozenset(registered_names())),
                ),
                max_shape_positionals=0,
                default_timeout_seconds=7200,
            ),
        ),
    ),
    oracles=(
        ("enginetailor/models/gcu/runner.py", ("teacher_forced_agreement", "precision_probe")),
    ),
    protected_paths=(
        "enginetailor/models/gcu/contracts.py",
        "enginetailor/models/gcu/snapshot.py",
        "enginetailor/models/gcu/variants.py",
        "enginetailor/models/gcu/runtime.py",
        "enginetailor/models/gcu/runner.py",
    ),
)
