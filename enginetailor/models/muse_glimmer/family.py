"""Register four independent checks for Muse Glimmer text on Apple silicon."""

from enginetailor.models._manifest import FamilyManifest, GateCapability

from .contract import PRECISION


def _paired_gate(timeout: int) -> GateCapability:
    return GateCapability(
        precisions=frozenset({PRECISION}),
        allowed_flags=frozenset({"--candidate-variant", "--repeats"}),
        value_flags=(
            ("--candidate-variant", frozenset({"candidate", "stock"})),
            ("--repeats", frozenset({"6", "12", "24"})),
        ),
        max_shape_positionals=0,
        default_timeout_seconds=timeout,
    )


MANIFEST = FamilyManifest(
    name="muse_glimmer",
    gates=(
        ("enginetailor.models.muse_glimmer.gate", _paired_gate(1800)),
        ("enginetailor.models.muse_glimmer.decode_gate", _paired_gate(3600)),
        ("enginetailor.models.muse_glimmer.dflash_gate", _paired_gate(7200)),
        (
            "enginetailor.models.muse_glimmer.apxinf_gate",
            GateCapability(
                precisions=frozenset({PRECISION}),
                allowed_flags=frozenset({"--mode"}),
                value_flags=(("--mode", frozenset({"quality", "speed"})),),
                required_flags=frozenset({"--mode"}),
                max_shape_positionals=0,
                default_timeout_seconds=7200,
            ),
        ),
    ),
    # Keep the reference functions frozen even in an editable candidate module.
    oracles=(
        ("enginetailor/models/muse_glimmer/variants.py", ("stock",)),
        ("enginetailor/models/muse_glimmer/decode_variants.py", ("stock",)),
        ("enginetailor/models/muse_glimmer/dflash_variants.py", ("reference_settings",)),
    ),
    protected_paths=(
        "enginetailor/models/muse_glimmer/__init__.py",
        "enginetailor/models/muse_glimmer/family.py",
        "enginetailor/models/muse_glimmer/contract.py",
        "enginetailor/models/muse_glimmer/gate.py",
        "enginetailor/models/muse_glimmer/workload.py",
        "enginetailor/models/muse_glimmer/decode_gate.py",
        "enginetailor/models/muse_glimmer/decode_workload.py",
        "enginetailor/models/muse_glimmer/apxinf_gate.py",
        "enginetailor/models/muse_glimmer/dflash_gate.py",
        "enginetailor/models/muse_glimmer/dflash_workload.py",
        "tests/test_muse_glimmer_gate.py",
        "tests/test_muse_glimmer_decode_gate.py",
        "tests/test_muse_glimmer_apxinf_gate.py",
        "tests/test_muse_glimmer_dflash_gate.py",
    ),
)
