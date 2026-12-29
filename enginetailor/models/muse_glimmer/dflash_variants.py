"""The editable seam for the Muse Glimmer DFlash opt-in target.

``dflash_gate`` launches two oMLX 0.8.8 servers. The reference server always
uses ``reference_settings`` (DFlash off). The candidate server uses
``candidate_settings`` unless the gate is invoked with ``--candidate-variant=stock``,
in which case it uses the reference settings too, and the run is an A/A twin.

What a candidate may change here: the DFlash knobs the serving path actually
reads (enabled, block size, verify mode, draft quant). Do not point the draft
model at a different checkpoint, and do not edit the gate or the workload.
"""

from __future__ import annotations

from .dflash_workload import DRAFT_MODEL


def reference_settings() -> dict:
    """DFlash off. Both arms use this for an A/A twin."""
    return {
        "dflash_enabled": False,
        "dflash_block_size": 8,
        "dflash_draft_model": DRAFT_MODEL,
        "dflash_draft_quant_enabled": False,
        "dflash_verify_mode": "adaptive",
    }


def candidate_settings() -> dict:
    """Adaptive verification, block eight, no extra draft quantization.

    VERDICT: the optional oMLX 0.8.8 configuration passed the three probes
    and reduced median server TPOT from 19.055 to 7.244 ms on independent
    verification. The reference stays off. This does not select a serving default.
    """
    settings = reference_settings()
    settings["dflash_enabled"] = True
    return settings


VARIANTS = {
    "stock": reference_settings,
    "candidate": candidate_settings,
}
