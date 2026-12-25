from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

try:
    import torch_gcu  # noqa: F401
except ImportError:
    torch_gcu = None


def _gcu_ready() -> bool:
    return torch_gcu is not None and hasattr(torch, "gcu")


@dataclass
class GcuSession:
    device: str
    model: object
    tokenizer: object

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text).ids)

    def tensor(self, ids: Sequence[int], device: str | None = None) -> torch.Tensor:
        return torch.tensor(list(ids), device=device or self.device)


def synchronize(device: str) -> None:
    if device == "gcu":
        torch.gcu.synchronize()
    elif device in ("cuda", "mps"):
        getattr(torch, device).synchronize()


def available(device: str) -> bool:
    if device == "gcu":
        return _gcu_ready() and bool(torch.gcu.is_available())
    if device == "cpu":
        return True
    if device in ("cuda", "mps"):
        return bool(getattr(torch, device).is_available())
    return False


def device_count(device: str) -> int:
    if device == "gcu":
        return int(torch.gcu.device_count()) if _gcu_ready() else 0
    if device == "cpu":
        return 1
    if device in ("cuda", "mps"):
        return int(getattr(torch, device).device_count())
    return 0


def greedy_step(logits: torch.Tensor) -> int:
    synchronize(str(logits.device).split(":")[0])
    return int(logits.float().argmax(dim=-1).item())


def environment_manifest(device: str) -> list[str]:
    lines = [f"python-device={device}", f"torch={torch.__version__}"]
    if device == "gcu":
        lines.append(f"gcu-available={available('gcu')}")
        lines.append(f"gcu-count={device_count('gcu')}")
    elif device == "cpu":
        lines.append("cpu-reference=eager")
    return lines
