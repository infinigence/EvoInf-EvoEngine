"""Opt-in TorchInductor GEMM autotuning for the Pi05 Orin compile path.

This module deliberately imports neither :mod:`torch` nor TorchInductor at
module import time.  The default-off path is therefore inert.  The candidate
compile seams call :func:`prepare_sm87_autotune` immediately before creating a
compiled V/L callable; only an explicitly requested, actual CUDA sm_87 device
may mutate the process-wide Inductor configuration.
"""
from __future__ import annotations

import functools
import importlib
import os
import threading
from typing import Any, Callable


_ENV_NAME = "ENGINETAILOR_PI05_SM87_AUTOTUNE"
_OFF_SIGNATURE = "off"
_ON_SIGNATURE = "sm87-max-autotune-gemm-aten-triton-v1"
_WRAPPER_MARKER = "_ane_pi05_sm87_autotune_wrapper"
_WRAPPER_ORIGINAL = "_ane_pi05_original_is_big_gpu"
_MISSING = object()
_LOCK = threading.RLock()

# The setting is process-wide, so retain exactly the values/functions displaced
# by this helper.  This also makes an in-process 1 -> 0 env toggle faithful:
# callers rebuild their compile caches under the restored Inductor defaults.
_managed_config: Any | None = None
_managed_utils: Any | None = None
_original_max_autotune_gemm: Any = _MISSING
_original_max_autotune_gemm_backends: Any = _MISSING
_installed_wrapper: Callable[..., Any] | None = None


def _env_enabled() -> bool:
    return os.environ.get(_ENV_NAME, "0").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _is_cuda_device(device: Any) -> bool:
    device_type = getattr(device, "type", None)
    if device_type is not None:
        return device_type == "cuda"
    if isinstance(device, str):
        return device.split(":", 1)[0].lower() == "cuda"
    return False


def _cuda_capability(torch_module: Any, device: Any) -> tuple[int, int] | None:
    try:
        capability = torch_module.cuda.get_device_capability(device)
        return int(capability[0]), int(capability[1])
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
        # Fail closed on CPU-only hosts, an unavailable driver, or an invalid
        # device.  The ordinary candidate compile path remains unchanged.
        return None


def _is_actual_sm87(torch_module: Any, device: Any) -> bool:
    return _is_cuda_device(device) and _cuda_capability(torch_module, device) == (8, 7)


def _load_inductor_module(
    torch_module: Any,
    name: str,
    import_module: Callable[[str], Any],
) -> Any:
    """Return an already-imported Inductor module or import it lazily."""
    inductor = getattr(torch_module, "_inductor", None)
    loaded = getattr(inductor, name, None) if inductor is not None else None
    if loaded is not None:
        return loaded
    return import_module(f"torch._inductor.{name}")


def _wrapper_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if args:
        return args[0]
    if "index" in kwargs:
        return kwargs["index"]
    # torch 2.11's is_big_gpu(index_or_device=0) defaults to device zero.
    return kwargs.get("device", 0)


def _make_is_big_gpu_wrapper(
    original: Callable[..., Any],
    torch_module: Any,
) -> Callable[..., Any]:
    @functools.wraps(original)
    def sm87_is_big_gpu(*args: Any, **kwargs: Any) -> Any:
        device = _wrapper_device(args, kwargs)
        if _env_enabled() and _cuda_capability(torch_module, device) == (8, 7):
            return True
        return original(*args, **kwargs)

    setattr(sm87_is_big_gpu, _WRAPPER_MARKER, True)
    setattr(sm87_is_big_gpu, _WRAPPER_ORIGINAL, original)
    return sm87_is_big_gpu


def _restore_managed_state() -> None:
    global _managed_config
    global _managed_utils
    global _original_max_autotune_gemm
    global _original_max_autotune_gemm_backends
    global _installed_wrapper

    if _managed_config is not None:
        if _original_max_autotune_gemm is not _MISSING:
            _managed_config.max_autotune_gemm = _original_max_autotune_gemm
        if _original_max_autotune_gemm_backends is not _MISSING:
            _managed_config.max_autotune_gemm_backends = (
                _original_max_autotune_gemm_backends
            )
    if (
        _managed_utils is not None
        and _installed_wrapper is not None
        and getattr(_managed_utils, "is_big_gpu", None) is _installed_wrapper
    ):
        _managed_utils.is_big_gpu = getattr(
            _installed_wrapper, _WRAPPER_ORIGINAL
        )

    _managed_config = None
    _managed_utils = None
    _original_max_autotune_gemm = _MISSING
    _original_max_autotune_gemm_backends = _MISSING
    _installed_wrapper = None


def _activate(
    torch_module: Any,
    import_module: Callable[[str], Any],
) -> None:
    global _managed_config
    global _managed_utils
    global _original_max_autotune_gemm
    global _original_max_autotune_gemm_backends
    global _installed_wrapper

    config = _load_inductor_module(torch_module, "config", import_module)
    utils = _load_inductor_module(torch_module, "utils", import_module)

    if (
        _managed_config is not None
        and (_managed_config is not config or _managed_utils is not utils)
    ):
        _restore_managed_state()

    if _managed_config is None:
        _managed_config = config
        _managed_utils = utils
        _original_max_autotune_gemm = getattr(
            config, "max_autotune_gemm", _MISSING
        )
        _original_max_autotune_gemm_backends = getattr(
            config, "max_autotune_gemm_backends", _MISSING
        )

    # Direct assignment works whether torch._inductor.config was imported
    # before this helper or is being imported above for the first time.
    config.max_autotune_gemm = True
    config.max_autotune_gemm_backends = "ATEN,TRITON"

    current = utils.is_big_gpu
    if not getattr(current, _WRAPPER_MARKER, False):
        current = _make_is_big_gpu_wrapper(current, torch_module)
        utils.is_big_gpu = current
    _installed_wrapper = current


def prepare_sm87_autotune(
    device: Any,
    *,
    torch_module: Any | None = None,
    import_module: Callable[[str], Any] = importlib.import_module,
) -> str:
    """Apply the opt-in for an actual sm_87 candidate compile and return its mode.

    The returned stable string belongs in every affected compile-cache
    signature.  With the env unset, this function does not import TorchInductor
    and does not query CUDA.  If an earlier in-process call enabled the mode, a
    later disabled/non-sm87 call restores the displaced settings.
    """
    with _LOCK:
        if not _env_enabled():
            _restore_managed_state()
            return _OFF_SIGNATURE

        if torch_module is None:
            torch_module = importlib.import_module("torch")
        if not _is_actual_sm87(torch_module, device):
            _restore_managed_state()
            return _OFF_SIGNATURE

        _activate(torch_module, import_module)
        return _ON_SIGNATURE


def compile_cache_signature(
    *parts: Any,
    sm87_autotune: str,
) -> tuple[Any, ...]:
    """Append the sm87 mode to a V/L compile-cache signature."""
    return (*parts, ("sm87_autotune", sm87_autotune))


def _reset_for_tests() -> None:
    """Restore any fake/real modules changed by a unit test."""
    with _LOCK:
        _restore_managed_state()
