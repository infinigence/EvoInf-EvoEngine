"""ApxInf text-decode acceptance for Muse Glimmer.

The faithful run builds ``muse_glimmer_greedy`` in the external ApxInf
worktree and checks the frozen 32 greedy ids. ``--mode=speed`` also requires
the warm-decode median to exceed 200 tok/s. The negative control checks a
poisoned ID list and a historical sub-threshold median without loading weights.

Stdout contains exactly one ``GATE PASS`` / ``GATE FAIL`` or ``CONTROL PASS``
line. Child build and generate logs stay off that stream.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

from .contract import MODEL_DIR_NAME, model_root

FROZEN_IDS = (
    13796, 26, 589, 7963, 323, 26049, 373, 30827,
    26, 589, 7963, 323, 31154, 373, 19305, 26,
    589, 7963, 323, 19584, 373, 20589, 26, 589,
    7963, 323, 290, 6048, 27987, 373, 12857, 26,
)
SPEED_BAR_TOK_S = 200.0
EXACT_DECODE_MEDIAN_TOK_S = 39.7097405
DEFAULT_MLX_ROOT = Path.home() / ".venvs/omlx-0.8.8/lib/python3.11/site-packages/mlx"


class GateFailure(Exception):
    """One faithful-run failure. The message is a single verdict suffix."""


def median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise GateFailure("no samples")
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def ids_match(got: list[int], expected: tuple[int, ...] = FROZEN_IDS) -> bool:
    return len(got) == len(expected) and tuple(got) == expected


def clears_speed(samples: list[float]) -> bool:
    return _samples(samples) and median(samples) > SPEED_BAR_TOK_S


def parse_token_ids(stdout: str) -> list[int]:
    found = [
        json.loads(line.removeprefix("token_ids "))
        for line in stdout.splitlines()
        if line.startswith("token_ids ")
    ]
    if len(found) != 1 or not _ids(found[0]):
        raise GateFailure("expected one token_ids line from the ids command")
    return found[0]


def parse_samples(stdout: str) -> list[float]:
    found = [
        json.loads(line.removeprefix("samples "))
        for line in stdout.splitlines()
        if line.startswith("samples ")
    ]
    if len(found) != 1 or not _samples(found[0]):
        raise GateFailure("expected one samples line of six positive finite tok/s values from bench")
    return [float(value) for value in found[0]]


def _ids(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value)
    )


def _samples(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 6
        and all(
            type(item) in (int, float) and math.isfinite(item) and item > 0
            for item in value
        )
    )


def _verdict(kind: str, detail: str) -> int:
    print(f"{kind} {detail}".rstrip())
    return 0 if kind.endswith("PASS") else 1


def _negative_control(mode: str) -> int:
    poisoned = list(FROZEN_IDS)
    poisoned[-1] += 1
    if ids_match(poisoned):
        return _verdict("CONTROL FAIL", "poisoned ids matched the frozen list")
    if mode == "speed" and clears_speed([EXACT_DECODE_MEDIAN_TOK_S] * 6):
        return _verdict("CONTROL FAIL", "exact-decode median cleared 200 tok/s")
    return _verdict(
        "CONTROL PASS",
        f"mode={mode} poisoned_ids=1 speed_bar_tok_s={SPEED_BAR_TOK_S:.0f}",
    )


def _mlx_root() -> Path:
    root = Path(os.environ.get("MLX_ROOT") or DEFAULT_MLX_ROOT).expanduser().resolve()
    if not (root / "lib").is_dir():
        raise GateFailure(f"MLX_ROOT has no lib directory: {root}")
    return root


def _cargo() -> str:
    override = os.environ.get("ENGINETAILOR_CARGO", "").strip()
    if override:
        return override
    home = Path.home() / ".cargo" / "bin" / "cargo"
    if home.is_file() and os.access(home, os.X_OK):
        return str(home)
    found = shutil.which("cargo")
    if found:
        return found
    raise GateFailure("cargo is not on PATH and ~/.cargo/bin/cargo is missing")


def _model_dir() -> Path:
    directory = model_root() / MODEL_DIR_NAME
    if not (directory / "config.json").is_file():
        raise GateFailure(f"Muse checkpoint is missing: {directory}")
    return directory


def _external_repo() -> Path:
    raw = os.environ.get("ENGINETAILOR_EXTERNAL_TARGET_REPO", "").strip()
    if not raw:
        raise GateFailure("ENGINETAILOR_EXTERNAL_TARGET_REPO is unset")
    repo = Path(raw).expanduser().resolve()
    if not repo.is_dir() or not (repo / ".git").exists():
        raise GateFailure(f"external target is not a git worktree: {repo}")
    return repo


def _child_env(mlx_root: Path, repo: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib = str(mlx_root / "lib")
    env["MLX_ROOT"] = str(mlx_root)
    env["DYLD_LIBRARY_PATH"] = lib if not env.get("DYLD_LIBRARY_PATH") else f"{lib}:{env['DYLD_LIBRARY_PATH']}"
    env["CARGO_TARGET_DIR"] = str(repo / "devlocal" / "muse-glimmer" / "target")
    return env


def _run(argv: list[str], env: dict[str, str], cwd: Path, log, timeout: int) -> str:
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GateFailure(f"timed out after {timeout}s: {argv[0]}") from exc
    log.write(f"$ {' '.join(argv)}\nexit {proc.returncode}\n")
    log.write(proc.stdout)
    log.write(proc.stderr)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        detail = tail[-1][:180] if tail else "no output"
        raise GateFailure(f"exit {proc.returncode}: {detail}")
    return proc.stdout


def _faithful(mode: str) -> int:
    repo = _external_repo()
    mlx_root = _mlx_root()
    env = _child_env(mlx_root, repo)
    binary = Path(env["CARGO_TARGET_DIR"]) / "release" / "examples" / "muse_glimmer_greedy"
    log_path = repo / "devlocal" / "muse-glimmer" / "gate-last.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    model = _model_dir()
    with log_path.open("w", encoding="utf-8") as log:
        _run(
            [_cargo(), "build", "--release", "--example", "muse_glimmer_greedy", "-p", "apxinf-model", "--features", "mlx"],
            env,
            repo,
            log,
            timeout=3600,
        )
        ids_out = _run([str(binary), "ids", str(model)], env, repo, log, timeout=1800)
        ids = parse_token_ids(ids_out)
        if not ids_match(ids):
            raise GateFailure("greedy ids differ from the frozen 32")
        if mode == "quality":
            return _verdict("GATE PASS", "mode=quality ids=32")
        bench_out = _run([str(binary), "bench", str(model)], env, repo, log, timeout=3600)
        samples = parse_samples(bench_out)
        rate = median(samples)
        if not clears_speed(samples):
            raise GateFailure(f"mode=speed median_tok_s={rate:.6f} bar_tok_s={SPEED_BAR_TOK_S:.0f}")
        return _verdict("GATE PASS", f"mode=speed median_tok_s={rate:.6f}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("quality", "speed"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    if args.negative_control:
        return _negative_control(args.mode)
    try:
        return _faithful(args.mode)
    except (GateFailure, OSError, ValueError, OverflowError) as exc:
        return _verdict("GATE FAIL", str(exc).replace("\n", " "))


if __name__ == "__main__":
    raise SystemExit(main())
