#!/usr/bin/env python3
"""Execute the verified acceptance contract exactly, without a shell."""

from __future__ import annotations

import argparse
import contextlib
import codecs
import os
import math
import re
import signal
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrate.gate_registry import capability
from orchestrate.verify_config import resolve

_VERDICT_RE = re.compile(r"^(?:GATE|CONTROL) (?:PASS|FAIL)(?::|\s|$)")


class _OuterTermination(BaseException):
    def __init__(self, signum):
        self.signum = signum


def _clean_environment(
    environ: Mapping[str, str],
    contract_environment: Mapping[str, str],
) -> dict[str, str]:
    """Remove ambient candidate knobs, then apply the trusted contract."""
    child = dict(environ)
    preserved_enginetailor = {
        key: child[key]
        # These are dispatch-pinned authorities, not candidate selectors.
        # The supervisor clears ambient values before restoring its trusted
        # verify_env; preserve them across the second sanitization boundary.
        for key in (
            "ENGINETAILOR_MODEL_DIR",
            "ENGINETAILOR_MODEL_REPO",
            "ENGINETAILOR_CAMPAIGN_GPUS",
            "ENGINETAILOR_EXTERNAL_TARGET_ENGINE",
            "ENGINETAILOR_EXTERNAL_TARGET_REPO",
            "ENGINETAILOR_EXTERNAL_TARGET_BRANCH",
            "ENGINETAILOR_EXTERNAL_SOURCE_COMMIT",
        )
        if key in child
    }
    for key in list(child):
        if key.startswith("ENGINETAILOR_") or key in ("PYTHONHOME", "PYTHONPATH"):
            child.pop(key, None)
    child.update(preserved_enginetailor)
    child.update(contract_environment)
    return child


def _run_captured(
    argv: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
) -> tuple[int, str]:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("child timeout must be finite and positive")
    deadline = time.monotonic() + timeout_seconds
    for inherited in (os.environ.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"),
                      environment.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC")):
        if inherited is not None:
            inherited = float(inherited)
            if not math.isfinite(inherited):
                raise ValueError("inherited child deadline must be finite")
            deadline = min(deadline, inherited)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        print("acceptance runner: FAIL — inherited deadline expired", file=sys.stderr)
        return 124, ""
    child_environment = dict(environment)
    child_environment["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(deadline)
    depth = int(os.environ.get("ENGINETAILOR_CAPTURE_DEPTH", "0"))
    if not 0 <= depth <= 16:
        raise ValueError("invalid capture nesting depth")
    child_environment["ENGINETAILOR_CAPTURE_DEPTH"] = str(depth + 1)
    cleanup_grace = max(0.1, 1.2 - 0.8 * depth)
    process = None
    chunks, errors = [], []
    def stream():
        try:
            decoder = codecs.getincrementaldecoder(process.stdout.encoding)(errors="replace")
            while raw := process.stdout.buffer.read1(65536):
                part = decoder.decode(raw)
                chunks.append(part)
                print(part, end="", flush=True)
            tail = decoder.decode(b"", final=True)
            if tail:
                chunks.append(tail)
                print(tail, end="", flush=True)
        except BaseException as exc:
            errors.append(exc)
    reader = None
    timed_out = False
    interrupted = None
    pending_signal = None
    handlers = {}
    def forward(signum, frame):
        nonlocal pending_signal
        first = pending_signal is None
        pending_signal = signum
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
            if first:
                raise _OuterTermination(signum)
    def forward_during_cleanup(signum, frame):
        # A repeated TERM/INT must not interrupt the finally block itself.
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, forward)
    descendant_leak = False
    try:
        process = subprocess.Popen(argv, cwd=cwd, env=child_environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            # Preserve only descriptors already marked inheritable by the
            # outer lock runner; a killed intermediary cannot free a live job.
            start_new_session=True, close_fds=False)
        reader = threading.Thread(target=stream, daemon=True)
        reader.start()
        if pending_signal is not None:
            raise _OuterTermination(pending_signal)
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
        except _OuterTermination as exc:
            interrupted = exc.signum
        if not timed_out and interrupted is None:
            try:
                os.killpg(process.pid, 0)
                descendant_leak = True
            except ProcessLookupError:
                pass
    except _OuterTermination as exc:
        interrupted = exc.signum
    finally:
        # Always clean the owned group, including children that outlive a
        # normally exited leader. Nested wrappers finish inside the
        # supervisor's two-second outer termination grace. Descendant
        # wrappers have a shorter grace than their ancestors.
        try:
            for signum in handlers:
                signal.signal(signum, forward_during_cleanup)
            if process is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=cleanup_grace)
                except subprocess.TimeoutExpired:
                    pass
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                if reader is not None:
                    reader.join(timeout=1)
                if reader is None or not reader.is_alive():
                    process.stdout.close()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    if reader is not None and reader.is_alive():
        raise RuntimeError("acceptance child output did not close after group cleanup")
    if errors:
        raise RuntimeError(f"acceptance output stream failed: {errors[0]}")
    output = "".join(chunks)
    if interrupted is not None:
        print(f"acceptance runner: FAIL — outer signal {interrupted}", file=sys.stderr)
        return 128 + interrupted, output
    if descendant_leak:
        print("acceptance runner: FAIL — descendants survived child leader exit", file=sys.stderr)
        return 1, output
    if timed_out:
        print(
            f"acceptance runner: FAIL — timed out after {timeout_seconds:g}s",
            file=sys.stderr,
        )
        return 124, output
    return process.returncode, output


def _has_expected_verdict(output: str, expected: str) -> bool:
    verdicts = [
        line.strip()
        for line in output.splitlines()
        if _VERDICT_RE.match(line.strip())
    ]
    return len(verdicts) == 1 and (
        verdicts[0] == expected
        or verdicts[0].startswith(expected + " ")
        or verdicts[0].startswith(expected + ":")
    )


def command(
    worktree: Path,
    *,
    negative_control: bool = False,
    python_executable: str | None = None,
) -> tuple[list[str], dict[str, str], dict[str, object]]:
    """Resolve a trusted command, substituting only the verifier interpreter."""
    config = resolve(worktree)
    argv = list(config["argv"])
    argv[0] = python_executable or sys.executable
    registered = capability(str(config["gate_module"]))
    if negative_control:
        argv = registered.control.resolve(argv)
    if registered.trusted_entry:
        # Registry-owned opt-in only: TASK/RESULT/environment cannot choose an
        # executable. Avoid importing a same-named worker gate from its cwd.
        root = Path(__file__).resolve().parents[1]
        entry = root.joinpath(*str(config["gate_module"]).split(".")).with_suffix(".py")
        if not entry.is_file() or not entry.resolve().is_relative_to(root):
            raise ValueError("registered trusted gate entry is missing or escaped control checkout")
        argv = [argv[0], str(entry), "--runtime-worktree", str(worktree.resolve()), *argv[3:]]
    environment = dict(config["environment"])
    if registered.trusted_entry:
        # Absolute model-lane scripts otherwise put profile.py ahead of the
        # standard library profile module when Transformers imports cProfile.
        # The trusted entry explicitly adds only its control repository root.
        environment["PYTHONSAFEPATH"] = "1"
    return argv, environment, config


def execute(
    worktree: Path,
    *,
    negative_control: bool = False,
    environ: Mapping[str, str] | None = None,
    python_executable: str | None = None,
    timeout_seconds: float | None = None,
) -> int:
    """Run the faithful gate or its registered control invocation."""
    argv, contract_environment, config = command(
        worktree,
        negative_control=negative_control,
        python_executable=python_executable,
    )
    if timeout_seconds is None:
        timeout_seconds = capability(str(config["gate_module"])).default_timeout_seconds
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    child_environment = _clean_environment(
        os.environ if environ is None else environ,
        contract_environment,
    )
    environment_keys = ",".join(sorted(contract_environment)) or "(none)"
    variant = "negative-control" if negative_control else "faithful"
    print(
        "acceptance:"
        f" mode={config['mode']} variant={variant}"
        f" env={environment_keys} argv={shlex.join(argv)}",
        flush=True,
    )
    returncode, output = _run_captured(
        argv,
        cwd=worktree,
        environment=child_environment,
        timeout_seconds=timeout_seconds,
    )
    if returncode != 0:
        return returncode if returncode >= 0 else 128 - returncode
    registered = capability(str(config["gate_module"]))
    expected = (
        registered.control.expected_marker
        if negative_control
        else registered.faithful_marker
    )
    if not _has_expected_verdict(output, expected):
        print(
            "acceptance runner: FAIL — child exited zero without exactly one "
            f"{expected!r} verdict",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="execute the verified task acceptance command"
    )
    parser.add_argument("worktree", type=Path)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
    )
    args = parser.parse_args(argv)
    try:
        return execute(
            args.worktree.resolve(),
            negative_control=args.negative_control,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError) as exc:
        print(f"acceptance runner: FAIL — {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
