"""Writable paths outside a dispatched task worktree."""
from __future__ import annotations

import os
from pathlib import Path

# What a task worker in a linked worktree writes in the shared repository: commits on its
# own task/* branch (objects, the branch ref and its reflog) and the worktrees/ admin
# directory, which holds its own index and the detached source worktrees a gate builds.
# main, base, config and hooks stay read-only.
GIT_WRITE = ("objects", "refs/heads/task", "logs/refs/heads/task", "worktrees")


def _git_write_paths(workspace: Path) -> tuple[str, ...]:
    import subprocess
    try:
        own, common = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
            capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return ()
    if Path(own).resolve() == Path(common).resolve():
        return ()
    return tuple(str((Path(common) / name).resolve(strict=True)) for name in GIT_WRITE
                 if (Path(common) / name).is_dir() and not (Path(common) / name).is_symlink())


def accelerator_lock() -> str | None:
    import stat
    named = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK")
    if not named:
        return None
    lock = Path(named).expanduser()
    try:
        if stat.S_ISREG(lock.lstat().st_mode):
            return str(lock.resolve(strict=True))
    except OSError:
        pass
    raise ValueError("ENGINETAILOR_ACCELERATOR_LOCK must name an existing regular file")


def worker_write_paths(workspace: Path) -> tuple[str, ...]:
    lock = accelerator_lock()
    return (*((lock,) if lock else ()), *_git_write_paths(workspace))
