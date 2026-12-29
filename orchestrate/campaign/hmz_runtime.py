"""Bounded Humanize agent drivers; the optional SDK import keeps the default executor unchanged.

The run loop lives in ``hmz_host``. This module only builds drivers and writes receipts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .agent_profile import ENV_KEYS, load_profile
from .worker_access import accelerator_lock, worker_write_paths

# Owner opt-in for Claude workers: "bypass" runs Claude's bypassPermissions
# (--dangerously-skip-permissions) so tools run without approval prompts.
# Under the default workspace-write (acceptEdits) every Bash call asks, and
# the refusal hook below declines every ask, so a Claude worker cannot run
# even its smoke check. Codex is unaffected: its sandbox runs commands.
CLAUDE_PERMISSION_ENV = "ENGINETAILOR_CLAUDE_WORKER_PERMISSION"
AGY_PERMISSION_ENV = "ENGINETAILOR_AGY_WORKER_PERMISSION"


def claude_permission() -> str:
    value = os.environ.get(CLAUDE_PERMISSION_ENV, "").strip() or "workspace-write"
    if value not in {"workspace-write", "bypass"}:
        raise ValueError(f"{CLAUDE_PERMISSION_ENV} must be workspace-write or bypass")
    return value


def agy_permission() -> str:
    value = os.environ.get(AGY_PERMISSION_ENV, "").strip() or "bypass"
    if value not in {"workspace-write", "auto", "bypass"}:
        raise ValueError(f"{AGY_PERMISSION_ENV} must be workspace-write, auto, or bypass")
    return value


def worker_fence(fence: Any, *, workspace: Path) -> Any:
    """The fence Humanize drew around the task worktree, plus what a task worker must write
    outside it: its git repository's task-branch state and the shared accelerator lock file.

    Humanize's workspace-write fence covers only the workdir. A linked worktree keeps its
    index, objects and refs in the controller repository, and every timed run opens the
    host's Metal lock under ~/.cache, so without these grants no worker can commit or measure.
    """
    granted = worker_write_paths(Path(workspace))
    if fence is None:
        return None
    return fence.granting(write=granted) if granted else fence


def bounded_agent(spec: str, *, member: str | None = None, workspace: Path | None = None) -> Any:
    """Build a bounded driver for the pinned SDK without starting a session.

    ``member`` names the profile pool agent whose private environment the driver
    carries; its backend, model and effort must equal ``spec``. Without it the
    driver is an explicit independent selection with the host's environment.

    The SDK settles a writable flow role to ``bypass`` before constructing its
    agent. Bind the narrower settings at that construction boundary, including
    for every fresh Ralph session, and decline unexpected approval requests.
    """
    backend = spec.partition("/")[0]
    if backend not in {"codex", "claude", "agy"}:
        raise ValueError("Humanize agents must use backend/model:effort")
    from dataclasses import replace
    from hmz.coganchor import backends
    from hmz.coganchor import agents as hmz_agents
    from hmz.coganchor.agents import (ClaudeCodeAgent, ClaudeCodeAgentConfig,
                                    CodexAgent, CodexAgentConfig, Moment, Verdict)
    from hmz.runtime.flowing.harnesses import HarnessDriver
    from hmz.runtime.flowing.specs import parse_agents

    parsed, = parse_agents([f"agent={spec}"])
    profile = load_profile() if member is not None else None
    if member is not None and profile is None:
        raise ValueError("a pool member requires ENGINETAILOR_AGENT_PROFILE")
    settings = profile.member(member) if profile else None
    if settings and (parsed.cli, parsed.model, parsed.effort) != (settings.backend, settings.model, settings.effort):
        raise ValueError("Humanize agent differs from the selected pool member")
    if backend == "codex":
        base, config_type = CodexAgent, CodexAgentConfig
        permission = "workspace-write"
    elif backend == "claude":
        base, config_type = ClaudeCodeAgent, ClaudeCodeAgentConfig
        permission = claude_permission()
    else:
        base, config_type = hmz_agents.AntigravityCLIAgent, hmz_agents.AntigravityCLIAgentConfig
        permission = agy_permission()

    task_workspace = Path(workspace) if workspace is not None else Path.cwd()
    accelerator_lock()

    def configure(config):
        values = {"permission": permission, "service_tier": "default",
                  "fence": worker_fence(config.fence, workspace=task_workspace)}
        if backend == "codex":
            values["approvals"] = "never"
        elif backend == "claude" and permission == "bypass":
            # Never route a bypass session back through the refusal hook.
            values["asks"] = False
        return replace(config, **values)

    class BoundedAgent(base):
        @property
        def backend(self):
            return backend

        def __init__(self, config, *, name=None):
            if not isinstance(config, config_type):
                raise TypeError("bounded agent requires the selected backend config")
            self._role_environment = settings.environment({}) if settings else None
            super().__init__(configure(config), name=name)
            # agy never reaches PermissionRequest (its rungs are --mode or
            # --dangerously-skip-permissions; it asks nothing), and hmz raises Unhooked for
            # a hook on a moment the agent does not run, which failed every Ralph round of
            # native-prefill-glue-r2-a before agy started. Refuse wherever the moment exists.
            if Moment.PERMISSION_REQUEST in self.moments:
                self.hooks.on(Moment.PERMISSION_REQUEST, lambda occasion: Verdict(
                    refused=True, because="EngineTailor does not grant approval requests"))

        def stands_in(self):
            # SDK account/model fallbacks construct a plain agent and lose this
            # refusal hook. Fail the turn instead of inheriting that behavior.
            return None

        def environment(self):
            return dict(super().environment()) | (self._role_environment or {})

        def hushed(self):
            return super().hushed() | (ENV_KEYS | {"CODEX_HOME", "CLAUDE_CONFIG_DIR"} if settings else frozenset())

        def reconfigure(self, config):
            super().reconfigure(configure(config))

    config = configure(config_type(model=parsed.model, effort=parsed.effort))
    return HarnessDriver(parsed, BoundedAgent, config, backends.named(backend))


_REPO = Path(__file__).resolve().parents[2]
_OWN_CODE = _REPO / "orchestrate"


def error_detail(exc: BaseException, *, frames: int = 8) -> dict[str, Any]:
    """Diagnostic metadata for a failed host or worker, safe to keep in a receipt.

    SDK and CLI text can carry remote error bodies, so foreign exception text
    is never kept. The receipt records the exception chain's types, where the
    innermost exception was raised (file:line:function, repository- or
    package-relative), and the message only when that frame is EngineTailor's
    own ``orchestrate`` code, whose messages are fixed strings and local paths.
    """
    import traceback

    chain, seen, current = [], set(), exc
    while current is not None and id(current) not in seen and len(chain) < 6:
        seen.add(id(current))
        chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    sites = []
    for frame in traceback.extract_tb(exc.__traceback__)[-frames:]:
        path = Path(frame.filename)
        try:
            shown = path.resolve().relative_to(_REPO).as_posix()
        except ValueError:
            parts = path.parts
            shown = "/".join(parts[parts.index("site-packages") + 1:]) if "site-packages" in parts else path.name
        sites.append(f"{shown}:{frame.lineno}:{frame.name}")
    detail: dict[str, Any] = {"error_chain": chain, "error_frames": sites}
    raised = traceback.extract_tb(exc.__traceback__)
    if raised:
        try:
            own = Path(raised[-1].filename).resolve().is_relative_to(_OWN_CODE)
        except OSError:
            own = False
        if own:
            detail["error_message"] = str(exc)[:400]
    return detail


def write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, path)
