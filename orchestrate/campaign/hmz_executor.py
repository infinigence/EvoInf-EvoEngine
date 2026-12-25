"""Prepare and control a native Humanize task package, without the legacy manager."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from .hmz_runtime import write_receipt
from .agent_profile import load_profile
from orchestrate.round_progress import read_records, summarize

CONTROL = '.enginetailor-hmz'
PIN = 'e70fdb1242ffc4ed6bf049644456e5b6712287c9'
# Builtin flows at the pin and their declared roles. A role binds by default to the
# profile role of the same name, else to the profile worker. Any other flow is a
# package flow: a workspace-relative ``*.py`` the manager wrote for this task.
BUILTIN_FLOWS = {
    'ralph_loop': ('agent',), 'continue_loop': ('agent',), 'stateful_ralph': ('agent',),
    'goal': ('worker',), 'flame_chase': ('first_chaser', 'second_chaser'), 'rlar': ('actor', 'reviewer'),
}
ROLE_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def executor_sources() -> dict[str, str]:
    here = Path(__file__).resolve()
    files = [here, here.with_name('hmz_runtime.py'), here.with_name('hmz_host.py'),
             here.with_name('agent_profile.py'), here.with_name('worker_access.py'),
             here.parents[1] / 'round_progress.py',
             here.parents[1] / 'lock_run.py']
    return {str(path): digest(path) for path in files}


def flow_reference(workspace: Path, flow: str) -> tuple[str, str | None]:
    """The flow as the host names it, and the package file to freeze if it is one."""
    if flow in BUILTIN_FLOWS:
        return flow, None
    relative = Path(flow)
    if relative.is_absolute() or relative.suffix != '.py' or '..' in relative.parts:
        raise ValueError('flow must be a builtin name or a workspace-relative .py package flow')
    path = workspace / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError('package flow must be a regular file in the workspace')
    return str(path.resolve()), relative.as_posix()


def bind_agents(flow: str, agents: dict[str, str] | None, agent: str | None, profile) -> dict[str, dict]:
    """Bind each flow role to a pool member, or to an explicit spec when no profile exists.

    With a profile every role names a pool member, so no agent inherits the
    manager's credentials; an explicit spec is accepted only without one.
    """
    if agents is None:
        if flow not in BUILTIN_FLOWS:
            raise ValueError('a package flow must bind its roles with --agents role=member')
        if profile:
            agents = {role: profile.roles.get(role, profile.roles['worker']) for role in BUILTIN_FLOWS[flow]}
        elif agent and len(BUILTIN_FLOWS[flow]) == 1:
            agents = {BUILTIN_FLOWS[flow][0]: agent}
        else:
            raise ValueError('without an agent profile, bind every role with --agents role=backend/model:effort')
    if not agents or any(not isinstance(role, str) or not ROLE_RE.fullmatch(role) for role in agents):
        raise ValueError('flow roles must be identifiers')
    bound = {}
    for role, value in agents.items():
        if profile:
            member = profile.member(value)
            bound[role] = {'member': value, 'spec': member.spec(), 'metadata': member.metadata()}
        else:
            if value.partition('/')[0] not in {'codex', 'claude', 'agy'}:
                raise ValueError('agent must use codex/model:effort, claude/model:effort, or agy/model:effort')
            bound[role] = {'member': None, 'spec': value}
    if profile and agent is not None and agent != profile.agent('worker').spec():
        raise ValueError('agent differs from the selected profile worker')
    return bound


def check_flow(python: str, workspace: Path, flow: str, bound: dict[str, dict]) -> None:
    """Let the pinned SDK refuse an unknown flow or an undeclared role before any budget starts.

    Constructing a run validates the flow and its role binding without starting an
    agent or writing an epic.
    """
    code = ("import json,sys\n"
            "from datetime import timedelta\n"
            "from pathlib import Path\n"
            "from hmz.sdk import Hmz\n"
            "workspace,flow,agents=sys.argv[1],sys.argv[2],json.loads(sys.argv[3])\n"
            "Hmz(Path(workspace)).run(flow,'preparation check',agents=agents,"
            "budget={'duration':timedelta(seconds=60),'graceful':False}).close()\n")
    result = subprocess.run([python, '-I', '-B', '-c', code, str(workspace), flow,
                             json.dumps({role: value['spec'] for role, value in bound.items()})],
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
        raise ValueError('Humanize refused the flow or its roles: ' + (lines[-1] if lines else 'unknown error'))


def protected_digests(paths) -> dict[str, str]:
    """Trusted evaluator, stored baseline or other file the run must not change."""
    result = {}
    for raw in paths:
        path = Path(raw)
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise ValueError('protected inputs must be absolute regular files')
        result[str(path.resolve())] = digest(path)
    return result


def package_directory(workspace: Path, directory: Path | None = None) -> Path:
    if directory is None:
        return workspace / CONTROL
    directory = directory.resolve()
    if not directory.is_relative_to(workspace.resolve() / 'runs'):
        raise ValueError('dispatched Humanize evidence must live under runs/')
    return directory


@contextlib.contextmanager
def locked(workspace: Path, directory: Path | None = None):
    directory = package_directory(workspace, directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'control.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield directory


def environment(python: str) -> dict:
    """Bind the actual installed distribution, not merely a version string."""
    code = '''import hashlib,json
from importlib.metadata import distribution
from pathlib import Path
x=distribution('hmz')
h=hashlib.sha256()
for f in sorted(x.files or [],key=str):
 if str(f).startswith('hmz/') and str(f).endswith('.py'):
  h.update(str(f).encode());h.update(Path(x.locate_file(f)).read_bytes())
print(json.dumps({'version':x.version,'source':json.loads(x.read_text('direct_url.json') or '{}'),'sha256':h.hexdigest()}))
'''
    result = subprocess.run([python, '-c', code], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def host_environment(environ=None) -> dict:
    """The host's environment with ENGINETAILOR_CODEX_BIN's directory first on PATH.

    Humanize resolves the Codex CLI by the name `codex` on PATH and a few fixed
    directories, not through ENGINETAILOR_CODEX_BIN, so a CLI shipped inside an
    application bundle is otherwise invisible to it.
    """
    env = dict(os.environ if environ is None else environ)
    binary = env.get('ENGINETAILOR_CODEX_BIN', '')
    if binary and Path(binary).name == 'codex' and Path(binary).is_file():
        directory = str(Path(binary).absolute().parent)
        parts = [part for part in env.get('PATH', '').split(os.pathsep) if part and part != directory]
        env['PATH'] = os.pathsep.join([directory, *parts])
    return env


def round_prompt() -> str:
    helper = Path(__file__).resolve().parents[1] / 'round_progress.py'
    return (
        "Read AGENTS.md and the compiled .task-contract.json when present, then TASK.md, runs/LATEST.md and prior handoffs before one bounded experiment. "
        "Never print or save credential values or environment-file contents. "
        "Run the trusted preflight from your own execution permissions before experiments. Query the trusted evaluator's best action and start from its verified best; never treat an unverified HEAD as best. "
        "Keep the frozen correctness reference and original deadline. Reuse failed evidence; do not redraw spent trials. "
        "After each turn record a handoff using python " + str(helper) +
        " record --workspace . --round <unique-id> --outcome experiment|blocked|status "
        "--candidate <source-file> --evidence <result-file> --parent-best <verified-commit> "
        "--next-action <concrete-action> [--blocker <stable-condition>]. "
        "An experiment needs new measured evidence; status-only audits are status, not experiments. "
        "For repeated access or service failures use the same blocker identity even when probe timestamps change. "
        "Save transferable mechanisms with supporting evidence under runs/<round>/recipes; distinguish hypotheses, "
        "local measurements and independent acceptance. Do not modify the judge or invent a passing result.\n"
    )


def submission_preflight(workspace: Path) -> dict:
    """Probe a configured external judge without starting the task clock."""
    descriptor = workspace / 'trusted-judge.json'
    if not descriptor.exists():
        return {'status': 'not_configured'}
    binding = json.loads(descriptor.read_text())
    candidate = subprocess.check_output(['git', '-C', str(workspace), 'rev-parse', 'HEAD'], text=True).strip()
    command = [binding['python'], binding['adapter'], '--config', binding['config'],
               '--config-sha256', binding['sha256'], 'preflight', '--candidate', candidate,
               '--round', 'launch-preflight']
    result = subprocess.run(command, cwd=binding['controller'], check=True,
                            capture_output=True, text=True, timeout=60)
    receipt = json.loads(result.stdout)
    if receipt.get('status') != 'PASS' or receipt.get('model_requests') != 0:
        raise ValueError('submission preflight did not prove a zero-model PASS')
    return receipt


def _clock_time(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError('campaign clock timestamps must be UTC strings')
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError('campaign clock timestamps must have an explicit UTC timezone')
    return parsed


def campaign_clock_binding(path: Path, *, hours: float, expected_sha256: str | None = None) -> dict:
    """Adopt an existing owner window without starting another wall budget."""
    if not path.is_absolute() or path != path.resolve(strict=True) or not path.is_file():
        raise ValueError('campaign clock must be a canonical absolute file path')
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError('campaign clock bytes changed after preparation')
    clock = json.loads(raw)
    fields = {'schema_version', 'campaign', 'budget_hours', 'start_utc',
              'source_search_cutoff_utc', 'hard_end_utc'}
    if (not isinstance(clock, dict) or not fields <= clock.keys()
            or clock.keys() - fields - {'authority'} or type(clock['schema_version']) is not int
            or clock['schema_version'] != 1):
        raise ValueError('unsupported campaign clock schema')
    campaign = clock['campaign']
    if (not isinstance(campaign, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', campaign)
            or '..' in campaign):
        raise ValueError('invalid campaign clock identity')
    if 'authority' in clock and (not isinstance(clock['authority'], str) or not clock['authority'].strip()):
        raise ValueError('campaign clock authority must be nonempty text')
    start, cutoff, end = (_clock_time(clock[key]) for key in
                          ('start_utc', 'source_search_cutoff_utc', 'hard_end_utc'))
    if (type(clock['budget_hours']) not in (int, float) or clock['budget_hours'] != hours
            or (end - start).total_seconds() != hours * 3600):
        raise ValueError('campaign clock duration must equal requested hours and budget_hours')
    if not start < cutoff < end:
        raise ValueError('campaign source cutoff must be inside its original window')
    if not start.timestamp() <= time.time() < end.timestamp():
        raise ValueError('campaign clock has not started or its deadline expired')
    return {'path': str(path), 'sha256': sha256, 'campaign': campaign,
            **{key: clock[key] for key in ('start_utc', 'source_search_cutoff_utc', 'hard_end_utc')}}


def _verify_campaign_clock(manifest: dict) -> dict | None:
    binding = manifest.get('campaign_clock')
    if binding is None:
        return None
    if (not isinstance(binding, dict) or set(binding) !=
            {'path', 'sha256', 'campaign', 'start_utc', 'source_search_cutoff_utc', 'hard_end_utc'}
            or not isinstance(binding['path'], str)
            or not re.fullmatch(r'[0-9a-f]{64}', str(binding['sha256']))):
        raise ValueError('invalid campaign clock binding')
    current = campaign_clock_binding(Path(binding['path']), hours=manifest['hours'],
                                     expected_sha256=binding['sha256'])
    if current != binding:
        raise ValueError('campaign clock binding changed after preparation')
    start, end = manifest['started_at'], manifest['deadline']
    if (start is None) != (end is None) or (start is not None and
            (start != _clock_time(binding['start_utc']).timestamp()
             or end != _clock_time(binding['hard_end_utc']).timestamp())):
        raise ValueError('package window differs from its bound campaign clock')
    return binding


def prepare(workspace: Path, *, python: str, hours: float, flow: str = 'ralph_loop',
            agents: dict[str, str] | None = None, agent: str | None = None,
            protect=(), max_cost: float | None = None,
            campaign_clock: Path | None = None, control_directory: Path | None = None,
            dispatch_deadline: float | None = None) -> dict:
    workspace = workspace.resolve()
    if not 0 < hours <= 168:
        raise ValueError('hours must be positive and at most 168')
    if max_cost is not None and (not math.isfinite(max_cost) or max_cost <= 0):
        raise ValueError('max cost must be positive and finite')
    reference, package_flow = flow_reference(workspace, flow)
    profile = load_profile()
    bound = bind_agents(flow, agents, agent, profile)
    if dispatch_deadline is not None:
        if campaign_clock is not None or not math.isfinite(dispatch_deadline) or dispatch_deadline <= time.time():
            raise ValueError('dispatch requires one future absolute deadline')
        if dispatch_deadline > time.time() + hours * 3600:
            raise ValueError('dispatch deadline exceeds the requested budget')
    clock = campaign_clock_binding(campaign_clock, hours=hours) if campaign_clock is not None else None
    files = ['AGENTS.md', 'TASK.md']
    tests = [str(p.relative_to(workspace)) for p in sorted((workspace / 'tests').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    if not tests:
        raise ValueError('task package requires tests/')
    writable = set()
    if control_directory is not None:
        contract = json.loads((workspace / '.task-contract.json').read_text())
        writable = set(contract.get('policy', {}).get('source_change_paths', []))
        files.append('.worker-prompt.txt')
    files += [name for name in tests if name not in writable]
    if package_flow is not None:
        if package_flow in writable:
            raise ValueError('a package flow must not be a writable source path')
        files.append(package_flow)
    for name in ['.task-contract.json', 'task-contract.json', 'trusted-judge.json', 'evidence-refs.json']:
        if (workspace / name).is_file():
            files.append(name)
    hashes = {name: digest(workspace / name) for name in files}
    env = environment(python)
    source = env['source']
    revision = source.get('vcs_info', {}).get('commit_id')
    if revision != PIN:
        # A wheel built from our reviewed local checkout retains a file URL.
        from urllib.parse import urlparse, unquote
        parsed = urlparse(source.get('url', ''))
        if parsed.scheme != 'file':
            raise ValueError('Humanize must be installed from the pinned upstream commit')
        local = Path(unquote(parsed.path))
        revision = subprocess.check_output(['git', '-C', str(local), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(local), 'status', '--porcelain'], text=True).strip()
        if revision != PIN or dirty:
            raise ValueError('local Humanize source must be clean at the pinned commit')
    protected = protected_digests(protect)
    if any(Path(name).is_relative_to(workspace) and Path(name).relative_to(workspace).as_posix() in writable
           for name in protected):
        raise ValueError('a protected input must not be a writable source path')
    check_flow(python, workspace, reference, bound)
    lock = os.environ.get('ENGINETAILOR_ACCELERATOR_LOCK') or None
    manifest = {'schema': 2, 'executor': 'hmz', 'flow': flow, 'workspace': str(workspace),
                'python': str(Path(python).absolute()), 'hours': hours,
                'plan': {'flow': reference, 'max_cost': max_cost, 'accelerator_lock': lock,
                         'agents': {role: {'spec': value['spec'], 'member': value['member']}
                                    for role, value in bound.items()}},
                'upstream_commit': PIN, 'environment': env, 'inputs': hashes, 'protected': protected,
                'executor_sources': executor_sources(),
                'deadline': None, 'started_at': None}
    if profile:
        manifest['agents'] = {role: value['metadata'] for role, value in bound.items()}
    if clock is not None:
        manifest['campaign_clock'] = clock
    if dispatch_deadline is not None:
        manifest['dispatch_deadline'] = dispatch_deadline
    with locked(workspace, control_directory) as directory:
        path = directory / 'manifest.json'
        if path.exists():
            raise ValueError('package already prepared; do not overwrite its budget or identity')
        write_receipt(path, manifest)
    return manifest


def verify_inputs(workspace: Path, manifest: dict) -> None:
    for name, expected in manifest['inputs'].items():
        if digest(workspace / name) != expected:
            raise ValueError(f'protected package input changed: {name}')
    for name, expected in manifest['protected'].items():
        if not Path(name).is_file() or digest(Path(name)) != expected:
            raise ValueError(f'protected external input changed: {name}')


def verify_members(manifest: dict) -> None:
    """Pool members keep the backend, model, effort and subagents they were prepared with."""
    if not manifest.get('agents'):
        return
    profile = load_profile()
    keys = ('backend', 'model', 'effort', 'subagents')
    try:
        current = {role: profile.member(value['member']).metadata()
                   for role, value in manifest['plan']['agents'].items()} if profile else {}
    except ValueError:
        current = {}
    identity = lambda agents: {role: tuple(json.dumps(value.get(key)) for key in keys) for role, value in agents.items()}
    if identity(current) != identity(manifest['agents']):
        raise ValueError('profile agent identities changed after preparation')


def status(workspace: Path, *, control_directory: Path | None = None) -> dict:
    directory = package_directory(workspace, control_directory)
    path = directory / 'execution.json'
    receipt = json.loads(path.read_text()) if path.exists() else {'status': 'prepared'}
    launch_path = directory / 'launch.json'
    if launch_path.exists():
        launch = json.loads(launch_path.read_text())
        if launch['pid'] != receipt.get('pid') and launch['started_at'] >= receipt.get('started_at', 0):
            receipt = {**launch, 'status': 'starting'}
    pid = receipt.get('pid')
    alive = False
    if pid:
        proc = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
        alive = (proc.returncode == 0 and 'orchestrate.campaign.hmz_host' in proc.stdout
                 and str(directory / 'execution.json') in proc.stdout)
    receipt['process_alive'] = alive
    receipt['progress'] = summarize(read_records(workspace))
    observed = any(role.get('observed') for role in receipt.get('roles', {}).values())
    receipt['healthy'] = receipt['progress']['status'] != 'blocked' and alive and receipt['status'] == 'running' and observed and time.time() < receipt['deadline']
    if not alive and receipt['status'] in {'starting', 'running', 'stopping', 'awaiting_goal', 'awaiting_activity'}:
        receipt['status'] = 'interrupted'
    return receipt


def start(workspace: Path, *, resume: bool = False, control_directory: Path | None = None) -> dict:
    workspace = workspace.resolve()
    with locked(workspace, control_directory) as directory:
        manifest_path = directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema') != 2:
            raise ValueError('package was prepared by a retired executor schema; prepare a new package')
        if manifest['workspace'] != str(workspace):
            raise ValueError('package workspace changed')
        clock = _verify_campaign_clock(manifest)
        for name, expected in manifest.get('executor_sources', {}).items():
            if digest(Path(name)) != expected:
                raise ValueError('executor source changed after preparation')
        verify_inputs(workspace, manifest)
        if environment(manifest['python']) != manifest['environment']:
            raise ValueError('installed Humanize changed after preparation')
        verify_members(manifest)
        preflight = submission_preflight(workspace)
        write_receipt(directory / 'submission-preflight.json', preflight)
        previous = status(workspace, control_directory=control_directory)
        if previous.get('progress', {}).get('status') == 'blocked':
            raise ValueError('progress is blocked; record new measured evidence or a reviewed owner-decision before resuming')
        if previous['process_alive']:
            raise ValueError('package already has a live executor')
        epic = None
        if manifest['started_at'] is not None:
            if not resume:
                raise ValueError('existing execution requires explicit resume')
            epic = previous.get('epic')
            if not epic and not manifest.get('flow_switch_pending', False):
                raise ValueError('no exact resumable epic; inspect the failed startup')
        elif resume:
            raise ValueError('package has never started')
        else:
            manifest['started_at'] = _clock_time(clock['start_utc']).timestamp() if clock else time.time()
            manifest['deadline'] = (manifest['dispatch_deadline'] if 'dispatch_deadline' in manifest else
                                    _clock_time(clock['hard_end_utc']).timestamp() if clock else
                                    manifest['started_at'] + manifest['hours'] * 3600)
            write_receipt(manifest_path, manifest)
        if manifest['deadline'] <= time.time():
            raise ValueError('absolute package deadline expired')
        prompt = directory / 'prompt.txt'
        if control_directory is not None:
            prompt.write_text((workspace / '.worker-prompt.txt').read_text() + '\n' + round_prompt())
        elif not prompt.exists():
            prompt.write_text(round_prompt())
        receipt = directory / 'execution.json'
        attempt = time.time_ns()
        if receipt.exists():
            (directory / f'execution-{attempt}.json').write_bytes(receipt.read_bytes())
        plan = directory / 'plan.json'
        write_receipt(plan, manifest['plan'])
        protected = directory / 'protected-inputs.json'
        write_receipt(protected, {str(workspace / name): value for name, value in manifest['inputs'].items()}
                      | manifest['protected'] | {str(plan): digest(plan)})
        argv = [manifest['python'], '-m', 'orchestrate.campaign.hmz_host',
                '--workspace', str(workspace), '--task', str(prompt), '--plan', str(plan),
                '--deadline', str(manifest['deadline']), '--receipt', str(receipt),
                '--manifest', str(protected)]
        if epic:
            argv += ['--resume-epic', epic]
        with (directory / f'host-{attempt}.log').open('wb') as log:
            proc = subprocess.Popen(argv, cwd=Path(__file__).resolve().parents[2],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    start_new_session=True, env=host_environment())
        manifest.pop('flow_switch_pending', None)
        write_receipt(manifest_path, manifest)
        # Save the handle before releasing ownership; the child replaces this atomically.
        write_receipt(directory / 'launch.json', {'pid': proc.pid, 'started_at': time.time()})
    for _ in range(100):
        if proc.poll() is not None:
            return status(workspace, control_directory=control_directory)
        if receipt.exists():
            current = json.loads(receipt.read_text())
            if current.get('pid') == proc.pid:
                return status(workspace, control_directory=control_directory)
        time.sleep(.1)
    raise RuntimeError('SDK host did not produce a receipt within 10 seconds')


def stop(workspace: Path, *, control_directory: Path | None = None) -> dict:
    with locked(workspace, control_directory):
        current = status(workspace, control_directory=control_directory)
        if current['process_alive']:
            os.kill(current['pid'], signal.SIGTERM)
            for _ in range(100):
                current = status(workspace, control_directory=control_directory)
                if not current['process_alive']:
                    return current
                time.sleep(.1)
            raise RuntimeError('executor is still stopping; do not start another')
        return current


def switch_flow(workspace: Path, flow: str, agents: dict[str, str] | None = None) -> dict:
    """Owner-requested migration. Preserve absolute budget and all task data."""
    workspace = workspace.resolve()
    reference, package_flow = flow_reference(workspace, flow)
    bound = bind_agents(flow, agents, None, load_profile())
    stop(workspace)
    with locked(workspace) as directory:
        if status(workspace)['process_alive']:
            raise ValueError('executor is still alive')
        path = directory / 'manifest.json'
        manifest = json.loads(path.read_text())
        if 'dispatch_deadline' in manifest:
            raise ValueError('a dispatched task cannot change its declared executor')
        _verify_campaign_clock(manifest)
        if manifest['flow'] == flow:
            raise ValueError('flow is already selected')
        if manifest['deadline'] is None or manifest['deadline'] <= time.time():
            raise ValueError('migration requires an unexpired started task')
        verify_inputs(workspace, manifest)
        if environment(manifest['python']) != manifest['environment']:
            raise ValueError('Humanize environment changed')
        check_flow(manifest['python'], workspace, reference, bound)
        archive = directory / f'flow-switch-{time.time_ns()}'
        archive.mkdir()
        for name in ['manifest.json', 'execution.json', 'launch.json', 'prompt.txt']:
            item = directory / name
            if item.exists():
                (archive / name).write_bytes(item.read_bytes())
        previous_flow = manifest['flow']
        manifest['flow'] = flow
        manifest['flow_switch_pending'] = True
        manifest['executor_sources'] = executor_sources()
        manifest['plan'] = manifest['plan'] | {'flow': reference, 'agents': {
            role: {'spec': value['spec'], 'member': value['member']} for role, value in bound.items()}}
        if package_flow is not None:
            manifest['inputs'][package_flow] = digest(workspace / package_flow)
        manifest.pop('agents', None)
        if all('metadata' in value for value in bound.values()):
            manifest['agents'] = {role: value['metadata'] for role, value in bound.items()}
        prompt = directory / 'prompt.txt'
        prompt.write_text(round_prompt())
        manifest['prompt_sha256'] = digest(prompt)
        for name in ['execution.json', 'launch.json']:
            (directory / name).unlink(missing_ok=True)
        write_receipt(path, manifest)
        write_receipt(archive / 'migration.json', {'from': previous_flow, 'to': flow,
                      'started_at': manifest['started_at'], 'deadline': manifest['deadline'],
                      'changed_at': time.time(), 'source': 'owner-requested switch-flow'})
        return manifest


def parse_bindings(text: str | None) -> dict[str, str] | None:
    if not text:
        return None
    result = {}
    for item in text.split(','):
        role, separator, value = item.strip().partition('=')
        if not separator or not role or not value or role in result:
            raise ValueError('--agents takes role=member[,role=member]')
        result[role] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'start', 'resume', 'status', 'stop', 'switch-flow'])
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--python')
    parser.add_argument('--agent', help='single-role builtin flow without a profile: backend/model:effort')
    parser.add_argument('--flow', default='ralph_loop',
                        help='builtin flow name (' + ', '.join(sorted(BUILTIN_FLOWS)) +
                             ') or a workspace-relative package flow .py')
    parser.add_argument('--agents', help='role=member[,role=member] binding pool members to flow roles')
    parser.add_argument('--protect', type=Path, action='append', default=[],
                        help='absolute trusted file the run must not change (evaluator, stored baseline)')
    parser.add_argument('--max-cost', type=float, help='Humanize budget.cost cap for the whole run')
    parser.add_argument('--hours', type=float, default=12)
    parser.add_argument('--campaign-clock', type=Path,
                        help='prepare against a canonical absolute schema-1 campaign CLOCK.json; retain its original window')
    args = parser.parse_args()
    try:
        if args.campaign_clock is not None and args.action != 'prepare':
            raise ValueError('--campaign-clock is only accepted during prepare')
        if args.action == 'prepare':
            if not args.python:
                raise ValueError('prepare requires --python')
            result = prepare(args.workspace, python=args.python, agent=args.agent, hours=args.hours,
                             flow=args.flow, agents=parse_bindings(args.agents), protect=args.protect,
                             max_cost=args.max_cost, campaign_clock=args.campaign_clock)
        elif args.action == 'switch-flow':
            result = switch_flow(args.workspace, args.flow, parse_bindings(args.agents))
        elif args.action in {'start', 'resume'}:
            result = start(args.workspace, resume=args.action == 'resume')
        else:
            result = (status if args.action == 'status' else stop)(args.workspace.resolve())
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
