"""Governed Hiker and Humanize dispatch share the native lease and spawn path."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from orchestrate.campaign import dispatch, state
from orchestrate.campaign import iteration
from types import SimpleNamespace


@pytest.mark.parametrize('executor,minutes', [('hmz_ralph_loop', None), ('hmz_flame_chase', 10), ('hiker', 10)])
def test_dispatch_plan_pins_executor_deadline_and_existing_lease(tmp_path, monkeypatch, executor, minutes):
    task = tmp_path / 'TASK.md'
    task.write_text('fixed task\n')
    campaign = state.CampaignState('sample')
    campaign.set_direction('sample-direction', status='todo', reason='test dispatch')
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    cutoff = now + dt.timedelta(minutes=20)
    monkeypatch.setattr(campaign, 'wall_window', lambda: (now, now + dt.timedelta(hours=2)))
    monkeypatch.setattr(campaign, 'source_search_cutoff', lambda: cutoff.strftime('%Y-%m-%dT%H:%M:%SZ'))
    front = {'direction_id': 'sample-direction', 'floor_item': '0.2',
             '_worker_executor': executor, '_change_class': 'candidate'}
    if minutes:
        front['_worker_wall_minutes'] = minutes
    monkeypatch.setattr(dispatch, 'REPO', tmp_path)
    monkeypatch.setattr(dispatch.lifecycle, 'dispatch_ref', lambda *args, **kwargs: 'campaign/sample')
    monkeypatch.setattr(dispatch, 'compose_task', lambda *args: task)
    monkeypatch.setattr(dispatch, 'validate_task_contract', lambda *args, **kwargs: front)
    monkeypatch.setattr(dispatch, '_require_vendor_closure', lambda *args: None)
    monkeypatch.setattr(dispatch.gpu, 'broker_managed', lambda: False)
    leased = []
    monkeypatch.setattr(dispatch.gpu, 'lease', lambda *args, **kwargs: leased.append(3) or 3)
    monkeypatch.setenv('ENGINETAILOR_PYTHON', sys.executable)
    monkeypatch.setenv('ENGINETAILOR_ACCELERATOR_LOCK', str(tmp_path / 'device.lock'))
    plan = dispatch._prepare_dispatch_plan('sample', campaign, 'worker', task_src=task,
        gpu_prefer=None, worker='claude', model='model-a', effort='xhigh', dispatch_base='a' * 40)
    assert plan['cmd'] == ['bash', str(dispatch.SPAWN), 'worker', str(task), executor]
    assert leased == [3] and plan['gpus'] == [3]
    deadline = dispatch.task_budget.parse_utc(plan['env']['ENGINETAILOR_TASK_DEADLINE_UTC'])
    assert deadline <= cutoff
    if minutes:
        assert plan['task_record']['worker_budget']['deadline_utc'] == plan['env']['ENGINETAILOR_TASK_DEADLINE_UTC']
    else:
        assert deadline == cutoff
    assert plan['task_record']['worker_executor'] == executor
    assert plan['verify_env']['CUDA_VISIBLE_DEVICES'] == '3'
    assert plan['env']['ENGINETAILOR_GPU_LOCKS'] == dispatch.gpu.LOCK_TMPL.format(i=3)


@pytest.mark.parametrize('executor', ['spawn', 'hmz_ralph_loop', 'hmz_flame_chase', 'hiker'])
def test_queue_authors_share_no_lifetime_physical_lease(tmp_path, monkeypatch, executor):
    task = tmp_path / 'TASK.md'
    task.write_text('fixed task\n')
    campaign = state.CampaignState('sample')
    campaign.set_direction('sample-direction', status='todo', reason='test dispatch')
    from orchestrate import experiment_target
    target = SimpleNamespace(gpu_index=0, lock=str(tmp_path / 'actual-device.lock'))
    monkeypatch.setattr(experiment_target, 'queued_target', lambda *args, **kwargs: target)
    monkeypatch.setattr(dispatch, 'REPO', tmp_path)
    monkeypatch.setattr(dispatch.lifecycle, 'dispatch_ref', lambda *args, **kwargs: 'campaign/sample')
    monkeypatch.setattr(dispatch, 'compose_task', lambda *args: task)
    monkeypatch.setattr(dispatch, 'validate_task_contract', lambda *args, **kwargs: {
        'direction_id': 'sample-direction', 'floor_item': '0.2', '_worker_executor': executor,
        '_measurement_queue': {'fixed': True}, '_change_class': 'candidate'})
    monkeypatch.setattr(dispatch, 'compile_task_contract', lambda *args, **kwargs: {'fixed': True})
    monkeypatch.setattr(dispatch, '_require_vendor_closure', lambda *args: None)
    monkeypatch.setattr(dispatch.gpu, 'broker_managed', lambda: False)
    monkeypatch.setattr(dispatch.gpu, 'lease', lambda *args, **kwargs: pytest.fail('CPU author acquired a physical lease'))
    monkeypatch.setenv('ENGINETAILOR_PYTHON', sys.executable)
    plans = [dispatch._prepare_dispatch_plan('sample', campaign, slug, task_src=task,
        gpu_prefer=None, worker='codex', model='model-a', effort='xhigh', dispatch_base='a' * 40)
        for slug in ('author-one', 'author-two')]
    for plan in plans:
        assert plan['gpu'] is None and plan['gpus'] == []
        assert plan['env']['CUDA_VISIBLE_DEVICES'] == '-1'
        assert plan['env']['ENGINETAILOR_GPU_LOCKS'] == ''
        assert plan['verify_env']['CUDA_VISIBLE_DEVICES'] == '0'
        assert plan['queue_registration']['locks'] == [target.lock, dispatch.gpu.LOCK_TMPL.format(i=0)]


def test_manager_admits_queue_authors_while_device_is_busy(tmp_path):
    campaign = state.CampaignState('sample')
    campaign.set_direction('ready', status='todo', reason='independent CPU authoring')
    queued = iteration.manager_view(campaign, repo_root=tmp_path, gpus_free=0, queue_mediated=True)
    assert queued['dispatch']['allowed']
    assert queued['dispatch']['capacity']['gpus_free_approx'] == 0
    assert queued['dispatch']['capacity']['max_single_gpu_dispatches_now'] == 2
    direct = iteration.manager_view(campaign, repo_root=tmp_path, gpus_free=0)
    assert not direct['dispatch']['allowed']
    assert 'no free accelerator lease' in direct['dispatch']['blockers']


@pytest.mark.parametrize('executor', ['spawn', 'hmz_ralph_loop', 'hmz_flame_chase', 'hiker'])
@pytest.mark.parametrize('queued', [False, True])
def test_spawn_launches_declared_executor_with_expected_lock_ownership(tmp_path, executor, queued):
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path / 'controller'
    (repo / 'orchestrate/campaign').mkdir(parents=True)
    for name in ('orchestrate/spawn.sh', 'orchestrate/campaign/agent_profile.py', 'orchestrate/measurement_queue.py'):
        shutil.copyfile(source / name, repo / name)
    (repo / 'orchestrate/campaign/hiker_worker.py').write_text('''import sys
from pathlib import Path
workspace = Path(sys.argv[sys.argv.index('--workspace') + 1])
assert sys.flags.isolated and sys.argv[-1] == '--check'
assert (workspace / '.worker-prompt.txt').is_file()
assert not (workspace / 'runs/sample/hiker').exists()
(workspace.parent / 'checked').touch()
''')
    for name in ('AGENTS.md', 'candidate.py', 'tests/check.py'):
        path = repo / name
        path.parent.mkdir(exist_ok=True)
        path.write_text('fixture\n')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    git('init', '-q', '-b', 'main')
    git('config', 'user.email', 'unit@example.invalid')
    git('config', 'user.name', 'Unit test')
    git('add', '.')
    git('commit', '-qm', 'fixture')
    task = tmp_path / 'TASK.md'
    task.write_text('task fixture\n')
    binary = tmp_path / 'bin'
    binary.mkdir()
    python = binary / 'python3'
    python.write_text(f'#!{sys.executable}\n' + '''import json,os,sys
if sys.argv[1:3] == ['-m', 'orchestrate.task_contract']:
    path = sys.argv[sys.argv.index('--json-out') + 1]
    with open(path, 'w') as out:
        policy = {'worker_executor': os.environ['TEST_EXECUTOR']}
        if os.environ['TEST_QUEUE'] == '1':
            policy['measurement_queue'] = {'fixture': True}
        json.dump({'policy': policy}, out)
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
    tmux = binary / 'tmux'
    tmux.write_text(f'#!{sys.executable}\n' + '''import json,os,sys
from pathlib import Path
if sys.argv[1] == 'new-session':
    Path(os.environ['TEST_TMUX_ARGS']).write_text(json.dumps(sys.argv[1:]))
    workspace = Path(sys.argv[sys.argv.index('-c') + 1])
    host = 'hiker' if os.environ['TEST_EXECUTOR'] == 'hiker' else 'humanize'
    if host == 'hiker':
        assert (workspace.parent / 'checked').is_file()
    receipt = workspace / 'runs/sample' / host / ('turn-1.json' if host == 'hiker' else 'worker-host.json')
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{}')
elif sys.argv[1] == 'capture-pane':
    # spawn.sh only calls the Codex TUI ready once the pane shows "<model> <effort>"
    # for the defaults it would actually launch, so this pane has to track
    # orchestrate/spawn.sh. Both moved while this work sat on a stale base.
    print('SHELL_READY\\ngpt-6.1-sol xhigh')
''')
    sleeper = binary / 'sleep'
    sleeper.write_text('#!/bin/sh\nexit 0\n')
    for path in (python, tmux, sleeper):
        path.chmod(0o755)
    args_file = tmp_path / 'tmux-args.json'
    env = {key: value for key, value in os.environ.items() if not key.startswith('ENGINETAILOR_')}
    env.update(PATH=str(binary) + os.pathsep + os.environ['PATH'], TEST_EXECUTOR=executor, TEST_QUEUE='1' if queued else '0',
        TEST_TMUX_ARGS=str(args_file), ENGINETAILOR_REQUIRE_VENDOR_CLOSURE='0',
        ENGINETAILOR_SHELL_SETUP='true', ENGINETAILOR_TASK_DEADLINE_UTC='2026-10-18T12:00:00Z',
        ENGINETAILOR_GPU_LOCKS=str(tmp_path / 'device.lock'), ENGINETAILOR_PYTHON=sys.executable,
        ENGINETAILOR_HMZ_PYTHON='/prepared/sdk python',
        ENGINETAILOR_WORKER='codex' if executor in {'spawn', 'hiker'} else 'claude')
    if executor == 'hiker' and not queued:
        hiker_python = binary / 'hiker python'
        hiker_python.symlink_to(sys.executable)
        env['ENGINETAILOR_HIKER_PYTHON'] = str(hiker_python)
    if queued:
        authority = tmp_path / 'authority'
        authority.mkdir()
        contract = {'policy': {'worker_executor': executor, 'measurement_queue': {'fixture': True}}}
        raw_contract = json.dumps(contract).encode()
        (authority / 'TASK.md').write_bytes(task.read_bytes())
        (authority / 'task-contract.json').write_bytes(raw_contract)
        binding = {'contract': contract, 'slug': 'sample', 'base_commit': git('rev-parse', 'HEAD'),
            'worktree': str(tmp_path / 'enginetailor-sample'),
            'task_sha256': hashlib.sha256(task.read_bytes()).hexdigest(),
            'contract_sha256': hashlib.sha256(raw_contract).hexdigest()}
        path = authority / 'binding.json'
        path.write_text(json.dumps(binding))
        env.update(ENGINETAILOR_DEVICE_ACCESS='queue', ENGINETAILOR_MEASUREMENT_BINDING=str(path),
                   ENGINETAILOR_MEASUREMENT_BINDING_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   CUDA_VISIBLE_DEVICES='-1', ENGINETAILOR_GPU_LOCKS='')
    result = subprocess.run(['bash', str(repo / 'orchestrate/spawn.sh'), 'sample', str(task), executor],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    args = json.loads(args_file.read_text())
    assert args[args.index('-s') + 1] == 'enginetailor-sample'
    if queued:
        assert str(repo / 'orchestrate/lock_run.py') not in args
        assert '--lock' not in args
    else:
        assert str(repo / 'orchestrate/lock_run.py') in args
        assert args[args.index('--lock') + 1] == str(tmp_path / 'device.lock')
    if executor == 'hiker':
        command = shlex.split(args[-1].split('&& exec ', 1)[1])
        assert command == [
            env.get('ENGINETAILOR_HIKER_PYTHON', sys.executable), '-I', str(repo / 'orchestrate/campaign/hiker_worker.py'),
            '--workspace', str(tmp_path / 'enginetailor-sample'), '--slug', 'sample',
            '--deadline', '2026-10-18T12:00:00Z', '--backend', 'codex', '--model', 'gpt-6.1-sol', '--effort', 'xhigh',
        ]
    elif executor != 'spawn':
        command = args[-1]
        assert 'hmz_worker.py' in command and '--deadline 2026-10-18T12:00:00Z' in command
        assert '/prepared/sdk\\ python' in command
        # main's live default, not this branch's stale claude-opus-4-8: the model
        # name is set in orchestrate/spawn.sh and dispatch.py, and moved while
        # this work sat on a stale base.
        assert '--agent claude/claude-opus-5-5\\[1m\\]:xhigh' in command
    workspace = tmp_path / 'enginetailor-sample'
    assert (workspace / '.task-base').read_text().splitlines()[0] == git('rev-parse', 'HEAD')
    assert json.loads((workspace / '.task-contract.json').read_text())['policy']['worker_executor'] == executor
    assert (workspace / '.worker-prompt.txt').is_file()


@pytest.mark.parametrize('platform,hardware,expected', [
    ('metal', None, 'metal'), ('cuda', None, 'cuda'),
    (None, '1x Apple M4 GPU (applegpu_g16g), 16 GB unified memory', 'metal'),
    (None, '1x NVIDIA SM100 sm_100', 'cuda'),
    (None, None, None)])
def test_spawn_points_workers_at_their_backend_skills_and_kernelwiki(tmp_path, platform, hardware, expected):
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path / 'controller'
    (repo / 'orchestrate/campaign').mkdir(parents=True)
    for name in ('orchestrate/spawn.sh', 'orchestrate/campaign/agent_profile.py'):
        shutil.copyfile(source / name, repo / name)
    (repo / 'AGENTS.md').write_text('fixture\n')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    git('init', '-q', '-b', 'main')
    git('config', 'user.email', 'unit@example.invalid')
    git('config', 'user.name', 'Unit test')
    git('add', '.')
    git('commit', '-qm', 'fixture')
    task = tmp_path / 'TASK.md'
    task.write_text('task fixture\n')
    wiki = tmp_path / 'metal kernelwiki'
    wiki.mkdir()
    (wiki / 'mwiki').write_text('#!/bin/sh\n')
    (wiki / 'mwiki').chmod(0o755)
    binary = tmp_path / 'bin'
    binary.mkdir()
    python = binary / 'python3'
    python.write_text(f'#!{sys.executable}\n' + '''import json,os,sys
if sys.argv[1:3] == ['-m', 'orchestrate.task_contract']:
    path = sys.argv[sys.argv.index('--json-out') + 1]
    with open(path, 'w') as out:
        contract = {'policy': {'worker_executor': 'hmz_ralph_loop'},
                    'target': {'hardware': os.environ.get('TEST_HARDWARE') or None}}
        if os.environ.get('TEST_PLATFORM'):
            contract['execution_platform'] = os.environ['TEST_PLATFORM']
        json.dump(contract, out)
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
    tmux = binary / 'tmux'
    tmux.write_text(f'#!{sys.executable}\n' + '''import os,sys
from pathlib import Path
if sys.argv[1] == 'new-session':
    workspace = Path(sys.argv[sys.argv.index('-c') + 1])
    receipt = workspace / 'runs/sample/humanize/worker-host.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{}')
''')
    for path in (python, tmux):
        path.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith('ENGINETAILOR_')}
    env.update(PATH=str(binary) + os.pathsep + os.environ['PATH'], TEST_PLATFORM=platform or '', TEST_HARDWARE=hardware or '',
        ENGINETAILOR_REQUIRE_VENDOR_CLOSURE='0', ENGINETAILOR_SHELL_SETUP='true',
        ENGINETAILOR_TASK_DEADLINE_UTC='2026-10-18T12:00:00Z', ENGINETAILOR_PYTHON=sys.executable,
        ENGINETAILOR_WORKER='claude', ENGINETAILOR_METAL_KERNELWIKI=str(wiki))
    result = subprocess.run(['bash', str(repo / 'orchestrate/spawn.sh'), 'sample', str(task), 'hmz_ralph_loop'],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    prompt = (tmp_path / 'enginetailor-sample/.worker-prompt.txt').read_text()
    assert 'skills/enginetailor-profiling/SKILL.md' in prompt
    assert '(3) HYPOTHESIS' in prompt and 'TASK-DONE' in prompt
    metal = ('skills/metal-profile-report/SKILL.md', 'skills/enginetailor-measurement-design/SKILL.md',
             "metal\\ kernelwiki/mwiki query '<symptom>'")
    cuda = ('nsys-enginetailor', 'ncu-report-skill')
    if expected == 'metal':
        assert all(text in prompt for text in metal)
        assert not any(text in prompt for text in cuda)
    elif expected == 'cuda':
        assert not any(text in prompt for text in metal)
        assert all(text in prompt for text in cuda)
    else:
        assert not any(text in prompt for text in metal + cuda)
        assert 'AGENTS.md' in prompt


def test_every_task_addendum_names_skills_without_assuming_a_backend():
    addendum = (Path(__file__).resolve().parents[1] / 'orchestrate/campaign/templates/WORKER_ADDENDUM.md').read_text()
    section = addendum.split('### Skills and knowledge libraries', 1)[1].split('\n### ', 1)[0]
    for backend_only in ('metal-profile-report', 'apple-ane', 'mwiki', 'METAL_KERNELWIKI', 'nsys', 'ncu'):
        assert backend_only not in section, backend_only
    assert 'AGENTS.md' in section and 'RESULT.md' in section
