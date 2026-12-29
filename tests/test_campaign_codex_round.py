"""Exercise the Goal protocol over stdio with a disposable offline server."""
import json
import os
import sys

import pytest

from orchestrate.campaign.codex_round import run_goal


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.delenv('ENGINETAILOR_ACCELERATOR_LOCK', raising=False)
    server = tmp_path / 'codex'
    server.write_text(f'#!{sys.executable}\n' + r"""
import json, os, signal, sys, time
from pathlib import Path

mode = os.environ['CASE']
assert sys.argv[1:] == ['app-server', '--stdio']
def reply(**result):
    print(json.dumps(dict(id=req['id'], result=result)), flush=True)

for line in sys.stdin:
    req = json.loads(line)
    name = req['method']
    with Path('requests').open('a') as trace:
        print(name, file=trace)
    args = req.get('params', {})
    if name == 'initialize':
        if mode == 'hang':
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            Path('pid').write_text(str(os.getpid()))
            print('{"partial":', end='', flush=True)
            time.sleep(20)
        reply()
    elif name == 'thread/start':
        assert args['approvalPolicy'] == 'never' and args['sandbox'] == 'workspace-write'
        assert args['model'] == 'test' and args['config']['model_reasoning_effort'] == 'high'
        reply(thread={'id': 'worker'}, model='test', reasoningEffort='high',
              sandbox={'type': 'workspaceWrite'}, approvalPolicy='never')
    elif name == 'thread/inject_items':
        assert args['items'][0]['content'][0]['text'] == 'private prompt'
        reply()
    elif name == 'thread/goal/set':
        assert args['threadId'] == 'worker' and args['status'] == 'active'
        if mode == 'missing':
            print(json.dumps({'id': req['id'], 'error': {'message': 'private error'}}), flush=True)
            continue
        if mode == 'wrong':
            args['objective'] = 'other'
        reply(goal=args)
        if mode == 'cleared':
            print(json.dumps({'method': 'thread/goal/cleared', 'params': {'threadId': 'worker'}}), flush=True)
        if mode == 'blocked':
            update = {'threadId': 'worker', 'goal': dict(args, status='blocked')}
            print(json.dumps(dict(method='thread/goal/updated', params=update)), flush=True)
        for thread in ['unrelated', 'worker']:
            status = 'completed' if thread == 'worker' and mode != 'failed' else 'failed'
            params = dict(threadId=thread, turn=dict(id='one', status=status, items=['private output']))
            print(json.dumps(dict(method='turn/completed', params=params)), flush=True)
""")
    server.chmod(0o700)

    def run(case, timeout=5):
        return run_goal(workspace=tmp_path, model='test', effort='high',
                        env={'ENGINETAILOR_CODEX_BIN': str(server), 'CASE': case, 'PATH': os.environ['PATH']},
                        objective='private objective', prompt='private prompt',
                        timeout=timeout, log=tmp_path / 'receipt.json')
    return run


@pytest.mark.parametrize('case, expected', [('ok', 0), ('failed', 1), ('blocked', 1)])
def test_one_tracked_turn(launch, tmp_path, case, expected):
    assert launch(case) == expected
    assert (tmp_path / 'requests').read_text().splitlines() == [
        'initialize', 'initialized', 'thread/start', 'thread/inject_items', 'thread/goal/set']
    assert json.loads((tmp_path / 'receipt.json').read_text()) == {
        'thread_id': 'worker', 'goal_status': 'blocked' if case == 'blocked' else 'active', 'turn_id': 'one',
        'status': 'completed' if expected == 0 else 'failed'}


@pytest.mark.parametrize('case', ['missing', 'wrong', 'cleared'])
def test_unconfirmed_goal_cannot_finish(launch, tmp_path, case):
    with pytest.raises(RuntimeError, match='Codex') as failure:
        launch(case)
    assert 'private' not in str(failure.value)
    if case == 'cleared':
        assert 'turn_id' not in json.loads((tmp_path / 'receipt.json').read_text())
    else:
        assert not (tmp_path / 'receipt.json').exists()


def test_deadline_reaps_server_even_when_stuck_mid_message(launch, tmp_path):
    with pytest.raises(TimeoutError):
        launch('hang', timeout=1)
    with pytest.raises(ProcessLookupError):
        os.killpg(int((tmp_path / 'pid').read_text()), 0)
