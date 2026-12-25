"""Run a single tracked Codex Goal in the dispatched task worktree."""
from __future__ import annotations

import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from orchestrate.canonical import atomic_write_bytes, canonical_json_bytes
from orchestrate.measurement_job import _finish_group

from .worker_access import worker_write_paths


def _session(process, workspace, model, effort, objective, prompt, log):
    def send(message):
        process.stdin.write(json.dumps(message).encode() + b'\n')
        process.stdin.flush()

    def events():
        for line in process.stdout:
            event = json.loads(line)
            if 'id' in event and 'method' in event:
                raise RuntimeError('unattended Codex round cannot handle a server request')
            yield event
        raise RuntimeError('Codex server closed before the round finished')

    messages = events()

    def request(number, method, **params):
        send({'id': number, 'method': method, 'params': params})
        for event in messages:
            if event.get('id') == number:
                if 'error' in event:
                    raise RuntimeError(f'Codex rejected {method}')
                return event['result']

    request(1, 'initialize', clientInfo={'name': 'evoengine', 'version': '1'},
            capabilities={'experimentalApi': True})
    send({'method': 'initialized'})
    roots = worker_write_paths(workspace)
    config = {'model_reasoning_effort': effort, 'sandbox_workspace_write': {'writable_roots': roots}}
    thread = request(2, 'thread/start', model=model, cwd=str(workspace), sandbox='workspace-write',
                     approvalPolicy='never', allowProviderModelFallback=False, config=config)
    if (thread['model'] != model or thread.get('reasoningEffort') != effort
            or thread['sandbox']['type'] != 'workspaceWrite' or thread['approvalPolicy'] != 'never'):
        raise RuntimeError('Codex did not retain the requested round settings')
    thread_id = thread['thread']['id']
    # Activating a goal starts an idle thread. Stage the directive without a second turn/start.
    request(3, 'thread/inject_items', threadId=thread_id, items=[
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': prompt}]}])
    goal = request(4, 'thread/goal/set', threadId=thread_id, objective=objective, status='active').get('goal')
    if (not goal or goal['threadId'] != thread_id or goal['objective'] != objective
            or goal['status'] not in {'active', 'complete'}):
        raise RuntimeError('Codex failed to confirm the round goal')
    receipt = {'thread_id': thread_id, 'goal_status': goal['status']}
    atomic_write_bytes(log, canonical_json_bytes(receipt))
    for event in messages:
        params = event.get('params', {})
        if params.get('threadId') != thread_id:
            continue
        if event.get('method') == 'thread/goal/cleared':
            raise RuntimeError('Codex cleared the tracked round goal')
        if event.get('method') == 'thread/goal/updated':
            update = params['goal']
            if update['objective'] != objective or update['threadId'] != thread_id:
                raise RuntimeError('Codex replaced the tracked round goal')
            receipt['goal_status'] = update['status']
        if event.get('method') == 'turn/completed':
            turn = params['turn']
            ok = (turn['status'] == 'completed' and not turn.get('error')
                  and receipt['goal_status'] in {'active', 'complete'})
            receipt.update(turn_id=turn['id'], status='completed' if ok else 'failed')
            atomic_write_bytes(log, canonical_json_bytes(receipt))
            return 0 if ok else 1


def run_goal(*, workspace: Path, model: str, effort: str, env: dict[str, str],
             objective: str, prompt: str, timeout: float, log: Path) -> int:
    """Bound server startup, the Goal handshake and one turn by a single wall clock."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise TimeoutError('Codex round has no time left')
    end = time.monotonic() + timeout
    command = [env.get('ENGINETAILOR_CODEX_BIN') or 'codex', 'app-server', '--stdio']
    with ThreadPoolExecutor(max_workers=1) as io, subprocess.Popen(
        command, cwd=workspace, env=env, start_new_session=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            result = io.submit(_session, process, workspace, model, effort, objective, prompt, log)
            return result.result(timeout=end - time.monotonic())
        finally:
            _finish_group(process)
