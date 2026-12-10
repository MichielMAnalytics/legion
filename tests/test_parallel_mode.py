"""A parallel run keeps its candidate Trials and replays the controller after their join."""

import asyncio
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from threading import Event, Thread

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from legion import (
    cli,
    comparison,
    evidence,
    export,
    latency,
    ops,
    rundir,
    selector,
    selector_config,
    sweep,
)
from legion.client import Client
from legion.controller.api import create_app
from legion.controller.main import SELECTION_ATTEMPTS, _release_when_over
from legion.controller.reconcile import reconcile
from legion.controller.selection import SelectionError
from legion.harbor.spec import Spec, compile_spec
from legion.models import DEFAULT_PI_MAX_TOKENS, Inference
from legion.sweep import make_plan
from tests.conftest import TOKEN
from tests.test_export import trial_result, write
from tests.worker_fakes import MemoryStore, until

TASK = {'repo': 'ns/tasks', 'selector': 't'}
BASE = {'name': 'parallel', 'mode': 'parallel', 'task': TASK, 'model': 'fake-model',
        'agents': {'count': 2}, 'loop': {'prompt': 'Solve', 'while': {'until': '1m'}}}


@pytest.mark.parametrize('selector,keep', [
    (None, []), ({'enabled': True}, []), ({'enabled': True, 'artifact': ['/app/answer.txt']}, []),
    ({'enabled': True, 'artifact': ['/workspace/answer.txt', 'workspace/out.md',
                                    'steps/check/artifacts/workspace/proof.md', '/app/workspace/x']},
     ['artifacts/workspace/answer.txt', 'artifacts/workspace/out.md',
      'steps/check/artifacts/workspace/proof.md'])])
def test_parallel_schema(selector, keep):
    spec = Spec.model_validate({**BASE, 'selector': selector})
    compiled = compile_spec(spec, TASK)
    assert compiled.mode == 'parallel'
    assert compiled.types['agent'].replicas == 2
    assert not compiled.types['agent'].harbor.resources
    assert not compiled.types['agent'].harbor.roster
    assert compiled.selector == spec.selector
    # the selector's files in Harbor's /workspace copy, which workers otherwise leave out
    assert compiled.types['agent'].harbor.keep_artifacts == keep


@pytest.mark.parametrize('fields,error', [
    ({'agents': {'count': 1}}, 'parallel mode'),
    ({'loop': None}, 'parallel mode'),
    ({'mode': 'serial'}, 'serial mode requires one'),
    ({'team_file': 'team.md'}, 'no team_file'),
    ({'task': {**TASK, 'selector': ['a', 'b']}}, 'one task.selector'),
    ({'selector': {'enabled': True}, 'compute': 'slurm'}, 'requires bucket_id'),
    ({'selector': {'enabled': True}, 'harness': 'codex'}, 'Chat Completions'),
    ({'resources': {'message_board': {'channels': ['general']}}}, 'no shared resources'),
    ({'mode': None, 'selector': {'enabled': True}}, 'selector requires parallel or team'),
    ({'selector': {'enabled': True, 'artifact': ['../file']}}, 'inside the Trial'),
    ({'selector': {'enabled': True, 'inference': {'urls': ['http://localhost'], 'api_format': 'openai_responses'}}},
     'Chat Completions'),
    ({'stop_on_success': True, 'success_check': {'service': 'maze', 'command': 'check'},
      'selector': {'enabled': True}}, 'stop_on_success disabled'),
])
def test_parallel_schema_rejects_incompatible_fields(fields, error):
    with pytest.raises(ValueError, match=error):
        Spec.model_validate({**BASE, **fields})


@pytest.fixture
def selection_endpoint():
    requests, outcomes = [], []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            # The corrective call grows the prompt even though the endpoint reports a cache miss.
            default = _reply('unclear') if len(requests) == 1 else _reply('<choice>1</choice>', prompt=100, cached=0)
            status, payload = outcomes.pop(0) if outcomes else (200, default)
            body = json.dumps(payload)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/v1', requests, outcomes
        finally:
            server.shutdown()
            thread.join()


def _reply(choice, *, prompt=80, cached=30):
    return {'choices': [{'message': {'content': choice}}],
            'usage': {'prompt_tokens': prompt, 'completion_tokens': 10,
                      'prompt_tokens_details': {'cached_tokens': cached}}}


def _run_local(tiny, url, *, selector_block=None):
    selector_block = selector_block or f'''selector:
  enabled: true
  model: chooser
  inference:
    urls: [{url}]
'''
    spec = tiny.spec(replicas=2)
    path = tiny.root / spec
    with path.open('a') as f:
        f.write(f'''
mode: parallel
naming: consecutive-id
{selector_block}loop:
  prompt: Finish the task.
  every: turn_end
  while:
    until: 1m
    max_rounds: 1
''')
    tiny.legion('launch', spec, '--skip-preflight')
    (bundle,) = list((tiny.root / '.legion').glob('tiny-*'))
    tiny.wait(lambda: (bundle / 'run.json').is_file())
    return bundle


def test_controller_selects_after_local_trials_and_results_rerates(tiny, selection_endpoint):
    url, requests, _ = selection_endpoint
    bundle = _run_local(tiny, url)
    assert all('Other participants' not in tiny.said(agent)[0] for agent in ('agent-001', 'agent-002'))
    (record,) = latency.read_summaries(bundle / latency.RECORD)
    head, *calls = record
    assert head['agent'] == latency.SELECTOR
    assert len(head['after']) == 2
    assert head['selected']['agent'] in head['after']
    assert [(call['new'], call['out']) for call in calls] == [(80, 10), (20, 10)]
    assert [r['model'] for r in requests] == ['chooser', 'chooser']
    assert requests[0]['messages'][1]['content'].count('Candidate ') == 2
    rows = evidence.load_paths([bundle])
    assert len(rows) == 2
    assert all(r['mode'] == 'parallel' and r['planned_agents'] == 2 and r['latency_complete'] for r in rows)
    assert {r['agent_latency_s'] for r in rows} != {None}
    assert set(comparison.compare([], named={'local': bundle})['arms']) == {
        'local S1', 'local Pass@2', 'local Select@2'}


    out = tiny.root / 'parallel'
    tiny.legion('export', str(bundle), '--output_dir', str(out))
    (replay,) = list(out.glob('*/latency.jsonl'))
    streams = latency.read_summaries(replay)
    assert len(streams) == 3
    native = latency.derive(streams, prefill_rate=100, decode_rate=10)
    worker = latency.derive(streams[:-1], prefill_rate=100, decode_rate=10)
    assert native['latency_s'] == pytest.approx(worker['latency_s'] + 3)
    assert all(r['latency_complete'] for r in evidence.load_paths([out]))
    data = json.loads(tiny.legion('results', str(out), '--json', '--prefill-rate', '200',
                                  '--decode-rate', '20'))
    assert set(data['arms']) == {'S1', 'Pass@2', 'Select@2'}
    assert data['arms']['Select@2']['accuracy']['mean'] == 1
    assert data['arms']['Select@2']['latency_s']['mean'] == pytest.approx(native['latency_s'] / 2)
    assert data['arms']['Select@2']['tokens']['output_mean'] == (
        data['arms']['Pass@2']['tokens']['output_mean'] + 20)


def _bucket_run(root, mode, outputs, *, race=False, rewards=None, answers=True, task=None):
    for i, output in enumerate(outputs, 1):
        home = root / 'agent' / f'a{i}' / 'harness'
        trial = home / 'results' / f't{i}'
        trial_result(trial, trial.name, reward=rewards[i - 1] if rewards is not None else int(i == 1))
        result = trial / 'result.json'
        doc = json.loads(result.read_text())
        if task is not None:
            doc['task_name'] = task
        doc['agent_result'] = {'n_input_tokens': 100, 'n_output_tokens': output}
        result.write_text(json.dumps(doc))
        if answers and not race:
            write(trial / 'artifacts/app/answer.txt', str(i))
        write(home / 'sessions/s.jsonl', json.dumps({
            'type': 'message', 'timestamp': '2026-12-01T00:00:00Z', 'message': {
                'role': 'assistant', 'usage': {'input': 100, 'output': output}}}) + '\n')
    if mode == 'team':
        write(root / '_workers/w/resources/message_board/board.jsonl', '')
    return export.Source(root.name, bucket=root, spec={'mode': mode, 'stop_on_success': race,
                                                       'types': {'agent': {'replicas': len(outputs)}}})


REMOTE_URL = 'http://selector.example/v1'


@pytest.fixture
def remote_run(tmp_path, store, jobs, settings, clock):
    def setup(name='sweep-001-cell-r0', *, selector_key=None, missing=False, inherit=False):
        bucket = MemoryStore()
        app = create_app(store, TOKEN, buckets=lambda _: bucket, loop_interval=0, servers_interval=0)
        spec = compile_spec(Spec.model_validate({
            **BASE, 'name': name, 'compute': {'kind': 'slurm', 'partition': 'cpu'},
            'bucket_id': 'ns/results',
            'selector': {'enabled': True} if inherit else {'enabled': True, 'inference': {'urls': [REMOTE_URL], 'api_key_env': selector_key}},
            'inference': {'urls': [REMOTE_URL if inherit else 'http://workers.example/v1'],
                          'reasoning_effort': 'off', 'context_window': 262144},
            'workers': {'turn_timeout': '6m'},
            'loop': {'prompt': 'Solve', 'while': {'until': '1m', 'agent_output_tokens': 32768}},
        }), TASK)
        store.put_swarm(spec, clock().timestamp())
        reconcile(store, jobs, clock(), settings)
        agents = sorted(a['name'] for a in store.list_agents(name))
        assert len(agents) == 2
        root = tmp_path / name
        for i, agent in enumerate(agents, 1):
            if missing and i == 2:
                break
            home = root / 'agent' / agent / 'harness'
            for trial in ('t1', 't2'):
                t = home / 'results' / trial
                trial_result(t, t.name, reward=int(i == 1))
                write(t / 'artifacts/app/answer.txt', str(i))
                write(t / 'agent/trajectory.json', json.dumps({'steps': [
                    {'source': 'user', 'message': 'Problem'}, {'source': 'agent', 'message': f'Solution {i}'}]}))
        bucket.upload([(p, f'{name}/{p.relative_to(root)}') for p in root.rglob('*') if p.is_file()])
        return app, spec, agents, bucket, root
    return setup


def _release(app, store, name, *, finished=True, reason='sweep'):
    store.put_loop(name, 'agent', {'state': 'done'} if finished else {'state': 'final'})
    app.state.loops.pause(name, release=True, reason=reason)
    for worker in store.list_workers(name):
        store.update_worker(worker['id'], job_id=None, drained=1)


def test_remote_selection_waits_for_drain_rotates_and_reuses_bucket_record(remote_run, store, respx_mock):
    name = next(n for i in range(50) if (n := f'sweep-123-cell{i}-r0') and
                int.from_bytes(hashlib.sha256(n.encode()).digest()[:8], 'big') % 2)
    app, spec, agents, bucket, root = remote_run(name)
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    path = f'/swarms/{spec.swarm}/selection'
    headers = {'Authorization': f'Bearer {TOKEN}'}
    with TestClient(app, headers=headers) as client:
        assert client.post(path).status_code == 409
        _release(app, store, name, finished=False)
        assert client.post(path).status_code == 409
        store.put_loop(name, 'agent', {'state': 'done'})
        store.put_control(name, 'unsynced', {agents[0]: 'upload failed'})
        assert client.post(path).status_code == 409
        store.put_control(name, 'unsynced', {})
        assert not route.called

        response = client.post(path)
        assert response.status_code == 200, response.text
        assert response.json() == {'recorded': True, 'selected': {'agent': agents[1], 'trial': 't2'}}
        assert client.post(path).json() == response.json()

    # Simulate a restart with a checkpoint taken before the selection was recorded in SQLite.
    store.put_control(name, 'selection', None)
    restarted = create_app(store, TOKEN, buckets=lambda _: bucket, loop_interval=0, servers_interval=0)
    with TestClient(restarted, headers=headers) as client:
        assert client.post(path).json() == response.json()
    assert route.call_count == 1
    prompt = json.loads(route.calls[0].request.content)['messages'][1]['content']
    assert prompt.index('Solution 2') < prompt.index('Solution 1')
    remote = f'{name}/{latency.RECORD}'
    assert bucket.uploads.count([remote]) == 1
    (root / latency.RECORD).write_bytes(bucket.files[remote])
    out = root.parent / 'export'
    export.export([export.Source(name, bucket=root, spec=spec.model_dump())], out, export.Secrets(shell=False))
    arms = comparison.compare([out])['arms']
    assert arms['Select@2']['accuracy']['mean'] == 0
    assert arms['Pass@2']['accuracy']['mean'] == 1


def test_remote_selector_inherits_generation_budget_and_turn_timeout(remote_run, store, respx_mock):
    app, spec, _, _, _ = remote_run(inherit=True)
    route = respx_mock.post(REMOTE_URL + '/chat/completions').mock(side_effect=[
        httpx.Response(200, json=_reply('unclear')),
        httpx.Response(200, json=_reply('<choice>1</choice>', prompt=100, cached=0)),
    ])
    _release(app, store, spec.swarm)
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        response = client.post(f'/swarms/{spec.swarm}/selection')
    assert response.status_code == 200, response.text
    assert response.json()['selected']
    requests = [call.request for call in route.calls]
    first, retry = [json.loads(request.content) for request in requests]
    assert (first['max_tokens'], retry['max_tokens']) == (32768, 128)
    assert all(request.extensions['timeout']['read'] == 360 for request in requests)
    assert retry['messages'][-1]['content'] == (
        'Do not explain further. Finish with only <choice>k</choice> for an integer k from 1 to 2.')


def test_remote_selector_keeps_a_graded_candidate_without_text(remote_run, store, respx_mock):
    name = next(f'rotated-{i}' for i in range(30)
                if int.from_bytes(hashlib.sha256(f'rotated-{i}'.encode()).digest()[:8], 'big') % 2 == 1)
    app, spec, agents, bucket, _ = remote_run(name)
    prefix = f'{spec.swarm}/agent/{agents[0]}/harness/results/t2/'
    for path in bucket.list(prefix):
        if path.endswith(('trajectory.json', 'answer.txt')):
            del bucket.files[path]
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('<choice>1</choice>'))
    _release(app, store, spec.swarm)
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        response = client.post(f'/swarms/{spec.swarm}/selection')
    assert response.status_code == 200
    assert response.json() == {'recorded': True, 'selected': {'agent': agents[1], 'trial': 't2'}}
    messages = json.loads(route.calls[0].request.content)['messages']
    assert '[no output]' in messages[-1]['content']
    assert 'Solution 2' in messages[-1]['content']


@pytest.mark.parametrize('failure,code', [
    ('http', 502), ('auth', 502), ('missing', 409), ('missing-agent', 409),
    ('bad-verifier', 409), ('failed-step', 409),
])
def test_remote_selection_failure_keeps_record_retryable(remote_run, store, respx_mock, failure, code):
    app, spec, agents, bucket, _ = remote_run(
        selector_key='CUSTOM_SELECTOR_KEY' if failure == 'auth' else None, missing=failure == 'missing')
    _release(app, store, spec.swarm)
    record = f'{spec.swarm}/{latency.RECORD}'
    trial = f'{spec.swarm}/agent/{agents[1]}/harness/results/t2/result.json'
    if failure == 'missing-agent':
        store.delete_agent(agents[1])
    if failure in ('bad-verifier', 'failed-step'):
        doc = json.loads(bucket.files[trial])
        if failure == 'bad-verifier':
            doc['verifier_result'] = [None]
        else:
            doc['step_results'] = [{'exception_info': {'exception_type': 'AgentTimeoutError'}}]
        bucket.files[trial] = json.dumps(doc).encode()
    route = respx_mock.post(REMOTE_URL + '/chat/completions')
    if failure == 'http':
        route.side_effect = [httpx.Response(200, json=_reply('no choice')),
                             *[httpx.Response(503, headers={'Retry-After': '0'}) for _ in range(3)],
                             httpx.Response(200, json=_reply('1'))]
    path = f'/swarms/{spec.swarm}/selection'
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        failed = client.post(path)
        assert failed.status_code == code, failed.text
        assert store.get_control(spec.swarm, 'selection') is None and record not in bucket.files
        if failure == 'http':
            retry = client.post(path)
            assert retry.status_code == 200, retry.text
            assert len(bucket.files[record].splitlines()) == 2  # just the retry's successful call
        else:
            assert not route.called



def test_exports_compare_single_mode_runs(tmp_path):
    exports = []
    for mode, counts in [('parallel', [10, 20]), ('serial', [50]), ('team', [10, 30])]:
        source = _bucket_run(tmp_path / f'run-{mode}', mode, counts)
        out = tmp_path / mode
        rows = export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
        assert len(rows) == len(counts)
        assert all(r['latency_complete'] for r in rows)
        exports.append(out)
    compared = comparison.compare(exports, baseline='S1', prefill_rate=200, decode_rate=20)
    arms = compared['arms']
    assert set(arms) == {'S1', 'Vote@2', 'Pass@2', 'serial', 'Team@2'}
    assert arms['S1']['accuracy']['mean'] == .5
    assert arms['S1']['latency_s']['mean'] == 1.25
    assert arms['Vote@2']['accuracy']['mean'] == .5
    assert arms['Pass@2']['accuracy']['mean'] == 1
    assert arms['Pass@2']['latency_s']['mean'] == 1.5
    assert arms['serial']['latency_s']['mean'] == 3
    assert arms['Team@2']['latency_s']['mean'] == 2
    assert len(compared['per_task']) == 1
    assert all(pair['paired_tasks'] == 1 for pair in compared['pairwise'])
    assert set(comparison.compare([], named={'experiment': exports[0]})['arms']) == {
        'experiment S1', 'experiment Vote@2', 'experiment Pass@2'}
    result = CliRunner().invoke(cli.app, ['results', *map(str, exports), '--baseline', 'S1'])
    assert result.exit_code == 0, result.output
    assert all(arm in result.output for arm in arms)


def test_selector_free_race_exports_pass_without_answers(tmp_path):
    source = _bucket_run(tmp_path / 'race', 'parallel', [10, 20], race=True)
    # A race can still prove success when the losing Trial was stopped before its grade.
    lost = source.bucket / 'agent/a2/harness/results/t2'
    trial_result(lost, 't2', reward=None, error='CancelledError')
    out = tmp_path / 'out'
    rows = export.export([source], out, export.Secrets(shell=False),
                         prefill_rate=100, decode_rate=10)
    assert len(rows) == 2
    arms = comparison.compare([out])['arms']
    assert set(arms) == {'Pass@2'}
    assert arms['Pass@2']['accuracy']['mean'] == 1
    assert arms['Pass@2']['latency_s']['mean'] == 2


@pytest.mark.parametrize('depends_on_peer', [False, True])
def test_team_race_missing_peer_session_only_blocks_dependent_winner(tmp_path, depends_on_peer):
    source = _bucket_run(tmp_path / 'race', 'team', [10, 20], race=True)
    peer = source.bucket / 'agent/a2/harness/sessions/s.jsonl'
    peer.unlink()
    if depends_on_peer:
        board = source.bucket / '_workers/w/resources/message_board/board.jsonl'
        write(board, json.dumps({'message': {'id': 7, 'created_at': 1796083199, 'thread_id': 7,
                                             'sender': {'external_id': 'a2'}}}) + '\n')
        winner = source.bucket / 'agent/a1/harness/sessions/s.jsonl'
        prompt = {'type': 'message', 'timestamp': '2026-12-01T00:00:00Z',
                  'message': {'role': 'user', 'content': 'New for you since your last round: a2 in thread 7'}}
        winner.write_text(json.dumps(prompt) + '\n' + winner.read_text())
    out = tmp_path / 'out'
    export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    arm = comparison.compare([out])['arms']['Team@2']
    assert arm['accuracy']['mean'] == 1
    assert arm['latency_s']['mean'] == (None if depends_on_peer else 2)
    assert arm['tokens']['output_mean'] == 30
    rerated = comparison.compare([out], prefill_rate=200, decode_rate=20)['arms']['Team@2']
    assert rerated['latency_s']['mean'] == (None if depends_on_peer else 1)
    assert rerated['tokens']['output_mean'] == 30


@pytest.mark.parametrize('mode,arm', [('parallel', 'Pass@2'), ('team', 'Team@2')])
def test_losing_race_keeps_full_cohort_straggler(tmp_path, mode, arm):
    source = _bucket_run(tmp_path / 'race', mode, [10, 20], race=True, rewards=[0, 0])
    out = tmp_path / 'out'
    export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    assert comparison.compare([out])['per_task'][0]['arms'][arm] == {
        'accuracy': 0, 'latency_s': 3, 'output_tokens': 30, 'total_tokens': 230}


@pytest.mark.parametrize('experiment,filenames', [
    ('aops-math', ['parallel.yaml', 'serial.yaml', 'team.yaml']),
    ('s3-maze', ['parallel.yaml', 'serial.yaml', 'team.yaml']),
])
def test_single_mode_experiment_specs(experiment, filenames):
    root = Path(__file__).resolve().parents[1] / 'experiments' / experiment
    specs = [Spec.load(root / name, env={'SERVER_URL': 'http://model.example/v1'}) for name in filenames]
    assert [s.mode for s in specs] == ['parallel', 'serial', 'team']
    assert {s.model for s in specs} == {'Qwen/Qwen3.5-9B'}
    assert {s.task.revision for s in specs} == {specs[0].task.revision}
    for spec in specs:
        swarm = compile_spec(spec, spec.task.model_dump())
        assert swarm.inference.urls == ['http://model.example/v1']
        assert swarm.mode == spec.mode
        if spec.mode == 'parallel':
            _, inference, timeout = selector_config.for_run(swarm)
            # the workers' per-agent loop budget
            assert inference.max_tokens == (49152 if experiment == 'aops-math' else 32768)
            assert timeout == (360 if experiment == 'aops-math' else 1200)
    assert not specs[0].resources and specs[2].resources['message_board']
    assert specs[1].agents.count == 1
    assert specs[0].selector is not None and specs[0].selector.inference is None
    assert not specs[0].stop_on_success and specs[0].success_check is None
    assert specs[1].selector is None
    # AoPS teams select after their final round; s3-maze teams race to the first exit instead.
    assert (specs[2].selector == specs[0].selector) == (experiment == 'aops-math')


@pytest.mark.parametrize('experiment,count', [('aops-math', 200), ('s3-maze', 32)])
def test_single_mode_sweeps_share_the_same_tasks(monkeypatch, experiment, count):
    root = Path(__file__).resolve().parents[1] / 'experiments' / experiment
    for env in ('SERVER_URL', 'INFERENCE_API_KEY_ENV', 'N'):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv('SLURM_PARTITION', 'cpu')
    monkeypatch.setenv('BUCKET_ID', 'ns/results')
    tasks = set()
    for mode in ('parallel', 'serial', 'team'):
        plan = make_plan(root / f'sweep-{mode}.yaml', overrides={'inference': {'urls': ['http://model.example/v1']}})
        selected = {cell.spec.task.selector for cell in plan.cells}
        assert len(selected) == len(plan.cells) == count
        assert {cell.spec.model for cell in plan.cells} == {'Qwen/Qwen3.5-9B'}
        selects = mode == 'parallel' or mode == 'team' and experiment == 'aops-math'
        assert all((cell.spec.selector is not None) == selects for cell in plan.cells)
        assert all(cell.spec.inference.context_window == 262144 for cell in plan.cells)
        if experiment == 's3-maze':
            assert selected == {f'maze-t{i:02d}' for i in range(1, 33)}
            assert all(cell.spec.stop_on_success == (mode != 'parallel') for cell in plan.cells)
            assert all((cell.spec.success_check is not None) == (mode != 'parallel') for cell in plan.cells)
            assert all(cell.spec.loop.while_.max_rounds == 6 for cell in plan.cells)
            assert all(cell.spec.compute.cpus == (3 if mode == 'serial' else 6) for cell in plan.cells)
        assert not tasks or selected == tasks
        tasks = selected
        assert {cell.spec.mode for cell in plan.cells} == {mode}


@pytest.mark.parametrize('case', ['no-choice', 'no-usage', 'http-error'])
def test_local_selector_degradation_preserves_workers(tiny, selection_endpoint, case):
    url, requests, outcomes = selection_endpoint
    if case == 'no-choice':
        outcomes[:] = [(200, _reply('unclear')), (200, _reply('unclear', prompt=100, cached=0))]
    elif case == 'no-usage':
        outcomes.append((200, {'choices': [{'message': {'content': '1'}}]}))
    else:
        outcomes.append((401, {'error': 'invalid authorization'}))
    bundle = _run_local(tiny, url)
    raw = json.loads((bundle / 'run.json').read_text())
    assert raw['stop_reason'] == 'idle'
    assert bool((bundle / latency.RECORD).exists()) == (case != 'http-error')
    assert len(requests) == (2 if case == 'no-choice' else 1)
    complete = case == 'no-choice'
    assert all(r['latency_complete'] == complete for r in evidence.load_paths([bundle]))
    out = tiny.root / 'export'
    tiny.legion('export', str(bundle), '--output_dir', str(out))
    rows = evidence.load_paths([out])
    assert all(r['selector_configured'] and r['worker_latency_complete'] for r in rows)
    assert all(r['latency_complete'] == complete and (r['new_prefill'] is not None) == complete for r in rows)
    rerated = comparison.compare([out], prefill_rate=100, decode_rate=10)
    arms = rerated['arms']
    assert arms['S1']['accuracy']['mean'] == arms['Pass@2']['accuracy']['mean'] == 1
    assert arms['Pass@2']['latency_s']['mean'] is not None
    select, passed = arms['Select@2'], arms['Pass@2']
    assert select['accuracy']['mean'] == (1 if case == 'no-usage' else None)
    if complete:
        assert select['accuracy']['tasks'] == 0
        assert select['latency_s']['mean'] == pytest.approx(passed['latency_s']['mean'] + 3)
        assert select['tokens']['output_mean'] == passed['tokens']['output_mean'] + 20
        assert select['tokens']['total_mean'] == passed['tokens']['total_mean'] + 200
    else:
        assert select['latency_s']['mean'] is None
        assert select['tokens']['output_mean'] is None
        assert select['tokens']['total_mean'] is None
    if case == 'no-usage':
        record = latency.read_selector(bundle / latency.RECORD)
        assert len(record) == 1 and record[0]['skipped'] == 1
        (meta,) = out.glob('*/latency.json')
        assert json.loads(meta.read_text())['skipped'][latency.SELECTOR] == 1


@pytest.mark.parametrize('record', ['missing', 'empty', 'invalid-json', 'multiple', 'no-calls'])
def test_bad_or_missing_selector_stream_retains_worker_evidence(tmp_path, record):
    source = _bucket_run(tmp_path / 'parallel', 'parallel', [10, 20])
    source.spec['selector'] = {'enabled': True}
    path = source.bucket / latency.RECORD
    header = {'format': latency.FORMAT, 'agent': latency.SELECTOR, 'after': ['a1', 'a2'],
              'sources': 0, 'skipped': 0, 'selected': None}
    if record != 'missing':
        path.write_text({'empty': '', 'invalid-json': '{\n',
                         'multiple': latency.dumps([header, header]),
                         'no-calls': latency.dumps([header])}[record])
    out = tmp_path / 'out'
    rows = export.export([source], out, export.Secrets(shell=False), prefill_rate=100, decode_rate=10)
    assert all(r['selector_configured'] and not r['selector_called'] and not r['latency_complete']
               and r['worker_latency_complete'] and r['new_prefill'] is None for r in rows)
    compared = comparison.compare([out], prefill_rate=200, decode_rate=20)
    assert compared['arms']['Pass@2']['latency_s']['mean'] == 1.5
    select = compared['per_task'][0]['arms']['Select@2']
    assert all(v is None for v in select.values())


def test_votes_include_answer_free_losses_and_handle_conflicting_grades(tmp_path):
    good = _bucket_run(tmp_path / 'good', 'parallel', [10, 20], task='good')
    loss = _bucket_run(tmp_path / 'loss', 'parallel', [10, 20], task='loss', rewards=[0, 0], answers=False)
    conflict = _bucket_run(tmp_path / 'conflict', 'parallel', [10, 20], task='conflict')
    write(conflict.bucket / 'agent/a2/harness/results/t2/artifacts/app/answer.txt', '1.0')
    out = tmp_path / 'all'
    export.export([good, loss, conflict], out, export.Secrets(shell=False))
    data = comparison.compare([out])
    votes = {row['task']: row['arms']['Vote@2']['accuracy'] for row in data['per_task']}
    assert next(row for row in data['per_task'] if row['task'] == 'conflict')['arms']['Vote@2'] == {
        'accuracy': None, 'latency_s': pytest.approx(0.407), 'output_tokens': 30, 'total_tokens': 230}
    assert votes == {'good': .5, 'loss': 0, 'conflict': None}
    assert data['arms']['Vote@2']['accuracy']['mean'] == .25
    alone = tmp_path / 'no-answer-arm'
    export.export([loss], alone, export.Secrets(shell=False))
    assert set(comparison.compare([alone])['arms']) == {'S1', 'Pass@2'}


@pytest.mark.parametrize('mode,race,rewards,planned,expected', [
    ('parallel', True, [0, 0], 2, 0),
    ('parallel', True, [0], 2, None),
    ('parallel', True, [1], 2, 1),
    ('parallel', False, [1], 2, None),
    ('team', True, [1], 2, 1),
    ('team', True, [0, 1], 2, 1),
    ('team', False, [1], 2, None),
])
def test_race_outcomes_and_bucket_only_partial_cohorts(tmp_path, mode, race, rewards, planned, expected):
    source = _bucket_run(tmp_path / mode, mode, [10] * len(rewards), race=race, rewards=rewards)
    source.spec['types']['agent']['replicas'] = planned
    out = tmp_path / 'out'
    rows = export.export([source], out, export.Secrets(shell=False))
    arm = 'Pass@2' if mode == 'parallel' else 'Team@2'
    metric = comparison.compare([out])['arms'][arm]
    assert metric['accuracy']['mean'] == expected
    if len(rewards) < planned:
        assert all(not r['latency_complete'] and not r['worker_latency_complete'] for r in rows)
        if expected == 1:
            assert metric['latency_s']['mean'] == pytest.approx(100 / latency.PREFILL_RATE + 10 / latency.DECODE_RATE, abs=.001)
            assert metric['tokens']['output_mean'] == 10
            rerated = comparison.compare([out], prefill_rate=100, decode_rate=10)
            assert rerated['arms'][arm]['latency_s']['mean'] == 2
        else:
            assert all(r['tokens'] is None for r in rows)
            assert metric['latency_s']['mean'] is None and metric['tokens']['output_mean'] is None


def test_named_team_and_derived_serial_arms(tmp_path):
    sources = []
    for name, mode, outputs in [('team', 'team', [10, 20]), ('first', 'serial', [10]), ('second', 'serial', [10])]:
        root = tmp_path / name
        source = _bucket_run(root, mode, outputs)
        out = tmp_path / f'{name}-export'
        export.export([source], out, export.Secrets(shell=False))
        sources.append(out)
    team, first, second = sources
    assert set(comparison.compare([], named={'mine': team}, baseline='mine')['arms']) == {'mine'}
    assert set(comparison.compare([first], vote=[1])['arms']) == {'serial', 'serial Vote@1'}
    assert set(comparison.compare([], named={'a': first, 'b': second}, vote=[1])['arms']) == {
        'a', 'a Vote@1', 'b', 'b Vote@1'}


def test_selector_inherits_worker_settings_and_reads_hf_login_token(tmp_path, monkeypatch, respx_mock):
    worker = {'urls': ['http://worker.example/v1'], 'context_window': 16000}
    spec = compile_spec(Spec.model_validate({**BASE, 'selector': {'enabled': True}, 'inference': worker}), TASK)
    spec.types['agent'].resolved_model.context_window = 32000
    model, block, timeout = selector_config.for_run(spec)
    assert model == BASE['model'] and block.urls == worker['urls'] and block.context_window == 32000
    assert block.max_tokens == 16000 and timeout == 1800
    spec.selector.model = 'other'
    _, block, _ = selector_config.for_run(spec)
    assert block.context_window == 16000 and block.max_tokens == 8000
    assert ('CUSTOM_SELECTOR_KEY', 'selector.inference.api_key_env') in rundir.secret_names({
        'selector': {'enabled': True, 'inference': {'api_key_env': 'CUSTOM_SELECTOR_KEY'}}})
    with pytest.raises(ValueError, match='selector.inference.urls'):
        compile_spec(Spec.model_validate({**BASE, 'compute': 'slurm', 'bucket_id': 'ns/results',
                                         'inference': worker,
                                         'selector': {'enabled': True, 'inference': {'urls': ['http://127.0.0.1/v1']}}}), TASK)

    inference = Inference()
    monkeypatch.setattr(selector, 'get_token', lambda: 'saved-login-token')
    route = respx_mock.post(inference.endpoints[0] + '/chat/completions').respond(200, json=_reply('1'))
    write(tmp_path / 'trial/verifier/grade.json', json.dumps({'submission': '   '}))
    write(tmp_path / 'trial/artifacts/app/answer.txt', '42')
    candidate = selector.extract(tmp_path / 'trial', None, [])
    assert candidate == ('42', None)
    usage = []
    assert selector.choose([candidate, ('43', None)], model='m', inference=inference, env={}, usage=usage) == 0
    assert route.calls[0].request.headers['authorization'] == 'Bearer saved-login-token'
    assert latency.selector_call_latency(usage, 100, 10) == 1.8


def test_selector_inherits_the_workers_resolved_sampling():
    """With the workers' block the selector samples as they do (the spec's sampling and the Hub's
    defaults the controller pinned); its own block's sampling is its own."""
    spec = compile_spec(Spec.model_validate({**BASE, 'selector': {'enabled': True}, 'inference': {
        'urls': [REMOTE_URL], 'top_p': 0.8}}), TASK)
    resolved = spec.types['agent'].resolved_model
    resolved.temperature, resolved.top_k = 0.6, 20  # as the controller's apply pins them
    _, block, _ = selector_config.for_run(spec)
    assert block.sampling_params() == {'temperature': 0.6, 'top_p': 0.8, 'top_k': 20}
    assert selector_config.from_types(spec.model_dump(mode='json'))[1] == block.model_copy(
        update={'max_tokens': None})  # a recorded run's, as a later selection reads it
    spec.selector.inference = Inference(urls=[REMOTE_URL], temperature=1.0)
    _, block, _ = selector_config.for_run(spec)
    assert block.sampling_params() == {'temperature': 1.0}


@pytest.mark.parametrize('worker_cap,selector_block,expected,sent', [
    (None, {'enabled': True}, 2048, 2048),
    (8192, {'enabled': True}, 8192, 8192),
    # Its own inference without max_tokens: a worker's single-turn default, at most half its window.
    (8192, {'enabled': True, 'inference': {'urls': [REMOTE_URL]}}, None, DEFAULT_PI_MAX_TOKENS),
    (8192, {'enabled': True, 'inference': {'urls': [REMOTE_URL], 'context_window': 16384}}, None, 8192),
    (8192, {'enabled': True, 'inference': {'urls': [REMOTE_URL], 'max_tokens': 512}}, 512, 512),
])
def test_selector_budget_prefers_explicit_caps(worker_cap, selector_block, expected, sent):
    spec = compile_spec(Spec.model_validate({
        **BASE, 'selector': selector_block, 'workers': {'turn_timeout': '30s'},
        'loop': {'prompt': 'Solve', 'while': {'until': '1m', 'agent_output_tokens': 2048}},
        'inference': {'urls': [REMOTE_URL], 'max_tokens': worker_cap},
    }), TASK)
    _, inference, timeout = selector_config.for_run(spec)
    assert inference.max_tokens == expected
    assert selector._max_output(inference) == sent  # what the first call asks for
    assert timeout == 120


@pytest.fixture
def drain_api(tmp_path, monkeypatch, respx_mock):
    run = tmp_path / 'parallel'
    origin = 'http://controller.example'
    write(run / 'hosts/controller.host', origin)
    spec = compile_spec(Spec.model_validate({
        **BASE, 'compute': 'slurm', 'bucket_id': 'ns/results', 'selector': {'enabled': True},
        'inference': {'urls': ['http://workers.example/v1']},
        'workers': {'turn_timeout': '20m'},
    }), TASK)
    api = Client({'LEGION_URL': origin, 'LEGION_TOKEN': TOKEN, 'LEGION_RUN_DIR': str(run)})
    swarm = origin + f'/swarms/{run.name}'
    status = {'released': {'unsynced': {}}, 'types': {'agent': {'loop': {'state': 'done'}}}}
    respx_mock.get(swarm).mock(side_effect=lambda _: httpx.Response(200, json={
        'spec': spec.model_dump(mode='json'), 'status': status}))
    respx_mock.post(swarm + '/pause').respond(200, json={})
    respx_mock.get(origin + '/healthz').respond(200, json={'ok': True, 'process': 1})
    respx_mock.get(origin + '/workers').respond(200, json=[])
    respx_mock.get(origin + '/swarms').respond(200, json=[{'swarm': run.name, 'released': True}])
    respx_mock.post(origin + '/checkpoint').respond(200, json={'files': 1})
    route = respx_mock.post(swarm + '/selection').respond(409, json={'detail': 'no finished, graded Trial'})
    ended = []
    ctrl_job = f'legion-ctl-{run.name}'
    monkeypatch.setattr(ops, '_state', lambda name: 'RUNNING' if name == ctrl_job else '')
    monkeypatch.setattr(ops, '_scancel', lambda name: ended.append(name))
    return run, api, status, route, ended


def test_stop_reports_failed_selection_and_still_ends_controller(drain_api):
    run, api, _, selector_call, ended = drain_api
    result = ops.stop(api, run.name, release=True)
    assert selector_call.call_count == 1
    assert selector_call.calls[0].request.extensions['timeout']['read'] > 2 * 1200
    assert result['selection'] == {'error': 'no finished, graded Trial'}
    assert result['down']['checkpoint'] == 1
    assert ended == [f'legion-ctl-{run.name}']


@pytest.mark.parametrize('stuck', [False, True])
def test_sweep_drains_and_retries_failed_selection_without_pausing(drain_api, monkeypatch, stuck):
    run, api, status, selector_call, ended = drain_api
    if stuck:
        status['types']['agent']['loop']['state'] = 'final'
    monkeypatch.setattr(sweep, '_client', lambda _: api)
    monkeypatch.setattr(sweep, '_jobs_active', lambda _: True)
    attempt = sweep.Attempt(phase='draining', stuck_ended=stuck)
    sweep._drain(run, attempt, Event(), select=True)
    assert attempt.drained
    assert ended == [f'legion-ctl-{run.name}']
    assert selector_call.call_count == (0 if stuck else 1)
    if not stuck:
        assert selector_call.calls[0].request.extensions['timeout']['read'] > 2 * 1200
    assert attempt.failure == (None if stuck else 'selector_failed')


async def test_automatic_selection_caps_retries_and_recovers_from_store_error(
        remote_run, store, jobs, monkeypatch, caplog):
    app, _, _, _, _ = remote_run('permanent')
    retry_app, _, _, _, _ = remote_run('retryable')
    _release(app, store, 'permanent', reason='idle')
    _release(retry_app, store, 'retryable', reason='idle')
    checks = 0
    list_swarms = store.list_swarms

    def flaky_list():
        nonlocal checks
        checks += 1
        if checks == 2:  # The selection scan, after the first release check.
            raise OSError('temporary SQLite failure')
        return list_swarms()

    monkeypatch.setattr(store, 'list_swarms', flaky_list)
    calls = {'permanent': [], 'retryable': []}

    def select(spec):
        notes = calls[spec.swarm]
        notes.append(time.monotonic())
        code = 409 if spec.swarm == 'permanent' else 502
        raise SelectionError('fake selection failure', code)

    ticker = asyncio.create_task(_release_when_over(store, app.state.loops, jobs, select, .02))
    try:
        await until(lambda: len(calls['retryable']) == SELECTION_ATTEMPTS, timeout=5)
        await asyncio.sleep(.1)
        assert 'selection scheduling failed' in caplog.text
        assert len(calls['permanent']) == 1
        times = calls['retryable']
        assert len(times) == SELECTION_ATTEMPTS
        assert all(b - a >= .02 * 2 ** n for n, (a, b) in enumerate(pairwise(times)))

        # One new release is eligible again, whether a swarm was resumed or removed.
        app.state.loops.resume('permanent', release=True)
        _release(app, store, 'permanent', reason='idle')
        await until(lambda: len(calls['permanent']) == 2, timeout=5)
        old_release = store.swarm_flags('retryable')['released']
        store.delete_swarm('retryable')
        old_checks = checks
        await until(lambda: checks >= old_checks + 4, timeout=5)
        new_app, _, _, _, _ = remote_run('retryable')
        _release(new_app, store, 'retryable', reason='idle')
        store.put_swarm_flags('retryable', {'released': old_release})
        await until(lambda: len(calls['retryable']) > SELECTION_ATTEMPTS, timeout=5)
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)


def test_remote_selection_falls_back_to_latest_trials_nested_pi_session(remote_run, store, respx_mock):
    app, spec, agents, bucket, _ = remote_run()
    trial = f'{spec.swarm}/agent/{agents[0]}/harness/results/t2'
    del bucket.files[f'{trial}/artifacts/app/answer.txt']
    del bucket.files[f'{trial}/agent/trajectory.json']
    bucket.files[f'{trial}/agent/pi/sessions/2026/session.jsonl'] = json.dumps({
        'message': {'role': 'assistant', 'content': 'Recovered from the kept Pi session.'},
    }).encode()
    _release(app, store, spec.swarm)
    route = respx_mock.post(REMOTE_URL + '/chat/completions').respond(200, json=_reply('1'))
    with TestClient(app, headers={'Authorization': f'Bearer {TOKEN}'}) as client:
        response = client.post(f'/swarms/{spec.swarm}/selection')
        assert response.status_code == 200, response.text
    assert 'Recovered from the kept Pi session.' in route.calls[0].request.content.decode()


def test_reexport_worker_replay_does_not_infer_selector(tiny):
    bundle = _run_local(tiny, 'http://unused.example/v1', selector_block='selector: null\n')
    first, second = tiny.root / 'first', tiny.root / 'second'
    tiny.legion('export', str(bundle), '--output_dir', str(first))
    (record,) = list(first.glob('*/latency.jsonl'))
    for filename in ('latency.json', 'latency.jsonl'):
        (bundle / filename).write_bytes(record.with_name(filename).read_bytes())
    tiny.legion('export', str(bundle), '--output_dir', str(second))
    rows = evidence.load_paths([second])
    assert all(r['latency_complete'] and not r['selector_configured'] for r in rows)
    assert set(comparison.compare([second])['arms']) == {'S1', 'Pass@2'}


def test_team_partial_cohort_cannot_publish_latency_from_a_stale_index():
    row = {'job': 'partial', 'task': 'maze-t01', 'agent': 'a1', 'trial': 't1', 'reward': 1,
           'mode': 'team', 'planned_agents': 4, 'stop_on_success': True, 'latency_complete': True,
           'latency_s': 10, 'tokens': {'output': 100, 'total_input': 200}}
    result = evidence.summarize([row])
    assert result['per_task'][0]['arms']['Team@4'] == {
        'accuracy': 1.0, 'latency_s': None, 'output_tokens': 100, 'total_tokens': 300}
