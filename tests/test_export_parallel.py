import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from typer.testing import CliRunner

from legion import cli, export, latency
from legion.worker import sync
from tests.test_export import trial_result, write
from tests.worker_fakes import MemoryStore


def test_fetch_overlaps_and_preserves_order(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    second_finished = threading.Event()

    class Bucket:
        prefix = '*'

        def __init__(self, url, token=None):
            pass

        def runs(self, pattern):
            return ['first', 'second']

        def fetch(self, name, cache, *, threads=None, keep=()):
            assert threads == 1
            barrier.wait()
            if name == 'first':
                assert second_finished.wait(10)
            else:
                second_finished.set()
            return export.Source(name)

    monkeypatch.setattr(export, 'Bucket', Bucket)
    assert [s.name for s in export.fetch('hf://buckets/ns/b/*', tmp_path, workers=2)] == [
        'first', 'second']


def test_export_concurrent_order_and_scrubbing(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    second_finished = threading.Event()
    original = export.export_run
    secret = 'secret-value-123456'

    def run(source, out, secrets, *, parallel_latency=True, **rates):
        barrier.wait()
        result = original(source, out, secrets, parallel_latency=parallel_latency, **rates)
        if source.name == 'first':
            assert second_finished.wait(10)
        else:
            second_finished.set()
        return result

    monkeypatch.setattr(export, 'export_run', run)
    sources = []
    for name in ('first', 'second'):
        bucket = tmp_path / name
        trial = bucket / 'agent/agent-001/harness/results' / f'{name}-agent-001-t1'
        trial_result(trial, trial.name)
        write(trial / 'verifier/test-stdout.txt', f'credential: {secret}')
        sources.append(export.Source(name, bucket=bucket,
                       spec={'types': {'lead': {'harbor': {'team': secret}}}}))
    out = tmp_path / 'out'
    rows = export.export(sources, out, export.Secrets([secret], shell=False), workers=2)
    assert [r['run'] for r in rows] == ['first', 'second']
    assert [json.loads(line)['run'] for line in (out / 'index.jsonl').read_text().splitlines()] == [
        'first', 'second']
    files = [path.read_bytes() for path in out.rglob('*') if path.is_file()]
    assert all(secret.encode() not in data for data in files)
    assert any(b'[redacted]' in data for data in files)
    assert len(list(out.rglob('prompts.md'))) == 2


@pytest.mark.parametrize('workers', [0, -1, True, 1.5, '2'])
def test_worker_validation(tmp_path, workers):
    with pytest.raises(ValueError, match='workers'):
        export.parallel_map(lambda x: x, [], workers)
    with pytest.raises(ValueError, match='workers'):
        export.fetch('hf://buckets/ns/b/*', tmp_path, workers=workers)
    with pytest.raises(ValueError, match='workers'):
        export.export([], tmp_path / 'out', export.Secrets(shell=False), workers=workers)
    assert not (tmp_path / 'out').exists()


def test_duplicate_names_and_cli_worker_validation(tmp_path):
    sources = [export.Source('same'), export.Source('same')]
    with pytest.raises(ValueError, match='two runs make the same job'):
        export.export(sources, tmp_path / 'out', export.Secrets(shell=False))
    assert not (tmp_path / 'out').exists()
    result = CliRunner().invoke(cli.app, ['export', 'missing', '--output_dir', str(tmp_path / 'out'),
                                          '--num_proc', '0'])
    assert result.exit_code != 0 and '0' in result.output


def test_error_cancels_pending_work(monkeypatch):
    ready = threading.Barrier(2, timeout=10)
    release = threading.Event()
    submitted = threading.Event()
    results = []

    class Pool(ThreadPoolExecutor):
        def submit(self, fn, item):
            future = super().submit(fn, item)
            results.append(future)
            if item == 9:
                submitted.set()
            return future

        def shutdown(self, wait=True, *, cancel_futures=False):
            assert cancel_futures
            def unblock():
                deadline = time.monotonic() + 10
                while not any(f.cancelled() for f in results) and time.monotonic() < deadline:
                    release.wait(0.001)
                release.set()
            helper = threading.Thread(target=unblock, daemon=True)
            helper.start()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            helper.join(10)

    def work(i):
        if i < 2:
            ready.wait()
            assert submitted.wait(10)
            if i == 1:
                raise ValueError('failure')
        assert release.wait(10)
        return i

    monkeypatch.setattr(export, 'ThreadPoolExecutor', Pool)
    with pytest.raises(ValueError, match='failure'):
        export.parallel_map(work, list(range(10)), workers=2)
    assert any(f.cancelled() for f in results)


def test_cli_scrubs_before_truncation_on_parallel_fetch_failure(tmp_path, monkeypatch):
    token = 'hf_' + 'a' * 34
    sweep = tmp_path / 'sweep'
    for name in ('first', 'second'):
        write(sweep / name / 'run.env', 'BUCKET_ID=ns/b\n')
    attempts = [{'run': name, 'attempt_id': name} for name in ('first', 'second')]
    write(sweep / 'rows.jsonl', json.dumps({'attempts': attempts}) + '\n')
    barrier = threading.Barrier(2, timeout=10)

    class Bucket:
        prefix = ''

        def __init__(self, url, token=None):
            pass

        def fetch(self, name, cache, *, threads=None, keep=()):
            barrier.wait()
            if name == 'second':
                raise ValueError('x' * 1975 + ' ' + token)
            return export.Source(name)

    monkeypatch.setattr(export, 'Bucket', Bucket)
    out = tmp_path / 'out'
    result = CliRunner().invoke(cli.app, ['export', str(sweep), '--output_dir', str(out),
                                          '--num_proc', '2'])
    assert result.exit_code != 0 and token not in result.output
    assert 'hf_' not in result.output and '[redacted]' in result.output
    assert not (out / 'index.jsonl').exists()


def test_cli_redacts_parallel_failure(tmp_path):
    token = 'hf_' + 'a' * 34
    sweep = tmp_path / 'sweep'
    good = sweep / 'good'
    bad = sweep / token
    good.mkdir(parents=True)
    bad.mkdir()
    (bad / 'events').symlink_to(tmp_path / 'outside', target_is_directory=True)
    attempts = [{'run': 'good', 'attempt_id': 'first'},
                {'run': token, 'attempt_id': 'second'}]
    write(sweep / 'rows.jsonl', json.dumps({'attempts': attempts}) + '\n')
    result = CliRunner().invoke(cli.app, ['export', str(sweep), '--output_dir', str(tmp_path / 'out'),
                                          '--num_proc', '2'])
    assert result.exit_code != 0 and token not in result.output
    assert '[redacted]' in result.output and 'symlink' in result.output
    assert not (tmp_path / 'out/index.jsonl').exists()


def test_job_name_cannot_leak_secrets(tmp_path):
    secret = 'secret-value-123456'
    with pytest.raises(ValueError, match='job name contains a secret'):
        export.export([export.Source('run', axes={'arm': secret})], tmp_path / 'out',
                      export.Secrets([secret], shell=False))
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('field', ['name', 'axis'])
def test_raw_job_inputs_cannot_leak_secret_before_duplicate_check(tmp_path, field):
    secret = 'secret/value with spaces'
    source = export.Source(secret if field == 'name' else 'run',
                           axes={'arm': secret} if field == 'axis' else {})
    with pytest.raises(ValueError, match='job name contains a secret') as exc:
        export.export([source, source], tmp_path / 'out', export.Secrets([secret], shell=False))
    assert secret not in str(exc.value) and not (tmp_path / 'out').exists()


def test_cli_fetches_multiple_local_runs_concurrently(tmp_path, monkeypatch):
    sweep = tmp_path / 'sweep'
    sweep.mkdir()
    attempts = []
    buckets = {}
    for name in ('first', 'second'):
        write(sweep / name / 'run.env', 'BUCKET_ID=ns/b\n')  # no --bucket: each run names it
        attempts.append({'run': name, 'attempt_id': name})
        bucket = tmp_path / 'buckets' / name
        trial = bucket / 'agent/agent-001/harness/results' / f'{name}-agent-001-t1'
        trial_result(trial, trial.name)
        write(trial / 'verifier/test-stdout.txt', f'bucket-{name}')
        buckets[name] = bucket
    write(sweep / 'rows.jsonl', json.dumps({'attempts': attempts}) + '\n')
    barrier = threading.Barrier(2, timeout=10)
    second_finished = threading.Event()
    seen = []
    clients = []

    class Bucket:
        prefix = ''

        def __init__(self, url, token=None):
            clients.append(url)

        def fetch(self, name, cache, *, threads=None, keep=()):
            assert threads == 1
            barrier.wait()
            if name == 'first':
                assert second_finished.wait(10)
            seen.append((name, cache))
            result = export.Source(name, bucket=buckets[name],
                                   spec={'types': {'lead': {'harbor': {'team': f'prompt-{name}'}}}})
            if name == 'second':
                second_finished.set()
            return result

    monkeypatch.setattr(export, 'Bucket', Bucket)
    out = tmp_path / 'out'
    result = CliRunner().invoke(cli.app, ['export', str(sweep), '--output_dir', str(out),
                                          '--num_proc', '2'])
    assert result.exit_code == 0, result.output
    assert clients == ['hf://buckets/ns/b']  # one client for the sweep's bucket
    assert [name for name, _ in seen] == ['second', 'first']
    assert len({cache for _, cache in seen}) == 2
    assert [json.loads(line)['run'] for line in (out / 'index.jsonl').read_text().splitlines()] == [
        'first', 'second']
    for name in ('first', 'second'):
        trial = out / name / f'{name}-agent-001-t1'
        assert f'prompt-{name}' in (trial / 'artifacts/legion/prompts.md').read_text()
        assert (trial / 'verifier/test-stdout.txt').read_text() == f'bucket-{name}'


def test_multi_run_failure_cleans_stages_and_leaves_no_index(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    original = export.build_job

    def build(source, run, job, name, secrets, *, parallel_latency=True, **rates):
        barrier.wait()
        if source.name == 'bad':
            write(job / 'partial', 'partial')
            raise ValueError('broken run')
        return original(source, run, job, name, secrets, parallel_latency=parallel_latency, **rates)

    monkeypatch.setattr(export, 'build_job', build)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='broken run'):
        export.export([export.Source('good'), export.Source('bad')], out,
                      export.Secrets(shell=False), workers=2)
    assert not (out / 'index.jsonl').exists()
    assert not list(out.glob('.*'))


def test_latency_summarize_all_serial_for_many_jobs(tmp_path, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError('unexpected process pool')
    monkeypatch.setattr(latency, 'ProcessPoolExecutor', no_pool)
    jobs = [(f'a{i}', 'pi', tmp_path, '*.jsonl') for i in range(latency.POOL_MIN)]
    summaries = list(latency.summarize_all(jobs, parallel=False))
    assert [s[0]['agent'] for s in summaries] == [f'a{i}' for i in range(latency.POOL_MIN)]


def test_run_error_scrubs_run_specific_secrets(tmp_path):
    secret = 'run-specific-secret-value'
    root = tmp_path / secret
    write(root / 'run.env', f'API_KEY={secret}\n')
    # The source path is reported by the symlink check, after reading its run secrets.
    (root / 'results').symlink_to(tmp_path / secret)
    with pytest.raises(ValueError) as exc:
        export.export_run(export.Source('run', run_dir=root), tmp_path, export.Secrets(shell=False))
    assert secret not in str(exc.value) and '[redacted]' in str(exc.value)


@pytest.mark.parametrize(('count', 'workers', 'expected'), [(1, 16, True), (2, 1, True),
                                                            (2, 2, False)])
def test_latency_pool_follows_run_concurrency(tmp_path, monkeypatch, count, workers, expected):
    original = export.export_run
    modes = []

    def run(source, out, secrets, *, parallel_latency=True, **rates):
        modes.append(parallel_latency)
        return original(source, out, secrets, parallel_latency=parallel_latency, **rates)

    monkeypatch.setattr(export, 'export_run', run)
    export.export([export.Source(f'run{i}') for i in range(count)], tmp_path / 'out',
                  export.Secrets(shell=False), workers=workers)
    assert modes == [expected] * count


def test_serial_download_batches_do_not_create_a_pool(tmp_path, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError('unexpected thread pool')

    monkeypatch.setattr(sync, 'ThreadPoolExecutor', no_pool)
    monkeypatch.setattr(sync, 'restore_batch', lambda: 1)
    store = MemoryStore()
    store.files.update({'a': b'a', 'b': b'b'})
    files = [(name, tmp_path / name) for name in ('a', 'b')]
    done, failed = sync.download_resilient(store, files, threads=1)
    assert done == files and not failed
    assert [(tmp_path / name).read_bytes() for name in ('a', 'b')] == [b'a', b'b']


@pytest.mark.parametrize('field', ['name', 'axis'])
def test_run_secret_raw_job_input_rejected(tmp_path, field):
    secret = 'private/value with spaces'
    root = tmp_path / 'run'
    write(root / 'run.env', f'API_KEY={secret}\n')
    source = export.Source(secret if field == 'name' else 'run', run_dir=root,
                           axes={'arm': secret} if field == 'axis' else {})
    with pytest.raises(ValueError, match='job name contains a secret'):
        export.export([source], tmp_path / 'out', export.Secrets(shell=False))
    assert not list((tmp_path / 'out').iterdir())


def test_duplicate_job_name_checks_run_secrets_before_error(tmp_path):
    secret = 'private-name-12345'
    roots = [tmp_path / 'a', tmp_path / 'b']
    write(roots[0] / 'run.env', f'API_KEY={secret}\n')
    roots[1].mkdir()
    sources = [export.Source(secret, run_dir=root) for root in roots]
    with pytest.raises(ValueError) as exc:
        export.export(sources, tmp_path / 'out', export.Secrets(shell=False))
    assert secret not in str(exc.value)
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('threads', [0, -1, True, 1.5, '2'])
def test_download_threads_validation(tmp_path, threads):
    with pytest.raises(ValueError, match='threads must be a positive integer'):
        sync.download_resilient(MemoryStore(), [], threads=threads)


def test_duplicate_check_does_not_read_secrets_through_run_root_symlink(tmp_path):
    name = 'private-run-name'
    outside = tmp_path / 'outside'
    write(outside / 'run.env', f'API_KEY={name}\n')
    link = tmp_path / 'linked'
    link.symlink_to(outside, target_is_directory=True)
    other = tmp_path / 'other'
    other.mkdir()
    with pytest.raises(ValueError, match='two runs make the same job'):
        export.export([export.Source(name, run_dir=link), export.Source(name, run_dir=other)],
                      tmp_path / 'out', export.Secrets(shell=False))
    assert not (tmp_path / 'out').exists()
