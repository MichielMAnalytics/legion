"""Opt-in, cached model selection over verified solo trajectories."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import httpx
from huggingface_hub import get_token

from legion import export, latency, stats
from legion.harbor.results import safe_error
from legion.models import DEFAULT_PI_MAX_TOKENS, Inference
from legion.selector_config import DEFAULT_SELECTOR_TIMEOUT, artifact_paths

MAX_TEXT = 64000
MAX_OBSERVATION = 4000
DRAWS = 4
# The selector samples as the workers do: the block's temperature, top_p and top_k (the workers'
# resolved ones when it inherits their block), else the server's generation config or the
# provider's default. Caches record it, so a cache made by an earlier legion, which sent
# temperature 0, is refused rather than mixed with these choices.
SAMPLING = 'server-default'
_OLD_CACHE = 'made with temperature 0 by an earlier legion; start a new cache'
_CONTEXT_LENGTH = re.compile(
    r'context_length_exceeded|max(?:imum)? context length|context window|max_model_len|'
    r'maximum model length|prompt is too long|reduce the length of the input prompt|'
    r'(?:longer than|exceeds?).*context length|inputs.*max_new_tokens', re.IGNORECASE,
)


class _ContextLengthError(ValueError):
    """The provider rejected the size of the request."""


def _text(value) -> str | None:
    if isinstance(value, list):
        value = '\n'.join(part['text'] for part in value if isinstance(part, dict)
                          and part.get('type') == 'text' and isinstance(part.get('text'), str))
    return value.strip() or None if isinstance(value, str) else None



def _cap(text: str, limit: int) -> str:
    """Keep both the start of the solution and its final answer when truncating."""
    if len(text) <= limit:
        return text
    marker = '\n[truncated]\n'
    if limit <= len(marker):
        return text[-limit:]
    remaining = limit - len(marker)
    head = remaining * 2 // 3
    return text[:head] + marker + text[-(remaining - head):]

def _tool_call(name: str, arguments) -> str:
    arguments = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return f'Tool call {name}: {_cap(arguments, MAX_OBSERVATION)}'


def _trajectory_step(step: dict):
    message = _text(step.get('message'))
    if message and step.get('source') == 'agent':
        yield message
    calls = step.get('tool_calls')
    names = {}
    for call in calls if isinstance(calls, list) else ():
        if isinstance(call, dict) and (name := _text(call.get('function_name'))):
            if isinstance(call_id := call.get('tool_call_id'), str):
                names[call_id] = name
            yield _tool_call(name, call.get('arguments', {}))
    observation = step.get('observation')
    results = observation.get('results') if isinstance(observation, dict) else None
    if isinstance(results, list):
        lines = []
        for result in results:
            if isinstance(result, dict) and (content := _text(result.get('content'))):
                call_id = result.get('source_call_id')
                name = names.get(call_id, call_id) if isinstance(call_id, str) else None
                label = f'Tool observation {name}' if name else 'Tool observation'
                lines.append(f'{label}: {_cap(content, MAX_OBSERVATION)}')
        if lines:
            yield _cap('\n'.join(lines), MAX_OBSERVATION)
    elif text := _text(observation):
        yield f'Tool observation: {_cap(text, MAX_OBSERVATION)}'


def _pi_step(message: dict):
    content = message.get('content')
    if message.get('role') == 'toolResult':
        if text := _text(content):
            label = f"Tool observation {message['toolName']}" if message.get('toolName') else 'Tool observation'
            yield f'{label}: {_cap(text, MAX_OBSERVATION)}'
    elif message.get('role') == 'assistant':
        if isinstance(content, list):
            prose = []
            for block in content:
                if isinstance(block, dict) and block.get('type') == 'toolCall' and (name := _text(block.get('name'))):
                    if text := _text(prose):
                        yield text
                    prose.clear()
                    yield _tool_call(name, block.get('arguments', {}))
                else:
                    prose.append(block)
            content = prose
        if text := _text(content):
            yield text


def _session_evidence(roots: tuple[Path | None, ...], problem: str | None,
                      need_candidate: bool) -> tuple[str | None, str | None]:
    candidate = None
    for root in roots:
        if root is None:
            continue
        for path in sorted(root.rglob('*.jsonl')):
            safe = export.safe_file(root, path.relative_to(root))
            if not safe:
                continue
            steps = []
            with safe.open(errors='replace') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    message = entry.get('message') if isinstance(entry, dict) else None
                    if not isinstance(message, dict):
                        continue
                    if not problem and message.get('role') == 'user':
                        problem = _text(message.get('content'))
                        if problem and not need_candidate:
                            return None, problem
                    if need_candidate:
                        steps.extend(_pi_step(message))
            if steps:
                candidate = '\n\n'.join(steps)
    return candidate, problem


def extract(trial: Path, answer: str | None, artifacts: list[str], *, sessions: Path | None = None) -> tuple[str | None, str | None]:
    """Read candidate evidence only from safe paths inside the trial or its safe sessions."""
    if trial.is_symlink() or (sessions is not None and sessions.is_symlink()):
        raise ValueError('selector evidence root cannot be a symlink')
    answer = _text(answer)
    candidate = None
    steps_root = export.safe_dir(trial, 'steps')
    steps = sorted((p for p in steps_root.iterdir() if export.safe_dir(steps_root, p.name)), reverse=True) if steps_root else []
    prefixes = [Path('.'), *(Path('steps') / p.name for p in steps)]
    for option in artifact_paths(artifacts):
        for prefix in prefixes:
            file = export.safe_file(trial, prefix / option)
            if file and (candidate := _text(file.read_text(errors='replace'))):
                break
        if candidate:
            break
    problem, trajectory_candidate = None, None
    # Root trajectory is followed by steps in order, so the last step wins.
    for prefix in [Path('.'), *(Path('steps') / p.name for p in reversed(steps))]:
        path = export.safe_file(trial, prefix / 'agent/trajectory.json')
        if not path:
            continue
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        entries = doc.get('steps') if isinstance(doc, dict) else None
        assistant_messages = []
        for step in entries if isinstance(entries, list) else []:
            if not isinstance(step, dict):
                continue
            text = _text(step.get('message'))
            if text and step.get('source') == 'user' and not problem:
                problem = text
            assistant_messages.extend(_trajectory_step(step))
        if assistant_messages:
            trajectory_candidate = '\n\n'.join(assistant_messages)
    session_candidate = None
    need_session = candidate is None and trajectory_candidate is None
    if need_session or not problem:
        roots = (sessions, export.safe_dir(trial, 'agent/pi/sessions'))
        session_candidate, problem = _session_evidence(roots, problem, need_session)
    if not answer:
        for prefix in prefixes:
            grade = export.load_json(export.safe_file(trial, prefix / 'verifier/grade.json'))
            if (isinstance(grade, dict) and grade.get('submission') is not None
                    and (answer := _text(str(grade['submission'])))):
                break
            path = export.safe_file(trial, prefix / 'artifacts/app/answer.txt')
            if path and (answer := _text(path.read_text(errors='replace'))):
                break
    if candidate is None:
        candidate = trajectory_candidate or session_candidate
        if candidate and answer:
            candidate += '\n\nFinal answer: ' + answer
        candidate = candidate or answer
    return candidate, problem


def config(model: str, url: str | None, api_key_env: str | None, artifacts: list[str] = ()) -> tuple[str, str, str]:
    if not isinstance(model, str) or not model.strip():
        raise ValueError('selector model must be non-empty')
    if url is not None and not url.strip():
        raise ValueError('selector URL must be non-empty')
    if any(not isinstance(path, str) or not path.strip() for path in artifacts):
        raise ValueError('selector artifact path must be non-empty')
    base = (url if url is not None else os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1').strip().rstrip('/')
    if base.endswith('/chat/completions'):
        base = base[:-len('/chat/completions')].rstrip('/')
    try:
        parsed = urlsplit(base)
        _ = parsed.port  # Access validates the port even when no request is made.
    except ValueError:
        raise ValueError('selector URL has an invalid host or port') from None
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError('selector URL must be an http(s) base URL without credentials, query or fragment')
    key = ''
    if api_key_env is not None:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', api_key_env):
            raise ValueError('selector API key name must be an environment variable name')
        raw = os.environ.get(api_key_env)
        if raw is None or not raw.strip() or '\r' in raw or '\n' in raw:
            raise ValueError(f'selector API key environment variable {api_key_env} is missing or invalid')
        key = raw.strip()
    return model.strip(), base, key


def _usage(value):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError('selector usage must contain finite non-negative token counts')
    return value


def _read_cache(cache: Path | None) -> dict:
    saved = {}
    metadata = None
    if cache and cache.exists():
        with cache.open() as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if isinstance(record, dict) and record.get('format') == 'legion-selector/1':
                        if record.get('sampling') != SAMPLING:
                            raise ValueError(_OLD_CACHE)
                        model = record.get('model')
                        if not isinstance(model, str) or not model.strip() or not isinstance(record.get('inference'), dict):
                            raise ValueError('invalid metadata')
                        current = (model, cache_inference(Inference.model_validate(record['inference']), model))
                        if metadata is not None and metadata != current:
                            raise ValueError('conflicting metadata')
                        metadata = current
                        continue
                    if not isinstance(record, dict) or not isinstance(record.get('key'), str):
                        raise ValueError('invalid key')  # noqa: TRY004
                    value = record.get('value')
                    if not isinstance(value, dict) or type(value.get('size')) is not int or value['size'] < 2:
                        raise ValueError('invalid size')
                    if 'index' not in value:
                        raise ValueError('missing index')
                    index = value['index']
                    if index is not None and (type(index) is not int or not 1 <= index <= value['size']):
                        raise ValueError('invalid index')
                    usage = value.get('usage')
                    if not isinstance(usage, list) or not usage or any(not isinstance(u, dict) for u in usage):
                        raise ValueError('invalid usage')
                    for u in usage:
                        _usage(u.get('prompt_tokens'))
                        _usage(u.get('completion_tokens'))
                        _usage(u.get('cached_prompt_tokens'))
                    saved[record['key']] = value
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{cache}:{number}: invalid selector cache record: {exc}') from exc
    return saved



def cache_config(path: Path) -> tuple[str, Inference]:
    if not path.is_file():
        raise ValueError(f'{path}: selector cache does not exist')
    with path.open() as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if isinstance(entry, dict) and entry.get('format') == 'legion-selector/1':
                    if entry.get('sampling') != SAMPLING:
                        raise ValueError(_OLD_CACHE)
                    if not isinstance(entry.get('model'), str) or not entry['model'].strip() or not isinstance(entry.get('inference'), dict):
                        raise ValueError('invalid selector metadata')
                    return entry['model'], Inference.model_validate(entry['inference'])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}:{number}: invalid selector metadata: {exc}') from exc
    raise ValueError(f'{path}: selector metadata missing; create a cache with a live selector first')



def _max_output(inference: Inference) -> int:
    """The first call's output cap: explicit `max_tokens`, else a worker's single-turn default
    (DEFAULT_PI_MAX_TOKENS), at most half a known context window so the candidates fit."""
    if inference.max_tokens is not None:
        return inference.max_tokens
    if inference.context_window:
        return min(DEFAULT_PI_MAX_TOKENS, max(1, inference.context_window // 2))
    return DEFAULT_PI_MAX_TOKENS


def cache_inference(inference: Inference, model: str = '') -> dict:
    """Only settings affecting the request or candidate text participate in cache identity."""
    return {'request_model': inference.request_model(model), 'api_format': inference.api_format,
            'thinking_template_kwargs': inference.thinking_template_kwargs(),
            'reasoning_effort': inference.reasoning_effort, 'max_tokens': _max_output(inference),
            'context_window': inference.context_window, 'sampling': inference.sampling_params(),
            'revision': inference.revision}

def _ensure_metadata(cache: Path, model: str, inference: Inference) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        line = next((line for line in f if line.strip()), '')
        if line:
            try:
                entry = json.loads(line)
                if isinstance(entry, dict) and entry.get('format') == 'legion-selector/1' and entry.get('sampling') != SAMPLING:
                    raise ValueError(_OLD_CACHE)
                if (not isinstance(entry, dict) or entry.get('format') != 'legion-selector/1'
                        or (entry.get('model'), cache_inference(Inference.model_validate(entry.get('inference')), model)) != (model, cache_inference(inference, model))):
                    raise ValueError('selector configuration differs from cache')
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{cache}:1: invalid or mismatched selector metadata: {exc}') from exc
        else:
            f.write(json.dumps({'format': 'legion-selector/1', 'model': model, 'sampling': SAMPLING,
                                'inference': inference.model_dump(mode='json')}) + '\n')
            f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _write_cache(cache: Path, record: dict) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(record) + '\n')
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _endpoint(model: str, inference: Inference, *, offline: bool = False, env=None) -> tuple[list[str], str]:
    if inference.api_format not in ('openai_chat_completions', 'vllm_chat_completions'):
        raise ValueError(f'selector does not support api_format {inference.api_format}')
    endpoints = [config(model, url, None)[1] for url in inference.endpoints]
    if not endpoints and not offline:
        raise ValueError('selector inference has no live endpoints; use --selector-spec with resolved URLs')
    key_env = inference.key_env
    if offline or key_env is None:
        return endpoints, ''
    raw = (os.environ if env is None else env).get(key_env)
    if key_env == 'HF_TOKEN' and (not raw or not raw.strip()):
        raw = get_token()
    if raw is None or not raw.strip() or '\r' in raw or '\n' in raw:
        raise ValueError(f'selector API key environment variable {key_env} is missing or invalid')
    if not raw.strip().isascii():
        raise ValueError(f'selector API key environment variable {key_env} must contain ASCII characters')
    return endpoints, raw.strip()


def _post(client: httpx.Client, endpoints: list[str], offset: int, payload: dict, key: str) -> httpx.Response:
    for attempt in range(3):
        try:
            response = client.post(endpoints[(offset + attempt) % len(endpoints)] + '/chat/completions', json=payload)
        except httpx.RequestError as exc:
            if attempt == 2:
                raise ValueError(safe_error(exc, [key])) from None
            time.sleep(.25 * 2 ** attempt)
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            header = response.headers.get('Retry-After')
            delay = .25 * 2 ** attempt
            if header:
                try:
                    delay = float(header)
                except ValueError:
                    try:
                        when = parsedate_to_datetime(header)
                        delay = (when - datetime.now(UTC)).total_seconds()
                    except (ValueError, TypeError, OverflowError):
                        delay = .25 * 2 ** attempt
                if not math.isfinite(delay):
                    delay = .25 * 2 ** attempt
            delay = max(0, delay)
            if delay > 60:
                raise ValueError(f'selector HTTP {response.status_code}: Retry-After exceeds 60 seconds')
            time.sleep(delay)
            continue
        if not response.is_success:
            message = safe_error(ValueError(f'selector HTTP {response.status_code}: {response.text[:300]}'), [key])
            if response.status_code in (400, 413, 422) and _CONTEXT_LENGTH.search(response.text):
                raise _ContextLengthError(message)
            raise ValueError(message)
        return response
    raise AssertionError('unreachable')


def _reply(response: httpx.Response, key: str) -> tuple[str, dict]:
    try:
        body = response.json()
    except ValueError:
        raise ValueError(safe_error(ValueError(f'selector HTTP {response.status_code}: invalid JSON: {response.text[:300]}'), [key])) from None
    if not isinstance(body, dict) or body.get('error') is not None:
        raise ValueError(safe_error(ValueError(f'selector HTTP {response.status_code}: invalid response: {response.text[:300]}'), [key]))
    usage = body.get('usage')
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise ValueError('selector usage must be an object')  # noqa: TRY004
    details = usage.get('prompt_tokens_details')
    counts = {field: _usage(usage.get(field)) for field in ('prompt_tokens', 'completion_tokens')}
    if isinstance(details, dict) and 'cached_tokens' in details:
        counts['cached_prompt_tokens'] = _usage(details['cached_tokens'])
    usage = counts
    choices = body.get('choices')
    message = choices[0].get('message') if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = message.get('content') if isinstance(message, dict) else None
    return content if isinstance(content, str) else '', usage


def _telemetry(records):
    result = {}
    for field in ('prompt_tokens', 'completion_tokens'):
        vals = [u.get(field) for record in records for u in record['usage'] if u.get(field) is not None]
        result[field] = {'mean': statistics.fmean(vals), 'median': statistics.median(vals), 'calls': len(vals)} if vals else None
    return result


def _visible(reply: str) -> str:
    """Discard closed, prefilled and unfinished inline reasoning blocks."""
    opening = re.search(r'<think>', reply, flags=re.IGNORECASE)
    closing = re.search(r'</think>', reply, flags=re.IGNORECASE)
    if closing and (opening is None or closing.start() < opening.start()):
        reply = reply[closing.end():]
    reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r'<think>.*\Z', '', reply, flags=re.DOTALL | re.IGNORECASE)


def _prompt_budget(inference: Inference) -> int:
    if inference.context_window is None:
        return MAX_TEXT
    remaining = inference.context_window - _max_output(inference)
    reserve = min(2048, max(256, remaining // 8))  # protocol, system prompt and corrective retry
    return max(1, remaining - reserve) * 2


def _messages(candidates: list[tuple[str, str | None]], budget: int) -> list[dict]:
    problem = next((problem for _, problem in candidates if problem), None)
    problem = problem[:min(16000, budget // 4)] if problem else None
    each = max(1, (budget - len(problem or '')) // len(candidates))
    prompt = (f'Problem:\n{problem}\n\n' if problem else '') + '\n\n'.join(
        f'Candidate {i}:\n{_cap(text, each)}' for i, (text, _) in enumerate(candidates, 1))
    return [{'role': 'system', 'content': 'Compare the candidates for correctness and quality. You may briefly verify them. Finish with <choice>k</choice>, where k is the best candidate number.'},
            {'role': 'user', 'content': prompt}]


def _choose(client: httpx.Client, endpoints: list[str], offset: int, key: str, model: str,
            inference: Inference, candidates: list[tuple[str, str | None]],
            budget: int, usage: list[dict]) -> int | None:
    max_output = _max_output(inference)
    size = len(candidates)
    messages = _messages(candidates, budget)
    correction = []
    for attempt in range(2):
        limit = min(max_output, 128) if attempt and inference.reasoning_effort == 'off' else max_output
        payload = {'model': inference.request_model(model), 'max_tokens': limit,
                   **inference.sampling_params()}
        if (kwargs := inference.thinking_template_kwargs()) is not None:
            payload['chat_template_kwargs'] = kwargs
        elif inference.reasoning_effort not in (None, 'off', 'on'):
            payload['reasoning_effort'] = inference.reasoning_effort
        while True:
            payload['messages'] = [*messages, *correction]
            try:
                response = _post(client, endpoints, offset, payload, key)
            except _ContextLengthError:
                smaller = messages
                while smaller == messages and budget > 1:
                    budget //= 2
                    smaller = _messages(candidates, budget)
                if smaller == messages:
                    raise
                messages = smaller
            else:
                break
        reply, counts = _reply(response, key)
        usage.append(counts)
        clean = _visible(reply)
        tags = re.findall(r'<choice>(.*?)</choice>', clean, flags=re.DOTALL | re.IGNORECASE)
        match = re.fullmatch(r'\s*([0-9]+)\s*', tags[-1] if tags else clean)
        number = match[1] if match else ''
        if number and len(number) <= len(str(size)) and 1 <= int(number) <= size:
            return int(number)
        if attempt == 0:
            if visible := clean.strip()[-1000:]:
                correction.append({'role': 'assistant', 'content': visible})
            correction.append({'role': 'user', 'content':
                               f'Do not explain further. Finish with only <choice>k</choice> for an integer k from 1 to {size}.'})
    return None


def choose(candidates: list[tuple[str, str | None]], *, model: str, inference: Inference,
           usage: list[dict], env=None, namespace: str = '', timeout: float = DEFAULT_SELECTOR_TIMEOUT) -> int | None:
    """Make one choice among finished candidates, returning a zero-based index."""
    if len(candidates) < 2 or any(not _text(text) for text, _ in candidates):
        raise ValueError('selection requires at least two candidates with text')
    endpoints, key = _endpoint(model, inference, env=env)
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    if inference.hf_router is not None and namespace:
        headers['X-HF-Bill-To'] = namespace
    calls = []
    try:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            index = _choose(client, endpoints, 0, key, model, inference, candidates, _prompt_budget(inference), calls)
    except (httpx.HTTPError, httpx.StreamError) as exc:
        raise ValueError(safe_error(exc, [key])) from None
    usage.extend(calls)
    return index - 1 if index is not None else None


def select(solos: list[dict], *, sizes: list[int], seed: int = 0,
           prefill_rate: float = latency.PREFILL_RATE, decode_rate: float = latency.DECODE_RATE,
           model: str | None = None, inference: Inference | None = None, url: str | None = None,
           api_key_env: str | None = None, cache: Path | None = None, draws: int = DRAWS,
           offline: bool = False, env=None, timeout: float = DEFAULT_SELECTOR_TIMEOUT,
           metric: str = 'accuracy') -> dict:
    """Select from evidence-loaded solo runs, reporting task-balanced results at each size.
    Each draw scores its chosen run: whether it passes, or its raw verifier reward (the run's
    `rewards`) with `metric='reward'`. Scores are reported under the `metric` key."""
    if metric not in ('accuracy', 'reward'):
        raise ValueError(f"unknown metric {metric!r}; expected 'accuracy' or 'reward'")

    def grade(run: dict) -> float:
        return float(run['rewards'][0]) if metric == 'reward' else float(run['votes'][0][1])

    if type(draws) is not int or draws < 1 or not sizes or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError('selector draws and sizes must be positive integers')
    if len(set(sizes)) != len(sizes):
        raise ValueError('selector sizes must be unique')
    latency.selector_call_latency([], prefill_rate, decode_rate)
    grouped = {}
    for run in solos:
        if len(run['votes']) != 1:
            raise ValueError('selector requires one-agent solo runs')
        grouped.setdefault(run['task'], []).append(run)
    if not grouped:
        raise ValueError('selector requires solo runs')
    details = [{'task': task} for task in sorted(grouped)]
    solos = grouped
    if offline:
        if cache is None:
            raise ValueError('offline selection requires --selector-cache')
        model, inference = cache_config(cache)
    elif inference is None:
        model, base, _ = config(model, url, api_key_env)
        inference = Inference(urls=[base], api_key_env=api_key_env)
    if not isinstance(model, str) or not model.strip():
        raise ValueError('selector model must be non-empty')
    model = model.strip()
    endpoints, key = _endpoint(model, inference, offline=offline, env=env)
    budget_chars = _prompt_budget(inference)
    cache_identity = {'model': model, 'inference': cache_inference(inference, model)}
    for detail in details:
        pool = solos.get(detail['task']) or []
        if not pool:
            raise ValueError(f"{detail['task']}: empty solo pool")
        if any(not r.get('candidate') or not _text(r['candidate'][0]) for r in pool):
            raise ValueError(f"{detail['task']}: missing candidate text; use --selector-artifact or provide answers/trajectories")
    if cache and not offline:
        _ensure_metadata(cache, model, inference)
    saved = _read_cache(cache)
    task_results, calls_by_size = [], {}
    cache_lock = Lock()
    request_number = 0
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    workers = min(32, inference.max_working or max(4, 8 * len(endpoints)))
    limits = httpx.Limits(max_connections=max(100, workers), max_keepalive_connections=workers)
    with (nullcontext(None) if offline else httpx.Client(timeout=timeout, headers=headers, limits=limits)) as client, ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            pending_tasks = []
            for detail in details:
                task = detail['task']
                pool = sorted(solos[task], key=lambda r: r['identity'])
                m = len(pool)
                values, pending_sizes = {}, {}
                pool_has_latency = all(r['latency'] is not None for r in pool)
                c1 = statistics.fmean(r['output'] for r in pool) if all(r['output'] is not None for r in pool) else None
                for n in sorted(sizes):
                    if n > m:
                        continue
                    if n == 1:
                        values[n] = {metric: statistics.fmean(grade(r) for r in pool),
                                     'scored': m, 'unscored': 0,
                                     'latency': statistics.fmean(r['latency'] for r in pool) if pool_has_latency else None,
                                     'output_tokens': statistics.fmean(r['output'] for r in pool) if all(r['output'] is not None for r in pool) else None}
                        continue
                    rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{task}:{n}'.encode()).digest()[:8], 'big'))
                    scheduled = []
                    for draw in range(draws):
                        candidates = rng.sample(pool, n)
                        rng.shuffle(candidates)
                        texts = [r['candidate'] for r in candidates]
                        messages = _messages(texts, budget_chars)
                        identity = {'version': 5, **cache_identity, 'messages': messages, 'task': task,
                                    'size': n, 'draw': draw, 'seed': seed, 'sampling': SAMPLING}
                        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                        offset = request_number
                        request_number += 1
                        def choose(digest=digest, texts=texts, offset=offset, n=n, task=task):
                            with cache_lock:
                                result = saved.get(digest)
                            if result is not None and result['size'] != n:
                                raise ValueError(f'{cache}: cached selector size does not match draw')
                            if result is None:
                                if offline:
                                    raise ValueError(f'{cache}: missing selector draw for {task}, size {n}; run selection live to fill the cache')
                                usage = []
                                index = _choose(client, endpoints, offset, key, model, inference,
                                                texts, budget_chars, usage)
                                result = {'index': index, 'size': n, 'usage': usage}
                                with cache_lock:
                                    saved[digest] = result
                                    if cache:
                                        _write_cache(cache, {'key': digest, 'value': result})
                            return result
                        scheduled.append((candidates, executor.submit(choose)))
                    pending_sizes[n] = scheduled
                pending_tasks.append((task, values, pending_sizes, pool_has_latency, c1))
            # Every draw is submitted before waiting; consume futures in deterministic draw order.
            for task, values, pending_sizes, pool_has_latency, c1 in pending_tasks:
                for n, scheduled in pending_sizes.items():
                    outcomes = []
                    for candidates, future in scheduled:
                        result = future.result()
                        calls_by_size.setdefault(n, []).append(result)
                        index, usage = result['index'], result['usage']
                        selector_latency = latency.selector_call_latency(usage, prefill_rate, decode_rate)
                        critical = max(r['latency'] for r in candidates) + selector_latency if pool_has_latency and selector_latency is not None else None
                        output = (n * c1 + sum(u['completion_tokens'] for u in usage)
                                  if c1 is not None and all(u.get('completion_tokens') is not None for u in usage) else None)
                        outcomes.append({'correct': grade(candidates[index - 1]) if index is not None else None,
                                         'latency': critical, 'output_tokens': output})
                    scored = [x['correct'] for x in outcomes if x['correct'] is not None]
                    latencies = [x['latency'] for x in outcomes if x['latency'] is not None]
                    values[n] = {metric: statistics.fmean(scored) if scored else None,
                                 'scored': len(scored), 'unscored': draws - len(scored),
                                 'latency': statistics.fmean(latencies) if len(latencies) == len(outcomes) and latencies else None,
                                 'output_tokens': statistics.fmean(x['output_tokens'] for x in outcomes)
                                 if outcomes and all(x['output_tokens'] is not None for x in outcomes) else None}
                task_results.append({'task': task, 'sizes': {n: values.get(n) for n in sizes}})
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    by_size = {}
    for n in sizes:
        task_values = [task['sizes'][n] for task in task_results]
        def field(name, task_values=task_values):
            return [value[name] for value in task_values if value is not None and value[name] is not None]
        outputs = field('output_tokens')
        by_size[n] = {metric: stats.summary(field(metric), seed),
                      'latency_s': stats.summary(field('latency'), seed),
                      'output_tokens': statistics.fmean(outputs) if outputs and len(outputs) == sum(value is not None for value in task_values) else None,
                      'insufficient_pool_tasks': sum(value is None for value in task_values)}
    return {'model': model, 'draws': draws, 'sizes': by_size,
            'tokens_by_size': {n: _telemetry(records) for n, records in sorted(calls_by_size.items())},
            'per_task': task_results}


def select_cohorts(cohorts: list[dict], *, model: str | None = None, inference: Inference | None = None,
                   cache: Path | None = None, offline: bool = False, env=None,
                   timeout: float = DEFAULT_SELECTOR_TIMEOUT) -> list[dict]:
    """One choice per fixed cohort, such as a team's agents, as the controller makes it once
    the run has ended. Each cohort is {'task', 'name', 'candidates': [(text, problem)]}, its
    candidates in prompt order. Returns {'index': zero-based or None, 'usage'} per cohort.
    Choices are cached by their prompt, so a cache replays them offline."""
    if offline:
        if cache is None:
            raise ValueError('offline selection requires --selector-cache')
        model, inference = cache_config(cache)
    if not isinstance(model, str) or not model.strip() or inference is None:
        raise ValueError('selector model and inference are required')
    model = model.strip()
    for cohort in cohorts:
        if len(cohort['candidates']) < 2 or any(not _text(text) for text, _ in cohort['candidates']):
            raise ValueError(f"{cohort['task']}: selection requires at least two candidates with text")
    endpoints, key = _endpoint(model, inference, offline=offline, env=env)
    budget = _prompt_budget(inference)
    identity = {'model': model, 'inference': cache_inference(inference, model)}
    if cache and not offline:
        _ensure_metadata(cache, model, inference)
    saved = _read_cache(cache)
    lock = Lock()
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    workers = min(32, inference.max_working or max(4, 8 * len(endpoints)))
    limits = httpx.Limits(max_connections=max(100, workers), max_keepalive_connections=workers)
    keys = []
    for cohort in cohorts:
        messages = _messages(cohort['candidates'], budget)
        keys.append(hashlib.sha256(json.dumps({
            'version': 1, 'kind': 'cohort', **identity, 'messages': messages, 'task': cohort['task'],
            'size': len(cohort['candidates']), 'sampling': SAMPLING}, sort_keys=True).encode()).hexdigest())
    with (nullcontext(None) if offline else httpx.Client(timeout=timeout, headers=headers, limits=limits)) as client, \
            ThreadPoolExecutor(max_workers=workers) as executor:
        def choose(number: int, cohort: dict, digest: str) -> dict:
            size = len(cohort['candidates'])
            result = saved.get(digest)
            if result is not None and result['size'] != size:
                raise ValueError(f'{cache}: cached selector size does not match the cohort')
            if result is None:
                if offline:
                    raise ValueError(f"{cache}: missing selection for {cohort['task']} ({cohort['name']}); "
                                     'run selection live to fill the cache')
                usage = []
                index = _choose(client, endpoints, number, key, model, inference, cohort['candidates'],
                                budget, usage)
                result = {'index': index, 'size': size, 'usage': usage}
                with lock:
                    if cache:
                        _write_cache(cache, {'key': digest, 'value': result})
            return result

        # One call per prompt: cohorts with the same prompt share its choice and usage, live as in
        # a replay of the cache, which keeps one record per prompt.
        futures = {}
        for number, (cohort, digest) in enumerate(zip(cohorts, keys, strict=True)):
            if digest not in futures:
                futures[digest] = executor.submit(choose, number, cohort, digest)
        try:
            results = [futures[digest].result() for digest in keys]
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return [{'index': r['index'] - 1 if r['index'] is not None else None, 'usage': r['usage']} for r in results]
