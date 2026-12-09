"""Resolve a selector's model and inference from Legion run evidence."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

from legion.models import (
    DEFAULT_PI_MAX_TOKENS,
    SAMPLING_FIELDS,
    Inference,
    SwarmSpec,
    TypeSpec,
    parse_duration,
)

DEFAULT_SELECTOR_TIMEOUT = 120.0
# Harbor's copy of a task's /workspace, a Trial-relative path in it: the Trial's or a step's
# (group 1: the step's folder, group 2: the path in the step). Workers and exports leave it out
# (legion.worker.harbor.workspace_dump) but for the files the selector reads there
WORKSPACE = re.compile(r"(steps/[^/]+/)?(artifacts/workspace(?:/.*)?)", re.DOTALL)


def artifact_paths(artifacts: list[str]) -> tuple[Path, ...]:
    """Paths relative to a Trial or one of its steps, in candidate preference order."""
    paths = []
    for name in artifacts:
        rel = name.lstrip('/')
        if name.startswith('/') or rel.startswith('artifacts/'):
            paths.append(Path(f'artifacts/{rel}' if name.startswith('/') else rel))
        else:
            paths.extend((Path(rel), Path(f'artifacts/{rel}')))
    return tuple(paths)


def workspace_artifacts(artifacts: list[str]) -> list[str]:
    """The paths among a selector's `artifact` files (artifact_paths) inside Harbor's /workspace
    copy, the Trial's or a step's: kept although the rest of it is not
    (`/workspace/answer.txt` -> `artifacts/workspace/answer.txt`;
    `steps/check/artifacts/workspace/answer.txt` as written)."""
    return list(dict.fromkeys(p.as_posix() for p in artifact_paths(artifacts)
                              if WORKSPACE.fullmatch(p.as_posix())))


def selector_timeout(turn_timeout: str | None) -> float:
    """Selector request timeout in seconds, with a floor for short worker turns."""
    if turn_timeout is None:
        turn_timeout = TypeSpec.model_fields["turn_timeout"].default
    return max(DEFAULT_SELECTOR_TIMEOUT, parse_duration(turn_timeout).total_seconds())


def from_types(spec: dict, agent_type: str | None = None) -> tuple[str, Inference] | None:
    if not isinstance(spec, dict):
        return None
    types = spec.get('types') or {}
    if not isinstance(types, dict):
        return None
    if agent_type is None:
        values = [from_types(spec, name) for name in types]
        return values[0] if values and values[0] is not None and all(value == values[0] for value in values) else None
    item = types.get(agent_type) or {}
    if not isinstance(item, dict):
        return None
    resolved = item.get('resolved_model') or {}
    if not isinstance(resolved, dict):
        return None
    model = resolved.get('model_id') or item.get('model')
    inference = resolved.get('inference') or item.get('inference') or spec.get('inference')
    if not isinstance(model, str) or not model.strip() or not isinstance(inference, dict):
        return None
    try:
        block = Inference.model_validate(inference)
        if resolved.get('context_window') is not None:
            block = Inference.model_validate({**block.model_dump(), 'context_window': resolved['context_window']})
        # the workers' sampling as the controller pinned it (the Hub's defaults included)
        block = block.with_sampling({k: resolved.get(k) for k in SAMPLING_FIELDS})
    except ValueError:
        return None
    return model, block


def _budget(inference: Inference, budgets: list[int | None]) -> Inference:
    """The controller's first-call cap: the loop's per-agent output budget (or Pi's default),
    at most half a known context window. Explicit `max_tokens` wins."""
    if inference.max_tokens is not None:
        return inference
    cap = max((b for b in budgets if b), default=None) or DEFAULT_PI_MAX_TOKENS
    if inference.context_window is not None:
        cap = min(cap, max(1, inference.context_window // 2))
    return inference.model_copy(update={'max_tokens': cap})


def for_run(spec: SwarmSpec) -> tuple[str, Inference, float]:
    """Resolve the selector's model, generation budget and timeout for a parallel run or a team.
    A team's roles share one model and inference block unless `selector` names both."""
    cfg = spec.selector
    if cfg is None:
        raise ValueError('run has no selector')
    kinds = list(spec.types.values())
    worker = kinds[0].resolved_model
    timeout = max(selector_timeout(ts.turn_timeout) for ts in kinds)
    if cfg.inference is not None:
        return cfg.model or worker.model_id, cfg.inference, timeout
    inference = worker.inference
    if cfg.model in (None, worker.model_id):  # the workers' model: their window and sampling
        if worker.context_window is not None:
            inference = inference.model_copy(update={'context_window': worker.context_window})
        inference = inference.with_sampling(worker.sampling_params())
    budgets = [ts.loop.while_.agent_output_tokens if ts.loop else None for ts in kinds]
    return cfg.model or worker.model_id, _budget(inference, budgets), timeout


def from_run(run, agent: str) -> tuple[str, Inference] | None:
    # Deferred to avoid the export/selector metadata import cycle.
    from legion.export import parse_env, safe_file

    if run.compute == 'local':
        path = safe_file(run.root, 'run.json')
        if path is None:
            return None
        data = json.loads(path.read_text())
        record = next((a for a in data.get('agents', []) if a.get('name') == agent), {})
        return from_types(data.get('spec') or {}, record.get('type'))
    if path := safe_file(run.root, 'selector-inference.json'):
        try:
            saved = json.loads(path.read_text())
            model = saved['model']
            if not isinstance(model, str) or not model.strip():
                return None
            return model, Inference.model_validate(saved['inference'])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    spec_file = safe_file(run.root, 'experiment/spec.yaml')
    if spec_file is None:
        return None
    # Read settings without fetching a task or following spec-referenced prompt paths.
    from legion.harbor.spec import Spec, substitute
    from legion.models import load_spec_yaml
    env = dict(os.environ)
    try:
        for name in ('cluster.env', 'run.env'):
            if path := safe_file(run.root, name):
                env.update(parse_env(path, strict=False))
        spec = Spec.model_validate(substitute(load_spec_yaml(spec_file.read_text()), env))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    roles = list(spec.roles().values())
    if len(roles) != 1:
        return None
    role = roles[0]
    return role.model or spec.model, role.inference or spec.inference


def from_spec(path) -> tuple[str, Inference]:
    model, inference, _ = request_from_spec(path)
    return model, inference


def artifacts_from_spec(path) -> list[str]:
    """The candidate files the spec's `selector.artifact` names ([] without a selector)."""
    from legion.harbor.spec import Spec
    from legion.specrender import render

    try:
        data = render(path)
    except yaml.YAMLError:
        raise ValueError(f'{path}: invalid YAML') from None
    spec = Spec.model_validate(data) if isinstance(data, dict) and 'task' in data else SwarmSpec.model_validate(data)
    return list(spec.selector.artifact) if spec.selector is not None else []


def request_from_spec(path) -> tuple[str, Inference, float]:
    """Read spec settings with Legion substitution without pinning or fetching tasks."""
    from legion.harbor.spec import Spec
    from legion.specrender import render

    try:
        data = render(path)
    except yaml.YAMLError:
        raise ValueError(f'{path}: invalid YAML') from None
    if isinstance(data, dict) and 'task' in data:
        spec = Spec.model_validate(data)
        roles = spec.roles().values()
        timeout = max(selector_timeout((r.workers and r.workers.turn_timeout) or spec.workers.turn_timeout)
                      for r in roles)
        cfg = spec.selector
        if cfg is not None and cfg.model is not None and cfg.inference is not None:
            return cfg.model, cfg.inference, timeout
        values = [(r.model or spec.model, r.inference or spec.inference) for r in roles]
        if not values or any(value != values[0] for value in values[1:]):
            raise ValueError('selector spec must resolve one model and inference block')
        model, inference = values[0]
        if cfg is not None:  # resolve `selector:` as the controller does (for_run)
            model = cfg.model or model
            inference = cfg.inference or _budget(inference, [
                loop.while_.agent_output_tokens for loop in spec.type_loops().values() if loop])
        return model, inference, timeout
    spec = SwarmSpec.model_validate(data)
    if spec.selector is not None:  # a compiled spec's selector, as its controller resolves it
        return for_run(spec)
    value = from_types(spec.model_dump(mode='json'))
    if value is None:
        raise ValueError('selector spec must resolve one model and inference block')
    return *value, max(selector_timeout(ts.turn_timeout) for ts in spec.types.values())
