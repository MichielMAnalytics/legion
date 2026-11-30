"""Utilities shared by the math experiment scoring CLIs.

Portions of the answer/proof cleanup and boxed-verdict extraction helpers
(`remove_self_evaluation`, `_boxed_matches`, `_remove_inner_boxed`,
`find_last_boxed_content`) are adapted from CMU-AIRe/QED-Nano at commit
02a4699ed380f8e980a8d44c755b8bfd4e310718 under the Apache License, Version 2.0
(see `experiments/qed-nano-prompts/LICENSE` and `NOTICE`). Changes from
upstream: `parse_answer_verdict` rejects malformed `<thinking>` tags and
unclosed trailing `\\boxed`/`\\fbox` commands; `parse_proof_points` selects the
first `<points>N out of 7</points>` tag (following the prompt contract) and
restricts N to `{0, 1, 6, 7}`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import comb
from pathlib import Path
from urllib.error import HTTPError, URLError

import httpx
import yaml

from legion import results as legion_results


def spec_revision(spec_path: Path) -> str:
    """Read the pinned `task.revision` from an experiment's `spec.yaml`."""
    data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    revision = (data or {}).get("task", {}).get("revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError(f"Missing task.revision in {spec_path}")
    return revision


def _read_json_dict(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _is_local_bundle(path: Path) -> bool:
    doc = _read_json_dict(path / "run.json")
    return doc is not None and "spec" in doc and "agents" in doc


def _is_slurm_run_dir(path: Path) -> bool:
    return (path / "experiment" / "spec.yaml").is_file() or (path / "attempt.json").is_file()


def _dot_legion_bundles(path: Path) -> list[Path]:
    return [
        p.parent
        for p in sorted(path.glob(".legion/*/run.json"))
        if _is_local_bundle(p.parent)
    ]


def _discover_sources(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Recursively discover Legion run dirs and raw Harbor trial result files under `root`.

    Stops descending at any local bundle or Slurm run dir (`experiment/spec.yaml` or
    `attempt.json`). Collects Legion runs and outside raw trial trees together instead of
    dropping either. Also returns any `_workers` directories found outside Legion run dirs
    so the raw fallback can refuse them.
    """
    if not root.is_dir():
        return [], [], []
    if _is_local_bundle(root):
        return [root], [], []
    if _is_slurm_run_dir(root):
        # A local `legion init` folder with one bundle under `.legion/` wins over Slurm layout.
        return [root], [], []

    legion_dirs: list[Path] = []
    raw_results: list[Path] = []
    stray_workers: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames.sort()
        if current != root and (_is_local_bundle(current) or _is_slurm_run_dir(current)):
            legion_dirs.append(current)
            dirnames.clear()
            continue
        if current.name == "_workers":
            stray_workers.append(current)
            dirnames.clear()
            continue
        if "result.json" in filenames and current.parent.name == "trials":
            raw_results.append(current / "result.json")
            dirnames.clear()
            continue

    return legion_dirs, raw_results, stray_workers


def _parse_finished_at(finished, result_path: Path) -> float | None:
    if finished is None:
        return None
    try:
        timestamp = datetime.fromisoformat(finished)
        if timestamp.utcoffset() is None:
            raise ValueError("timestamp has no timezone")
        return timestamp.timestamp()
    except (ValueError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid finished_at in {result_path}") from exc


def _trial_order(finished: float | None, trial_name: str) -> tuple[float | None, int, str]:
    match = re.search(r"-t(\d+)$", trial_name)
    return (finished, int(match.group(1)) if match else 0, trial_name)


def _extract_task(data: dict, result_path: Path, fallback_selector: str | None = None) -> tuple[str, str]:
    task = data.get("task_name")
    if not isinstance(task, str) or not task:
        if isinstance(fallback_selector, str) and fallback_selector:
            task = fallback_selector
        else:
            raise ValueError(f"Missing task_name in {result_path}")
    task_id = task.rsplit("/", 1)[-1]
    if not task_id or task_id in {".", ".."}:
        raise ValueError(f"Invalid task_name in {result_path}: {task!r}")
    return task, task_id


def _resolve_verifier(trial_dir: Path, verifier_dir: Path | None = None) -> Path:
    if verifier_dir is not None and verifier_dir.is_dir():
        return verifier_dir
    verifier = trial_dir / "verifier"
    if verifier.is_dir():
        return verifier
    candidates = sorted(trial_dir.glob("steps/*/verifier"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one verifier directory in {trial_dir}")
    return candidates[0]


def _board_post_count(run_result: legion_results.RunResult) -> int | None:
    files = [run_result.root / export.path for export in run_result.exports
             if export.resource == "message_board" and export.path.name == "board.jsonl"]
    if not files:
        return None
    return sum(1 for path in files
               for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _select_agent_trial(run_root: Path, agent_res: legion_results.AgentResult):
    candidates = [t for t in agent_res.trials if t.outcome.completed] or list(agent_res.trials)
    if not candidates:
        raise ValueError(f"No trials found for {agent_res.name} in {run_root}")
    selected = None
    for trial_res in candidates:
        result_path = run_root / trial_res.result_path
        trial_dir = result_path.parent
        data = json.loads(result_path.read_text(encoding="utf-8"))
        finished = _parse_finished_at(data.get("finished_at"), result_path)
        order = _trial_order(finished, trial_res.name)
        if selected is not None and (finished is None or selected[0][0] is None):
            raise ValueError(f"Cannot order multiple trials without finished_at for {agent_res.name}")
        if selected is None or order > selected[0]:
            selected = (order, trial_res, trial_dir, result_path, data)
    _, trial_res, trial_dir, result_path, data = selected
    return trial_res, trial_dir, result_path, data


def _excluded_record(run_dir: Path, run_result: legion_results.RunResult) -> dict:
    task = None
    for agent_res in run_result.agents:
        if agent_res.trials:
            doc = _read_json_dict(run_result.root / agent_res.trials[-1].result_path)
            if doc and isinstance(doc.get("task_name"), str) and doc["task_name"]:
                task = doc["task_name"]
                break
    if task is None:
        selector = run_result.task.get("selector")
        if isinstance(selector, str) and selector:
            task = selector
    task_id = task.rsplit("/", 1)[-1] if isinstance(task, str) and task else None
    if task_id in {".", ".."}:
        task_id = None
    return {
        "run": str(run_dir),
        "run_id": run_result.run_id,
        "attempt_id": run_result.attempt_id,
        "attempt": run_result.attempt,
        "swarm": run_result.swarm,
        "compute": run_result.compute,
        "task": task,
        "task_id": task_id,
        "outcome": run_result.outcome.value,
        "reasons": list(run_result.reasons),
    }


def _load_legion_run(run_dir: Path) -> tuple[Path, list[dict], dict | None]:
    try:
        run_result = legion_results.load(run_dir)
    except ValueError as exc:
        resolved = run_dir.resolve()
        return resolved, [], {
            "run": str(run_dir),
            "run_id": run_dir.name,
            "attempt_id": run_dir.name,
            "attempt": 0,
            "swarm": run_dir.name,
            "compute": None,
            "task": None,
            "task_id": None,
            "outcome": "unknown",
            "reasons": [str(exc)],
        }
    resolved = run_result.root.resolve()
    if not run_result.outcome.completed:
        return resolved, [], _excluded_record(run_dir, run_result)
    selector = run_result.task.get("selector")
    board_posts = _board_post_count(run_result)
    teams: dict[tuple[str, str, str], list[dict]] = {}
    for agent_res in run_result.agents:
        trial_res, trial_dir, result_path, data = _select_agent_trial(run_result.root, agent_res)
        task, task_id = _extract_task(data, result_path, fallback_selector=selector)
        verifier_hint = run_result.root / trial_res.verifier_dir if trial_res.verifier_dir is not None else None
        verifier = _resolve_verifier(trial_dir, verifier_hint)
        teams.setdefault((run_result.swarm, task, task_id), []).append({
            "agent": agent_res.name,
            "trial": str(trial_dir),
            "verifier": verifier,
            "result": data,
            "reward": trial_res.reward,
        })
    loaded = [{
        "run": str(run_dir),
        "run_id": run_result.run_id,
        "attempt_id": run_result.attempt_id,
        "attempt": run_result.attempt,
        "swarm": swarm,
        "outcome": run_result.outcome.value,
        "board_posts": board_posts,
        "task": task,
        "task_id": task_id,
        "agents": agents,
        "_resolved_root": resolved,
    } for (swarm, task, task_id), agents in sorted(teams.items())]
    return resolved, loaded, None


def _load_raw_result_files(root: Path, result_files: list[Path], seen_raw: set[Path]) -> list[dict]:
    """Load raw exported Harbor trial files (`<root>/<swarm>/<agent>/trials/<trial>/result.json`)."""
    grouped = {}
    for result in sorted(result_files):
        resolved_result = result.resolve()
        if resolved_result in seen_raw:
            continue
        seen_raw.add(resolved_result)
        trial = result.parent
        data = json.loads(result.read_text(encoding="utf-8"))
        task, task_id = _extract_task(data, result)
        agent = trial.parent.parent.name
        swarm = trial.parent.parent.parent.relative_to(root).as_posix()
        key = (swarm, task, agent)
        finished = _parse_finished_at(data.get("finished_at"), result)
        order = _trial_order(finished, trial.name)
        previous = grouped.get(key)
        if previous is not None and (finished is None or previous[0][0] is None):
            raise ValueError(f"Cannot order multiple trials without finished_at for {agent}")
        if previous is None or order > previous[0]:
            grouped[key] = (order, trial, data, task_id)
    teams: dict[tuple[str, str, str], list[dict]] = {}
    for (swarm, task, agent), (_, trial, data, task_id) in grouped.items():
        verifier = _resolve_verifier(trial)
        teams.setdefault((swarm, task, task_id), []).append({
            "agent": agent, "trial": str(trial), "verifier": verifier, "result": data,
        })
    return [{"run": str(root), "swarm": swarm, "task": task, "task_id": task_id, "agents": agents}
            for (swarm, task, task_id), agents in sorted(teams.items())]


def load_results(roots) -> tuple[list[dict], list[dict]]:
    """Read Legion runs via `legion.results` and any raw exported Harbor trial trees,
    returning `(completed_runs, excluded_runs)`.

    - Non-completed Legion runs are excluded from scoring.
    - Raw trial trees containing `_workers/` incarnation records are refused so worker
      crashes and preemptions are never silently bypassed.
    - Duplicate resolved run roots are deduplicated; duplicate completed `run_id` entries
      keep the highest sweep `attempt` (recording earlier attempts as superseded) or raise
      when two distinct completed runs share the same `(run_id, attempt)`.
    """
    runs: list[dict] = []
    excluded: list[dict] = []
    seen_legion_roots: set[Path] = set()
    seen_raw_results: set[Path] = set()
    completed_by_run_id: dict[str, dict] = {}

    for root in roots:
        root_path = Path(root)
        legion_dirs, raw_results, stray_workers = _discover_sources(root_path)
        if stray_workers:
            raise ValueError(
                f"Refusing raw trial scan of {root_path}: found _workers/ incarnation records "
                f"at {stray_workers[0]}; pass the Legion run directory (.legion/<bundle> or "
                "Slurm RUN_DIR) so legion.results validates worker outcomes"
            )
        if not legion_dirs and not raw_results:
            raise ValueError(f"No Legion trial results found under {root_path}")

        for run_dir in legion_dirs:
            resolved_input = run_dir.resolve()
            if resolved_input in seen_legion_roots:
                continue
            resolved_run, loaded, skipped = _load_legion_run(run_dir)
            if resolved_run in seen_legion_roots:
                continue
            seen_legion_roots.add(resolved_input)
            seen_legion_roots.add(resolved_run)
            if skipped is not None:
                excluded.append(skipped)
                continue
            for item in loaded:
                run_id = item["run_id"]
                attempt = item["attempt"]
                prev = completed_by_run_id.get(run_id)
                if prev is not None:
                    if prev["attempt"] == attempt:
                        raise ValueError(
                            f"Duplicate completed run_id {run_id!r} (attempt {attempt}): "
                            f"{prev['run']} and {item['run']}"
                        )
                    if attempt > prev["attempt"]:
                        runs.remove(prev)
                        excluded.append({
                            "run": prev["run"],
                            "run_id": prev["run_id"],
                            "attempt_id": prev["attempt_id"],
                            "attempt": prev["attempt"],
                            "swarm": prev["swarm"],
                            "compute": None,
                            "task": prev["task"],
                            "task_id": prev["task_id"],
                            "outcome": "superseded",
                            "reasons": [f"superseded by attempt {attempt} ({item['attempt_id']})"],
                        })
                        completed_by_run_id[run_id] = item
                        runs.append(item)
                    else:
                        excluded.append({
                            "run": item["run"],
                            "run_id": item["run_id"],
                            "attempt_id": item["attempt_id"],
                            "attempt": item["attempt"],
                            "swarm": item["swarm"],
                            "compute": None,
                            "task": item["task"],
                            "task_id": item["task_id"],
                            "outcome": "superseded",
                            "reasons": [f"superseded by attempt {prev['attempt']} ({prev['attempt_id']})"],
                        })
                else:
                    completed_by_run_id[run_id] = item
                    runs.append(item)

        if raw_results:
            runs.extend(_load_raw_result_files(root_path, raw_results, seen_raw_results))

    for item in runs:
        item.pop("_resolved_root", None)
    return runs, excluded


def run_metadata(team):
    """Optional Legion run metadata populated when loaded via `legion.results`."""
    return {key: team[key] for key in ("run_id", "attempt_id", "attempt", "outcome", "board_posts")
            if key in team and team[key] is not None}


def read_text(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def offline_reward(agent):
    reward = agent.get("reward")
    if reward is None:
        result = agent["result"].get("verifier_result") or {}
        if not result and agent["verifier"].parent.parent.name == "steps":
            step_name = agent["verifier"].parent.name
            matches = [s for s in agent["result"].get("step_results", []) or []
                       if s.get("step_name") == step_name]
            if len(matches) == 1:
                result = matches[0].get("verifier_result") or {}
        reward = (result.get("rewards") or {}).get("reward")
    if type(reward) is bool or reward not in (0, 1):
        raise ValueError(f"Missing binary verifier reward in {agent['trial']}")
    return int(reward)


def majority(values):
    """Unique plurality; absent submissions abstain, ties return None."""
    counts = Counter(v for v in values if v)
    if not counts:
        return None
    ranked = counts.most_common()
    return ranked[0][0] if len(ranked) == 1 or ranked[0][1] > ranked[1][1] else None


def summary(values):
    values = list(values)
    return {"count": len(values), "mean": sum(values) / len(values) if values else None}


DEFAULT_JUDGE_MODEL = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_GEMINI_JUDGE_MODEL = "gemini-3.1-pro-preview"
DEFAULT_JUDGE_BASE_URL = "https://router.huggingface.co/v1"
JUDGE_RETRY_DELAYS = (1, 2, 4)
JUDGE_RATE_LIMIT_DELAYS = (1, 4, 15, 30, 60)
MAX_RETRY_AFTER_S = 120.0


class EmptyJudgeResponse(ValueError):
    """The judge returned no final text."""


def default_judge_cache_path() -> Path:
    """Default persistent JSONL cache path for judge verdicts."""
    override = os.environ.get("LEGION_MATH_JUDGE_CACHE")
    if override:
        return Path(override)
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "legion-math-evals" / "judge-cache.jsonl"


class JudgeCache:
    """In-memory and optional append-only JSONL disk cache for parsed judge verdicts.

    Keyed by `sha256(provider, model, base_url, prompt)` so identical submissions within a
    team or across runs reuse the exact same verdict and aborts never lose paid judge calls.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._entries: dict[str, dict] = {}
        if self.path is not None and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                key = record.get("key")
                if isinstance(key, str) and "value" in record:
                    self._entries[key] = record["value"]

    @staticmethod
    def key(provider: str, model: str, base_url: str | None, prompt: str) -> str:
        payload = json.dumps([provider, model, base_url or "", prompt], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str):
        return self._entries.get(key)

    def put(self, key: str, value: dict) -> None:
        self._entries[key] = value
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())


def _parse_retry_after(headers, now: float | None = None) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        current = time.time() if now is None else now
        seconds = dt.timestamp() - current
    if seconds <= 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_S)


def judge_text(prompt, model, base_url, api_key_env, gemini=False, *, sleep=None):
    """Request text with bounded retries for transient failures, honouring Retry-After."""
    key = os.environ.get(api_key_env)
    if not key and api_key_env == "GEMINI_API_KEY":
        key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError(f"Set {api_key_env} for the judge")
    if sleep is None:
        sleep = time.sleep
    if gemini:
        base = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base}/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
    else:
        base = (base_url or DEFAULT_JUDGE_BASE_URL).rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Authorization": f"Bearer {key}"}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}

    zeroed = all(d == 0 for d in JUDGE_RETRY_DELAYS)
    rate_delays = JUDGE_RETRY_DELAYS if zeroed else JUDGE_RATE_LIMIT_DELAYS
    max_attempts = max(len(JUDGE_RETRY_DELAYS), len(rate_delays)) + 1

    for attempt in range(max_attempts):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=180)
            response.raise_for_status()
            if not response.content.strip():
                raise EmptyJudgeResponse("Judge returned an empty response")
            result = response.json()
            if gemini:
                candidates = result.get("candidates") or []
                parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
                content = "".join(part.get("text", "") for part in parts if not part.get("thought"))
            else:
                choices = result.get("choices") or []
                content = (choices[0].get("message") or {}).get("content") if choices else None
            if content is None or content == "" or (isinstance(content, str) and not content.strip()):
                raise EmptyJudgeResponse("Judge returned empty text")
            if not isinstance(content, str):
                raise TypeError("Judge must return text")
            return content
        except (httpx.HTTPStatusError, HTTPError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else exc.code
            if status not in (408, 429) and not 500 <= status <= 599:
                raise
            delays = rate_delays if status in (429, 503) else JUDGE_RETRY_DELAYS
            if attempt >= len(delays):
                raise
            delay = delays[attempt]
            resp_headers = exc.response.headers if isinstance(exc, httpx.HTTPStatusError) else exc.headers
            retry_after = _parse_retry_after(resp_headers) if status in (429, 503) else None
            if retry_after is not None:
                delay = max(delay, retry_after) if not zeroed else retry_after
        except (httpx.RequestError, URLError, TimeoutError, EmptyJudgeResponse, json.JSONDecodeError):
            if attempt >= len(JUDGE_RETRY_DELAYS):
                raise
            delay = JUDGE_RETRY_DELAYS[attempt]
        if delay:
            sleep(delay)
    raise AssertionError("unreachable retry loop")


def remove_self_evaluation(text):
    """Apply QED-Nano's evaluation-heading cleanup to a candidate solution."""
    pattern = r"(?ms)^#+\s*[*\s]*(?:(?:Self|Final)\s*[*\s]*){0,2}Evaluation\b.*$"
    return re.sub(pattern, "", text).strip()


def _boxed_matches(text):
    """Find non-overlapping boxed/fbox values using balanced braces."""
    matches = []
    pos = 0
    while match := re.search(r"(?:boxed|fbox)\{", text[pos:]):
        start = pos + match.start()
        inner = pos + match.end()
        depth = 1
        for i in range(inner, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                matches.append((start, i + 1, text[inner:i]))
                pos = i + 1
                break
        else:
            pos = inner
    return matches


def _remove_inner_boxed(text):
    matches = _boxed_matches(text)
    for start, end, value in reversed(matches):
        if start > 0 and text[start - 1] == "\\":
            text = text[:start - 1] + _remove_inner_boxed(value) + text[end:]
    return text


def find_last_boxed_content(text):
    """QED-Nano extraction: combine boxes on the last line, unwrapping inner boxes."""
    matches = _boxed_matches(text)
    if not matches:
        return None
    if len(matches) > 1:
        for line in reversed(text.split("\n")):
            same_line = _boxed_matches(line)
            if same_line:
                return ",".join(_remove_inner_boxed(value) for _, _, value in same_line)
    return _remove_inner_boxed(matches[-1][2])


def parse_answer_verdict(text):
    """Accept a complete final verdict, never a box left inside the judge's analysis."""
    in_thinking = False
    verdict_start = 0
    for tag in re.finditer(r"</?thinking>", text, re.IGNORECASE):
        closing = tag.group().startswith("</")
        if closing != in_thinking:
            raise ValueError("Judge returned malformed thinking tags")
        in_thinking = not closing
        if closing:
            verdict_start = tag.end()
    if in_thinking:
        raise ValueError("Judge returned unclosed thinking tags")
    verdict = text[verdict_start:]
    # Check every explicit box command, including nested boxes. An unfinished
    # trailing box must not cause the previous valid box to become the verdict.
    for command in re.finditer(r"\\(?:boxed|fbox)\b", verdict):
        opening = command.end()
        if opening >= len(verdict) or verdict[opening] != "{":
            raise ValueError("Judge returned an unfinished boxed verdict")
        depth = 1
        for char in verdict[opening + 1:]:
            depth += (char == "{") - (char == "}")
            if depth == 0:
                break
        else:
            raise ValueError("Judge returned an unfinished boxed verdict")
    matches = _boxed_matches(verdict)
    boxed = _remove_inner_boxed(matches[-1][2]).strip().lower() if matches else None
    if boxed not in {"correct", "incorrect"}:
        raise ValueError("Judge must return a final boxed Correct or Incorrect verdict")
    return boxed == "correct"


def parse_proof_points(text):
    # The user-requested prompt contract specifies the first tag. QED-Nano's current
    # extract_html implementation instead chooses the last tag when several are present.
    match = re.search(r"<points(?:\s[^>]*)?>(.*?)</points>", text, re.DOTALL)
    points = re.fullmatch(r"\s*([0167])\s+out\s+of\s+7\s*", match.group(1), re.IGNORECASE) if match else None
    if points is None:
        raise ValueError("Judge must return a first <points>N out of 7</points> with N in 0, 1, 6, 7")
    return int(points.group(1))


def output_tokens(agent):
    """Harbor TrialResult.agent_result is an AgentContext, with n_output_tokens."""
    usage = agent["result"].get("agent_result") or {}
    count = usage.get("n_output_tokens")
    if count is None:
        return None
    if type(count) is not int or count < 0:
        raise ValueError(f"Invalid n_output_tokens in {agent['trial']}")
    return count


def validate_k(k):
    if type(k) is not int or k < 2:
        raise ValueError("k must be an integer >= 2")


def pass_estimate(n, correct, k):
    """Unbiased pass@k over all k-sized subsets of n independent samples."""
    validate_k(k)
    if n < k:
        return None
    return 1 - (comb(n - correct, k) / comb(n, k) if n - correct >= k else 0)


def compare_binary(teams, k=4):
    """Compare N=1 independent runs and N=k teams, grouped by dataset task ID.

    `paired` restricts aggregates to tasks that have both >= k solos and at least one
    N=k team, avoiding survivorship bias when failed runs are excluded.
    """
    validate_k(k)
    tasks = {}
    skipped_sizes: Counter[str] = Counter()
    for team in teams:
        task = tasks.setdefault(team["task_id"], {"solo": [], "teams": [],
                                                   "level": team.get("level")})
        if task["level"] != team.get("level"):
            raise ValueError(f"Inconsistent difficulty for {team['task_id']}")
        if team["n"] == 1:
            task["solo"].append({**team["agents"][0], "run": team["run"], "swarm": team["swarm"]})
        elif team["n"] == k:
            task["teams"].append(team)
        else:
            skipped_sizes[str(team["n"])] += 1
    results = []
    for task_id, data in sorted(tasks.items()):
        solo = sorted(data["solo"], key=lambda a: (a["run"], a["swarm"], a["agent"]))
        chosen = solo[:k] if len(solo) >= k else []
        winner = majority([a["answer"] for a in chosen])
        votes = [a["correct"] for a in chosen if a["answer"] == winner] if winner else []
        solo_conflict = len(set(votes)) > 1
        indep_maj = None if (not chosen or solo_conflict) else (votes[0] if votes else 0)
        tokens = [a["output_tokens"] for a in solo if a["output_tokens"] is not None]
        task_teams = data["teams"]
        totals = [sum(a["output_tokens"] for a in t["agents"])
                  for t in task_teams if all(a["output_tokens"] is not None for a in t["agents"])]
        team_maj_vals = [t["maj_at_n"] for t in task_teams if t["maj_at_n"] is not None]
        results.append({"task_id": task_id, "level": data["level"],
            "solo": {"n": len(solo), "pass_at_1": summary(a["correct"] for a in solo)["mean"],
                     "pass_at_k": pass_estimate(len(solo), sum(a["correct"] for a in solo), k),
                     "indep_maj_at_k": indep_maj,
                     "grade_conflict": solo_conflict,
                     "majority_runs": [a["run"] for a in chosen],
                     "mean_output_tokens": summary(tokens)},
            "team": {"n_runs": len(task_teams), "maj_at_k": summary(team_maj_vals),
                     "pass_at_k": summary(max(a["correct"] for a in t["agents"]) for t in task_teams),
                     "mean_output_tokens": summary(totals)}})

    def aggregate(group):
        def average(values):
            return summary(v for v in values if v is not None)
        return {"solo_pass_at_1": average(t["solo"]["pass_at_1"] for t in group),
                "indep_pass_at_k": average(t["solo"]["pass_at_k"] for t in group),
                "indep_maj_at_k": average(t["solo"]["indep_maj_at_k"] for t in group),
                "team_maj_at_k": average(t["team"]["maj_at_k"]["mean"] for t in group),
                "team_pass_at_k": average(t["team"]["pass_at_k"]["mean"] for t in group),
                "solo_mean_output_tokens": average(t["solo"]["mean_output_tokens"]["mean"] for t in group),
                "team_mean_output_tokens": average(t["team"]["mean_output_tokens"]["mean"] for t in group)}

    paired = [t for t in results if t["solo"]["n"] >= k and t["team"]["n_runs"] >= 1]
    has_levels = any(t["level"] is not None for t in results)
    return {
        "k": k,
        "tasks": results,
        "paired": aggregate(paired),
        "overall": aggregate(results),
        "paired_levels": (
            {str(level): aggregate([t for t in paired if t["level"] == level]) for level in range(1, 7)}
            if has_levels else {}
        ),
        "levels": (
            {str(level): aggregate([t for t in results if t["level"] == level]) for level in range(1, 7)}
            if has_levels else {}
        ),
        "skipped_team_sizes": dict(sorted(skipped_sizes.items())),
    }


def compare_proof(records, k=4):
    """Aggregate proof grades, using >=6/7 as the binary pass threshold.

    Skips non-`team` records (such as `proof` and `excluded`) and adds a `paired`
    headline summary over tasks with both >= k solos and at least one N=k team.
    """
    validate_k(k)
    tasks = {}
    skipped_sizes: Counter[str] = Counter()
    for row in records:
        if row.get("type") != "team":
            continue
        data = tasks.setdefault(row["task_id"], {"solo": [], "teams": []})
        if row["n"] == k:
            data["teams"].append(row)
        elif row["n"] == 1:
            data["solo"].append(row)
        else:
            skipped_sizes[str(row["n"])] += 1
    out = []
    for task, data in sorted(tasks.items()):
        solo, task_teams = data["solo"], data["teams"]
        values = [r["mean"] for r in solo]
        tokens = [r["output_tokens"] for r in solo if r["output_tokens"] is not None]
        team_tokens = [r["output_tokens"] for r in task_teams if r["output_tokens"] is not None]
        expected_max = None
        if len(values) >= k:
            denominator = comb(len(values), k)
            expected_max = 100 / 7 * sum(value * (comb(i, k - 1) / denominator)
                                         for i, value in enumerate(sorted(values)) if i >= k - 1)
        out.append({"type": "comparison", "task_id": task, "k": k,
                    "solo": {"n": len(values),
                             "pass_at_1_percent_of_7": summary(100 * v / 7 for v in values),
                             "pass_at_k_ge_6": pass_estimate(len(values), sum(v >= 6 for v in values), k),
                             "expected_max_at_k_percent_of_7": expected_max,
                             "max_observed_percent_of_7": max(values) * 100 / 7 if values else None,
                             "mean_output_tokens": summary(tokens)},
                    "team": {"n_runs": len(task_teams),
                             "mean_percent_of_7": summary(r["mean_percent_of_7"] for r in task_teams),
                             "max_percent_of_7": summary(r["max_percent_of_7"] for r in task_teams),
                             "consensus_percent_of_7": summary(r["consensus_percent_of_7"] for r in task_teams
                                                               if r["consensus_percent_of_7"] is not None),
                             "pass_at_k_ge_6": summary(int(r["max"] >= 6) for r in task_teams),
                             "mean_output_tokens": summary(team_tokens)}})

    def aggregate(group):
        def average(values):
            return summary(v for v in values if v is not None)
        return {
            "solo_pass_at_1_percent_of_7": average(r["solo"]["pass_at_1_percent_of_7"]["mean"] for r in group),
            "solo_pass_at_k_ge_6": average(r["solo"]["pass_at_k_ge_6"] for r in group),
            "solo_expected_max_at_k_percent_of_7": average(r["solo"]["expected_max_at_k_percent_of_7"] for r in group),
            "solo_max_observed_percent_of_7": average(r["solo"]["max_observed_percent_of_7"] for r in group),
            "team_mean_percent_of_7": average(r["team"]["mean_percent_of_7"]["mean"] for r in group),
            "team_max_percent_of_7": average(r["team"]["max_percent_of_7"]["mean"] for r in group),
            "team_consensus_percent_of_7": average(r["team"]["consensus_percent_of_7"]["mean"] for r in group),
            "team_pass_at_k_ge_6": average(r["team"]["pass_at_k_ge_6"]["mean"] for r in group),
            "solo_mean_output_tokens": average(r["solo"]["mean_output_tokens"]["mean"] for r in group),
            "team_mean_output_tokens": average(r["team"]["mean_output_tokens"]["mean"] for r in group),
        }

    paired = [r for r in out if r["solo"]["n"] >= k and r["team"]["n_runs"] >= 1]
    out.append({
        "type": "comparison_summary",
        "k": k,
        **aggregate(out),
        "paired": aggregate(paired),
        "skipped_team_sizes": dict(sorted(skipped_sizes.items())),
    })
    return out
