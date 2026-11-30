"""What a worker's `harness: harbor` agents share: one `Resources` (the vendored resources; the
board's and world's sockets and proxies run on this host, each agent's Trial is bound to them),
the vendored tool bundle, the task downloaded once, and on hf-sandbox a thread pool sized for
every sandbox call. Prepared at the worker's first Trial start; a failed attempt is retried by
the next one. The worker stops the resources when it exits. On docker and podman the setup also
pulls Harbor's egress probe image, once (legion.harbor.envs.pull_probe_image).

With LEGION_RESULTS_DIR set (a Slurm worker: `<run dir>/results`, on the shared disk), what a run
is graded on outlives the worker's WORK_ROOT (node-local): each ended Trial's `result.json`,
`config.json`, `agent/trajectory.json` and `verifier/` (a multi-step Trial's under
`steps/<name>/`) go to `<dir>/<swarm>/<agent>/trials/<trial>/` (adapters/harbor.py) and the
resources' exports, at exit, to `<dir>/<swarm>/<worker id>/resources/`. Whatever leaves the
machine (a closed Trial in the agent's synced harness home, the exports pushed to
`<swarm>/_workers/<worker id>/resources/` in the bucket after a drain) is read without following
links and written with every secret the worker holds replaced (secret_values, scrub). Each worker launch also keeps an `IncarnationRecord`
there (and in a local run's `agents/_harbor/`), which legion.results reads. Local board SQLite
checkpoints are an exception: they contain unscrubbed posts and credential hashes.

Each agent is added to the resources as its Trial starts and removed when it leaves (another
worker of the type, a spawned agent and a re-assigned one alike), and the resources' events for
an agent (the board's mentions) go to `emit(agent, event)`, which the worker forwards as the
agent's `resource` event. A resource with a `controller` attribute (resources.spawn) gets
`controller`, the worker's call to the controller as one of its agents (that agent's token).
The gateway (resources.gateway) gets `world` and `board` (resources.world and
resources.message_board, when there are) and `capped`, the worker's check whether an agent's
cost reached its cap; its `usage` events are the agent's usage (worker/main.py).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.utils.env import is_sensitive_env_key
from huggingface_hub import get_token

from legion.git_bundle import BUNDLE, TASK_MANIFEST, copy_checked_bundle
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.harbor.results import write_json
from legion.models import TypeSpec
from legion.redact import (
    MIN_SECRET,
    REDACTED,
    Scrubber,
    copy_scrubbed,
    safe_file,
    write_scrubbed,
)
from legion.secrets_file import exposed, file_secrets, secret_env
from legion.selector_config import WORKSPACE

log = logging.getLogger(__name__)

RESULTS_ENV = "LEGION_RESULTS_DIR"
# what a Trial is graded on and its ATIF trajectory (Harbor writes agent/trajectory.json when the
# agent phase ends); Harbor 0.27.0 moves a multi-step Trial's files under steps/<name>/
TRIAL_RESULTS = ("result.json", "config.json", "agent/trajectory.json", "verifier",
                 "steps/*/agent/trajectory.json", "steps/*/verifier")
# what `harbor view` shows of a Trial, kept in the agent's synced harness home (the bucket)
TRIAL_VIEW = (*TRIAL_RESULTS, "artifacts", "steps/*/artifacts")
EXPORT_PUSH_TIMEOUT = 120.0  # s the resources' exports may take to reach the bucket at exit
TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
# attributes of a resource provider (or of Resources) that hold credentials, and nested keys of
# theirs that do; names of ids, envs and names are not credentials
SECRET_ATTR = re.compile(r"token|secret|key|invite|credential|password", re.IGNORECASE)
NOT_SECRET_ATTR = re.compile(r"(_ids?|_env|_names?|_url)$", re.IGNORECASE)


def _templated(value: str, env: Mapping[str, str]) -> set[str]:
    """The values `${NAME}` and `${NAME:-default}` in `value` stand for: NAME's in `env`, and the
    default written there."""
    out = set()
    for name, default in TEMPLATE.findall(value or ""):
        out |= {env.get(name, ""), default}
    return out


def secret_values(*envs: Mapping[str, str], names: Iterable[str] = (),
                  values: Iterable[str] = ()) -> set[str]:
    """What a file that leaves the machine must not contain: in `envs` and the worker's own env,
    the value of every secret-looking name (Harbor's `is_sensitive_env_key`: KEY, SECRET, TOKEN,
    PASSWORD, CREDENTIAL, AUTH) or name in `names`, and what a `${NAME}` (or its `:-default`) in
    such a value stands for; every value of the worker's secrets file, whatever its name
    (BOARD_INVITE); the Hub token huggingface_hub would use; and `values`. A value under a
    non-secret name is not one, even when it names a variable (`http://${CTL_HOST}:7860`)."""
    keep, env = set(names), secret_env()
    found = set(file_secrets().values()) | set(values)
    with suppress(Exception):  # no token configured, or an unreadable token file
        found.add(get_token() or "")
    for source in (*envs, env):
        for k, v in source.items():
            if not isinstance(v, str) or not v:
                continue
            if k in keep or is_sensitive_env_key(k):
                found.add(v)
                found |= _templated(v, env)
            else:  # under a plain name, only what a secret-named `${NAME:-default}` stands for
                for name, default in TEMPLATE.findall(v):
                    if name in keep or is_sensitive_env_key(name):
                        found |= {env.get(name, ""), default}
    return {v for v in found if isinstance(v, str) and len(v) >= MIN_SECRET
            and not TEMPLATE.fullmatch(v)}


def _envs(*objects: Any) -> list[Mapping[str, str]]:
    """The `env` of each object (an agent, verifier or environment config) that has one."""
    return [e for o in objects if isinstance(e := getattr(o, "env", None), Mapping)]


def trial_secrets(trial: Any, values: Iterable[str] = ()) -> set[str]:
    """secret_values() of a Harbor Trial, from the sources Harbor's own Trial._scrub_jobs_dir
    reads and more: the env of its config's agent and user agent (their model keys under
    whatever name), verifier and environment; the task's verifier env and its verifier
    environment's, also those of each step; the agent's extra env and its MCP header secrets
    (resolved with the worker's secrets file exposed). `trial` may be a TrialConfig."""
    config = getattr(trial, "config", trial)
    agents = [a for a in (config.agent, getattr(config, "user_agent", None)) if a is not None]
    envs = _envs(*agents, config.verifier, config.environment)
    task = getattr(getattr(trial, "task", None), "config", None)
    for verifier in [getattr(task, "verifier", None),
                     *(getattr(step, "verifier", None) for step in getattr(task, "steps", None)
                       or [])]:
        envs += _envs(verifier, getattr(verifier, "environment", None))
    envs += _envs(getattr(task, "environment", None))
    extra = set(values)
    for runner in (getattr(trial, "agent", None), getattr(trial, "user_agent", None)):
        if runner is None:
            continue
        if isinstance(extra_env := getattr(runner, "extra_env", None), Mapping):
            envs.append(extra_env)
        with exposed(), suppress(Exception):  # a Trial (or a fake) without MCP headers
            extra |= set(runner.mcp_header_env.secrets)
    with suppress(Exception):  # a simulated user's bridge, when the Trial has one
        if isinstance(bridge_env := trial.bridge.env(), Mapping):
            envs.append(bridge_env)
    keys = [a.model_api_key_name for a in agents if a.model_api_key_name]
    return secret_values(*envs, names=keys, values=extra)


def resource_secrets(resources: Any) -> set[str]:
    """A worker's Resources' own secrets and its providers' credentials (provider_secrets)."""
    if resources is None:
        return set()
    objects = [resources, *getattr(resources, "providers", {}).values()]
    return set(getattr(resources, "secrets", None) or ()) | provider_secrets(*objects)


def provider_secrets(*objects: Any) -> set[str]:
    """The credentials resource providers hold: under each credential-named attribute (a board's
    operator token and agents' `credentials`, a world's and the gateway's `tokens`), a string,
    the strings in a list or set, a mapping's string values (never its keys: they are agent
    names), and in a nested mapping only what sits under a credential-named key (a credential's
    `token`, not its `identity`)."""
    found: set[str] = set()

    def take(value: Any, depth: int = 0) -> None:
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, list | tuple | set | frozenset):
            found.update(v for v in value if isinstance(v, str))
        elif isinstance(value, Mapping) and depth < 3:
            for v in value.values():
                if isinstance(v, str):
                    found.add(v)
                elif isinstance(v, Mapping):  # {agent: {"identity": ..., "token": ...}}
                    for kk, vv in v.items():
                        if isinstance(kk, str) and SECRET_ATTR.search(kk) and \
                                not NOT_SECRET_ATTR.search(kk):
                            take(vv, depth + 1)

    for obj in objects:
        for name, value in (vars(obj) if hasattr(obj, "__dict__") else {}).items():
            if SECRET_ATTR.search(name) and not NOT_SECRET_ATTR.search(name):
                take(value)
    return {v for v in found if len(v) >= MIN_SECRET}


def workspace_dump(path: str | Path, keep: Iterable[str] = ()) -> bool:
    """Whether `path`, a file's path relative to its Trial, is in Harbor's copy of the task's
    /workspace: the Trial's `artifacts/workspace/` or a step's
    (`steps/<name>/artifacts/workspace/`), which neither the bucket nor `legion export` keeps. A
    coding task's checkout there, with its build trees (Cargo's target/, node_modules/), can be
    gigabytes, and the repo itself is `local_repo`'s program.tar. Not for a file at or under one
    of `keep` (legion.selector_config.workspace_artifacts), compared as the selector reads it:
    with the file's Trial path, and with its path in its step."""
    rel = Path(path).as_posix()
    found = WORKSPACE.fullmatch(rel)
    if found is None:
        return False
    return not any(p == k or p.startswith(f"{k.rstrip('/')}/")
                   for k in keep for p in (rel, found.group(2)))


def keep_redacted(src: Path, dest: Path, names: Iterable[str],
                  secrets: Iterable[str] | list[bytes],
                  skip: Callable[[Path], bool] | None = None) -> None:
    """keep_results() for files that leave the machine: legion.redact.copy_scrubbed (no links,
    every file scrubbed, one too large to scrub dropped), without the files `skip` names."""
    copy_scrubbed(src, dest, names, secrets, skip=skip)


def redact_env(config: dict) -> dict:
    """A dumped TrialConfig with every secret env value (secret-looking name, or an agent's
    model key) replaced by REDACTED, unless it is a bare `${NAME}` template; so Harbor's
    masks, and a `${NAME:-default}`'s literal, never leave."""
    keys = {(config.get(a) or {}).get("model_api_key_name") for a in ("agent", "user_agent")}
    for part in ("agent", "verifier", "environment", "user_agent"):
        env = (config.get(part) or {}).get("env")
        if isinstance(env, dict):
            for k, v in env.items():
                bare = isinstance(v, str) and (m := TEMPLATE.fullmatch(v)) and not m.group(2)
                if v and (k in keys or is_sensitive_env_key(k)) and not bare:
                    env[k] = REDACTED
    return config


def results_dir() -> Path | None:
    """`$LEGION_RESULTS_DIR/<swarm>`, where results outlive the worker; None when unset."""
    root = os.environ.get(RESULTS_ENV)
    return Path(root) / os.environ.get("SWARM", "swarm") if root else None


def keep_results(src: Path, dest: Path, names: Iterable[str]) -> None:
    """Copy `names` (files or folders, relative to `src`; `*` matches one level) from `src` to the
    same places under `dest`, links as links, missing ones skipped. A failure is logged: a run
    without its copy is still a run."""
    try:
        for name in names:
            for path in sorted(src.glob(name)) if "*" in name else [src / name]:
                target = dest / path.relative_to(src)
                if path.is_dir() and not path.is_symlink():
                    shutil.copytree(path, target, symlinks=True, dirs_exist_ok=True)
                elif path.exists() or path.is_symlink():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target, follow_symlinks=False)
    except OSError as e:
        log.warning("results of %s not kept in %s: %s", src, dest, e)


class IncarnationRecord:
    """`<folder>/<incarnation>.json`, one per worker launch: its Slurm job, host, start, the
    agents placed on it and, once it exits through `Worker.run`, `ended_at` and `exit` (drained
    or preempted). A record without an exit is a worker that was killed or lost; two records of
    one worker are a relaunch, whose Trials reuse their names (huggingface/legion#121). The
    folder is `<results dir>/_workers/<worker id>` on Slurm, `<WORK_ROOT>/_harbor/_workers/
    <worker id>` locally (legion.results). A failed write is logged: a run without its record
    is still a run."""

    def __init__(self, folder: Path | None, worker: str, incarnation: str | None) -> None:
        self.path = folder / f"{incarnation}.json" if folder is not None and incarnation else None
        self.doc: dict[str, Any] = {
            "worker": worker, "job_id": os.environ.get("SLURM_JOB_ID"),
            "host": socket.gethostname(), "started_at": datetime.now(UTC).isoformat(),
            "ended_at": None, "exit": None, "exit_reason": None, "agents": []}

    def write(self, agents: Iterable[str] = (), exit: str | None = None,
              *, exit_reason: str | None = None, preempt_reason: str | None = None) -> None:
        if self.path is None:
            return
        self.doc["agents"] = sorted(set(self.doc["agents"]) | set(agents))
        reason = exit_reason or preempt_reason
        if reason is not None and self.doc["exit_reason"] is None:
            self.doc.update(exit_reason=reason, exit_requested_at=datetime.now(UTC).isoformat())
        if preempt_reason is not None and self.doc.get("preempt_reason") is None:
            self.doc.update(preempt_reason=preempt_reason, preempt_requested_at=datetime.now(UTC).isoformat())
        if exit is not None:
            self.doc.update(exit=exit, ended_at=datetime.now(UTC).isoformat())
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.path, self.doc)
        except OSError as e:
            log.warning("incarnation record %s not written: %s", self.path, e)


class HarborHost:
    def __init__(self, root: Path, emit: Callable[[str, dict], None] | None = None,
                 folders: Callable[[str], Awaitable[Path]] | None = None,
                 controller: Callable[[str, str, dict], Awaitable[Any]] | None = None,
                 capped: Callable[[str], bool] | None = None,
                 repo_checkpoint: RepoCheckpoint | None = None,
                 board_checkpoint: RepoCheckpoint | None = None,
                 snapshot_checkpoint: RepoCheckpoint | None = None) -> None:
        self.root = Path(root)  # bundle, sources, resource state and exports
        self.emit = emit  # (agent, {"resource", "kind", "data"}): a resource's event
        # version -> the run's tools and resources folders unpacked here (ToolsManager.folder)
        self.folders = folders
        # the worker's controller_call(agent, entry, args): a call as that agent (its own token)
        self.controller = controller
        self.capped = capped  # the worker's: an agent's cost reached loop.while.agent_usd
        self.repo_checkpoint = repo_checkpoint
        self.board_checkpoint = board_checkpoint
        self.snapshot_checkpoint = snapshot_checkpoint
        self.snapshot_files: set[str] = set()
        self.resources: Any = None  # legion.harbor Resources, started; None until prepared
        self.bundle: Any = None  # the vendored ToolBundle; None: the run has no tools
        self.task_path: Path | None = None  # the pinned task, downloaded for every agent here
        # every secret a Trial on this worker held (agents' resource tokens, rotated gateway
        # tokens): a kept file of one agent must not hold another's (secrets())
        self.held: set[str] = set()
        self.task_paths: dict[str, Path] = {}  # or one task per agent (sources.pin_tasks)
        self._prepared: asyncio.Task | None = None
        self._probe_pull: asyncio.Task | None = None  # pull_probe_image, once per worker

    async def prepare(self, spec: TypeSpec) -> None:
        """Once per worker; concurrent Trial starts wait for the same attempt."""
        t = self._prepared
        if t is None or (t.done() and (t.cancelled() or t.exception() is not None)):
            t = self._prepared = asyncio.create_task(self._prepare(spec), name="harbor-host")
        await asyncio.shield(t)

    async def _prepare(self, spec: TypeSpec) -> None:
        from harbor.models.task.id import GitTaskId

        from legion.harbor import sources
        from legion.harbor.envs import pull_probe_image
        from legion.harbor.resources import Resources, for_backend
        from legion.harbor.spec import Spec
        from legion.harbor.tools.bundle import build_tool_bundle

        h = spec.harbor
        config = Spec.model_validate(h.config)
        if h.folders and self.folders is not None:  # shipped by `legion launch`, not the paths
            d = await self.folders(h.folders)
            config.tools_dir, config.resources_dir = d / "tools", d / "resources"
        if self._probe_pull is None:  # alongside the downloads below; never raises
            self._probe_pull = asyncio.create_task(
                pull_probe_image(config.environment.backend), name="egress-probe-pull")
        if config.environment.backend == "hf-sandbox":
            # every sandbox call runs in a thread (asyncio.to_thread); the default pool has
            # about 6 on 2 vCPUs, so N agents' commands would queue behind each other
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(
                2 * spec.agents_per_worker + 8, thread_name_prefix="harbor"))
        self.root.mkdir(parents=True, exist_ok=True)
        if h.tools_sha256 and self.bundle is None:
            bundle = await asyncio.to_thread(build_tool_bundle, config.tools_dir, config.tools,
                                             self.root / "tools.tar.gz")
            if bundle.sha256 != h.tools_sha256:
                raise RuntimeError(f"the tools built here ({bundle.sha256[:12]}) are not the "
                                   f"run's ({h.tools_sha256[:12]}): {config.tools_dir} differs")
            self.bundle = bundle
        if per_agent := h.task.get("tasks"):  # each Trial gets only its own (adapters/harbor.py)
            if not self.task_paths:
                tasks = [sources.ResolvedTask(GitTaskId.model_validate(t), h.task["registry_commit"],
                                              h.task["dataset"]) for t in per_agent.values()]
                paths = await sources.download_tasks(tasks, self.root / "sources")
                self.task_paths = dict(zip(per_agent, paths, strict=True))
        elif self.task_path is None:
            task = sources.ResolvedTask(GitTaskId.model_validate(h.task["task"]),
                                        h.task["registry_commit"], h.task["dataset"])
            self.task_path = await sources.download_task(task, self.root / "sources")
        if self.resources is None:
            name = spec.resolved_model.inference.key_env if spec.resolved_model else None
            key = secret_env().get(name) if name else None
            # a resource without the add hook gets the type's roster, as the upstream launcher
            # gives it; one with it is told each agent placed here (adapters/harbor.py)
            options = for_backend(h.resources, config.environment.backend)
            if ("local_repo" in options and self.repo_checkpoint is not None
                    and self.repo_checkpoint.identity is None):
                raise ValueError("Durable local_repo needs LEGION_RUN_ID; use legion launch or set "
                                 "a stable run ID on manually started workers")
            with exposed():  # the plugins read their tokens (token_env) from os.environ
                resources = Resources(
                    config.resources_dir, options, run_dir=self.root,
                    agents=[name for name, role in h.roster.items() if role == h.role],
                    secrets=[key] if key else [],
                    required=self.bundle.manifest["requires"] if self.bundle else (),
                    incremental=True)
            for provider in resources.providers.values():
                if hasattr(provider, "controller"):  # resources.spawn: calls as one agent
                    provider.controller = self.controller
                if hasattr(provider, "capped"):  # resources.gateway
                    provider.world = resources.providers.get("world")
                    provider.board = resources.providers.get("message_board")
                    provider.git = resources.providers.get("local_repo")
                    if self.capped is not None:
                        provider.capped = self.capped
            if (repository := resources.providers.get("local_repo")) is not None:
                repository.checkpoint_store = self.repo_checkpoint
            if ((board := resources.providers.get("message_board")) is not None
                    and not board.options.space_id and not board.options.url):
                board.checkpoint_store = self.board_checkpoint
                if self.board_checkpoint is None and self.repo_checkpoint is not None:
                    log.warning("Local board checkpointing needs LEGION_RUN_ID; use legion launch")
            try:
                await resources.start()
            except BaseException:
                await resources.finish()
                raise
            if self.emit is not None:
                resources.watch(self.emit)
            for w in resources.watchers:  # a resource that dies is logged; its binds stay
                w.add_done_callback(lambda t: t.cancelled() or log.error("%s", t.exception()))
            self.resources = resources
        if (config.snapshot_interval_s is not None or "local_repo" in h.resources) and not per_agent:
            self.snapshot_files = {f"resources/{BUNDLE}", f"resources/{TASK_MANIFEST}"}
            try:
                manifest = self.root / "resources" / TASK_MANIFEST
                manifest.parent.mkdir(parents=True, exist_ok=True)
                write_json(manifest, h.task)
            except OSError as exc:
                log.warning("Snapshot task metadata not recorded (%s)", type(exc).__name__)
        await asyncio.shield(self._probe_pull)  # the image is there for the first Trial's probe

    async def checkpoint_board(self, timeout: float) -> None:
        if self.resources is not None and (board := self.resources.providers.get("message_board")):
            await board.checkpoint(timeout=timeout)

    async def close(self, store: Any = None, prefix: str = "") -> None:
        """Export and stop the resources (the worker exits); the exports go to the results
        dir too, when there is one, and with a bucket `store` to `<prefix>/resources/...`
        (the worker's `<swarm>/_workers/<worker id>`), every secret value replaced."""
        for task in (self._prepared, self._probe_pull):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if self.resources is not None:
            await self.resources.finish()
            if (results := results_dir()) is not None:
                worker = os.environ.get("WORKER_ID", "worker")
                await asyncio.to_thread(keep_results, self.root, results / worker,
                                        ["resources"])
            if store is not None:
                try:
                    await asyncio.wait_for(asyncio.to_thread(self._push_exports, store, prefix),
                                           EXPORT_PUSH_TIMEOUT)
                except Exception as e:  # noqa: BLE001 - the worker must still exit
                    log.warning("resource exports not pushed to the bucket: %s",
                                type(e).__name__)

    def remember(self, secrets: Iterable[str]) -> None:
        """Add a Trial's secrets (trial_secrets, as it starts) to what secrets() returns."""
        self.held |= set(secrets)

    def secrets(self) -> set[str]:
        """Every secret this worker holds: the Trials' (remember), the resources'
        (resource_secrets), and the worker's (secret_values)."""
        return secret_values(values=self.held | resource_secrets(self.resources))

    def _push_exports(self, store: Any, prefix: str) -> None:
        """Each file a resource's export recorded (Resources.finish: the board's board.jsonl and
        channels.json), if it is a regular file under `<root>/resources` (safe_file), scrubbed of
        secrets(). The bucket store handles upload retries."""
        files = {path for record in self.resources.records.values()
                 for path in (record.get("artifacts") or {}).values()}
        files.update(self.snapshot_files)
        base, found = self.root / "resources", []
        if base.is_symlink():
            return
        for name in sorted(files):
            rel = Path(name)
            if rel.parts[:1] == ("resources",) and len(rel.parts) > 1 and (
                    file := safe_file(base, Path(*rel.parts[1:]))):
                found.append((rel, file))
        if not found:
            return
        scrubber = Scrubber.of(self.secrets())
        with tempfile.TemporaryDirectory() as tmp:
            staged = []
            for rel, file in found:
                try:
                    if rel.as_posix() == f"resources/{BUNDLE}":
                        copy_checked_bundle(file, Path(tmp) / rel, scrubber)
                    else:
                        write_scrubbed(Path(tmp) / rel, file, scrubber)
                except (OSError, ValueError, subprocess.SubprocessError) as e:
                    log.warning("Resource export %s omitted (%s)", rel, type(e).__name__)
                    continue
                base_key = prefix.strip("/")
                staged.append((Path(tmp) / rel, f"{base_key}/{rel.as_posix()}"
                               if base_key else rel.as_posix()))
            if not staged:  # every export was too large to scrub
                return
            store.upload(staged)
