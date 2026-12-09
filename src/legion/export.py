"""`legion export`: finished runs as a Harbor jobs folder, which `harbor view` shows (docs/export.md).

One Harbor job per run (a sweep attempt), one Harbor trial folder per agent Trial:

    <out>/<job>/config.json, result.json         Harbor's JobConfig and JobResult
    <out>/<job>/<trial>/result.json, config.json  Harbor's TrialResult and TrialConfig
    <out>/<job>/<trial>/agent/trajectory.json     ATIF; agent/pi/sessions/ (raw, latest Trial)
    <out>/<job>/<trial>/verifier/, artifacts/     as Harbor wrote them (or under steps/<name>/),
                                                  without artifacts/workspace/ (workspace_dump)
    <out>/<job>/<trial>/artifacts/legion/         run.json, prompts.md, events.jsonl, board.*
    <out>/<job>/latency.json                     the run's derived latency (legion.latency)
    <out>/<job>/latency.jsonl                    every agent's summary for it, one after another
    <out>/index.jsonl                             one row per agent Trial (or per empty run)

A run is read from its bucket folder (`hf://buckets/<ns>/<name>/<swarm>`, a glob allowed in
<swarm>), a local copy of one, a Slurm run directory or sweep attempt (legion.results), or a sweep
root (its rows.jsonl names every attempt and its axes). A Slurm run or sweep attempt also gets its
bucket side (sessions, trajectories, board) from its bucket (`run_bucket`, `fetch_bucket_sides`):
the `bucket_id` of its staged experiment/spec.yaml, `${VAR}`s filled from its cluster.env then
run.env, else the BUCKET_ID those files set. One with neither (or `bucket_id: ""`), and a local
`.legion/` bundle, is read offline; a `bucket_id` that cannot be filled stops the export. A Trial kept before workers kept Harbor's files in
the bucket gets a TrialResult built from its summary and its trajectory converted from the Pi
sessions with Harbor's own converter.

Secrets: every file is written through one Secrets (legion.redact's Scrubber), which replaces
with `[redacted]` every form (as written, JSON-escaped, repr, URL-encoded, Harbor's mask) of each
known value, Harbor's masks anywhere, and Hub, OpenAI, Anthropic, GitHub and Slack token shapes,
also right after a JSON escape. Known values: every value of each `--secrets` file, whatever its
name; the exporting shell's secrets; and per run, the run dir's run.env, cluster.env and board.env
values under secret-looking names or names its spec gives secrets. Nothing is read through a
symlink or from outside the run. Each job is built in a staging folder, checked for anything the
scrub would replace, and only then moved into `out`.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from harbor.agents.installed.pi import Pi
from harbor.metrics.mean import Mean
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult, JobStats
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import ExceptionInfo, TrialResult
from harbor.utils.env import is_sensitive_env_key
from huggingface_hub import BucketFolder, HfApi

from legion import latency, results, token_accounting
from legion.buckets import bucket_url, resolve_bucket_id
from legion.harbor.config import HARNESSES
from legion.models import load_spec_yaml, selector_enabled
from legion.redact import (
    MIN_SECRET,
    Scrubber,
    TooLarge,
    max_bytes,
    open_regular,
    safe_file,
    safe_files,
    secret_forms,
)
from legion.registry import load
from legion.selector_config import from_run, from_types, workspace_artifacts
from legion.specrender import substitute
from legion.worker.harbor import redact_env, secret_values, workspace_dump
from legion.worker.sync import HubBucketStore, download_resilient, parse_bucket

log = logging.getLogger(__name__)

# a boundary before a token: not inside a word, but right after a JSON escape (\n, \r, \t) too
_B = rb"(?:(?<![A-Za-z0-9_])|(?<=\\[nrtbf]))"
# Token shapes replaced even when their value is not known: Hub, OpenAI and Anthropic keys,
# GitHub and Slack tokens (an `_` may be Markdown-escaped). A backslash is taken only right
# before an `_`, never before a quote or an escape letter, so JSON around a token stays valid
TOKEN_SHAPES = (
    _B + rb"hf\\?_[A-Za-z0-9]{30,}", _B + rb"sk-(?:ant-)?(?:\\?_|[A-Za-z0-9-]){20,}",
    _B + rb"gh[pousr]\\?_[A-Za-z0-9]{30,}", _B + rb"github\\?_pat\\?_(?:\\?_|[A-Za-z0-9]){30,}",
    _B + rb"xox[abprs]-[A-Za-z0-9-]{10,}")
# Harbor's mask of a secret (`redact_sensitive_value`: 4 characters, ****, 3 characters) anywhere:
# in escaped JSON, after `KEY=`, between single quotes (`=` may end a base64 value)
ANY_MASK = (rb"(?:(?<![A-Za-z0-9_+/.\-])|(?<=\\[nrtbf]))[A-Za-z0-9_+/.\-]{4}\*{4}"
            rb"[A-Za-z0-9_+/=.\-]{3}(?![A-Za-z0-9_+/=.\-])")
# a bucket's top-level folders that are not runs
NOT_RUNS = {"controller", "events", "snapshots"}
# a run's bucket files the export never needs (an agent's workdir mirror can be large)
SKIP = re.compile(r"(^|/)(workdir/|workdir\.base\.)")
# a sweep attempt still running or being set up (rows.jsonl `status`): not a result yet
UNSETTLED = {"pending", "preparing", "launching", "running", "draining"}  # legion.sweep phases
MARKDOWN = re.compile(r"([\\`*_\[\]<>#|~$])")  # escaped in board posts, shown as written
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # one path segment: a run, job or trial name
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
TRIAL = re.compile(r"(?:(.*)-)?t([0-9]+)")
ENV_FILES = ("run.env", "cluster.env", "board.env")
SECRET_NAME = re.compile(r"invite", re.IGNORECASE)  # secret names is_sensitive_env_key misses
STEPS = ("", "steps/*/")  # where a Trial's files are: its own folder, or each step's


def parse_env(path: Path, *, strict: bool) -> dict[str, str]:
    """NAME=value lines (an `export ` prefix, `#` comments, also after a value, and quoted values
    with `\\"` and `\\\\` escapes). Any other line raises when `strict`, else is skipped."""
    env = {}
    for n, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = re.sub(r"^export\s+", "", line).partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            if strict:
                raise ValueError(f"{path}:{n}: expected NAME=value")
            continue
        if value[:1] in ("'", '"'):
            quote, out, i = value[0], [], 1
            while i < len(value) and value[i] != quote:
                if quote == '"' and value[i] == "\\" and i + 1 < len(value):
                    i += 1
                out.append(value[i])
                i += 1
            value = "".join(out)
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        env[name] = value
    return env


def segment(name: str) -> str:
    """`name` as one safe path segment (letters, digits, `.`, `_`, `-`; nothing hidden)."""
    return UNSAFE.sub("-", str(name)).strip(".-") or "run"


def check_name(name: str) -> str:
    if not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError(f"not a run name: {name!r}")
    return name


@dataclass
class Source:
    """One run: where its files are (a Slurm run dir, a local copy of its bucket folder, both)."""

    name: str  # the swarm, which is a sweep attempt's directory name
    run_dir: Path | None = None
    bucket: Path | None = None
    spec: dict | None = None  # the compiled spec, from the controller's checkpoint
    axes: dict[str, str] = field(default_factory=dict)  # a sweep cell's (arm, problem, ...)
    selected: bool | None = None  # the sweep's selected attempt for its cell
    status: str | None = None  # the sweep's for this attempt (completed, running, preparing, ...)
    bucket_id: str = ""  # a Slurm run's BUCKET_ID ([namespace/]name): its bucket side is there
    namespace: str = ""  # its spec's namespace, which qualifies a bare bucket_id


class Secrets:
    """What the export must not write (module docstring). Immutable: a run's own secrets make a
    new one (`with_values`), so one run's never scan another's files."""

    def __init__(self, values: Iterable[str] = (), *, shell: bool = True) -> None:
        self.values = frozenset(secret_values(values=values) if shell else
                                {v for v in values if len(v) >= MIN_SECRET})
        self.scrubber = Scrubber(secret_forms(self.values), extra=[*TOKEN_SHAPES, ANY_MASK])

    @staticmethod
    def read(path: Path, *, every_value: bool, names: Iterable[str] = ()) -> set[str]:
        """An env file's values (parse_env): every one (a secrets file, where a line that is not
        NAME=value raises), else those under secret-looking names or in `names` (a run's env
        files, which may hold shell lines: those are skipped, the other lines still count). A
        missing or linked file raises."""
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path}: not a regular file")
        keep = set(names)
        return {v for k, v in parse_env(path, strict=every_value).items()
                if len(v) >= MIN_SECRET and (every_value or k in keep or is_sensitive_env_key(k)
                                             or SECRET_NAME.search(k))}

    def with_values(self, values: Iterable[str]) -> Secrets:
        new = set(values) - self.values
        return self if not new else Secrets(self.values | new, shell=False)

    def clean(self, data: bytes) -> bytes:
        return self.scrubber.sub(data)


def put(path: Path, data: bytes | str | Path, secrets: Secrets) -> None:
    """`data` (or a file, read in pieces) cleaned into `path`, never through a link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    try:
        with os.fdopen(fd, "wb") as out:
            if isinstance(data, Path):
                secrets.scrubber.stream(data, out)
            else:
                out.write(secrets.clean(data.encode() if isinstance(data, str) else data))
    except TooLarge:  # never kept unscrubbed, not even in part
        path.unlink(missing_ok=True)
        raise


def put_or_drop(path: Path, data: Path, secrets: Secrets) -> None:
    """put() of a file, which is left out (logged) when it is too large to scrub."""
    try:
        put(path, data, secrets)
    except TooLarge as e:
        log.warning("not exported: %s", e)


def copy_tree(src: Path, dest: Path, secrets: Secrets,
              skip: Callable[[Path], bool] | None = None) -> None:
    """Every regular file under `src` to the same place under `dest`, cleaned: never through a
    symlink at any level, never from outside `src` (legion.redact.safe_files), never one whose
    path relative to `src` `skip` names."""
    if src.is_symlink() or not src.is_dir():
        return
    for path in safe_files(src, ["."]):
        if skip is not None and skip(path.relative_to(src)):
            continue
        try:
            put(dest / path.relative_to(src), path, secrets)
        except TooLarge as e:  # dropped from the export
            log.warning("not exported: %s", e)


def safe_dir(root: Path, rel: str | Path) -> Path | None:
    """`root / rel` when it is a folder inside `root` with no symlink at any level."""
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts or root.is_symlink():
        return None
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            return None
    return path if path.is_dir() and path.resolve().is_relative_to(root.resolve()) else None


# what legion.results reads in a run dir: a local run's run.json, .legion/ and agents/ too
RUN_PARTS = ("results", "attempt.json", "experiment", "launch", "hosts", "run.json", ".legion",
             "agents", "events", "latency.json", *ENV_FILES)


def check_run_dir(run_dir: Path) -> None:
    """legion.results reads a run dir's files as they are: refuse one that has a symlink on its
    own path or anywhere among what it reads (RUN_PARTS), which could pull files from outside."""
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError(f"{run_dir}: not a run folder (a symlink, or missing)")
    for part in RUN_PARTS:
        path = run_dir / part
        if path.is_symlink():
            raise ValueError(f"{path}: a symlink, the run is not exported")
        if path.is_dir():
            for top, dirs, files in os.walk(path, followlinks=False):
                for entry in (*dirs, *files):
                    if (Path(top) / entry).is_symlink():
                        raise ValueError(f"{Path(top) / entry}: a symlink, the run is not exported")


def subdirs(folder: Path | None) -> list[Path]:
    """The real (not linked) subfolders of `folder`, by name."""
    if folder is None or folder.is_symlink() or not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.is_symlink())


def load_json(path: Path | None) -> Any:
    """A JSON file's content; None when it is missing, linked or unreadable."""
    if path is None or path.is_symlink() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        log.warning("%s: not readable JSON, left out", path)
        return None


# ---------------------------------------------------------------------------------- sources


def validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")


def parallel_map[T, U](fn: Callable[[T], U], items: Sequence[T], workers: int = 16) -> list[U]:
    """Run independent work concurrently, returning results in input order."""
    validate_workers(workers)
    if workers == 1 or len(items) <= 1:
        return [fn(item) for item in items]
    pool = ThreadPoolExecutor(max_workers=min(workers, len(items)))
    futures = []
    try:
        futures = [pool.submit(fn, item) for item in items]
        for future in as_completed(futures):
            future.result()  # notice errors without waiting for earlier work
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class Bucket:
    """One bucket, listed and downloaded through one client."""

    def __init__(self, url: str, token: str | None = None) -> None:
        self.bucket_id, prefix = parse_bucket(url)
        self.prefix = prefix.strip("/")
        self.store = HubBucketStore(f"hf://buckets/{self.bucket_id}", token=token)

    def runs(self, pattern: str) -> list[str]:
        """The run folders a glob names (top-level folders, not legion's own)."""
        listed = self.store.api.list_bucket_tree(self.bucket_id, recursive=False)
        names = sorted(f.path.strip("/") for f in listed if isinstance(f, BucketFolder))
        return [n for n in names if fnmatch.fnmatch(n, pattern) and n not in NOT_RUNS
                and NAME.fullmatch(n)]

    def fetch(self, name: str, cache: Path, *, threads: int | None = None,
              keep: Sequence[str] = ()) -> Source:
        """One run's bucket folder downloaded to `cache/<name>/` (without workdirs, nor Harbor's
        /workspace copy in its Trials but for the selector's files there: those of the compiled
        spec when the checkpoint has one, else `keep`), with its compiled spec from the
        controller's checkpoint."""
        check_name(name)
        if name in NOT_RUNS:
            raise ValueError(f"{name}: legion's own folder, not a run")
        local, files = cache / name, []
        spec = self.checkpoint_spec(name)
        keep = selector_workspace(spec) if spec is not None else list(keep)
        for remote in self.store.list(f"{name}/"):
            rel = Path(remote)
            if rel.is_absolute() or ".." in rel.parts or not remote.startswith(f"{name}/"):
                continue
            if SKIP.search(remote) or (
                    (inside := trial_path(rel)) is not None and workspace_dump(inside, keep)):
                continue
            files.append((remote, cache / rel))
        _, failed = download_resilient(self.store, files, threads=threads)
        if failed:
            log.warning("%s: %d files not downloaded", name, len(failed))
        return Source(name, bucket=local if local.is_dir() else None,
                      spec=spec if files else None)

    def checkpoint_spec(self, name: str) -> dict | None:
        """The run's compiled spec, from `controller/<name>/state.db` (its `swarms` table only:
        the file also holds the agents' tokens, so it lives in a private temp folder)."""
        remote = f"controller/{name}/state.db"
        if self.store.first(remote) is None:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state.db"
            try:
                self.store.download([(remote, db)])
                uri = f"{db.as_uri()}?mode=ro&immutable=1"
                with contextlib.closing(sqlite3.connect(uri, uri=True)) as connection:
                    row = connection.execute("SELECT spec FROM swarms WHERE name = ?",
                                             (name,)).fetchone()
                return json.loads(row[0]) if row else None
            except (sqlite3.Error, OSError, ValueError):
                return None


def fetch(url: str, cache: Path, token: str | None = None, *, exact: bool = False,
          workers: int = 16) -> list[Source]:
    """The runs a bucket URL names: `hf://buckets/<ns>/<name>/<swarm>` (a glob in <swarm> unless
    `exact`, or none for every run)."""
    validate_workers(workers)
    bucket = Bucket(url, token)
    pattern = bucket.prefix or "*"
    names = [pattern] if exact or not any(c in pattern for c in "*?[") else bucket.runs(pattern)
    threads = 1 if workers > 1 and len(names) > 1 else None
    return parallel_map(lambda name: bucket.fetch(name, cache, threads=threads), names, workers)


def trial_path(rel: Path) -> str | None:
    """A bucket file's path in its Trial (`<swarm>/<type>/<agent>/harness/results/<trial>/...`);
    None for a file outside a Trial."""
    parts = rel.parts
    return "/".join(parts[6:]) if len(parts) > 6 and parts[3:5] == ("harness", "results") else None


def selector_workspace(spec: Mapping | None) -> list[str]:
    """The files in Harbor's /workspace copy in a Trial that a spec's selector reads (a compiled
    spec's or a staged one's `selector.artifact`: legion.selector_config.workspace_artifacts)."""
    selector = (spec or {}).get("selector")
    artifacts = selector.get("artifact") if isinstance(selector, Mapping) else None
    return workspace_artifacts([a for a in artifacts if isinstance(a, str)]
                               if isinstance(artifacts, list) else [])


def workspace_keep(source: Source) -> list[str]:
    """selector_workspace of the run's compiled spec whenever there is one, even without a
    selector. Else, for a Slurm run whose controller left no checkpoint, of its staged
    experiment/spec.yaml as the run resolved it: `${VAR}`s filled from its cluster.env then
    run.env (run_env) or their `:-` defaults, nothing when its selector is not enabled (`enabled:
    false`, also once filled), and an artifact whose variable is unset left out (logged)."""
    if source.spec is not None or source.run_dir is None:
        return selector_workspace(source.spec)
    data: Any = None
    if (path := safe_file(source.run_dir, "experiment/spec.yaml")) is not None:
        with contextlib.suppress(OSError, yaml.YAMLError):  # legion.tracker reports it
            data = load_spec_yaml(path.read_text())
    block = data.get("selector") if isinstance(data, dict) else None
    if not isinstance(block, dict):
        return []
    env = run_env(source.run_dir)
    try:
        enabled = substitute(block.get("enabled"), env)
    except ValueError:  # an unset `${SELECT}`: the run could not have selected
        return []
    names = block.get("artifact") if enabled is True else None
    artifacts = []
    for name in names if isinstance(names, list) else []:
        try:
            value = substitute(name, env)
        except ValueError as e:
            log.warning("%s: selector.artifact %r: %s", source.run_dir, name,
                        str(e).split(" (set them")[0])
            continue
        if isinstance(value, str):
            artifacts.append(value)
    return selector_workspace({"selector": {"artifact": artifacts}})


def run_env(run_dir: Path) -> dict[str, str]:
    """A Slurm run's env files as its staged spec is read: cluster.env, then run.env (later
    wins). Nothing is read through a link."""
    env: dict[str, str] = {}
    for name in ("cluster.env", "run.env"):
        if (path := safe_file(run_dir, name)) is not None:
            env |= parse_env(path, strict=False)
    return env


def run_bucket(run_dir: Path) -> tuple[str, str]:
    """A Slurm run's (bucket_id, namespace): the bucket_id its staged experiment/spec.yaml gives,
    `${VAR}`s filled from its cluster.env then run.env (later wins, as legion.results reads the
    spec). A spec that omits bucket_id, or no readable spec, falls back to BUCKET_ID from those
    files; `bucket_id: ""` (or null) stays offline. The namespace the spec gives qualifies a bare
    name. ("", "") for a local `.legion/` bundle. Raises ValueError when the spec sets bucket_id
    (or, for a bare one, namespace) to a value that cannot be filled (an unset `${VAR}`) or is not
    a string, rather than export the run without its bucket side. Nothing is read through a link."""
    if safe_file(run_dir, "run.json") is not None and results._bundle(run_dir):
        return "", ""
    env = run_env(run_dir)
    data: Any = None
    if (spec := safe_file(run_dir, "experiment/spec.yaml")) is not None:
        # unreadable: a failed attempt's spec, which legion.tracker reports on its own
        with contextlib.suppress(OSError, yaml.YAMLError):
            data = load_spec_yaml(spec.read_text())
    data = data if isinstance(data, dict) else {}

    def spec_value(key: str) -> str:
        try:
            value = substitute(data.get(key), env)
        except ValueError as e:  # only the run's env files fill it here, not this shell
            unset = str(e).split(" (set them")[0]
            raise run_error(Source(run_dir.name, run_dir=run_dir),
                            f"{run_dir}: experiment/spec.yaml {key}: {unset}; set them in the "
                            "run's run.env") from None
        if value is not None and not isinstance(value, str):
            raise run_error(Source(run_dir.name, run_dir=run_dir),
                            f"{run_dir}: experiment/spec.yaml {key}: not a string")
        return value or ""

    bucket_id = spec_value("bucket_id") if "bucket_id" in data else env.get("BUCKET_ID", "")
    if not bucket_id or "/" in bucket_id:
        return bucket_id, ""
    return bucket_id, spec_value("namespace")


def fetch_bucket_sides(sources: Sequence[Source], cache: Path, token: str | None = None, *,
                       workers: int = 16) -> None:
    """Give every source with a `bucket_id` its bucket side (sessions, trajectories, board) and
    compiled spec, downloaded under `cache`: one client per distinct bucket, at most `workers`
    runs at a time. A bare bucket_id is qualified by the run's namespace, else by HF_TOKEN's
    account. Sources without one are left as they are (offline)."""
    validate_workers(workers)
    wanted = [s for s in sources if s.bucket_id]
    qualified: dict[tuple[str, str], str] = {}
    buckets: dict[str, Bucket] = {}
    for source in wanted:
        key = (source.bucket_id, source.namespace)
        if key not in qualified:
            try:
                qualified[key] = resolve_bucket_id(*key, HfApi(token=token))
            except ValueError as e:
                raise run_error(source, f"{source.name}: bucket_id {source.bucket_id!r}: {e}") from None
        if qualified[key] not in buckets:
            buckets[qualified[key]] = Bucket(bucket_url(qualified[key]), token)
    threads = 1 if workers > 1 and len(wanted) > 1 else None
    fetched = parallel_map(
        lambda item: buckets[qualified[item[1].bucket_id, item[1].namespace]].fetch(
            item[1].name, cache / str(item[0]), threads=threads, keep=workspace_keep(item[1])),
        list(enumerate(wanted)), workers)
    for source, side in zip(wanted, fetched, strict=True):
        source.bucket, source.spec = side.bucket, side.spec


def local_sources(path: Path) -> list[Source]:
    """A sweep root (rows.jsonl), a Slurm run or sweep attempt dir, or a run's bucket folder."""
    if path.is_symlink():
        raise ValueError(f"{path}: a symlink, not exported")
    if (rows := path / "rows.jsonl").is_file() and not rows.is_symlink():
        out = []
        for n, line in enumerate(rows.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                log.warning("%s:%d: not JSON, left out", rows, n)
                continue
            for attempt in row.get("attempts") or []:
                run = safe_dir(path, attempt.get("run") or "")
                if run is None:
                    log.warning("%s: attempt %s is not a folder inside the sweep root",
                                rows, attempt.get("run"))
                    continue
                bucket_id, namespace = run_bucket(run)
                out.append(Source(check_name(attempt["attempt_id"]), run_dir=run,
                                  axes={str(k): str(v) for k, v in (row.get("axes") or {}).items()},
                                  selected=attempt["run"] == row.get("selected_attempt"),
                                  status=attempt.get("status"), bucket_id=bucket_id,
                                  namespace=namespace))
        return out
    local_doc = path / "run.json"
    if local_doc.is_file() or local_doc.is_symlink():
        check_run_dir(path)
        if results._bundle(path):
            return [Source(check_name(results.load(path).swarm), run_dir=path)]
    if (path / "results").is_dir() or (path / "attempt.json").is_file() or (
            path / "results").is_symlink() or (path / "attempt.json").is_symlink():
        check_run_dir(path)
        receipt = load_json(safe_file(path, results.RECEIPT))
        status = receipt.get("phase") if isinstance(receipt, dict) else None
        bucket_id, namespace = run_bucket(path)
        return [Source(check_name(results.load(path).swarm), run_dir=path,
                       status=status if isinstance(status, str) else None,
                       bucket_id=bucket_id, namespace=namespace)]
    if subdirs(path) and (any(safe_dir(path, f"{t.name}/{a.name}/harness") for t in subdirs(path)
                              for a in subdirs(t)) or safe_dir(path, "_workers")):
        return [Source(check_name(path.name), bucket=path)]
    raise ValueError(f"{path}: not a sweep root, run directory or run bucket folder")


# ------------------------------------------------------------------------------------- runs


@dataclass
class Agent:
    name: str
    type: str | None  # its type in the bucket (`<swarm>/<type>/<agent>/`)
    home: Path | None = None  # its bucket folder, checked: no symlink from the bucket root
    local_home: Path | None = None

    def sessions(self) -> Path | None:
        return (safe_dir(self.local_home, "sessions") if self.local_home else None) or (
            safe_dir(self.home, "harness/sessions") if self.home else None)
    trials: dict[str, list[Path]] = field(default_factory=dict)  # trial -> its folders, in order


def agents(source: Source, run: results.RunResult | None) -> dict[str, Agent]:
    """Every agent with its Trials' folders: the bucket's copy first, then the run dir's
    (complete verifier files), so the run dir's win where both have a file. Only real folders
    inside the run, never through a symlink."""
    out: dict[str, Agent] = {}
    if source.bucket is not None:
        for kind in subdirs(source.bucket):
            for home in subdirs(kind):
                if safe_dir(source.bucket, f"{kind.name}/{home.name}/harness") is None:
                    continue
                agent = out.setdefault(home.name, Agent(home.name, kind.name, home))
                for trial in subdirs(safe_dir(home, "harness/results")):
                    agent.trials.setdefault(trial.name, []).append(trial)
    if run is not None:
        doc = results._bundle(run.root) if run.compute == "local" else None
        types = {a["name"]: a.get("type") for a in (doc or {}).get("agents", [])}
        for a in run.agents:
            agent = out.setdefault(a.name, Agent(a.name, types.get(a.name)))
            if doc:
                agent.local_home = safe_dir(run.root, Path("agents/_harbor") / a.name / "pi")
            for t in a.trials:
                if (folder := safe_dir(run.root, Path(t.result_path).parent)) is not None:
                    agent.trials.setdefault(t.name, []).append(folder)
    return out


def trial_order(name: str) -> tuple[str, int]:
    """`<swarm>-<agent>-t<N>` (or `t<N>`) in N's order (t10 after t9)."""
    m = TRIAL.fullmatch(name)
    return (m.group(1) or "", int(m.group(2))) if m else (name, 0)


def kinds(source: Source) -> dict[str, tuple[str, str]]:
    """Each agent type's (harness, model) from the run's spec."""
    out = {}
    for name, spec in ((source.spec or {}).get("types") or {}).items():
        config = (spec.get("harbor") or {}).get("config") or {}
        out[name] = (config.get("harness") or "pi", spec.get("model") or "")
    return out


def spec_secret_names(source: Source) -> set[str]:
    """The env names the run's spec gives secrets (`api_key_env`, `token_env`, `invite_env`,
    `secrets:` lists), from its compiled spec or experiment/spec.yaml."""
    names: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(k, str) and k.endswith("_env") and isinstance(v, str):
                    names.add(v)
                elif k == "secrets" and isinstance(v, list):
                    names.update(x for x in v if isinstance(x, str))
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(source.spec)
    if source.run_dir is not None and (path := safe_file(source.run_dir,
                                                         "experiment/spec.yaml")) is not None:
        with contextlib.suppress(yaml.YAMLError, OSError):
            walk(yaml.safe_load(path.read_text()))
    return names


def run_secrets(source: Source, base: Secrets) -> Secrets:
    """`base` and the run dir's own secrets (ENV_FILES)."""
    if source.run_dir is None:
        return base
    names, found = spec_secret_names(source), set()
    for name in ENV_FILES:
        if (path := safe_file(source.run_dir, name)) is not None:
            try:
                found |= Secrets.read(path, every_value=False, names=names)
            except ValueError as e:
                log.warning("%s: %s", path, e)
    return base.with_values(found)


def run_error(source: Source, message: str) -> ValueError:
    """A ValueError about a run with its run dir's own secrets (run_secrets) scrubbed: the CLI's
    error path knows only the shell's and the --secrets files' values."""
    clean = run_secrets(source, Secrets(shell=False)).clean(message.encode())
    return ValueError(clean.decode(errors="replace"))


def prompts(source: Source) -> str | None:
    """prompts.md: what the agents were told besides the task's instruction."""
    parts = []
    for name, spec in ((source.spec or {}).get("types") or {}).items():
        harbor, loop = spec.get("harbor") or {}, spec.get("loop") or {}
        for title, text in (("Team", harbor.get("team")), ("Role", harbor.get("role_text")),
                            ("Loop prompt", loop.get("prompt")),
                            ("Final prompt", (loop.get("final") or {}).get("prompt")),
                            ("Resume prompt", spec.get("resume_prompt"))):
            if isinstance(text, str) and text:
                parts.append(f"## {title} ({name})\n\n{text.strip()}\n")
    if source.run_dir is not None and not parts:
        for rel in ("experiment/team.md", "experiment/spec.yaml"):
            if (path := safe_file(source.run_dir, rel)) is not None:
                parts.append(f"## {rel}\n\n```\n{path.read_text()}\n```\n")
    return "\n".join(parts) or None


def board_files(source: Source, run: results.RunResult | None) -> dict[str, Path]:
    """The board export's files (board.jsonl, channels.json), from the run dir or the bucket."""
    found: dict[str, Path] = {}
    if run is not None:
        for export in run.exports:
            if export.resource == "message_board" and (
                    path := safe_file(run.root, export.path)) is not None:
                found.setdefault(path.name, path)
    if source.bucket is not None:
        for worker in subdirs(safe_dir(source.bucket, "_workers")):
            for name in ("board.jsonl", "channels.json"):
                rel = f"_workers/{worker.name}/resources/message_board/{name}"
                if (path := safe_file(source.bucket, rel)) is not None:
                    found.setdefault(name, path)
    return found


def board_markdown(board: bytes, channels: Any) -> str:
    """The board (already cleaned) as one timeline: channel, time, sender, reply, body. Bodies
    are Markdown-escaped after cleaning, so an escape never hides a secret from it."""
    names = {c.get("id"): c.get("name") for c in channels or [] if isinstance(c, dict)}
    messages = []
    for line in board.decode(errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            entry = json.loads(line)
            message = entry.get("message", entry) if isinstance(entry, dict) else None
            if isinstance(message, dict):
                messages.append((entry.get("channel_id"), message))

    def when(m: dict) -> float:
        value = m.get("created_at")
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        with contextlib.suppress(TypeError, ValueError):
            return datetime.fromisoformat(str(value)).timestamp()
        return 0.0

    lines = ["# Message board\n"]
    for channel, m in sorted(messages, key=lambda cm: (when(cm[1]), cm[1].get("seq") or 0)):
        sender = m.get("sender") if isinstance(m.get("sender"), dict) else {}
        who = sender.get("display_name") or sender.get("external_id") or sender.get("id") or "?"
        stamp = datetime.fromtimestamp(when(m), UTC).strftime("%H:%M:%S") if when(m) else ""
        where = f" #{names[channel]}" if names.get(channel) else ""
        reply = f" (reply to #{m['reply_to']})" if m.get("reply_to") else ""
        body = MARKDOWN.sub(r"\\\1", str(m.get("body") or "")).replace("\n", "  \n")
        who = MARKDOWN.sub(r"\\\1", str(who))
        lines.append(f"**#{m.get('id')} {who}**{where} {stamp}{reply}\n\n{body}\n")
    return "\n".join(lines)


def harbor_result(dest: Path, harness: str, model: str) -> TrialResult | None:
    """The trial's result.json as Harbor's TrialResult; a summary kept before workers kept
    Harbor's own (task, reward, times) gets the fields Harbor requires: its exception, a config
    holding the task and the trial's name, and the agent and model."""
    data = load_json(dest / "result.json")
    if not isinstance(data, dict):
        return None
    with contextlib.suppress(ValueError):
        return TrialResult.model_validate(data)
    try:  # a summary kept before #201: anything malformed in it leaves the Trial out
        try:
            config = TrialConfig.model_validate(load_json(dest / "config.json"))
        except (TypeError, ValueError):
            task = data.get("task_id")
            task = task if isinstance(task, dict) else {"path": "."}
            if "org" in task and "name" in task:  # a package task: TaskConfig spells it so
                task = {"name": f"{task['org']}/{task['name']}", "ref": task.get("ref")}
            config = TrialConfig.model_validate({"task": task,
                                                 "trial_name": data.get("trial_name")})
        info = {"name": harness, "version": "unknown"}
        if model:
            provider, _, name = model.partition("/") if "/" in model else ("", "", model)
            info["model_info"] = {"name": name, "provider": provider}
        data.update(trial_uri="", config=config.model_dump(mode="json"), agent_info=info)
        if data.get("exception_type") and not data.get("exception_info"):
            data["exception_info"] = ExceptionInfo(
                exception_type=str(data["exception_type"]), exception_message="",
                exception_traceback="", occurred_at=data.get("finished_at") or datetime.now(UTC)
            ).model_dump(mode="json")
        data.setdefault("task_checksum", "unknown")
        return TrialResult.model_validate(data)
    except (TypeError, ValueError):
        log.warning("%s: no valid Trial result, left out", dest)
        return None


def trajectory_from_sessions(dest: Path, model: str, secrets: Secrets) -> None:
    """agent/trajectory.json from the copied (cleaned) Pi sessions, by Harbor's own Pi
    converter; a session it cannot convert leaves none."""
    sessions = dest / "agent" / "pi" / "sessions"
    with tempfile.TemporaryDirectory() as tmp:
        logs = Path(tmp)
        copy_tree(sessions, logs / "pi" / "sessions", secrets)
        try:
            Pi(logs_dir=logs, model_name=model or "unknown").populate_context_post_run(
                AgentContext())
        except Exception as e:  # noqa: BLE001 - one bad session must not stop the export
            log.warning("%s: sessions not converted (%s)", dest, type(e).__name__)
            return
        if (logs / "trajectory.json").is_file():
            put_or_drop(dest / "agent" / "trajectory.json", logs / "trajectory.json", secrets)
        copy_tree(logs / "images", dest / "agent" / "images", secrets)


def viewer_agent(config: dict, name: str) -> dict:
    """A dumped TrialConfig whose agent is named `name` (the agent's own, `pi`) rather than by a
    class path (`legion.harbor.agent:LegionPi`, how the worker runs it). Harbor's viewer names a
    trial's agent by its import_path when there is one, and its job stats by `agent_info.name`:
    the two must agree, or a job's Rollouts tab, filtered by the Overview row's agent, is
    empty."""
    agent = config.get("agent")
    if isinstance(agent, dict) and name:
        agent["name"], agent["import_path"] = name, None
    return config


def steps_of(dest: Path) -> int:
    """Trajectory steps, over the Trial's own trajectory and each step's."""
    return sum(len((load_json(p) or {}).get("steps") or []) for where in STEPS
               for p in sorted(dest.glob(f"{where}agent/trajectory.json")))


def answer_of(dest: Path) -> str | None:
    """The agent's answer: a verifier's grade.json `submission`, else /app/answer.txt (the
    Trial's own, else the last step's)."""
    for where in STEPS:
        for grade in sorted(dest.glob(f"{where}verifier/grade.json"), reverse=True):
            data = load_json(grade)
            if isinstance(data, dict) and data.get("submission") is not None:
                return str(data["submission"])
    for where in STEPS:
        for path in sorted(dest.glob(f"{where}artifacts/app/answer.txt"), reverse=True):
            if not path.is_symlink():
                return path.read_text(errors="replace").strip()
    return None


def exception_of(result: TrialResult) -> str | None:
    if result.exception_info:
        return result.exception_info.exception_type
    for step in result.step_results or []:
        if getattr(step, "exception_info", None):
            return step.exception_info.exception_type
    return None


def job_name(source: Source) -> str:
    """`<axis values>__<attempt>` for a sweep attempt (`arm` and `problem` first, then the other
    axes by name), else the swarm; each part one safe path segment."""
    keys = sorted(source.axes, key=lambda k: (k != "arm", k != "problem", k))
    return "__".join(segment(p) for p in [*(source.axes[k] for k in keys), source.name])


def _check_job_name(source: Source, secrets: Secrets) -> None:
    for value in (*source.axes.values(), source.name, job_name(source)):
        raw = str(value).encode()
        if secrets.clean(raw) != raw:
            raise ValueError("job name contains a secret")


def export_run(source: Source, out: Path, secrets: Secrets, *,
               parallel_latency: bool = True, prefill_rate: float = latency.PREFILL_RATE,
               decode_rate: float = latency.DECODE_RATE) -> list[dict]:
    """Export a run, redacting errors with its own secrets as well as the shared ones."""
    try:
        # Never read env files through a symlinked run root.
        if source.run_dir is not None and source.run_dir.is_symlink():
            check_run_dir(source.run_dir)
        secrets = run_secrets(source, secrets)
        return _export_run(source, out, secrets, parallel_latency=parallel_latency,
                           prefill_rate=prefill_rate, decode_rate=decode_rate)
    except (OSError, ValueError) as exc:
        message = secrets.clean(str(exc).encode()).decode(errors="replace")
        raise (OSError(message) if isinstance(exc, OSError) else ValueError(message)) from None


def _export_run(source: Source, out: Path, secrets: Secrets, *,
                parallel_latency: bool, prefill_rate: float, decode_rate: float) -> list[dict]:
    """One run as one Harbor job, built in a staging folder under `out`, checked, then moved to
    `out/<job>`; its index rows. ValueError when the check finds something to replace."""
    run = None
    if source.run_dir is not None:
        check_run_dir(source.run_dir)
        if ((source.run_dir / "results").is_dir() or (source.run_dir / "attempt.json").is_file()
                or results._bundle(source.run_dir)):
            run = results.load(source.run_dir)
            if run.root.is_symlink() or not run.root.resolve().is_relative_to(
                    source.run_dir.resolve()):
                raise ValueError(f"{source.run_dir}: its run lies outside it, not exported")
    _check_job_name(source, secrets)
    name = job_name(source)
    job = out / name
    if job.exists() or job.is_symlink():
        raise ValueError(f"two runs make the same job {name}")
    stage = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=out))
    try:
        rows = [json.loads(secrets.clean(json.dumps(r, default=str).encode()))
                for r in build_job(source, run, stage, name, secrets, parallel_latency=parallel_latency,
                                   prefill_rate=prefill_rate, decode_rate=decode_rate)]
        dirty = [str(p.relative_to(stage)) for p in stage.rglob("*")
                 if p.is_file() and secrets.scrubber.found(p)]
        if secrets.scrubber.pattern.search(json.dumps(rows).encode()):
            dirty.append("index.jsonl rows")
        if dirty:
            raise ValueError(f"{name}: secrets remain in {len(dirty)} files: {dirty[:5]}")
        stage.rename(job)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return rows


def build_job(source: Source, run: results.RunResult | None, job: Path, name: str,
              secrets: Secrets, *, parallel_latency: bool = True,
              prefill_rate: float = latency.PREFILL_RATE, decode_rate: float = latency.DECODE_RATE) -> list[dict]:
    local_doc = results._bundle(run.root) if run and run.compute == "local" else None
    if local_doc:
        source = replace(source, spec=local_doc["spec"])
    spec = source.spec or {}
    keep = workspace_keep(source)
    mode = spec.get("mode") or (run.mode if run else None)
    race = bool(spec.get("stop_on_success") or (run and run.stop_on_success))
    planned = run.planned_agents if run else None
    if planned is None and spec.get("types") and not spec.get("spawn"):
        planned = sum(t.get("replicas") or 0 for t in spec["types"].values()) or None
    kind = kinds(source)
    board = board_files(source, run)
    board_bytes = None
    if "board.jsonl" in board:
        with open_regular(board["board.jsonl"]) as f:  # never read more than can be scrubbed
            if os.fstat(f.fileno()).st_size > max_bytes():
                log.warning("%s: too large to scrub, no board.md", board["board.jsonl"])
            else:
                board_bytes = secrets.clean(f.read())
    board_md = board_markdown(board_bytes, load_json(board.get("channels.json"))) \
        if board_bytes is not None else None
    text = prompts(source)
    outcomes = {a.name: a.outcome.value for a in run.agents} if run else {}
    base = {"job": name, "run": source.name, "status": source.status,
            "run_id": run.run_id if run else source.name,
            "run_outcome": run.outcome.value if run else None,
            "reasons": run.reasons if run else [], "axes": source.axes,
            "selected": source.selected, "mode": mode, "planned_agents": planned,
            "stop_on_success": race}
    if source.status is None and race and local_doc and local_doc.get("stop_reason") == "success":
        base["status"] = "completed"  # a clean local success may end before all peers have a Trial
    rows, trial_results, pairs = [], [], set()
    found = agents(source, run)
    harnesses = {}
    # Only local controller evidence outranks the bucket's worker events; run.agents may
    # otherwise contain Harbor fallback from a Slurm run directory.
    recorded = {a.get("name"): a for a in (local_doc or {}).get("agents", [])
                + (local_doc or {}).get("removed_agents", []) if isinstance(a, dict)}
    usage_by_agent = {a.name: results.local_agent_tokens(run.root, a.name, recorded.get(a.name, {}))
                      for a in run.agents} if local_doc else {}
    trial_usage = {}
    for agent in found.values():
        if agent.home is not None:
            event_path = safe_file(agent.home, f"sessions/{agent.name}.jsonl")
            if event_path and not usage_by_agent.get(agent.name):
                usage_by_agent[agent.name] = token_accounting.events(event_path)
        for trial, folders in agent.trials.items():
            evidence = None
            for folder in folders:
                path = safe_file(folder, "result.json")
                if path:
                    evidence = token_accounting.harbor(load_json(path)) or evidence
            trial_usage[agent.name, trial] = evidence
        if not usage_by_agent.get(agent.name):
            usage_by_agent[agent.name] = token_accounting.add(
                [trial_usage[agent.name, trial] for trial in agent.trials])
    removed = results.local_removed_tokens(run.root, local_doc, set(found)) if local_doc else []
    for agent in found.values():
        harness, model = kind.get(agent.type or "", next(iter(kind.values()), ("pi", "")))
        harnesses[agent.name] = harness
        names = [t for t in agent.trials if NAME.fullmatch(t)]
        latest = max(names, key=trial_order) if names else None
        for trial in sorted(names, key=trial_order):
            dest = job / trial
            for folder in agent.trials[trial]:
                copy_tree(folder, dest, secrets, skip=lambda rel: workspace_dump(rel, keep))
            result = harbor_result(dest, harness, model)
            if result is None:  # nothing Harbor can show: no half-written trial folder
                shutil.rmtree(dest, ignore_errors=True)
                continue
            legion = dest / "artifacts" / "legion"
            if trial == latest:
                if (sessions := agent.sessions()) is not None:
                    copy_tree(sessions, dest / "agent" / "pi" / "sessions", secrets)
                    if harness == "pi" and not steps_of(dest):
                        trajectory_from_sessions(
                            dest, model or result.config.agent.model_name or "", secrets)
                events = (safe_file(run.root, f"events/{agent.name}.jsonl") if local_doc else None) or (
                    safe_file(agent.home, f"sessions/{agent.name}.jsonl") if agent.home else None)
                if events is not None:
                    put_or_drop(legion / "events.jsonl", events, secrets)
            result.trial_uri = f"legion:{name}/{trial}"  # not the machine's own path
            data = json.loads(result.model_dump_json())
            redact_env(data.get("config") or {})  # never a secret env value or Harbor's mask
            viewer_agent(data.get("config") or {}, result.agent_info.name)
            put(dest / "result.json", json.dumps(data, indent=2), secrets)
            config = load_json(dest / "config.json")
            config = config if isinstance(config, dict) else data.get("config") or {}
            put(dest / "config.json", json.dumps(
                viewer_agent(redact_env(config), result.agent_info.name), indent=2), secrets)
            info = {**base, "agent": agent.name, "agent_outcome": outcomes.get(agent.name)}
            put(legion / "run.json", json.dumps(info, indent=2, default=str), secrets)
            if text:
                put(legion / "prompts.md", text, secrets)
            for file, path in board.items():
                put_or_drop(legion / file, path, secrets)
            if board_md is not None:
                put(legion / "board.md", board_md, secrets)
            trial_results.append(result)
            pairs.add((result.agent_info.name, result.config.agent.model_name or model or None))
            rewards = (result.verifier_result.rewards or {}) if result.verifier_result else {}
            # Preserve the selector's non-secret model and inference configuration for exports.
            selector_config = from_types(source.spec or {}, agent.type)
            if selector_config is None and run:
                selector_config = from_run(run, agent.name)
            selector_json = ([selector_config[0], selector_config[1].model_dump(mode="json")]
                             if selector_config else None)
            rows.append({**info, "trial": trial, "task": result.task_name,
                         **({"selector_config": selector_json} if selector_json else {}),
                         "reward": rewards.get("reward", next(iter(rewards.values()), None)),
                         "answer": answer_of(dest), "exception_type": exception_of(result),
                         "steps": steps_of(dest)})
    unsettled = source.status in UNSETTLED
    stats = JobStats.from_trial_results(trial_results)
    for key, evals in stats.evals.items():  # what Harbor's job list shows: the mean reward
        mine = [r for r in trial_results if JobStats.format_agent_evals_key(
            r.agent_info.name, r.agent_info.model_info.name if r.agent_info.model_info else None,
            r.source or "adhoc") == key] or trial_results
        if unsettled:  # only finished Trials count toward a mean
            mine = [r for r in mine if not r.exception_info and r.verifier_result]
        evals.metrics = [Mean().compute([r.verifier_result.rewards if r.verifier_result
                                         else None for r in mine])] if mine else []
    if unsettled:  # a sweep stopped before this attempt settled: a Trial without a result (or
        # cancelled) is still running, not an error; Harbor counts a cancel as both
        running = sum(1 for r in trial_results if r.exception_info or not r.verifier_result)
        stats.n_running_trials = running
        stats.n_completed_trials = len(trial_results) - running
        stats.n_errored_trials = stats.n_cancelled_trials = 0
        for evals in stats.evals.values():
            evals.n_errors = 0
            evals.exception_stats.clear()
    if not trial_results:  # nothing ran yet (preparing) or setup failed: an empty job
        rows.append({**base, "trial": None})
    selector_root = run.root if local_doc or not source.bucket and run else source.bucket
    # A retained run may already contain a combined replay. Only a standalone
    # controller record indicates selection when reading from the run directory.
    combined = run is not None and selector_root == run.root and safe_file(run.root, "latency.json")
    # A team's controller record is read only when it was configured to select.
    selects = mode == "parallel" or mode == "team" and (selector_enabled(spec.get("selector"))
                                                         or bool(run and run.selector_configured))
    selector_path = (safe_file(selector_root, latency.RECORD)
                     if selects and selector_root and not combined else None)
    selector_configured = bool(selector_enabled(spec.get("selector")) or (run and run.selector_configured) or selector_path)
    selector_record = controller_record(selector_path, secrets)
    try:
        derived = run_latency(found, harnesses, board.get("board.jsonl"), job, secrets,
                              independent=mode == "parallel", selector_record=selector_record,
                              local_events=run.root / "events" if local_doc else None,
                              output_tokens={n: u.output for n, u in usage_by_agent.items() if u is not None},
                              parallel_latency=parallel_latency, prefill_rate=prefill_rate,
                              decode_rate=decode_rate)
    except Exception as exc:  # noqa: BLE001 - a side result: never the export's failure
        log.warning("%s: no derived latency: %s", name, exc)
        derived = {"latency_s": None, "error": f"{type(exc).__name__}: {exc}"}
    if derived is not None:
        put(job / "latency.json", json.dumps(derived, indent=2), secrets)
    record = job / "latency.jsonl"
    summaries = latency.read_summaries(record) if record.is_file() else []
    trial_agents = {r['agent'] for r in rows if r.get('agent') and r.get('trial')}
    missing = planned is not None and (len(found) < planned or len(trial_agents) < planned)
    missing = missing or bool(run and {a.name for a in run.agents} != set(found))
    verified_win = race and any(r.get("reward") is not None and r["reward"] >= 1
                                and not r.get("exception_type") for r in rows)
    active = trial_agents | {n for n, usage in usage_by_agent.items() if usage is not None}
    active |= {s[0]["agent"] for s in summaries if s[0].get("sources") and s[0]["agent"] in found}
    usage = [usage_by_agent.get(n) for n in sorted(active)] if verified_win else list(usage_by_agent.values())
    run_usage = token_accounting.add(usage + removed) if not missing or verified_win else None
    reported = {n: u.output for n, u in usage_by_agent.items() if u is not None}
    meta = derived or {}
    replay = latency.replay_evidence(meta, summaries, trial_agents, output=reported,
                                     selector_configured=selector_configured,
                                     missing_agents=missing or bool(local_doc and local_doc.get('removed_agents')),
                                     output_tokens=run_usage.output if run_usage else None)
    clock = meta.get("agents", {})
    complete_clocks = latency.complete_agent_clocks(
        meta, summaries, reported, communicating=mode == "team" and max(planned or 0, len(found)) > 1,
        partial_cohort=missing)
    for row in rows:
        row |= {**replay,
                "tokens": run_usage.model_dump() if run_usage else None,
                "agent_tokens": (u.model_dump() if (u := usage_by_agent.get(row.get("agent"))) else None),
                "trial_tokens": (t.model_dump() if (t := trial_usage.get((row.get("agent"), row.get("trial")))) else None),
                "latency_s": meta.get("latency_s"),
                "agent_latency_s": clock.get(row.get("agent")),
                "agent_latency_complete": row.get("agent") in complete_clocks}
    started = min((r.started_at for r in trial_results if r.started_at), default=None) or (
        run.started_at if run else None)
    finished = max((r.finished_at for r in trial_results if r.finished_at), default=None) or (
        run.ended_at if run else None)
    started = started or datetime.fromtimestamp(0, UTC)  # deterministic when nothing ran
    job.mkdir(parents=True, exist_ok=True)
    put(job / "result.json", JobResult(
        id=uuid.uuid5(uuid.NAMESPACE_URL, f"legion:{name}"),
        started_at=started,
        finished_at=None if unsettled else (finished or started), updated_at=finished,
        n_total_trials=len(trial_results), stats=stats).model_dump_json(indent=2), secrets)
    agents_ = sorted(pairs, key=str) or sorted(set(kind.values())) or [("pi", None)]
    put(job / "config.json", JobConfig(job_name=name, agents=[
        {"name": n, "model_name": m or None} for n, m in agents_]).model_dump_json(indent=2),
        secrets)
    return rows


def controller_record(path: Path | None, secrets: Secrets) -> list[dict]:
    """Bad selector evidence must never discard the independent worker replay."""
    if path is None:
        return []
    try:
        return latency.read_selector(path)
    except (OSError, ValueError) as exc:
        log.warning("ignoring selector replay: %s", secrets.clean(str(exc).encode()).decode(errors="replace"))
        return []


def run_latency(found: dict[str, Agent], harnesses: dict[str, str], board: Path | None,
                job: Path, secrets: Secrets, *, parallel_latency: bool = True,
                independent: bool = False, selector_record: Sequence[dict] = (),
                local_events: Path | None = None,
                output_tokens: Mapping[str, int | None] | None = None,
                prefill_rate: float = latency.PREFILL_RATE, decode_rate: float = latency.DECODE_RATE) -> dict | None:
    """The run's derived latency (legion.latency), with what it is missing; each agent's
    summary goes to `<job>/latency.jsonl`, one after another. None when no agent kept sessions."""
    jobs, missing, event_files = [], [], {}
    for agent in found.values():
        sessions = agent.sessions()
        harness = harnesses[agent.name]
        if sessions is None or harness not in latency.REPLAYED:
            missing.append(agent.name)
            continue
        if safe_file(sessions.parent, latency.MISSING_SESSIONS):
            missing.append(agent.name)
        jobs.append((agent.name, harness, sessions, load(HARNESSES[harness].agent).SESSION_GLOB))
        events = (safe_file(local_events, f"{agent.name}.jsonl") if local_events else None) or (
            safe_file(agent.home, f"sessions/{agent.name}.jsonl") if agent.home else None)
        if events:
            event_files[agent.name] = events
    if not jobs and not selector_record:
        return None
    index, heads = latency.Board(board), []
    part = job / "latency.jsonl.part"  # each summary scrubbed as it streams by

    def summaries(f):
        for summary in latency.summarize_all(jobs, parallel=parallel_latency):
            name = summary[0]["agent"]
            if events := event_files.get(name):
                summary[0]["parent"] = latency.parent_of(events)
                latency.annotate_prompts(summary, events)
            if output_tokens is not None and output_tokens.get(name) is not None:
                summary[0]["output_tokens"] = output_tokens[name]
            f.write(secrets.clean(latency.dumps(summary).encode()))  # whole lines: no secret spans two
            heads.append(summary[0])
            yield summary
        if selector_record:
            f.write(secrets.clean(latency.dumps(selector_record).encode()))
            if set(selector_record[0]["after"]) <= {h["agent"] for h in heads}:
                yield selector_record
    try:
        job.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW  # as put(): never a link
        with os.fdopen(os.open(part, flags, 0o644), "wb") as f:
            derived = latency.derive(summaries(f), index, prefill_rate, decode_rate)
        part.replace(job / "latency.jsonl")
    finally:
        part.unlink(missing_ok=True)
    skipped = {h["agent"]: h["skipped"] for h in heads if h["skipped"]}
    if selector_record and selector_record[0].get("skipped"):
        skipped[latency.SELECTOR] = selector_record[0]["skipped"]
    if index.skipped:
        skipped["board.jsonl"] = index.skipped
    # a lower bound when agents or the board are missing
    return derived | {"missing_sessions": sorted(missing), "board": board is not None,
                      "independent": independent,
                      "skipped": skipped}


def export(sources: list[Source], out: Path, secrets: Secrets, *, workers: int = 16,
           prefill_rate: float = latency.PREFILL_RATE, decode_rate: float = latency.DECODE_RATE) -> list[dict]:
    """Every source as a job under `out` (an empty or new folder), then `index.jsonl`."""
    validate_workers(workers)
    latency.validate_rates(prefill_rate, decode_rate)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError(f"{out}: not an empty folder")
    for source in sources:
        _check_job_name(source, secrets)
    names = [job_name(source) for source in sources]
    if len(set(names)) != len(names):
        seen: dict[str, Source] = {}
        for name, source in zip(names, sources, strict=True):
            if name in seen:
                for collision in (seen[name], source):
                    if collision.run_dir is None or not collision.run_dir.is_symlink():
                        _check_job_name(collision, run_secrets(collision, secrets))
                raise ValueError(f"two runs make the same job {name}")
            seen[name] = source
    out.mkdir(parents=True, exist_ok=True)
    parallel_latency = workers == 1 or len(sources) <= 1
    groups = parallel_map(lambda source: export_run(
        source, out, secrets, parallel_latency=parallel_latency,
        prefill_rate=prefill_rate, decode_rate=decode_rate), sources, workers)
    rows = [row for group in groups for row in group]
    from legion import evidence  # Deferred to avoid the export/evidence import cycle.

    summary = evidence.summarize(rows, prefill_rate=prefill_rate, decode_rate=decode_rate)
    index, summary_path = out / "index.jsonl", out / "summary.json"
    try:
        put(index, "".join(json.dumps(r, default=str) + "\n" for r in rows), secrets)
        put(summary_path, json.dumps(summary, indent=2), secrets)
        for path in (index, summary_path):
            if secrets.scrubber.found(path):
                raise ValueError(f"{path}: secrets remain, removed")
    except BaseException:
        index.unlink(missing_ok=True)
        summary_path.unlink(missing_ok=True)
        raise
    return rows
