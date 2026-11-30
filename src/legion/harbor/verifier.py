"""legion's Harbor verifier, loaded through `VerifierConfig.import_path` (build_trial_config sets
it for every Trial: `VERIFIER`).

Harbor 0.27.0's Verifier resolves a task's `[verifier.env]` `${NAME}` from os.environ, where a
worker keeps its own credentials (LEGION_TOKEN, HF_TOKEN, a sandbox key) and a Slurm worker has
none of its secrets (legion.secrets_file removes them). This one resolves it once, when the
verifier runs and for its own exec only, by one rule:

- `${NAME}` reads the worker's value only for a NAME in the spec's `task.secrets`: the worker's
  secrets file first, then os.environ (an HF Jobs or local worker's secrets). Every such value
  is a secret.
- Any other `${NAME}` is as if unset: `${NAME:-default}` gives its default (a literal, never
  resolved again), `${NAME}` raises Harbor's ValueError. So a task never reads a credential the
  spec didn't give it, and a setting such as `${JUDGE_MODEL:-kimi}` keeps the task's default
  (a listed name is a secret, redacted everywhere: not for settings).
- LEGION_* names never resolve (compile_spec refuses them in `task.secrets` too).
- A listed value shorter than MIN_SECRET is refused (ValueError): redacting it everywhere would
  mangle the Trial's output, and no key or token is that short.

Nothing goes into os.environ, so the agent phase and the worker's other Trials never see the
values. Each secret goes on the exec's command line by name only (envs._EnvOffArgv), and every
form of it is scrubbed by legion.redact (legion's one scrubber) from the verifier's files when it
returns; `scrub_trial` does the same for the whole Trial dir once the Trial has ended (its log,
exception and result), and `secret_values` gives the values for redacting error messages
(`redact`). Harbor's own scrub reads os.environ only."""

import asyncio
import contextvars
import inspect
import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path

from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.verifier.result import VerifierResult
from harbor.utils.env import get_required_host_vars
from harbor.verifier import verifier

from legion import secrets_file
from legion.redact import MIN_SECRET, TMP_SUFFIX, Scrubber, TooLarge, scrub_file, secret_forms
from legion.redact import scrub as redact_bytes

log = logging.getLogger(__name__)

VERIFIER = "legion.harbor.verifier:Verifier"
OWN_PREFIX = "LEGION_"  # legion's own variables (its tokens, the worker's settings): never a task's

# Inside Verifier.verify the env is already resolved: Harbor's second pass would expand a
# default that looks like `${OTHER}` from os.environ (past the redaction) or raise on it
_RESOLVED = contextvars.ContextVar("legion_verifier_env_resolved", default=False)
_harbor_resolve_env_vars = verifier.resolve_env_vars


def _resolve_env_vars(env):
    """Harbor's `resolve_env_vars` in harbor.verifier.verifier, except inside legion's verify()."""
    return dict(env) if _RESOLVED.get() else _harbor_resolve_env_vars(env)


verifier.resolve_env_vars = _resolve_env_vars

# trial dir -> the secret values its verifier resolved, for scrub_trial and secret_values (a few
# strings per Trial, kept for the process's life: an ended Trial's error may be read late)
_VALUES: dict[Path, frozenset[str]] = {}


def resolve(env, source, names=()):
    """`env` (a `[verifier.env]`) resolved once: (the resolved env, the keys whose value is a
    secret). `${NAME}` reads `source` only for a NAME in `names` (and never a LEGION_* one);
    otherwise its default, a literal; no default raises ValueError, as in Harbor."""
    resolved, secret = {}, set()
    for key, value in env.items():
        ref = get_required_host_vars({key: value})
        if not ref:  # a literal
            resolved[key] = value
            continue
        ((name, default),) = ref
        allowed = name in names and not name.startswith(OWN_PREFIX)
        if allowed and name in source:
            resolved[key] = value = source[name]
            secret.add(key)
            # redacted everywhere in the Trial's output: a short value (a flag, a model name,
            # spaces) would mangle it, and legion.redact leaves one under MIN_SECRET alone
            if value and len(value.strip()) < MIN_SECRET:
                raise ValueError(f"task.secrets: {name}'s value has {len(value.strip())} "
                                 "non-blank characters; legion redacts every listed value in all "
                                 f"of the Trial's output, so one shorter than {MIN_SECRET} is "
                                 "refused: list only secrets (keys, tokens) and leave settings to "
                                 "the task's defaults")
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(f"Environment variable '{name}' not found in host environment" + (
                "" if allowed else ": legion's verifier reads only the spec's task.secrets"))
    return resolved, secret


def scrub(root, values):
    """Every regular file under `root` that holds a form of `values` (legion.redact.secret_forms:
    as written, escaped, as repr() writes it) scrubbed in place by legion.redact, read in pieces;
    one over legion.redact.max_bytes() is deleted unread (whether or not it holds one), never
    kept unscrubbed. A file whose folder the
    worker cannot write (a container's root-owned output) is rewritten in place, or emptied when
    too large; one it cannot write at all is left, with a warning. Links are never followed.
    Never raises for a file. Blocking: async callers run it through `shielded`."""
    forms = secret_forms(values)
    if not forms:
        return
    scrubber = Scrubber(forms)
    for top, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(top) / d).is_symlink()]
        for name in files:
            path = Path(top) / name
            if path.is_symlink() or name.endswith(TMP_SUFFIX):
                continue
            try:
                if not scrubber.found(path, bounded=True):
                    continue
            except TooLarge:  # never scanned to its end: deleted (or emptied) below
                pass
            except OSError:  # unreadable, or not a regular file: left alone, as Harbor does
                continue
            try:
                try:
                    scrub_file(path, scrubber)
                except TooLarge:
                    log.warning("%s deleted: too large to scrub of the verifier's secrets", path)
                except OSError:  # its folder is not the worker's (or the name is too long)
                    _rewrite(path, scrubber)
            except OSError as e:
                log.warning("%s keeps a verifier secret: not rewritable (%s)", path,
                            e.strerror or type(e).__name__)


def _rewrite(path, scrubber):
    """`path` rewritten in place with its scrubbed copy, staged in a private temporary file;
    emptied when too large to scrub. Never through a link, and only a regular file (as
    legion.redact.open_regular)."""
    with tempfile.TemporaryFile() as staged:
        try:
            scrubber.stream(path, staged)
            too_large = False
        except TooLarge:
            too_large = True
            staged.truncate(0)
        staged.seek(0)
        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(f"{path} is not a regular file")
            os.ftruncate(fd, 0)
            with os.fdopen(fd, "wb") as out:
                fd = None
                shutil.copyfileobj(staged, out)
        finally:
            if fd is not None:
                os.close(fd)
    if too_large:
        log.warning("%s emptied: too large to scrub of the verifier's secrets", path)


async def shielded(fn, *args):
    """fn(*args) in a thread, run to its end even if the caller is cancelled meanwhile (the
    cancellation is raised once it is done): a scrub is never cut short."""
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args))
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return result


def _key(trial_dir):
    return Path(trial_dir).resolve()


def secret_values(trial_dir) -> list[str]:
    """The secret values the verifier of the Trial in `trial_dir` resolved, longest first."""
    return sorted(_VALUES.get(_key(trial_dir), ()), key=len, reverse=True)


def scrub_trial(trial_dir) -> list[str]:
    """After the Trial's run() (its environments stopped, its log, exception and result
    written): its verifier's secret values scrubbed from every file of the Trial dir (`scrub`:
    blocking, so async callers run it through `shielded`). Returns them (`secret_values`) for
    the caller's error messages."""
    values = secret_values(trial_dir)
    scrub(trial_dir, values)
    return values


def redact(text, values):
    """`text` with every form of each of `values` replaced (legion.redact)."""
    return redact_bytes(text.encode(), values).decode(errors="replace") if values else text


def _bundled_tests(task, step_name):
    """Harbor 0.27.0's factory drops `skip_tests_upload` for an import_path verifier: a separate
    verifier whose image bundles the tests needs it (as Trial._run_separate_verifier sets it)."""
    step_cfg = next((s for s in task.config.steps or [] if s.name == step_name), None)
    definition = resolve_verifier_environment_definition(task.config, task.paths, step_cfg)
    return definition is not None and definition.bundled_tests


class Verifier(verifier.Verifier):
    """Harbor 0.27.0's Verifier with `[verifier.env]` resolved by the rule above. `secrets`:
    the spec's `task.secrets` (VerifierConfig.kwargs). Takes Harbor's arguments, positional or
    not."""

    def __init__(self, *args, secrets=(), **kwargs):
        bound = inspect.signature(verifier.Verifier).bind(*args, **kwargs)
        if "skip_tests_upload" not in bound.arguments:
            bound.arguments["skip_tests_upload"] = _bundled_tests(
                bound.arguments["task"], bound.arguments.get("step_name"))
        super().__init__(*bound.args, **bound.kwargs)
        self._task_secrets = frozenset(secrets)

    async def verify(self) -> VerifierResult:
        env = {**self.task.config.verifier.env, **(self.verifier_env or {}), **self.override_env}
        resolved, secret = resolve(env, secrets_file.secret_env(), self._task_secrets)
        # every key now a literal (the task's own ones overridden), which Harbor keeps as is
        self.verifier_env, self.override_env = resolved, {}
        if keep_off_argv := getattr(self.environment, "keep_off_argv", None):  # docker, podman
            keep_off_argv(secret)
        values = {v for k in secret if (v := resolved[k])}
        if values:
            key = _key(self.trial_paths.trial_dir)
            _VALUES[key] = _VALUES.get(key, frozenset()) | values
        token = _RESOLVED.set(True)
        try:
            return await super().verify()
        finally:
            _RESOLVED.reset(token)
            await shielded(scrub, self.trial_paths.verifier_dir, values)
