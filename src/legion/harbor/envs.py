"""legion's Harbor environments, loaded through `EnvironmentConfig.import_path` (the adapter sets
it for every Trial: `ENVIRONMENTS`)."""

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import json
import logging
import os
import re
import shlex
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments import e2b, hf_sandbox
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.podman import PodmanEnvironment
from harbor.environments.tar_transfer import pack_dir_to_bytes
from harbor.models.task.config import NetworkMode
from harbor.utils.env import is_sensitive_env_key

from legion.redact import Scrubber
from legion.secrets_file import secret_env
from legion.worker.adapters.base import InfraError

from .config import HOST_ALIASES
from .registry_auth import basic_auth, compose_auth

log = logging.getLogger(__name__)

_EXEC_ENV = contextvars.ContextVar("legion_exec_env", default=None)
_REGISTRY_ENV = contextvars.ContextVar("legion_registry_env", default=None)
_TRANSFER_ARCHIVES = contextvars.ContextVar("legion_transfer_archives", default=None)
# Harbor's egress kernel probe (EgressProbe): its image pulled at the worker's Harbor setup,
# PULL_TRIES times at most, PULL_BACKOFF s before the second (doubling), each pull bounded by
# PULL_TIMEOUT s; a failed probe run again up to PROBE_RETRIES times, PROBE_BACKOFF s first
PULL_TRIES, PULL_BACKOFF, PULL_TIMEOUT = 3, 10.0, 120.0
PROBE_RETRIES, PROBE_BACKOFF = 3, 5.0
# One probe at a time in this process (Trial starts run it on the event loop, rechecks in
# threads), and the classes whose probe passed: never probed or cleared again (EgressProbe)
_PROBE_LOCK = threading.Lock()
_EGRESS_OK: set[type] = set()
# The variable Harbor's agents (Pi, Claude Code) pass the task's instruction in
_INSTRUCTION = re.compile(r"[A-Z][A-Z0-9_]*_INSTRUCTION_[0-9A-F]{32}")


# `compose exec`'s flags that take a value (docker compose's and podman-compose 1.5's), and
# those that set its pseudo-TTY (`-t`/`--tty`: docker compose's, to ask for one)
_EXEC_VALUE_FLAGS = frozenset({"-e", "--env", "-w", "--workdir", "-u", "--user", "--index"})
_EXEC_TTY_FLAGS = frozenset({"-T", "--no-TTY", "-t", "--tty"})


def _exec_flags(command):
    """The flags of a `compose exec` argv (`command[0] == "exec"`) before its service (or a `--`
    before it). Each flag: (its index, its name, the index of its value or None, the prefix
    before the value in that argument): `-e NAME=v` is (i, "-e", i + 1, ""), `--env=NAME=v`
    (i, "--env", i, "--env="), `-eNAME=v` (i, "-e", i, "-e"). The command run in the container,
    after the service, is never read."""
    flags, i = [], 1
    while i < len(command) and command[i].startswith("-") and command[i] != "--":
        arg = command[i]
        if arg in _EXEC_VALUE_FLAGS:
            flags.append((i, arg, i + 1 if i + 1 < len(command) else None, ""))
            i += 2
            continue
        name, eq, _ = arg.partition("=")
        if arg.startswith("--") and eq and name in _EXEC_VALUE_FLAGS:
            flags.append((i, name, i, name + "="))
        elif not arg.startswith("--") and len(arg) > 2 and arg[:2] in _EXEC_VALUE_FLAGS:
            flags.append((i, arg[:2], i, arg[:2]))
        else:
            flags.append((i, name, None, None))
        i += 1
    return flags


def _sets_tty(flag):
    """Whether an exec flag says whether to allocate a pseudo-TTY: one of _EXEC_TTY_FLAGS, or
    a bundle of boolean short flags that holds one (`-iT`, `-it`)."""
    return flag in _EXEC_TTY_FLAGS or (
        not flag.startswith("--") and set(flag[1:]) <= set("dit") | {"T"}
        and bool(set(flag[1:]) & {"t", "T"}))


class _EnvOffArgv:
    """Harbor's `compose exec -e NAME=value` (the agent's env: the inference key, resource
    tokens) puts the value in an argv every user of the node reads (`ps`). For the agent's env
    names (`secret_names`, from the adapter) and every sensitive-looking one (Harbor's
    `is_sensitive_env_key`: the key Harbor's Pi passes as OPENAI_API_KEY, a task's *_TOKEN), and
    for the variable Harbor's agents pass the task instruction in (`_INSTRUCTION`), it passes
    `-e NAME`, and the value goes in the compose process's own environment, which podman and
    docker read a bare NAME from (podman-compose 1.5: `--env NAME`). Any other name (a task's
    PATH or STORAGE_DRIVER, which would steer the host's compose there) keeps
    `-e NAME=value`."""

    def __init__(self, *args, secret_names=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._secret_names = frozenset(secret_names)

    def keep_off_argv(self, names):
        """Pass `names` by name only from now on too (the verifier's secrets: legion.harbor.verifier)."""
        self._secret_names |= frozenset(names)

    async def _run_docker_compose_command(self, command, *args, **kwargs):
        if command[:1] in (["build"], ["pull"], ["up"]) and (
            token := (secret_env().get("HF_TOKEN") or "").strip()
        ):
            return await self._with_registry_auth(token, command, *args, **kwargs)
        if command[:1] != ["exec"]:
            return await super()._run_docker_compose_command(command, *args, **kwargs)
        command, values = list(command), {}
        for _, flag, at, prefix in _exec_flags(command):  # whatever other flags come first
            if flag not in ("-e", "--env") or at is None:
                continue
            name, eq, value = command[at][len(prefix):].partition("=")
            if eq and (name in self._secret_names or is_sensitive_env_key(name)
                       or _INSTRUCTION.fullmatch(name)):
                values[name], command[at] = value, prefix + name
        token = _EXEC_ENV.set(values)  # per task: concurrent execs keep their own
        try:
            return await super()._run_docker_compose_command(command, *args, **kwargs)
        finally:
            _EXEC_ENV.reset(token)

    async def _with_registry_auth(self, token, command, *args, **kwargs):
        # Keep credentials outside the run and build context even if TMPDIR is in either.
        with tempfile.TemporaryDirectory(prefix="legion-registry-", dir="/tmp") as directory:
            podman_cli = type(self).runtime().compose[-1:] == ("--in-pod=false",)
            overrides = compose_auth(Path(directory), token, os.environ, podman=podman_cli)
            scrubber = Scrubber.of([token, basic_auth(token)])

            def redact(text):
                return scrubber.sub(text.encode()).decode()

            context = _REGISTRY_ENV.set(overrides)
            try:
                result = await super()._run_docker_compose_command(command, *args, **kwargs)
            except RuntimeError as exc:
                if (message := redact(str(exc))) != str(exc):
                    raise RuntimeError(message) from None
                raise
            finally:
                _REGISTRY_ENV.reset(context)
            for field in ("stdout", "stderr"):
                if (value := getattr(result, field)) is not None:
                    setattr(result, field, redact(value))
            return result

    def _compose_env_vars(self, include_os_env=True):
        env = super()._compose_env_vars(include_os_env=include_os_env)
        # A task's explicit env is independent of the worker's registry credentials.
        if include_os_env and not any("HF_TOKEN" in source for source in (
            self._compose_task_env or {}, self._persistent_env or {},
        )):
            env.pop("HF_TOKEN", None)
        return {**env, **(_REGISTRY_ENV.get() or {}), **(_EXEC_ENV.get() or {})}


class EgressProbeFailed(InfraError):
    """Harbor's egress kernel probe failed on this worker: a task with a non-public network
    policy cannot start here (legion.models.INFRA_STOP_REASONS)."""

    reason = "egress_probe_failed"


class EgressProbe:
    """Harbor 0.27 runs a container of `_EGRESS_CONTROL_KERNEL_PROBE_IMAGE` when it builds the
    environment of a task with a non-public network policy (allowlist, no network), caches the
    answer for the process (`functools.cache`) and takes any failure, a pull that timed out on a
    busy node included, for a kernel without egress control. Every such Trial on the worker then
    failed at start until run_timeout (#218). Here a cached False raises EgressProbeFailed
    instead, which the adapter answers with `recheck_egress` (the cache cleared, the probe run
    again with backoff) before the Trial fails. Probes and clears take turns (_PROBE_LOCK), and
    once a probe passes the class is kept as passed (_EGRESS_OK): a concurrent start's slower
    False can neither clear nor overwrite it. The worker pulls the image once at its Harbor
    setup (`pull_probe_image`)."""

    @classmethod
    def egress_supported(cls, again: bool = False) -> bool:
        """Harbor's probe, cached as Harbor caches it; `again`: its cached False cleared first.
        True for good once any probe of this class passed."""
        if cls in _EGRESS_OK:
            return True
        with _PROBE_LOCK:
            if cls in _EGRESS_OK:  # passed while this call waited
                return True
            if again:
                DockerEnvironment._egress_control_kernel_support.cache_clear()  # every class's
            if super()._egress_control_kernel_support():
                _EGRESS_OK.add(cls)
                return True
            return False

    @classmethod
    def _egress_control_kernel_support(cls) -> bool:
        if cls.egress_supported():
            return True
        raise EgressProbeFailed(
            f"{cls.__name__}: Harbor's egress kernel probe ({cls._EGRESS_CONTROL_KERNEL_PROBE_IMAGE}) "
            "failed on this worker, so a task with a non-public network policy cannot start")


async def recheck_egress(cls: type[EgressProbe]) -> bool:
    """After EgressProbeFailed: clear Harbor's cached answer and run its probe again (in a
    thread: it blocks up to 30 s), up to PROBE_RETRIES times with backoff. True once it passes,
    here or in a concurrent start (then kept); False leaves the False cached, for the next
    Trial start to recheck."""
    for n in range(PROBE_RETRIES + 1):
        if await asyncio.to_thread(cls.egress_supported, n > 0):
            if n:
                log.info("%s: egress kernel probe passed on retry %d", cls.__name__, n)
            return True
        if n == PROBE_RETRIES:
            log.error("%s: egress kernel probe failed %d times", cls.__name__, n + 1)
            return False
        delay = PROBE_BACKOFF * 2 ** n
        log.warning("%s: egress kernel probe failed; retry %d of %d in %.0f s, its cached "
                    "answer cleared", cls.__name__, n + 1, PROBE_RETRIES, delay)
        await asyncio.sleep(delay)
    return False


async def _engine(cls: type[DockerEnvironment], *args: str, timeout: float) -> tuple[int, str]:
    """Run the engine of `cls` (docker, podman): its exit status and the end of its stderr."""
    try:
        process = await asyncio.create_subprocess_exec(
            *cls._engine_cmd(*args), stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE)
    except OSError as e:
        return -1, str(e)
    try:
        async with asyncio.timeout(timeout):
            _, err = await process.communicate()
    except TimeoutError:
        return -1, f"timed out after {timeout:.0f} s"
    finally:  # timed out or cancelled (the worker exits): no engine process left behind
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await asyncio.shield(process.wait())
    return process.returncode, err.decode(errors="replace").strip()[-300:]


async def pull_probe_image(backend: str) -> bool:
    """Pull Harbor's egress probe image (`_EGRESS_CONTROL_KERNEL_PROBE_IMAGE`) into the engine
    of `backend` once, as the worker's Harbor setup starts, so the probe does not pull it under
    load within its 30 s. Up to PULL_TRIES pulls with backoff; the result is logged, and a
    failure only leaves the pull to the probe. True when the image is there; a backend with no
    local engine (hf-sandbox, e2b) has nothing to pull."""
    cls = ENGINES.get(backend)
    if cls is None:
        return True
    image = cls._EGRESS_CONTROL_KERNEL_PROBE_IMAGE
    if (await _engine(cls, "image", "inspect", image, timeout=60))[0] == 0:
        log.info("egress probe image %s already on this %s engine", image, backend)
        return True
    for n in range(PULL_TRIES):
        start = asyncio.get_running_loop().time()
        code, err = await _engine(cls, "pull", image, timeout=PULL_TIMEOUT)
        if code == 0:
            log.info("pulled the egress probe image %s (%s, try %d, %.1f s)", image, backend,
                     n + 1, asyncio.get_running_loop().time() - start)
            return True
        if n + 1 < PULL_TRIES:
            delay = PULL_BACKOFF * 2 ** n
            log.warning("pull of the egress probe image %s failed (%s, try %d of %d): %s; "
                        "again in %.0f s", image, backend, n + 1, PULL_TRIES, err, delay)
            await asyncio.sleep(delay)
        else:
            log.error("pull of the egress probe image %s failed %d times (%s): %s; the probe "
                      "pulls it itself", image, PULL_TRIES, backend, err)
    return False


class _RetryTransfer:
    """Retry Harbor's excluded-directory tar when the source changes during the read."""

    async def service_exec(self, command, **kwargs):
        archives = _TRANSFER_ARCHIVES.get()
        if archives is not None and command.startswith("tar czf "):
            archives.append((shlex.split(command)[2], kwargs.get("service")))
        return await super().service_exec(command, **kwargs)

    async def _download_dir_with_exclusions_impl(self, *, source_dir, target_dir, exclude, service):
        for attempt in range(3):
            archives = []
            token = _TRANSFER_ARCHIVES.set(archives)
            try:
                return await super()._download_dir_with_exclusions_impl(
                    source_dir=source_dir, target_dir=target_dir, exclude=exclude, service=service)
            except RuntimeError as exc:
                for path, target_service in archives:
                    try:
                        cleanup = await super().service_exec(
                            f"rm -f {shlex.quote(path)}", service=target_service, timeout_sec=120, user="root")
                        if cleanup.return_code:
                            self.logger.warning("Failed to remove transfer archive %s", path)
                    except Exception as cleanup_exc:  # best effort; retain the transfer error
                        self.logger.warning("Failed to remove transfer archive %s: %s", path, cleanup_exc)
                if (attempt == 2 or not str(exc).startswith(
                        f"Failed to create transfer archive for {source_dir!r} with code 1:")):
                    raise
                self.logger.warning("%s changed during artifact transfer; retrying (%d/2)", source_dir, attempt + 1)
                await asyncio.sleep(0.2 * (attempt + 1))
            finally:
                _TRANSFER_ARCHIVES.reset(token)


class Docker(_RetryTransfer, EgressProbe, _EnvOffArgv, DockerEnvironment):
    """With `host_alias` (resources.gateway), `host.docker.internal` names this machine in the
    Trial, as podman's own host.containers.internal does (config.HOST_ALIASES). It goes on the
    service that owns `main`'s network: docker refuses extra_hosts on a container that shares
    another's (Harbor's egress sidecar), which then uses that one's /etc/hosts."""

    _host_alias = None

    def __init__(self, *args, host_alias=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._wants_host_alias = host_alias

    @property
    def _docker_compose_paths(self):
        if not self._wants_host_alias:
            return super()._docker_compose_paths
        if self._host_alias is None:
            # shortcut: a task whose own main sets network_mode service:X fails to start (docker
            # refuses extra_hosts there); put the alias on X if a task ever needs that
            owner = (self._EGRESS_CONTROL_SERVICE_NAME if self._enable_egress_control
                     and MAIN_SERVICE_NAME in self._egress_controlled_service_names()
                     else MAIN_SERVICE_NAME)
            self._host_alias_dir = tempfile.TemporaryDirectory(prefix="legion-host-alias-")
            self._host_alias = Path(self._host_alias_dir.name) / "host-alias.json"
            self._host_alias.write_text(json.dumps({"services": {owner: {
                "extra_hosts": [f"{HOST_ALIASES['docker']}:host-gateway"]}}}))
        return [*super()._docker_compose_paths, self._host_alias]


class Podman(_RetryTransfer, EgressProbe, _EnvOffArgv, PodmanEnvironment):
    """Harbor 0.27's docker environment runs `compose exec` with no TTY flag (every agent and
    verifier command) and expects no pseudo-TTY, as docker compose does when its stdin is not a
    terminal; podman-compose 1.5 allocates one unless it gets `-T`, and the TTY's CRLF line ends
    break Harbor's parsing of the output (Codex's `CODEX_RUNTIME_ID` line). So an exec with no
    TTY flag gets `-T`. Harbor's `--no-TTY` (the egress sidecar's `network-policy` call, for a
    task with a non-public network policy), which podman-compose rejects (it knows only `-T`),
    becomes `-T`. Only the flags before the service are read or changed: the command run in the
    container is left alone, and an explicit `-t`/`--tty` is kept.

    When Harbor picked the podman-compose 1.x dialect (`podman compose` running podman-compose,
    or podman-compose alone), compose runs as legion.harbor.podman_compose: legion's pinned
    podman-compose, which interpolates a bare exec `--env NAME` from the environment (podman-
    compose 1.5 interpolated it as unset). A Compose V2 provider gets the commands as they are."""

    @classmethod
    @functools.cache
    def runtime(cls):
        runtime = super().runtime()
        if runtime.compose[-1:] != ("--in-pod=false",):  # not podman-compose 1.x (Harbor's)
            return runtime
        return dataclasses.replace(runtime, compose=(
            sys.executable, "-I", "-m", "legion.harbor.podman_compose", "--in-pod=false"))

    async def _run_docker_compose_command(self, command, *args, **kwargs):
        if command[:1] == ["exec"]:
            command = list(command)
            flags = _exec_flags(command)
            for i, flag, _, _ in flags:
                if flag == "--no-TTY":
                    command[i] = "-T"
            if not any(_sets_tty(flag) for _, flag, at, _ in flags if at is None):
                command.insert(1, "-T")
        return await super()._run_docker_compose_command(command, *args, **kwargs)


def sandbox_name(session_id: str, image: str) -> str:
    """A short, stable job name. The Hub derives one from the image's last path segment, which
    for `repo@sha256:<64 hex>` is over the 100-character `labels.name` limit."""
    return f"{re.sub(r'[^a-zA-Z0-9_-]', '-', session_id)[:60]}-{hashlib.sha256(image.encode()).hexdigest()[:8]}"


class HFSandbox(_RetryTransfer, hf_sandbox.HFSandboxEnvironment):
    """Harbor 0.27.0 with Legion's worker token and static egress policy (the billing namespace
    is Harbor's `namespace` option)."""

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        # sbx-server resolves exact names once at creation. Wildcards need live DNS.
        return EnvironmentCapabilities(
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            network_allowlist_ipv4_addresses=True,
            network_allowlist_ipv6_addresses=True,
            network_allowlist_ipv4_cidrs=True,
            network_allowlist_ipv6_cidrs=True,
            dynamic_network_policy=False,
        )

    async def start(self, force_build: bool) -> None:
        image = self.task_env_config.docker_image
        if image is None:
            raise ValueError(
                "HF Sandbox requires a prebuilt Docker image. "
                "Set [environment].docker_image in task.toml."
            )
        match self.network_policy.network_mode:
            case NetworkMode.PUBLIC:
                network = None
            case NetworkMode.NO_NETWORK:
                network = "none"
            case NetworkMode.ALLOWLIST:
                # An empty list denies all connections. The Hub checks the exact policy echo.
                network = {"allow": self.network_policy.allowed_hosts}
            case mode:
                raise ValueError(f"Unsupported HF Sandbox network mode: {mode}")
        self._sandbox = await asyncio.to_thread(
            hf_sandbox.Sandbox.create,
            image=image,
            flavor=self._flavor,
            network=network,
            idle_timeout=self._idle_timeout,
            namespace=self._namespace,
            forward_hf_token=self._forward_hf_token,
            labels={"name": sandbox_name(self.session_id, image)},
            token=secret_env().get("HF_TOKEN") or None,
        )
        try:
            if workdir := self.task_env_config.workdir:
                await asyncio.to_thread(self._sandbox.files.mkdir, workdir)
            # The image must provide a writable /logs parent. All commands use the
            # same uid, so no chmod is needed on directories provided by the image.
            result = await self.ensure_dirs(self._mount_targets(writable_only=True), chmod=False)
            if result and result.return_code:
                raise RuntimeError("HF Sandbox needs writable Harbor log directories in the "
                                   f"image: {result.stderr or result.stdout}")
            await self._upload_environment_dir_after_start()
        except Exception:
            try:  # not left running until its idle timeout
                await asyncio.to_thread(self._sandbox.kill)
            except Exception as kill_exc:
                self.logger.error(f"Failed to kill HF Sandbox during cleanup: {kill_exc}")
            self._sandbox = None
            raise

    @staticmethod
    def supports_user(user: str | int | None) -> bool:
        """Harbor's root aliases select the sandbox user without elevating privileges."""
        return user is None or str(user) in ("root", "0")

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        # Dedicated sandboxes run every command as one unprivileged uid, including
        # Harbor's "root" setup calls. runuser cannot switch uid, and switching would
        # also prevent the allowlist supervisor from checking connect().
        user = self._resolve_user(user)
        if not self.supports_user(user):
            raise ValueError(f"HF Sandbox cannot switch users to {user!r}. "
                             "Remove user from task.toml [agent], [verifier] and step overrides.")
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec,
                                  user="root")  # resolved here: Harbor's default_user not again

    async def upload_dir(self, source_dir, target_dir: str) -> None:
        """Extract as the sandbox user, ignoring the worker's archive ownership."""
        sandbox = self._require_sandbox()
        remote_tar = f"/tmp/.hb-upload-{uuid.uuid4().hex[:8]}.tar.gz"
        buffer = await asyncio.to_thread(pack_dir_to_bytes, source_dir, compress=True)
        await asyncio.to_thread(sandbox.files.write, remote_tar, buffer.getvalue())
        tar, target = shlex.quote(remote_tar), shlex.quote(target_dir)
        # Harbor packs "." and "./...". Strip that component to skip the root entry:
        # GNU tar 1.35 still tries to chmod a sticky /tests with --no-overwrite-dir alone.
        result = await self.exec(
            f"mkdir -p {target} && tar --no-same-owner --no-overwrite-dir "
            f"--strip-components=1 -xzf {tar} -C {target}"
            f" && rm -f {tar}", timeout_sec=120, user="root")
        if result.return_code != 0:
            raise RuntimeError(f"Failed to extract upload archive into {target_dir!r}: "
                               f"{result.stderr or result.stdout}")


class E2B(_RetryTransfer, e2b.E2BEnvironment):
    """Harbor 0.27's E2B, which builds a template once per process itself."""


ENGINES = {"docker": Docker, "podman": Podman}  # backend -> the class, on a local engine
ENVIRONMENTS = {"docker": "legion.harbor.envs:Docker", "podman": "legion.harbor.envs:Podman",
                "hf-sandbox": "legion.harbor.envs:HFSandbox",
                "e2b": "legion.harbor.envs:E2B",
                "boxd": "harbor.environments.boxd:BoxdEnvironment"}  # backend -> import_path
