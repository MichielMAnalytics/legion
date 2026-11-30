"""legion.harbor.envs, built through Harbor's factory as a Trial builds them: HFSandbox on a
fake Sandbox.create (`kwargs.namespace` and the secrets file's HF token reach it; unset: None,
Harbor's default), and the docker and podman environments on a fake subprocess (no secret value
in an argv)."""

import asyncio
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import podman_compose
import pytest
from harbor.environments import e2b, hf_sandbox, podman
from harbor.environments.base import ExecResult
from harbor.environments.docker import docker, runtime
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from legion import secrets_file
from legion.harbor import envs, launch
from legion.harbor import podman_compose as compose_wrapper
from legion.harbor.config import Config
from legion.harbor.envs import ENVIRONMENTS, HFSandbox, sandbox_name

EXAMPLES = Path(__file__).parent / "examples"


@pytest.mark.parametrize("kwargs, namespace, file_token, token", [
    ({}, None, None, None),
    ({"namespace": "my-org", "flavor": "cpu-upgrade"}, "my-org", "hf_from_file", "hf_from_file"),
])
async def test_namespace_and_token_reach_sandbox_create(
    monkeypatch, tmp_path, kwargs, namespace, file_token, token
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(secrets_file, "_secrets", {"HF_TOKEN": file_token} if file_token else {})
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(files=SimpleNamespace(mkdir=lambda path: None))

    monkeypatch.setattr(hf_sandbox.Sandbox, "create", staticmethod(create))
    monkeypatch.setattr(HFSandbox, "ensure_dirs", lambda self, dirs: _done())
    monkeypatch.setattr(HFSandbox, "_upload_environment_dir_after_start", lambda self: _done())
    (tmp_path / "environment").mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="hf-sandbox", import_path="legion.harbor.envs:HFSandbox",
                               kwargs=kwargs),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"))
    assert isinstance(env, HFSandbox)
    await env.start(force_build=False)
    (kw,) = calls
    assert (kw["namespace"], kw["token"], kw["image"]) == (namespace, token, "python:3.12")
    assert kw["flavor"] == kwargs.get("flavor", "cpu-basic")
    assert kw["labels"]["name"].startswith("s-")


RUN = """runuser -u "$(id -nu {})" -- bash -c "ulimit -Sn $(ulimit -Sn); "'echo "$HOME"'"""


@pytest.mark.parametrize("user, default, wrapped", [
    ("ant", None, RUN.format("ant")),
    (1001, None, RUN.format(1001)),
    (None, "ant", RUN.format("ant")),
    ("root", "ant", 'echo "$HOME"'), (0, None, 'echo "$HOME"'), (None, None, 'echo "$HOME"'),
])
async def test_exec_runs_as_the_requested_user(monkeypatch, tmp_path, user, default, wrapped):
    """Harbor 0.27.0's hf-sandbox runs every command as root: legion's wraps a user's. The
    upload extracts as root, Harbor's download packs as the default user."""
    calls = []

    async def exec(self, command, **kw):
        calls.append((command, kw))
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(hf_sandbox.HFSandboxEnvironment, "exec", exec)
    (tmp_path / "environment").mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="hf-sandbox", import_path=ENVIRONMENTS["hf-sandbox"]),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"))
    with env.with_default_user(default):
        await env.exec('echo "$HOME"', cwd="/w", env={"A": "1"}, timeout_sec=5, user=user)
    assert calls == [(wrapped, {"cwd": "/w", "env": {"A": "1"}, "timeout_sec": 5,
                                "user": "root"})]
    if (user, default) != ("ant", None):
        return
    calls.clear()  # once: the transfers' user
    env._sandbox = SimpleNamespace(files=SimpleNamespace(write=lambda *a: None,
                                                         read=lambda *a: b""))
    monkeypatch.setattr(hf_sandbox, "extract_dir_from_bytes", lambda *a: None)
    with env.with_default_user("ant"):
        await env.upload_dir(tmp_path / "environment", "/tests")
        await env.download_dir("/logs/agent", tmp_path / "down")
    assert [c.split()[0] for c, _ in calls] == ["mkdir", "runuser", "runuser"]


def test_sandbox_name_is_short_for_a_digest_image():
    image = "ghcr.io/org/img@sha256:" + "a" * 64
    name = sandbox_name("trial/x" * 30, image)
    assert len(name) <= 100 and re.fullmatch(r"[A-Za-z0-9_-]+", name)
    assert name == sandbox_name("trial/x" * 30, image) != sandbox_name("trial/x" * 30, "other")


async def test_e2b_trials_of_one_task_build_its_template_once(monkeypatch, tmp_path):
    """Two Trials starting at once on legion's E2B environment (ENVIRONMENTS["e2b"]): one
    builds the template, the other waits for it (E2B cancels a build when a second one of the
    same template starts). legion relies on Harbor for this since 0.27."""
    built, builds = {}, []

    async def build(self, replacing=None):
        builds.append(self._tag_ref)
        await asyncio.sleep(0)  # the other Trial's turn, mid-build
        built[self._tag_ref] = "b1"
        return "b1", False

    async def resolve(self):
        return built.get(self._tag_ref)

    async def create(self):
        self._sandbox = object()

    monkeypatch.setattr(e2b.E2BEnvironment, "_build_template", build)
    monkeypatch.setattr(e2b.E2BEnvironment, "_resolve_tag", resolve)
    monkeypatch.setattr(e2b.E2BEnvironment, "_create_sandbox", create)
    monkeypatch.setattr(e2b.E2BEnvironment, "_prepare_sandbox", lambda self: _done())
    (tmp_path / "environment").mkdir()

    def env(session):
        return EnvironmentFactory.create_environment_from_config(
            TrialEnvironmentConfig(type="e2b", import_path=ENVIRONMENTS["e2b"],
                                   kwargs={"sandbox_timeout_sec": 3600, "renew_interval_sec": 0}),
            environment_dir=tmp_path / "environment", environment_name="t", session_id=session,
            trial_paths=TrialPaths(tmp_path / session),
            task_env_config=EnvironmentConfig(docker_image="python:3.12"))

    a, b = env("a"), env("b")
    await asyncio.gather(a.start(force_build=False), b.start(force_build=False))
    assert len(builds) == 1 and a.template_ref == b.template_ref


async def _done():
    return None


def test_the_copied_start_matches_the_pinned_harbor():
    """HFSandbox.start is Harbor 0.27.0's, copied: a Harbor upgrade must re-copy it (and check
    that _EnvOffArgv still sees `compose exec -e NAME=value`, and whether Podman still needs
    `--no-TTY` rewritten and `-T` added). legion.harbor.verifier relies on Harbor's Verifier.verify merging
    `[verifier.env]` and resolving it through harbor.verifier.verifier.resolve_env_vars (which it
    makes a no-op inside its verify) as 0.27.0 does, and on its factory dropping
    `skip_tests_upload`. HFSandbox.exec relies on Harbor's ignoring `user` (and
    HFSandbox.upload_dir is Harbor's, copied). legion.harbor.podman_compose patches
    podman-compose 1.5's rec_subs."""
    assert importlib.metadata.version("harbor") == "0.27.0"
    assert importlib.metadata.version("podman-compose") == "1.5.0"


def compose(monkeypatch, tmp_path, backend, secret_names, config=None, host_alias=False,
            **env_kwargs):
    """legion's docker or podman environment, as a worker's Trial builds it (or from `config`;
    `host_alias`: docker's behind a gateway), on a fake subprocess; the list gets each compose
    call's (argv, env)."""
    runs = []

    async def spawn(*argv, env=None, **kw):
        runs.append((argv, env))
        await asyncio.sleep(0.01)  # the other exec runs meanwhile
        return SimpleNamespace(argv=argv)

    async def collect(self, process, **kw):
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(docker.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_buffered_output", collect)
    monkeypatch.setattr(docker.DockerEnvironment, "_collect_streamed_output", collect)
    (tmp_path / "environment").mkdir()
    return runs, EnvironmentFactory.create_environment_from_config(
        config or TrialEnvironmentConfig(type=backend, import_path=ENVIRONMENTS[backend],
                                         kwargs={"secret_names": secret_names}
                                         | ({"host_alias": True} if host_alias else {})),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"), **env_kwargs)


@pytest.mark.parametrize("backend", ["docker", "podman"])
async def test_no_secret_value_in_any_argv(monkeypatch, tmp_path, backend):
    """Every compose exec (the agent's env holds the inference key and resource tokens) passes
    `-e NAME` only; the values reach the compose process through its environment. Concurrent
    execs keep their own values, and a non-exec command gets none."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    runs, env = compose(monkeypatch, tmp_path, backend, ["HF_TOKEN", "PLAIN", "DOCKER_TOKEN"])
    await asyncio.gather(
        env.exec("pi --print hi", env={"HF_TOKEN": "s3cret-a", "PLAIN": "x=1", "PATH": "/t/bin",
                                       "STORAGE_DRIVER": "vfs", "DOCKER_TOKEN": "s3cret-c",
                                       "VERIFIER_API_KEY": "s3cret-d"}, user="agent"),
        env.exec("true", env={"HF_TOKEN": "s3cret-b"}, cwd="/app"))
    await env._run_docker_compose_command(["ps"])
    # other flags before `-e` (podman's `-T`, Harbor's `--no-TTY`) and `--env=` keep it off too
    await env._run_docker_compose_command(
        ["exec", "--no-TTY", "-w", "/app", "-e", "OPENAI_API_KEY=s3cret-e",
         "--env=HF_TOKEN=s3cret-f", "main", "sh", "-c", "echo -e X=s3cret-g"])
    (a, env_a), (b, env_b), (ps, env_ps), (c, env_c) = runs
    for argv in (a, b, ps):
        assert not any("s3cret" in arg for arg in argv), argv
    tty = ("-T",) if backend == "podman" else ()  # podman-compose: no pseudo-TTY
    assert a[a.index("exec"):][:15 + len(tty)] == (
        "exec", *tty, "-e", "HF_TOKEN", "-e", "PLAIN", "-e", "PATH=/t/bin", "-e",
        "STORAGE_DRIVER=vfs", "-e", "DOCKER_TOKEN", "-e", "VERIFIER_API_KEY", "-u", "agent")
    assert c[c.index("exec"):] == (
        "exec", "-T" if backend == "podman" else "--no-TTY", "-w", "/app", "-e",
        "OPENAI_API_KEY", "--env=HF_TOKEN", "main", "sh", "-c", "echo -e X=s3cret-g")
    assert (env_c["OPENAI_API_KEY"], env_c["HF_TOKEN"]) == ("s3cret-e", "s3cret-f")
    assert (env_a["HF_TOKEN"], env_a["PLAIN"], env_b["HF_TOKEN"]) == ("s3cret-a", "x=1", "s3cret-b")
    # only the agent's own names move: a task's PATH or STORAGE_DRIVER never steers the host
    assert env_a.get("PATH") != "/t/bin" and "STORAGE_DRIVER" not in env_a
    assert "-e" in b and "PLAIN" not in env_b and "HF_TOKEN" not in env_ps
    assert not any("host-alias" in arg for arg in ps)  # docker's, only behind a gateway:
    if backend == "docker":  # on main, when no egress sidecar owns its network
        (tmp_path / "gw").mkdir()
        _, env = compose(monkeypatch, tmp_path / "gw", backend, [], host_alias=True)
        assert json.loads(env._docker_compose_paths[-1].read_text()) == {
            "services": {"main": {"extra_hosts": ["host.docker.internal:host-gateway"]}}}


@pytest.mark.parametrize("standalone", [False, True], ids=["worker", "standalone"])
@pytest.mark.parametrize("backend, flag", [("docker", "--no-TTY"), ("podman", "-T")])
async def test_network_policy_exec_flag(monkeypatch, tmp_path, backend, flag, standalone):
    """Harbor's `compose exec --no-TTY` (a non-public network policy, set on the egress sidecar)
    reaches podman-compose, which rejects `--no-TTY`, as `-T`; docker keeps `--no-TTY`. Both for
    a worker's Trial and a standalone one (launch.environment_config: `run_experiment`)."""
    # the probe runs a container on the engine's kernel
    monkeypatch.setattr(docker.DockerEnvironment, "_egress_control_kernel_support",
                        classmethod(lambda cls: True))
    config = None
    if standalone:
        spec = Config.load(EXAMPLES / "pi-hf.yaml")
        spec.environment.backend = backend
        config = launch.environment_config(spec)
    runs, env = compose(monkeypatch, tmp_path, backend, [], config,
                        host_alias=backend == "docker" and not standalone,
                        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    await env.set_network_policy(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                                               allowed_hosts=["example.com"]))
    (argv, _), = runs
    assert argv[argv.index("exec"):] == ("exec", flag, "harbor-docker-egress-control-sidecar",
                                         "network-policy", "allow", "example.com")
    if backend == "docker" and not standalone:  # on the sidecar, whose /etc/hosts main shares
        services = json.loads(env._docker_compose_paths[-1].read_text())["services"]
        assert list(services) == ["harbor-docker-egress-control-sidecar"]


@pytest.mark.parametrize(("command", "expected"), [
    # Harbor's agent and verifier exec: no TTY flag, so `-T`; the container's own flags stay
    (["-w", "/app", "-u", "1000", "main", "ls", "-t"],
     ["-T", "-w", "/app", "-u", "1000", "main", "ls", "-t"]),
    (["--", "main", "ls", "-t"], ["-T", "--", "main", "ls", "-t"]),
    (["--user", "-t", "main", "true"], ["-T", "--user", "-t", "main", "true"]),  # a value
    (["--no-TTY", "main", "true"], ["-T", "main", "true"]),  # podman-compose rejects --no-TTY
    (["-T", "main", "true"], ["-T", "main", "true"]),
    (["-t", "main", "bash"], ["-t", "main", "bash"]),  # a TTY asked for is kept
    (["--tty", "main", "bash"], ["--tty", "main", "bash"]),
    (["-it", "main", "bash"], ["-it", "main", "bash"]),
], ids=["harbor", "dashdash", "flag-value", "no-TTY", "T", "t", "tty", "it"])
async def test_podman_exec_gets_no_pseudo_tty(monkeypatch, tmp_path, command, expected):
    """podman-compose 1.5 allocates a pseudo-TTY for `exec` unless it gets `-T` (docker compose
    does not when its stdin is not a terminal), and its CRLF line ends break Harbor's parsing of
    an agent's output (Codex's `CODEX_RUNTIME_ID` line): an exec with no TTY flag gets `-T`."""
    runs, env = compose(monkeypatch, tmp_path, "podman", [])
    await env._run_docker_compose_command(["exec", *command])
    (argv, _), = runs
    assert list(argv[argv.index("exec") + 1:]) == expected


async def test_a_bare_exec_secret_interpolates_in_podman_compose(monkeypatch, tmp_path):
    """podman-compose 1.5 (the real provider, on a fake `podman` engine) gets the agent's
    secret as a bare `--env HF_TOKEN`, its value in the environment: a task compose file's
    `${HF_TOKEN:?required}` reads that value (podman-compose alone read it as unset and failed),
    and legion's own `--env` stays bare (the task's `environment:` is podman-compose's to pass)."""
    bin_dir, log = tmp_path / "bin", tmp_path / "podman.log"
    bin_dir.mkdir()
    (bin_dir / "podman").write_text(
        '#!/bin/sh\n[ "$1" = --version ] && { echo "podman version 4.9.3"; exit 0; }\n'
        f'printf "%s\\n" "$*" >> {log}\n')
    (bin_dir / "podman").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # Harbor's pick on a host with podman-compose 1.x only (its probe runs podman)
    monkeypatch.setattr(podman, "resolve_podman_runtime",
                        lambda: runtime._podman_compose_1x(("podman-compose",)))
    for cached in (podman.PodmanEnvironment.runtime, envs.Podman.runtime):
        cached.__func__.cache_clear()
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "docker-compose.yaml").write_text(
        "services:\n  main:\n    environment:\n      TOKEN: ${HF_TOKEN:?required}\n")
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="podman", import_path=ENVIRONMENTS["podman"],
                               kwargs={"secret_names": ["HF_TOKEN"]}),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"))
    try:
        result = await env.exec("true", env={"HF_TOKEN": "s3cret"})
    finally:
        for cached in (podman.PodmanEnvironment.runtime, envs.Podman.runtime):
            cached.__func__.cache_clear()
    assert result.return_code == 0, result.stdout
    (exec_argv,) = [line for line in log.read_text().splitlines() if line.startswith("exec ")]
    assert "--env TOKEN=s3cret " in exec_argv  # the compose file, interpolated
    assert "--env HF_TOKEN " in exec_argv and "HF_TOKEN=" not in exec_argv
    assert "--tty" not in exec_argv.split()  # no pseudo-TTY: Harbor's output keeps its LF ends


@pytest.mark.parametrize(("caller_value", "expected"), [(None, "1"), ("0", "0")])
def test_podman_compose_preserves_or_defaults_network_compat(monkeypatch, caller_value, expected):
    key = "PODMAN_COMPOSE_DEFAULT_NET_BEHAVIOR_COMPAT"
    monkeypatch.setenv(key, caller_value or "")
    if caller_value is None:
        monkeypatch.delenv(key)
    seen = []
    monkeypatch.setattr(podman_compose, "main", lambda: seen.append(os.environ.get(key)))
    # Restore the provider's interpolation function after the wrapper patches it.
    monkeypatch.setattr(podman_compose, "rec_subs", podman_compose.rec_subs)

    compose_wrapper.main()

    assert seen == [expected]


def test_podman_compose_parses_implicit_default_network(monkeypatch, tmp_path):
    monkeypatch.delenv("PODMAN_COMPOSE_DEFAULT_NET_BEHAVIOR_COMPAT", raising=False)
    monkeypatch.delenv("PODMAN_COMPOSE_DOCKER_COMPOSE_COMPAT", raising=False)
    (tmp_path / "compose.yaml").write_text("""\
services:
  main:
    image: alpine
    networks: [default, internal_net]
networks:
  internal_net:
    internal: true
""")
    result = subprocess.run(
        [sys.executable, "-I", "-m", "legion.harbor.podman_compose",
         "--in-pod=false", "--dry-run", "-f", "compose.yaml", "config", "--services"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "main"


PROBE_IMAGE = docker.DockerEnvironment._EGRESS_CONTROL_KERNEL_PROBE_IMAGE


def fake_engine(monkeypatch, tmp_path, backend, *, probe_fails=0, fail_after=0, pulls_fail=0,
                present=False, pull_hangs=False):
    """A fake `docker` or `podman` first on PATH, which logs each call (the returned list reads
    the log): Harbor's egress probe (`container run <PROBE_IMAGE>`) fails its first
    `probe_fails` runs (-1: every run), each after `fail_after` s, `pull` its first
    `pulls_fail` (with `pull_hangs`, every pull runs until killed, its pid in `pull.pid`), and
    `image inspect` finds the image only when `present`. Harbor's probe cache starts empty
    (the `engine` fixture clears it again after the test)."""
    d = tmp_path / f"fake-{backend}"
    d.mkdir()
    log = d / "calls.log"
    (d / "probe-fails").write_text(str(probe_fails))
    (d / "pulls-fail").write_text(str(pulls_fail))
    (d / backend).write_text(f"""#!/bin/sh
printf '%s\\n' "$*" >> {log}
fail() {{  # decrement the counter in $1; fail while it was positive (or negative: always)
    n=$(cat "{d}/$1"); [ "$n" = 0 ] && return 1
    [ "$n" -gt 0 ] && echo $((n - 1)) > "{d}/$1"; return 0
}}
case "$1 $2" in
    "image inspect") {"exit 0" if present else "exit 1"} ;;
    "container run") fail probe-fails && {{ sleep {fail_after}; echo "Trying to pull: i/o timeout" >&2; exit 125; }}; exit 0 ;;
    pull*) {f'echo $$ > "{d}/pull.pid"; exec sleep 60' if pull_hangs else ":"}; fail pulls-fail && {{ echo "i/o timeout" >&2; exit 125; }}; exit 0 ;;
esac
""")
    (d / backend).chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}:{os.environ['PATH']}")
    if backend == "podman":  # Harbor's pick on a host with podman-compose 1.x only
        monkeypatch.setattr(podman, "resolve_podman_runtime",
                            lambda: runtime._podman_compose_1x(("podman-compose",)))
        for cached in (podman.PodmanEnvironment.runtime, envs.Podman.runtime):
            cached.__func__.cache_clear()
    monkeypatch.setattr(envs, "PULL_BACKOFF", 0)
    monkeypatch.setattr(envs, "PROBE_BACKOFF", 0)
    docker.DockerEnvironment._egress_control_kernel_support.cache_clear()
    return lambda: log.read_text().splitlines() if log.exists() else []


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """fake_engine(backend, **kw) for this test; Harbor's caches cleared after it."""
    yield lambda backend, **kw: fake_engine(monkeypatch, tmp_path, backend, **kw)
    docker.DockerEnvironment._egress_control_kernel_support.cache_clear()
    for cached in (podman.PodmanEnvironment.runtime, envs.Podman.runtime):
        cached.__func__.cache_clear()


@pytest.mark.parametrize("backend", ["docker", "podman"])
async def test_the_probe_image_is_pulled_once_with_retries(engine, backend):
    """The worker's Harbor setup pulls Harbor's own probe image (its class attribute) into the
    engine, again after a failed pull; an image already there is not pulled."""
    calls = engine(backend, pulls_fail=2)
    assert await envs.pull_probe_image(backend)
    assert calls() == [f"image inspect {PROBE_IMAGE}"] + [f"pull {PROBE_IMAGE}"] * 3
    assert PROBE_IMAGE.startswith("alpine:") and "@sha256:" in PROBE_IMAGE


async def test_a_probe_image_pull_that_keeps_failing_is_logged_not_raised(engine, caplog):
    calls = engine("docker", pulls_fail=-1)
    assert not await envs.pull_probe_image("docker")
    assert calls().count(f"pull {PROBE_IMAGE}") == envs.PULL_TRIES
    assert f"failed {envs.PULL_TRIES} times" in caplog.text
    assert await envs.pull_probe_image("hf-sandbox")  # no local engine: nothing to pull


async def test_a_present_probe_image_is_not_pulled(engine):
    calls = engine("podman", present=True)
    assert await envs.pull_probe_image("podman")
    assert calls() == [f"image inspect {PROBE_IMAGE}"]


async def test_a_cancelled_pull_leaves_no_engine_process(engine, tmp_path):
    """The worker exits (HarborHost.close cancels the pull) while the engine still pulls: its
    process is killed and reaped, and the cancellation goes on."""
    engine("docker", pull_hangs=True)
    pid_file = tmp_path / "fake-docker" / "pull.pid"
    pull = asyncio.create_task(envs.pull_probe_image("docker"))
    for _ in range(500):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.01)
    pid = int(pid_file.read_text())
    pull.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pull
    with pytest.raises(ProcessLookupError):  # killed and reaped: no such pid left
        os.kill(pid, 0)


def allowlisted(tmp_path, backend, name):
    """legion's environment for a task with an allowlist policy, as a Trial builds it: Harbor
    runs its egress probe for it."""
    (tmp_path / name / "environment").mkdir(parents=True)
    return EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type=backend, import_path=ENVIRONMENTS[backend]),
        environment_dir=tmp_path / name / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / name / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                                     allowed_hosts=["example.com"]))


@pytest.mark.parametrize("backend", ["docker", "podman"])
async def test_a_failed_egress_probe_is_cleared_and_run_again(engine, tmp_path, backend):
    """Harbor caches its probe's False (here a pull timeout) for the process: legion's
    environment raises EgressProbeFailed for it rather than let every allowlist Trial fail on
    the network policy, and recheck_egress clears the cache and probes again. The passing
    answer stays cached: no probe for the next environment or recheck."""
    calls = engine(backend, probe_fails=1)
    probes = lambda: [c for c in calls() if c.startswith(f"container run --rm {PROBE_IMAGE}")]
    with pytest.raises(envs.EgressProbeFailed, match="egress kernel probe") as raised:
        allowlisted(tmp_path, backend, "t1")
    assert raised.value.reason == "egress_probe_failed" and len(probes()) == 1
    with pytest.raises(envs.EgressProbeFailed):  # Harbor's cached False: no new probe
        allowlisted(tmp_path, backend, "t2")
    assert len(probes()) == 1
    assert await envs.recheck_egress(envs.ENGINES[backend])
    assert len(probes()) == 2
    env = allowlisted(tmp_path, backend, "t3")
    assert env._enable_egress_control and env.capabilities.dynamic_network_policy
    assert await envs.recheck_egress(envs.ENGINES[backend])
    assert len(probes()) == 2  # True stays cached


async def test_a_probe_that_keeps_failing_is_retried_then_given_up(engine, caplog):
    calls = engine("docker", probe_fails=-1)
    assert not await envs.recheck_egress(envs.Docker)  # nothing cached yet: one probe more
    assert len([c for c in calls() if c.startswith("container run")]) == envs.PROBE_RETRIES + 1
    assert f"egress kernel probe failed {envs.PROBE_RETRIES + 1} times" in caplog.text


async def test_concurrent_starts_keep_a_passing_probe(engine, tmp_path, monkeypatch):
    """Two Trials start at once on a worker whose cached probe failed: one rechecks and its
    probe fails slowly, while the other's passes. The pass is kept: the slow False neither
    clears nor overwrites it, and the next environment starts with egress control."""
    calls = engine("docker", probe_fails=2, fail_after=1.5)
    monkeypatch.setattr(envs, "PROBE_RETRIES", 1)
    assert not await asyncio.to_thread(envs.Docker.egress_supported)  # Harbor's cached False

    async def start(name):  # as the adapter: create, recheck on EgressProbeFailed, create
        try:
            return await asyncio.to_thread(allowlisted, tmp_path, "docker", name)
        except envs.EgressProbeFailed:
            if not await envs.recheck_egress(envs.Docker):
                return None
            return await asyncio.to_thread(allowlisted, tmp_path, "docker", f"{name}-again")

    slow = asyncio.create_task(start("slow"))
    await asyncio.sleep(0.3)  # its slow failing probe runs
    fast = await start("fast")
    await slow
    assert fast is not None and fast._enable_egress_control
    env = allowlisted(tmp_path, "docker", "next")  # no EgressProbeFailed
    assert env._enable_egress_control
    assert len([c for c in calls() if c.startswith("container run")]) == 3
