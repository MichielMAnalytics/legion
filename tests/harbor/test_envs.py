"""legion.harbor.envs, built through Harbor's factory as a Trial builds them: HFSandbox on a
fake Sandbox.create (`kwargs.namespace` and the secrets file's HF token reach it; unset: None,
Harbor's default), and the docker and podman environments on a fake subprocess (no secret value
in an argv)."""

import asyncio
import importlib.metadata
import json
import os
import re
import shlex
import shutil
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
from harbor.environments.tar_transfer import pack_dir_to_bytes
from harbor.models.task.config import EnvironmentConfig, MCPServerConfig, NetworkMode, NetworkPolicy
from harbor.models.task.id import GitTaskId
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from huggingface_hub import SandboxCommandResult

from legion import secrets_file
from legion.harbor import envs, launch
from legion.harbor import podman_compose as compose_wrapper
from legion.harbor.agent import LegionPi
from legion.harbor.config import PI_VERSION, Config
from legion.harbor.envs import ENVIRONMENTS, HFSandbox, sandbox_name
from legion.harbor.harnesses.pi import ImagePi
from legion.harbor.sources import ResolvedTask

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
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    (tmp_path / "environment").mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="hf-sandbox", import_path="legion.harbor.envs:HFSandbox",
                               kwargs=kwargs),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"))
    assert isinstance(env, HFSandbox)
    await env.start(force_build=False)
    kw = sandbox.options
    assert (kw["namespace"], kw["token"], kw["image"]) == (namespace, token, "python:3.12")
    assert kw["flavor"] == kwargs.get("flavor", "cpu-basic")
    assert kw["labels"]["name"].startswith("s-")


class Sandbox:
    """Record the Hub requests without launching a Job."""

    def __init__(self, version=PI_VERSION, *, node=True, writable=True):
        self.node = node
        self.writable = writable
        self.killed = False
        self.version = version
        self.commands = []
        self.files = self
        self.uploads = []
        self.networks = []

    def create(self, **kwargs):
        self.networks.append(kwargs["network"])
        self.options = kwargs
        return self

    def kill(self):
        self.killed = True

    def read(self, path):
        return self.archive

    def mkdir(self, path):
        pass

    def write(self, path, data):
        self.uploads.append(path)
        self.last_upload = data

    def run(self, argv, **kwargs):
        assert argv[:2] == ["/bin/bash", "-c"]
        command = argv[2]
        self.commands.append(command)
        if not self.writable and command.startswith("mkdir -p /logs"):
            return SandboxCommandResult(1, "", "Permission denied")
        if "command -v node" in command and not self.node:
            return SandboxCommandResult(1, "", "")
        if "pi --print" in command:
            self.pi_env = kwargs["env"]
        if "pi --version" in command and "npm" not in command:
            return SandboxCommandResult(0 if self.version else 127, f"{self.version}\n", "")
        return SandboxCommandResult(0, "", "")


def sandbox_env(tmp_path, policy, **kwargs):
    return EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type="hf-sandbox", import_path=ENVIRONMENTS["hf-sandbox"]),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"), network_policy=policy,
        **kwargs)


HOSTS = ["example.org", "192.0.2.1", "2001:db8::1", "192.0.2.0/24", "2001:db8::/32"]


@pytest.mark.parametrize("mode, hosts, network", [
    ("public", [], None), ("no-network", [], "none"),
    ("allowlist", [], {"allow": []}), ("allowlist", HOSTS, {"allow": HOSTS}),
])
async def test_sandbox_network(monkeypatch, tmp_path, mode, hosts, network):
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    policy = NetworkPolicy(network_mode=mode, allowed_hosts=hosts)
    env = sandbox_env(tmp_path, policy)
    assert env.capabilities.disable_internet and env.capabilities.network_allowlist
    assert not env.capabilities.dynamic_network_policy
    await env.start(force_build=False)
    assert sandbox.options["network"] == network
    await env.set_network_policy(policy)
    other = NetworkPolicy(network_mode="public" if mode != "public" else "no-network")
    with pytest.raises(ValueError, match="cannot change network policy"):
        await env.set_network_policy(other)
    with env.with_default_user("ant"):
        with pytest.raises(ValueError, match="cannot switch users"):
            await env.exec("true")
        await env.exec("true", user="root")
    assert sandbox.commands[-1] == "true"
    with pytest.raises(ValueError, match="cannot switch users"):
        await env.exec("true", user=1001)


async def test_sandbox_log_dir_failure_kills_job(monkeypatch, tmp_path):
    sandbox = Sandbox(writable=False)
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    env = sandbox_env(tmp_path, NetworkPolicy(), auto_mounts=[
        {"type": "bind", "source": str(tmp_path), "target": "/logs/agent"}])
    with pytest.raises(RuntimeError, match="writable Harbor log directories.*Permission denied"):
        await env.start(force_build=False)
    assert sandbox.killed


def has_gnu_tar():
    return shutil.which("tar") is not None and "GNU tar" in subprocess.run(
        ["tar", "--version"], capture_output=True, text=True, check=False,
    ).stdout


@pytest.mark.skipif(not has_gnu_tar() or not shutil.which("bash"), reason="needs GNU tar and bash")
@pytest.mark.parametrize("empty", [True, False])
async def test_sandbox_upload_preserves_sticky_target(monkeypatch, tmp_path, empty):
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    env = sandbox_env(tmp_path, NetworkPolicy())
    await env.start(force_build=False)
    source, target = tmp_path / "source", tmp_path / "uploaded tests"
    source.mkdir()
    target.mkdir()
    target.chmod(0o1777)
    if not empty:
        (source / "test.sh").write_text("exit 0")
        (source / "test.sh").chmod(0o755)
        (source / "nested/empty").mkdir(parents=True)
        (source / "nested/.hidden").write_text("data")
        (source / "link").symlink_to("nested/.hidden")
    await env.upload_dir(source, str(target))
    # Run the real extraction command locally. Skip the archive root even when the
    # test user owns the target and GNU tar could chmod it without an error.
    archive = tmp_path / "upload.tar.gz"
    archive.write_bytes(sandbox.last_upload)
    command = sandbox.commands[-1].replace(sandbox.uploads[-1], shlex.quote(str(archive)))
    assert "--strip-components=1" in command
    await asyncio.to_thread(subprocess.run, ["bash", "-c", command], check=True)
    assert target.stat().st_mode & 0o7777 == 0o1777
    assert not archive.exists()
    if empty:
        assert not list(target.iterdir())
    else:
        assert os.access(target / "test.sh", os.X_OK)
        assert (target / "nested/empty").is_dir()
        assert (target / "link").is_symlink() and (target / "link").read_text() == "data"


def test_sandbox_rejects_wildcards_before_start(tmp_path):
    with pytest.raises(ValueError, match="wildcard"):
        sandbox_env(tmp_path, NetworkPolicy(network_mode="allowlist", allowed_hosts=["*.org"]))


@pytest.mark.parametrize("version, node, installed", [
    (PI_VERSION, True, True), (PI_VERSION + "0", True, False),
    (None, True, False), (PI_VERSION, False, False),
])
async def test_preinstalled_pi(monkeypatch, tmp_path, version, node, installed):
    sandbox = Sandbox(version, node=node)
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    env = sandbox_env(tmp_path, NetworkPolicy(network_mode="no-network"))
    await env.start(force_build=False)
    pi = LegionPi(logs_dir=tmp_path / "logs", model_name="m", version=PI_VERSION)
    await pi.setup(env)
    assert pi.extra_env.get("PI_OFFLINE") == ("1" if installed else None)
    if installed:
        assert not any(tool in cmd for cmd in sandbox.commands for tool in ("curl", "nvm", "npm"))
    else:
        assert any(f"npm install -g --ignore-scripts @earendil-works/pi-coding-agent@{PI_VERSION}"
                   in cmd for cmd in sandbox.commands)


@pytest.mark.parametrize("backend", ["docker", "podman"])
@pytest.mark.parametrize("agent", [ImagePi, LegionPi], ids=["standalone", "worker"])
async def test_preinstalled_pi_on_compose(monkeypatch, tmp_path, backend, agent):
    runs, env = compose(monkeypatch, tmp_path, backend, [], pi_version=PI_VERSION)
    pi = agent(logs_dir=tmp_path / "logs", model_name="m", version=PI_VERSION)
    await pi.setup(env)
    assert pi.extra_env["PI_OFFLINE"] == "1"
    commands = [argv[-1] for argv, _ in runs]
    assert any("pi --version" in cmd for cmd in commands)
    assert not any(tool in cmd for cmd in commands for tool in ("curl", "nvm", "npm"))


async def test_pi_mcp_uses_harbor_installer(monkeypatch, tmp_path):
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    env = sandbox_env(tmp_path, NetworkPolicy())
    await env.start(force_build=False)
    servers = [MCPServerConfig(name="test", transport="stdio", command="test")]
    pi = LegionPi(logs_dir=tmp_path / "logs", model_name="m", version=PI_VERSION,
                  mcp_servers=servers)
    # Harbor 0.25 rejects Pi 1.5.0 before installation. A supported version installs both.
    with pytest.raises(RuntimeError, match="Pi MCP adapter"):
        await pi.setup(env)
    compatible = LegionPi(logs_dir=tmp_path / "logs", model_name="m", version="0.85.0",
                          mcp_servers=servers)
    await compatible.setup(env)
    assert any("npm install -g" in cmd and "pi-mcp-adapter@" in cmd for cmd in sandbox.commands)


@pytest.mark.parametrize("section, user", [
    ("agent", '"ant"'), ("verifier", "1000"), ("steps.agent", "1000"), ("steps.verifier", '"ant"'),
])
async def test_sandbox_rejects_task_user_before_start(tmp_path, section, user):
    task = tmp_path / "task"
    step = section.startswith("steps.")
    directory = task / "steps/first" if step else task
    (directory / "tests").mkdir(parents=True)
    (directory / "tests/test.sh").write_text("exit 0")
    (directory / "instruction.md").write_text("Test")
    steps = '[[steps]]\nname = "first"\n' if step else ""
    (task / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12"\n'
        f'{steps}[{section}]\nuser = {user}\n')
    config = launch.TrialConfig(task=launch.TaskConfig(path=task), trials_dir=tmp_path,
                                environment=TrialEnvironmentConfig(type="hf-sandbox"))
    with pytest.raises(ValueError, match=re.escape(f"task.toml [{section}] user")):
        await launch.Trial.create(config)


@pytest.mark.parametrize("baseline, verifier, expected, step", [
    ("public", "", None, False), ("no-network", "", None, False),
    ("allowlist", 'network_mode = "allowlist"', {"allow": []}, False),
    ("allowlist", 'network_mode = "allowlist"\n'
     'allowed_hosts = ["api.openai.com", "router.huggingface.co"]',
     {"allow": ["api.openai.com", "router.huggingface.co"]}, False),
    ("allowlist", 'network_mode = "allowlist"', {"allow": []}, True),
    ("allowlist", 'network_mode = "no-network"', "none", True),
    ("allowlist", '[verifier.environment]\nnetwork_mode = "no-network"', "none", False),
    ("allowlist", "", {"allow": ["data.example.org"]}, True),
])
async def test_sandbox_trial_policy(monkeypatch, tmp_path, baseline, verifier, expected, step):
    """Separate verifiers get their own policy or inherit the task's original baseline."""
    task = tmp_path / "task"
    directory = task / "steps/first" if step else task
    (directory / "tests").mkdir(parents=True)
    (directory / "tests/test.sh").write_text("exit 0")
    (directory / "instruction.md").write_text("Test")
    hosts = ["data.example.org"] if step else []
    phases = (
        'allowed_hosts = ["data.example.org"]\n[[steps]]\nname = "first"\n'
        '[steps.agent]\nuser = "root"\n[steps.verifier]\nuser = 0\n'
        if step else '[agent]\nnetwork_mode = "allowlist"\n[verifier]\n'
    )
    (task / "task.toml").write_text(
        f'[environment]\ndocker_image = "python:3.12"\nnetwork_mode = "{baseline}"\n'
        f'{phases}environment_mode = "separate"\n{verifier}\n')
    spec = Config.load(EXAMPLES / "mini-swarm.yaml")
    source = ResolvedTask(GitTaskId(git_url="https://example.org/test", path=Path("tasks/test"),
                                     git_commit_id="c" * 40), "c" * 40, "test", task)
    config = launch.build_trial_config(spec, source, tmp_path, "a", "test", "test-key")
    config.agent.extra_allowed_hosts.append("board.example.org")
    if expected is None:
        with pytest.raises(ValueError, match="cannot change network policy"):
            await launch.Trial.create(config)
        return
    trial = await launch.Trial.create(config)
    assert trial.agent_environment.network_policy == NetworkPolicy(
        network_mode="allowlist", allowed_hosts=[*hosts, "router.huggingface.co", "board.example.org"])
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    logs = tmp_path / "remote"
    logs.mkdir()
    (logs / "reward.txt").write_text("1")
    sandbox.archive = pack_dir_to_bytes(logs, compress=True).getvalue()
    launch.attach_tool_setup(trial, launch.build_tool_bundle(tmp_path, [], tmp_path / "tools.tgz"))
    result = await trial.run()
    assert not result.exception_info
    assert sandbox.networks == [{"allow": [*hosts, *config.agent.extra_allowed_hosts]}, expected]
    assert sandbox.pi_env["PI_OFFLINE"] == "1"
    assert not any("npm" in cmd or "nvm" in cmd for cmd in sandbox.commands)
    assert any("tar " in cmd and "-C /tests" in cmd for cmd in sandbox.commands)
    assert "/sbx/home/legion-tools.tar.gz" in sandbox.uploads
    assert config.agent.env["LEGION_TOOLS_MANIFEST"] == "/sbx/home/legion-tools/manifest.json"


@pytest.mark.parametrize("baseline, agent_network", [("public", None), ("no-network", "none")])
async def test_separate_verifier_can_allow_hosts_on_other_baselines(
    tmp_path, monkeypatch, baseline, agent_network,
):
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "tests/test.sh").write_text("exit 0")
    (task / "instruction.md").write_text("Test")
    (task / "task.toml").write_text(
        f'[environment]\ndocker_image = "python:3.12"\nnetwork_mode = "{baseline}"\n'
        '[verifier]\nenvironment_mode = "separate"\nnetwork_mode = "allowlist"\n'
        'allowed_hosts = ["judge.example.org"]\n')
    # nop needs no model host, so the agent can run with no network.
    config = launch.TrialConfig(
        task=launch.TaskConfig(path=task), trials_dir=tmp_path,
        agent=launch.AgentConfig(name="nop"),
        environment=TrialEnvironmentConfig(type="hf-sandbox", import_path=ENVIRONMENTS["hf-sandbox"]),
    )
    sandbox = Sandbox()
    monkeypatch.setattr(hf_sandbox.Sandbox, "create", sandbox.create)
    logs = tmp_path / "remote"
    logs.mkdir()
    (logs / "reward.txt").write_text("1")
    sandbox.archive = pack_dir_to_bytes(logs, compress=True).getvalue()
    trial = await launch.Trial.create(config)
    result = await trial.run()
    assert not result.exception_info
    assert sandbox.networks == [agent_network, {"allow": ["judge.example.org"]}]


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
            pi_version=None, **env_kwargs):
    """legion's docker or podman environment, as a worker's Trial builds it (or from `config`;
    `host_alias`: docker's behind a gateway), on a fake subprocess; the list gets each compose
    call's (argv, env)."""
    runs = []

    async def spawn(*argv, env=None, **kw):
        runs.append((argv, env))
        await asyncio.sleep(0.01)  # the other exec runs meanwhile
        return SimpleNamespace(argv=argv)

    async def collect(self, process, **kw):
        if pi_version and "pi --version" in process.argv[-1]:
            return ExecResult(stdout=f"{pi_version}\n", stderr="", return_code=0)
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
