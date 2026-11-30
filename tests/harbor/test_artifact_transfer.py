"""Exercise Harbor's real artifact handler and transfer path at the container boundary."""

import io
import logging
import tarfile

import pytest
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig, TaskOS
from harbor.models.trial.config import ArtifactConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from legion.harbor import envs
from legion.harbor.artifacts import ArtifactTransferError, CheckedArtifacts


@pytest.mark.parametrize("backend", ["docker", "podman", "hf-sandbox", "e2b"])
@pytest.mark.parametrize("codes", [[1, 0], [1, 1, 0], [1, 1, 1], [2], [12], [127]])
async def test_filtered_transfer_retries_and_cleans_only_its_archives(tmp_path, monkeypatch, backend, codes):
    pending, commands = list(codes), []

    async def service_exec(self, command, **kwargs):
        commands.append(command)
        code = pending.pop(0) if command.startswith("tar czf ") else 0
        return ExecResult(return_code=code, stdout="", stderr="file changed" if code else "")

    async def download(self, source_path, target_path, **kwargs):
        with tarfile.open(target_path, "w:gz") as tar:
            data = b"submission"
            info = tarfile.TarInfo("compile.sh")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    async def no_sleep(_):
        pass

    monkeypatch.setattr(BaseEnvironment, "service_exec", service_exec)
    monkeypatch.setattr(DockerEnvironment, "service_exec", service_exec)
    monkeypatch.setattr(BaseEnvironment, "service_download_file", download)
    monkeypatch.setattr(DockerEnvironment, "service_download_file", download)
    monkeypatch.setattr(envs.asyncio, "sleep", no_sleep)
    (tmp_path / "environment").mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(type=backend, import_path=envs.ENVIRONMENTS[backend]),
        environment_dir=tmp_path / "environment", environment_name="t", session_id="s",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(docker_image="python:3.12"))
    target = tmp_path / "download"
    if codes[-1]:
        with pytest.raises(RuntimeError, match=f"code {codes[-1]}:"):
            await env.service_download_dir_with_exclusions(
                source_dir="/workspace", target_dir=target, exclude=["executable"], service="main")
    else:
        await env.service_download_dir_with_exclusions(
            source_dir="/workspace", target_dir=target, exclude=["executable"], service="main")
        assert (target / "compile.sh").read_text() == "submission"
    tar_commands = [c for c in commands if c.startswith("tar czf ")]
    cleanup_commands = [c for c in commands if c.startswith("rm -f ")]
    assert len(tar_commands) == len(codes)
    assert len(cleanup_commands) == len(codes)
    assert all("*" not in c for c in cleanup_commands)
    assert {c.split()[2] for c in tar_commands} == {c.split()[2] for c in cleanup_commands}


class ArtifactEnvironment:
    os = TaskOS.LINUX  # Harbor 0.27's artifact handler reads it

    def __init__(self, probe="y", is_dir=True):
        self.probe, self.is_dir = probe, is_dir

    def is_path_mounted(self, source, target):
        return False

    async def service_is_dir(self, path, *, service=None, user=None):
        return path == "/workspace" and self.is_dir

    async def service_exec(self, command, **kwargs):
        if self.probe == "error":
            return ExecResult(return_code=125, stdout="", stderr="container stopped")
        return ExecResult(return_code=0, stdout=self.probe if "/workspace" in command else "n", stderr="")

    async def service_download_dir_with_exclusions(self, **kwargs):
        raise RuntimeError("transfer failed")

    async def service_download_file(self, *args, **kwargs):
        raise FileNotFoundError("missing artifact")


class VerifierEnvironment:
    def __init__(self):
        self.calls = []

    async def empty_dirs(self, paths, chmod=False):
        self.calls.append(("empty", paths))

    async def upload_dir(self, source_dir, target_dir):
        self.calls.append(("upload", target_dir))

    async def ensure_dirs(self, paths, chmod=False):
        self.calls.append(("ensure", paths))

    async def upload_file(self, source_path, target_path):
        self.calls.append(("file", target_path))


async def collect(handler, source, directory):
    return await handler.download_artifacts(source, directory, source_artifacts_dir="/logs/artifacts")


async def upload(handler, target, directory):
    await handler.upload_artifacts(target, directory, source_artifacts_dir="/logs/artifacts",
                                   target_artifacts_dir="/logs/artifacts")


@pytest.mark.parametrize("probe,is_dir,blocked", [("y", True, True), ("n", True, False),
                                                  ("error", False, True)])
async def test_failed_workspace_probe_and_reset(tmp_path, caplog, probe, is_dir, blocked):
    handler = CheckedArtifacts(artifacts=[ArtifactConfig(source="/workspace", exclude=["executable"])],
                               logger=logging.getLogger(__name__))
    handler.begin_collection()
    manifest = await collect(handler, ArtifactEnvironment(probe, is_dir), tmp_path)
    assert any(e.source == "/workspace" and e.status == "failed" for e in manifest.entries)
    target = VerifierEnvironment()
    if blocked:
        with pytest.raises(ArtifactTransferError, match="/workspace"):
            await upload(handler, target, tmp_path)
        assert "Artifact transfer failed for /workspace" in caplog.text
    else:
        await upload(handler, target, tmp_path)
        assert ("upload", "/workspace") in target.calls
    handler.begin_collection()
    (tmp_path / "workspace").mkdir(exist_ok=True)
    await upload(handler, target, tmp_path)
    assert ("upload", "/workspace") in target.calls


async def test_absent_verifier_only_file_does_not_block_upload(tmp_path):
    handler = CheckedArtifacts(artifacts=["/logs/verifier/reward.txt"], logger=logging.getLogger(__name__))
    handler.begin_collection()
    await collect(handler, ArtifactEnvironment(), tmp_path)
    (tmp_path / "logs/artifacts").mkdir(parents=True, exist_ok=True)
    target = VerifierEnvironment()
    await upload(handler, target, tmp_path)
    assert ("upload", "/logs/artifacts") in target.calls


@pytest.mark.parametrize("backend,mode", [("docker", "separate"), ("podman", "separate"),
                                           ("docker", "shared"), ("hf-sandbox", "separate")])
@pytest.mark.parametrize("compose", [None, "services:\n  main:\n    pid: host\n",
                                     'services:\n  helper:\n    pid: "service:main"\n',
                                     "include: [external.yaml]\n"])
async def test_collect_hooks_run_before_quiesce_and_download(tmp_path, monkeypatch, backend, mode, compose):
    from harbor.models.task.config import StepConfig
    from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
    from harbor.models.trial.result import StepResult
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial

    from legion.harbor.artifacts import check_trial_artifacts

    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Do the task")
    (task / "tests/test.sh").write_text("exit 0")
    (task / "task.toml").write_text(
        f'artifacts = ["/workspace"]\n[environment]\ndocker_image = "python:3.12"\n'
        f'[verifier]\nenvironment_mode = "{mode}"\n'
        '[[verifier.collect]]\ncommand = "snapshot"\n')
    if compose:
        (task / "environment/docker-compose.yaml").write_text(compose)
    cfg = TrialConfig(task=TaskConfig(path=task), trial_name="trial", trials_dir=tmp_path / "trials",
                      agent=AgentConfig(name="nop"),
                      environment=TrialEnvironmentConfig(type=backend, import_path=envs.ENVIRONMENTS[backend]))
    trial = await Trial.create(cfg)
    trial._init_result()
    check_trial_artifacts(trial)
    events = []

    async def execute(command, **kwargs):
        events.append("snapshot" if command == "snapshot" else "quiesce")
        return ExecResult(return_code=0, stdout="", stderr="")

    async def is_dir(path, **kwargs):
        return True

    async def download(source_dir, target_dir, **kwargs):
        events.append("download")

    monkeypatch.setattr(trial.agent_environment, "service_exec", execute)
    monkeypatch.setattr(trial.agent_environment, "service_is_dir", is_dir)
    monkeypatch.setattr(trial.agent_environment, "service_download_dir", download)
    await trial._emit(TrialEvent.AGENT_END)
    assert not events  # no processes stopped at AGENT_END
    await trial._collect_artifacts_phased(artifacts_dir=trial.paths.artifacts_dir)
    expected = backend in ("docker", "podman") and mode == "separate" and compose is None
    assert events[0] == "snapshot"
    assert ("quiesce" in events) == expected
    if expected:
        assert events.index("snapshot") < events.index("quiesce") < events.index("download")
    # The flag is consumed; a later collection must not stop processes again.
    events.clear()
    await trial._collect_artifacts_phased(artifacts_dir=trial.paths.artifacts_dir)
    assert "quiesce" not in events

    # Harbor adds one StepResult before each agent phase; earlier steps must stay live.
    events.clear()
    trial.task.config.steps = [StepConfig(name="first"), StepConfig(name="last")]
    trial.result.step_results = [StepResult(step_name="first")]
    await trial._emit(TrialEvent.AGENT_END)
    await trial._collect_artifacts_phased(artifacts_dir=trial.paths.artifacts_dir)
    assert "quiesce" not in events
    events.clear()
    trial.result.step_results.append(StepResult(step_name="last"))
    await trial._emit(TrialEvent.AGENT_END)
    await trial._collect_artifacts_phased(artifacts_dir=trial.paths.artifacts_dir)
    assert ("quiesce" in events) == expected
