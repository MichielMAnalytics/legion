"""Protect separate verification from failed transfers of existing artifacts."""

import asyncio
import shlex
from pathlib import PurePosixPath

import yaml
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.task.verifier_mode import (
    VerifierEnvironmentMode,
    resolve_step_verifier_mode,
    resolve_task_verifier_mode,
)
from harbor.trial.artifact_handler import ArtifactHandler
from harbor.trial.hooks import TrialEvent


class ArtifactTransferError(RuntimeError):
    """An agent artifact could not be handed to a separate verifier."""


# Private Harbor APIs here and in check_trial_artifacts are pinned to 0.25.0; revisit on an upstream fix.
class CheckedArtifacts(ArtifactHandler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.failed_directories = []
        self.quiesce_trial = None

    def begin_collection(self):
        super().begin_collection()
        self.failed_directories = []

    async def download_artifacts(self, source_env, artifacts_dir, *, source_artifacts_dir,
                                 artifacts=None, services=None):
        if self.quiesce_trial is not None and (services is None or MAIN_SERVICE_NAME in services):
            trial, self.quiesce_trial = self.quiesce_trial, None
            if not asyncio.current_task().cancelling():
                await quiesce_final_agent(trial)
        return await super().download_artifacts(
            source_env, artifacts_dir, source_artifacts_dir=source_artifacts_dir,
            artifacts=artifacts, services=services)

    async def _download_artifact(self, *, source_env, artifacts_dir, artifact, convention_source):
        entry = await super()._download_artifact(
            source_env=source_env, artifacts_dir=artifacts_dir, artifact=artifact,
            convention_source=convention_source)
        if entry.status == "failed" and (entry.type == "directory" or not PurePosixPath(artifact.source).suffix):
            try:
                path = shlex.quote(artifact.source)
                result = await source_env.service_exec(
                    f"if test -e {path}; then echo y; else echo n; fi", service=artifact.service,
                    user="root", timeout_sec=10)
                exists = result.return_code != 0 or result.stdout.strip() != "n"
            except Exception:  # an inaccessible source cannot safely be passed to the verifier
                exists = True
            if exists:
                self.failed_directories.append((artifact.source, artifact.service))
                self.logger.warning("Artifact transfer failed for %s (service %s)",
                                    artifact.source, artifact.service or "main")
        return entry

    async def upload_artifacts(self, *args, **kwargs):
        if self.failed_directories:
            raise ArtifactTransferError(f"Cannot verify: artifact transfer failed: {self.failed_directories}")
        await super().upload_artifacts(*args, **kwargs)


def arm_quiesce(trial):
    """Arm the next main download only for the last separate-verifier agent phase."""
    trial._artifact_handler.quiesce_trial = None
    if asyncio.current_task().cancelling() or trial.config.verifier.disable:
        return
    task_config = trial.task.config
    steps = task_config.steps or []
    if steps:
        if len(trial.result.step_results or []) != len(steps):
            return
        mode = resolve_step_verifier_mode(task_config, steps[-1])
    else:
        mode = resolve_task_verifier_mode(task_config)
    if mode != VerifierEnvironmentMode.SEPARATE:
        return
    # Remote sandbox exec can depend on non-PID-1 provider daemons; don't stop those.
    if trial.config.environment.type not in ("docker", "podman"):
        return
    trial._artifact_handler.quiesce_trial = trial


def private_pid_namespace(environment):
    """Fail closed if a user compose file could share any service's PID namespace."""
    try:
        for path in environment._user_compose_paths():
            document = yaml.safe_load(path.read_text()) or {}
            if not isinstance(document, dict) or "include" in document:
                return False
            services = document.get("services", {})
            if not isinstance(services, dict):
                return False
            for config in services.values():
                if not isinstance(config, dict) or "pid" in config or "extends" in config:
                    return False
        return True
    except (OSError, yaml.YAMLError, AttributeError, TypeError):
        return False


async def quiesce_final_agent(trial):
    """Stop leftover processes after main collect hooks and before the main download."""
    if not private_pid_namespace(trial.agent_environment):
        trial.logger.warning("Skipping process quiescence: PID namespace may be shared")
        return
    command = ('case "$(cat /proc/1/comm 2>/dev/null)" in systemd|init) exit 1;; esac; '
               'for p in /proc/[0-9]*; do p=${p##*/}; '
               '[ "$p" = 1 ] || [ "$p" = $$ ] || kill -STOP "$p" 2>/dev/null || :; done')
    try:
        result = await trial.agent_environment.service_exec(command, service="main", user="root", timeout_sec=10)
        if result.return_code:
            trial.logger.warning("Could not quiesce agent processes: %s", result.stderr)
    except Exception as exc:
        trial.logger.warning("Could not quiesce agent processes: %s", exc)


def check_trial_artifacts(trial):
    """Install the handler before a Trial runs, retaining Harbor's configured artifacts."""
    handler = trial._artifact_handler
    trial._artifact_handler = CheckedArtifacts(artifacts=handler.artifacts, logger=handler.logger)

    async def on_agent_end(event):
        arm_quiesce(trial)

    trial.add_hook(TrialEvent.AGENT_END, on_agent_end)
