"""Harness `harbor`: each agent is one long-lived Harbor Trial on the upstream Harbor task path
(legion.harbor), in which legion's turn server (legion.harbor.agent: Pi, Codex or Claude Code, the type's
`harness`) runs one harness call per prompt.

The Trial is built as the upstream launcher builds it (build_trial_config, the resource bind,
Trial.create, attach_pi_setup, attach_tool_setup) with the turn server as the agent, and `trial.run()` runs in the
background for as long as the agent lives here:
- `start` reuses the Trial when it is up; otherwise it starts one, putting back the saved
  sessions when there are any (none for a session to resume: ResumeError), and waits until
  the harness is installed.
- `send` queues the prompt for the next turn (prompts sent during a turn join the next one);
  a Trial that ended on its own (limits.trial_hours) is replaced by a new one for it.
- `stop` kills a turn in flight and ends the burst's event stream; the Trial stays up. When
  /logs/agent is not mounted (hf-sandbox), it also downloads the sessions for the next push.
- `close` ends the Trial: the turn server returns, Harbor runs the verifier and stops the environment;
  `close(0)` cancels it unverified, and a Trial still starting is cancelled.
On docker and podman each Trial gets its own network, as the upstream launch gives each
participant one (TrialNetworks), removed when the next Trial starts or at `close`.
A Trial that fails (an idle probe, 3 failed turns in a row, a crash) is reported as `error`
and `exited`, after a failed turn for any prompt queued for it; the next prompt starts a new
one. During a turn (LegionPi probes between turns) the sandbox is pinged every
HEARTBEAT_INTERVAL; after DEAD_AFTER without an answer the Trial ends in the same way. When
its first turn on restored sessions failed, the next `start` of that session raises
ResumeError (the runtime then starts a fresh session). A Trial whose environment found Harbor's
egress probe failed (legion.harbor.envs.EgressProbeFailed) is created again once the probe,
run again with backoff, passes; otherwise its start raises EgressProbeFailed, an InfraError.

The session files live in `home/sessions` (the turn server copies them there after each turn and the
adapter again when a Trial ends), where BucketSync pushes and restores them. Files in the
container do not survive a new Trial.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import shlex
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legion import latency
from legion.models import DEAD_AFTER, HEARTBEAT_INTERVAL, TypeSpec, parse_duration
from legion.redact import TMP_SUFFIX, secret_forms, write_scrubbed
from legion.registry import load
from legion.secrets_file import exposed
from legion.worker.adapters.base import AdapterEvent, EventQueue, ResumeError
from legion.worker.harbor import (
    TRIAL_RESULTS,
    TRIAL_VIEW,
    keep_redacted,
    keep_results,
    redact_env,
    resource_secrets,
    results_dir,
    secret_values,
    trial_secrets,
    workspace_dump,
)
from legion.worker.sync import PART_SUFFIX

log = logging.getLogger(__name__)

CHECK_START = "\nLEGION_CHECK_START\n"
CHECK_END = "\nLEGION_CHECK_END\n"

CANCEL_WAIT = 60.0  # s close() waits for a cancelled Trial's environment to stop
# The sandbox heartbeat mirrors the worker's: a ping every HEARTBEAT_INTERVAL, the Trial ended
# after DEAD_AFTER without an answer. Harbor's E2B exec has no timeout of its own: bound each ping.
PING, PING_TIMEOUT, LOST_AFTER = HEARTBEAT_INTERVAL.total_seconds(), 10, DEAD_AFTER.total_seconds()


class HarborAdapter:
    harness = "harbor"

    def __init__(self, workdir: Path, name: str, spec: TypeSpec, *, resources: Any = None,
                 bundle: Any = None, host: Any = None) -> None:
        self.workdir, self.agent, self.spec = Path(workdir), name, spec
        self.root = self.workdir.parent / "_harbor" / name  # trials/<name>-tN, state/sources
        self.home = self.root / "pi"
        self.session_dir = self.root  # what purge() deletes for an ephemeral agent
        self.resources = resources  # the worker's legion.harbor Resources (bind); None: none
        self.bundle = bundle  # the run's ToolBundle; None: no tools
        self.host = host  # the worker's HarborHost: resources, bundle, task (legion.worker.harbor)
        self.session_id: str | None = None
        self.attempt = 0  # Trials started for this agent here
        self.trial: Any = None
        self._success: dict[str, Any] | None = None
        self._held: set[str] = set()  # every Trial's secrets (secrets())
        self._success_error: str | None = None
        self._success_watcher: asyncio.Task | None = None
        self._pinger: asyncio.Task | None = None  # the latest Trial's sandbox heartbeat
        self._last_seen: datetime | None = None  # its sandbox's last answer
        self.result: Any = None  # the last ended Trial's TrialResult
        self._run: asyncio.Task | None = None
        self._starting: asyncio.Task | None = None  # a Trial started by send() or a rollover
        self._creating = False  # a Trial is being created (no `_run` for it yet)
        self._prompts: asyncio.Queue = asyncio.Queue()
        self._queue = EventQueue()  # one stream; each burst reads it up to its `exited`
        self._open = False  # a burst is reading events (an `exited` is owed)
        self._closing = False
        self._resume_failed: str | None = None  # the last Trial's --continue failed: why
        self._closes = 0  # close() calls: after one, no Trial starts (the adapter is done)
        self._network: Any = None  # the latest Trial's TrialNetworks (docker, podman)
        # trial name (unique here: self.attempt) -> its _keep_trial (_finish); never id(): a
        # freed Trial's id may be a later one's
        self._finishing: dict[str, asyncio.Task] = {}
        self._network_id = uuid.uuid4().hex[:8]  # names and labels this adapter's networks
        self._output_budget: Callable[[], int | None] | None = None
        self._take: Callable[[], None] | None = None
        self._latency: latency.Recorder | None = None  # the sessions' summary, from the 1st Trial

    def set_output_budget(self, fn: Callable[[], int | None]) -> None:
        """Per-turn remaining output token callback supplied by AgentRuntime."""
        self._output_budget = fn

    def set_prompt_taker(self, fn: Callable[[], None]) -> None:
        """Called when the turn server takes the queued prompts for its next turn (Channel.take)."""
        self._take = fn

    def session_files(self, session_id: str | None) -> list[Path]:
        """Every session file of the agent, at its path under the harness's session dir: one
        session dir per agent, and the harness's resume takes up the newest. They are what its
        turn server keeps (its SESSION_GLOB): Antigravity's are SQLite files, not JSON lines."""
        # local: the Harbor stack is imported only where Trials run (as in _new_trial)
        from legion.harbor.config import HARNESSES
        from legion.registry import load

        harness = ((self.spec.harbor.config if self.spec.harbor else None) or {}).get("harness")
        pattern = load(HARNESSES[harness or "pi"].agent).SESSION_GLOB
        return sorted(p for p in (self.home / "sessions").glob(pattern) if p.is_file())

    def artifact_files(self) -> list[Path]:
        """The kept Trials' files, without those still being written (write_scrubbed's
        TMP_SUFFIX, a restore's PART_SUFFIX), the latency summary and Antigravity's usage
        totals (LegionAntigravity.read_turn)."""
        kept = (self.home / latency.RECORD, self.home / latency.MISSING_SESSIONS, self.home / "agy-usage.json")
        return [p for p in (self.home / "results").rglob("*") if p.is_file() and not p.is_symlink()
                and not p.name.endswith((TMP_SUFFIX, PART_SUFFIX))] + [
            p for p in kept if p.is_file()]

    def secrets(self) -> set[str]:
        """Every secret to keep out of this agent's kept files: its current Trial's, those of
        every earlier Trial here (rotated gateway tokens), and the worker's (HarborHost.secrets:
        other agents' and the resources' credentials; without a host, its resources' own)."""
        from legion.harbor.verifier import secret_values as verifier_values  # Harbor: lazily

        own = set()
        if self.trial is not None:  # its verifier's task.secrets values (legion.harbor.verifier)
            own = trial_secrets(self.trial) | set(verifier_values(
                self.trial.config.trials_dir / self.trial.config.trial_name))
        if hasattr(self.host, "secrets"):
            return own | self._held | self.host.secrets()
        return own | self._held | secret_values(values=resource_secrets(self.resources))

    def _finish(self, trial: Any) -> asyncio.Task:
        """The ended `trial`'s _keep_trial, started once: _ended and close() both wait for it,
        so its files are scrubbed before any copy of them is kept, uploaded or returned."""
        name = trial.config.trial_name
        if (task := self._finishing.get(name)) is None:
            task = self._finishing[name] = asyncio.create_task(self._keep_trial(trial))
        return task

    async def _keep_trial(self, trial: Any) -> None:
        """An ended Trial's files without the values its verifier resolved (its log, exception,
        result: legion.harbor.verifier, through legion.redact), run to the end even if cancelled;
        then, only once scrubbed, kept in the results dir when there is one. The values join
        the secrets every kept file is scrubbed of (secrets(), HarborHost.remember)."""
        from legion.harbor.verifier import scrub_trial, shielded  # Harbor: lazily

        trial_dir = trial.config.trials_dir / trial.config.trial_name
        values = await shielded(scrub_trial, trial_dir)
        self._held |= set(values)
        if values and hasattr(self.host, "remember"):
            self.host.remember(values)
        if (results := results_dir()) is not None:
            await shielded(keep_results, trial_dir,
                           results / self.agent / "trials" / trial.config.trial_name, TRIAL_RESULTS)

    def _keep_result(self) -> None:
        """Keep the Trial as Harbor wrote it, in the synced harness home (`results/<trial>/`, so
        `harbor view` reads it from the bucket): result.json and config.json, the ATIF
        agent/trajectory.json, verifier/ and artifacts/ (a multi-step Trial's under steps/;
        without Harbor's /workspace copy, workspace_dump, but for the selector's files there), with
        every form of every secret this worker holds replaced (secrets(), scrub). Harbor's own
        result.json and config.json are kept, or the in-memory ones when Harbor wrote none or an
        unreadable one; their secret env values become REDACTED, never Harbor's partial masks.
        The folder is built outside `results/` (a sync running meanwhile never sees it half
        written) and then renamed into place."""
        trial = self.trial
        results = self.home / "results"
        destination = results / trial.config.trial_name
        results.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".legion-keep-", dir=self.home))
        old = None
        try:
            forms = secret_forms(self.secrets())
            keep = self.spec.harbor.keep_artifacts if self.spec.harbor else []
            keep_redacted(trial.config.trials_dir / trial.config.trial_name, staging,
                          TRIAL_VIEW, forms, skip=lambda rel: workspace_dump(rel, keep))
            for name, model in (("config.json", trial.config), ("result.json", self.result)):
                path, data = staging / name, None
                if path.is_file():
                    with suppress(ValueError):  # unreadable: the in-memory model instead
                        data = json.loads(path.read_text())
                    data = data if isinstance(data, dict) else None
                if data is None and model is not None:
                    data = json.loads(model.model_dump_json())
                if data is None:
                    continue
                redact_env(data.get("config") or {} if name == "result.json" else data)
                if name == "result.json":  # what readers of the earlier summary look up
                    data.setdefault("exception_type", (data.get("exception_info") or {}).get(
                        "exception_type"))
                write_scrubbed(path, json.dumps(data, indent=2).encode(), forms)
            write_scrubbed(staging / "success.json",
                           json.dumps(self._success, indent=2).encode(), forms)
            if destination.exists() or destination.is_symlink():  # a relaunch reuses t1
                old = Path(tempfile.mkdtemp(prefix=".legion-old-", dir=self.home))  # (#121)
                destination.rename(old / "trial")
            staging.rename(destination)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)

    def alive(self) -> bool:
        return self._run is not None and not self._run.done()

    def verify_wait(self) -> float:
        """s Harbor may take to grade the agent's Trial once it is closed: from that Trial's
        task config and its own overrides (legion.harbor.verify), else the type's
        (`HarborSpec.verify_wait`, read at launch)."""
        # as this module's other legion.harbor imports: Harbor loads on the Trial path only
        from legion.harbor.verify import verify_seconds

        task = getattr(self.trial, "task", None)
        if task is None:
            return self.spec.harbor.verify_wait
        return verify_seconds(task.config, self.trial.config)

    def trial_status(self) -> dict[str, Any] | None:
        """The heartbeat's `trial`: the agent's latest Trial here, if any."""
        if self.trial is None:
            return None
        status = {"id": self.trial.config.trial_name, "attempt": self.attempt, "alive": self.alive(),
                  "last_seen": self._last_seen.isoformat() if self._last_seen else None}
        if self.spec.harbor.config.get("success_check"):
            status.update(success=self._success, success_check_error=self._success_error)
        return status

    # ------------------------------------------------------------------ adapter
    async def start(self, workdir: Path, session_id: str | None, spec: TypeSpec, *,
                    env: dict[str, str] | None = None) -> str:
        """`env` is not passed on: a Trial's environment is the task's, plus the inference key,
        the tools and the resources, as the upstream launcher sets them."""
        self.spec = spec
        files = self.session_files(session_id)
        try:
            if session_id and not files:
                raise ResumeError(f"no session files under {self.home / 'sessions'}")
            if session_id and self._resume_failed:
                why, self._resume_failed = self._resume_failed, None
                raise ResumeError(why)
            if self._starting is not None and not self._starting.done():
                try:
                    await asyncio.shield(self._starting)  # its failure is reported in this burst
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    # close() cancelled that start: a failed start, not a cancelled burst
                    raise RuntimeError("the Trial start was cancelled: the agent closed") from None
            if not self.alive():
                await self._new_trial(restore=bool(session_id and files))
        except ResumeError:
            self.session_id = None  # the runtime's fresh start gets a new id
            raise
        self._open = True
        self.session_id = session_id or self.session_id or str(uuid.uuid4())
        return self.session_id

    async def send(self, text: str) -> None:
        self._prompts.put_nowait(text)
        self._ensure()

    async def stop(self) -> None:
        """Kill a turn in flight (reported `interrupted`), drop queued prompts and end the
        burst's event stream. The Trial stays up. Idempotent."""
        while not self._prompts.empty():
            self._prompts.get_nowait()
        agent = getattr(self.trial, "agent", None)
        if agent is not None and getattr(agent, "busy", False):
            await agent.kill()
        # unmounted: the next push gets this burst's sessions (a closing Trial's come with
        # Harbor's download as it ends)
        if self._open and self.alive() and not self._closing and agent.channel.ready.is_set():
            await agent.pull_sessions()
        if self._latency is not None:  # bursts run one at a time: one update at a time
            await asyncio.to_thread(self._record_latency)
        self._exit()

    async def close(self, timeout: float | None = None) -> Any:
        """End the Trial: the turn server returns, Harbor runs the verifier and stops the environment;
        returns its TrialResult (None if none). After `timeout` s (0: at once; None: no limit),
        or when this call is cancelled, the Trial is cancelled instead: Harbor stops the
        environment unverified, waited for up to CANCEL_WAIT s (a further cancel stops the
        wait). A Trial still starting is cancelled at once, and no Trial starts after a close
        (the worker never reuses a closed adapter)."""
        self._closes += 1
        for task in (self._success_watcher, self._pinger):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        starting = self._starting
        if starting is not None and not starting.done():
            starting.cancel()
            await asyncio.wait({starting})
        run = self._run
        if run is not None and not run.done():
            self._closing = True
            try:
                if timeout != 0 and self.trial.agent.channel.ready.is_set():
                    self._prompts.put_nowait(None)
                    await asyncio.wait({run}, timeout=timeout)
            finally:
                try:
                    if not run.done():
                        if not run.cancelling():  # a second cancel would cut Harbor's cleanup
                            run.cancel()
                        await asyncio.wait({run}, timeout=CANCEL_WAIT)
                finally:
                    self._closing = False
                    self._prompts = asyncio.Queue()
        if run is not None and run.done():
            # its files scrubbed before anything is kept or returned: _ended (a done callback)
            # may not have run yet, and a cancel of close() does not cut the scrub short
            self.result = _result(run)
            self._finish(self.trial)
        for name, error in await asyncio.shield(_settled(dict(self._finishing))):
            log.warning("%s: Trial %s's files not scrubbed or kept: %s", self.agent, name, error)
        # a cancelled Trial (close(0): a preemption, an abandoned worker) is not verified: no
        # kept copy, and no time spent from the preemption budget
        if run is not None and run.done() and not run.cancelled() and timeout != 0:
            try:
                await asyncio.to_thread(self._keep_result)
            except Exception as exc:  # noqa: BLE001 - cleanup must still stop the environment
                error = f"grading artifact preservation failed ({type(exc).__name__})"
                if self._success is not None:
                    self._success["artifact_error"] = error
                self._emit(AdapterEvent("error", error=error))
                log.warning("%s: %s", self.agent, error)
        if run is None or run.done():
            await self._drop_network(self._network)
        if self.resources is not None:  # it leaves this worker (drain, unassign)
            await self.resources.remove([self.agent])
        return self.result

    async def events(self) -> AsyncIterator[AdapterEvent]:
        async for ev in self._queue:
            yield ev

    # ------------------------------------------------------------------ Trials
    def _emit(self, ev: AdapterEvent) -> None:
        self._queue.put(ev)  # between bursts it waits for the next one (a failure, usage)

    def _record_latency(self) -> None:
        """The agent's latency summary (legion.latency) at the end of a burst, once its sessions
        are in the home (unmounted ones are pulled in stop()), from the lines the burst added,
        for `legion export` to read instead of the raw sessions. Run in a thread."""
        path = self.home / latency.RECORD
        temporary = path.with_name(path.name + TMP_SUFFIX)
        try:
            temporary.write_text(latency.dumps(self._latency.update()), encoding="utf-8")
            os.replace(temporary, path)  # BucketSync never sees half a file
        except Exception as exc:  # noqa: BLE001 - a side record: never the turn's failure
            log.warning("%s: latency summary not recorded: %s", self.agent, exc)

    def _exit(self) -> None:
        if self._open:
            self._open = False
            self._emit(AdapterEvent("exited"))

    def _ensure(self) -> None:
        """A Trial for the queued prompts, unless one is up or starting (or the session must
        restart: the runtime's next start gets the ResumeError)."""
        if (self.alive() or self._creating or self._closing or self._resume_failed
                or self._prompts.empty()
                or (self._success and self.spec.harbor.config.get("stop_on_success"))):
            return
        self._creating = True  # until the task has the new Trial's `_run`
        self._starting = asyncio.create_task(self._restart(), name=f"trial-{self.agent}")

    async def _restart(self) -> None:
        try:
            await self._new_trial(restore=bool(self.session_id and self.session_files(None)))
        except Exception as e:  # noqa: BLE001 - reported; the next start tries again
            log.warning("%s: new Trial failed: %s", self.agent, e)
            self._fail(f"new Trial failed: {e}")
        finally:
            self._creating = False

    def _fail(self, error: str) -> None:
        """A Trial failed or did not start: prompts queued for it end as a failed turn (the
        runtime's loop sends them again), then `error` and `exited`."""
        queued = False
        while not self._prompts.empty():
            queued = self._prompts.get_nowait() is not None or queued
        if queued and self._open:
            self._emit(AdapterEvent("turn_started"))
            self._emit(AdapterEvent("turn_ended", status="error", error=error))
        self._emit(AdapterEvent("error", error=error))
        self._exit()

    def _instructions(self) -> str:
        from legion.harbor.instructions import build_agent_instructions

        h = self.spec.harbor
        roster = h.roster if self.agent in h.roster else {**h.roster, self.agent: h.role}
        return build_agent_instructions(
            self.agent, roster, {"tools": h.tools.get("tools", {})}, h.team, h.role_text,
            # as the upstream launcher: the run (swarm) a board spans, for agents sharing resources
            run_id=os.environ.get("SWARM") if h.resources else None)

    def _endpoint(self, channel: Any, base_url: str) -> None:
        """The Trial's endpoint (`base_url`, as build_trial_config picked it) into its channel,
        for Pi's models.json. A changed block restarts the type's workers (controller), so a
        Trial keeps its endpoint."""
        r = self.spec.resolved_model
        channel.base_url = base_url
        channel.context_window = r.context_window
        channel.max_tokens = r.inference.max_tokens
        channel.chat_template_kwargs = r.inference.thinking_template_kwargs()
        channel.sampling = r.sampling_params()
        channel.headers = r.headers

    async def _new_trial(self, restore: bool) -> None:
        """Create the agent's next Trial, run it in the background and wait until its turn server
        is ready. ResumeError: the sessions could not be put back."""
        from harbor.models.task.id import GitTaskId

        from legion.git_bundle import BUNDLE
        from legion.harbor import launch
        from legion.harbor.agent import Channel
        from legion.harbor.config import (
            E2B_SETUP_S,
            HARNESSES,
            SANDBOX_MAX_S,
            SANDBOXES,
            inference_key,
        )
        from legion.harbor.envs import ENGINES, ENVIRONMENTS, EgressProbeFailed, recheck_egress
        from legion.harbor.sources import ResolvedTask
        from legion.harbor.spec import Spec
        from legion.harbor.workspace_snapshots import WorkspaceSnapshots

        h = self.spec.harbor
        if h is None:
            raise RuntimeError("harness harbor needs the type's `harbor:` block")
        if self._closes:  # the exit path closed this agent while its burst got here
            raise RuntimeError("agent closed")
        # A final in-flight check can report success as the old Trial expires.
        # Keep that Trial (and its verifier result) until the controller releases us.
        if self._success_watcher is not None:
            await self._success_watcher
        if self._success and h.config.get("stop_on_success"):
            return
        if self.host is not None:
            await self.host.prepare(self.spec)
            self.resources, self.bundle = self.host.resources, self.host.bundle
        if h.tools.get("tools") and self.bundle is None:
            raise RuntimeError(f"the tool bundle {h.tools_sha256} is not on this worker")
        config = Spec.model_validate(h.config)
        if (per_agent := h.task.get("tasks")) and self.agent not in per_agent:
            raise RuntimeError(f"{self.agent} has no task: the spec gives one to each of "
                               f"{', '.join(per_agent)}")
        own = per_agent[self.agent] if per_agent else h.task["task"]  # only this agent's task
        path = (getattr(self.host, "task_paths", {}).get(self.agent) if per_agent
                else getattr(self.host, "task_path", None))
        task = ResolvedTask(GitTaskId.model_validate(own), h.task["registry_commit"],
                            h.task["dataset"], path)
        trial_seconds = config.limits.trial_hours * 3600
        self.attempt += 1
        inference = self.spec.resolved_model.inference  # the type spec's, not the config's
        swarm = os.environ.get("SWARM")  # the worker's run: with the agent's name, its server
        with exposed():  # the inference key from os.environ; a Slurm worker has a file
            key = inference_key(inference)
            tc = launch.build_trial_config(config, task, self.root, self.agent,
                                           self._instructions(), key,
                                           inference=inference, run=swarm or "")
        # Harbor's compose project is `<trial_name>__env` and its start runs `compose down` on
        # it: the swarm (the worker's SWARM) keeps another run's <agent>-t1 on this host
        # alive; a worker relaunched in this run reuses, and so cleans up, its own names.
        # shortcut: two runs of one swarm name on one host still share names; add a run id then
        tc.trial_name = f"{swarm + '-' if swarm else ''}{self.agent}-t{self.attempt}"
        tc.agent.name, tc.agent.import_path = None, HARNESSES[config.harness].agent
        if self._latency is None and config.harness in latency.REPLAYED:
            self._latency = latency.Recorder(self.agent, config.harness, self.home / "sessions",
                                             load(tc.agent.import_path).SESSION_GLOB)
        # the turn server serves turns for trial_hours; its last turn may take a turn_timeout more
        tc.agent.override_timeout_sec = (
            trial_seconds + parse_duration(self.spec.turn_timeout).total_seconds())
        # the task's grading after the agent: this agent's own task.toml when it is here (the
        # host downloaded it), else the type's, read at launch
        verify, in_agent_env = h.verify_wait, h.agent_env_wait
        if path is not None and (toml := Path(path) / "task.toml").is_file():
            from harbor.models.task.config import TaskConfig  # as below: the Trial path only

            from legion.harbor.verify import verify_seconds

            task_config = TaskConfig.model_validate_toml(toml.read_text(encoding="utf-8"))
            verify = verify_seconds(task_config, tc)
            in_agent_env = verify_seconds(task_config, tc, agent_env=True)
        if config.environment.backend == "hf-sandbox":
            # job_timeout is the sandbox's idle timeout, and a running command is no activity:
            # the upstream launcher's outlasts its one Pi command (the run) by 60 s, legion's one
            # turn (the turn server probes between turns) or the verifier, whichever is longer
            # (a separate verifier's sandbox gets these kwargs too). Billed to the spec's
            # namespace (unset: the token's owner).
            longest = max(parse_duration(self.spec.turn_timeout).total_seconds(), verify)
            tc.environment.kwargs.update(job_timeout=math.ceil(longest) + 60,
                                         namespace=config.namespace or None)
        elif config.environment.backend == "e2b":
            # the sandbox's lifetime: the Trial's, setup, and the grading in it; Harbor gives a
            # separate verifier's sandbox these kwargs too, so they cover its whole verify wait.
            # Within E2B's cap (compile_spec checks it)
            agent_life = (math.ceil(tc.agent.override_timeout_sec) + E2B_SETUP_S
                          + math.ceil(in_agent_env))
            tc.environment.kwargs.update(  # fixed: Harbor 0.27 renews it unless the interval is 0
                sandbox_timeout_sec=min(SANDBOX_MAX_S, max(agent_life, math.ceil(verify))),
                renew_interval_sec=0)
        elif config.environment.backend == "boxd":
            # the machine deletes itself after the Trial, setup, and the grading in it, as e2b's
            # sandbox lives; boxd has no lifetime cap
            agent_life = (math.ceil(tc.agent.override_timeout_sec) + E2B_SETUP_S
                          + math.ceil(in_agent_env))
            tc.environment.kwargs["auto_destroy_timeout_sec"] = max(agent_life, math.ceil(verify))
        # legion's subclasses: no secret in an argv (docker, podman); hf-sandbox's name, token
        tc.environment.import_path = ENVIRONMENTS[config.environment.backend]
        gateway = self.resources.providers.get("gateway") if self.resources is not None else None
        if self.resources is not None:
            await self.resources.add([self.agent])  # joins here (again: after a move)
            if self._closes:  # a close during the add removed the agent before it was added
                await self.resources.remove([self.agent])
                raise RuntimeError("agent closed")
            bound = self.resources.bind(self.agent, tc)
            if gateway is not None:  # the inference key stays on this worker
                gateway.route(self.agent, tc.agent, key, self.spec.resolved_model.headers,
                              inference.endpoint_for(swarm or "", self.agent))  # as written
                launch.behind_gateway(tc.agent, config.harness)
            if tc.environment.mounts and config.environment.backend in SANDBOXES:
                raise RuntimeError(f"{config.environment.backend} has no mounts: use the "
                                   "resources' http transport")
            for name, meta in bound.items():  # e.g. board rules not enforced without mounts
                if meta.get("warning") and getattr(self.host, "emit", None):
                    self.host.emit(self.agent, {"resource": name, "kind": "warning",
                                                "data": {"warning": meta["warning"]}})
        await self._drop_network(self._network)  # the last Trial's: it has ended
        networks = None
        if config.environment.backend not in SANDBOXES:  # a remote VM: no local network
            # the agent's env (inference key, resource tokens): kept out of every exec's argv
            tc.environment.kwargs["secret_names"] = sorted(tc.agent.env)
            if gateway is not None and config.environment.backend == "docker":
                tc.environment.kwargs["host_alias"] = True  # the gateway's host (podman has it)
            # one network per Trial, outside host and VPN routes: docker's default pools run
            # out after about 30 compose projects on a host
            self._network = networks = launch.TrialNetworks(
                self._network_id, engine=config.environment.backend)
            await networks.start()
            self.root.mkdir(parents=True, exist_ok=True)
            tc.environment.extra_docker_compose = [await networks.create(
                tc.trial_name, self.root / f"{tc.trial_name}-network.json")]
        self._creating = True
        try:
            try:
                trial = await launch.Trial.create(tc)
            except EgressProbeFailed:  # Harbor's cached False: probe again before failing
                if not await recheck_egress(ENGINES[config.environment.backend]):
                    raise
                trial = await launch.Trial.create(tc)
            launch.check_trial_artifacts(trial)
            held = trial_secrets(trial, values=[key] if key else [])  # the key behind a gateway
            self._held |= held
            if hasattr(self.host, "remember"):
                self.host.remember(held)
            if self._closes:  # closed while this Trial was being created
                await self._drop_network(networks)  # a close may have taken self._network
                raise RuntimeError("agent closed")
            if config.success_check and not trial.agent_environment.capabilities.docker_compose:
                await self._drop_network(networks)
                raise RuntimeError(f"success_check runs in a task sidecar, and backend "
                                   f"{config.environment.backend} cannot run sidecar services")
            if config.harness == "pi":
                launch.attach_pi_setup(trial, inference, config.limits.command_timeout_seconds)
            if self.bundle is not None:
                launch.attach_tool_setup(trial, self.bundle)
            channel = Channel(emit=self._emit, prompts=self._prompts, home=self.home,
                              model=self.spec.harness_model, trial_seconds=trial_seconds,
                              max_turns=config.limits.agent_max_turns, restore=restore,
                              metered=gateway is not None,
                              remaining_output_tokens=self._output_budget, take=self._take)
            if config.snapshot_interval_s is not None:
                resource_root = self.host.root if self.host is not None else self.root
                channel.snapshots = WorkspaceSnapshots(
                    config.snapshot_interval_s, resource_root / "resources" / BUNDLE,
                    self.host.secrets if self.host is not None else self.secrets,
                    checkpoint=self.host.snapshot_checkpoint if self.host is not None else None)
            self._endpoint(channel, tc.agent.base_url)
            trial.agent.channel = channel
            self.trial = trial
            self._run = run = asyncio.create_task(trial.run(), name=tc.trial_name)
            run.add_done_callback(lambda task: self._ended(trial, task))
        finally:
            self._creating = False
        ready = asyncio.create_task(channel.ready.wait())
        try:
            await asyncio.wait({ready, run}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            run.cancel()
            raise
        finally:
            ready.cancel()
        if channel.ready.is_set():
            self._last_seen = datetime.now(UTC)  # it just ran LegionPi's setup
            self._pinger = asyncio.create_task(self._heartbeat(trial, run))
        if channel.ready.is_set() and config.success_check is not None:
            self._success = None
            self._success_error = None
            self._success_watcher = asyncio.create_task(
                self._watch_success(trial, config.success_check))
        if not channel.ready.is_set():
            why = channel.restore_error or _why(trial, run)
            raise (ResumeError if channel.restore_error else RuntimeError)(
                f"Trial {tc.trial_name} did not start: {why}")

    async def _watch_success(self, trial, check) -> None:
        # Harbor merges compose stderr into stdout; Podman prints a provider banner there.
        # Frame only the trusted command's output instead of parsing that transport noise.
        command = (f"printf %s {shlex.quote(CHECK_START)}; sh -c {shlex.quote(check.command)} ; "
                   f'legion_check_rc=$?; printf %s {shlex.quote(CHECK_END)}; exit "$legion_check_rc"')
        while trial is self.trial and self.alive() and not self._closing:
            try:
                async with asyncio.timeout(5):
                    result = await trial.agent_environment.service_exec(
                        command, service=check.service, timeout_sec=5)
                if result.return_code != 0:
                    raise ValueError(f"check exited {result.return_code}")
                if len(result.stdout or "") > 16384:
                    raise ValueError("check response exceeds 16 KiB")
                output = (result.stdout or "").replace("\r\n", "\n")
                if output.count(CHECK_START) != 1 or output.count(CHECK_END) != 1:
                    raise ValueError("missing or ambiguous success check frame")
                body = json.loads(output.split(CHECK_START, 1)[1].split(CHECK_END, 1)[0])
                if not isinstance(body, dict) or type(body.get("success")) is not bool:
                    raise ValueError("check must return a JSON boolean success")
                self._success_error = None
                if body["success"]:
                    self._success = {"trial_id": trial.config.trial_name,
                                     "observed_at": datetime.now(UTC).isoformat(),
                                     "evidence": body.get("evidence"),
                                     "verification": "pending"}
                    if self._run.done():
                        self._verify_success(_result(self._run))
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - retry failed probes, never infer success
                # Do not include command stdout or exception text: it may contain task secrets.
                error = f"success check failed ({type(exc).__name__})"
                if error != self._success_error:
                    log.warning("%s: %s", self.agent, error)
                    self._emit(AdapterEvent("error", error=error,
                                            data={"reason": "success_check"}))
                self._success_error = error
            await asyncio.sleep(30)

    async def _heartbeat(self, trial: Any, run: asyncio.Task) -> None:
        """Ping the Trial's sandbox during turns (jittered, so a worker's pings do not burst);
        after LOST_AFTER without an answer, cancel the Trial: `_ended` reports it, and the next
        prompt starts a new one. Between turns LegionPi probes it, and after its run() Harbor
        stops it for the verifier."""
        seen = time.monotonic()
        while True:
            await asyncio.sleep(PING * random.uniform(0.8, 1.2))
            if trial is not self.trial or run.done():
                return
            if not trial.agent.busy:
                seen = time.monotonic()
                continue
            try:
                async with asyncio.timeout(PING_TIMEOUT):
                    result = await trial.agent_environment.exec("true", timeout_sec=PING_TIMEOUT)
                if result.return_code == 0:
                    seen, self._last_seen = time.monotonic(), datetime.now(UTC)
                    continue
            except Exception:  # noqa: BLE001, S110 - a missed ping; LOST_AFTER decides
                pass
            if time.monotonic() - seen >= LOST_AFTER and not run.done() and not self._closing:
                trial.agent.why = f"sandbox not answering for {LOST_AFTER:.0f} s"
                log.warning("%s: Trial %s: %s", self.agent, trial.config.trial_name, trial.agent.why)
                run.cancel()  # a turn in flight ends with it (`exited`: the runtime interrupts it)
                await asyncio.wait({run}, timeout=CANCEL_WAIT)
                run.cancel()  # Harbor's output recovery may hang on it too; its stop is shielded
                return

    async def _drop_network(self, networks: Any) -> None:
        """Remove a Trial's network once its environment has stopped."""
        if networks is None:
            return
        if self._network is networks:
            self._network = None
        try:
            await networks.stop()
        except Exception as e:  # noqa: BLE001 - a leftover network holds a subnet, not the run
            log.warning("%s: Trial network not removed: %s", self.agent, e)

    def _verify_success(self, result: Any) -> None:
        if self._success is not None:
            verifier = getattr(result, "verifier_result", None)
            rewards = getattr(verifier, "rewards", None)
            self._success.update(verification=("passed" if rewards and
                rewards.get("reward") == 1 and not result.exception_info else "failed"),
                rewards=rewards)

    def _ended(self, trial: Any, task: asyncio.Task) -> None:
        """Done callback of a Trial's run(): roll over after trial_hours, report a failure
        (now, or at the next burst). Its results go to the results dir too, when there is
        one (legion.worker.harbor)."""
        self.result = _result(task)
        if self.resources is not None and (gw := self.resources.providers.get("gateway")):
            agent = trial.config.agent
            gw.end(agent.env.get(agent.model_api_key_name))  # its gateway token (gateway.route)
        # its files scrubbed of its verifier's values, then kept, off the event loop (close()
        # waits for it)
        self._finish(trial)
        if trial is self.trial:
            self._verify_success(self.result)
        if trial is not self.trial or not trial.agent.channel.ready.is_set():
            return  # superseded, or never ready: whoever started it reports that
        try:  # unmounted (hf-sandbox): Harbor's download at the end beats the turn server's last one
            trial.agent.keep_sessions()
        except OSError as e:
            log.warning("%s: sessions of Trial %s not kept: %s", self.agent,
                        trial.config.trial_name, e)
        why = _why(trial, task)
        log.info("%s: Trial %s ended: %s", self.agent, trial.config.trial_name, why)
        if why == "closed" or self._closing:
            return
        if why == "trial_hours":
            self._ensure()  # prompts queued as it ended go to the next Trial
            return
        self._resume_failed = trial.agent.channel.restore_error
        self._fail(f"Trial {trial.config.trial_name} ended: {why}")


def _result(task: asyncio.Task) -> Any:
    return None if task.cancelled() or task.exception() else task.result()


async def _settled(tasks: dict[str, asyncio.Task]) -> list[tuple[str, str]]:
    """Wait for every task; (its name, what it raised) for those that failed."""
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    return [(name, f"{type(r).__name__}: {r}") for name, r in zip(tasks, results)
            if isinstance(r, BaseException)]


def _why(trial: Any, task: asyncio.Task) -> str:
    """Why a Trial's run() ended: the turn server's reason, else Harbor's error (without any
    form of the values its verifier resolved from the worker's secrets)."""
    from legion.harbor.verifier import redact, secret_values  # Harbor loads with the first Trial

    if task.cancelled():  # the heartbeat says why when it cancelled the Trial
        return getattr(trial.agent, "why", None) or "cancelled"
    values = secret_values(trial.config.trials_dir / trial.config.trial_name)
    if task.exception() is not None:
        return redact(f"{type(task.exception()).__name__}: {task.exception()}", values)
    info = task.result().exception_info
    return (getattr(trial.agent, "why", None)
            or (redact(info.exception_message, values) if info is not None else None) or "ended")


def make_adapter(workdir: Path, name: str, spec: TypeSpec, *, host: Any = None) -> HarborAdapter:
    """The worker's factory for harness `harbor` (legion.registry); `host` is the worker's
    HarborHost (its Resources, tool bundle and task download)."""
    return HarborAdapter(workdir, name, spec, host=host)
