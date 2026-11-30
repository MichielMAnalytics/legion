"""HarborAdapter + LegionPi on fakes: a FakeTrial (test_launch's) that runs the real LegionPi
against a FakeEnv (after harbor-core's test_agent.py) whose `pi --print` writes a canned pi.txt
(and `codex exec`, `claude --verbose` their own outputs and session files, for LegionCodex and
LegionClaudeCode).
Container networks are faked at their command boundary (legion.harbor.networking.command), and
so is the worker's pull of Harbor's egress probe image (legion.harbor.envs._engine)."""

import asyncio
import json
import math
import os
import re
import shlex
import shutil
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import ExceptionInfo, TrialResult
from harbor.models.verifier.result import VerifierResult
from harbor.trial.hooks import TrialEvent

from legion import latency, secrets_file
from legion.harbor import agent as legion_agent
from legion.harbor import envs, launch, networking
from legion.harbor.agent import LegionPi
from legion.harbor.config import HOST_ALIASES
from legion.harbor.spec import Spec, compile_spec
from legion.models import VERIFY_WAIT, Inference
from legion.worker.adapters import harbor as harbor_adapter
from legion.worker.adapters.base import ResumeError, transient_error
from legion.worker.adapters.harbor import HarborAdapter, make_adapter
from legion.worker.harbor import HarborHost

from .test_envs import compose, fake_engine
from .test_launch import FakeTrial
from .test_verifier import SECRETS, VALUES, bad_reward, verifier

EXAMPLES = Path(__file__).parent / "examples"
TASK = {
    "registry_commit": "d" * 40,
    "dataset": "terminal-bench-2.1@2.1.0",
    "task": {"git_url": "https://example.com/tasks.git", "git_commit_id": "c" * 40, "path": "t"},
}
SESSIONS = "/logs/agent/pi/sessions"
NATIVE = {"codex": "codex exec ", "claude-code": "claude --verbose",  # what each call runs
          "antigravity": legion_agent.LegionAntigravity.AGY}
KILL_PI = legion_agent.kill_command(LegionPi.PROCESS)
KILLS = [legion_agent.kill_command(server.PROCESS) for server in (
    LegionPi, legion_agent.LegionCodex, legion_agent.LegionClaudeCode)]


class Fakes:
    """What every fake Trial and environment of a test shares, and what they record."""

    def __init__(self):
        self.trials, self.pi, self.root, self.uploads, self.net = [], [], [], [], []
        self.execs = []
        self.reward = 1.0
        self.success_response = None
        self.success_gate = None
        self.success_calls = []
        self.pi_env = []  # each `pi --print` exec's env
        self.prompts = []  # each call's prompt
        self.files = []  # each upload_file's target
        self.probe_ok, self.upload_fails, self.kill_fails = True, False, False
        self.probe_hangs = False  # `true` (a probe or ping) never answers: a hung sandbox
        self.fail = None  # pi call number -> "exit" | "provider"
        self.hold = set()  # pi call numbers that wait for release(n) or a kill
        self.gates = {}
        self.mounted = True  # False: /logs/agent lives in the env (hf-sandbox), not on the host
        self.start_gate = self.verify_gate = None  # set: Trial.run waits for them
        self.route_gate = None  # set: `ip route` (a Trial network's first command) waits for it
        self.steps = False  # True: the verifier's files land as a multi-step Trial's
        self.compose = True  # the environment's Harbor docker_compose capability (sidecars)
        self.verify = None  # set: verify(trial_dir) is the verifier (a real one: test_verifier)
        self.task = None  # set: the Trials' Harbor Task (its task.toml: how long they grade)
        self.engine = []  # each container engine call of the probe image's pull (envs._engine)

    def gate(self, n):
        return self.gates.setdefault(n, asyncio.Event())

    def release(self, n):
        self.gate(n).set()


class FakeEnv:
    def __init__(self, logs_dir, fakes):
        self.logs_dir, self.fakes, self.default_user = logs_dir, fakes, None
        self.killed = False
        self.capabilities = EnvironmentCapabilities(docker_compose=fakes.compose)

    async def service_exec(self, command, *, service, timeout_sec):
        # Compose mixes a banner from stderr into stdout; the command frames its JSON body.
        from legion.worker.adapters.harbor import CHECK_END, CHECK_START

        parts = shlex.split(command)
        original = parts[parts.index("-c") + 1]
        self.fakes.success_calls.append((original, service, timeout_sec))
        if self.fakes.success_gate is not None:
            await self.fakes.success_gate.wait()
        if original == "after-first-turn":
            from ..worker_fakes import until

            await until(lambda: bool(self.fakes.pi))
            original = '{"success": true}'
        return ExecResult(return_code=0, stdout="compose provider banner" + CHECK_START
                          + (self.fakes.success_response or original) + CHECK_END)

    async def upload_file(self, source, target):
        self.fakes.files.append(str(target))

    async def upload_dir(self, source, target):
        if self.fakes.upload_fails:
            raise OSError("upload failed")
        self.fakes.uploads.append((Path(source), target))
        shutil.copytree(source, self._remote(target), dirs_exist_ok=True)

    def is_path_mounted(self, environment_path, host_path):
        return self.fakes.mounted

    def _remote(self, path):
        return self.logs_dir / Path(path).relative_to("/logs/agent")

    async def download_file(self, source, target):
        shutil.copy2(self._remote(source), target)

    async def download_dir(self, source, target):
        shutil.copytree(self._remote(source), target, dirs_exist_ok=True)

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        f = self.fakes
        f.execs.append(command)
        if command == "true":
            if f.probe_hangs:
                await asyncio.Event().wait()
            return ExecResult(return_code=0 if f.probe_ok else 1)
        if user == "root":
            f.root.append(command)
        if any(command.endswith(kill) for kill in KILLS):
            if f.kill_fails:
                return ExecResult(return_code=1)
            self.killed = True
            for gate in f.gates.values():
                gate.set()
            return ExecResult(return_code=0)
        if cleared := re.search(r"rm -f (/logs/agent/\S+)", command):  # the last call's output
            self._remote(cleared[1]).unlink(missing_ok=True)
        if "CODEX_RUNTIME_ID" in command:  # Codex asks the agent's uid and gid
            return ExecResult(return_code=0, stdout="CODEX_RUNTIME_ID 0 0\n")
        harness = next((h for h, call in NATIVE.items() if call in command), None)
        if " pi --print " not in command and harness is None:
            return ExecResult(return_code=0)
        f.pi.append(command)
        f.pi_env.append(env)
        n = len(f.pi)
        # Harbor's Pi and Claude Code pass the instruction in <AGENT>_INSTRUCTION_<hex>
        prefix = "CLAUDE_CODE_INSTRUCTION_" if harness == "claude-code" else "PI_INSTRUCTION_"
        words = shlex.split(command)
        if harness in ("claude-code", None):
            prompt = next(v for k, v in env.items() if k.startswith(prefix))
        elif harness == "antigravity":
            prompt = next(w for w in words if w.startswith("--prompt=")).removeprefix("--prompt=")
        else:
            prompt = words[words.index("2>&1") - 1]
        f.prompts.append(prompt)
        if n in f.hold or prompt.endswith("[hold]"):  # [hold]: a tiny run's long turn
            await f.gate(n).wait()
        if self.killed:
            self.killed = False
            return ExecResult(return_code=143, stderr="Terminated")
        failure = f.fail and f.fail(n)
        if failure == "exit":
            return ExecResult(return_code=1, stderr="boom")
        if harness:
            return self._native(harness, n, prompt, failure)
        message = {
            "role": "assistant",
            "content": [{"type": "text", "text": f"reply-{n}"}],
            "usage": {"input": 1000, "cacheRead": 500, "output": 100},
        }
        if failure == "max_turns":
            message.update(content=[], errorMessage="This operation was aborted", usage={})
        if failure in ("output_budget", "output_budget_2048"):
            message.update(content=[], errorMessage="This operation was aborted", usage={})
        if failure == "provider":
            message.update(content=[], errorMessage="429 Too Many Requests")
        if failure == "server":  # a 500 before any token
            message.update(content=[], errorMessage="500 Internal Server Error", usage={})
        if failure == "rejected":  # the model refuses the request (e.g. the history)
            message.update(content=[], errorMessage="400 Bad Request", usage={})
        prefix = ""
        if failure == "max_turns":
            prefix = json.dumps({"type": "turn_end"}) + "\n"
        elif failure in ("output_budget", "output_budget_2048"):
            output = 2048 if failure == "output_budget_2048" else 500
            prefix = (
                json.dumps({"type": "message_end", "message": {
                    "role": "assistant", "content": [{"type": "text", "text": "partial"}],
                    "usage": {"input": 1000, "output": output},
                }}) + "\n"
                + json.dumps({"type": "turn_end"}) + "\n"
            )
        (self.logs_dir / "pi.txt").write_text(
            prefix + json.dumps({"type": "message_end", "message": message}) + "\n"
        )
        sessions = self.logs_dir / "pi" / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        with (sessions / "s.jsonl").open("a") as out:
            # the prompt too: the tiny runs' "what the model was told" (tests/tinyrun.py)
            out.write(json.dumps({"call": n, "prompt": prompt, "type": "message",
                                  "timestamp": int(time.time() * 1000),
                                  "message": message}) + "\n")
        return ExecResult(return_code=0)


    def _native(self, harness, n, prompt, failure=None):
        """A Codex, Claude Code or Antigravity call: its JSON-lines output (one reply, its
        usage) and one line more in its session file, where the real CLI keeps it under
        /logs/agent (agy under $HOME: there after legion copies it)."""
        if harness == "codex":
            out, session = "codex.txt", "sessions/2026/11/26/rollout-2026-11-26T10-00-00-s.jsonl"
            events = [{"type": "item.completed",
                       "item": {"type": "agent_message", "text": f"reply-{n}"}},
                      {"type": "item.completed",
                       "item": {"type": "command_execution", "command": "ls"}},
                      {"type": "turn.completed", "usage": {
                          "input_tokens": 1500, "cached_input_tokens": 500, "output_tokens": 100}}]
        elif harness == "antigravity":
            out, session = "antigravity-stream.jsonl", "sessions/conversations/c.db"
            events = [{"event": "init", "conversation_id": "c"},
                      {"event": "step_update", "step_update": {
                          "step_index": 1, "state": "ACTIVE", "step_type": "agent_response",
                          "text_delta": "reply-"}},
                      {"event": "step_update", "step_update": {
                          "step_index": 1, "state": "DONE", "step_type": "agent_response",
                          "text_delta": f"reply-{n}"}},
                      {"event": "step_update", "step_update": {
                          "step_index": 2, "state": "DONE", "step_type": "tool",
                          "tool_name": "run_command", "usage": {"input_tokens": 7}}},
                      {"event": "result", "result": {"status": "SUCCESS", "usage": {
                          # under --continue, the conversation's running total
                          "input_tokens": 1000 * n, "cache_read_tokens": 500 * n,
                          "output_tokens": 100 * n}}}]
        else:
            out, session = "claude-code.txt", "sessions/projects/-app/s.jsonl"
            events = [{"type": "assistant", "message": {"content": [
                          {"type": "text", "text": f"reply-{n}"},
                          {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}},
                      {"type": "result", "is_error": failure == "max_turns", "usage": {
                          "input_tokens": 1000, "cache_read_input_tokens": 500,
                          "output_tokens": 100}}
                      | ({"subtype": "error_max_turns"} if failure == "max_turns" else {})]
        (self.logs_dir / out).write_text("".join(json.dumps(e) + "\n" for e in events))
        path = self.logs_dir / session
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as file:
            file.write(json.dumps({"call": n, "prompt": prompt}) + "\n")
        return ExecResult(return_code=0)


class Trial(FakeTrial):
    """A Trial's life as Harbor runs it: hooks, the agent's run(), then the verifier."""

    def __init__(self, config, fakes):
        super().__init__(config, [])
        self.logs_dir = logs_dir = config.trials_dir / config.trial_name / "agent"
        logs_dir.mkdir(parents=True, exist_ok=True)  # as Harbor: a new worker reuses t1
        self.agent = AgentFactory.create_agent_from_config(config.agent, logs_dir=logs_dir)
        remote = logs_dir if fakes.mounted else logs_dir.parent / "remote"
        remote.mkdir(exist_ok=True)
        self.agent_environment = FakeEnv(remote, fakes)
        self.fakes, self.verified, self.cancelled = fakes, False, False
        if fakes.task is not None:
            self.task = fakes.task

    async def run(self):
        try:
            return await self._life()
        except asyncio.CancelledError:
            if not self.fakes.mounted:  # Harbor downloads /logs/agent, stops the environment
                shutil.copytree(self.agent_environment.logs_dir, self.logs_dir, dirs_exist_ok=True)
            await asyncio.sleep(0.05)
            self.cancelled = True
            raise

    async def _life(self):
        if self.fakes.start_gate:
            await self.fakes.start_gate.wait()
        hook = self.hooks.get(TrialEvent.AGENT_START)
        if hook is not None:
            await hook(None)
        instruction = "TASK\n\n" + self.config.extra_instructions[0]
        try:
            await self.agent.run(instruction, self.agent_environment, AgentContext())
        except Exception as exc:  # noqa: BLE001 - Harbor records any agent failure
            self.result.exception_info = ExceptionInfo.from_exception(exc)
            return self.result
        finally:
            if not self.fakes.mounted:  # Harbor downloads /logs/agent after the agent phase
                remote = self.agent_environment.logs_dir
                shutil.copytree(remote, self.logs_dir, dirs_exist_ok=True)
        if self.fakes.verify_gate:
            await self.fakes.verify_gate.wait()
        self.verified = True
        trial_dir = self.config.trials_dir / self.config.trial_name  # as Harbor leaves it
        if self.fakes.verify is not None:  # Harbor records its error, then the result
            try:
                self.result.verifier_result = await self.fakes.verify(trial_dir)
            except Exception as exc:  # noqa: BLE001 - as Harbor's Trial.run
                self.result.exception_info = ExceptionInfo.from_exception(exc)
                (trial_dir / "exception.txt").write_text("".join(traceback.format_exception(exc)))
            (trial_dir / "result.json").write_text(self.result.model_dump_json())
            return self.result
        self.result.verifier_result = VerifierResult(rewards={"reward": self.fakes.reward})
        verifier = trial_dir / ("steps/check/verifier" if self.fakes.steps else "verifier")
        verifier.mkdir(parents=True, exist_ok=True)
        (verifier / "reward.txt").write_text("1")
        (trial_dir / "result.json").write_text(self.result.model_dump_json())
        return self.result


def install(setattr) -> Fakes:
    """Harbor's Trial.create and the container-network commands faked through `setattr` (the
    `fakes` fixture; tests/harbor/fake_worker.py in a worker process)."""
    shared = Fakes()

    async def create(config):
        trial = Trial(config, shared)
        shared.trials.append(trial)
        return trial

    async def command(*args):  # docker or podman, and `ip route`
        shared.net.append(args)
        if args[0] == "ip" and shared.route_gate:
            await shared.route_gate.wait()
        if args[0] == "ip":
            return 0, "[]", ""
        if args[2] == "inspect":  # legion-<run id>-<participant>
            return 0, json.dumps([{"Labels": {"io.legion.run": args[3].split("-")[1]}}]), ""
        return 0, "", ""

    async def engine(cls, *args, timeout):  # docker or podman: the egress probe image's pull
        shared.engine.append(args)
        return int(args[:2] == ("image", "inspect")), ""  # not there yet: pulled

    setattr(launch.Trial, "create", create)
    setattr(networking, "command", command)
    setattr(envs, "_engine", engine)
    return shared


@pytest.fixture
def fakes(monkeypatch):
    for name in ("HF_TOKEN", "HF_INFERENCE_TOKEN"):
        monkeypatch.setenv(name, "test-inference-secret")
    return install(monkeypatch.setattr)


@pytest.fixture
def clock(monkeypatch):
    """LegionPi's monotonic clock, moved by hand; an idle Trial looks at it every 20 ms."""
    now = [0.0]
    monkeypatch.setattr(legion_agent, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(legion_agent, "PROBE", 0.02)
    return now


def type_spec(backend="docker", task=TASK, **limits):
    spec = Spec.load(EXAMPLES / "pi-hf.yaml", env={})
    spec.environment.backend = backend
    if backend in ("hf-sandbox", "e2b"):  # never the worker's Hub token
        spec.inference.api_key_env = "HF_INFERENCE_TOKEN"
    for key, value in limits.items():
        setattr(spec.limits, key, value)
    return compile_spec(spec, task).types["agent"]


def adapter(tmp_path, **kw) -> HarborAdapter:
    return make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", type_spec(**kw))


async def read(events, until, count=1):
    """Events up to the count-th one of kind `until`."""
    out = []
    while count:
        ev = await asyncio.wait_for(anext(events), 5)
        out.append(ev)
        count -= ev.kind == until
    return out


async def start(a, session_id=None):
    return await a.start(a.workdir, session_id, a.spec), a.events()


async def test_a_trial_is_named_for_its_swarm(fakes, tmp_path, monkeypatch):
    """Harbor's compose project is `<trial_name>__env` and its start takes down whatever runs
    under that name: another swarm's agent-0000 on this host must not share it."""
    from harbor.environments.docker.docker import _sanitize_docker_compose_project_name

    monkeypatch.setenv("SWARM", "crew-2")  # the worker's env
    a = adapter(tmp_path)
    _, events = await start(a)
    from legion.harbor.artifacts import CheckedArtifacts

    handler = fakes.trials[0]._artifact_handler
    assert isinstance(handler, CheckedArtifacts)
    assert handler.artifacts == ["/workspace"] and handler.logger is fakes.trials[0].handler_logger
    await a.send("Go.")
    assert (await read(events, "turn_ended"))[0].data == {"trial": "crew-2-agent-0000-t1"}
    project = f"{fakes.trials[0].config.trial_name}__env"
    assert _sanitize_docker_compose_project_name(project) == project  # a valid name as it is
    await a.stop()


async def test_one_trial_across_bursts(fakes, tmp_path):
    a = adapter(tmp_path)
    sid, events = await start(a)
    await a.send("First prompt.")
    evs = await read(events, "turn_ended")
    assert [e.kind for e in evs] == ["turn_started", "message", "usage", "turn_ended"]
    assert evs[0].data == {"trial": "agent-0000-t1"} and evs[-1].status == "completed"
    usage = evs[2]
    assert usage.model == "moonshotai/Kimi-K2.5"  # priced under the model's Hub id
    assert (usage.usage.input, usage.usage.cache_read, usage.usage.output) == (1000, 500, 100)
    assert evs[1].message["content"][0]["text"] == "reply-1"
    await a.stop()
    assert (await read(events, "exited"))[-1].kind == "exited"
    assert a.alive() and isinstance(fakes.trials[0].agent, LegionPi)

    assert (await start(a, sid))[0] == sid
    events = a.events()
    await a.send("Second.")
    assert (await read(events, "turn_ended"))[-1].status == "completed"
    assert len(fakes.trials) == 1
    (first, second), (told, then) = fakes.pi, fakes.prompts
    assert "--continue" not in first and "TASK" in told and "First prompt." in told
    assert "You are agent-0000, working on your own isolated copy of this task." in told
    assert "--continue" in second and "TASK" not in then and "Second." in then
    (session,) = a.session_files(sid)
    assert session == a.home / "sessions" / "s.jsonl" and a.session_dir == a.root  # purge()
    assert len(session.read_text().splitlines()) == 2
    # Harbor's post-run hook (it writes trajectory.json) gets the Trial's totals: run() leaves
    # its context empty, so Harbor calls it
    context = AgentContext()
    fakes.trials[0].agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (3000, 200)


def native_spec(harness):
    """pi-hf.yaml's agents on Codex, Claude Code or Antigravity, at their provider's API."""
    spec = Spec.load(EXAMPLES / "pi-hf.yaml", env={})
    url, key = {"codex": ("https://api.openai.com/v1", "OPENAI_ROLE_KEY"),
                "claude-code": ("https://api.anthropic.com", "ANTHROPIC_ROLE_KEY"),
                "antigravity": ("https://generativelanguage.googleapis.com",
                                "GEMINI_ROLE_KEY")}[harness]
    spec.harness, spec.model = harness, "native-model"
    spec.inference = Inference(urls=[url], api_key_env=key)  # api_format: Harbor's
    return compile_spec(spec, TASK).types["agent"]


@pytest.mark.parametrize("mounted", [True, False])  # False: hf-sandbox, e2b
@pytest.mark.parametrize("harness, key, resume, session", [
    ("codex", "OPENAI_API_KEY", "codex exec resume --last ",
     "2026/11/26/rollout-2026-11-26T10-00-00-s.jsonl"),
    ("claude-code", "ANTHROPIC_API_KEY", "--continue ", "projects/-app/s.jsonl"),
    ("antigravity", "GEMINI_API_KEY", "--continue ", "conversations/c.db"),
])
async def test_native_harness_turns_resume_their_sessions(
        fakes, tmp_path, monkeypatch, harness, key, resume, session, mounted):
    """Harbor's own Codex, Claude Code and Antigravity under the turn server (Antigravity's
    resume is legion's: `agy --continue`): each call gets only the role's
    key, under the harness's own name (never another role's key or the worker's Hub token),
    usage comes from the call's output, and the native session files are kept at their paths and
    put back for a relaunched worker's Trial, whose first turn resumes them."""
    secrets = {"OPENAI_ROLE_KEY": "openai-secret", "ANTHROPIC_ROLE_KEY": "anthropic-secret",
               "GEMINI_ROLE_KEY": "gemini-secret"}
    for name, value in secrets.items():  # a worker holding both (each type's has only its own)
        monkeypatch.setenv(name, value)
    login = tmp_path / "auth.json"
    login.write_text("{}")
    # a local worker has the operator's shell: logins, other keys and endpoints Harbor reads
    operator = {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret", "ANTHROPIC_AUTH_TOKEN": "auth-secret",
                "CODEX_API_KEY": "codex-secret", "AWS_BEARER_TOKEN_BEDROCK": "aws-secret",
                "ANTHROPIC_BASE_URL": "https://elsewhere.example",
                "OPENAI_BASE_URL": "https://elsewhere.example/v1",
                "CODEX_AUTH_JSON_PATH": str(login), "CODEX_FORCE_AUTH_JSON": "1",
                "CLAUDE_FORCE_OAUTH": "1", "CLAUDE_CODE_USE_BEDROCK": "1",
                "CLAUDE_CODE_SUBAGENT_MODEL": "elsewhere-model",
                "GOOGLE_API_KEY": "google-secret", "AGY_ADC_AUTH": "true",
                "GOOGLE_GEMINI_BASE_URL": "https://elsewhere.example"}
    for name, value in operator.items():
        monkeypatch.setenv(name, value)
    fakes.mounted = mounted
    spec = native_spec(harness)
    own = secrets[spec.resolved_model.inference.key_env]
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", spec)
    sid, events = await start(a)
    await a.send("First.")
    evs = await read(events, "turn_ended")
    assert evs[0].kind == "turn_started" and [e.kind for e in evs[-2:]] == ["usage", "turn_ended"]
    messages = [e.message for e in evs if e.kind == "message"]  # in legion's (Pi's) shape
    assert messages[0]["content"][0]["text"] == "reply-1" and evs[-1].status == "completed"
    calls = [b for m in messages for b in m["content"] if b.get("type") == "toolCall"]
    assert calls and (harness != "claude-code" or calls[0]["arguments"] == {"command": "ls"})
    u = evs[-2].usage
    assert (evs[-2].model, u.input, u.cache_read, u.output) == ("native-model", 1000, 500, 100)
    await a.stop()  # the burst ends: its sessions (pulled when unmounted), then their summary
    assert (await read(events, "exited"))[-1].kind == "exited"
    if harness in latency.REPLAYED:
        record = latency.recorded(a.home, a._latency.glob)  # fresh: it read all of every session
        assert record and list(record[0]["sources"]) == [session]
        assert a.home / latency.RECORD in a.artifact_files()
    else:  # Antigravity's SQLite sessions are not replayed: no summary, the burst still ends
        assert a._latency is None and not (a.home / latency.RECORD).exists()
    await start(a, sid)
    events = a.events()
    await a.send("Second.")
    u = next(e for e in await read(events, "turn_ended") if e.kind == "usage").usage
    assert (u.input, u.cache_read, u.output) == (1000, 500, 100)  # the call's own, not the total
    assert resume not in fakes.pi[0] and "TASK" in fakes.prompts[0]
    assert resume in fakes.pi[1] and "TASK" not in fakes.prompts[1]
    url = {"codex": ("OPENAI_BASE_URL", "https://api.openai.com/v1"),
           "claude-code": ("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
           "antigravity": ("GOOGLE_GEMINI_BASE_URL",
                           "https://generativelanguage.googleapis.com")}[harness]
    for env in fakes.pi_env:
        assert env[key] == own and env[url[0]] == url[1]  # the role's key, at the role's URL
        others = {*secrets.values(), "test-inference-secret", "oauth-secret", "auth-secret",
                  "codex-secret", "aws-secret", "google-secret"} - {own}
        assert not others & set(env.values()), sorted(env)
        assert not [v for v in env.values() if "elsewhere" in v or str(login) in v]
        if harness == "claude-code":  # every model alias is the role's model
            assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "native-model"
    assert not [f for f in fakes.files if f.endswith("auth.json")]  # no login uploaded
    await a.close()  # unmounted: the second turn's session comes with Harbor's download
    (path,) = a.session_files(sid)
    assert path == a.home / "sessions" / session and len(path.read_text().splitlines()) == 2

    shutil.rmtree(a.root / "trials")  # a relaunched worker: only the synced home is back
    synced = {*a.session_files(sid), *a.artifact_files()}
    for p in [p for p in a.home.rglob("*") if p.is_file() and p not in synced]:
        p.unlink()
    b = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", spec)
    _, events = await start(b, sid)
    assert fakes.uploads == [(b.home / "sessions", "/logs/agent/sessions")]
    await b.send("Third.")
    evs = await read(events, "turn_ended")
    u = next(e for e in evs if e.kind == "usage").usage
    assert evs[-1].status == "completed" and (u.input, u.cache_read, u.output) == (1000, 500, 100)
    assert resume in fakes.pi[2] and "TASK" not in fakes.prompts[2] and "Third." in fakes.prompts[2]
    assert len(path.read_text().splitlines()) == 3
    await b.close()


async def test_an_empty_first_prompt_sends_the_instruction_alone(fakes, tmp_path):
    a = adapter(tmp_path)
    sid, events = await start(a)
    await a.send("")
    assert (await read(events, "turn_ended"))[-1].status == "completed"
    (session,) = a.session_files(sid)
    prompt = json.loads(session.read_text().splitlines()[0])["prompt"]
    assert prompt == "TASK\n\n" + fakes.trials[0].config.extra_instructions[0]  # nothing after it


def pi_models(fakes, n=0):
    """The models.json the n-th Trial's Pi was last given (LegionPi's copy)."""
    (provider,) = json.loads((fakes.trials[n].agent.logs_dir / "models.json").read_text())[
        "providers"].values()
    return provider


def endpoint_spec(inference, backend="docker", window=None, namespace=""):
    spec = Spec.load(EXAMPLES / "pi-hf.yaml", env={})
    spec.environment.backend, spec.inference = backend, Inference.model_validate(inference)
    spec.namespace = namespace
    ts = compile_spec(spec, TASK).types["agent"]
    ts.resolved_model.context_window = window  # as the controller's apply pins it
    return ts


@pytest.mark.parametrize("namespace", ["", "huggingface"])
async def test_pi_gets_the_router_provider_bill_to_and_context_window(fakes, tmp_path, namespace):
    ts = endpoint_spec({"hf_router": {"provider": "deepinfra"}},
                       window=262144, namespace=namespace)
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    _, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    provider = pi_models(fakes)
    assert provider["baseUrl"] == "https://router.huggingface.co/v1"
    assert provider.get("headers", {}) == ({"X-HF-Bill-To": namespace} if namespace else {})
    assert provider["models"] == [
        {"id": "moonshotai/Kimi-K2.5:deepinfra", "contextWindow": 262144, "maxTokens": 32768}]
    assert "--model moonshotai/Kimi-K2.5:deepinfra" in fakes.pi[0]
    await a.close()


@pytest.mark.parametrize(("window", "expected"), [
    (None, 32768),
    (131072, 32768),
    (32768, 28672),
    (16384, 12288),
    (4096, None),
    (2048, None),
])
async def test_pi_default_max_tokens_clamps_to_context_window(fakes, tmp_path, window, expected):
    """Unset `inference.max_tokens` defaults to 32768, clamped to `window - 4096`; tiny windows
    leave `maxTokens` unset so Pi's existing value stands."""
    ts = endpoint_spec({"hf_router": {}}, window=window)
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    _, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    model = {"id": "moonshotai/Kimi-K2.5"}
    if window is not None:
        model["contextWindow"] = window
    if expected is not None:
        model["maxTokens"] = expected
    assert pi_models(fakes)["models"] == [model]
    await a.close()


@pytest.mark.parametrize("max_tokens", [8192, 81920])
async def test_pi_gets_inference_max_tokens(fakes, tmp_path, max_tokens):
    """Explicit `inference.max_tokens` overrides the default both lower and higher."""
    ts = endpoint_spec({"hf_router": {}, "max_tokens": max_tokens}, window=262144)
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    _, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    assert pi_models(fakes)["models"] == [
        {"id": "moonshotai/Kimi-K2.5", "contextWindow": 262144, "maxTokens": max_tokens}]
    await a.close()


async def test_pi_sends_the_resolved_sampling(fakes, tmp_path):
    """resolved_model's sampling (the spec's, then the Hub's defaults the controller pinned) is
    Pi's samplingParams, which it merges into every request; none set, none written."""
    ts = endpoint_spec({"hf_router": {}, "top_p": 0.8}, window=262144)
    ts.resolved_model.temperature, ts.resolved_model.top_k = 0.6, 20  # as the apply pins them
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    _, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    [model] = pi_models(fakes)["models"]
    assert model["samplingParams"] == {"temperature": 0.6, "top_p": 0.8, "top_k": 20}
    await a.close()


@pytest.mark.parametrize("effort,expected", [
    (None, None),
    ("off", {"enable_thinking": False}),
    ("on", {"enable_thinking": True}),
    ("low", {"enable_thinking": True, "reasoning_effort": "low"}),
])
async def test_pi_gets_the_resolved_thinking_template_options(fakes, tmp_path, effort, expected):
    ts = endpoint_spec({"urls": ["http://model:8000/v1"],
                        "api_format": "vllm_chat_completions", "reasoning_effort": effort})
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    try:
        _, events = await start(a)
        await a.send("go")
        await read(events, "turn_ended")
        provider = pi_models(fakes)
        assert provider["api"] == "openai-completions"
        assert "--thinking" not in fakes.pi[0]
        [model] = provider["models"]
        if expected is None:
            assert "compat" not in model and "reasoning" not in model
        else:
            assert model["reasoning"] is True
            assert model["compat"] == {
                "supportsDeveloperRole": False,
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": expected,
            }
    finally:
        await a.close()


async def test_pi_reaches_this_machine_through_podman(fakes, tmp_path):
    """`localhost` is the host as podman containers reach it, allowlisted; a server you run takes
    no key (Pi gets a placeholder). A running Trial keeps its endpoint and allowlist: a changed
    block restarts the type's workers instead (the controller)."""
    ts = endpoint_spec({"urls": ["http://localhost:8000/v1"]}, "podman", 32768)
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    sid, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    agent = fakes.trials[0].config.agent
    assert agent.base_url == pi_models(fakes)["baseUrl"] == "http://host.containers.internal:8000/v1"
    assert agent.extra_allowed_hosts == ["host.containers.internal"]
    assert agent.env["LEGION_INFERENCE_KEY"] == "legion-no-key" and agent.model_api_key_name == "LEGION_INFERENCE_KEY"
    assert pi_models(fakes)["models"] == [
        {"id": "moonshotai/Kimi-K2.5", "contextWindow": 32768, "maxTokens": 28672}]
    await a.stop()
    await read(events, "exited")

    moved = endpoint_spec({"urls": ["http://10.53.0.9:8000/v1"]}, "podman", 32768)
    assert await a.start(a.workdir, sid, moved) == sid
    await a.send("again")
    await read(a.events(), "turn_ended")
    assert len(fakes.trials) == 1
    assert pi_models(fakes)["baseUrl"] == "http://host.containers.internal:8000/v1"
    await a.close()


@pytest.mark.parametrize("backend", ["docker", "podman"])
async def test_a_gateway_holds_the_key_and_calls_the_model_as_written(
        fakes, tmp_path, monkeypatch, backend):
    """resources.gateway on a container backend: the Trial gets the gateway at its engine's host
    alias (docker's from an extra_hosts overlay) and a token in place of the key; the gateway
    calls the model at the URL as written, which this machine resolves."""
    from legion.harbor import sources

    from .fake_worker import download

    monkeypatch.setattr(sources, "download_task", download)
    monkeypatch.delenv("JOB_ID", raising=False)
    ts = endpoint_spec({"urls": ["http://localhost:8000/v1"], "api_key_env": "HF_TOKEN"}, backend)
    ts.harbor.resources = {"gateway": {}}
    host = HarborHost(tmp_path / "work" / "_harbor" / "_worker")
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts, host=host)
    await start(a)
    config = fakes.trials[0].config
    assert config.agent.base_url.startswith(f"http://{HOST_ALIASES[backend]}:")
    assert config.environment.kwargs.get("host_alias", False) is (backend == "docker")
    assert "test-inference-secret" not in config.agent.model_dump_json()
    upstream = host.resources.providers["gateway"].upstreams["agent-0000"]
    assert upstream.url == "http://localhost:8000/v1"
    await a.close()
    await host.close()


async def test_an_agent_keeps_its_server_across_trials_and_workers(fakes, tmp_path, monkeypatch):
    """The server is picked from the swarm and the agent's name, so the agent's Trial on the
    worker it is restored on after a restart calls the server of its first one (whose prefix
    cache holds its context), the one its heartbeat names."""
    from legion.worker.agents import AgentRuntime
    from legion.worker.events import Outbox

    monkeypatch.setenv("SWARM", "s3-maze-07")  # the workers' env
    ts = endpoint_spec({"urls": [f"http://10.0.0.{i}:8000/v1" for i in range(1, 15)]})
    old, new = (make_adapter(tmp_path / w / "agent-001", "agent-001", ts) for w in ("w1", "w2"))
    sid, events = await start(old)
    await old.send("go")
    await read(events, "turn_ended")
    await old.close()
    shutil.copytree(old.home / "sessions", new.home / "sessions")  # the bucket restore
    _, events = await start(new, sid)
    await new.send("go on")
    await read(events, "turn_ended")
    await new.close()
    first, second = (t.config.agent.base_url for t in fakes.trials)
    assert first == second == pi_models(fakes, 1)["baseUrl"]
    rt = AgentRuntime("agent-001", "agent", ts, swarm="s3-maze-07", work_root=tmp_path / "w2",
                      adapter=new, outbox=Outbox(), secret_source={})
    assert rt.heartbeat().endpoint == first.removeprefix("http://").removesuffix("/v1")


async def test_prompts_during_a_turn_join_the_next_turn(fakes, tmp_path):
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.hold = {1}
    await a.send("a")
    await read(events, "turn_started")
    await a.send("b")
    await a.send("c")
    fakes.release(1)
    evs = await read(events, "turn_ended", 2)
    assert [e.status for e in evs if e.kind == "turn_ended"] == ["completed", "completed"]
    assert len(fakes.pi) == 2 and fakes.prompts[1] == "b\n\nc"


async def test_stop_when_idle_keeps_the_trial_and_close_runs_the_verifier(fakes, tmp_path):
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    await a.stop()
    await a.stop()  # idempotent: one `exited`
    trial = fakes.trials[0]
    assert a.alive() and not trial.verified
    result = await a.close()
    assert trial.verified and result.verifier_result.rewards == {"reward": 1.0}
    assert not a.alive() and trial.agent.why == "closed"
    assert [e.kind for e in await read(events, "exited")] == ["exited"]


@pytest.mark.parametrize("harness", ["pi", "codex", "claude-code"])
async def test_stop_kills_a_turn_in_flight(fakes, tmp_path, monkeypatch, harness):
    for name in ("OPENAI_ROLE_KEY", "ANTHROPIC_ROLE_KEY"):
        monkeypatch.setenv(name, "role-secret")
    a = adapter(tmp_path) if harness == "pi" else make_adapter(
        tmp_path / "work" / "agent-0000", "agent-0000", native_spec(harness))
    _, events = await start(a)
    fakes.hold = {1}
    await a.send("a")
    await read(events, "turn_started")
    await a.send("queued while stopping")
    await a.stop()
    evs = await read(events, "exited")
    assert [(e.kind, e.status) for e in evs] == [("turn_ended", "interrupted"), ("exited", None)]
    assert any(c.endswith(KILLS[["pi", "codex", "claude-code"].index(harness)])
               for c in fakes.root)
    assert a.alive()
    _, events = await start(a)  # same Trial; the queued prompt was dropped
    await a.send("b")
    await read(events, "turn_ended")
    assert len(fakes.trials) == 1 and len(fakes.pi) == 2 and "queued" not in fakes.prompts[1]
    assert "TASK" in fakes.prompts[1]  # the killed first turn used no tokens: the task goes again


async def test_a_new_trial_gets_the_saved_sessions(fakes, tmp_path):
    a = adapter(tmp_path)
    (a.home / "sessions").mkdir(parents=True)
    (a.home / "sessions" / "s.jsonl").write_text('{"call": 0}\n')
    sid, events = await start(a, "s-1")
    assert sid == "s-1" and fakes.uploads == [(a.home / "sessions", SESSIONS)]
    await a.send("go on")
    await read(events, "turn_ended")
    assert "--continue" in fakes.pi[0] and "TASK" not in fakes.prompts[0]
    assert len((a.home / "sessions" / "s.jsonl").read_text().splitlines()) == 2


async def test_resume_errors(fakes, tmp_path):
    a = adapter(tmp_path)
    with pytest.raises(ResumeError, match="no session files"):
        await a.start(a.workdir, "gone", a.spec)
    assert fakes.trials == []
    (a.home / "sessions").mkdir(parents=True)
    (a.home / "sessions" / "s.jsonl").write_text("{}\n")
    fakes.upload_fails = True
    with pytest.raises(ResumeError, match="upload failed"):
        await a.start(a.workdir, "s-1", a.spec)
    sid, _ = await start(a)  # the runtime's fallback: a fresh session, nothing put back
    assert sid not in ("gone", "s-1") and len(fakes.trials) == 2 and a.alive()


async def test_a_failed_probe_reports_and_the_next_start_takes_a_new_trial(
    fakes, tmp_path, monkeypatch
):
    monkeypatch.setattr(legion_agent, "PROBE", 0.05)
    a = adapter(tmp_path)
    sid, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    fakes.probe_ok = False
    evs = await read(events, "exited")
    assert [e.kind for e in evs] == ["error", "exited"] and "idle probe failed" in evs[0].error
    fakes.probe_ok = True
    await a.stop()  # the burst's end; no second `exited`
    _, events = await start(a, sid)
    assert [t.config.trial_name for t in fakes.trials] == ["agent-0000-t1", "agent-0000-t2"]
    assert not fakes.trials[0].verified and fakes.uploads == [(a.home / "sessions", SESSIONS)]
    await a.send("b")
    await read(events, "turn_ended")
    assert "--continue" in fakes.pi[-1]


@pytest.mark.parametrize("failure, again", [("exit", True), ("provider", False)])
async def test_a_failed_first_turn_sends_the_task_again_only_without_tokens(
    fakes, tmp_path, failure, again
):
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.fail = lambda n: failure if n == 1 else None
    await a.send("a")
    ended = (await read(events, "turn_ended"))[-1]
    assert ended.status == "error"
    assert ended.data == ({} if failure == "exit" else {"reason": "model_transport"})
    await a.send("b")
    await read(events, "turn_ended")
    assert ("TASK" in fakes.prompts[1]) is again and ("--continue" in fakes.pi[1]) is not again


async def test_three_failed_turns_end_the_trial(fakes, tmp_path):
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.fail = lambda n: "exit" if n <= 3 else None
    for prompt in "abc":
        await a.send(prompt)
        await read(events, "turn_ended")
    evs = await read(events, "exited")
    assert [e.kind for e in evs] == ["error", "exited"] and "3 failed turns" in evs[0].error
    await asyncio.wait_for(asyncio.shield(a._run), 5)
    assert fakes.trials[0].verified  # LegionPi returned: Harbor ran the verifier
    _, events = await start(a, None)
    await a.send("d")
    assert (await read(events, "turn_ended"))[-1].status == "completed"
    assert len(fakes.trials) == 2


async def test_trial_hours_roll_over_to_a_new_trial(fakes, tmp_path, clock):
    a = adapter(tmp_path, trial_hours=1)
    _, events = await start(a)
    for prompt in ("a", "b"):
        clock[0] += 3600  # the Trial's time is up: it ends idle, before any prompt
        await asyncio.wait_for(asyncio.shield(a._run), 5)
        await a.send(prompt)  # starts the next Trial
        evs = await read(events, "turn_ended")
        assert [e.kind for e in evs] == ["turn_started", "message", "usage", "turn_ended"]
    assert [t.config.trial_name for t in fakes.trials] == [
        "agent-0000-t1", "agent-0000-t2", "agent-0000-t3",
    ]
    assert all(t.verified for t in fakes.trials[:2])
    assert "TASK" in fakes.prompts[0] and "--continue" in fakes.pi[1]
    assert fakes.uploads == [(a.home / "sessions", SESSIONS)]  # t3 got t2's session


async def test_the_worker_runtime_drives_one_trial_across_bursts(fakes, tmp_path):
    from legion.worker.agents import AgentRuntime
    from legion.worker.events import Outbox

    from ..worker_fakes import event_types, until

    a = adapter(tmp_path)
    spec = a.spec.model_copy(update={"idle_grace": "200ms"})
    rt = AgentRuntime("agent-0000", "agent", spec, swarm="sw", work_root=a.workdir.parent,
                      adapter=a, outbox=Outbox())
    await rt.setup(restore=False)
    for n, prompt in enumerate(("one", "two"), 1):
        await rt.prompt(prompt)
        await until(lambda n=n: rt.state.turns == n and rt.phase == "none")
    types = event_types(rt)
    assert (types.count("session_started"), types.count("session_resumed")) == (1, 1)
    assert types.count("turn_ended") == 2 and "error" not in types
    assert len(fakes.trials) == 1 and a.alive() and "--continue" in fakes.pi[1]
    assert rt.state.tokens["moonshotai/Kimi-K2.5"].input == 2000
    assert rt.state.last_summary == "reply-2"


@pytest.fixture
def egress(fakes, monkeypatch, tmp_path):
    """`egress(probe_fails)`: each Trial is created as Harbor creates one for a task with a
    non-public network policy, its environment running Harbor's egress probe first, on a fake
    `docker` (test_envs.fake_engine) whose probe fails `probe_fails` times (-1: always). Returns
    the probe runs so far."""
    create = launch.Trial.create

    async def probed(config):  # DockerEnvironment.__init__, for an allowlist task
        env = getattr(envs, config.environment.import_path.split(":")[1])  # legion's Docker
        env._egress_control_kernel_support()
        return await create(config)

    def install(probe_fails):
        calls = fake_engine(monkeypatch, tmp_path, "docker", probe_fails=probe_fails)
        monkeypatch.setattr(launch.Trial, "create", probed)
        return lambda: [c for c in calls() if c.startswith("container run")]

    yield install
    from harbor.environments.docker.docker import DockerEnvironment

    DockerEnvironment._egress_control_kernel_support.cache_clear()


async def test_a_trial_starts_once_a_failed_egress_probe_passes_again(fakes, egress, tmp_path):
    """The worker's first egress probe fails (a pull timeout under load, which Harbor caches
    for the process): the adapter clears it and probes again, and the Trial starts and runs."""
    probes = egress(probe_fails=1)
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("Go.")
    assert (await read(events, "turn_ended"))[-1].status == "completed"
    assert len(probes()) == 2 and len(fakes.trials) == 1
    await a.stop()


async def test_a_probe_that_keeps_failing_takes_the_agent_out_of_its_loop(fakes, egress, tmp_path):
    """The probe fails on every retry: each start fails with EgressProbeFailed (no Trial, no
    turn), and the START_FAILURE_LIMIT-th in a row ends the agent's loop as
    `egress_probe_failed` (the sweep's infrastructure failure), not at run_timeout."""
    from legion.worker.agents import START_FAILURE_LIMIT, AgentRuntime
    from legion.worker.events import Outbox

    from ..worker_fakes import until

    probes = egress(probe_fails=-1)
    a = adapter(tmp_path)
    rt = AgentRuntime("agent-0000", "agent", a.spec, swarm="sw", work_root=a.workdir.parent,
                      adapter=a, outbox=Outbox())
    await rt.setup(restore=False)
    kinds = lambda kind: [e.data["data"] for e in list(rt.outbox._q) if e.type == kind]
    for n in range(1, START_FAILURE_LIMIT + 1):
        assert not kinds("loop_stopped")
        await rt.prompt("go")  # the controller sends the deferred prompt again
        await until(lambda n=n: len(kinds("error")) == n and rt.phase == "none")
    assert all(e["error"].startswith("EgressProbeFailed: Docker: Harbor's egress kernel probe")
               for e in kinds("error"))
    assert [d["reason"] for d in kinds("prompt_deferred")] == ["start_failed"] * START_FAILURE_LIMIT
    assert kinds("loop_stopped") == [{"reason": "egress_probe_failed", "round": 0,
                                      "active": False, "start_failures": START_FAILURE_LIMIT}]
    assert fakes.trials == [] and "turn_started" not in [e.type for e in rt.outbox._q]
    assert len(probes()) == 1 + START_FAILURE_LIMIT * envs.PROBE_RETRIES


async def test_the_workers_harbor_setup_pulls_the_probe_image_once(fakes, tmp_path, monkeypatch):
    """Two agents' first Trials on one docker worker: its Harbor setup pulls Harbor's probe
    image once, before either Trial is created."""
    from harbor.environments.docker.docker import DockerEnvironment

    from legion.harbor import sources

    from .fake_worker import download

    monkeypatch.setattr(sources, "download_task", download)
    host = HarborHost(tmp_path / "work" / "_harbor" / "_worker")
    agents = [make_adapter(tmp_path / "work" / n, n, type_spec(), host=host)
              for n in ("agent-0000", "agent-0001")]
    await asyncio.gather(*(start(a) for a in agents))
    image = DockerEnvironment._EGRESS_CONTROL_KERNEL_PROBE_IMAGE
    assert fakes.engine == [("image", "inspect", image), ("pull", image)]
    for a in agents:
        await a.close()
    await host.close()


def lines(a):
    return len((a.home / "sessions" / "s.jsonl").read_text().splitlines())


async def test_unmounted_sessions_reach_home_at_rollover_and_close(fakes, tmp_path, clock):
    fakes.mounted = False  # hf-sandbox: LegionPi downloads the sessions every SYNC s only
    a = adapter(tmp_path, trial_hours=1)
    _, events = await start(a)
    for prompt in ("a", "b"):
        await a.send(prompt)
        await read(events, "turn_ended")
    assert lines(a) == 1  # the second turn's session is not downloaded yet
    clock[0] += 3600
    await asyncio.wait_for(asyncio.shield(a._run), 5)
    assert lines(a) == 2  # Harbor's download at the end, kept before the next Trial starts
    for prompt in ("c", "d"):
        await a.send(prompt)
        await read(events, "turn_ended")
    assert lines(a) == 3 and fakes.uploads == [(a.home / "sessions", SESSIONS)]
    await a.close()
    assert lines(a) == 4 and len(fakes.trials) == 2  # what BucketSync pushes after a drain


@pytest.mark.parametrize("message, transient", [
    ("Connection error.", True),
    ("connect ECONNREFUSED 10.0.0.5:8000", True),
    ("other side closed", True),
    ("504 Gateway Time-out", True),
    ("429 Too Many Requests", True),
    ("400 Bad Request: invalid tool schema", False),
    ("400 tool output: curl: (7) Failed to connect: Connection refused", False),  # quoted agent text
    ("Error: Unterminated string in JSON at position 12", False),
    ("API Error: 504 Gateway Timeout", True),  # Claude Code's words
    ("API Error: 400 tool output: Connection refused", False),
    ("unexpected status 400 Bad Request: tool output: request timed out", False),
])
def test_model_server_failures_are_transient(message, transient):
    assert transient_error(message) is transient


async def test_rate_limited_turns_do_not_end_the_trial(fakes, tmp_path):
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.fail = lambda n: "provider" if n <= 3 else None
    ended = []
    for prompt in "abcd":
        await a.send(prompt)
        ended.append((await read(events, "turn_ended"))[-1])
    assert [e.data.get("reason") for e in ended] == ["model_transport"] * 3 + [None]
    assert ended[-1].status == "completed" and len(fakes.trials) == 1 and a.alive()


async def test_a_prompt_sent_while_the_verifier_runs_ends_as_a_failed_turn(fakes, tmp_path):
    from ..worker_fakes import until

    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.fail, fakes.verify_gate = (lambda n: "exit"), asyncio.Event()
    for prompt in "abc":
        await a.send(prompt)
        await read(events, "turn_ended")
    await until(lambda: a.trial.agent.why is not None)  # LegionPi returned; Harbor verifies
    fakes.mounted, pulls = False, []  # unmounted: a pull now would run as the verifier's user
    a.trial.agent_environment.download_dir = lambda *args: pulls.append(args)
    await a.trial.agent.pull_sessions()  # what the burst's stop() calls
    fakes.mounted = True
    assert pulls == []
    await a.send("late")
    fakes.verify_gate.set()
    evs = await read(events, "exited")
    assert [(e.kind, e.status) for e in evs] == [
        ("turn_started", None), ("turn_ended", "error"), ("error", None), ("exited", None),
    ]
    assert "3 failed turns" in evs[1].error and len(fakes.pi) == 3


async def test_an_expired_trial_leaves_queued_prompts_to_the_next(fakes, tmp_path, clock):
    a = adapter(tmp_path, trial_hours=1)
    _, events = await start(a)
    fakes.hold = {1}
    await a.send("first")
    await read(events, "turn_started")
    await a.send("queued-during-the-turn")
    clock[0] += 3600
    fakes.release(1)
    evs = await read(events, "turn_ended", 2)
    assert [e.data for e in evs if e.kind == "turn_started"] == [{"trial": "agent-0000-t2"}]
    assert "queued-during-the-turn" in fakes.prompts[1] and fakes.trials[0].verified


async def test_a_failed_continue_restarts_the_session(fakes, tmp_path):
    a = adapter(tmp_path)
    (a.home / "sessions").mkdir(parents=True)
    (a.home / "sessions" / "s.jsonl").write_text('{"call": 0}\n')
    _, events = await start(a, "s-1")
    fakes.fail = lambda n: "exit" if n == 1 else None
    await a.send("go on")
    evs = await read(events, "exited")
    assert [e.kind for e in evs] == ["turn_started", "turn_ended", "error", "exited"]
    assert "resume failed" in evs[2].error
    with pytest.raises(ResumeError, match="--continue failed"):
        await a.start(a.workdir, "s-1", a.spec)
    sid, events = await start(a)  # the runtime's session_restarted: fresh, nothing put back
    assert sid != "s-1"
    await a.send("again")
    assert (await read(events, "turn_ended"))[-1].status == "completed"
    assert len(fakes.trials) == 2 and len(fakes.uploads) == 1 and "TASK" in fakes.prompts[1]


async def test_a_model_error_on_the_first_resumed_turn_keeps_the_session(fakes, tmp_path):
    a = adapter(tmp_path)
    (a.home / "sessions").mkdir(parents=True)
    (a.home / "sessions" / "s.jsonl").write_text('{"call": 0}\n')
    _, events = await start(a, "s-1")
    fakes.fail = lambda n: "server" if n == 1 else None
    await a.send("go on")
    assert (await read(events, "turn_ended"))[-1].status == "error"
    assert a.alive() and a.trial.agent.channel.restore_error is None
    await a.stop()
    await read(events, "exited")
    assert await a.start(a.workdir, "s-1", a.spec) == "s-1"  # no ResumeError
    await a.send("again")
    assert (await read(a.events(), "turn_ended"))[-1].status == "completed"
    assert len(fakes.trials) == 1 and "--continue" in fakes.pi[1]


@pytest.mark.parametrize("failure", ["rejected", "server"])
async def test_three_failed_turns_on_a_restored_session(fakes, tmp_path, failure):
    """Three 400s on the restored session: the next start begins a fresh one. Three 500s (an
    outage) say nothing about the history: the next start restores it again."""
    a = adapter(tmp_path)
    (a.home / "sessions").mkdir(parents=True)
    (a.home / "sessions" / "s.jsonl").write_text('{"call": 0}\n')
    _, events = await start(a, "s-1")
    fakes.fail = lambda n: failure  # every turn on the restored session fails
    for prompt in "abc":
        await a.send(prompt)
        await read(events, "turn_ended")
    assert [e.kind for e in await read(events, "exited")] == ["error", "exited"]
    if failure == "rejected":
        with pytest.raises(ResumeError, match="3 failed turns in a row on the restored sessions"):
            await a.start(a.workdir, "s-1", a.spec)
        return
    assert await a.start(a.workdir, "s-1", a.spec) == "s-1"
    assert len(fakes.trials) == 2 and a.trial.agent.channel.restore
    await a.close()


async def test_stop_pulls_unmounted_sessions_for_the_next_push(fakes, tmp_path):
    fakes.mounted = False
    a = adapter(tmp_path)
    _, events = await start(a)
    for prompt in ("a", "b"):
        await a.send(prompt)
        await read(events, "turn_ended")
    assert lines(a) == 1  # the second turn's session is not downloaded yet (SYNC)
    await a.stop()
    assert lines(a) == 2 and a.alive()


async def test_keep_sessions_copies_changed_files_only(fakes, tmp_path, monkeypatch):
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    kept = a.home / "sessions" / "s.jsonl"
    inode = kept.stat().st_ino
    a.trial.agent.keep_sessions()
    assert kept.stat().st_ino == inode  # unchanged: not copied again
    with (a.trial.logs_dir / "pi" / "sessions" / "s.jsonl").open("a") as out:
        out.write("{}\n")
    a.trial.agent.keep_sessions()
    assert kept.stat().st_ino != inode and lines(a) == 2
    # mounted: a link the agent planted (to the worker's /proc/self/environ, say) is not copied
    (tmp_path / "environ").write_text("SECRET=dummy\n")
    sessions = a.trial.logs_dir / "pi" / "sessions"
    (sessions / "leak.jsonl").symlink_to(tmp_path / "environ")
    a.trial.agent.keep_sessions()
    assert sorted(p.name for p in (a.home / "sessions").rglob("*")) == ["s.jsonl"]
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "x.jsonl").write_text("SECRET=dummy\n")
    monkeypatch.setattr(legion_agent, "SESSION_CAP", 1 << 20)  # nor a file over the cap,
    (sessions / "big.jsonl").write_bytes(b"{}\n" * (1 << 19))
    with (sessions / "sparse.jsonl").open("wb") as sparse:  # a sparse one under it (no disk),
        sparse.truncate(512 << 10)
    os.mkfifo(sessions / "fifo.jsonl")  # or a FIFO
    a.trial.agent.keep_sessions()
    assert sorted(p.name for p in (a.home / "sessions").rglob("*")) == ["s.jsonl"]
    assert (a.home / legion_agent.MISSING_SESSIONS).is_file()
    assert (a.home / legion_agent.MISSING_SESSIONS) in a.artifact_files()
    shutil.rmtree(sessions)  # and a link in place of the sessions dir itself
    sessions.symlink_to(tmp_path / "outside")
    a.trial.agent.keep_sessions()
    assert sorted(p.name for p in (a.home / "sessions").rglob("*")) == ["s.jsonl"]


async def test_each_trial_gets_its_own_network_removed_after_it(fakes, tmp_path, clock):
    a = adapter(tmp_path, trial_hours=1)
    _, events = await start(a)
    clock[0] += 3600  # t1 ends; the next prompt starts t2
    await asyncio.wait_for(asyncio.shield(a._run), 5)
    await a.send("a")
    await read(events, "turn_ended")
    await a.close()
    calls = [c[2:] for c in fakes.net if c[0] == "docker" and c[2] != "inspect"]
    t1, t2 = (f"legion-{a._network_id}-agent-0000-t{n}" for n in (1, 2))
    assert [(c[0], c[-1]) for c in calls] == [
        ("create", t1), ("rm", t1), ("create", t2), ("rm", t2)]
    (overlay,) = fakes.trials[1].config.environment.extra_docker_compose
    assert json.loads(overlay.read_text())["networks"]["default"] == {"external": True, "name": t2}
    # the agent's env names: the environment keeps their values out of every exec's argv
    assert fakes.trials[1].config.environment.kwargs["secret_names"] == [
        "HF_TOKEN", "LEGION_TOOLS_MANIFEST"]


@pytest.mark.parametrize("backend", ["hf-sandbox", "e2b"])
async def test_a_sandbox_trial_gets_no_network(fakes, tmp_path, backend):
    a = adapter(tmp_path, backend=backend)
    await start(a)
    await a.close()
    env = fakes.trials[0].config.environment
    assert fakes.net == [] and env.extra_docker_compose == []
    if backend == "e2b":  # Harbor's own E2B environment, living as long as the Trial
        assert env.import_path == "legion.harbor.envs:E2B"  # and its setup and verifier
        assert env.kwargs["sandbox_timeout_sec"] == math.ceil(
            fakes.trials[0].config.agent.override_timeout_sec) + 600 + VERIFY_WAIT
        assert env.kwargs["renew_interval_sec"] == 0


@pytest.mark.parametrize("backend", ["hf-sandbox", "e2b"])
async def test_a_sandbox_outlives_the_tasks_grading(fakes, tmp_path, backend):
    """A long verifier (here 2400 s, in the agent's environment): hf-sandbox's idle timeout
    outlasts it, and an e2b sandbox lives the Trial, its setup and the grading; E2B's 24 h cap
    is checked at compile time and the lifetime clamped to it."""
    task = {**TASK, "verify_wait": 2400.0, "agent_env_wait": 2400.0}
    ts = type_spec(backend, task, trial_hours=1)
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    await start(a)
    await a.close()
    kwargs = fakes.trials[0].config.environment.kwargs
    with pytest.raises(ValueError, match=f"{backend} caps a sandbox at 24 h.*lower limits.trial_h"):
        type_spec(backend, task)  # trial_hours 23
    if backend == "hf-sandbox":  # longer than the turn_timeout (30m)
        assert kwargs["job_timeout"] == 2400 + 60
    else:
        assert kwargs["sandbox_timeout_sec"] == 3600 + 1800 + 600 + 2400
        ts.harbor.task["agent_env_wait"] = 86400.0  # past the check (a spec from elsewhere)
        a = make_adapter(tmp_path / "work2" / "agent-0000", "agent-0000", ts)
        await start(a)
        await a.close()
        assert fakes.trials[1].config.environment.kwargs["sandbox_timeout_sec"] == 86400


async def test_a_sandbox_is_sized_from_the_agents_own_task_toml(fakes, tmp_path, monkeypatch):
    """The worker host downloaded the agent's task: its task.toml sizes the e2b sandbox, not
    the type's values (none here: a spec from before they were read). Its verifier is separate
    and long, and Harbor gives the verifier's sandbox the same lifetime: it covers that."""
    from legion.harbor import sources
    from legion.worker.harbor import HarborHost

    async def download(task, directory):  # the Hub
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "task.toml").write_text(
            '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 3000\n')
        task.local_path = directory
        return directory

    monkeypatch.setattr(sources, "download_task", download)
    host = HarborHost(tmp_path / "work" / "_harbor" / "_worker")
    ts = type_spec("e2b", trial_hours=0.05)
    ts.harbor.resources = {}  # no board: a sandbox cannot mount the local one
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts, host=host)
    await start(a)
    await a.close()
    config = fakes.trials[0].config
    agent_life = math.ceil(config.agent.override_timeout_sec) + 600 + 60  # setup, margin
    assert agent_life < 3000 + 600 + 60  # the separate verifier's wait is the longer
    assert config.environment.kwargs["sandbox_timeout_sec"] == 3000 + 600 + 60


async def test_close_now_cancels_unverified_and_keeps_the_sessions(fakes, tmp_path):
    fakes.mounted = False
    a = adapter(tmp_path)
    _, events = await start(a)
    for prompt in ("a", "b"):
        await a.send(prompt)
        await read(events, "turn_ended")
    assert lines(a) == 1
    await asyncio.wait_for(a.close(0), 5)
    trial = fakes.trials[0]
    assert not a.alive() and trial.cancelled and not trial.verified
    assert lines(a) == 2  # Harbor's download as it stopped the Trial


async def test_close_cancels_a_slow_verifier_after_its_timeout(fakes, tmp_path):
    a = adapter(tmp_path)
    await start(a)
    fakes.verify_gate = asyncio.Event()
    assert await asyncio.wait_for(a.close(timeout=0.1), 5) is None
    assert not a.alive() and not fakes.trials[0].verified and fakes.trials[0].cancelled


async def test_close_while_a_trial_starts_does_not_raise(fakes, tmp_path, monkeypatch):
    from ..worker_fakes import until

    monkeypatch.setattr(legion_agent, "PROBE", 0.05)
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.probe_ok = False
    await read(events, "exited")  # t1 failed its probe
    fakes.probe_ok, fakes.start_gate = True, asyncio.Event()
    await a.send("b")  # starts t2, which hangs before LegionPi is ready
    await until(lambda: len(fakes.trials) == 2)
    burst = asyncio.create_task(a.start(a.workdir, None, a.spec))  # waits for t2
    await asyncio.sleep(0)
    assert await asyncio.wait_for(a.close(), 5) is None
    assert not a.alive() and fakes.trials[1].cancelled
    with pytest.raises(RuntimeError, match="agent closed"):  # a failed start, not a cancel
        await burst


async def test_a_trial_closed_while_created_leaves_no_network(fakes, tmp_path):
    fakes.route_gate = asyncio.Event()
    a = adapter(tmp_path)
    starting = asyncio.create_task(a.start(a.workdir, None, a.spec))
    await asyncio.sleep(0.01)  # its network is being set up
    await a.close(0)  # finds no Trial yet
    fakes.route_gate.set()
    with pytest.raises(RuntimeError, match="agent closed"):
        await starting
    created = [c[-1] for c in fakes.net if c[1:3] == ("network", "create")]
    removed = [c[-1] for c in fakes.net if c[1:3] == ("network", "rm")]
    assert created and removed == created and a.trial is None  # created, never run


async def test_a_failed_kill_is_reported(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(legion_agent, "STOP_GRACE", 0.05)
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.hold, fakes.kill_fails = {1}, True
    await a.send("a")
    await read(events, "turn_started")
    await a.stop()
    evs = await read(events, "exited")
    assert [e.kind for e in evs] == ["error", "exited"] and "kill pi" in evs[0].error
    assert "pkill" not in KILL_PI
    fakes.release(1)


def test_read_turn_counts_compaction(tmp_path):
    path = tmp_path / "pi.txt"
    path.write_text("\n".join(json.dumps(e) for e in [
        {"type": "message_end",
         "message": {"role": "assistant", "usage": {"input": 10, "output": 1}}},
        {"type": "compaction_end", "result": {"usage": {"input": 100, "output": 20}}},
    ]))
    messages, usage = legion_agent.read_turn(path)
    assert len(messages) == 1 and (usage.input, usage.output) == (110, 21)
    # mounted: a pi.txt the agent replaced with a link (here, to a host file) is not read
    with path.open("a") as out:
        out.write("\n" + json.dumps({"type": "message_end", "message": {
            "role": "assistant", "errorMessage": "host file"}}))
    assert legion_agent.terminal_pi_error(path) == "host file"
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "pi.txt").symlink_to(path)
    assert legion_agent.read_turn(tmp_path / "logs" / "pi.txt")[0] == []
    assert legion_agent.terminal_pi_error(tmp_path / "logs" / "pi.txt") is None


DONE = {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 1}}


@pytest.mark.parametrize("parse, events, error, ended, transient, api", [
    # Codex: a failed turn (rate-limited: the loop backs off), a recovered reconnect, a refusal
    ("codex_turn", [{"type": "turn.failed", "error": {"message": "429 Too Many Requests"}}],
     "429 Too Many Requests", False, True, True),
    ("codex_turn", [{"type": "error", "message": "Reconnecting... 1/5"}, DONE], None, True, None,
     None),
    ("codex_turn", [{"type": "error", "message": "401 Unauthorized"}], "401 Unauthorized", False,
     False, True),
    # Claude Code: an API error, the turn limit (a normal end), a call cut before its result
    ("claude_turn", [{"type": "result", "is_error": True, "subtype": "success",
                      "result": "API Error: 429 rate_limit_error"}],
     "API Error: 429 rate_limit_error", False, True, True),
    ("claude_turn", [{"type": "result", "is_error": True, "subtype": "error_max_turns"}], None,
     True, None, None),
    ("claude_turn", [{"type": "result", "is_error": True, "subtype": "success",
                      "result": "Invalid API key"}], "Invalid API key", False, False, True),
    # a local failure, in `errors` (no `result`): a restored session it cannot read starts fresh
    ("claude_turn", [{"type": "result", "is_error": True, "subtype": "error_during_execution",
                      "errors": ["No conversation found to continue"]}],
     "No conversation found to continue", False, False, False),
    ("claude_turn", [], None, False, None, None),
    # a timeout or a dropped connection is the model's: a restored session keeps it
    ("codex_turn", [{"type": "error", "message": "Request timed out"}], "Request timed out",
     False, True, True),
    ("claude_turn", [{"type": "result", "is_error": True, "subtype": "success",
                      "result": "APIConnectionError: Connection error."}],
     "APIConnectionError: Connection error.", False, None, True),
])
def test_native_turn_outputs(tmp_path, parse, events, error, ended, transient, api):
    """(error, ended) as the turn server takes them: an error fails the turn (a transient one is
    retried with backoff); `ended` makes a non-zero exit no error. Only the model API's errors
    (`api`) keep a restored session that failed its first turn."""
    path = tmp_path / "out.txt"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    _, _, got, done = getattr(legion_agent, parse)(path)
    assert (got, done) == (error, ended)
    assert transient is None or transient_error(got) is transient
    assert api is None or (legion_agent.TurnServer.model_error(None, got) is not None) is api


@pytest.mark.parametrize("server, cli", [
    (LegionPi, ["node", "/usr/bin/pi", "--print", "--mode", "json"]),
    (legion_agent.LegionCodex, ["node", "/usr/bin/codex", "exec", "--json"]),
    (legion_agent.LegionClaudeCode, ["claude", "--verbose", "--print"]),
])
def test_the_kill_script_needs_no_procps_and_spares_itself(tmp_path, server, cli):
    """Each harness's kill script on a fake /proc, `kill` stubbed: nothing on this machine is
    signalled. It ends the call and its tool processes (12 -> 11 -> 20 -> 21), not the rest."""
    import subprocess

    proc = tmp_path / "proc"
    script = legion_agent.kill_command(server.PROCESS).replace("/proc", str(proc))
    for pid, ppid, argv in [("11", "12", cli),
                            ("12", "1", ["bash", "-c", f"set -o pipefail; {' '.join(cli)} 'hi'"]),
                            ("20", "11", ["bash", "-c", "make test"]), ("21", "20", ["make"]),
                            ("13", "1", ["sleep", "100"]), ("14", "1", ["bash", "-c", script])]:
        (proc / pid).mkdir(parents=True)
        (proc / pid / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (proc / pid / "stat").write_text(f"{pid} (a) b) S {ppid} {pid} 0\n")  # comm may hold ") "

    def run():
        return subprocess.run(["sh", "-c", f'kill() {{ echo "$@"; }}; {script}'],
                              capture_output=True, text=True)

    killed = run()
    assert killed.returncode == 0 and sorted(killed.stdout.split()) == ["11", "12", "20", "21"]
    for pid in ("11", "12"):
        (proc / pid / "cmdline").unlink()
    assert run().returncode == 1  # nothing to kill: reported


def runtime(tmp_path):
    from legion.worker.agents import AgentRuntime
    from legion.worker.events import Outbox

    a = adapter(tmp_path)
    spec = a.spec.model_copy(update={"idle_grace": "200ms"})
    return AgentRuntime("agent-0000", "agent", spec, swarm="sw", work_root=a.workdir.parent,
                        adapter=a, outbox=Outbox()), a



@pytest.mark.parametrize("cap", [2048, None])
async def test_a_final_prompt_after_the_harness_took_a_spent_wake_gets_its_own_turn(fakes, tmp_path,
                                                                                    cap):
    """agent_output_tokens spent, then a wake: the turn server takes it and reads its budget (0)
    before the worker sees that turn start. A final prompt that comes in between belongs to the
    next turn, with its own allowance (unset: no clamp) and prompt ID; the empty wake turn is
    no final round."""
    from legion.models import LoopFinal, LoopMeta, LoopSpec, LoopWhile

    from ..worker_fakes import until

    rt, a = runtime(tmp_path)
    rt.spec = rt.spec.model_copy(update={"loop": LoopSpec(
        prompt="go", while_=LoopWhile(agent_output_tokens=100),
        final=LoopFinal(prompt="finish", agent_output_tokens=cap))})
    budgets, read = [], rt.remaining_output_tokens
    final = LoopMeta(kind="final", type="agent", final_id="r:cap:agent-0000")

    def sampled():
        budgets.append(read())
        if len(budgets) == 2:  # the wake's turn is taken: the final prompt comes now
            asyncio.get_running_loop().create_task(rt.prompt("finish", prompt_id="f", loop=final))
        return budgets[-1]

    a.set_output_budget(sampled)
    await rt.setup(restore=False)
    await rt.prompt("one", prompt_id="p1")
    await until(lambda: rt.state.turns == 1)
    await rt.prompt("wake", prompt_id="w", loop=LoopMeta(kind="loop", type="agent", wake=True))
    await until(lambda: rt.state.turns == 3)
    ended = [e.data["data"] for e in rt.outbox._q if e.type == "turn_ended"]
    assert budgets == [100, 0, cap]
    assert [(e.get("prompt_id"), e.get("final")) for e in ended] == [
        ("p1", False), ("w", False), ("f", True)]
    assert len(fakes.pi) == 2 and fakes.prompts[1].endswith("finish")
    assert rt.state.final_output_tokens == 100

async def test_a_restart_prompt_names_no_worker_path(fakes, tmp_path):
    from ..worker_fakes import event_types, until

    rt, _ = runtime(tmp_path)
    await rt.setup(restore=False)
    rt.state.session_id = "gone"  # no session files: ResumeError, then a fresh session
    await rt.prompt("one")
    await until(lambda: rt.state.turns == 1)
    assert "session_restarted" in event_types(rt) and rt.state.session_id != "gone"
    assert "transcript is not available here" in fakes.prompts[0]
    # the Trial cannot read the worker's files
    assert str(rt.log.path) not in fakes.pi[0] + fakes.prompts[0]


async def test_no_trial_starts_after_the_exit_path_closed_the_agent(fakes, tmp_path):
    """stop and close(0) run together on exit: a burst still on its way to adapter.start (here
    in harness_env) must not start a Trial after close(0) found none."""
    from ..worker_fakes import event_types, until

    rt, _ = runtime(tmp_path)
    await rt.setup(restore=False)
    gate, harness_env = asyncio.Event(), rt.harness_env

    async def parked():
        await gate.wait()
        return await harness_env()

    rt.harness_env = parked
    await rt.prompt("go")
    await until(lambda: rt._burst is not None)
    stopping = asyncio.gather(rt.stop("terminated"), rt.close(0))
    await asyncio.sleep(0.01)
    gate.set()
    await asyncio.wait_for(stopping, 3)
    assert fakes.trials == [] and "error" in event_types(rt)


async def test_drain_cancels_a_slow_verifier(fakes, tmp_path, monkeypatch):
    """No task config to read (here: neither the Trial's nor the spec's): VERIFY_WAIT."""
    from legion import models

    from ..worker_fakes import until

    monkeypatch.setattr(models, "VERIFY_WAIT", 0.1)
    rt, a = runtime(tmp_path)
    await rt.setup(restore=False)
    await rt.prompt("one")
    await until(lambda: rt.state.turns == 1)
    fakes.verify_gate = asyncio.Event()  # never opens
    await asyncio.wait_for(rt.drain(), 3)
    trial = fakes.trials[0]
    assert not a.alive() and trial.cancelled and not trial.verified


@pytest.mark.parametrize("how", ["drain", "unassign"])
async def test_a_long_verifier_timeout_is_honoured(fakes, tmp_path, monkeypatch, how):
    """The task's `[verifier] timeout_sec`, read from the Trial's task.toml, bounds the wait
    on drain and unassign, not VERIFY_WAIT: a verifier slower than the fallback is graded,
    one slower than its own timeout is cancelled."""
    from harbor.models.task.task import Task

    from legion import models
    from legion.harbor import verify

    from ..worker_fakes import until

    monkeypatch.setattr(models, "VERIFY_WAIT", 0.1)
    monkeypatch.setattr(verify, "VERIFY_MARGIN", 0.0)
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "tests" / "test.sh").write_text("exit 0\n")
    (task / "instruction.md").write_text("Do it.\n")
    (task / "task.toml").write_text("[verifier]\ntimeout_sec = 1.5\n")
    fakes.task = Task(task)
    for verify_in, graded in ((0.3, True), (None, False)):
        fakes.verify_gate = asyncio.Event()
        rt, _ = runtime(tmp_path / f"{verify_in}")
        await rt.setup(restore=False)
        await rt.prompt("one")
        await until(lambda rt=rt: rt.state.turns == 1)
        assert rt.verify_wait() == 1.5
        if verify_in is not None:
            asyncio.get_running_loop().call_later(verify_in, fakes.verify_gate.set)
        await asyncio.wait_for(rt.drain() if how == "drain" else rt.unassign(), 5)
        trial = fakes.trials[-1]
        assert trial.verified is graded and trial.cancelled is not graded


def harbor_worker(tmp_path, *texts, sync=None):
    """A worker with agent-0000 (this file's fakes) assigned, then sent `texts`; its bursts
    stay open 2 s after a turn."""
    from legion.models import AssignCommand, PromptCommand

    from ..test_worker_main import FakeController, make_worker

    ctrl = FakeController()
    ctrl.batches = [
        [AssignCommand(agent="agent-0000", type="researcher", restore=False,
                       spec=type_spec().model_copy(update={"idle_grace": "2s"}))],
        [PromptCommand(agent="agent-0000", prompt_id=f"p{n}", text=t) for n, t in enumerate(texts)],
    ]
    worker, _ = make_worker(tmp_path, ctrl, sync=sync)
    worker.adapter_factory = lambda name, sp: make_adapter(worker.cfg.work_root / name, name, sp)
    return worker


@pytest.mark.parametrize("path", ["terminate", "preempt"])
async def test_an_exit_while_a_trial_starts_cancels_it(fakes, tmp_path, path):
    from ..worker_fakes import until

    fakes.start_gate = asyncio.Event()  # never opens: Pi is never ready
    worker = harbor_worker(tmp_path, "go")
    worker.cfg.drain_budget = 2.0
    run = asyncio.create_task(worker.run())
    await until(lambda: len(fakes.trials) == 1)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await asyncio.wait_for(getattr(worker, path)("test"), 3)
    assert fakes.trials[0].cancelled and loop.time() - t0 < 1  # not at the end of the budget
    await asyncio.wait_for(run, 3)


async def test_preempt_pushes_the_last_turns_unmounted_sessions(fakes, tmp_path):
    from ..worker_fakes import MemoryStore, RecordingSync, until

    fakes.mounted = False
    store = MemoryStore()
    worker = harbor_worker(tmp_path, "a", sync=RecordingSync(store))
    run = asyncio.create_task(worker.run())
    await until(lambda: "agent-0000" in worker.agents and worker.agents["agent-0000"].state.turns)
    rt = worker.agents["agent-0000"]
    await rt.prompt("b")
    await until(lambda: rt.state.turns == 2)
    await worker.preempt("test")
    await asyncio.wait_for(run, 3)
    (session,) = [k for k in store.files if k.endswith("s.jsonl")]
    assert len(store.files[session].splitlines()) == 2  # the turn after the last SYNC download


async def test_a_pi_turn_leaves_no_value_in_an_argv(fakes, monkeypatch, tmp_path):
    """The env the real LegionPi gives a `pi --print` turn (Harbor's Pi passes the inference key
    as OPENAI_API_KEY, not under the spec's name) through legion's docker environment with the
    adapter's secret_names: every name is passed bare, every value through the environment."""
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("go")
    await read(events, "turn_ended")
    await a.close()
    (pi_env,) = fakes.pi_env
    runs, env = compose(monkeypatch, tmp_path, "docker",
                        fakes.trials[0].config.environment.kwargs["secret_names"])
    await env.exec("pi --print go", env=pi_env, user="agent")
    ((argv, compose_env),) = runs
    assert pi_env and all(compose_env[k] == v for k, v in pi_env.items())
    assert not [x for x in argv for v in pi_env.values() if v in x], argv


@pytest.mark.parametrize("body,success,reward", [
    ('{"success": true, "evidence": {"won": true}}', True, 1),
    ('{"success": true}', True, 0),
    ('{"success": false}', False, 1),
    ('{"success": "true"}', False, 1),
    ('not-json', False, 1),
])
async def test_sidecar_success_survives_until_verification(fakes, tmp_path, body, success, reward):
    fakes.success_response, fakes.reward = body, reward
    ts = type_spec()
    ts.harbor.config["success_check"] = {"service": "puzzle", "command": "check"}
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    try:
        await a.start(a.workdir, None, ts)
        # Checks also run while no model turn is active.
        from ..worker_fakes import until

        await until(lambda: bool(fakes.success_calls))
        status = a.trial_status()
        assert bool(status["success"]) is success
        assert fakes.success_calls == [("check", "puzzle", 5)]
        await a.close(timeout=2)
        if success:
            assert a.trial_status()["success"]["verification"] == ("passed" if reward else "failed")
            assert fakes.trials[0].verified
            saved = a.home / "results" / a.trial.config.trial_name / "result.json"
            assert saved in a.artifact_files()
            assert "test-inference-secret" not in saved.read_text()
    finally:
        await a.close(0)


async def test_success_check_needs_a_backend_that_runs_sidecars(fakes, tmp_path):
    """Harbor's own docker_compose capability of the Trial's environment, not a backend list."""
    fakes.compose = False
    ts = type_spec()
    ts.harbor.config["success_check"] = {"service": "puzzle", "command": "check"}
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    with pytest.raises(RuntimeError, match="backend docker cannot run sidecar services"):
        await a.start(a.workdir, None, ts)
    assert not fakes.success_calls
    await a.close(0)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("late_check", [False, True])
async def test_success_at_trial_expiry_is_retained_until_release(
        fakes, tmp_path, clock, enabled, late_check):
    from ..worker_fakes import until

    ts = type_spec(trial_hours=1)
    ts.harbor.config.update(stop_on_success=enabled,
                           success_check={"service": "puzzle", "command": '{"success": true}'})
    a = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    if late_check:
        fakes.success_gate = asyncio.Event()
    try:
        _, events = await start(a)
        await until(lambda: bool(fakes.success_calls))
        winning_trial = a.trial_status()["id"]
        clock[0] += 3600
        await until(lambda: not a.alive())
        if late_check:
            fakes.success_gate.set()
        await until(lambda: a.trial_status()["success"] is not None
                    and a.trial_status()["success"]["verification"] == "passed")
        # A prompt between detection and the controller's heartbeat must not replace the win.
        await a.start(a.workdir, None, ts)
        await a.send("next turn")
        if enabled:
            assert a.trial_status()["id"] == winning_trial
            assert a.trial_status()["success"]["verification"] == "passed"
            assert len(fakes.trials) == 1
        else:
            await read(events, "turn_ended")
            assert len(fakes.trials) == 2
        await a.close(timeout=2)
        assert any(p.name == "result.json" for p in a.artifact_files())
    finally:
        await a.close(0)


async def test_a_sandbox_that_stops_answering_mid_turn_ends_its_trial(fakes, tmp_path, monkeypatch):
    """During a turn the heartbeat pings the sandbox (LegionPi probes it between turns): answered
    pings report `last_seen`; after LOST_AFTER without one the Trial ends and the turn with it."""
    from ..worker_fakes import until

    monkeypatch.setattr(harbor_adapter, "PING", 0.02)
    monkeypatch.setattr(harbor_adapter, "PING_TIMEOUT", 0.02)
    monkeypatch.setattr(harbor_adapter, "LOST_AFTER", 0.3)
    a = adapter(tmp_path)
    _, events = await start(a)
    fakes.hold = {1, 2}
    await a.send("a")
    await read(events, "turn_started")
    seen = a.trial_status()["last_seen"]
    await until(lambda: a.trial_status()["last_seen"] > seen)  # answered pings
    fakes.release(1)
    await read(events, "turn_ended")
    fakes.probe_hangs = True
    await a.send("b")
    evs = await read(events, "exited")
    assert [e.kind for e in evs] == ["turn_started", "error", "exited"]
    assert "sandbox not answering" in evs[1].error and fakes.trials[0].cancelled
    fakes.probe_hangs = False
    await a.stop()
    assert len(fakes.trials) == 1  # replaced at the next prompt, not before
    await a.close(0)


async def test_close_keeps_the_trial_as_harbor_wrote_it_without_secrets(fakes, tmp_path,
                                                                          monkeypatch):
    """The synced harness home gets the Trial's files that `harbor view` reads: Harbor's result
    and config, the ATIF trajectory, verifier/ and artifacts/ (a multi-step Trial's under steps/),
    with no form of any secret the worker holds in any of them: the inference key (as written,
    masked by Harbor), a secrets-file value whatever its name (JSON-escaped, twice), another
    agent's token on this worker. Nothing is read through a symlink."""
    monkeypatch.setitem(secrets_file._secrets, "BOARD_INVITE", "invité-code-0042")
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    host = HarborHost(tmp_path / "host")  # the worker's: another agent's token is held there
    host.remember({"peer-agent-token-123"})
    a.host = host
    trial = a.trial.config.trials_dir / a.trial.config.trial_name
    secret, masked = "test-inference-secret", "test****ret"
    invite = json.dumps(json.dumps({"code": "invité-code-0042"}))  # escaped twice, ASCII
    leak = json.dumps({"steps": [{"source": "agent", "message": f"env: HF_TOKEN={secret}"},
                                 {"source": "agent", "message": masked},
                                 {"source": "agent", "message": "peer-agent-token-123"}]})
    outside = tmp_path / "outside"
    (outside / "verifier").mkdir(parents=True)
    (outside / "verifier" / "host.txt").write_text("not the Trial's")
    config = json.loads(a.trial.config.model_dump_json())  # as Harbor writes it at start
    config["agent"]["env"]["MSGBOARD_TOKEN"] = "abcd****xyz"
    for name, text in [("agent/trajectory.json", leak),
                       ("verifier/test-stdout.txt", f"{secret}\n{invite}\nshe said invité-code-0042"),
                       ("artifacts/app/answer.txt", "42"), ("steps/check/artifacts/out.txt", "ok"),
                       ("config.json", json.dumps(config))]:
        (trial / name).parent.mkdir(parents=True, exist_ok=True)
        (trial / name).write_text(text)
    (trial / "artifacts" / "link").symlink_to(trial / "verifier" / "test-stdout.txt")
    (trial / "steps" / "evil").symlink_to(outside)  # a symlinked parent: never followed
    await a.close()
    kept = a.home / "results" / a.trial.config.trial_name
    files = {p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file()}
    assert files == {"result.json", "config.json", "success.json", "agent/trajectory.json",
                     "verifier/reward.txt", "verifier/test-stdout.txt",
                     "artifacts/app/answer.txt", "steps/check/artifacts/out.txt"}
    for f in files:
        text = (kept / f).read_text()
        for value in (secret, masked, "abcd****xyz", "invit", "peer-agent-token-123"):
            assert value not in text, (f, value)
    result = TrialResult.model_validate_json((kept / "result.json").read_text())
    assert result.verifier_result.rewards == {"reward": 1.0}
    kept_config = TrialConfig.model_validate_json((kept / "config.json").read_text())
    assert kept_config.agent.env["MSGBOARD_TOKEN"] == "[redacted]"
    assert json.loads((kept / "agent/trajectory.json").read_text())["steps"][0]["message"] == (
        "env: HF_TOKEN=[redacted]")


async def test_close_leaves_out_the_workspace_copy_but_the_selectors_files(fakes, tmp_path):
    """Harbor's copy of the task's /workspace (artifacts/workspace/, a step's too) never reaches
    the synced harness home, so the bucket never gets a build tree; the files the selector reads
    there (keep_artifacts: a root path also in each step, as the selector reads it, and a step's
    own) are kept, as are artifacts/app/, the trajectory and verifier/, also where a folder in
    them is named artifacts/workspace."""
    a = adapter(tmp_path)
    a.spec.harbor.keep_artifacts = ["artifacts/workspace/answer.txt",
                                    "steps/check/artifacts/workspace/proof.md"]
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    trial = a.trial.config.trials_dir / a.trial.config.trial_name
    nested = ["verifier/artifacts/workspace/grade.json", "artifacts/app/artifacts/workspace/a.txt",
              "steps/check/verifier/artifacts/workspace/grade.json"]
    for name in ("agent/trajectory.json", "artifacts/app/answer.txt", "artifacts/workspace.txt",
                 "artifacts/workspace/answer.txt", "artifacts/workspace/Cargo.toml",
                 "artifacts/workspace/target/debug/deps/librumdl.rlib",
                 "steps/check/artifacts/out.txt", "steps/check/artifacts/workspace/answer.txt",
                 "steps/check/artifacts/workspace/proof.md", "steps/other/artifacts/workspace/proof.md",
                 "steps/check/artifacts/workspace/node_modules/left-pad/index.js", *nested):
        (trial / name).parent.mkdir(parents=True, exist_ok=True)
        (trial / name).write_text("{}")
    await a.close()
    kept = a.home / "results" / a.trial.config.trial_name
    files = {p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file()}
    assert files == {"result.json", "config.json", "success.json", "agent/trajectory.json",
                     "verifier/reward.txt", "artifacts/app/answer.txt", "artifacts/workspace.txt",
                     "artifacts/workspace/answer.txt", "steps/check/artifacts/out.txt",
                     "steps/check/artifacts/workspace/answer.txt",
                     "steps/check/artifacts/workspace/proof.md", *nested}


async def test_a_config_that_is_not_an_object_falls_back_to_harbors_model(fakes, tmp_path):
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    (a.trial.config.trials_dir / a.trial.config.trial_name / "config.json").write_text("[]")
    await a.close()
    kept = a.home / "results" / a.trial.config.trial_name / "config.json"
    assert TrialConfig.model_validate_json(kept.read_text()).trial_name == a.trial.config.trial_name


async def test_a_cancelled_trial_is_not_kept(fakes, tmp_path):
    """close(0) (a preemption, an abandoned worker) cancels the Trial unverified: nothing is
    kept, and no time goes to it."""
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    await a.close(0)
    assert fakes.trials[0].cancelled and not (a.home / "results").exists()


async def judged(fakes, tmp_path, monkeypatch):
    """An adapter whose Trial's real verifier (test_verifier) fails with an error quoting a
    `task.secrets` value, which reaches the Trial's exception and result after the verifier's
    own scrub; after one turn. Results kept in tmp_path/results too."""
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LEGION_RESULTS_DIR", str(tmp_path / "results"))

    async def verify(trial_dir):
        v, _ = verifier(monkeypatch, tmp_path / "judged", secrets=SECRETS, script=bad_reward,
                        trial_dir=trial_dir)
        return await v.verify()

    fakes.verify = verify
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("a")
    await read(events, "turn_ended")
    return a


def assert_scrubbed(a, tmp_path, kept_home=True, trial=None):
    config = (trial or a.trial).config
    trial_dir = config.trials_dir / config.trial_name
    kept = tmp_path / "results" / "swarm" / a.agent / "trials" / config.trial_name
    assert "[redacted]" in (kept / "result.json").read_text()
    for folder in (trial_dir, kept, *([a.home / "results"] if kept_home else [])):
        files = [p for p in folder.rglob("*") if p.is_file()]
        assert files and not [p for p in files if "s3cret" in p.read_bytes().decode()]


async def test_every_rolled_over_trial_is_scrubbed_and_kept_whatever_its_id(
        fakes, tmp_path, clock, monkeypatch):
    """Five Trials in a row (trial_hours), each verified with an error quoting a `task.secrets`
    value: each one's files are scrubbed and kept in the results dir, even when every Trial has
    the same id() (a freed Trial's id is often a later one's)."""
    monkeypatch.setattr(harbor_adapter, "id", lambda obj: 0, raising=False)
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LEGION_RESULTS_DIR", str(tmp_path / "results"))

    async def verify(trial_dir):
        v, _ = verifier(monkeypatch, tmp_path / "judged" / trial_dir.name, secrets=SECRETS,
                        script=bad_reward, trial_dir=trial_dir)
        return await v.verify()

    fakes.verify = verify
    a = adapter(tmp_path, trial_hours=1)
    _, events = await start(a)
    for prompt in "abcd":
        clock[0] += 3600  # the Trial's time is up: it is verified, and the prompt starts the next
        await asyncio.wait_for(asyncio.shield(a._run), 30)
        await a.send(prompt)
        await read(events, "turn_ended")
    await a.close()
    assert [t.config.trial_name for t in fakes.trials] == [
        f"agent-0000-t{n}" for n in range(1, 6)]
    for trial in fakes.trials:
        assert_scrubbed(a, tmp_path, kept_home=False, trial=trial)


async def test_a_verifier_error_quoting_a_secret_is_kept_scrubbed(fakes, tmp_path, monkeypatch):
    """The adapter scrubs the Trial dir of its verifier's values (legion.harbor.verifier,
    through legion.redact) before keeping its results, and its kept copy too."""
    a = await judged(fakes, tmp_path, monkeypatch)
    result = await a.close()
    assert "s3cret-judge" in result.exception_info.exception_message  # Harbor's, in memory
    assert_scrubbed(a, tmp_path)


async def test_close_scrubs_a_trial_whose_end_was_not_handled_yet(fakes, tmp_path, monkeypatch):
    """run() done but its done callback (_ended) not run yet when close() goes on: close()
    starts the same scrub itself and waits for it before keeping or returning anything; the
    late _ended reuses it."""
    original = HarborAdapter._ended
    monkeypatch.setattr(HarborAdapter, "_ended", lambda self, trial, task: (
        asyncio.get_running_loop().call_later(0.3, original, self, trial, task)))
    a = await judged(fakes, tmp_path, monkeypatch)
    result = await a.close()
    assert result is not None and result.exception_info is not None
    assert_scrubbed(a, tmp_path)
    await asyncio.sleep(0.5)  # the late _ended: nothing scrubbed or kept twice, nothing fails
    assert len(a._finishing) == 1 and all(t.done() for t in a._finishing.values())
    assert_scrubbed(a, tmp_path)


async def test_a_cancelled_close_does_not_cut_the_scrub_short(fakes, tmp_path, monkeypatch):
    """close() cancelled while the ended Trial's files are scrubbed: the scrub (and the results
    dir copy after it) still finishes, and nothing is kept in the synced home."""
    from legion.harbor import verifier as verifier_module

    started, real = threading.Event(), verifier_module.scrub_trial

    def slow(trial_dir):
        started.set()
        time.sleep(0.3)
        return real(trial_dir)

    monkeypatch.setattr(verifier_module, "scrub_trial", slow)
    a = await judged(fakes, tmp_path, monkeypatch)
    closing = asyncio.create_task(a.close())
    await asyncio.to_thread(started.wait, 5)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    for _ in range(100):
        if all(t.done() for t in a._finishing.values()):
            break
        await asyncio.sleep(0.05)
    assert_scrubbed(a, tmp_path, kept_home=False)
    assert not (a.home / "results").exists()


async def test_unmounted_failed_turn_does_not_replay_previous_output(fakes, tmp_path):
    fakes.mounted = False
    a = adapter(tmp_path)
    _, events = await start(a)
    await a.send("first")
    await read(events, "turn_ended")
    fakes.fail = lambda n: "exit" if n == 2 else None
    await a.send("second")
    second = await read(events, "turn_ended")
    assert not any(e.kind in ("message", "usage") for e in second)
    await a.close()


@pytest.mark.parametrize("harness", ["pi", "claude-code"])
async def test_turn_cap_is_reported_as_max_turns(fakes, tmp_path, monkeypatch, harness):
    monkeypatch.setenv("ANTHROPIC_ROLE_KEY", "anthropic-secret")
    a = adapter(tmp_path) if harness == "pi" else make_adapter(
        tmp_path / "work" / "agent-0000", "agent-0000", native_spec(harness))
    a.spec.harbor.config["limits"]["agent_max_turns"] = 1
    fakes.fail = lambda n: "max_turns"
    _, events = await start(a)
    await a.send("first")
    ended = [e for e in await read(events, "turn_ended") if e.kind == "turn_ended"]
    assert ended[0].status == "completed" and ended[0].data["reason"] == "max_turns"
    await a.close()


async def test_pi_output_budget_extension_clamps_final_and_unset_budget(fakes, tmp_path):
    """Pi clamps both phases, completes budget aborts, and removes an unset cap."""
    from legion.harbor.harnesses.pi import OUTPUT_BUDGET_EXTENSION_PATH

    remaining: list[int | None] = [500, 2048, 0, None]
    fakes.fail = lambda n: {1: "output_budget", 2: "output_budget_2048"}.get(n)
    a = adapter(tmp_path)
    a.set_output_budget(lambda: remaining.pop(0))
    _, events = await start(a)
    # Turn 1: remaining=500 -> extension written, maxTokens clamped to 500, budget abort is clean.
    await a.send("round 1")
    ended = [e for e in await read(events, "turn_ended") if e.kind == "turn_ended"]
    assert ended[0].status == "completed" and ended[0].data["reason"] == "agent_output_tokens"
    models = json.loads((a.trial.agent.logs_dir / "models.json").read_text())
    model_cfg = next(iter(models["providers"].values()))["models"][0]
    assert model_cfg["maxTokens"] == 500
    assert any(OUTPUT_BUDGET_EXTENSION_PATH in cmd and "const budget = 500;" in cmd
               for cmd in fakes.execs)
    # Final round can install its own fresh allowance.
    await a.send("final")
    ended = [e for e in await read(events, "turn_ended") if e.kind == "turn_ended"]
    assert ended[0].status == "completed" and ended[0].data["reason"] == "agent_output_tokens"
    models = json.loads((a.trial.agent.logs_dir / "models.json").read_text())
    assert next(iter(models["providers"].values()))["models"][0]["maxTokens"] == 2048
    assert any(OUTPUT_BUDGET_EXTENSION_PATH in cmd and "const budget = 2048;" in cmd
               for cmd in fakes.execs)
    # An exhausted retry completes without running Pi.
    calls = len(fakes.pi)
    await a.send("retry")
    ended = [e for e in await read(events, "turn_ended") if e.kind == "turn_ended"]
    assert ended[0].status == "completed" and ended[0].data["reason"] == "agent_output_tokens"
    assert len(fakes.pi) == calls
    # An unset final budget removes the extension.
    await a.send("uncapped")
    await read(events, "turn_ended")
    models_final = json.loads((a.trial.agent.logs_dir / "models.json").read_text())
    model_cfg_final = next(iter(models_final["providers"].values()))["models"][0]
    assert model_cfg_final["maxTokens"] > 2048
    assert any("rm -f " in cmd and OUTPUT_BUDGET_EXTENSION_PATH in cmd for cmd in fakes.execs)
    await a.close()


PI_SESSION = [
    {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-12-01T09:00:00.000Z",
     "cwd": "/"},
    *[{"type": "message", "id": f"m{i}", "parentId": f"m{i - 1}" if i > 1 else None,
       "timestamp": f"2026-12-01T09:0{i}:00.000Z", "message": m} for i, m in enumerate([
           {"role": "user", "content": [{"type": "text", "text": "turn 1"}]},
           {"role": "assistant", "model": "m", "usage": {"input": 10, "output": 100},
            "content": [{"type": "text", "text": "one"}]},
           {"role": "user", "content": [{"type": "text", "text": "turn 2"}]},
           {"role": "assistant", "model": "m", "usage": {"input": 20, "output": 7},
            "content": [{"type": "text", "text": "two"}]}], 1)]]


def test_a_trials_own_turns_are_not_copied_context(tmp_path, monkeypatch):
    """Harbor's Pi resets its session baseline on every `--continue` turn: without the Trial's
    own baseline (TurnServer._trial_usage_start), every turn but the last would be marked as
    copied context in agent/trajectory.json, and its output tokens left out."""
    logs = tmp_path / "agent"
    sessions = logs / "pi" / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "s.jsonl").write_text("".join(json.dumps(e) + "\n" for e in PI_SESSION))
    # planted by the agent: a newer session linked to a host file, trajectory.json linked to one
    (tmp_path / "other.jsonl").write_text("".join(json.dumps(e) + "\n" for e in PI_SESSION[:2]))
    (sessions / "z.jsonl").symlink_to(tmp_path / "other.jsonl")
    (tmp_path / "host.json").write_text("{}")
    (logs / "trajectory.json").symlink_to(tmp_path / "host.json")
    pi = LegionPi(logs_dir=logs, model_name="m")
    pi._session_usage_start = {"s.jsonl": 3}  # Harbor's, after the second turn's resume
    pi._trial_usage_start = {}  # a fresh Trial: nothing before its first turn
    context = AgentContext()
    pi.populate_context_post_run(context)
    trajectory = json.loads((logs / "trajectory.json").read_text())
    assert not any(step.get("is_copied_context") for step in trajectory["steps"])
    assert trajectory["final_metrics"]["total_completion_tokens"] == 107
    assert (tmp_path / "host.json").read_text() == "{}" and context.model_usage
    assert pi.logs_dir == logs and sorted(p.name for p in tmp_path.iterdir()) == [
        "agent", "host.json", "other.jsonl"]  # the private copy is gone

    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(legion_agent, "open_agent_file", full)  # a full disk: no trajectory,
    context = AgentContext()
    pi.populate_context_post_run(context)  # and the Trial goes on
    assert context.model_usage == {} and pi.logs_dir == logs  # {}: Harbor reads none either


def test_agy_usage_keeps_thinking_tokens_as_reasoning(tmp_path):
    """agy's `thinking_tokens` is recorded as reasoning (reported, not priced); cache reads stay
    separate from input, as agy's `result` usage reports them (total = input + output). Under
    `--continue` each `result` restates the conversation's running total: a call counts the
    difference (never below 0), the whole total in a new conversation."""
    from legion.harbor.agent import _agy_usage, antigravity_turn
    u = _agy_usage({"input_tokens": 28168, "output_tokens": 1719, "thinking_tokens": 1148,
                    "cache_read_tokens": 75947, "total_tokens": 29887})
    assert (u.input, u.output, u.cache_read, u.reasoning) == (28168, 1719, 75947, 1148)
    assert _agy_usage({"input_tokens": 3}).reasoning == 0

    def call(conversation, n_in, n_out, cached, thinking):
        path = tmp_path / "antigravity-stream.jsonl"
        path.write_text(json.dumps({"event": "init", "conversation_id": conversation}) + "\n"
                        + json.dumps({"event": "result", "result": {"status": "SUCCESS", "usage": {
                            "input_tokens": n_in, "output_tokens": n_out,
                            "cache_read_tokens": cached, "thinking_tokens": thinking}}}) + "\n")
        u = antigravity_turn(path, last)[1]
        return u.input, u.output, u.cache_read, u.reasoning

    last = {}
    assert [call("c", 47368, 900, 1000, 300), call("c", 74323, 1500, 30000, 500),
            call("c", 88177, 2100, 52000, 800)] == [
        (47368, 900, 1000, 300), (26955, 600, 29000, 200), (13854, 600, 22000, 300)]
    assert call("d", 5000, 100, 0, 0) == (5000, 100, 0, 0)  # another conversation: its own
    assert call("c", 80000, 2000, 50000, 700) == (0, 0, 0, 0)  # an older copy: no recount
    assert call("c", 81000, 2050, 50000, 700) == (1000, 50, 0, 0)
