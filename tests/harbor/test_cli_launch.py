"""A Harbor spec through legion's commands: `legion launch` and `legion update` compile it (the
task pinned once, the tool bundle's sha recorded), a resume keeps the run's pin and folder paths
(a moved folder, `--ref`), and a running type's Trial inputs are fixed; links inside the shipped
folders are refused, and `legion init` warns of them and writes the compiled secrets."""

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest
import yaml
from harbor.models.task.id import GitTaskId
from typer.testing import CliRunner

import legion.harbor
from legion import cli, rundir
from legion.harbor import env as env_world
from legion.harbor import sources
from legion.harbor.config import Config
from legion.harbor.spec import Spec
from legion.models import Inference, load_spec_yaml
from legion.ops import UNENFORCED, SpecError, check_spec, read_spec
from legion.tools.loader import check_args

EXPERIMENTS = Path(__file__).parents[2] / "experiments"
FIXTURES = Path(__file__).parents[1] / "fixtures"

from ..conftest import HB, wire
from . import fake_worker
from .test_worker_host import RESOURCE, TOOL

runner = CliRunner()
SPEC = """
name: crew
model: moonshotai/Kimi-K2.5
task:
  repo: harborframework/terminal-bench-2.1
  selector: regex-log
  revision: main
team_file: team.md
resources_dir: resources
resources: RESOURCES
tools_dir: tools
tools: [sample.*]
agents: {count: COUNT}
environment: {backend: docker}
workers: {agents_per_worker: 2}
limits: {run_timeout_seconds: 900}
"""


def experiment(root: Path, count=2, team="Work together.", resources="{fake: {mount: true}}"
               ) -> Path:
    for folder, name, text in [("resources", "fake", RESOURCE), ("tools", "sample", TOOL)]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / f"{name}.py").write_text(text)
    (root / "team.md").write_text(team)
    (root / "spec.yaml").write_text(SPEC.replace("COUNT", str(count)).replace("RESOURCES",
                                                                             resources))
    return root


@pytest.fixture
def pins(monkeypatch):
    """The Hub's answer per revision; a test moves `main` by changing it."""
    pins = {"main": "a" * 40}

    async def resolve(settings):
        task = GitTaskId(git_url="https://example.com/tasks.git",
                         git_commit_id=pins[settings.revision], path=settings.selector)
        return sources.ResolvedTask(task, "d" * 40, "terminal-bench-2.1@2.1.0")

    monkeypatch.setattr(sources, "resolve_task", resolve)
    monkeypatch.setattr(sources, "task_configs", fake_worker.task_configs)
    return pins


@pytest.mark.parametrize("syntax", ["plain", "quoted", "env"])
@pytest.mark.parametrize("mode", ["on", "off"])
def test_reasoning_mode_yaml_entry_points(tmp_path, pins, syntax, mode):
    text = {"plain": mode, "quoted": f'"{mode}"', "env": "${REASONING_EFFORT:-}"}[syntax]
    env = {"REASONING_EFFORT": mode} if syntax == "env" else {}
    env_files = []
    if env:
        env_file = tmp_path / "run.env"
        env_file.write_text(f"REASONING_EFFORT={mode}\n")
        env_files.append(env_file)
    block = (
        "inference:\n"
        "  urls: [http://model.invalid/v1]\n"
        "  api_format: vllm_chat_completions\n"
        "  max_tokens: 8192\n"
        "  preflight: false\n"
        f"  reasoning_effort: {text}\n"
    )
    harbor = tmp_path / "harbor.yaml"
    harbor.write_text("model: m\n"
                      "task: {repo: org/tasks, selector: regex-log}\n"
                      + block)
    swarm = tmp_path / "swarm.yaml"
    swarm.write_text("swarm: crew\ncompute: {kind: local}\n"
                     f"types:\n  agent: {json.dumps({**HB, 'model': 'm'})}\n"
                     + block)

    blocks = [Spec.load(harbor, env=env).inference]
    if syntax != "env":  # Config.load reads YAML directly and has no env-file input.
        blocks.append(Config.load(harbor).inference)
    for path in (harbor, swarm):
        resolved = read_spec(str(path), env_files).types["agent"].resolved_model
        blocks.append(resolved.inference)
    for inference in blocks:
        assert inference.reasoning_effort == mode
        assert inference.thinking_template_kwargs() == {"enable_thinking": mode == "on"}
        assert inference.preflight is False and inference.max_tokens == 8192


def test_launch_resume_and_update_on_a_harbor_spec(tmp_path, monkeypatch, app, store, tick,
                                                    pins):
    wire(monkeypatch, app)
    monkeypatch.setenv("LEGION_URL", "http://controller.invalid")  # no local controller started
    exp = experiment(tmp_path / "exp")
    git = ["git", "-C", str(exp), "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "exp"]):  # for --ref
        subprocess.run(git + args, check=True, capture_output=True)
    r = runner.invoke(cli.app, ["launch", str(exp), "--skip-preflight"])
    assert r.exit_code == 0, r.output
    tick()
    stored = store.get_swarm("crew")["spec"].types["agent"]
    assert stored.harness.value == "harbor" and len(store.list_agents("crew", "agent")) == 2
    h = stored.harbor
    assert h.task["task"]["git_commit_id"] == "a" * 40 and h.team == "Work together."
    assert len(h.tools_sha256) == 64 and h.config["tools_dir"] == str(exp / "tools")
    # the folders reach workers through the controller, as the swarm's tools version
    assert store.get_swarm("crew")["spec"].tools_version == h.folders
    assert store.get_tool_bundle("crew", h.folders) is not None

    pins["main"] = "b" * 40  # the branch moved: the run keeps its pin
    r = runner.invoke(cli.app, ["launch", str(exp), "--skip-preflight"])
    assert r.exit_code == 0 and "held: nothing" in r.output, r.output
    r = runner.invoke(cli.app, ["update", str(exp)])
    assert r.exit_code == 0 and r.output.strip() == "no changes", r.output
    moved = tmp_path / "moved"  # the run folder copied elsewhere, or --ref's copy: the same run
    shutil.copytree(exp, moved)
    r = runner.invoke(cli.app, ["launch", str(moved), "--skip-preflight"])
    assert r.exit_code == 0 and "held: nothing" in r.output, r.output
    for args in ([str(moved)], [str(exp), "--ref", "HEAD"]):
        r = runner.invoke(cli.app, ["update", *args])
        assert r.exit_code == 0 and r.output.strip() == "no changes", r.output
    assert store.get_swarm("crew")["spec"].types["agent"].harbor.config == h.config

    (exp / "tools" / "sample.py").write_text(TOOL + "# v2\n")
    r = runner.invoke(cli.app, ["update", str(exp)])
    assert r.exit_code == 1 and "harbor (tools_sha256, folders): a running" in r.output, r.output
    (exp / "tools" / "sample.py").write_text(TOOL)
    experiment(exp, team="Work alone.")
    r = runner.invoke(cli.app, ["update", str(exp)])
    assert r.exit_code == 1 and "types.agent.harbor (team): a running Harbor type" in r.output
    experiment(exp, count=3)  # the roster may grow
    r = runner.invoke(cli.app, ["update", str(exp), "--replicas", "spec"])
    assert r.exit_code == 0 and "types.agent.replicas: 2 -> 3" in r.output, r.output
    assert store.get_swarm("crew")["spec"].types["agent"].harbor.task == h.task


def experiment_spec(monkeypatch, pins, name, rev, env=None, overrides=None):
    """An experiments/ folder's spec (or an absolute folder's, or a spec file in one) as `legion
    launch` reads it, the task pin faked."""
    pins[rev] = "a" * 40
    for key in ("BUCKET_ID",):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    path = EXPERIMENTS / name
    path = path / "spec.yaml" if path.is_dir() else path
    swarm = read_spec(str(path), overrides=overrides)
    # no refusals, no warnings but board rules a sandbox run cannot enforce (pybot's)
    assert set(check_spec(swarm, str(path))[1]) <= {UNENFORCED}
    assert all(ts.harbor.task["task"]["git_commit_id"] == "a" * 40 for ts in swarm.types.values())
    return swarm


def test_a_slurm_podman_spec_with_board_rules_compiles(monkeypatch, pins):
    swarm = experiment_spec(monkeypatch, pins, FIXTURES / "slurm_podman",
                            "3e235dff6880252a587fa479c09bcb1e16edf2eb")
    assert (swarm.swarm, swarm.compute.kind, list(swarm.types)) == (
        "slurm-podman", "slurm", ["agent"])
    h = swarm.types["agent"].harbor
    assert h.config["environment"]["backend"] == "podman"
    assert h.resources["message_board"]["rules"]["max_len"] == 1200
    assert "transport" not in h.resources["message_board"]  # managed: the rule proxy's socket
    assert h.config["limits"]["trial_hours"] == 0.15


def test_the_pybot_spec_compiles(monkeypatch, pins):
    """An env world behind the gateway: the world job's launcher reads its block and roster."""
    env = {"BUCKET_ID": "ns/runs", "BOARD_URL": "https://board.example", "PYBOT_REPO": "ns/bot"}
    swarm = experiment_spec(monkeypatch, pins, "pybot/team.yaml",
                            "429f866a6f310358120ca838a7f2066003cdb27e", env)
    assert all("PYBOT_ENV_SECRET" in ts.secrets for ts in swarm.types.values())
    assert all("world.*" in ts.harbor.config["tools"] for ts in swarm.types.values())
    config, names = env_world.load(EXPERIMENTS / "pybot" / "team.yaml", {})
    assert config.upstream == "http://${HF_NETWORK_GROUP_PREFIX}pybot:7860"
    uploads = {t["name"]: t["x-legion-workspace"]["arg"] for t in config.manifest()["tools"]
               if "x-legion-workspace" in t}
    assert uploads == {"open_pr": "path", "run_bot": "ref_or_path"}
    assert names[0] == "agent-001" and len(names) == 10
    # a world.call waits up to its route's x-legion-timeout_s: the command limit leaves room
    longest = max(t.get("x-legion-timeout_s", 0) for t in config.manifest()["tools"])
    assert longest == 390
    assert all(ts.harbor.config["limits"]["command_timeout_seconds"] > longest
               for ts in swarm.types.values())


def test_the_antbench_spec_compiles(tmp_path, monkeypatch, pins):
    """The launcher compiles it with each of README.md's levels; the world job's env launcher
    reads its block and roster, and README.md's binary advertise route."""
    folder = EXPERIMENTS / "antbench"
    spec_file, readme = folder / "team.yaml", (folder / "README.md").read_text()
    rev = load_spec_yaml(spec_file.read_text())["task"]["revision"]
    swarm = experiment_spec(monkeypatch, pins, "antbench/team.yaml", rev, {"BUCKET_ID": "ns/runs"})
    cells = [[c.strip(" `") for c in line.strip("|").split("|")] for line in readme.splitlines()
             if re.match(r"\| [123] \|", line) or "(the spec's)" in line]
    budgets, levels = cells[3][1:], cells[:3]  # the level table, then the spec model's budgets
    for (_, task, _, goal, until, timeout, hours), budget in zip(levels, budgets, strict=True):
        env = {"BUCKET_ID": "ns/runs", "ANTBENCH_TASK": task.replace("<seed>", "881"),
               "ANTBENCH_GOAL": goal, "LOOP_UNTIL": until, "RUN_TIMEOUT": timeout,
               "TRIAL_HOURS": hours, "BUDGET_USD": budget}
        s = experiment_spec(monkeypatch, pins, "antbench/team.yaml", rev, env)
        h = s.types["agent"].harbor
        assert h.task["task"]["path"] == env["ANTBENCH_TASK"]
        assert h.resources["world"]["env"]["description"] == (
            f"You control one ant of a team that must {goal} together.")
        assert (s.types["agent"].loop.while_.until, h.config["limits"]["trial_hours"],
                s.limits.budget_usd) == (until, float(hours), float(budget))
        # the compile checked it outlasts the loop; the launcher sizes the jobs from it
        assert Spec.load(spec_file, env=env).limits.run_timeout_seconds == float(timeout)
    ts = swarm.types["agent"]
    assert "ANTBENCH_ENV_SECRET" in ts.secrets
    config, _ = env_world.load(spec_file, {})
    # the worker expands the prefix: HF Jobs sets it only inside the network group
    assert config.upstream == "http://${HF_NETWORK_GROUP_PREFIX}antbench:8000"
    # comms none: AntBench's three tools (text or binary add advertise, README.md)
    assert list(config.tools) == ["observe", "ready", "action"]
    action = config.tools["action"].parameters
    move = {"run_id": "r", "action_seq": 1, "direction": [1, 0], "mode": "lift"}
    assert check_args(action, move) is None
    assert "must be one of" in check_args(action, {**move, "direction": [2, 0]})
    # binary comms as README.md says: its snippets, named by their first comment line
    snippets = dict(part.split("\n", 1) for fence in re.findall(r"```yaml\n(.*?)```", readme,
                                                                re.DOTALL)
                    for part in re.split(r"^# ", fence, flags=re.MULTILINE)[1:])
    route = load_spec_yaml(snippets["text or binary: under resources.world.env.tools"])
    route["advertise"]["parameters"]["properties"].update(
        load_spec_yaml(snippets["binary: advertise's advertisement"]))
    data = load_spec_yaml(spec_file.read_text())
    data["resources"]["world"]["env"]["tools"].update(route)
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    experiment_spec(monkeypatch, pins, tmp_path / "spec.yaml", rev, {"BUCKET_ID": "ns/runs"})
    advertise = env_world.load(tmp_path / "spec.yaml", {})[0].tools["advertise"]
    assert (advertise.method, advertise.path) == ("POST", "/v1/advertise")
    signal = {"run_id": "r", "signal_seq": 1, "advertisement": 0}
    assert check_args(advertise.parameters, signal) is None
    assert check_args(advertise.parameters, {**signal, "advertisement": 1}) is None
    assert "must be one of" in check_args(advertise.parameters, {**signal, "advertisement": 2})


def test_links_in_the_shipped_folders_and_init(tmp_path, pins):
    """A linked tools folder ships; a link inside it is refused at launch and by `legion init`
    (which would copy what it points to). Init's run.env names the board's default token,
    known once the spec is compiled."""
    exp = experiment(tmp_path / "exp",
                     resources="{fake: {mount: true}, message_board: {url: https://board.example}}")
    board = Path(legion.harbor.__file__).with_name("builtin") / "resources" / "message_board.py"
    shutil.copy(board, exp / "resources" / "message_board.py")
    shutil.move(exp / "tools", tmp_path / "shared")
    (exp / "tools").symlink_to(tmp_path / "shared")
    assert read_spec(str(exp / "spec.yaml")).types["agent"].harbor.folders
    (tmp_path / "token").write_text("s3cret")
    (tmp_path / "shared" / "creds").symlink_to(tmp_path / "token")
    with pytest.raises(SpecError, match="symlinks are not allowed"):
        read_spec(str(exp / "spec.yaml"))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    with pytest.raises(ValueError, match=f"tools/creds -> {tmp_path / 'token'}; copy"):
        rundir.init(tmp_path / "run", exp, env=env)
    (tmp_path / "shared" / "creds").unlink()
    rep = rundir.init(tmp_path / "run", exp, env=env)
    assert not [c for c in rep.checks if c.name == "links" or c.ok is False], rep.checks
    assert "\n#MSGBOARD_OPERATOR_TOKEN=\n" in (tmp_path / "run" / "run.env").read_text()


def test_the_mini_swarm_spec_compiles(monkeypatch, pins):
    monkeypatch.delenv("BOARD_SPACE", raising=False)
    with pytest.raises(SpecError, match="BOARD_SPACE"):
        read_spec(str(EXPERIMENTS / "mini-swarm" / "team.yaml"))
    swarm = experiment_spec(monkeypatch, pins, "mini-swarm/team.yaml",
                            "d0e1fee0f1036a80d5400d67f7fad9143668ba94",
                            {"BOARD_SPACE": "mini-swarm-test"})
    assert (swarm.swarm, swarm.compute.kind, list(swarm.types)) == ("mini-swarm-1", "local", ["agent"])
    assert swarm.namespace == ""
    ts = swarm.types["agent"]
    assert (ts.replicas, ts.agents_per_worker) == (3, 3)  # one worker: it deploys the board
    assert ts.harbor.resources == {"message_board": {
        "space_id": "mini-swarm-test", "private": False}}
    assert ts.resolved_model.headers == {}
    assert swarm.naming == "consecutive-id" and ts.harbor.names() == ["agent-001", "agent-002", "agent-003"]
    assert ts.harbor.config["tools"] == ["message_board.*"]
    assert ts.harbor.config["environment"] == {"backend": "hf-sandbox", "flavor": "cpu-basic"}
    assert ts.secrets == ["HF_TOKEN"]  # the worker deploys the Space and starts the sandboxes
    # hf-jobs.yaml: the same run (task pin, roster, loop, limits) with the same model on a vLLM
    # job legion starts
    hf = experiment_spec(monkeypatch, pins, "mini-swarm/hf-jobs.yaml",
                         "d0e1fee0f1036a80d5400d67f7fad9143668ba94")
    other = hf.types["agent"]
    assert (hf.swarm, other.model, other.harbor, other.loop, other.secrets) == (
        "mini-swarm-hf-jobs-1", ts.model, ts.harbor, ts.loop, ts.secrets)
    hj = hf.inference.hf_jobs
    assert (hj.flavor, hj.vllm_args, hf.inference.api_key_env) == (
        "h200", ["max_model_len=131072"], "HF_INFERENCE_TOKEN")
    # startup_timeout 30m + run_timeout_seconds 600 + the task's verify wait (Harbor's default
    # here, 660 s) + 5 min, more than the 15 min minimum
    assert hj.timeout == "3360s"
    # mixed.yaml: one agent per harness, the same names, task and loop; Codex on e2b here
    mixed = experiment_spec(monkeypatch, pins, "mini-swarm/mixed.yaml",
                            "d0e1fee0f1036a80d5400d67f7fad9143668ba94",
                            {"BOARD_URL": "https://board.example"},
                            overrides={"agents": {"roles": {"codex": {"environment": {"backend": "e2b"}}}}})
    assert {n: (t.harbor.config.get("harness"), t.harbor.config["environment"]["backend"],
                t.resolved_model.inference.key_env, t.secrets) for n, t in mixed.types.items()} == {
        "pi": (None, "hf-sandbox", "HF_INFERENCE_TOKEN", ["MSGBOARD_OPERATOR_TOKEN", "HF_TOKEN"]),
        "codex": ("codex", "e2b", "OPENAI_API_KEY", ["MSGBOARD_OPERATOR_TOKEN", "E2B_API_KEY"]),
        "claude": ("claude-code", "hf-sandbox", "ANTHROPIC_API_KEY",
                   ["MSGBOARD_OPERATOR_TOKEN", "HF_TOKEN"])}
    assert mixed.types["pi"].harbor.roster == {
        "agent-001": "pi", "agent-002": "codex", "agent-003": "claude"}
    assert mixed.types["pi"].loop == ts.loop


def test_launch_reads_the_tasks_verifier_timeout(monkeypatch, pins):
    """`legion launch` records how long the pinned task's grading may take (from its
    task.toml), and the drain window and stop grace follow it; a task.toml it cannot read
    refuses the spec."""
    from harbor.models.task.config import TaskConfig

    toml = '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 900\n'

    async def judge(task_ids):
        return [TaskConfig.model_validate_toml(toml) for _ in task_ids]

    monkeypatch.setattr(sources, "task_configs", judge)
    rev = "d0e1fee0f1036a80d5400d67f7fad9143668ba94"
    swarm = experiment_spec(monkeypatch, pins, "mini-swarm/team.yaml", rev, {"BOARD_SPACE": "x"})
    ts = swarm.types["agent"]
    # 900 s, the separate container's start (600 s), 60 s margin; in the agent's sandbox: 60 s
    assert (ts.harbor.verify_wait, ts.harbor.agent_env_wait) == (1560, 60)
    assert (ts.drain_seconds, swarm.stop_grace) == (1560 + 300, 1560 + 30)

    async def unreadable(task_ids):
        raise FileNotFoundError("No task.toml at tasks/mini-swarm")

    monkeypatch.setattr(sources, "task_configs", unreadable)
    with pytest.raises(SpecError, match="cannot read the pinned task's task.toml.*No task.toml"):
        read_spec(str(EXPERIMENTS / "mini-swarm" / "team.yaml"))


def test_the_escape_room_spec_compiles(monkeypatch, pins):
    for name in ("N", "SERVER_URL", "INFERENCE_API_KEY_ENV"):
        monkeypatch.delenv(name, raising=False)
    swarm = experiment_spec(monkeypatch, pins, "escape-room/team.yaml",
                            "144b647af561e28d681552cb04bc7b4a8dbeb1ce")
    assert (swarm.swarm, swarm.compute.kind, list(swarm.types)) == ("agentescape-team-4", "local", ["agent"])
    ts = swarm.types["agent"]
    assert (ts.replicas, ts.agents_per_worker) == (4, 4)
    assert ts.loop.while_.max_rounds == 6
    assert swarm.naming == "consecutive-id" and ts.harbor.config["environment"]["backend"] == "podman"
    assert ts.harbor.team.startswith("Your teammates are solving this same escape room")
    assert ts.harbor.config["tools"] == ["message_board.*"] and ts.secrets == []


def test_serve_takes_the_run_dirs_environment(tmp_path, monkeypatch, pins):
    """`legion --run RUN serve SPEC` fills the spec from the run's run.env and starts the servers
    with its environment (the Hub faked)."""
    from legion.controller.hf_jobs_servers import HFJobsServers

    from ..fake_hub_jobs import FakeHubJobs

    pins["d0e1fee0f1036a80d5400d67f7fad9143668ba94"] = "a" * 40
    monkeypatch.setenv("BOARD_SPACE", "from-process-env")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.env").write_text("HF_TOKEN=run-env-token\n"
                                "BOARD_SPACE=from-run-env\n")
    tokens = []

    def starter(env):
        tokens.append(env.get("HF_TOKEN"))
        return HFJobsServers(FakeHubJobs(), env.get("HF_TOKEN"))

    monkeypatch.setattr("legion.controller.hf_jobs_servers.hf_jobs_servers", starter)
    r = runner.invoke(cli.app, ["--run", str(run), "serve",
                                str(EXPERIMENTS / "mini-swarm" / "hf-jobs.yaml"), "--stop"])
    assert r.exit_code == 0, r.output
    assert "no running servers of mini-swarm-hf-jobs-1" in r.output and tokens == ["run-env-token"]

    url = "https://fake--8000.hf.jobs/v1"
    def wait_servers(spec, rows, poll, say):
        assert spec.types["agent"].harbor.resources["message_board"]["space_id"] == "from-run-env"
        return [{**row, "url": url} for row in rows]

    monkeypatch.setattr(cli.ops, "wait_servers", wait_servers)
    profile = tmp_path / "profile file.yaml"
    profile.write_text("namespace: profile-org\n")
    first_env = tmp_path / "first env.env"
    first_env.write_text("EXTRA=one\n")
    second_env = tmp_path / "second env.env"
    second_env.write_text("OTHER=two\n")
    r = runner.invoke(cli.app, ["--run", str(run), "serve",
                                str(EXPERIMENTS / "mini-swarm" / "hf-jobs.yaml"), "--name", "server-1",
                                "--profile", str(profile), "--env", str(first_env), "--env", str(second_env),
                                "--namespace", "cli-org"])
    assert r.exit_code == 0, r.output
    stop_cmd = r.output.split("Stop them: ", 1)[1].split(", or ", 1)[0]
    args = shlex.split(stop_cmd)
    assert args[args.index("--run") + 1] == str(run)
    assert args[args.index("--profile") + 1] == str(profile)
    assert [args[i + 1] for i, item in enumerate(args) if item == "--env"] == [str(first_env), str(second_env)]
    assert args[args.index("--namespace") + 1] == "cli-org"
    assert args[args.index("--name") + 1] == "server-1"
    snippet = r.output.split("in its spec:\n", 1)[1].split("Stop them:", 1)[0]
    block = load_spec_yaml(dedent(snippet))["inference"]
    inference = Inference(**block, reasoning_effort="off")
    assert inference.urls == [url] and inference.key_env == "HF_INFERENCE_TOKEN"
    assert inference.api_format == "vllm_chat_completions"
    assert inference.thinking_template_kwargs() == {"enable_thinking": False}


def test_init_rejected_worker_secret_does_not_persist(tmp_path, pins):
    source = experiment(tmp_path / 'source')
    run = tmp_path / 'run'
    result = runner.invoke(cli.app, ['init', str(run), '--from', str(source),
                                    '--workers.env.API_KEY', 'my-leaked-secret-value'])
    assert result.exit_code != 0
    assert 'API_KEY' in result.output
    spec = run / 'experiment/spec.yaml'
    assert spec.read_text() == (source / 'spec.yaml').read_text()
    assert 'my-leaked-secret-value' not in spec.read_text()
    # A rejected change to an existing run must also leave its spec untouched.
    result = runner.invoke(cli.app, ['init', str(run), '--workers.env.API_KEY', 'another-secret-value'])
    assert result.exit_code != 0
    assert spec.read_text() == (source / 'spec.yaml').read_text()


def test_serve_stop_command_preserves_swarm_override(tmp_path, monkeypatch):
    from legion.controller.hf_jobs_servers import HFJobsServers

    from ..conftest import make_spec
    from ..fake_hub_jobs import FakeHubJobs

    data = make_spec().model_dump(mode='json', by_alias=True)
    data['inference'] = {'hf_jobs': {'flavor': 'cpu-basic', 'tool_call_parser': 'qwen3_coder'}}
    path = tmp_path / 'swarm spec.yaml'
    path.write_text(json.dumps(data))
    monkeypatch.setattr('legion.controller.hf_jobs_servers.hf_jobs_servers',
                        lambda env: HFJobsServers(FakeHubJobs(), env.get('HF_TOKEN')))
    monkeypatch.setattr(cli.ops, 'wait_servers', lambda spec, rows, poll, say: [
        {**row, 'url': 'https://example.invalid/v1'} for row in rows])
    result = runner.invoke(cli.app, ['serve', str(path), '--swarm', 'custom-swarm'])
    assert result.exit_code == 0, result.output
    stop_cmd = result.output.split('Stop them: ', 1)[1].split(', or ', 1)[0]
    args = shlex.split(stop_cmd)
    assert args[args.index('--swarm') + 1] == 'custom-swarm'
    assert args[2] == str(path)


def test_missing_variable_does_not_persist_rejected_worker_secret(tmp_path, pins, monkeypatch):
    source = experiment(tmp_path / 'source')
    spec = source / 'spec.yaml'
    spec.write_text(spec.read_text().replace('model: moonshotai/Kimi-K2.5', 'model: ${MISSING_MODEL}'))
    monkeypatch.delenv('MISSING_MODEL', raising=False)
    run = tmp_path / 'run'
    result = runner.invoke(cli.app, ['init', str(run), '--from', str(source),
                                    '--workers.env.API_KEY', 'my-leaked-secret-value'])
    assert result.exit_code != 0 and 'unset variables without a default' in result.output
    saved = (run / 'experiment/spec.yaml').read_text()
    assert saved == spec.read_text() and 'my-leaked-secret-value' not in saved
