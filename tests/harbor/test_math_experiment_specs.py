"""Offline checks for the math experiment server configurations."""

from pathlib import Path

import pytest

from legion.controller.hf_jobs_servers import vllm_command
from legion.harbor.spec import Spec, compile_spec
from legion.models import parse_duration
from legion.worker.agents import VERIFY_WAIT

ROOT = Path(__file__).resolve().parents[2] / "experiments"
BENCHMARKS = {
    "imo-answerbench": "40d9d407c8b5e4b62c6b2047e21c807214f2a068",
    "imo-proofbench": "10d6c29485d5fb117daa9db2b24f1497ea5ae6fc",
    "smallmath": "57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc",
}


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("filename", ["spec.yaml", "hf-jobs-nothink.yaml", "hf-jobs-thinking.yaml"])
def test_math_spec(name, revision, filename):
    path = ROOT / name / filename
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"}
    if filename != "spec.yaml":
        env["BOARD_SPACE"] = "test-board"
    spec = Spec.load(path, env=env)
    assert spec.task.revision == revision
    assert spec.workers.turn_timeout == ("30m" if filename == "hf-jobs-thinking.yaml" else "6m")
    assert spec.limits.run_timeout_seconds == (5400 if filename == "hf-jobs-thinking.yaml" else 2400)
    assert spec.team_file == path.parent / "team.md"
    board = spec.resources["message_board"]
    assert board["wake"] == ["mention", "thread", "channel"]
    if filename == "spec.yaml":
        assert spec.environment.backend == "podman"
        assert board == {"channels": ["general"], "wake": ["mention", "thread", "channel"],
                         "rules": {"max_len": 2000, "min_post_gap": "5s", "max_posts": 40,
                                   "max_channels": 1}}
    else:
        assert board["space_id"] == "test-board" and board["private"] is False
        assert spec.environment.backend == "hf-sandbox"
    assert spec.tools == ["message_board.post", "message_board.read", "message_board.wait"]
    assert spec.loop.every == "24h" and spec.loop.notices is True
    assert spec.loop.on == ["message_board.channel", "message_board.mention", "message_board.thread"]
    assert spec.loop.wake.min_gap == "20s" and spec.loop.wake.max is None
    assert spec.loop.while_.until == "30m" and spec.loop.while_.max_rounds == 100
    expected_until_from = "first_turn" if filename == "spec.yaml" else "launch"
    expected_tokens = 65536 if filename == "hf-jobs-thinking.yaml" else 32768
    assert spec.loop.while_.until_from == expected_until_from and spec.loop.while_.quiet == "90s"
    assert spec.loop.while_.agent_output_tokens == expected_tokens
    artifact = "/app/proof.md" if name == "imo-proofbench" else "/app/answer.txt"
    assert artifact in spec.loop.final.prompt
    compiled = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert "LEGION_RESULTS_DIR" not in compiled.types["agent"].env
    assert compiled.types["agent"].loop.every == "24h"
    assert compiled.types["agent"].loop.on == spec.loop.on
    assert compiled.types["agent"].loop.while_.until_from == expected_until_from
    assert compiled.types["agent"].loop.while_.quiet == "90s"
    assert compiled.types["agent"].loop.while_.agent_output_tokens == expected_tokens
    assert compiled.types["agent"].loop.final.prompt == spec.loop.final.prompt
    if filename == "spec.yaml":
        assert spec.inference.urls == ["https://example.com/v1"]
        return
    command = vllm_command(spec.model, spec.inference.hf_jobs, spec.inference.max_working, 1)
    expected = ["vllm", "serve", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0", "--port", "8000",
                "--served-model-name", "Qwen/Qwen3.8-27B", "--enable-auto-tool-choice",
                "--tool-call-parser", "qwen3_coder"]
    if filename == "hf-jobs-thinking.yaml":
        expected += ["--reasoning-parser", "qwen3"]
        assert spec.inference.reasoning_effort == "xhigh"
        job_timeout = parse_duration(compiled.inference.hf_jobs.timeout).total_seconds()
        startup = parse_duration(spec.inference.hf_jobs.startup_timeout).total_seconds()
        loop_duration = parse_duration(spec.loop.while_.until).total_seconds()
        turn_timeout = parse_duration(spec.workers.turn_timeout).total_seconds()
        assert job_timeout == 135 * 60
        assert job_timeout >= startup + loop_duration + 2 * turn_timeout
    expected += ["--tensor-parallel-size", "1", "--max-num-seqs", "4",
                 "--max-model-len", "131072"]
    if filename == "hf-jobs-nothink.yaml":
        expected += ["--default-chat-template-kwargs", '{"enable_thinking": false}']
    assert command == expected


@pytest.mark.parametrize("name", BENCHMARKS)
def test_shared_server_for_different_tasks(name):
    path = ROOT / name / "spec.yaml"
    base = {"BOARD_SPACE": "test-board", "SERVER_URL": "https://example.com/v1",
            "REASONING_EFFORT": "xhigh"}
    first = Spec.load(path, env={**base, "TASK_ID": "task-one"})
    second = Spec.load(path, env={**base, "TASK_ID": "task-two"})
    assert first.task.selector != second.task.selector
    for spec in (first, second):
        swarm = compile_spec(spec, {"repo": "example", "selector": spec.task.selector,
                                    "revision": BENCHMARKS[name]})
        assert swarm.inference.urls == ["https://example.com/v1"]
        assert swarm.inference.reasoning_effort == "xhigh"


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("filename", ["solo.yaml", "hf-jobs-solo-nothink.yaml"])
def test_solo_math_spec(name, revision, filename):
    path = ROOT / name / filename
    spec = Spec.load(path, env={"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"})
    assert spec.task.revision == revision
    assert spec.agents.count == 1 and spec.workers.agents_per_worker == 1
    assert spec.workers.turn_timeout == "30m" and spec.limits.run_timeout_seconds == 2400
    assert spec.team_file is None and "message_board" not in spec.resources
    assert spec.loop is None
    assert spec.environment.backend == ("podman" if filename == "solo.yaml" else "hf-sandbox")
    compiled = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert "LEGION_RESULTS_DIR" not in compiled.types["agent"].env
    assert compiled.types["agent"].replicas == 1
    assert compiled.types["agent"].turn_timeout == "30m"
    assert compiled.types["agent"].loop is None
    if filename == "solo.yaml":
        assert spec.inference.urls == ["https://example.com/v1"]
        assert compiled.inference.hf_jobs is None
        assert spec.inference.reasoning_effort == "off"
    else:
        assert spec.inference.max_working == 1
        job_timeout = parse_duration(compiled.inference.hf_jobs.timeout).total_seconds()
        startup = parse_duration(spec.inference.hf_jobs.startup_timeout).total_seconds()
        turn_timeout = parse_duration(spec.workers.turn_timeout).total_seconds()
        assert job_timeout == 85 * 60
        assert job_timeout >= startup + turn_timeout + VERIFY_WAIT
        assert vllm_command(spec.model, spec.inference.hf_jobs, 1, 1) == [
            "vllm", "serve", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0", "--port", "8000",
            "--served-model-name", "Qwen/Qwen3.8-27B", "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder", "--tensor-parallel-size", "1",
            "--max-num-seqs", "1", "--max-model-len", "131072",
            "--default-chat-template-kwargs", '{"enable_thinking": false}',
        ]


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("override,expected", [(None, "6m"), ("30m", "30m")])
def test_shared_team_turn_timeout(name, revision, override, expected):
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1",
           "REASONING_EFFORT": "xhigh" if override else "off"}
    if override:
        env["TURN_TIMEOUT"] = override
    spec = Spec.load(ROOT / name / "spec.yaml", env=env)
    swarm = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert spec.workers.turn_timeout == expected
    assert swarm.types["agent"].turn_timeout == expected


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
def test_agent_output_tokens_override_and_scorer_revision_match(name, revision):
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1",
           "AGENT_OUTPUT_TOKENS": "131072"}
    spec = Spec.load(ROOT / name / "spec.yaml", env=env)
    assert spec.loop.while_.agent_output_tokens == 131072
    if name in ("smallmath", "imo-answerbench"):
        import importlib.util

        mod_spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / name / "score.py")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        assert mod.REVISION == revision
