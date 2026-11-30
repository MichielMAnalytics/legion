"""`legion export`: runs as a Harbor jobs folder that Harbor 0.27.0's viewer loads, with no secret
in any form, nothing read through a symlink, and unfinished attempts shown as such."""

import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from harbor.models.job.result import JobResult
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import AgentInfo, ExceptionInfo, ModelInfo, TrialResult
from harbor.models.verifier.result import VerifierResult
from harbor.viewer.server import create_app
from typer.testing import CliRunner

from legion import cli, export, latency, redact
from legion.git_bundle import copy_checked_bundle, git
from legion.harbor.spec import Spec
from legion.redact import write_scrubbed

RUN = "sweep-abc-cell-r0"
HUB_TOKEN = "hf_" + "a" * 34  # a token shape no file names as a secret
PAT = "github_pat_" + "A" * 22 + "_" + "b" * 59  # another, inside escaped JSON
KNOWN = "known-secret-value-1234"  # a --secrets value, under a name that does not look secret
INVITE = "invite-code-AbC123xyz"  # a run.env value under BOARD_INVITE


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def pi_session(leak: str) -> str:
    lines = [
        {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-11-30T01:00:00.000Z",
         "cwd": "/"},
        {"type": "message", "id": "m1", "parentId": None, "timestamp": "2026-11-30T01:00:01.000Z",
         "message": {"role": "user", "content": [{"type": "text", "text": (  # a notice: kept
             f"Solve 1+1.\nNew for you since your last round: {leak}")}]}},  # in latency.jsonl
        {"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-11-30T01:00:02.000Z",
         "message": {"role": "assistant", "model": "m", "usage": {"input": 10, "output": 5},
                     "content": [{"type": "thinking", "thinking": "easy"},
                                 {"type": "toolCall", "id": "c1", "name": "bash",
                                  "arguments": {"command": "env"}}]}},
        {"type": "message", "id": "m3", "parentId": "m2", "timestamp": "2026-11-30T01:00:03.000Z",
         "message": {"role": "toolResult", "toolCallId": "c1", "toolName": "bash",
                     "content": [{"type": "text", "text": f"HF_TOKEN={leak}"}]}},
    ]
    return "".join(json.dumps(line) + "\n" for line in lines)


def trial_result(folder: Path, name: str, reward: float | None = 1.0, error: str | None = None):
    config = TrialConfig.model_validate({  # as a worker runs it: legion's class, not a name
        "task": {"path": "/tmp/tasks/one"}, "trial_name": name,
        "agent": {"import_path": "legion.harbor.agent:LegionPi", "model_name": "Qwen/Qwen3.5-9B"}})
    result = TrialResult(
        task_name="math/one", trial_name=name, config=config, trial_uri=folder.as_uri(),
        task_id=config.task.get_task_id(), task_checksum="c",
        agent_info=AgentInfo(name="pi", version="1", model_info=ModelInfo(
            name="Qwen/Qwen3.5-9B", provider="harbor-skip-parsing")),
        verifier_result=VerifierResult(rewards={"reward": reward}) if reward is not None else None,
        exception_info=ExceptionInfo(exception_type=error, exception_message="",
                                     exception_traceback="", occurred_at=datetime.now(UTC))
        if error else None)
    write(folder / "result.json", result.model_dump_json())
    return config


@pytest.fixture
def run(tmp_path) -> Path:
    """A run's bucket folder: agent-001 kept as before #201 (a result summary and its Pi
    sessions), agent-002 as workers keep it now (Harbor's files), the board's export, and two
    symlinks that must not be followed (an agent folder, a session file)."""
    root = tmp_path / RUN
    old = root / "agent" / "agent-001"
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "result.json", json.dumps({
        "task_name": "math/one", "trial_name": f"{RUN}-agent-001-t1",
        "task_id": {"path": "/tmp/tasks/one"}, "task_checksum": "c",
        "verifier_result": {"rewards": {"reward": 1.0}}, "exception_type": None}))
    write(old / "harness/results" / f"{RUN}-agent-001-t1" / "artifacts/app/answer.txt", "2\n")
    write(old / "harness/sessions/2026-11-30_s1.jsonl", pi_session(HUB_TOKEN))
    write(old / "sessions/agent-001.jsonl", json.dumps({"customType": "loop_prompt"}) + "\n")
    child = root / "agent" / "agent-001-helper-0001"  # spawned, no Trial kept: only its sessions
    write(child / "harness/sessions/s.jsonl", "".join(json.dumps(e) + "\n" for e in [
        {"type": "message", "timestamp": "2026-11-30T01:00:05.000Z", "message": {
            "role": "assistant", "usage": {"input": 15000, "output": 50}, "content": []}}]))
    write(child / "sessions/agent-001-helper-0001.jsonl", json.dumps({
        "type": "custom", "customType": "session_started", "timestamp": "2026-11-30T01:00:04.000Z",
        "data": {"parent": "agent-001"}}) + "\n")
    new = root / "agent" / "agent-002" / "harness/results" / f"{RUN}-agent-002-t1"
    config = trial_result(new, f"{RUN}-agent-002-t1", reward=0.0)
    masked = json.loads(config.model_dump_json())
    masked["agent"]["env"] = {"MSGBOARD_TOKEN": "abcd****xyz"}  # Harbor's mask of a token
    write(new / "config.json", json.dumps(masked))
    write(new / "agent/trajectory.json", json.dumps({
        "schema_version": "ATIF-v1.6", "session_id": "s", "agent": {"name": "pi", "version": "1"},
        "steps": [{"step_id": 1, "source": "agent",
                   "message": f"cat config:\n{HUB_TOKEN}\t\"wxyz****abc\"",
                   "observation": json.dumps({"t": PAT}) + "\nnext"}]}))
    write(new / "verifier/test-stdout.txt",
          f"graded with {KNOWN}\n{json.dumps(json.dumps({'k': KNOWN}))}\n"  # escaped twice
          "env: HF_TOKEN=qrst****uvw\n")  # Harbor's mask after KEY=
    write(new / "verifier/grade.json", json.dumps({"submission": "3"}))
    outside = tmp_path / "outside"
    write(outside / "harness/results/t9/result.json", "{}")
    write(outside / "host.txt", f"{KNOWN} from outside the run")
    (new / "artifacts").mkdir(parents=True, exist_ok=True)
    (new / "artifacts" / "evil").symlink_to(outside)
    (root / "agent" / "agent-003").symlink_to(outside)  # a linked agent folder: never read
    (old / "harness/sessions/zz.jsonl").symlink_to(outside / "host.txt")
    board = root / "_workers/w0/resources/message_board"
    write(board / "board.jsonl", "".join(json.dumps({"channel_id": 1, "message": m}) + "\n" for m in [
        {"id": 8, "seq": 2, "sender": {"display_name": "agent-002"}, "body": "a*b = 3",
         "created_at": 1000.0, "reply_to": 7},
        {"id": 7, "seq": 1, "sender": {"display_name": "agent-001"},
         "body": f"I get 2, key {HUB_TOKEN}", "created_at": 900.0, "reply_to": None}]))
    write(board / "channels.json", json.dumps([{"id": 1, "name": "general"}]))
    return root


def scan(out: Path) -> None:
    """No secret in any form: as written, Markdown- or JSON-escaped, or masked by Harbor."""
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes().replace(b"\\", b"")
            for leak in (HUB_TOKEN, PAT, KNOWN, INVITE, "abcd****xyz", "wxyz****abc",
                         "qrst****uvw", "outside the run"):
                assert leak.encode() not in data, (path, leak)
            if path.suffix == ".json":  # scrubbing never breaks a JSON file
                json.loads(path.read_text())
            elif path.suffix == ".jsonl":
                [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_a_runs_bucket_folder_exports_as_a_harbor_job_without_secrets(run, tmp_path):
    secrets = tmp_path / "secrets.env"
    secrets.write_text(f"BOARD_INVITE={KNOWN}  # the board's\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(out),
                                       "--secrets", str(secrets)])
    assert res.exit_code == 0, res.output
    assert "1 runs, 2 trials" in res.output
    job = out / RUN
    JobResult.model_validate_json((job / "result.json").read_text())
    assert sorted(p.name for p in job.iterdir() if p.is_dir()) == [
        f"{RUN}-agent-001-t1", f"{RUN}-agent-002-t1"]  # nothing from the linked agent-003
    for agent in ("agent-001", "agent-002"):
        trial = job / f"{RUN}-{agent}-t1"
        TrialResult.model_validate_json((trial / "result.json").read_text())
        TrialConfig.model_validate_json((trial / "config.json").read_text())
        board = (trial / "artifacts/legion/board.md").read_text()
        assert board.index("#7 agent-001") < board.index("#8 agent-002")  # by time, not text
        assert "#general" in board and "a\\*b = 3" in board
    old = json.loads((job / f"{RUN}-agent-001-t1/agent/trajectory.json").read_text())
    assert old["steps"][1]["reasoning_content"] == "easy"  # Harbor's Pi converter
    assert old["steps"][1]["observation"]["results"][0]["content"] == "HF_TOKEN=[redacted]"
    kept = json.loads((job / f"{RUN}-agent-002-t1/config.json").read_text())
    assert kept["agent"]["env"] == {"MSGBOARD_TOKEN": "[redacted]"}
    rows = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [(r["agent"], r["reward"], r["answer"]) for r in rows] == [
        ("agent-001", 1.0, "2"), ("agent-002", 0.0, "3")]
    # agent-001: one call (10/15000 + 5/50 s) and its 1 s tool. Its child (named so by
    # legion's event log) starts from that 1.101 s and adds 1 + 1 s. agent-002 kept no sessions.
    assert [(r["latency_s"], r["agent_latency_s"]) for r in rows] == [(3.101, 1.101), (3.101, None)]
    derived = json.loads((job / "latency.json").read_text())
    assert derived["agents"] == {"agent-001": 1.101, "agent-001-helper-0001": 3.101}
    assert (derived["missing_sessions"], derived["board"]) == (["agent-002"], True)
    records = [json.loads(line) for line in (job / "latency.jsonl").read_text().splitlines()]
    heads = [r for r in records if "format" in r]  # every agent's, also the child without a Trial
    assert [(h["agent"], h["format"]) for h in heads] == [
        (a, latency.FORMAT) for a in derived["agents"]]
    assert not list(job.glob("*.part"))  # the stream's file is renamed, none left
    scan(out)


def test_export_leaves_out_trial_workspace_copies(run, tmp_path):
    """Harbor's copy of a task's /workspace in a Trial (artifacts/workspace/: a coding task's
    build trees) is not exported from a local bucket folder or run dir; the rest of the Trial is."""
    trial = run / "agent/agent-002/harness/results" / f"{RUN}-agent-002-t1"
    for name in ("artifacts/workspace/target/debug/deps/librumdl.rlib",
                 "artifacts/workspace/node_modules/left-pad/index.js",
                 "artifacts/workspace/answer.txt"):
        write(trial / name, "build output")
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(out)])
    assert res.exit_code == 0, res.output
    exported = out / RUN / f"{RUN}-agent-002-t1"
    files = {p.relative_to(exported).as_posix() for p in exported.rglob("*") if p.is_file()}
    assert not [f for f in files if "workspace" in f]
    assert {"result.json", "config.json", "agent/trajectory.json", "verifier/grade.json",
            "artifacts/legion/run.json"} <= files


def test_bucket_fetch_skips_trial_workspace_copies_but_the_selectors_files(tmp_path, monkeypatch):
    """Exporting from a bucket never downloads a Trial's artifacts/workspace/ (a step's too),
    except the files the run's selector reads there (its compiled spec's `selector.artifact`);
    agent/, verifier/, artifacts/app/ and artifacts/legion/ come down as before."""
    import sqlite3

    from tests.worker_fakes import MemoryStore

    store = MemoryStore()
    monkeypatch.setattr(export, "HubBucketStore", lambda url, token=None: store)
    db = tmp_path / "state.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE swarms (name TEXT, spec TEXT)")
        connection.execute("INSERT INTO swarms VALUES (?, ?)", (RUN, json.dumps(
            {"selector": {"enabled": True, "artifact": ["/workspace/answer.txt"]}})))
    connection.close()
    store.files[f"controller/{RUN}/state.db"] = db.read_bytes()
    trial = f"{RUN}/agent/agent-002/harness/results/{RUN}-agent-002-t1"
    kept = ["result.json", "config.json", "agent/trajectory.json", "verifier/grade.json",
            "artifacts/app/answer.txt", "artifacts/legion/run.json",
            "artifacts/workspace/answer.txt", "steps/check/artifacts/workspace/answer.txt",
            "verifier/artifacts/workspace/grade.json", "artifacts/app/artifacts/workspace/a.txt"]
    skipped = ["artifacts/workspace/target/debug/deps/librumdl.rlib",
               "artifacts/workspace/node_modules/left-pad/index.js",
               "steps/check/artifacts/workspace/target/debug/build.log"]
    for name in kept + skipped:
        store.files[f"{trial}/{name}"] = b"{}"
    store.files[f"{RUN}/_workers/w0/checkpoints/run/board.sqlite3"] = b"secret"
    (source,) = export.fetch(f"hf://buckets/ns/runs/{RUN}", tmp_path / "cache")
    assert source.spec["selector"]["artifact"] == ["/workspace/answer.txt"]
    assert not (source.bucket / "_workers/w0/checkpoints").exists()
    local = source.bucket / f"agent/agent-002/harness/results/{RUN}-agent-002-t1"
    assert {p.relative_to(local).as_posix() for p in local.rglob("*") if p.is_file()} == set(kept)


STAGED_SELECTOR = ("bucket_id: ns/runs\nselector:\n  enabled: {enabled}\n  artifact:\n"
                   "    - /workspace/${{ANSWER_FILE}}\n"
                   "    - steps/check/artifacts/workspace/${{PROOF:-proof.md}}\n    - {extra}\n")
WORKSPACE_FILES = ["artifacts/workspace/answer.txt", "steps/check/artifacts/workspace/proof.md",
                   "artifacts/workspace/target/debug/deps/librumdl.rlib",
                   "steps/check/artifacts/workspace/target/build.log"]


@pytest.mark.parametrize(("enabled", "checkpoint", "kept"), [
    ("true", None, WORKSPACE_FILES[:2]),  # the staged spec's, its variables filled
    ("false", None, []),  # a disabled selector keeps nothing, not its whole /workspace
    ("${SELECT:-false}", None, []),  # disabled once filled
    ("true", {"selector": None}, []),  # a checkpoint decides, even without a selector
])
def test_a_slurm_run_keeps_the_workspace_files_its_selector_reads(sweep, tmp_path, monkeypatch,
                                                                  enabled, checkpoint, kept):
    """A Slurm run's workspace files that its selector reads are kept, both in the bucket
    download (agent-002's Trial) and in the run dir's files (agent-001's): its controller's
    checkpoint spec says which when there is one; else its staged experiment/spec.yaml, with
    `${VAR}`s filled from its run.env (or their defaults) and only while the selector is enabled.
    The rest of the workspace copies go; a verifier folder named artifacts/workspace stays."""
    import sqlite3

    from tests.worker_fakes import MemoryStore

    class Store(MemoryStore):
        def download(self, files):
            requested.extend(r for r, _ in files)
            super().download(files)

    requested: list[str] = []
    store = Store()
    monkeypatch.setattr(export, "HubBucketStore", lambda url, token=None: store)
    if checkpoint is not None:
        db = tmp_path / "state.db"
        with sqlite3.connect(db) as connection:
            connection.execute("CREATE TABLE swarms (name TEXT, spec TEXT)")
            connection.execute("INSERT INTO swarms VALUES (?, ?)", ("r", json.dumps(checkpoint)))
        connection.close()
        store.files["controller/r/state.db"] = db.read_bytes()
    done = sweep / "c1/sweep-abc-c1-r0"
    spec = done / "experiment/spec.yaml"
    spec.write_text(spec.read_text() + STAGED_SELECTOR.format(enabled=enabled, extra="/workspace"
                                                               if enabled != "true" else "/app/a"))
    with (done / "run.env").open("a") as f:
        f.write("ANSWER_FILE=answer.txt\n")
    always = ["verifier/artifacts/workspace/grade.json"]
    local = done / "results/r/agent-001/trials/r-agent-001-t1"
    remote = "r/agent/agent-002/harness/results/r-agent-002-t1"  # the swarm's folder
    trial_result(tmp_path / "bucket-trial", "r-agent-002-t1")
    store.files[f"{remote}/result.json"] = (tmp_path / "bucket-trial/result.json").read_bytes()
    for name in WORKSPACE_FILES + always:
        write(local / name, "in the run dir")
        store.files[f"{remote}/{name}"] = b"in the bucket"
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(done), "--output_dir", str(out)])
    assert res.exit_code == 0, res.output
    want = {"result.json", *kept, *always}
    assert sorted(r for r in requested if r.startswith(remote)) == sorted(
        f"{remote}/{n}" for n in want)
    for trial in ("r-agent-001-t1", "r-agent-002-t1"):
        (folder,) = out.glob(f"*/{trial}")
        files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        assert files & set(WORKSPACE_FILES + always) == set(kept + always), trial


def test_secrets_must_exist(run, tmp_path):
    """A --secrets file that is not there stops the export: nothing is written unredacted."""
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(tmp_path / "out"),
                                       "--secrets", str(tmp_path / "missing.env")])
    assert res.exit_code == 1 and not (tmp_path / "out").exists()


@pytest.fixture
def sweep(tmp_path) -> Path:
    """A sweep root: a completed attempt (a multi-step Trial, run.env secrets, an axis with a
    `/`), an attempt the sweep stopped while it ran (a cancelled Trial), one still preparing,
    an attempt path out of the root, and a blank line in rows.jsonl."""
    root = tmp_path / "sweep"
    done = root / "c1" / "sweep-abc-c1-r0"
    write(done / "experiment/spec.yaml", "name: r\nmodel: m\ntask:\n  repo: x\n  selector: y\n")
    write(done / "run.env", f"BOARD_INVITE={INVITE}\nVLLM_URL=http://model-host:8000/v1\n")
    trial = done / "results/r/agent-001/trials/r-agent-001-t1"
    trial_result(trial, "r-agent-001-t1")
    write(trial / "steps/check/verifier/grade.json", json.dumps({"submission": "42"}))
    write(trial / "steps/check/agent/trajectory.json", json.dumps({"steps": [
        {"step_id": 1, "source": "agent", "message": f"posting {INVITE}"}]}))
    stopped = root / "c2" / "sweep-abc-c2-r0"
    write(stopped / "attempt.json", json.dumps({"run_id": "sweep-abc-c2", "attempt": 0,
                                                "phase": "running"}))
    trial_result(stopped / "results/r/agent-001/trials/r-agent-001-t1", "r-agent-001-t1",
                 reward=None, error="CancelledError")
    write(root / "c3" / "sweep-abc-c3-r0" / "attempt.json",
          json.dumps({"run_id": "sweep-abc-c3", "attempt": 0, "phase": "preparing"}))
    write(tmp_path / "outside" / "attempt.json", "{}")
    rows = [{"axes": {"arm": "team/4", "problem": "p1"}, "selected_attempt": "c1/sweep-abc-c1-r0",
             "attempts": [{"run": "c1/sweep-abc-c1-r0", "attempt_id": "sweep-abc-c1-r0",
                           "status": "completed"}]},
            {"axes": {"arm": "solo", "problem": "p1"},
             "attempts": [{"run": "c2/sweep-abc-c2-r0", "attempt_id": "sweep-abc-c2-r0",
                           "status": "running"}]},
            {"axes": {"arm": "solo", "problem": "p2"},
             "attempts": [{"run": "c3/sweep-abc-c3-r0", "attempt_id": "sweep-abc-c3-r0",
                           "status": "preparing"},
                          {"run": "../outside", "attempt_id": "escape", "status": "completed"},
                          {"run": "", "attempt_id": "root", "status": "completed"}]}]
    write(root / "rows.jsonl", json.dumps(rows[0]) + "\n\n" + "".join(
        json.dumps(r) + "\n" for r in rows[1:]))
    return root


def test_a_sweep_root_exports_every_attempt_and_harbor_view_loads_it(sweep, tmp_path):
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(out)])
    assert res.exit_code == 0, res.output
    jobs = sorted(p.name for p in out.iterdir() if p.is_dir())
    assert jobs == ["solo__p1__sweep-abc-c2-r0", "solo__p2__sweep-abc-c3-r0",
                    "team-4__p1__sweep-abc-c1-r0"]  # one segment each; nothing for `../`
    rows = {r["job"]: r for r in map(json.loads, (out / "index.jsonl").read_text().splitlines())}
    done = rows["team-4__p1__sweep-abc-c1-r0"]
    assert (done["answer"], done["steps"], done["reward"]) == ("42", 1, 1.0)  # multi-step
    assert rows["solo__p2__sweep-abc-c3-r0"]["trial"] is None  # preparing: an empty job
    assert {(r["latency_s"], r["agent_latency_s"]) for r in rows.values()} == {(None, None)}
    stopped = JobResult.model_validate_json((out / "solo__p1__sweep-abc-c2-r0/result.json")
                                            .read_text()).stats
    assert (stopped.n_running_trials, stopped.n_errored_trials) == (1, 0)  # not an error
    scan(out)
    # Harbor 0.27.0's own viewer (`harbor view`) loads the folder
    client = TestClient(create_app(out, mode="jobs"))
    listed = client.get("/api/jobs?page_size=100").json()
    assert sorted(j["name"] for j in listed["items"]) == jobs
    trials = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0/trials").json()["items"]
    assert [(t["name"], t["reward"]) for t in trials] == [("r-agent-001-t1", 1.0)]
    # Overview -> Rollouts: the job's eval row (agent__model__dataset) filters the trials, so
    # the trial's agent must be the eval's (`pi`), not legion's class path
    job = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0").json()
    (key,) = job["stats"]["evals"]
    agent, dataset = key.split("__")[0], key.split("__")[-1]
    model = key.removeprefix(f"{agent}__").removesuffix(f"__{dataset}")
    assert (agent, model, dataset) == ("pi", "Qwen/Qwen3.5-9B", "adhoc")
    rollouts = client.get("/api/jobs/team-4__p1__sweep-abc-c1-r0/trials", params={
        "agent": agent, "model": model, "source": dataset}).json()
    assert [t["name"] for t in rollouts["items"]] == ["r-agent-001-t1"]


SPEC = ("name: {name}\nmodel: org/m\nagents:\n  count: 1\n{extra}task:\n"
        "  repo: org/bench\n  selector: {problem}\n"
        f"  revision: {'a' * 40}\n")


def tracked_sweep(root: Path, cells: list[tuple] | None = None) -> Path:
    """A settled sweep of serial cells (arm or None, problem, extra spec lines, reward): by
    default two seeds and two problems of one solo config (solo-s2 wrong, without an answer), an
    arm whose spec differs, each attempt started at its own time, and a cell whose setup failed
    before staging its experiment."""
    rows = []
    for n, (arm, problem, extra, reward) in enumerate(cells or [
            ("solo-s1", "p1", "", 1.0), ("solo-s2", "p1", "", 0.0), ("solo-s1", "p2", "", 1.0),
            ("short", "p1", "limits:\n  agent_max_turns: 7\n", 1.0), ("broken", "p1", None, None)]):
        name = f"sweep-abc-c{n}-r0"
        attempt = root / f"c{n}" / name
        phase = "completed" if extra is not None else "setup_failed"
        write(attempt / "attempt.json", json.dumps({"phase": phase, "started": 1e9 + n}))
        rows.append({"axes": {"problem": problem} | ({"arm": arm} if arm else {}), "status": phase,
                     "selected_attempt": f"c{n}/{name}", "attempts": [
                         {"run": f"c{n}/{name}", "attempt_id": name, "status": phase}]})
        if extra is None:
            continue
        write(attempt / "experiment/spec.yaml", SPEC.format(name=name, extra="mode: serial\n" + extra,
                                                            problem=problem))
        trial = attempt / "results" / name / "agent-001/trials" / f"{name}-agent-001-t1"
        trial_result(trial, f"{name}-agent-001-t1", reward=reward)
        if reward:
            write(trial / "verifier/grade.json", json.dumps({"submission": str(2 + n)}))
    write(root / "rows.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    return root


@pytest.fixture
def hub(monkeypatch):
    """The Hub's buckets, faked for legion.tracker: bucket -> its MemoryStore (seed one to
    replace it), and bucket -> private. HF_TOKEN's account is `me`."""
    from legion import tracker
    from legion.worker.sync import parse_bucket
    from tests.worker_fakes import MemoryStore

    stores: dict[str, MemoryStore] = {}
    visibility: dict[str, bool] = {}

    class Api:
        def __init__(self, token=None):
            pass

        def whoami(self):
            return {"name": "me"}

        def create_bucket(self, bucket_id, private=None, exist_ok=False):
            assert private is True and exist_ok
            visibility.setdefault(bucket_id, private)  # an existing bucket stays as it is

        def bucket_info(self, bucket_id):
            return type("Info", (), {"private": visibility[bucket_id]})()

    def bucket(url, token=None):
        bucket_id = parse_bucket(url)[0]
        found = stores.setdefault(bucket_id, MemoryStore())
        found.bucket_id, found.api = bucket_id, Api()
        return found

    monkeypatch.setattr(tracker, "HfApi", Api)
    monkeypatch.setattr(tracker, "HubBucketStore", bucket)
    return stores, visibility


def tracked_leaves(store) -> list[str]:
    """The leaves in `store`: <model org>/<model name>/main/<benchmark>/<mode>/<stamp>_<digest>."""
    return sorted({m[0] for k in store.files
                   if (m := re.match(r"(?:[^/]+/){5}[^/]+_[0-9a-f]{8}(?=/summary\.json$)", k))})


def test_track_bulk_upload_has_its_own_budget(tmp_path, hub, monkeypatch):
    from legion.hub_retry import BucketDeadline, bucket_budget
    from tests.worker_fakes import MemoryStore

    original = MemoryStore.upload
    seen = []

    def upload(store, files):
        with bucket_budget() as budget:
            bulk = not files[0][1].endswith("/summary.json")
            assert budget.request_timeout == (120 if bulk else None)
            budget.ends -= 61  # simulate control-plane time across upload chunks
            if bulk:
                assert budget.remaining() > 0
            else:
                with pytest.raises(BucketDeadline):
                    budget.remaining()
            seen.append(bulk)
        original(store, files)

    monkeypatch.setattr(MemoryStore, "upload", upload)
    root = tracked_sweep(tmp_path / "sweep", [("solo", "p1", "", 1.0)])
    res = CliRunner().invoke(cli.app, ["export", str(root), "--output_dir", str(tmp_path / "out"),
                                      "--push_to_hub"])
    assert res.exit_code == 0, res.output
    assert seen == [True, False]


def test_track_uploads_one_leaf_per_arm_once(tmp_path, hub, monkeypatch):
    """One leaf per arm: an arm's problems share it, each seed arm gets its own, a run without a
    spec is skipped; summary.json goes last; tracking again is a no-op; a leaf without
    summary.json is uploaded again, also by a newer Legion; other runs' leaf, or one tracked
    before its runs ended, is refused; an arm that needs two paths or
    has an untracked run is refused, and a run without a Trial joins its arm. The bucket is
    --hub-bucket-id's (NS/NAME, or NAME under HF_TOKEN's account), else <whoami>/legion-evals,
    created private; a public one, or --hub-bucket-id without --push-to-hub, is refused before
    the export."""
    from legion import comparison

    stores, visibility = hub
    root = tracked_sweep(tmp_path / "sweep")

    def track(*flags, out="out"):
        return CliRunner().invoke(cli.app, ["export", str(root), "--output_dir", str(tmp_path / out),
                                            *flags])

    res = track("--push-to-hub")
    assert res.exit_code == 0, res.output
    assert visibility == {"me/legion-evals": True} and "not tracked: sweep-abc-c4-r0 (no spec)" in res.output
    store = stores["me/legion-evals"]
    leaf = "org/m/main/bench/serial/2001-09-09T01:46:4"  # each arm's newest start

    def at(stamp):  # the one leaf of that start: its runs' digest follows
        (found,) = [k for k in tracked_leaves(store) if k.startswith(f"{leaf}{stamp}.000_")]
        return found

    seeds, other = at(2), at(3)  # solo-s1 (p2 started last), short
    layout = {k.removeprefix(seeds + "/") for k in store.files if k.startswith(seeds + "/")}
    assert {k.split("/")[0] for k in layout} == {"summary.json", "manifest.json", "index.jsonl", "runs"}
    assert "runs/solo-s1__p1__sweep-abc-c0-r0/result.json" in layout
    batches = [b for b in store.uploads if b[0].startswith(seeds)]
    assert batches[-1] == [f"{seeds}/summary.json"] and len(batches) == 2  # last: complete
    summary = json.loads(store.files[f"{seeds}/summary.json"])
    assert seeds.endswith("_" + summary["legion"]["digest"][:8])  # its runs'
    meta = summary["metadata"]
    assert (meta["model_id"], meta["mode"], meta["arms"]) == ("org/m", "serial", ["solo-s1"])
    assert (meta["status"], meta["total_samples"], meta["scored_samples"]) == ("success", 1, 1)
    assert meta["started_at"].startswith("2001-09-09T01:46:40")
    assert meta["context_length"] is None  # no spec names it
    assert (meta["revision"], meta["temperature"], meta["top_p"], meta["top_k"]) == (
        None, None, None, None)  # kept, null: no spec pins a revision or sampling
    assert not {"completed_samples", "error_types", "prompt_config"} & meta.keys()

    def legion(path):  # legion results --json, by accuracy and by reward
        return {m: json.loads(json.dumps(comparison.compare([path], metric=m)["arms"]))
                for m in ("accuracy", "reward")}

    def copied(leaf):  # summary.json's scores: (arm, metric, value, ci95, tasks)
        doc = json.loads(store.files[f"{leaf}/summary.json"])
        assert doc["primary_metric"] == doc["metrics"][0]  # the one accuracy entry
        assert not any("stderr" in m for m in doc["metrics"])  # params has the ci95
        return [(m["reducer"], m["name"], m["value"], m["params"]["ci95"], m["params"]["tasks"])
                for m in doc["metrics"] if m["name"] in ("accuracy", "reward")]

    scores = legion(tmp_path / "out")
    for stamp, arm in (("1", "solo-s2"), ("2", "solo-s1"), ("3", "short")):  # two seeds: two leaves
        assert copied(at(stamp)) == [
            (arm, m, a[arm][m]["mean"], a[arm][m]["ci95"], a[arm][m]["tasks"])
            for m, a in scores.items()]
    assert scores["accuracy"]["solo-s1"]["accuracy"]["mean"] == 1.0
    latency = {m["name"]: m for m in json.loads(store.files[f"{seeds}/summary.json"])["metrics"]
               if m["name"] not in ("accuracy", "reward")}
    arm = scores["accuracy"]["solo-s1"]
    assert (latency["latency_s"]["value"], latency["output_tokens"]["value"]) == (
        arm["latency_s"]["mean"], arm["tokens"]["output_mean"])
    for key in layout:  # legion results on the downloaded leaf reads its runs/
        write(tmp_path / "leaf" / key, store.files[f"{seeds}/{key}"].decode())
    assert legion(tmp_path / "leaf") == {m: {"solo-s1": a["solo-s1"]} for m, a in scores.items()}
    res = CliRunner().invoke(cli.app, ["export", str(root / "c0/sweep-abc-c0-r0"), "--output_dir",
                                       str(tmp_path / "single"), "--push_to_hub"])  # no arm
    ((_, one),) = legion(tmp_path / "single")["accuracy"].items()
    assert res.exit_code == 0 and copied(at(0))[0] == (
        "serial", "accuracy", one["accuracy"]["mean"], one["accuracy"]["ci95"], 1)
    other_meta = json.loads(store.files[f"{other}/summary.json"])["metadata"]
    assert other_meta["arms"] == ["short"] and other_meta["spec_digest"] != meta["spec_digest"]
    manifest = json.loads(store.files[f"{seeds}/manifest.json"])
    assert [r[3:] for r in manifest["runs"]] == [[meta["spec_digest"], "experiment/spec.yaml"]] * 2
    assert manifest["specs"][meta["spec_digest"]]["types"]
    assert len((store.files[f"{seeds}/index.jsonl"]).splitlines()) == 2

    res = track("--push_to_hub", "--hub-bucket-id", "me/legion-evals", out="again")
    assert res.exit_code == 0 and res.output.count("already tracked") == 3, res.output
    assert len(store.uploads) == 8  # nothing new
    monkeypatch.setattr("legion.__version__", "99.0")  # other manifest bytes, the same runs
    res = track("--push_to_hub", out="newer")
    assert res.exit_code == 0 and res.output.count("already tracked") == 3, res.output
    assert len(store.uploads) == 8
    trial = next(root.glob("c0/*/results/*/agent-001/trials/*/result.json"))
    tracked = trial.read_text()  # resumed: its last trial ends later, under the same key
    trial.write_text(json.dumps(json.loads(tracked) | {"finished_at": "2001-09-09T03:00:00Z"}))
    res = track("--push_to_hub", out="resumed")
    assert res.exit_code == 1 and "tracked before its runs' last trial ended" in res.output
    trial.write_text(tracked)
    for flags, bucket_id in ((["--hub_bucket_id", "evals"], "me/evals"),
                             (["--hub-bucket-id", "org/evals"], "org/evals")):
        res = track("--push-to-hub", *flags, out=bucket_id)
        assert res.exit_code == 0 and f"tracked: hf://buckets/{bucket_id}/{seeds}" in res.output
        assert visibility[bucket_id] and f"{seeds}/summary.json" in stores[bucket_id].files
    for flags, message in ((["--hub_bucket_id", "evals"], "--hub_bucket_id requires --push_to_hub"),
                           (["--push_to_hub", "--hub_bucket_id", ""], "give the bucket as NS/NAME"),
                           (["--push-to-hub", "--hub-bucket-id", "hf://buckets/org/evals"],
                            "give the bucket as NS/NAME or NAME"),
                           (["--push-to-hub", "--hub-bucket-id", "org/evals/prefix"],
                            "without hf://buckets/ or a prefix")):
        res = track(*flags, out="refused")
        assert res.exit_code == 1 and message in res.output, res.output
        assert not (tmp_path / "refused").exists()  # before the export
    del store.files[f"{other}/summary.json"]  # an upload that stopped before its end
    res = track("--push-to-hub", out="retry")
    assert res.exit_code == 0 and f"tracked: hf://buckets/me/legion-evals/{other}" in res.output
    store.files[f"{seeds}/summary.json"] = json.dumps({"legion": {"digest": "other"}}).encode()
    res = track("--push-to-hub", out="taken")
    assert res.exit_code == 1 and "not overwritten" in res.output
    visibility["me/legion-evals"] = visibility["org/public"] = False  # public: kept so
    for flags in ([], ["--hub-bucket-id", "org/public"]):
        res = track("--push-to-hub", *flags, out="public")
        assert res.exit_code == 1 and "is public" in res.output
        assert not (tmp_path / "public").exists() and visibility["org/public"] is False
    visibility["me/legion-evals"], store.files = True, {}
    loop = "loop:\n  every: turn_end\n  prompt: go\n  while:\n    until: 10m\n"
    budgets = tracked_sweep(tmp_path / "budgets", [  # as --match-tokens sets them: one arm
        (None, p, loop + f"    agent_output_tokens: {n}\n", 1.0) for p, n in (("p1", 10), ("p2", 20))])
    res = CliRunner().invoke(cli.app, ["export", str(budgets), "--output_dir", str(tmp_path / "b"),
                                       "--push-to-hub"])
    assert res.exit_code == 0 and res.output.count("tracked:") == 1, res.output
    assert "arm serial pools runs whose agent_output_tokens, spec_digest differ" in res.output
    meta = json.loads(store.files[at(1) + "/summary.json"])["metadata"]
    assert meta["arms"] == ["serial"] and meta["agent_output_tokens"] is meta["spec_digest"] is None
    spec = budgets / "c1/sweep-abc-c1-r0/experiment/spec.yaml"
    spec.write_text(spec.read_text().replace("org/bench", "org/other"))
    store.files = {}
    res = CliRunner().invoke(cli.app, ["export", str(budgets), "--output_dir", str(tmp_path / "b2"),
                                       "--push-to-hub"])
    assert res.exit_code == 0 and "arm serial spans" in res.output and not store.files
    spec.write_text(spec.read_text().replace("org/other", "org/bench"))
    shutil.rmtree(budgets / "c0/sweep-abc-c0-r0/results")  # no Trial: it joins its arm's leaf
    res = CliRunner().invoke(cli.app, ["export", str(budgets), "--output_dir", str(tmp_path / "b3"),
                                       "--push-to-hub"])
    assert len(json.loads(store.files[at(1) + "/manifest.json"])["runs"]) == 2, res.output
    spec = root / "c2/sweep-abc-c2-r0/experiment/spec.yaml"  # solo-s1's p2, without mode:
    spec.write_text(spec.read_text().replace("mode: serial\n", ""))
    (root / "c3/sweep-abc-c3-r0/experiment/spec.yaml").write_text("mode: [")  # a failed attempt's
    store.files = {}
    res = track("--push-to-hub", out="no-mode")
    assert "arm solo-s1 (its run" in res.output and not any(k.startswith(seeds) for k in store.files)
    assert "(broken spec" in res.output and "arm short (its run" in res.output
    assert res.exit_code == 0 and at(1)  # solo-s2 still is
    unscored = tracked_sweep(tmp_path / "unscored", [(None, "p1", "", None)])  # no verifier result
    store.files = {}
    res = CliRunner().invoke(cli.app, ["export", str(unscored), "--output_dir", str(tmp_path / "u"),
                                       "--push-to-hub"])
    assert res.exit_code == 0 and "not tracked: arm serial (0 scored tasks of 1)" in res.output
    assert not store.files  # an empty leaf is never uploaded


def test_track_hashes_a_sweeps_staged_folders_by_content_not_path(tmp_path, hub):
    """A Slurm sweep stages tools_dir and resources_dir in each cell's experiment/: cells whose
    folders hold the same files share one spec_digest and one spec in manifest.json, and a cell
    whose folder differs gets its own digest."""
    stores, _ = hub
    staged = "tools_dir: tools\nresources_dir: resources\n"  # resolved per cell by Spec.load
    root = tracked_sweep(tmp_path / "sweep", [(None, p, staged, 1.0) for p in ("p1", "p2", "p3")])
    specs = sorted(root.glob("c*/*/experiment/spec.yaml"))
    for spec in specs:
        write(spec.parent / "tools/check.py", "def run():\n    return 1\n")
        write(spec.parent / "resources/notes.py", "NOTES = 'same'\n")
    assert len({(s.tools_dir, s.resources_dir) for s in map(Spec.load, specs)}) == 3  # own paths

    def track(out):
        res = CliRunner().invoke(cli.app, ["export", str(root), "--output_dir", str(tmp_path / out),
                                           "--push-to-hub"])
        assert res.exit_code == 0, res.output
        store = stores["me/legion-evals"]
        (leaf,) = tracked_leaves(store)
        files, store.files = store.files, {}  # the next export's leaf alone
        return (res.output, json.loads(files[f"{leaf}/summary.json"])["metadata"],
                json.loads(files[f"{leaf}/manifest.json"]))

    output, meta, manifest = track("same")
    assert "pools runs" not in output
    assert meta["spec_digest"] and list(manifest["specs"]) == [meta["spec_digest"]]
    assert [r[3] for r in manifest["runs"]] == [meta["spec_digest"]] * 3
    write(specs[0].parent / "resources/notes.py", "NOTES = 'other'\n")  # one cell's differs
    output, meta, manifest = track("other")
    assert "pools runs whose spec_digest differ" in output and meta["spec_digest"] is None
    assert len(manifest["specs"]) == 2 and len({r[3] for r in manifest["runs"]}) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads an unreadable file")
def test_track_skips_a_run_whose_folders_are_outside_it_or_unreadable(tmp_path, hub):
    """A Slurm run's spec_digest hashes the tools_dir and resources_dir its spec sets only inside
    the run: one outside it (an absolute path, `../`, a link out) or unreadable skips that run's
    arm, and the other arms are still tracked."""
    stores, _ = hub
    outside = tmp_path / "outside"
    write(outside / "check.py", "SECRET = 1\n")
    staged = "tools_dir: tools\nresources_dir: resources\n"
    root = tracked_sweep(tmp_path / "sweep", [
        ("good", "p1", staged, 1.0), ("absolute", "p1", f"tools_dir: {outside}\n", 1.0),
        ("parent", "p1", "resources_dir: ../../../../outside\n", 1.0),  # experiment/ up to tmp_path
        ("link", "p1", "resources_dir: ../linked\n", 1.0), ("unreadable", "p1", staged, 1.0)])
    for n in (0, 4):
        write(root / f"c{n}/sweep-abc-c{n}-r0/experiment/tools/check.py", "X = 1\n")
    (root / "c3/sweep-abc-c3-r0/linked").symlink_to(outside)  # in the run, out of its reach
    (root / "c4/sweep-abc-c4-r0/experiment/tools/check.py").chmod(0)
    res = CliRunner().invoke(cli.app, ["export", str(root), "--output_dir", str(tmp_path / "out"),
                                       "--push-to-hub"])
    assert res.exit_code == 0 and res.output.count("tracked: hf://") == 1, res.output
    for n, field in ((1, "tools_dir"), (2, "resources_dir"), (3, "resources_dir")):
        assert f"sweep-abc-c{n}-r0 (broken spec: {field}: {outside} is not a folder inside the run)" \
            in res.output
    assert "sweep-abc-c4-r0 (broken spec: [Errno 13] Permission denied" in res.output
    (leaf,) = tracked_leaves(stores["me/legion-evals"])
    meta = json.loads(stores["me/legion-evals"].files[f"{leaf}/summary.json"])["metadata"]
    assert meta["arms"] == ["good"] and meta["spec_digest"]


def test_track_never_mixes_two_exports_in_one_leaf(tmp_path, hub):
    """Bucket writes are not transactional. Two exports whose newest run starts at the same time
    but that upload other files (other runs), interleaved as A's payload, B's payload and summary, then A's summary, make two leaves, each
    of whose summary, manifest, rows and latency agree."""
    from tests.worker_fakes import MemoryStore

    stores, _ = hub
    # B: p2 alone, A's newest run
    root = tracked_sweep(tmp_path / "sweep", [(None, "p1", "", 1.0), (None, "p2", "", 0.0)])
    a, b = [str(root)], [str(root / "c1/sweep-abc-c1-r0")]
    nested = []

    def export_(args, out):
        return CliRunner().invoke(cli.app, ["export", *args, "--output_dir", str(tmp_path / out),
                                            "--push-to-hub"])

    class Interleaved(MemoryStore):
        def upload(self, files):
            super().upload(files)
            if len(self.uploads) == 1:  # A's payload is up, its summary not yet: B runs now
                nested.append(export_(b, "b"))

    store = stores["me/legion-evals"] = Interleaved()
    res = export_(a, "a")
    assert res.exit_code == 0 and nested[0].exit_code == 0, res.output + nested[0].output
    leaves = tracked_leaves(store)
    assert len(leaves) == 2 and len({k.rsplit("_", 1)[0] for k in leaves}) == 1  # one start
    assert [len(store.uploads[n]) for n in (2, 3)] == [1, 1]  # B's summary, then A's
    found = []
    for leaf in leaves:
        summary, manifest = (json.loads(store.files[f"{leaf}/{f}.json"]) for f in ("summary", "manifest"))
        rows = [json.loads(r) for r in store.files[f"{leaf}/index.jsonl"].splitlines()]
        assert summary["legion"]["digest"] == manifest["digest"] and leaf.endswith(manifest["digest"][:8])
        assert {r["job"] for r in rows} == {r[0] for r in manifest["runs"]}
        found.append(len(manifest["runs"]))
    assert sorted(found) == [1, 2]


def test_track_a_spawned_team_by_the_team_it_ran(tmp_path, hub):
    """A spawned team plans no k: its leaf is team@dynamic, and its primary metric is the Team@k
    `legion results` scores for the agents it ran."""
    stores, _ = hub
    root = tracked_sweep(tmp_path / "sweep", [(None, "p1", "", 1.0)])
    spec = root / "c0/sweep-abc-c0-r0/experiment/spec.yaml"
    spec.write_text(spec.read_text().replace("mode: serial", "mode: team").replace(
        "agents:\n  count: 1\n", "agents:\n  roles:\n    lead:\n      count: 1\n    helper:\n"
        "      count: 0\n      workers:\n        max_extra: 1\nspawn:\n  lead:\n"
        "    types: [helper]\n    max: 1\n"))
    res = CliRunner().invoke(cli.app, ["export", str(root), "--output_dir", str(tmp_path / "out"),
                                       "--push-to-hub"])
    assert res.exit_code == 0 and res.output.count("tracked:") == 1, res.output
    (leaf,) = tracked_leaves(stores["me/legion-evals"])
    summary = json.loads(stores["me/legion-evals"].files[f"{leaf}/summary.json"])
    assert leaf.split("/")[4] == "team@dynamic" and summary["metadata"]["agents"] is None
    assert (summary["primary_metric"]["reducer"], summary["primary_metric"]["value"]) == ("Team@1", 1.0)


def test_track_refuses_unsettled_sweeps_and_reads_every_run_shape(sweep, tmp_path):
    """A sweep with cells still running, or a running attempt given alone, is refused before any
    export; a local bundle exports as a run dir with its compiled spec; each mode and the config
    digest follow from the compiled spec as legion launch pins it."""
    import yaml

    from legion import tracker
    from legion.harbor.spec import Spec, compile_spec
    from tests.test_results import local_bundle

    running = sweep / "c2" / "sweep-abc-c2-r0"
    unended = local_bundle(tmp_path / "unended", [(1, ["a", "b"], "drained")], workers={"w0": 0})
    doc = json.loads((unended / "run.json").read_text())
    write(unended / "run.json", json.dumps({**doc, "ended_at": None}))
    for path, message in ((sweep, "finish the sweep"), (running, "not settled"),
                          (unended, "has not ended")):
        res = CliRunner().invoke(cli.app, ["export", str(path), "--output_dir", str(tmp_path / "out"),
                                           "--push-to-hub"])
        assert res.exit_code == 1 and message in res.output
        assert not (tmp_path / "out").exists()
    bundle = local_bundle(tmp_path / "local", [(1, ["a", "b"], "drained")], workers={"w0": 0})
    (source,) = export.local_sources(bundle)
    spec, origin = tracker.compiled(source)
    assert source.run_dir == bundle and origin == "run.json" and spec["types"]["agent"]["replicas"] == 2

    def describe(extra="", problem="p1", commit="b" * 40, mode="serial", dataset=None):
        text = SPEC.format(name="r", extra=f"mode: {mode}\n" * bool(mode) + extra, problem=problem)
        text = text.replace("task:\n", f"task:\n  dataset: {dataset}\n") if dataset else text
        spec = Spec.model_validate(yaml.safe_load(text.replace(
            "agents:\n  count: 1\n", "") if "agents:" in extra else text))
        pinned = {"registry_commit": "a" * 40, "dataset": "org/bench@1", "verify_wait": 30,
                  "task": {"git_url": "https://huggingface.co/datasets/org/bench",
                           "path": f"tasks/{problem}", "git_commit_id": commit}}
        compiled = compile_spec(spec, pinned).model_dump(mode="json", by_alias=True,
                                                         exclude_none=True)
        planned = sum(t["replicas"] for t in compiled["types"].values())  # as its rows say
        return compiled, *tracker.describe(compiled, planned)

    spec, parts, config = describe()
    assert parts == ("org", "m", "main", "bench", "serial")
    assert describe(problem="p2")[2]["spec_digest"] == config["spec_digest"]  # one leaf
    assert describe(commit="c" * 40)[2]["spec_digest"] != config["spec_digest"]  # other data
    parallel = ("mode: parallel\nagents:\n  count: 3\nloop:\n  every: turn_end\n  prompt: go\n"
                "  while:\n    until: 10m\n")
    assert describe(parallel, mode=None)[1][-1] == "parallel@3"
    judges = [describe(parallel + f"selector:\n  enabled: true\n  model: {m}\n", mode=None)[2]["spec_digest"]
              for m in "ab"]
    assert judges[0] != judges[1]  # the run's selector is config, unlike the task's
    roles = "agents:\n  roles:\n    a: {count: 2, model: o/m}\n    b: {count: 2, model: o/n}\n"
    with pytest.raises(ValueError, match="no mode:"):  # never guessed from the agents
        describe(roles, mode=None)
    mixed = describe(roles + "resources:\n  message_board: {}\n", mode="team")[1]
    assert mixed[0] == "mixed" and mixed[-1] == "team@4"
    assert tracker.describe({**spec, "mode": "team"}, None)[0][-1] == "team@dynamic"  # spawned
    assert config["stop_on_success"] is False and config["dataset_config"] is None
    _, parts, config = describe(dataset="aime@1")  # the benchmark is the dataset's, not the repo's
    assert parts[3] == "aime" and config["dataset_config"] == "aime@1"
    assert describe("inference:\n  hf_router: {}\n")[2]["inference_endpoint"] == {"hf_router": {}}
    served = "inference:\n  urls: [http://10.0.0.1:8000/v1]\n  api_format: vllm_chat_completions\n"
    assert describe(served)[2]["inference_endpoint"] is None  # a node's address, not config
    asked, _, config = describe("inference:\n  context_window: 8192\n")  # the spec's window
    (name, agent), = asked["types"].items()
    served = {**agent, "resolved_model": {**agent["resolved_model"], "context_window": 32768}}
    assert (config["context_length"], tracker.describe({**asked, "types": {name: served}}, 1)[1][
        "context_length"]) == (8192, 32768)  # the served one, once the controller pins it
    asked, _, config = describe("inference:\n  top_p: 0.9\n")  # the spec's sampling
    assert (config["temperature"], config["top_p"], config["top_k"]) == (None, 0.9, None)
    (name, agent), = asked["types"].items()  # then the controller's, the Hub's defaults included
    served = {**agent, "resolved_model": {**agent["resolved_model"], "temperature": 0.6, "top_k": 20}}
    config = tracker.describe({**asked, "types": {name: served}}, 1)[1]
    meta = tracker.summary([], [], {**config, "arms": ["serial"]}, "serial")["metadata"]
    assert (meta["temperature"], meta["top_p"], meta["top_k"]) == (0.6, 0.9, 20)
    assert (parts[2], config["revision"], meta["revision"]) == ("main", None, None)  # unpinned
    _, parts, config = describe("inference:\n  urls: [http://gpu:8000/v1]\n  revision: refs/pr/3\n")
    meta = tracker.summary([], [], {**config, "arms": ["serial"]}, "serial")["metadata"]
    assert (parts[2], config["revision"], meta["revision"]) == ("refs-pr-3", "refs/pr/3", "refs/pr/3")
    budgets = "agents:\n  roles:\n    a: {count: 1, inference: {max_tokens: 10}}\n    b: {count: 1}\n"
    assert describe(budgets, mode="team")[2]["max_tokens"] is None  # the roles disagree
    cohort = [{"job": "j", "agent": agent, "trial": "t1", "task": "x", "mode": "parallel",
               "planned_agents": 2, "answer": "1", "reward": reward}
              for agent, reward in (("a", 1), ("b", 0))]
    assert [tracker.primary_arm(m, None) for m in ("serial", "parallel@2", "team@2")] == [
        "serial", "Pass@2", "Team@2"]  # by name: a leaf's other arms, Vote@2 say, are extras
    assert tracker.primary_arm("parallel@2", "x") == "x Pass@2"  # sweep arms, as results names them
    assert tracker.primary_arm("team@2", "x") == tracker.primary_arm("serial", "x") == "x"
    assert tracker.primary_arm("swarm@2", None) is None  # no fallback for another mode
    assert [tracker.primary_arm("team@dynamic", None, names) for names in (
        {"Team@2"}, {"Team@2", "Team@3"}, set())] == ["Team@2", None, None]  # the one it ran
    primary, metrics, *_ = tracker.scores(cohort, "Pass@2")
    assert (primary["reducer"], primary["value"]) == ("Pass@2", 1.0)
    assert {m["reducer"] for m in metrics} == {"S1", "Pass@2", "Vote@2", "Parallel@2"}
    # The reward-only arm records its reward and its derived cost.
    parallel = {m["name"]: m["value"] for m in metrics if m["reducer"] == "Parallel@2"}
    assert set(parallel) == {"reward", "latency_s", "output_tokens", "total_tokens"} and parallel["reward"] == .5
    short = [{**cohort[0], "mode": "team"}]  # 1 of 2 planned agents ran
    meta = tracker.summary(short, [], {**config, "mode": "team@2", "arms": ["Team@2"]},
                           "Team@2")["metadata"]
    assert (meta["status"], meta["total_samples"], meta["scored_samples"]) == ("error", 1, 0)
    race = [{**r, "stop_on_success": True} for r in cohort]
    assert tracker.scores(race, "Pass@2")[0]["reducer"] == "Pass@2"
    with pytest.raises(ValueError, match="task repo"):
        tracker.describe({"mode": "serial", "types": {"a": {"model": "o/m", "replicas": 1}}}, 1)
    for bad in ("", "hf://buckets/a/b", "a/b/c", "a/..", "s3://a/b"):
        with pytest.raises(ValueError, match="NS/NAME or NAME"):
            tracker.check_bucket_id(bad)
    assert [tracker.check_bucket_id(b) for b in ("evals", "org/evals")] == ["evals", "org/evals"]


def test_a_run_dir_with_a_linked_file_is_refused(sweep, tmp_path):
    """legion.results would read a linked attempt.json (or results/, experiment/) wherever it
    points: such a run is not exported."""
    receipt = sweep / "c3" / "sweep-abc-c3-r0" / "attempt.json"
    receipt.unlink()
    write(tmp_path / "elsewhere.json", json.dumps({"phase": "preparing", "note": "outside"}))
    receipt.symlink_to(tmp_path / "elsewhere.json")
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(tmp_path / "out")])
    assert res.exit_code == 1 and "a symlink" in res.output


@pytest.mark.parametrize("pad", range(200, 330))
def test_token_shapes_hold_across_a_piece_boundary(tmp_path, monkeypatch, pad):
    """With the export's own patterns: a Markdown-escaped token is replaced whole wherever a
    piece ends (also right after its backslash), and a token-like run inside a longer word is
    never replaced, wherever the piece before it ended."""
    monkeypatch.setattr(redact, "CHUNK", 64)
    token = b"hf\\_" + b"A" * 34
    src = tmp_path / "in.md"
    src.write_bytes(b"x" * pad + b" " + token + b" wordhf_" + b"B" * 34 + b" " + b"y" * 600)
    out = tmp_path / "out.md"
    write_scrubbed(out, src, export.Secrets([], shell=False).scrubber)
    assert out.read_bytes() == (b"x" * pad + b" [redacted] wordhf_" + b"B" * 34 + b" "
                                + b"y" * 600)


def test_env_files_take_export_with_any_whitespace(tmp_path):
    path = tmp_path / "run.env"
    path.write_text("export\tBOARD_INVITE=tab-separated-1234\nexport  X_TOKEN=two-spaces-5678\n")
    assert export.parse_env(path, strict=True) == {"BOARD_INVITE": "tab-separated-1234",
                                                   "X_TOKEN": "two-spaces-5678"}


def test_symlinked_roots_and_run_files_are_refused(sweep, tmp_path):
    linked = tmp_path / "linked-sweep"
    linked.symlink_to(sweep)
    res = CliRunner().invoke(cli.app, ["export", str(linked), "--output_dir", str(tmp_path / "a")])
    assert res.exit_code == 1 and "a symlink" in res.output
    run = sweep / "c1" / "sweep-abc-c1-r0"
    write(tmp_path / "elsewhere.json", "{}")
    (run / "run.json").symlink_to(tmp_path / "elsewhere.json")  # what a local run reads first
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(tmp_path / "b")])
    assert res.exit_code == 1 and "run.json" in res.output


def test_stats_of_unsettled_and_empty_runs(sweep, tmp_path):
    """An unsettled run with a finished and a cancelled Trial: the mean is over the finished
    one only; a settled run with no Trial still has a start and a finish."""
    stopped = sweep / "c2" / "sweep-abc-c2-r0" / "results/r"
    trial_result(stopped / "agent-002/trials/r-agent-002-t1", "r-agent-002-t1", reward=1.0)
    write(sweep / "c3" / "sweep-abc-c3-r0" / "attempt.json",
          json.dumps({"run_id": "sweep-abc-c3", "attempt": 0, "phase": "setup_failed"}))
    rows = [json.loads(line) for line in (sweep / "rows.jsonl").read_text().splitlines() if line]
    rows[-1]["attempts"][0]["status"] = "setup_failed"
    (sweep / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    assert CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(out)]).exit_code == 0
    running = JobResult.model_validate_json((out / "solo__p1__sweep-abc-c2-r0/result.json")
                                            .read_text())
    (evals,) = running.stats.evals.values()
    assert (running.stats.n_running_trials, running.stats.n_completed_trials) == (1, 1)
    assert evals.metrics == [{"mean": 1.0}] and running.finished_at is None
    empty = JobResult.model_validate_json((out / "solo__p2__sweep-abc-c3-r0/result.json")
                                          .read_text())
    assert empty.n_total_trials == 0 and empty.finished_at is not None


def test_a_board_too_large_to_scrub_is_left_out(run, tmp_path, monkeypatch):
    board = run / "_workers/w0/resources/message_board/board.jsonl"
    monkeypatch.setenv("LEGION_REDACT_MAX_BYTES", str(board.stat().st_size - 1))
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(out)])
    assert res.exit_code == 0, res.output
    assert not list(out.rglob("board.md")) and not list(out.rglob("board.jsonl"))
    scan(out)


T0 = datetime(2026, 12, 1, tzinfo=UTC).timestamp()
PI_GLOB = "*.jsonl"


def at(t: float) -> str:
    return datetime.fromtimestamp(T0 + t, UTC).isoformat()


def jsonl(path: Path, entries: list) -> Path:
    write(path, "".join((e if isinstance(e, str) else json.dumps(e)) + "\n" for e in entries))
    return path


def pi_entries(*steps) -> list[dict]:
    """Pi session entries: ("call", t, prompt, output, [(id, command, result, end, ms)]),
    ("compaction", t, prompt, output) and ("user", t, text)."""
    out = []
    for kind, t, *rest in steps:
        if kind == "user":
            out.append({"type": "message", "timestamp": at(t), "message": {
                "role": "user", "content": [{"type": "text", "text": rest[0]}]}})
        elif kind == "compaction":
            out.append({"type": "compaction", "timestamp": at(t), "summary": "s",
                        "usage": {"input": rest[0], "output": rest[1]}})
        else:
            prompt, output, tools = rest
            out.append({"type": "message", "timestamp": at(t), "message": {
                "role": "assistant", "usage": {"input": prompt // 2, "cacheRead": prompt - prompt // 2,
                                               "output": output},
                "content": [{"type": "toolCall", "id": i, "name": "bash",
                             "arguments": {"command": c}} for i, c, *_ in tools]}})
            out += [{"type": "message", "timestamp": at(end), "message": {
                "role": "toolResult", "toolCallId": i, "durationMs": ms,
                "content": [{"type": "text", "text": text}]}} for i, _, text, end, ms in tools]
    return out


def test_derived_latency_replays_the_five_rules(tmp_path):
    """Rates 100 tok/s prefill, 10 tok/s decode. lead spawns worker; worker posts #7 and then
    reports with spawn.prompt; lead hears of #7 in a loop prompt's notices and gets the report
    as that prompt; peer reads #7 on the board. lead's clock is the run's."""
    msg = {"id": 7, "channel_id": 1, "seq": 1, "sender": {"external_id": "worker"},
           "thread_id": None, "created_at": T0 + 17, "body": "done"}
    board = jsonl(tmp_path / "board.jsonl", [{"channel_id": 1, "message": msg}])
    # the command run decides what a call is, not words in its arguments
    report = ("legion-tool spawn.prompt --json '{\"agent\": \"lead\", \"text\": \"done; next:"
              " legion-tool message_board.wait\"}'")
    spawn = "legion-tool spawn.spawn --json '{\"prompt\": \"work, then message_board.wait\"}'"
    sessions = {
        "lead": pi_entries(
            ("call", 10, 1000, 50, [  # 10 + 5 s; two concurrent tools: union [11, 15] = 4 s
                ("a", "cat x", "x", 13, 2000),
                ("b", spawn, '{"name": "worker", "created": true}', 15, 3000)]),
            # idle 15..19 is free; the prompt carries the notice (worker at 17: 34.5 s) and the
            # report (worker at 18.6: 40.6 s)
            ("user", 19, ("done\n\nNew for you since your last round: worker mentioned you"
                          " in thread 7. Read them if useful.")),
            ("call", 20, 1200, 10, []),  # only the 200 new prompt tokens: 2 + 1 s
            ("compaction", 30, 1100, 100),  # charged in full: 11 + 10 s
            ("call", 31, 300, 0, [])),  # the rewritten context in full: 3 s
        "worker": pi_entries(  # from lead's 19 s at the spawn
            ("call", 16, 500, 100, [("c", "cat y", "y", 17, 500)]),  # 5 + 10 + 0.5 s
            ("call", 18, 600, 50, [("r", report, "{}", 18.6, 100)])),  # 1 + 5 + 0.1 s
        "peer": pi_entries(("call", 5, 100, 10, [  # 1 + 1 s, a 0.5 s read, a free wait
            ("r", "legion-tool message_board.read", json.dumps({"messages": [msg]}), 18, 500),
            ("w", "legion-tool message_board.wait", "{}", 50, 32000)])),
    }
    events = jsonl(tmp_path / "worker.events.jsonl", [  # legion's own log names the parent
        {"type": "custom", "customType": "session_started", "timestamp": at(15.5),
         "data": {"parent": "lead"}}])
    summaries = [latency.summarize(name, "pi", jsonl(tmp_path / name / "s.jsonl", e).parent,
                                   PI_GLOB) for name, e in sessions.items()]
    summaries[1][0]["parent"] = latency.parent_of(events)
    assert summaries[1][0] == {"format": latency.FORMAT, "agent": "worker", "harness": "pi",
                               "parent": "lead", "skipped": 0, "sources": {"s.jsonl": 975},
                               "replay_version": latency.REPLAY_VERSION}
    derived = latency.derive(summaries, latency.Board(board), prefill_rate=100, decode_rate=10)
    assert derived["agents"] == {"lead": 67.6, "peer": 34.5, "worker": 40.6}
    assert (derived["latency_s"], derived["critical_agent"]) == (67.6, "lead")
    # the summary is the whole input: read back from its file, streamed in any order (reports
    # and spawns resolve at the end), the same answer
    again = ([json.loads(line) for line in latency.dumps(s).splitlines()] for s in reversed(summaries))
    assert latency.derive(again, latency.Board(board), 100, 10) == derived


def test_a_spawn_without_its_result_adds_the_parents_clock():
    """No spawn result names the child, or the result comes after the child began: it starts at
    its parent's clock just before its first event, so parent 10 s + child 15 s (c), and 10 s +
    20 s while the spawn's 60 s command still ran (d). Rates must be positive, and the format
    known."""
    def head(agent, parent=None):
        return {"format": latency.FORMAT, "agent": agent, "harness": "pi", "parent": parent,
                "skipped": 0}
    summaries = [[head("p"), {"type": "call", "ts": T0 + 1, "new": 0, "out": 500},
                  {"type": "tool", "ts": T0 + 62, "start": T0 + 2},
                  {"type": "spawned", "ts": T0 + 62, "child": "d"}],
                 [head("c", "p"), {"type": "call", "ts": T0 + 5, "new": 0, "out": 750}],
                 [head("d", "p"), {"type": "call", "ts": T0 + 41, "new": 0, "out": 1000}]]
    assert latency.derive(summaries)["agents"] == {"c": 25.0, "d": 30.0, "p": 70.0}
    with pytest.raises(ValueError):
        latency.derive(summaries, decode_rate=0)
    with pytest.raises(ValueError, match="format"):
        latency.derive([[{**head("p"), "format": "legion-latency/2"}]])


def test_codex_and_claude_code_sessions_map_to_the_summary(tmp_path):
    """Codex: token_count per call (input includes cached), tools from call to output, a
    compaction marker. Claude Code: a call split over two entries counted once, a resumed
    session's repeated history ignored, a blocked board wait free, a Task subagent's calls
    charged in their own context and its tools as the agent's (3..12 s), the Task tool's time
    (3..14 s) not, and its prompt no prompt of the agent."""
    def item(t, payload, kind="response_item"):
        return {"timestamp": at(t), "type": kind, "payload": payload}

    def count(t, total, prompt, output):
        return item(t, {"type": "token_count", "info": {"total_token_usage": {"t": total},
                        "last_token_usage": {"input_tokens": prompt, "cached_input_tokens": 1,
                                             "output_tokens": output}}}, "event_msg")
    jsonl(tmp_path / "codex/2026/12/01/rollout-1.jsonl", [
        item(0, {"type": "message", "role": "user", "content": [{"type": "input_text",
                                                                 "text": "Go."}]}),
        item(1, {"type": "function_call", "call_id": "c1", "name": "shell",
                 "arguments": '{"command": ["ls"]}'}),
        count(1, 1, 400, 20), count(1.5, 1, 400, 20),  # a repeated count is no new call
        item(3, {"type": "function_call_output", "call_id": "c1", "output": "a b"}),
        item(4, {"type": "compacted", "message": "summary"}, "compacted"),
        count(5, 2, 100, 5)])
    summary = latency.summarize("a", "codex", tmp_path / "codex", "**/rollout-*.jsonl")
    assert [(r["ts"] - T0, r["type"], r.get("new"), r.get("out"), r.get("start"))
            for r in summary[1:]] == [
        (0, "prompt", None, None, None), (1, "call", 400, 20, None),
        (3, "tool", None, None, T0 + 1), (5, "call", 100, 5, None)]

    usage = {"input_tokens": 3, "cache_read_input_tokens": 290, "cache_creation_input_tokens": 7}
    history = [
        {"type": "user", "timestamp": at(0), "message": {"role": "user", "content": "Go."}},
        {"type": "assistant", "timestamp": at(2), "message": {
            "id": "m1", "usage": usage | {"output_tokens": 1},
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                         "input": {"command": "legion-tool message_board.wait"}}]}},
        {"type": "assistant", "timestamp": at(3), "message": {
            "id": "m1", "usage": usage | {"output_tokens": 40},
            "content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                        {"type": "tool_use", "id": "t3", "name": "Task", "input": {}}]}},
        {"type": "user", "timestamp": at(4), "isSidechain": True, "message": {
            "role": "user", "content": "Find it."}},
        {"type": "assistant", "timestamp": at(5), "isSidechain": True, "message": {
            "id": "m9", "usage": usage | {"output_tokens": 9},
            "content": [{"type": "tool_use", "id": "s1", "name": "Bash", "input": {}}]}},
        {"type": "user", "timestamp": at(9), "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t2", "content": "x"},
            {"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]}},
        {"type": "user", "timestamp": at(12), "isSidechain": True, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "s1", "content": "z"}]}},
        {"type": "user", "timestamp": at(14), "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t3", "content": "y"}]}},
        {"type": "system", "subtype": "compact_boundary", "timestamp": at(15)}]
    root = tmp_path / "claude"
    jsonl(root / "projects/-app/s1.jsonl", history)
    jsonl(root / "projects/-app/s2.jsonl", history)  # a resumed session repeats it
    summary = latency.summarize("b", "claude-code", root, "projects/**/*.jsonl")
    assert [(r["ts"] - T0, r["type"], r.get("new"), r.get("out"), r.get("start"))
            for r in summary[1:]] == [
        (0, "prompt", None, None, None), (0, "prompt", None, None, None),
        (2, "call", 300, 40, None), (5, "call", 300, 9, None), (12, "tool", None, None, T0 + 3)]


def test_codex_counts_output_only_calls_without_totals_and_pairs_local_shell(tmp_path):
    def item(t, payload, kind="response_item"):
        return {"timestamp": at(t), "type": kind, "payload": payload}

    def count(t, output):
        return item(t, {"type": "token_count", "info": {
            "last_token_usage": {"input_tokens": 0, "output_tokens": output}}}, "event_msg")

    session = jsonl(tmp_path / "rollout-1.jsonl", [
        item(1, {"type": "local_shell_call", "id": "c1",
                 "action": {"command": ["legion-tool", "message_board.post"]}}),
        item(2, {"type": "local_shell_call_output", "id": "c1", "output": '{"id":7,"channel_id":1,"seq":1}'}),
        count(3, 20), count(4, 5),
        item(5, {"type": "local_shell_call", "id": "wait",
                 "action": {"command": ["legion-tool", "message_board.wait"]}}),
        item(15, {"type": "local_shell_call_output", "id": "wait", "output": "{}"}),
        item(20, {"type": "function_call", "call_id": "wait-json", "name": "shell",
                  "arguments": json.dumps({"command": ["legion-tool", "message_board.wait"]})}),
        item(30, {"type": "function_call_output", "call_id": "wait-json", "output": "{}"}),
    ])
    summary = latency.summarize("a", "codex", session.parent, "*.jsonl")
    assert [(r["ts"] - T0, r["type"]) for r in summary[1:]] == [
        (1, "call"), (2, "tool"), (2, "posted"), (2, "seen"), (4, "call")]
    result = latency.derive([summary], decode_rate=1)
    assert result["call_output_tokens"] == {"a": 25}
    assert result["latency_s"] == 26


def test_chained_board_post_keeps_peer_reads(tmp_path):
    session = jsonl(tmp_path / 's.jsonl', pi_entries(
        ('call', 1, 0, 1, [('c', 'legion-tool message_board.post && legion-tool message_board.read',
                            '{"id":8,"channel_id":1,"seq":2}\n{"id":7,"channel_id":1,"seq":1}\n#7 done',
                            2, 0)])))
    b = latency.summarize('b', 'pi', session.parent, PI_GLOB)
    assert next(r for r in b if r.get('type') == 'seen')['ids'] == [7, 8]
    board = jsonl(tmp_path / 'board.jsonl', [
        {'message': {'id': mid, 'sender': {'external_id': who}, 'created_at': T0 + 1}}
        for mid, who in [(7, 'a'), (8, 'b')]])
    a = [{'format': latency.FORMAT, 'agent': 'a'}, {'type': 'call', 'ts': T0 + 8, 'new': 0, 'out': 6},
         {'type': 'posted', 'ts': T0 + 9, 'ids': [7]}]
    assert latency.derive([b, a], latency.Board(board), decode_rate=1)['agents']['b'] == 6


def test_legacy_coalesced_notices_include_all_lines_and_hidden_senders(tmp_path):
    board = jsonl(tmp_path / "board.jsonl", [
        {"message": {"id": i, "sender": {"external_id": sender},
                     "thread_id": thread, "created_at": T0 + 1}}
        for i, sender, thread in [(1, "b", 11), (2, "c", 12), (3, "d", 12)]
    ])
    notice = "New for you since your last round: "
    session = jsonl(tmp_path / "a/s.jsonl", pi_entries(
        ("user", 2, f"go\n\n{notice}b mentioned you in thread 11\n\n{notice}c, +1 more in thread 12"),
        ("call", 3, 0, 1, [])))
    a = latency.summarize("a", "pi", session.parent, PI_GLOB)
    others = [[{"format": latency.FORMAT, "agent": name},
               {"type": "call", "ts": T0 + 1, "new": 0, "out": out}]
              for name, out in [("b", 5), ("c", 2), ("d", 7)]]
    assert len(a[1]["notices"]) == 2
    assert latency.derive([a, *others], latency.Board(board), decode_rate=1)["agents"]["a"] == 8
    a[1]["notices"].pop()  # the first notice contributes independently
    assert latency.derive([a, *others], latency.Board(board), decode_rate=1)["agents"]["a"] == 6


def test_export_marks_output_tokens_with_no_session_calls_incomplete(tmp_path):
    bucket = tmp_path / "bucket"
    trial = bucket / "agent/a/harness/results/t1"
    trial_result(trial, "t1")
    data = json.loads((trial / "result.json").read_text())
    data["agent_result"] = {"n_input_tokens": 100, "n_output_tokens": 5000}
    (trial / "result.json").write_text(json.dumps(data))
    jsonl(bucket / "agent/a/harness/sessions/s.jsonl", [{"type": "session", "id": "s"}])
    out = tmp_path / "out"
    row, = export.export([export.Source("run", bucket=bucket)], out, export.Secrets(shell=False))
    assert row["tokens"]["output"] == 5000
    assert not row["latency_complete"] and not row["agent_latency_complete"]
    meta = json.loads((out / "run/latency.json").read_text())
    assert meta["incomplete_agents"] == ["a"]


def test_unreadable_lines_and_rows_are_skipped_and_counted(tmp_path):
    """A bad timestamp, field or line in a session, and a bad board row, are skipped and counted:
    the rest still counts."""
    good = pi_entries(("call", 1, 15000, 50, [("a", "ls", "x", 2, 1000)]))  # 1 + 1 + 1 s
    bad = ['{"type": "message", "timestamp": "nope", "message": {}}', "not json", "[1]",
           {"type": "message", "timestamp": at(3), "message": {
               "role": "assistant", "usage": {"input": "n/a", "output": 5}}},
           {"type": "message", "timestamp": at(3), "message": {
               "role": "toolResult", "toolCallId": "a", "durationMs": "x", "content": 5}},
           {"type": "message", "timestamp": at(3), "message": ["a list"]}]
    session = jsonl(tmp_path / "a" / "s.jsonl", good + bad)
    board = jsonl(tmp_path / "board.jsonl", ["{", {"message": {"id": 1}}, {"no": "message"}])
    summary = latency.summarize("a", "pi", session.parent, PI_GLOB)
    assert summary[0]["skipped"] == len(bad)
    index = latency.Board(board)
    assert index.skipped == 3 and latency.derive([summary], index)["agents"] == {"a": 3.0}


def test_a_large_run_summarizes_in_bounded_memory(tmp_path):
    """30 MB of session: pass 1 keeps no text (a few MB at most); 1,000 notice prompts resolve
    against a 10,000-message board; many agents go through a process pool, same summaries."""
    import tracemalloc
    text = "x" * 30_000
    entries = []
    for n in range(1000):
        entries += pi_entries(("call", n, 1000 + n, 10, [(f"t{n}", "cat f", text, n + 0.5, 100)]),
                              ("user", n + 0.7, ("go\n\nNew for you since your last round: "
                                                f"b mentioned you in thread {n % 50}.")))
    jsonl(tmp_path / "a" / "s.jsonl", entries)
    board = jsonl(tmp_path / "board.jsonl", [
        {"channel_id": 1, "message": {"id": i, "sender": {"external_id": "ab"[i % 2]},
                                      "thread_id": i % 50, "created_at": T0 + i / 10}}
        for i in range(1, 10_001)])
    tracemalloc.start()
    summary = latency.summarize("a", "pi", tmp_path / "a", PI_GLOB)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    b = [{**summary[0], "agent": "b"}, {"type": "call", "ts": T0 + 500, "new": 0, "out": 50_000}]
    derived = latency.derive([summary, b], latency.Board(board))
    assert peak < 20_000_000
    assert derived["agents"]["a"] > derived["agents"]["b"] == 1000  # a caught up with b's posts
    jobs = [(f"a{n}", "pi", tmp_path / "a", PI_GLOB) for n in range(latency.POOL_MIN)]
    assert [s[1:] for s in latency.summarize_all(jobs)] == [summary[1:]] * latency.POOL_MIN


def test_an_unreadable_session_or_board_never_stops_the_export(run, tmp_path, monkeypatch):
    with (run / "agent/agent-001/harness/sessions/2026-11-30_s1.jsonl").open("a") as f:
        f.write('not json\n{"type": "message", "timestamp": "nope"}\n')
    with (run / "_workers/w0/resources/message_board/board.jsonl").open("a") as f:
        f.write("{\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(out)])
    assert res.exit_code == 0, res.output
    derived = json.loads((out / RUN / "latency.json").read_text())
    assert derived["latency_s"] == 3.101 and derived["skipped"] == {
        "agent-001": 2, "board.jsonl": 1}

    def broken(*args):
        raise OSError("disk gone")
    monkeypatch.setattr(latency, "derive", broken)  # any other failure: no latency, still a job
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(tmp_path / "o3")])
    assert res.exit_code == 0, res.output
    assert json.loads((tmp_path / "o3" / RUN / "latency.json").read_text()) == {
        "latency_s": None, "error": "OSError: disk gone"}
    rows = [json.loads(line) for line in (tmp_path / "o3/index.jsonl").read_text().splitlines()]
    assert {r["latency_s"] for r in rows} == {None}


def test_the_workers_record_matches_reading_the_sessions_and_export_prefers_it(run, tmp_path):
    """A Recorder fed burst by burst (a line half written at one update, a file that shrank, a
    Claude Code file that repeats another's history) gives the summary that reading the
    finished sessions gives. The export reads a record that still matches the sessions, and
    reads the sessions when they changed after it."""
    lines = [json.dumps(e) + "\n" for e in pi_entries(
        ("call", 1, 1000, 50, [("a", "cat x", "x", 3, 2000)]), ("user", 4, "Next."),
        ("call", 5, 1300, 20, []), ("compaction", 6, 1200, 60), ("call", 7, 400, 5, []))]
    session = tmp_path / "home" / "sessions" / "s.jsonl"
    write(session, "".join(lines[:2]) + lines[2][:10])  # the turn's last line is being written
    recorder = latency.Recorder("a", "pi", session.parent, PI_GLOB)
    recorder.update()
    write(session, "".join(lines))
    record = recorder.update()
    assert record == latency.summarize("a", "pi", session.parent, PI_GLOB)
    write(session.parent.parent / latency.RECORD, latency.dumps(record))
    assert latency.recorded(session.parent.parent, PI_GLOB) == record
    with session.open("a") as f:
        f.write(lines[-1])  # sessions that grew after the record
    assert latency.recorded(session.parent.parent, PI_GLOB) is None
    write(session, "".join(lines[:2]))  # one that shrank (a cut download): read over
    assert recorder.update() == latency.summarize("a", "pi", session.parent, PI_GLOB)
    write(session, "".join(lines) + lines[0][:-1])  # a last line without its newline: counted
    assert latency.summarize("a", "pi", session.parent, PI_GLOB)[0]["skipped"] == 1

    def call(t, mid, prompt):
        return {"type": "assistant", "timestamp": at(t), "message": {
            "id": mid, "usage": {"input_tokens": prompt, "output_tokens": 1}, "content": []}}
    root = tmp_path / "claude"  # Claude Code resumed into a new file, named to sort first, that
    jsonl(root / "s1.jsonl", [call(1, "m1", 100_000)])  # repeats the history: one conversation
    recorder = latency.Recorder("b", "claude-code", root, PI_GLOB)
    recorder.update()
    jsonl(root / "0-resumed.jsonl", [call(1, "m1", 100_000), call(2, "m2", 101_000)])
    record = recorder.update()
    assert record == latency.summarize("b", "claude-code", root, PI_GLOB)
    assert [r["new"] for r in record[1:]] == [100_000, 1000]

    home = run / "agent" / "agent-001" / "harness"
    record = latency.summarize("agent-001", "pi", home / "sessions", PI_GLOB)
    record[1:] = [{"type": "call", "ts": T0, "new": 0, "out": 500}]  # 10 s: not the sessions'
    write(home / latency.RECORD, latency.dumps(record))
    out = tmp_path / "out"
    assert CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(out)]).exit_code == 0
    assert json.loads((out / RUN / "latency.json").read_text())["agents"]["agent-001"] == 10.0


def test_index_token_snapshots_across_trials_and_final(tmp_path, monkeypatch):
    run = tmp_path / 'slurm'
    write(run / 'experiment/spec.yaml', """name: r
model: m
task:
  repo: ns/t
  selector: y
compute: slurm
naming: words
agents:
  count: 1
""")
    first = run / 'results/r/agent-001/trials/r-agent-001-t1'
    trial_result(first, 'r-agent-001-t1')
    data = json.loads((first / 'result.json').read_text())
    data['agent_result'] = {'n_input_tokens': 8, 'n_output_tokens': 2, 'n_cache_tokens': 3}
    write(first / 'result.json', json.dumps(data))
    bucket = tmp_path / 'bucket'
    home = bucket / 'agent/agent-001'
    second = home / 'harness/results/r-agent-001-t2'
    trial_result(second, 'r-agent-001-t2')
    data = json.loads((second / 'result.json').read_text())
    data['agent_result'] = {'n_input_tokens': 5, 'n_output_tokens': 3, 'n_cache_tokens': 1}
    write(second / 'result.json', json.dumps(data))
    usage = {'input': 10, 'output': 9, 'cache_read': 4, 'cache_write': 2, 'reasoning': 3}
    events = [{'type': 'custom', 'customType': 'turn_ended', 'id': 'a', 'data': {
        'total_tokens': {'m': {**usage, 'output': 5}}}},
        {'type': 'custom', 'customType': 'turn_ended', 'id': 'b', 'data': {
            'total_tokens': {'m': usage}, 'reason': 'final'}}]
    write(home / 'sessions/agent-001.jsonl', ''.join(json.dumps(e) + '\n' for e in events))

    # Fake only the remote bucket; the run's run.env names it, so the CLI reads its bucket side.
    write(run / 'run.env', 'BUCKET_ID=ns/test\n')
    class Bucket:
        prefix = ''
        def __init__(self, url, token=None):
            assert url == 'hf://buckets/ns/test'
        def fetch(self, name, cache, *, threads=None, keep=()):
            return export.Source(name, bucket=bucket)
    monkeypatch.setattr(export, 'Bucket', Bucket)
    out = tmp_path / 'exported'
    res = CliRunner().invoke(cli.app, ['export', str(run), '--output_dir', str(out)])
    assert res.exit_code == 0, res.output
    rows = [json.loads(x) for x in (out / 'index.jsonl').read_text().splitlines()]
    assert len(rows) == 2
    assert [row['trial_tokens']['output'] for row in rows] == [2, 3]
    assert all(row['agent_tokens']['output'] == 9 and row['tokens']['output'] == 9 for row in rows)
    assert all(row['agent_tokens']['total_input'] == 16 for row in rows)

    # Without events, fallback includes the bucket-only second Trial.
    (home / 'sessions/agent-001.jsonl').unlink()
    fallback = tmp_path / 'fallback'
    res = CliRunner().invoke(cli.app, ['export', str(run), '--output_dir', str(fallback)])
    assert res.exit_code == 0, res.output
    row = json.loads((fallback / 'index.jsonl').read_text().splitlines()[0])
    assert row['agent_tokens']['output'] == 5 and row['tokens']['output'] == 5

    # A planned agent with no directory makes the run total unknown.
    spec = (run / 'experiment/spec.yaml').read_text().replace('count: 1', 'count: 2')
    write(run / 'experiment/spec.yaml', spec)
    missing = tmp_path / 'missing'
    res = CliRunner().invoke(cli.app, ['export', str(run), '--output_dir', str(missing)])
    assert res.exit_code == 0, res.output
    assert json.loads((missing / 'index.jsonl').read_text().splitlines()[0])['tokens'] is None


def fake_hub(monkeypatch) -> tuple[dict, list, list]:
    """The Hub, faked: who HF_TOKEN is, and buckets whose fetch records the URL. Returns the
    fetched run -> bucket URL, the clients made and the whoami calls."""
    fetched, clients, accounts = {}, [], []

    class Hub:
        def __init__(self, token=None):
            pass

        def whoami(self):
            accounts.append("me")
            return {"name": "me"}

    class Bucket:
        def __init__(self, url, token=None):
            self.url = url
            clients.append(url)

        def fetch(self, name, cache, *, threads=None, keep=()):
            fetched[name] = self.url
            return export.Source(name)

    monkeypatch.setattr(export, "HfApi", Hub)
    monkeypatch.setattr(export, "Bucket", Bucket)
    return fetched, clients, accounts


def test_slurm_runs_read_their_bucket_from_run_env_then_cluster_env(sweep, tmp_path, monkeypatch):
    """A spec without bucket_id: each attempt's BUCKET_ID comes from its run.env, else its
    cluster.env (run.env wins), a bare name qualified by the spec's namespace, else HF_TOKEN's
    account; an attempt without one is exported offline. One client per bucket."""
    c1, c2 = sweep / "c1/sweep-abc-c1-r0", sweep / "c2/sweep-abc-c2-r0"
    write(c1 / "cluster.env", "BUCKET_ID=ns/cluster\n")
    with (c1 / "run.env").open("a") as f:
        f.write("BUCKET_ID=run  # bare\n")
    spec = c1 / "experiment/spec.yaml"
    spec.write_text(spec.read_text() + "namespace: on\n")  # a string, not YAML 1.1's true
    write(c2 / "cluster.env", "export BUCKET_ID=cluster\n")  # no spec: the account's
    fetched, clients, accounts = fake_hub(monkeypatch)
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert fetched == {"sweep-abc-c1-r0": "hf://buckets/on/run",
                       "sweep-abc-c2-r0": "hf://buckets/me/cluster"}  # c3 names none
    assert sorted(clients) == ["hf://buckets/me/cluster", "hf://buckets/on/run"]
    assert accounts == ["me"]
    assert "3 runs" in res.output


def test_slurm_runs_read_their_bucket_from_their_staged_spec(sweep, tmp_path, monkeypatch):
    """The staged spec's bucket_id is the run's bucket, before BUCKET_ID: a YAML profile's
    literal ID with no BUCKET_ID anywhere, a bare one with the spec's namespace, and a
    `${BUCKET_ID:-}` filled from cluster.env then run.env (run.env wins)."""
    runs = [sweep / f"c{n}/sweep-abc-c{n}-r0" for n in (1, 2, 3)]
    spec = runs[0] / "experiment/spec.yaml"
    spec.write_text(spec.read_text() + "bucket_id: ns/bucket\n")  # a YAML profile's
    write(runs[1] / "experiment/spec.yaml", "name: r\nbucket_id: my-runs\nnamespace: on\n")
    write(runs[1] / "cluster.env", "BUCKET_ID=ns/other\n")  # the spec's wins
    write(runs[2] / "experiment/spec.yaml", 'name: r\nbucket_id: "${BUCKET_ID:-}"\n')
    write(runs[2] / "cluster.env", "BUCKET_ID=ns/cluster\n")
    write(runs[2] / "run.env", "BUCKET_ID=ns/run\n")
    fetched, clients, accounts = fake_hub(monkeypatch)
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert fetched == {"sweep-abc-c1-r0": "hf://buckets/ns/bucket",
                       "sweep-abc-c2-r0": "hf://buckets/on/my-runs",
                       "sweep-abc-c3-r0": "hf://buckets/ns/run"}
    assert sorted(clients) == sorted(fetched.values())
    assert accounts == [] and "3 runs" in res.output


def test_a_slurm_run_with_a_bucket_is_described_by_its_controllers_checkpoint(sweep, tmp_path,
                                                                             monkeypatch):
    """A Slurm controller pushes its state to <bucket>/controller/<run>: the export reads the
    compiled spec there, with what the apply pinned (the Hub's sampling defaults), not the staged
    spec compiled offline."""
    from legion import tracker

    run = sweep / "c1/sweep-abc-c1-r0"
    write(run / "experiment/spec.yaml", SPEC.format(name="r", extra="mode: serial\n", problem="p1")
          + "bucket_id: ns/bucket\ninference:\n  urls: [http://gpu:8000/v1]\n  revision: v1.0\n")
    (source,) = [s for s in export.local_sources(sweep) if s.name == "sweep-abc-c1-r0"]
    offline, origin = tracker.compiled(source)
    assert origin == "experiment/spec.yaml" and "temperature" not in offline["types"]["agent"]["resolved_model"]
    checkpoint = json.loads(json.dumps(offline))
    checkpoint["types"]["agent"]["resolved_model"]["temperature"] = 0.6  # as the apply pinned it
    fake_hub(monkeypatch)
    monkeypatch.setattr(export.Bucket, "fetch", lambda self, name, cache, *, threads=None, keep=():
                        export.Source(name, spec=checkpoint))
    export.fetch_bucket_sides([source], tmp_path / "cache")
    spec, origin = tracker.compiled(source)
    assert origin == "checkpoint"
    parts, config = tracker.describe(spec, 1)
    assert (parts[2], config["revision"], config["temperature"]) == ("v1.0", "v1.0", 0.6)


@pytest.mark.parametrize(("spec", "message"), [
    ('bucket_id: "${MY_BUCKET}"\n', "MY_BUCKET; set them in the run's run.env"),
    ('bucket_id: "${BUCKET_ID}"\n', "BUCKET_ID; set them in the run's run.env"),
    ("bucket_id: [ns, b]\n", "bucket_id: not a string"),
    ('bucket_id: runs\nnamespace: "${NS}"\n', "namespace: unset variables without a default: NS"),
])
def test_a_staged_bucket_id_that_cannot_be_filled_fails_the_export(sweep, tmp_path, monkeypatch,
                                                                   spec, message):
    """Never an export without the run's bucket side: the spec names a bucket this cannot fill."""
    run = sweep / "c1/sweep-abc-c1-r0"
    write(run / "experiment/spec.yaml", "name: r\n" + spec)
    fetched, _, _ = fake_hub(monkeypatch)
    res = CliRunner().invoke(cli.app, ["export", str(sweep), "--output_dir", str(tmp_path / "out")])
    assert res.exit_code != 0 and "experiment/spec.yaml" in res.output, res.output
    assert message in " ".join(res.output.split()) and not fetched


@pytest.mark.parametrize(("spec", "message"), [
    ('bucket_id: "${MISSING}"\n', "unset variables without a default: MISSING"),  # run_bucket's
    ('bucket_id: "${PRIVATE_TOKEN}"\n', "bucket_id must be [namespace/]name"),  # resolving it
])
def test_bucket_discovery_errors_never_show_the_runs_secrets(sweep, tmp_path, monkeypatch, spec,
                                                             message):
    """A run dir named after one of its own run.env secrets, which neither the shell nor a
    --secrets file knows: a bucket discovery error names the run but never that value."""
    value = "run-only-secret!5678"
    run = tmp_path / "runs" / f"run-{value}"
    shutil.copytree(sweep / "c1/sweep-abc-c1-r0", run)
    with (run / "run.env").open("a") as f:
        f.write(f"PRIVATE_TOKEN={value}\n")
    write(run / "experiment/spec.yaml", "name: r\n" + spec)
    fetched, _, _ = fake_hub(monkeypatch)
    res = CliRunner().invoke(cli.app, ["export", str(run), "--output_dir", str(tmp_path / "out")])
    output = " ".join(res.output.split())
    assert res.exit_code != 0 and message in output, res.output
    assert value not in output and "[redacted]" in output and not fetched


def test_local_runs_without_a_bucket_id_stay_offline(sweep, tmp_path, monkeypatch):
    """A local bundle, a Slurm run without BUCKET_ID and one whose spec sets `bucket_id: ""`
    over a BUCKET_ID never reach the Hub."""
    from tests.test_results import local_bundle

    def offline(*args, **kwargs):
        raise AssertionError("reached the Hub")

    monkeypatch.setattr(export, "HfApi", offline)
    monkeypatch.setattr(export, "Bucket", offline)
    spec = sweep / "c1/sweep-abc-c1-r0/experiment/spec.yaml"
    spec.write_text(spec.read_text() + 'bucket_id: ""\n')
    write(spec.parent.parent / "cluster.env", "BUCKET_ID=ns/cluster\n")
    bundle = local_bundle(tmp_path / "local", [(1, ["a", "b"], "drained")], workers={"w0": 0})
    res = CliRunner().invoke(cli.app, ["export", str(bundle), str(sweep),
                                       "--output_dir", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert "4 runs" in res.output


def test_export_rejects_symlinked_events_directory(sweep, tmp_path):
    run = sweep / 'c1/sweep-abc-c1-r0'
    outside = tmp_path / 'outside-events'
    outside.mkdir()
    (run / 'events').symlink_to(outside, target_is_directory=True)
    res = CliRunner().invoke(cli.app, ['export', str(run), '--output_dir', str(tmp_path / 'out')])
    assert res.exit_code != 0 and 'symlink' in res.output


def test_unlabelled_codex_replays_from_pi_session_path(tmp_path):
    bucket = tmp_path / "codex-bucket"
    home = bucket / "agent" / "scout" / "harness"
    trial = "codex-bucket-scout-t1"
    trial_result(home / "results" / trial, trial)
    sessions = home / "sessions"
    rollout = "2026/12/01/rollout-1.jsonl"
    jsonl(sessions / rollout, [
        {"type": "event_msg", "timestamp": at(1), "payload": {
            "type": "token_count", "info": {"last_token_usage": {
                "input_tokens": 15000, "output_tokens": 50}}}},
    ])
    # A cached Pi replay with no source files cannot hide the Codex evidence.
    cached = latency.Recorder("scout", "pi", sessions, "*.jsonl").update()
    write(home / latency.RECORD, latency.dumps(cached))
    result = latency.summarize("scout", "pi", sessions, "*.jsonl")
    assert result[0]["harness"] == "codex"
    assert set(result[0]["sources"]) == {rollout}
    source = export.Source(name="codex-bucket", bucket=bucket)
    out = tmp_path / "out"
    export.export([source], out, export.Secrets(shell=False))
    job = out / "codex-bucket"
    assert json.loads((job / "latency.json").read_text())["latency_s"] == 2
    assert latency.read_summaries(job / latency.RECORD)[0][0]["sources"] == result[0]["sources"]
    assert (job / trial / "agent/pi/sessions" / rollout).is_file()


def test_export_keeps_bundle_pinned_task_and_board_at_job_root(run, tmp_path):
    worker = run / "_workers" / "w"
    repo = tmp_path / "repo"
    git("init", "-qb", "main", str(repo))
    git("-C", str(repo), "-c", "user.name=Legion", "-c", "user.email=author@legion.invalid",
        "commit", "--allow-empty", "-qm", "Seed")
    resource = worker / "resources" / "local_repo"
    resource.mkdir(parents=True, exist_ok=True)
    bundle = resource / "repository.bundle"
    git("-C", str(repo), "bundle", "create", str(bundle), "main")
    manifest = {"dataset": "math", "task": {"git_commit_id": "a" * 40}, "registry_commit": "b" * 40}
    write(resource / "task.json", json.dumps(manifest))
    write(resource / "repository.json", '{"pushes":[]}')
    write(resource / "commit.json", '{"branch":"main"}')
    source = export.Source(name=run.name, bucket=run)
    out = tmp_path / "out"
    export.export([source], out, export.Secrets(shell=False))
    job = out / run.name
    assert (job / "local_repo" / bundle.name).read_bytes() == bundle.read_bytes()
    assert json.loads((job / "snapshot-task.json").read_text())["manifest"] == manifest
    assert json.loads((job / "local_repo/repository.json").read_text()) == {"pushes": []}
    assert json.loads((job / "local_repo/commit.json").read_text()) == {"branch": "main"}
    messages = [r["message"] for r in map(json.loads, (job / "board.jsonl").read_text().splitlines())]
    assert messages

    # A clean tip can still contain a redactable value in a compressed historic object.
    for message in (KNOWN, "clean tip"):
        git("-C", str(repo), "-c", "user.name=Legion", "-c", "user.email=author@legion.invalid",
            "commit", "--allow-empty", "-qm", message)
    git("-C", str(repo), "bundle", "create", str(bundle), "main")
    target = job / "local_repo" / bundle.name
    previous = target.read_bytes()
    with pytest.raises(ValueError, match="redactable"):
        copy_checked_bundle(bundle, target, redact.Scrubber.of([KNOWN]))
    assert target.read_bytes() == previous
