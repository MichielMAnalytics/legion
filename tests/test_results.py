"""legion.results on run directories written by hand (docs/results.md): the evidence edge cases
a tiny run cannot produce on demand. The tiny runs in test_runs.py cover a real local and Slurm
run end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from legion import cli, results
from legion.results import Outcome

SPEC = """\
name: r
model: m
task:
  repo: https://huggingface.co/datasets/ns/t
  selector: x
compute: slurm
environment:
  backend: podman
naming: consecutive-id
agents:
  count: 2
inference:
  api_key_env: ${KEY_ENV:-INFERENCE_TOKEN}
"""
DONE = {"verifier_result": {"rewards": {"reward": 1.0}}}


def write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc))


def slurm_run(root: Path, trials: dict[str, dict] | None = None) -> Path:
    """A Slurm run dir of swarm `r`: its spec, and one Trial per agent (`DONE` by default)."""
    write(root / "experiment" / "spec.yaml", SPEC)
    for agent, doc in (trials or {"agent-001": DONE, "agent-002": DONE}).items():
        write(root / "results/r" / agent / "trials" / f"r-{agent}-t1" / "result.json", doc)
    return root


def record(folder: Path, worker: str, n: int, agents: list[str], exit: str | None) -> None:
    write(folder / worker / f"{n:032x}.json", {
        "worker": worker, "job_id": str(n), "started_at": f"2026-11-27T10:0{n}:00+00:00",
        "exit": exit, "agents": agents})


def test_spec_errors_never_quote_secrets(tmp_path):
    """A spec check whose message quotes its input (a resolved ${VAR}) is reported by its place
    and kind only, through the API and the CLI."""
    run = slurm_run(tmp_path / "run")
    write(run / "run.env", "KEY_ENV=hf-not-a-name-but-a-token-1234\n")
    r = results.load(run)
    assert r.reasons[0] == "spec: inference.api_key_env: value_error", r.reasons
    out = CliRunner().invoke(cli.app, ["results", str(run)])
    assert out.exit_code == 0 and "api_key_env: value_error" in out.output, out.output
    assert "token-1234" not in r.model_dump_json() + out.output


@pytest.mark.parametrize("step_error, outcome", [
    ("VerifierTimeoutError", Outcome.TIMEOUT), ("RuntimeError", Outcome.HARNESS_ERROR)])
def test_a_failed_step_is_not_completed(tmp_path, step_error, outcome):
    """A multi-step Trial whose later step failed keeps the first step's finite reward and no
    top-level exception: still not a completed result."""
    steps = {**DONE, "step_results": [{"exception_info": None},
                                      {"exception_info": {"exception_type": step_error}}]}
    r = results.load(slurm_run(tmp_path, {"agent-001": DONE, "agent-002": steps}))
    trial = r.agent("agent-002").trials[0]
    assert (trial.outcome, trial.exception_type, trial.reward) == (outcome, step_error, 1.0)
    assert (r.agent("agent-002").outcome, r.agent("agent-002").reward) == (outcome, None)
    assert r.outcome is outcome and r.agent("agent-001").outcome is Outcome.COMPLETED


def test_a_failed_submission_is_not_a_replacement(tmp_path):
    """The controller writes a launch env file before sbatch, also for a submission sbatch
    refused; the records say which launches ran."""
    run = slurm_run(tmp_path)
    for n in (1, 2):  # a refused sbatch, then the job that ran
        write(run / "launch" / f"w0-{n:032x}.env", "WORKER_ID=w0\n")
    record(run / "results/r/_workers", "w0", 2, ["agent-001", "agent-002"], "drained")
    r = results.load(run)
    assert (r.outcome, r.reasons) == (Outcome.COMPLETED, [])
    assert [i.job_id for i in r.workers[0].incarnations] == ["2"]


def test_a_crash_before_an_agent_arrived_is_not_its_own(tmp_path):
    """A local worker that crashed, was relaunched and then took a new agent: the relaunched
    agent is worker_replaced, the new one completed (the records say where each ran)."""
    local_bundle(tmp_path, [(1, ["a"], None), (2, ["a", "b"], "drained")])  # 1: killed
    r = results.load(tmp_path)  # the folder holding the bundle
    assert {a.name: (a.outcome, a.reward) for a in r.agents} == {
        "a": (Outcome.WORKER_REPLACED, 1.0), "b": (Outcome.COMPLETED, 1.0)}
    assert r.reasons == ["a: worker_replaced, worker w0"]


def test_a_worker_without_records_keeps_its_launch_evidence(tmp_path):
    """Records are trusted per worker: one worker's record does not hide another worker's two
    launches when that worker's record writes failed."""
    run = slurm_run(tmp_path)
    write(run / "launch" / f"w0-{1:032x}.env", "WORKER_ID=w0\n")
    record(run / "results/r/_workers", "w0", 1, ["agent-001", "agent-002"], "drained")
    for n in (2, 3):
        write(run / "launch" / f"w1-{n:032x}.env", "WORKER_ID=w1\n")
    r = results.load(run)
    assert (r.outcome, r.reasons) == (
        Outcome.WORKER_REPLACED, ["worker w1: worker_replaced (2 launches), agents unknown"])
    assert [(w.id, len(w.incarnations)) for w in r.workers] == [("w0", 1), ("w1", 2)]


def local_bundle(root: Path, records: list[tuple[int, list[str], str | None]],
                 workers: dict[str, int] | None = None, a_on: str = "w0") -> Path:
    """A local run: agents a (on `a_on`) and b on worker w0, `workers` (id: crashes; w0 crashed
    once by default), w0's `records`, and a completed Trial each."""
    bundle = root / ".legion" / "r-20261127-100000"
    write(bundle / "run.json", {
        "swarm": "r", "started_at": "2026-11-27T10:00:00+00:00",
        "ended_at": "2026-11-27T11:00:00+00:00", "stop_reason": "idle",
        "spec": {"types": {"agent": {"replicas": 2, "harbor": {"config": {"task": {}}}}}},
        "agents": [{"name": "a", "worker": a_on}, {"name": "b", "worker": "w0"}],
        "workers": [{"id": w, "crashes": n} for w, n in (workers or {"w0": 1}).items()]})
    harbor = bundle / "agents" / "_harbor"
    for n, agents, exit in records:
        record(harbor / "_workers", "w0", n, agents, exit)
    for agent in ("a", "b"):
        write(harbor / agent / "trials" / f"r-{agent}-t1" / "result.json", DONE)
    return bundle


def test_a_failed_assignment_record_falls_back_to_the_worker(tmp_path):
    """run.json places b on w0, whose records never name it (the write at its assignment
    failed): b is judged on all of w0's history (a crash, an unclosed record)."""
    local_bundle(tmp_path, [(1, ["a"], None), (2, ["a"], "drained")])
    r = results.load(tmp_path)
    assert {a.name: a.outcome for a in r.agents} == {
        "a": Outcome.WORKER_REPLACED, "b": Outcome.WORKER_REPLACED}


def test_a_placement_without_records_still_counts(tmp_path):
    """a ran on w0 (its record) and is placed on w1 (run.json), which left no record: two
    workers, so its Trial names were reused there."""
    local_bundle(tmp_path, [(1, ["a", "b"], "drained")], workers={"w0": 0, "w1": 0}, a_on="w1")
    r = results.load(tmp_path)
    assert {a.name: (a.workers, a.outcome) for a in r.agents} == {
        "a": (["w0", "w1"], Outcome.WORKER_REPLACED), "b": (["w0"], Outcome.COMPLETED)}


@pytest.mark.parametrize("launches", [0, 3])
@pytest.mark.parametrize("exit, outcome", [("preempted", Outcome.PREEMPTED),
                                           ("drained", Outcome.WORKER_REPLACED)])
def test_a_malformed_record_keeps_its_valid_siblings(tmp_path, launches, exit, outcome):
    """An unreadable incarnation record is a launch nothing is known about: the worker's valid
    records still count (a preemption stays preempted), and with it the worker launched twice.
    Its launch files fill in a launch no record shows (the third). Loading never fails on it."""
    run = slurm_run(tmp_path)
    record(run / "results/r/_workers", "w0", 1, ["agent-001", "agent-002"], exit)
    write(run / "results/r/_workers/w0" / f"{2:032x}.json", {"agents": None})
    for n in range(1, launches + 1):  # the two records' launches, and one without a record
        write(run / "launch" / f"w0-{n:032x}.env", "WORKER_ID=w0\n")
    r = results.load(run)
    assert r.outcome is outcome and {a.outcome for a in r.agents} == {outcome}
    assert [(i.id[-1], i.exit, i.recorded) for i in r.workers[0].incarnations] == [
        ("1", exit, True), ("2", None, False), *([("3", None, False)] if launches else [])]


@pytest.mark.parametrize("receipt, outcome, why", [
    ({"phase": "setup_failed", "note": "legion init failed: bucket"}, Outcome.HARNESS_ERROR,
     "attempt.json: setup_failed (legion init failed: bucket)"),
    ({"phase": "preparing"}, Outcome.UNKNOWN, "attempt.json: preparing")])
def test_an_attempt_with_only_its_receipt(tmp_path, receipt, outcome, why):
    """A sweep attempt that stopped before staging its experiment has only attempt.json: it
    loads, with the receipt's IDs and outcome, and no spec error."""
    run = tmp_path / "sweep-ab12-cell-r1"
    write(run / "attempt.json", receipt | {"run_id": "sweep-ab12-cell", "attempt": 1})
    r = results.load(run)
    assert (r.run_id, r.attempt_id, r.attempt) == ("sweep-ab12-cell", run.name, 1)
    assert (r.outcome, r.reasons) == (outcome, [why, "no agents"])


def test_bare_trial_names_order_by_number(tmp_path):
    """Trial folders named tN (as legion sweep's checks read them) order by N: t10 is after t2."""
    run = slurm_run(tmp_path)
    write(run / "results/r/agent-001/trials/t2/result.json",
          {"exception_info": {"exception_type": "RuntimeError"}})
    write(run / "results/r/agent-001/trials/t10/result.json", DONE)
    r = results.load(run)
    assert [t.name for t in r.agent("agent-001").trials] == ["r-agent-001-t1", "t2", "t10"]
    assert r.outcome is Outcome.COMPLETED


def test_one_local_bundle_wins_over_a_run_dir_layout(tmp_path):
    """A folder with one local bundle is that run, also when it holds experiment/ (a local
    `legion init` dir) or an empty results/."""
    bundle = tmp_path / ".legion" / "r-20261127-100000"
    write(bundle / "run.json", {"swarm": "r", "spec": {"types": {}}, "agents": []})
    write(tmp_path / "experiment" / "spec.yaml", SPEC)
    (tmp_path / "results").mkdir()
    r = results.load(tmp_path)
    assert (r.compute, r.root, r.attempt_id) == ("local", bundle, bundle.name)


def test_the_results_command_needs_no_controller(tmp_path, monkeypatch):
    """An archived run has no controller host file: `legion results` reads it under --run and
    LEGION_RUN_DIR too."""
    run = slurm_run(tmp_path / "archive")
    for argv in (["--run", str(run), "results", str(run)], ["results", str(run)]):
        monkeypatch.setenv("LEGION_RUN_DIR", str(run))
        out = CliRunner().invoke(cli.app, argv)
        assert out.exit_code == 0, out.output
        assert json.loads(out.output)["outcome"] == "completed"


def test_files_named_like_a_run_layout_are_not_a_run(tmp_path):
    """A plain file called `results` or `experiment`, or a folder called attempt.json, is no
    Slurm run directory or sweep attempt."""
    write(tmp_path / "results", "x")
    write(tmp_path / "experiment", "x")
    (tmp_path / "attempt.json").mkdir()
    with pytest.raises(ValueError, match="not a local run bundle"):
        results.load(tmp_path)
