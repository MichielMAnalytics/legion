import json
import os
import shutil
import sys
from pathlib import Path
from subprocess import CompletedProcess, check_output

import httpx
import pytest
from typer.testing import CliRunner

import legion
from legion import client, ops, results, rundir
from legion.cli import app
from legion.controller.preflight import PreflightReport
from legion.harbor import sources
from legion.harbor.results import write_json
from legion.results import Outcome
from legion.specrender import read_env_file
from legion.sweep import Attempt, make_plan

from .harbor import fake_worker
from .test_rundir import FakeBucket


@pytest.fixture
def matrix(tmp_path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "spec.yaml").write_text("""\
name: one-run
compute: slurm
bucket_id: example/sweep
task:
  repo: https://huggingface.co/datasets/example/tasks
  selector: original
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
model: test-model
agents:
  count: 1
inference:
  urls: [http://model.example/v1]
loop:
  prompt: solve
  while:
    until: 30s
    max_rounds: 1
""")
    path = experiment / "sweep.yaml"
    path.write_text("""\
run_timeout: 10s
max_runs: 2
matrix:
  trial:
    a:
      task:
        selector: task-a
    b:
      task:
        selector: task-b
""")
    return path


def _record(root, matrix, phase):
    plan = make_plan(matrix)
    root.mkdir()
    write_json(root / "sweep.json", {"id": "test", "fingerprint": plan.fingerprint})
    cell = plan.cells[0]
    run = root / cell.key / f"sweep-test-{cell.key}-r0"
    run.mkdir(parents=True)
    write_json(run / "attempt.json", Attempt(phase=phase).model_dump())
    return plan, run


def test_plan_resolves_variants_without_creating_run_directories(matrix, tmp_path):
    root = tmp_path / "runs"
    command = ["sweep", str(matrix), "--root", str(root), "--plan"]
    runner = CliRunner()
    first = runner.invoke(app, command)
    second = runner.invoke(app, command)
    assert first.exit_code == second.exit_code == 0, first.output
    assert first.output == second.output
    cells = json.loads(first.output)
    assert [c["selector"] for c in cells] == ["task-a", "task-b"]
    assert all(c["agents"] == 1 and c["revision"] == "a" * 40 for c in cells)
    assert not root.exists()


def test_staging_excludes_designated_secrets_in_linked_directories(matrix, tmp_path):
    tools = tmp_path / "shared-tools"
    tools.mkdir()
    source = tools / "private.env"
    source.write_text("TEST_TOKEN=dummy\n")
    source.chmod(0o600)
    (tools / "lookup.py").write_text("# ordinary tool input\n")
    (matrix.parent / "tools").symlink_to(tools, target_is_directory=True)
    target = tmp_path / "run" / "experiment"
    rundir.copy_experiment(matrix.parent, target, rundir.InitReport(), exclude=source)
    assert (target / "tools" / "lookup.py").is_file()
    assert not (target / "tools" / source.name).exists()


@pytest.mark.parametrize("kind", ["linked_folder", "absolute_prompt"])
def test_resume_refuses_changed_file_dependencies(matrix, tmp_path, kind):
    spec = matrix.parent / "spec.yaml"
    if kind == "linked_folder":
        external = tmp_path / "shared-tools"
        external.mkdir()
        (matrix.parent / "tools").symlink_to(external, target_is_directory=True)
        spec.write_text(f"{spec.read_text()}tools_dir: tools\n")
        dependency = external / "lookup.py"
    else:
        dependency = tmp_path / "instructions.md"
        spec.write_text(spec.read_text().replace("prompt: solve", f"prompt_file: {dependency}"))
    dependency.write_text("initial\n")
    root = tmp_path / "runs"
    old, _ = _record(root, matrix, "completed")
    dependency.write_text("edited\n")
    new = make_plan(matrix)
    assert [cell.key for cell in old.cells] == [cell.key for cell in new.cells]
    assert new.fingerprint != old.fingerprint
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 1
    assert "the sweep inputs changed" in result.output


def test_default_tools_and_resources_affect_fingerprint(matrix, tmp_path):
    package = tmp_path / "installed" / "legion"
    shutil.copytree(Path(legion.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "PYTHONPATH": str(package.parent), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-c", "from legion.cli import app; app()",
               "sweep", str(matrix), "--plan"]
    original = json.loads(check_output(command, env=env))
    for filename in ("tools/message_board.py", "resources/message_board.py"):
        module = package / "harbor" / "builtin" / filename
        with module.open("a") as file:
            file.write("\n# locally changed built-in\n")
        changed = json.loads(check_output(command, env=env))
        assert [cell["cell"] for cell in original] == [cell["cell"] for cell in changed]
        assert original != changed
        original = changed


@pytest.mark.parametrize("dummy", ["example-file-credential", """escaped-quote-'\"-\\-suffix""",
                                   "prefix-file-secret-" + "x" * 120 + "-suffix-file-secret"])
def test_plan_redacts_values_loaded_from_the_secrets_file(matrix, tmp_path, dummy):
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace("inference:", "inference:\n  api_key_env: ${FILE_KEY}"))
    secrets = tmp_path / "secrets.env"
    secrets.write_text(f"FILE_KEY={dummy}\n")
    secrets.chmod(0o600)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--secrets", str(secrets), "--plan"])
    assert result.exit_code == 1
    assert "api_key_env" in result.output
    assert "input_value" not in result.output
    assert dummy[:15] not in result.output
    assert dummy[-14:] not in result.output


def test_unconfirmed_submission_blocks_new_cells_without_submitting(matrix, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    _, run = _record(root, matrix, "launching")

    def slurm(*argv):
        assert argv[0] == "squeue", argv
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 1
    assert "launch outcome unknown" in result.output
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert [(row["status"], row["selected_attempt"]) for row in rows] == [
        ("launching", str(run.relative_to(root))), ("pending", None),
    ]


@pytest.mark.parametrize("scenario", [None, "replaced", "execution", "failed_step", "rollover"])
def test_resume_adopts_existing_swarm_and_keeps_run_evidence(matrix, tmp_path, monkeypatch, scenario):
    root = tmp_path / "runs"
    plan, run = _record(root, matrix, "launching")
    # The other matrix cell is done already and must not be submitted or resumed.
    other = root / plan.cells[1].key / f"sweep-test-{plan.cells[1].key}-r0"
    other.mkdir(parents=True)
    write_json(other / "attempt.json", Attempt(phase="completed").model_dump())
    host = run / "hosts" / "controller.host"
    host.parent.mkdir()
    host.write_text("https://controller.example")
    artifact = run / "results" / run.name / "agent-001" / "trials" / "t1" / "result.json"
    artifact.parent.mkdir(parents=True)
    trial = {"exception_info": None, "verifier_result": {"rewards": {"reward": 0.0}}}
    if scenario == "rollover":
        write_json(artifact, {"exception_info": {"exception_type": "AgentTimeoutError"}})
        artifact = artifact.parents[1] / "t10" / "result.json"
        artifact.parent.mkdir()
    if scenario == "failed_step":
        trial["step_results"] = [{"exception_info": {"exception_type": "AgentTimeoutError"}}]
    write_json(artifact, trial)
    released, ended = False, False

    def http(request):
        nonlocal released
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 123})
        if path == f"/swarms/{run.name}":
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": 1, "pending_prompts": 0,
                "released": {"unsynced": {}} if released else None,
                "types": {"role": {"loop": {"state": "done"}, "replicas": 1, "health": "ok",
                                   "agents_by_state": {"idle": 1}}},
            }})
        if path == "/workers":
            return httpx.Response(200, json=[{
                "id": "worker-1", "job_id": None if released else "555", "agents": ["agent-001"],
                "crashes": 0,
            }])
        if path == f"/swarms/{run.name}/loop":
            reason = "errors" if scenario == "execution" else "max_rounds"
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": reason}}}])
        if path == f"/swarms/{run.name}/pause":
            assert json.loads(request.content)["release"] is True
            released = True
            return httpx.Response(200, json={})
        if path == "/swarms":
            return httpx.Response(200, json=[{"swarm": run.name, "released": released}])
        if path == "/checkpoint":
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        nonlocal ended
        controller = ops._job_name("controller", run)
        stdout = ""
        if argv[0] == "squeue":
            if controller in argv[argv.index("-n") + 1].split(",") and not ended:
                stdout = "RUNNING\n"
        elif argv[0] == "scancel":
            assert controller in argv
            ended = True
        elif argv[0] == "sacct":
            stdout = "worker-1|555|COMPLETED|0:0\n"
            if scenario == "replaced":
                stdout += "worker-1|554|PREEMPTED|0:75\n"
        else:
            pytest.fail(f"unexpected scheduler call {argv}")
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda _: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(http),
    ))
    monkeypatch.setattr(ops, "_slurm", slurm)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    failed = scenario in {"replaced", "execution", "failed_step"}
    assert result.exit_code == int(failed), result.output
    assert released and ended
    row, previous = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    assert len(row["attempts"]) == len(previous["attempts"]) == 1
    assert previous["status"] == "completed"
    assert row["status"] == ("infrastructure_failure" if failed else "completed")
    if failed:
        assert row["artifacts"] is None
    else:
        assert (root / row["artifacts"] / "agent-001" / "trials" / artifact.parent.name
                / "result.json").samefile(artifact)
    # legion.results names the attempt as the row does
    r = results.load(run)
    assert (r.run_id, r.attempt_id, r.attempt) == (row["run_id"], run.name, 0)
    assert row["run_id"] == f"sweep-test-{plan.cells[0].key}"
    assert [a["attempt_id"] for a in row["attempts"]] == [run.name]


def _fake_cluster(monkeypatch, root: Path, *, crash: bool) -> None:
    """A fresh sweep attempt's world, faked where tests cannot reach: the Hub (the task pin, the
    bucket check), the model probe, Slurm (each job up at once) and the run's controller, whose
    swarm runs one agent to a 0 reward at once. `crash`: r0's worker crashes."""
    monkeypatch.setattr(sources, "resolve_task", fake_worker.resolve)
    monkeypatch.setattr(rundir, "bucket_store", lambda url, token: FakeBucket())

    async def preflight(s, secrets, client):
        return PreflightReport(swarm=s.swarm, ok=True, results=[])

    monkeypatch.setattr("legion.controller.preflight.run_preflight", preflight)
    swarms: dict[str, dict] = {}  # what the run's controller holds: name -> {released}
    jobs: set[str] = set()  # live Slurm job names

    def http(request):
        path, parts = request.url.path, request.url.path.split("/")
        name = parts[2] if len(parts) > 2 and parts[1] == "swarms" else None
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True, "process": 1})
        if path == f"/swarms/{name}/preflight":
            return httpx.Response(200, json={"ok": True, "unverified": 0, "results": []})
        if path == f"/swarms/{name}/tools":  # Harbor's built-in tools
            return httpx.Response(200, json={"version": "0" * 16, "tools": []})
        if request.method == "PUT" and path == f"/swarms/{name}":  # created: its worker ran
            swarms[name] = {"released": False}
            trial = Path(root, name.rsplit("-", 2)[1], name, "results", name, "agent-001",
                         "trials", f"{name}-agent-001-t1", "result.json")
            trial.parent.mkdir(parents=True)
            write_json(trial, {"exception_info": None, "verifier_result": {"rewards": {"reward": 0}}})
            return httpx.Response(200, json={})
        if path == f"/swarms/{name}" and name in swarms:
            return httpx.Response(200, json={"spec": {"compute": {"kind": "slurm"}}, "status": {
                "agents_total": 1, "pending_prompts": 0,
                "released": {"unsynced": {}} if swarms[name]["released"] else None,
                "types": {"agent": {"loop": {"state": "done"}, "replicas": 1, "health": "ok",
                                    "agents_by_state": {"idle": 1}}}}})
        if path.startswith("/swarms/") and name not in swarms:
            return httpx.Response(404, json={"detail": "no such swarm"})
        if path == "/workers":
            name = request.url.params["swarm"]
            return httpx.Response(200, json=[{
                "id": "worker-1", "job_id": None if swarms[name]["released"] else "555",
                "agents": ["agent-001"], "crashes": int(crash and name.endswith("-r0"))}])
        if path == f"/swarms/{name}/loop":
            return httpx.Response(200, json=[{"per_agent": {"agent-001": {"done_reason": "max_rounds"}}}])
        if path == f"/swarms/{name}/pause":
            swarms[name]["released"] = True
            return httpx.Response(200, json={})
        if path == "/swarms":
            return httpx.Response(200, json=[{"swarm": n, "released": s["released"]}
                                             for n, s in swarms.items()])
        if path == "/checkpoint":
            return httpx.Response(200, json={"files": 1})
        pytest.fail(f"unexpected controller call {request.method} {path}")

    def slurm(*argv):
        stdout = ""
        if argv[0] == "sbatch":  # the run's controller job: up at once
            jobs.add(argv[argv.index("-J") + 1])
            Path(argv[-1], "hosts", "controller.host").write_text("controller.example:443\n")
            stdout = "123\n"
        elif argv[0] == "squeue" and "-n" in argv:
            stdout = "".join("RUNNING\n" for n in argv[argv.index("-n") + 1].split(",") if n in jobs)
        elif argv[0] == "scancel":
            jobs.difference_update(argv[1:])
        elif argv[0] == "sacct":
            stdout = "worker-1|555|COMPLETED|0:0\n"
        return CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(client, "connect", lambda _: httpx.Client(
        base_url="https://controller.example", transport=httpx.MockTransport(http)))
    monkeypatch.setattr(ops, "_slurm", slurm)


def test_a_fresh_attempt_and_its_retry_agree_with_legion_results(matrix, tmp_path, monkeypatch):
    """A cell from scratch: r0's worker crashes (an infrastructure failure), r1 completes with
    a 0 reward. Each attempt's receipt, its row and `legion.results` give the same run and
    attempt IDs and agree on the outcome, offline, with the spec's ${VLLM_URL} exported."""
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace("urls: [http://model.example/v1]", "urls: ['${VLLM_URL}']"))
    matrix.write_text("infrastructure_retries: 1\nrun_timeout: 10s\nmatrix:\n  trial:\n    a:\n"
                      "      task:\n        selector: task-a\n")
    monkeypatch.setenv("VLLM_URL", "http://model.example/v1")
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=True)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root)])
    assert result.exit_code == 0, result.output
    monkeypatch.delenv("VLLM_URL")  # results read the attempt alone

    [row] = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    runs = [root / a["run"] for a in row["attempts"]]
    assert [a["attempt_id"] for a in row["attempts"]] == [r.name for r in runs]
    assert [r.name.rsplit("-", 1)[1] for r in runs] == ["r0", "r1"]
    expected = [(Outcome.WORKER_LOST, "infrastructure_failure"), (Outcome.COMPLETED, "completed")]
    for n, (run, attempt, (outcome, phase)) in enumerate(zip(runs, row["attempts"], expected,
                                                            strict=True)):
        receipt = json.loads((run / "attempt.json").read_text())
        r = results.load(run)
        assert (receipt["run_id"], receipt["attempt"], receipt["phase"]) == (row["run_id"], n, phase)
        assert (r.run_id, r.attempt_id, r.attempt) == (row["run_id"], attempt["attempt_id"], n)
        assert r.outcome is outcome, r.reasons
        assert (r.task.get("selector"), r.planned_agents) == ("task-a", 1), r.reasons  # offline
        assert "VLLM_URL=http://model.example/v1" in (run / "run.env").read_text().splitlines()
    assert row["status"] == "completed" and results.load(runs[1]).agent("agent-001").reward == 0.0


def test_an_attempt_keeps_shell_values_but_never_secrets(matrix, tmp_path, monkeypatch):
    """The attempt's run.env gets the spec's ${VAR}s this shell set, as bash and legion read
    them back, and no secret from the shell: not a key the spec names (whatever its name, also
    a templated one), a secret-looking name or a --secrets value. Names cluster.env or
    --secrets set keep those values; one run.env cannot hold as written (a line break of any
    kind, a single quote) is left out."""
    shell = {"PLAIN": "plain-value", "SPACED": "a b # c", "QUOTED": "it's", "LINES": "one\ntwo",
             "RETURN": "one\rtwo", "SEPARATOR": "one\u2028two",
             "MY_PROVIDER_BEARER": "bearer-value-1", "EXTRA_API_KEY": "key-value-1",
             "DUPLICATE": "dup-value-1", "FROM_PROFILE": "shell-profile-1",
             "FROM_SECRETS": "shell-secrets-1"}
    spec = matrix.parent / "spec.yaml"
    spec.write_text(spec.read_text().replace(  # the key's name templated, resolved by the plan
        "  urls: [http://model.example/v1]\n",
        "  urls: [http://model.example/v1]\n  api_key_env: ${KEY_VAR:-MY_PROVIDER_BEARER}\n")
        + "workers:\n  env:\n" + "".join(f"    V{i}: '${{{n}}}'\n" for i, n in enumerate(shell)))
    matrix.write_text("matrix:\n  trial:\n    a:\n      task:\n        selector: task-a\n")
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    profile, secrets = tmp_path / "cluster.env", tmp_path / "secrets.env"
    profile.write_text("FROM_PROFILE=profile-value-1\n")
    secrets.write_text("FROM_SECRETS=file-value-1\nOTHER=dup-value-1\n")
    secrets.chmod(0o600)
    root = tmp_path / "runs"
    _fake_cluster(monkeypatch, root, crash=False)
    result = CliRunner().invoke(app, ["sweep", str(matrix), "--root", str(root),
                                      "--profile", str(profile), "--secrets", str(secrets)])
    assert result.exit_code == 0, result.output  # the attempt launched as planned and completed
    [run] = [path.parent for path in root.glob("*/*/attempt.json")]
    text, values = (run / "run.env").read_text(), read_env_file(run / "run.env")
    assert (values["PLAIN"], values["SPACED"], values["FROM_SECRETS"]) == (
        "plain-value", "a b # c", "file-value-1")
    sourced = check_output(["bash", "-c", 'set -a; . "$1"; printf %s "$SPACED"', "-",
                            str(run / "run.env")], text=True)
    assert sourced == "a b # c"
    for value in ("bearer-value-1", "key-value-1", "dup-value-1", "shell-profile-1",
                  "shell-secrets-1", "it's", "one"):
        assert value not in text, value
    assert not {"QUOTED", "LINES", "RETURN", "SEPARATOR", "FROM_PROFILE", "DUPLICATE",
                "MY_PROVIDER_BEARER"} & values.keys()
    assert read_env_file(run / "cluster.env")["FROM_PROFILE"] == "profile-value-1"
