# Adding Harbor tasks

Legion runs tasks from Hugging Face dataset repositories through Harbor. Each agent
gets its own task environment. A shared board or world is configured separately in
the Legion spec.

When configuring an agent to run the task, follow the
[model sampling guidance](open-models.md#sampling).

## Format references

Use the upstream documentation for the format and Hub conventions:

- [Harbor task format](https://docs.harborframework.com/tasks/overview): task files,
  environment configuration, reference solutions, and verifier rewards.
- [Hub RL environment dataset metadata](https://huggingface.co/docs/hub/datasets-cards#declare-an-rl-environment-dataset):
  the `rl-environment` and `harbor` tags for discoverability and framework compatibility.
- [TRL's Harbor dataset layout](https://huggingface.co/docs/trl/harbor#the-dataset):
  the `tasks/<task_id>/` layout in a Hugging Face dataset repository.

These are shared conventions; the sections below cover selecting and running a
task with Legion. Check compatibility with Legion's pinned Harbor version when using
features from newer upstream documentation.

## Publish a task

Put each self-contained task under `tasks/<task-name>/` in your dataset:

```text
tasks/my-task/
  instruction.md
  task.toml
  environment/
    Dockerfile
  tests/
    test.sh
  solution/           # optional reference solution
```

`instruction.md` explains the task to the agent. `task.toml` defines Harbor's
agent, environment, and verifier settings. The environment contains the task's
runtime; the verifier checks the submission and writes Harbor's reward output.
Use the Harbor task format supported by the version pinned in `pyproject.toml`.

Add a dataset card (`README.md` at the repository root) with this YAML metadata:

```yaml
---
tags:
  - rl-environment
  - harbor
---
```

The tags describe compatibility and help users find the dataset; they do not run
or validate its tasks. Document the task's requirements and license in the card.

Keep required files in the task or its declared image. A task must not depend on
paths from the publishing machine. Build and verify it with Harbor before
publishing, including a known successful submission and an incorrect submission.
Commit the task to the dataset and record the full commit SHA.

## Publish prebuilt task images

[OpenEnv](https://pypi.org/project/openenv/)'s `openenv harbor build-images` (`openenv>=1.0.0,<2`)
publishes task environments to the [Hub container registry](https://huggingface.co/docs/hub/containers).
Install Legion's optional `openenv` extra (`uv sync --extra openenv`, or `pip install -e '.[openenv]'`
in a Legion checkout; `uv tool install 'openenv>=1.0.0,<2'` outside one), and use a Hub token with
write access to the container repository and dataset alongside a local checkout of the Harbor dataset.
For example:

```sh
uv sync --extra openenv
hf auth login --add-to-git-credential
uv run openenv harbor build-images /path/to/dataset-checkout --registry cr.hf.co/your-org/your-images --task my-task --plan
uv run openenv harbor build-images /path/to/dataset-checkout --registry cr.hf.co/your-org/your-images --task my-task --public --builder docker --in-place
uv run openenv harbor build-images /path/to/dataset-checkout --task my-task --verify-only --require-digest-pin
cd /path/to/dataset-checkout
git diff -- tasks/my-task/task.toml
git add tasks/my-task/task.toml
git commit -m 'Pin prebuilt task image'
git push
git rev-parse HEAD
```

Replace the paths, task and lowercase registry namespace and repository with your own.
`hf auth login` saves a token; `HF_TOKEN` can supply it instead. OpenEnv uses that token
for `cr.hf.co` authentication and can create the container repository. `--public` applies
when creating a repository; check the visibility of an existing one. Container publishing
must be enabled for the namespace. `--registry` must be a lowercase OCI reference
(`cr.hf.co/<namespace>/<name>`). If container-repository creation returns HTTP 403 for a
non-existent repo under a mixed-case namespace, OpenEnv looks up the token's user and
organizations via `/api/whoami-v2` and retries once with the matching canonical casing; if
auto-creation still fails, pre-create the repository with
`POST https://huggingface.co/api/containers/<Org>/<repo>` and then pass the lowercase
`--registry` reference to OpenEnv. For a Docker Buildx
build, install Docker with a running daemon and Buildx. Alternatively, `--builder kaniko
--namespace your-org` runs builds that need `RUN` on HF Jobs and incurs job costs. It
uses a private Hub bucket (`your-org/openenv-kaniko-builds` by default) for temporary
build-context tarballs; the bucket remains after the tarballs are deleted. OpenEnv can
append simple `COPY`/`WORKDIR`/`ENV` layers without
either builder. `--plan` audits and classifies without pushing; `--in-place` is what
writes the resolved digest into the dataset checkout. Without it, use `--output-dir`
and copy the resulting tasks into the dataset. The public preflight checks linux/amd64
pullability; inspect its failures before publishing the dataset.

OpenEnv writes `[environment].docker_image = "cr.hf.co/your-org/your-images@sha256:…"`
and keeps task tags and digest retention tags in the container repository. Keep the
retention tags: deleting them can make a digest unavailable after registry garbage
collection. Pin the resulting dataset commit in `task.revision` as in
[Select it in Legion](#select-it-in-legion), and
run a working Legion spec selecting `my-task`. Harbor 0.25.0 uses the prebuilt image
on Docker and Podman when `force_build` is false, including when the Dockerfile remains.
An `environment/docker-compose.yaml` can override the main image or add services with
their own images or builds; inspect the effective Compose configuration for those tasks.

To validate, first check the pinned dataset commit's `task.toml` and run OpenEnv's
`--verify-only --require-digest-pin` above. Launch the same pinned spec twice as separate
runs (see [Local runs](local.md) or [Slurm](slurm.md)); check that both Trials complete
and their `result.json` records the expected `task_id.git_commit_id` and verifier result.
Inspect `environment_setup` timing as a supporting signal, not proof of image selection.
On local Docker or Podman, `docker images --digests` or `podman images --digests` can
confirm the expected digest is present; compare images before and after each run to check
for a new Harbor-built `hb__...` task image. For Slurm, inspect the worker's job-local
Podman storage on its node while the job is running, using the same engine configuration;
the normal user store is not the worker's store. Results and worker logs do not themselves
record the pulled digest or successful Compose build output. For definitive evidence,
trace the worker's engine commands and confirm the prebuilt reference and absence of a
task build. A pull may recur because Slurm storage is job-local. Run the
[standalone Harbor oracle and nop checks](#check-it-runs-without-legion) as well.

OpenEnv builds the **task** image only. A separate verifier can instead use
`[verifier.environment].docker_image`, built and published independently, or Harbor can
build its verifier Dockerfile at run time. With a verifier image, `tests/Dockerfile`,
or `tests/docker-compose.yaml`, Harbor treats the tests as bundled and skips uploading
`tests/`: the image must contain `/tests/test.sh` and its test assets and dependencies.
With separate mode and neither a verifier image nor a verifier build definition, Harbor
reuses the task environment and uploads `tests/`. Never include verifier secrets or
solutions in the task image.

Legion's local compute supports `docker`, `podman`, `hf-sandbox`, and `e2b` backends;
Slurm supports `podman` and `hf-sandbox`; `hf-jobs` supports `hf-sandbox` and `e2b`.
The Docker and Podman engines use the Harbor prebuilt path above. HF Sandbox requires a
prebuilt public image and passes its reference to the sandbox service. E2B creates or
reuses a template from the image, so it performs a template build on first use; registry
access is provider-dependent and should be validated there. In Harbor 0.25.0, E2B's
template key hashes `environment/` files when present and ignores `docker_image`. With
`force_build=false`, changing only the digest while leaving the Dockerfile unchanged can
reuse an older template. Change the environment contents as well when updating the image
and verify the new template. Daytona is not a Legion backend.

### Use a private Hub container image

Public `cr.hf.co` images can be pulled anonymously. To publish a private image with
OpenEnv, use `--private` and skip the anonymous pull preflight with `--no-verify-public`.
In Legion, point `[environment].docker_image` or `[verifier.environment].docker_image`
at the private tag or digest, or use it in a Dockerfile `FROM` instruction.

Export an `HF_TOKEN` with read access to the container repository before a local
Docker or Podman launch. For Slurm Podman, set the worker's `HF_TOKEN` in the
[cluster secrets file](slurm.md#cluster-profile). Legion gives the host container
client temporary registry credentials for the task and separate verifier. A non-blank
`HF_TOKEN` takes precedence over an existing `cr.hf.co` login. Local runs without a
token leave registry authentication to the Compose provider. Legion keeps the worker's
`HF_TOKEN` out of the task's Compose environment, where `${HF_TOKEN}` is empty
unless set explicitly via `[environment.env]`.

### Common pitfalls

- **Git LFS pointers in a verifier image.** A verifier image's `/tests/` is what Harbor runs,
  since it skips uploading `tests/` (see above). Built from a Git checkout of the dataset
  without LFS, the image holds each LFS-tracked file (archives, binaries, data) as a
  ~130-byte pointer starting `version https://git-lfs.github.com/spec/v1`, and the verifier
  fails or misgrades. Fetch the build context with `hf download` (or `snapshot_download`, or
  run `git lfs pull` in the checkout), and fail the build on pointers in the verifier
  Dockerfile, or run `gzip -t` on the archives it expects:

  ```dockerfile
  RUN if grep -rlI '^version https://git-lfs.github.com/spec/v1' /tests; then \
        echo 'Git LFS pointers in /tests' >&2; exit 1; fi
  ```

- **A `nop` run doesn't test the verifier.** Doing nothing often ends `test.sh` before it
  unpacks test assets or runs the suite, so a broken verifier image still scores 0. Validate
  the image with the oracle or a minimal real submission, and check the verifier output shows
  the tests ran.

### Network policies

For restricted setup, bake the harness and system dependencies into the image. On
**all backends**, both workers and standalone Trials skip Harbor's online Pi install
and set `PI_OFFLINE=1` when `node` is on `PATH`, `pi --version` prints exactly `1.5.0`
and the task has no MCP servers. Use Node 22.19.0 or newer with
`@earendil-works/pi-coding-agent@1.5.0`. Offline mode disables automatic network
activity. Model requests still need access.

For backends that switch policy after setup, such as Podman and Docker, leave
`[environment]` public if Harbor needs to download the harness. Restrict the agent in
`task.toml` for its turns. Legion adds the inference and resource hosts, including the board.

```toml
[agent]
network_mode = "allowlist"
allowed_hosts = ["pypi.org", "files.pythonhosted.org"]
```

**HF Sandbox uses one policy per sandbox from creation through shutdown.** Set it in
`[environment]` and omit the agent override. For a shared verifier, omit
`network_mode` and `allowed_hosts` in `[verifier]` and any step overrides. The verifier
shares the agent's effective policy, including hosts Legion adds at launch. Copying
the task's allowlist into `[verifier]` leaves out those hosts and Harbor rejects the
policy change. To run Pi with only the model and resource hosts and grade offline,
list the files to grade in `artifacts` and use a separate verifier.

```toml
[environment]
network_mode = "allowlist"
allowed_hosts = []

[verifier]
environment_mode = "separate"
network_mode = "no-network"
```

- On HF Sandbox, `public` is the default. `no-network` blocks all outbound connections.
  A remote model needs egress, so use `allowlist` for its sandbox. Legion adds its hosts
  to the agent sandbox's allowlist at startup. A shared verifier has that same access.
  A separate verifier starts in a fresh sandbox. Its `[verifier]` policy replaces the
  task baseline at creation. Without an override it inherits the original baseline,
  excluding Legion's agent hosts. An empty effective allowlist blocks all egress.
  If you define `[verifier.environment]`, set the policy there and omit the phase
  override. Harbor rejects a policy change after that sandbox starts.
- Allow exact hostnames, IPv4 or IPv6 addresses and CIDR ranges. Wildcards, URLs and
  ports are unsupported. [HF Sandbox](https://huggingface.co/docs/huggingface_hub/en/concepts/sandbox#network-policies)
  resolves names once at startup and allows TCP to those addresses on any port.
  The limit is 1,024 rules after resolution.
- On HF Sandbox, `no-network` also blocks loopback. With `allowlist`, include
  `127.0.0.1` in `allowed_hosts` to reach a local IPv4 TCP server. Otherwise the
  connection fails with `EACCES`. Docker and Podman retain the loopback interface
  with networking disabled.
- Legion currently cannot run Pi tasks with MCP servers on any backend. Harbor
  0.25.0's MCP adapter rejects Legion's pinned Pi 1.5.0. Even with a compatible Pi,
  MCP uses Harbor's online installer, which needs public setup for curl, nvm and npm.
  HF Sandbox cannot combine public setup with a restricted agent.
- Even with public access, HF Sandbox runs setup, file transfers and commands under
  one unprivileged UID (`>= 20000`, `HOME=/sbx/home`). Omit `user` in `[agent]`,
  `[verifier]` and step overrides. `"root"` and `0` select the sandbox user without
  granting root privileges. Legion rejects other accounts before startup.
- Provide Bash, GNU tar, gzip and Python 3 for Legion's tools, installed under
  `/sbx/home`. Create the workdir, `/logs`, `/installed-agent` and, for uploaded
  tests, `/tests`. Make these directories world-writable with the sticky bit
  (mode `1777`) so the image works with any assigned UID.

## Grade in the verifier

A task grades itself. Its grading lives in `tests/`: Harbor runs `tests/test.sh` after the
agent, and the script writes the reward to `/logs/verifier/reward.txt` (one number) or
`/logs/verifier/reward.json` (named numeric rewards) ([verifier contract][h-verifier]). That
includes LLM judges: the judge call belongs in `tests/`, not in a script that rescores a run
afterwards. Legion keeps the reward Harbor records, and nothing downstream regrades it.

For a judge that needs an API key, set the verifier up like this in `task.toml`:

```toml
artifacts = ["/app/answer.md"]  # what the judge grades; top level, before any section

[verifier]
environment_mode = "separate"
network_mode = "allowlist"
allowed_hosts = ["router.huggingface.co"]  # the judge's host, nothing else
timeout_sec = 240  # the judge's whole run, retries included

[verifier.env]
JUDGE_API_KEY = "${JUDGE_API_KEY}"  # read from the environment Harbor runs in
```

- Pass the key through `[verifier.env]`, never `[environment.env]` or the task files, so it
  reaches only the verifier. Under Legion, name it in the spec's `task.secrets`
  ([Pass values to a task](#pass-values-to-a-task-workersenv)).
- `environment_mode = "separate"` runs the verifier in a fresh container the agent never
  touched. It doesn't see the agent's files, so list what it grades in `artifacts`.
- `network_mode = "allowlist"` lets the verifier reach the judge's host and nothing else.
- Write a judgment artifact next to the reward, such as `/logs/verifier/judgment.json` with the
  judge model, its raw reply and the parsed score, so a grade can be audited without rerunning it.
- Fail loudly. When the judge call fails or its reply doesn't parse, exit non-zero without
  writing a reward file: Harbor then records a verifier error, which
  [`legion.results`](results.md#outcomes) reports as `harness_error`, not a graded 0. Score 0
  only when the judge actually ruled the answer wrong.
- Size `timeout_sec` for the judge's retries. Legion waits as long as Harbor would: once an
  agent is done, its Trial gets the verifier's `timeout_sec`, plus `[environment]
  build_timeout_sec` to start the separate container, plus the `[[verifier.collect]]` hooks'
  timeouts and a minute to move artifacts. `legion launch` reads these from the pinned
  `task.toml`, and drains, stops and worker deadlines leave room for them. A verifier that runs
  past its own `timeout_sec` ends in Harbor's `VerifierTimeoutError`, which
  [`legion.results`](results.md#outcomes) reports as `timeout`, as under `harbor run`.

Upstream judge adapters mostly use shared mode and a public network ([omnimath][h-omnimath]):
the verifier then runs in the agent's container with open egress. We recommend separate and
allowlist instead, so nothing the agent left behind can reach the judge key. On
`hf-sandbox`, the separate verifier above starts with just the judge's allowlist
(see [Network policies](#network-policies)).

References, pinned to Harbor 0.25.0 (`fdba28f`), the version Legion runs:

- [Verifier contract][h-verifier] (it calls `artifacts` a section; in `task.toml` it is a
  top-level list) and the [verifier config schema][h-config].
- A minimal LLM-judge task: [llm-judge-example][h-llm-judge].
- Judge adapters: [omnimath][h-omnimath], and [hle's verifier][h-hle], which writes
  `judgment.json` and fails loudly when the judge errors.
- Rubric judges, if you want them: [RewardKit judge criteria][h-rewardkit].
- In-house: [IMO-ProofBench](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench/tree/706935f0f3421427ede77f9bc47dc2d2b706f7de)
  runs a Kimi judge in a separate, allowlisted verifier and writes `reward.json` and
  `judgment.json`.

A Trial's reward is the score. Across Trials, `harbor run` reports Harbor's job metrics. The
[default metric][h-mean-default] is a [mean][h-mean]: a single reward key is averaged as `mean`,
several keys are each averaged, and a missing key counts as 0. [pass@k][h-pass-at-k] is
reported only when every reward is a single 0 or 1, for k = 2, 4, 5, 8, 10, … up to the fewest
attempts any task has, so it needs `-k 2` or more. In Harbor 0.25.0 a Trial with no reward,
such as a verifier error, counts as 0 in both. For a legion run, [`legion.results`](results.md)
gives each Trial's `rewards` and outcome, with verifier errors kept apart as `harness_error`; it
doesn't aggregate them, so average completed Trials the way Harbor does rather than writing a
scorer per experiment.

[h-verifier]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/docs-mintlify/tasks/verifier.mdx
[h-config]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/models/task/config.py#L580
[h-llm-judge]: https://github.com/harbor-framework/harbor/tree/fdba28fc411e47e8765420a1a063b4918fce3def/examples/tasks/llm-judge-example
[h-omnimath]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/adapters/omnimath/src/omnimath/task-template/task.toml#L37-L43
[h-hle]: https://github.com/harbor-framework/harbor/tree/fdba28fc411e47e8765420a1a063b4918fce3def/adapters/hle/src/hle/task-template/tests
[h-rewardkit]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/docs-mintlify/rewardkit/judge-criteria.mdx
[h-mean]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/metrics/base.py#L14-L35
[h-mean-default]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/job.py#L842-L844
[h-pass-at-k]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/utils/pass_at_k.py#L32-L84

## Check it runs without Legion

A dataset is ready for Legion when it doesn't need Legion:

```sh
# a clean environment with only Harbor, at the version in Legion's pyproject.toml
uv venv /tmp/harbor-only && uv pip install -p /tmp/harbor-only 'harbor==0.27.0'
/tmp/harbor-only/bin/harbor run -p tasks/my-task -a oracle  # the reference solution scores full reward
/tmp/harbor-only/bin/harbor run -p tasks/my-task -a nop     # doing nothing scores 0
! grep -rniI legion tasks/                                  # succeeds when nothing matches
```

The `grep` covers `legion`, `LEGION_*` and `.legion/`: a task that names them depends on
Legion, and that part belongs in `experiments/<exp>/`. Run it over any generators, graders or
scripts outside `tasks/` too.

`harbor run` uses Docker by default. Add `-e podman` to use Podman. Standalone Harbor
uses the engine's existing login for private `cr.hf.co` images. To log in, run
`printf '%s' "$HF_TOKEN" | docker login cr.hf.co -u oauth2 --password-stdin` or substitute
`podman`.

For a verifier with `network_mode = "allowlist"`, plain Harbor 0.25.0 on podman needs a
Compose V2 provider behind `podman compose` (docker-compose over `podman.socket`). Harbor
applies the allowlist with `compose exec --no-TTY`, which podman-compose 1.x, as on the HF
cluster, rejects. Legion's [`podman` backend](../src/legion/harbor/envs.py) works around
this, so the same task runs under Legion either way.

## Where things live

- **The dataset** holds plain Harbor tasks: `tasks/<task-name>/`, plus any generators, graders
  and checks that run through Harbor. It has no legion specs, imports, tool modules or drivers,
  and nothing that reads `.legion/`, so it runs under Harbor alone.
- **Legion's `experiments/<exp>/`** holds only the specs (`team.yaml` / `solo.yaml`, variants and any
  `sweep.yaml`), `team.md` or prompts, and a README
  ([experiments/README.md](../experiments/README.md)). The spec pins the dataset with
  `task.revision`; no path in it points into a dataset download.

## Select it in Legion

Add this block to a working experiment spec:

```yaml
task:
  repo: your-org/your-tasks
  revision: <published-commit-sha>
  selector: my-task
```

`task.repo` requires a Hugging Face dataset ID (`owner/repo`) that satisfies the Hub
repository naming rules. Without `dataset`, Harbor discovers tasks in the
repository. For a Harbor registry, set `dataset: name@version`; registry entries may point to their own task commits.
`selector` matches task names, by exact name or glob, and must select exactly one
task: every agent runs it. Pin `revision` to a commit to make the selection reproducible.

To give each agent its own task, make `selector` a list with one entry per agent. Each
entry must match exactly one task, and the first agent (`agent-001`) runs the first
entry's, `agent-002` the second's, and so on, in the list's order. This needs
`naming: consecutive-id`, `agents.count` equal to the list's length, and no roles. Use it
for private information per agent, or to run a few tasks of a multi-task dataset side by
side, one agent each:

```yaml
naming: consecutive-id
agents:
  count: 2
task:
  repo: your-org/your-tasks
  revision: <published-commit-sha>
  selector: [task-a, task-b]  # agent-001 runs task-a, agent-002 task-b
```

The team stays one type on one worker and board, and can't be resized in a run. Each
agent's Trial gets only its own task (instruction, files and tests).

Workers download a Hub dataset's task with `huggingface_hub` (a snapshot of just the task's
folder at the pinned revision), so Git LFS files arrive as files and need no `git-lfs`. Task
selection still reads the repository with Git. A snapshot keeps no Git file modes: Harbor makes
`tests/test.sh` and `solution/solve.sh` executable, but any other script a task runs directly
needs a `chmod +x` (in its Dockerfile, say) or an explicit interpreter (`bash script.sh`).

For a private dataset, the process resolving the task needs Git credentials with read
access, and both it (`legion launch` reads the task's `task.toml`) and the worker downloading
the task need `HF_TOKEN` (or a saved `hf auth login`).
Configure your existing HF login for Git, for example with
`hf auth login --add-to-git-credential`. Do not embed tokens in `task.repo` or commit them in the spec.

## Pass values to a task (`workers.env`)

A task's `task.toml` can read values from the worker under `[environment.env]`, as
`NAME = "${NAME}"`: Harbor fills them from the worker process's environment. `workers.env`
in the spec (or a role's `workers.env`) sets those values on every worker of the type:

```yaml
workers:
  env:
    PYBOT_REPO: '${PYBOT_REPO}'  # filled from the launching shell or run.env when the spec loads
```

`workers.env` is stored in the spec and reaches the worker job as plain environment, so names
Harbor treats as sensitive are refused: those containing `KEY`, `TOKEN` (but not `TOKENS`),
`SECRET`, `PASSWORD`, `CREDENTIAL` or `AUTH`. An `[environment.env]` secret goes in the worker
host's environment instead: on Slurm add `NAME=value` to `run.env`, which every worker job
sources ([Slurm](slurm.md)). The [pybot spec](../experiments/pybot/team.yaml) illustrates
`workers.env`.

`[verifier.env]` is resolved once, when the verifier runs, and only through the names the spec
lists in `task.secrets`:

- `${NAME}` or `${NAME:-default}` with `NAME` in `task.secrets` reads the worker's value (its
  secrets file on Slurm, its environment elsewhere), and Legion handles that value as a secret.
- Any other `${NAME}` is treated as unset, whatever the worker holds: `${NAME:-default}` gives
  its default, as written (a default that looks like `${OTHER}` is not expanded again), and a
  bare `${NAME}` fails as below. So a task never reads the worker's own tokens (`LEGION_TOKEN`,
  `HF_TOKEN`, a sandbox key) or the inference key unless the spec lists them.
- List only secrets (keys, tokens). Legion treats every listed value as a secret and replaces
  it with `[redacted]` in all of the Trial's output, so a listed `JUDGE_MODEL` would hide the
  model name in `judgment.json`, and a value shorter than 8 characters (`gpt`, `1`) is refused
  before `tests/test.sh` runs (`harness_error`). Set a verifier setting such as `JUDGE_MODEL`
  through the task's own `${JUDGE_MODEL:-default}`, or publish a dataset revision with a new
  default and pin it.

Name a verifier-only secret, such as a judge's `JUDGE_API_KEY`, in `task.secrets`:

```yaml
task:
  repo: your-org/your-tasks
  revision: <published-commit-sha>
  selector: my-task
  secrets: [JUDGE_API_KEY]  # read by the task's [verifier.env]
```

- Legion passes each name to the workers as it passes the inference key: from the launching
  shell (`compute: local`), `run.env` (`compute: slurm`: `legion init --secrets` copies it
  there) or the controller's secrets (`compute: hf-jobs`).
- On Slurm the worker keeps it out of its environment, like its other secrets. Legion's verifier
  resolves `${JUDGE_API_KEY}` for the verifier's command only, so the agent phase and the
  worker's other Trials never see it.
- The value goes on the container engine's command line by name only, and Legion replaces it
  with `[redacted]` in the Trial's files (`verifier/`, `trial.log`, `exception.txt`,
  `result.json`) and in the errors it reports, in every escaped form, through the same scrubber
  as the worker's kept Trials (`legion.redact`). A file too large to scrub is deleted.
- A verifier that should use a secret the spec already names, such as the inference key
  (`${HF_INFERENCE_TOKEN}`), needs it listed too.
- `task.secrets` refuses Legion's own names (`LEGION_*`), and `HF_TOKEN` (and `E2B_API_KEY` with
  `backend: e2b`) where it is the workers' own token: with `compute: slurm` or `hf-jobs`, or a
  sandbox backend.
- A `${NAME}` without a default that resolves to nothing (not listed, or listed but not held
  by the worker) raises `ValueError` before `tests/test.sh` runs (`harness_error`).
  `${NAME:-}` resolves to empty.

## Choose a compatible environment

- `environment.backend: podman` (the default) runs task containers in rootless podman on the
  worker's machine; it is the one engine on Slurm and the HF cluster. `docker` does the same for
  `compute: local` on a machine that already runs dockerd ([Local runs](local.md#local-runs)).
- `environment.backend: hf-sandbox` needs a prebuilt public `docker_image` in the
  task configuration. Local mounts and multi-container Compose tasks are not
  supported. Use a Space or existing HTTP board rather than a local socket board.
- `environment.backend: e2b` runs each Trial in an [E2B](https://e2b.dev/) sandbox.
  Export `E2B_API_KEY` where the workers run. As on hf-sandbox, there are no mounts
  or local networks: use a Space or existing HTTP board.
- `environment.backend: boxd` runs each Trial on its own [boxd](https://boxd.sh/?ref=legion) machine, a
  microVM with its own kernel. Export `BOXD_API_KEY` where the workers run. As on hf-sandbox,
  there are no mounts or local networks: use a Space or existing HTTP board.
- HF Jobs workers use HF Sandboxes, E2B or boxd. Slurm workers use Podman or HF Sandboxes.
  `compute` chooses where workers run; `environment.backend` chooses where their
  task environments run.
- Roles can use different backends: set `environment` in every role instead of at
  the top level ([backends per role](harnesses.md#backends-per-role)).

Start with one agent and the smallest useful task before scaling up. Check task
startup, a model turn, tool access, and the task's verifier output. Legion keeps a
Trial alive across prompts; task completion and grading follow the task and Trial
lifecycle, while a spec's loop controls when agents receive more prompts.

See [local usage](local.md) for launching and inspecting a run, and
[escape-room](../experiments/escape-room/) for an existing task integration.

## s3-aggregation

The [s3-aggregation dataset](https://huggingface.co/datasets/HuggingFaceSwarms/s3-aggregation)
adapts the information-aggregation task of [s³](https://arxiv.org/abs/2611.08615): each of N
agents holds a private number, and the team must list them all in ascending order. A team has
one task per slot, `agg-pPP-nNN-sKK`, whose instruction states that slot's number, and the
[example](../experiments/s3-aggregation/team.yaml) gives each agent its own: its selector
lists the team's N slots, `<team>-s01` to `<team>-sNN` (see above). It runs one team on HF
Sandboxes, with the board on a public Space chosen for that run. `HF_TOKEN` needs dataset read
access, Jobs permission, and create/write access to the board's Space and storage bucket.
`HF_INFERENCE_TOKEN` is the agents' inference key. `TEAM` picks another team of four (e.g.
`TEAM=agg-p07-n04`). The dataset supports team sizes 1, 2, 4, 6, 8, 12, and 16. For another
size, set both `--agents.count` and `--workers.agents_per_worker` and list that many slots with
`--task.selector`. The dataset README documents the task and its Harbor verifier. See
[Slurm](slurm.md) for cluster runs.

The recipe gives each agent 8,192 output tokens for work. Board activity wakes agents after
kickoff, with at least 20 seconds between wake prompts per agent and no cap on their count.
The work phase ends when all agents reach their cap, the team is idle with nothing pending for
45 seconds, or 15 minutes have elapsed since the team's first turn. Each live agent then gets
one final prompt and a fresh 1,024 output tokens. Agents that have already submitted leave
`/app/answer.json` as it is. The rest write their best answer once and stop.

The example omits `namespace`: sandboxes use `HF_TOKEN`'s personal account and router calls
use the inference key's default billing account with no bill-to header. `BOARD_SPACE` is
required: choose a fresh bare name for each independent run; it resolves under `HF_TOKEN`'s
account. Dataset read access to `HuggingFaceSwarms/s3-aggregation` is separate from personal
Jobs, Space and bucket permissions. See [billing and storage](billing.md).
The default local workers do not need a run bucket. For HF Jobs or Slurm workers, set
`bucket_id: legion-runs`: launch qualifies it as `<your-username>/legion-runs` and creates
the bucket private if missing. A qualified ID selects storage explicitly. Use
`[namespace/]name`, without a bucket URL or path prefix.

```sh
export BOARD_SPACE="s3-aggregation-$(uv run python -c 'import uuid; print(uuid.uuid4().hex[:12])')"
uv run legion launch experiments/s3-aggregation/team.yaml
```

Retain that value when resuming the same run. After all its workers have stopped, you may
delete a board newly created for this run; leave pre-existing and shared boards in place.

## Independent Trials

A spec with `mode: parallel` runs a fixed role with at least two agents, a loop, and
isolated Trials of the same task. Each Trial runs the task's own verifier. An optional
top-level `selector` ranks finished candidates using Chat Completions. Set
`selector.enabled: true` to inherit the worker model and inference, and set `selector.model` and
`selector.inference` to override them; `enabled: false` turns the block off. The selector can read candidate files kept by Harbor
via `selector.artifact`, for example `[/app/proof.md]`. It can also use kept trajectories
and answers. The chosen Trial keeps its own verifier grade. A `mode: team` spec with fixed
roles can set the same `selector`: it chooses among the team's agents after the final round
([team selection](results.md#team-selection)).

A parallel search can use `stop_on_success: true` with a trusted sidecar check instead.
The controller stops the run on the first reported success and Harbor verifies the
Trials during drain. This execution mode reports Pass@k.

## s3-maze

The [s3-maze dataset](https://huggingface.co/datasets/HuggingFaceSwarms/s3-maze) adapts
the parallel-exploration task of [s³](https://arxiv.org/abs/2611.08615). Each agent searches
its own copy of one tree with `maze look` and `maze move ROOM` on a budget of 210 moves.
Each Trial uses a compose stack with an agent container and a trusted `maze` sidecar that
holds the tree. Run it with podman or local Docker.

The [three specs](../experiments/s3-maze/README.md) use the same pinned trees and model.
The team shares a board and claims doors before exploring. Team and serial runs drain
on the first exit reported by the sidecar. In parallel runs, four independent searches
finish before the selector chooses a Trial.

For a Slurm run, supply a profile with a worker partition and a bucket. Export `VENV`
and `BUCKET_ID` with the profile's virtual environment and qualified bucket, and set
`SERVER_URL` to a model server the workers and controller can reach.

```sh
mkdir -p runs/maze-team-source
cp experiments/s3-maze/team.yaml runs/maze-team-source/spec.yaml
cp experiments/s3-maze/team.md runs/maze-team-source/
uv run legion init "$PWD/runs/maze-t01-team" --from runs/maze-team-source \
  --profile hfc-slurm --secrets secrets.env --compute.kind slurm \
  --inference.urls "$SERVER_URL" --task.selector maze-t01 --name maze-t01-team
export LEGION_RUN_DIR="$PWD/runs/maze-t01-team"
uv run legion launch "$LEGION_RUN_DIR/experiment"
uv run legion status maze-t01-team
uv run legion stop maze-t01-team --release
uv run legion export "hf://buckets/$BUCKET_ID/maze-t01-team" --output_dir exports/maze-team
uv run legion results exports/maze-team
```

The verifier result and move log are kept with each Trial. The team also exports its
board. The dataset README covers the move budget, grader and standalone Harbor checks.
