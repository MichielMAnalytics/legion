# SmallMath

600 exact-integer tasks, 100 at each difficulty level 1–6. Each agent writes `/app/answer.txt`; the Harbor verifier grades it offline. [Dataset](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath), pinned at [`57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc`](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc).

Adapted from [MathArena/smallmath](https://huggingface.co/datasets/MathArena/smallmath), source revision `13ef9727659718de8bcba221cfe8f8a65bf88a99`. The dataset is CC-BY-NC-SA-4.0; retain MathArena attribution and observe its noncommercial and share-alike terms.

## Network backend

The pinned Harbor tasks require `network_mode = "allowlist"` for both the agent and verifier. Harbor 0.25.0 **refuses** these tasks on `hf-sandbox` (`network_mode='allowlist' is not supported by HF_SANDBOX`, tracked in [huggingface/legion#140](https://github.com/huggingface/legion/issues/140)). Use `spec.yaml` and `solo.yaml` with `podman` (default) or local `ENV_BACKEND=docker`, pointing `SERVER_URL` at a reachable model server. Use `hf-jobs-nothink.yaml` and `hf-jobs-thinking.yaml` only with `legion serve` to start a model server until `#140` lands; do not pass `hf-jobs-*.yaml` directly to `legion launch`.

## Prerequisites and cost

Install Legion with `uv sync --all-extras`. Set `HF_TOKEN` to a token able to read the dataset (and run HF Jobs when using `legion serve`); set `HF_INFERENCE_TOKEN` to a separate token that can access the model endpoint. Never use the infrastructure token as the agents' inference key. See [mini-swarm's token setup](../mini-swarm/README.md#tokens) and [billing](../../docs/billing.md).

Each team run uses four task containers and a local board; each solo run uses one container and no board. A shared `h200` server started with `legion serve` remains billed until stopped (see mini-swarm for approximate pricing and check current rates before launching). Team runs stop once every agent has been idle with nothing pending for `90s` (`while.quiet: 90s`), or `30m` after the first turn (`while.until: 30m`, `while.until_from: first_turn`), plus up to `2 × turn_timeout` for an in-flight turn and the final submission round (maximum team phase: `42m` at 6m turns, `90m` at 30m thinking turns).

## Cluster and thinking notes

Pi's default `max_tokens=16384` can truncate long thinking turns; override the limit at the model proxy or server where supported. Solo and thinking variants allow `30m` per turn; thinking-off teams default to `6m`. For a shared thinking server, set `REASONING_EFFORT=xhigh` (Qwen3.8 accepts `xhigh`, `medium`, or `low`, and rejects `high`), `TURN_TIMEOUT=30m`, and optionally raise `AGENT_OUTPUT_TOKENS` (default `32768` in `spec.yaml`, `65536` in `hf-jobs-thinking.yaml`; counts reasoning tokens, so thinking teams wanting multi-round discussion should raise it).

## Launch (local)

`spec.yaml` and `solo.yaml` default to `compute: local` with Podman Trials, writing each finished run bundle under `./.legion/<swarm>-<time>/` (including worker incarnation records read by `legion.results`). To start a shared vLLM server on HF Jobs first, use `legion serve` with `hf-jobs-nothink.yaml` or `hf-jobs-thinking.yaml` (or point `SERVER_URL` at any local/Slurm vLLM server; see [open models](../../docs/open-models.md)):

```sh
export TASK_ID=smallmath-0015
export RUN_NAME=smallmath-team-0015
# Optional: start a shared HF Jobs server (BOARD_SPACE is required to load the server spec):
export BOARD_SPACE="$RUN_NAME"
export SERVER_RUN_NAME="$RUN_NAME"
uv run legion serve experiments/smallmath/hf-jobs-nothink.yaml --timeout 4h
# Or for thinking:
# uv run legion serve experiments/smallmath/hf-jobs-thinking.yaml --timeout 4h
export SERVER_URL='https://<job-id>--8000.hf.jobs/v1'

# Launch a 4-agent local team run (for thinking, also export REASONING_EFFORT=xhigh TURN_TIMEOUT=30m AGENT_OUTPUT_TOKENS=65536):
export REASONING_EFFORT=off
uv run legion launch experiments/smallmath/spec.yaml
uv run legion status "$RUN_NAME"

# Stop the shared server when all tasks finish:
RUN_NAME="$SERVER_RUN_NAME" uv run legion serve experiments/smallmath/hf-jobs-nothink.yaml --stop
```

## Slurm

`spec.yaml` and `solo.yaml` default to `compute: local`. To run on Slurm ([docs/slurm.md](../../docs/slurm.md)), supply `compute: {kind: slurm, partition: ${SLURM_PARTITION}}` and `bucket_id: ${BUCKET_ID}` (either in a run copy or via `overrides:` in a `legion sweep` YAML, following [`experiments/aops-math/sweep.yaml`](../aops-math/sweep.yaml)). Put spec variables (`TASK_ID`, `SERVER_URL`, `MODEL`, `REASONING_EFFORT`, `TURN_TIMEOUT`, `AGENT_OUTPUT_TOKENS`) in each run's `run.env` rather than only in the shell: `legion.results` re-resolves `experiment/spec.yaml` from `cluster.env` and `run.env` only, and `legion init` leaves shell-exported variables commented out. On Slurm, drain finished runs with `legion stop "$RUN_NAME" --release` so Trials are verified and preserved in `<RUN_DIR>/results`. Because `legion sweep` requires a `loop:`, use `spec.yaml` with `aops-math/sweep.yaml`'s `n1` overrides (1 agent, no board, no `team_file`, `loop.on: []`) for looped N=1 sweep cells rather than `solo.yaml`.

## Solo versus team evaluation

`solo.yaml` is a single-kickoff, loop-less baseline: it waits for one explicit prompt, has `turn_timeout: 30m`, has no `32,768` loop output-token cap or final reminder prompt, and does not self-terminate. Team runs (`spec.yaml`) use a loop with a local board, wakes, `quiet: 90s`, `until: 30m` (`until_from: first_turn`), `agent_output_tokens`, and a final reminder. (For a matched-loop N=1 cell, use `spec.yaml` with the `n1` override pattern described above.)

For a local 4× solo vs. 4-agent team comparison on one task (each run writes its own bundle under `./.legion/`):

```sh
export TASK_ID=smallmath-0015
export REASONING_EFFORT=off
unset TURN_TIMEOUT AGENT_OUTPUT_TOKENS
# Run four independent solos (i=1, 2, 3, 4):
i=1
export RUN_NAME="smallmath-solo-$i"
uv run legion launch experiments/smallmath/solo.yaml
uv run legion status "$RUN_NAME"
uv run legion prompt --swarm "$RUN_NAME" --type agent "Solve the task and write your final submission to /app/answer.txt."
# Wait until the turn finishes and agent-001 is idle, then drain and verify:
uv run legion stop "$RUN_NAME" --delete --yes

# Launch one 4-agent team on the same task:
export RUN_NAME="smallmath-team"
uv run legion launch experiments/smallmath/spec.yaml
```

## Scoring

Pass the launch directory holding `.legion/`, individual `.legion/<swarm>-<time>/` bundles, Slurm `RUN_DIR`s, or a `legion sweep --root` directory to `score.py`. Legion runs are discovered recursively and loaded through [`legion.results`](../../docs/results.md): runs whose outcome is not `completed` (`preempted`, `worker_replaced`, `worker_lost`, `timeout`, `harness_error`, `unknown`) are excluded from metrics and listed in `excluded_runs` with their `outcome` and `reasons`, while completed teams also report `run_id`, `attempt`, `outcome`, and exported `board_posts`. Raw exported trial trees (`<swarm>/<agent>/trials/<trial>/result.json`) without `_workers/` incarnation records are also accepted; raw trees containing `_workers/` are refused so worker failures are never silently bypassed.

```sh
# Downloads the pinned SmallMath manifest automatically (pass --manifest for offline checkouts):
uv run python experiments/smallmath/score.py .legion/smallmath-solo-* .legion/smallmath-team-* > scores.json
```

Headline solo-vs-team metrics are in `comparison.paired` (and `comparison.paired_levels` for levels 1–6), which restrict macro averages to tasks that have both at least `k` solos and at least one `N=k` team (`--k` defaults to 4 and must be `>= 2`). `comparison.overall` and `comparison.levels` average each arm over all tasks where it is present; any team whose size is neither 1 nor `k` is counted in `comparison.skipped_team_sizes`. Top-level `overall` and `levels` report `individual` accuracy (all agents across all team sizes) and `maj_at_n` (overall and by team size in `by_n`). Plain signed integer spellings such as `+001` and `1` vote together regardless of correctness up to 1,000 characters; longer or non-integer submissions retain their spelling. Missing answers abstain and ties score zero. Output-token means use `agent_result.n_output_tokens` from each selected Trial.
