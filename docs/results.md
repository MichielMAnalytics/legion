# Run results

`legion.results.load(path)` reads a finished run into one typed result: an outcome for each
Trial, each agent and the run, the run and attempt IDs, the spec's limits and task, timing, and
the paths of Harbor's own Trial files and of the resources' exports (the board's). Analysis reads this instead of parsing `.legion/`
bundles, `run.json` or Slurm run directories themselves. `legion results PATH` prints the same
result as JSON (a list for several paths), and `legion results --vote` scores a
[majority vote](#majority-vote) over the agents' answers. Neither needs a controller.

```python
from legion import results

r = results.load("runs/aggregation-n4")  # a Slurm run dir, a local bundle, or a folder holding one
if r.outcome.completed:
    rewards = {a.name: a.reward for a in r.agents}
else:
    print(r.outcome, r.reasons)  # an infrastructure outcome: nothing to score
for a in r.agents:
    trial = a.trials[-1]
    r.root / trial.result_path, r.root / trial.verifier_dir  # Harbor's files, not copies
boards = [r.root / e.path for e in r.exports if e.resource == "message_board"]
```

Every path in a result is relative to `r.root`, so a run directory that was copied or moved
gives the same result, and a saved result stays valid next to its run.

`path` is one of these:

- a local run bundle, `.legion/<swarm>-<time>/` ([local runs](local.md));
- a folder holding exactly one bundle under `.legion/`, such as a CIB case folder. This wins
  over the Slurm layout below, so a local `legion init` folder with `experiment/` reads as its
  bundle;
- a Slurm run directory, `legion init`'s RUN_DIR ([Slurm](slurm.md)), or a `legion sweep`
  attempt's directory, including one that holds only its `attempt.json` because its setup failed
  before the experiment was staged.

Read a Slurm run after `legion stop --release`. Its Trials are verified as the workers drain.

## Export comparisons

`legion results` accepts export directories (a [tracked leaf](export.md#track-evals) too),
`index.jsonl` and `summary.json` files. A sweep
export is grouped by `axes.arm`; use `--group-by` for a different axis. Named single-arm exports
can be compared with `--arm NAME=PATH` and `--baseline NAME`:

```sh
legion results --arm solo=runs/solo-export --arm team=runs/team-export --baseline solo --json
```

Use `--metric reward` to compare finite numeric verifier rewards, including fractional scores
such as hidden-test pass rates.

```sh
legion results exports/solo exports/team --baseline solo --metric reward
```

Reward mode averages each agent's latest Trial reward within each completed run and task. A run
contributes only when every agent's latest Trial has a finite numeric reward. The arm score
averages runs within each task, then weights tasks equally. The table reports scores in reward
units and shows paired differences on shared scored tasks. With `--json`, `metric` is `"reward"`
and `reward` holds the score in `arms`, `per_task` and `pairwise`. Arm and paired confidence
intervals bootstrap tasks, and pairwise results include the standard error and one-sided p-value.

Use a run directory or an export's `index.jsonl`. A `summary.json` with the requested metric
works on its own with the default grouping and recorded rates. To switch metrics, keep the
export's `index.jsonl` alongside the summary. `--vote` requires `--metric accuracy`, the
default, since a vote needs pass/fail answers. `--select` and selector options work with either
metric: in reward mode `Select@k` and `Select(Team@k)` score the chosen Trial's own reward, at
the same latency and tokens as in accuracy mode.

In reward mode, a complete parallel cohort contributes one score with the mean Trial
reward, the largest worker clock, and combined worker tokens. The default arm name is
`Parallel@k`, and an explicit `axes.arm` label overrides it. Serial and team arms keep
their usual names. Reward metrics use full-cohort latency even for first-success runs.
A parallel cohort without `stop_on_success` also reports a reward breakdown next to
`Parallel@k`, named and grouped like its accuracy arms:

| Arm | Reward | Derived latency | Tokens |
| --- | --- | --- | --- |
| S1 | Mean Trial reward | Mean worker clock | A k-th of the cohort's |
| Select@k | The controller's chosen Trial's reward | Largest worker clock plus selector calls | The cohort's plus the selector's |

A first-success cohort's peers are cancelled once one passes, so it reports `Parallel@k` alone.

The default table gives accuracy, paired differences, complete derived latency and speedups, and
output tokens. `--json` also includes aligned `per_task` data and all pairwise tests. Repeat `--vote K`
for majority voting over solo runs and `--select K --selector-cache PATH` to replay cached
selection (an arm with fewer solo runs of a task than the smallest K, such as a serial
baseline's one run per task, is left out of those pools and not checked); `--selector-spec PATH` permits live selection. `--select K` also replays a
controller selection on [team runs](#team-selection) that ran without one. Set `--selector-draws` to the number
of draws in a cache when it differs from four. Use `--selector-seed` and repeatable
`--selector-artifact` to match the settings that created it. Change either replay rate with
`--prefill-rate` or `--decode-rate`. Re-rating requires the exported latency records and, when used, board records.
Missing latency remains missing. Accuracy uses verifier rewards of at least 1, and task means
weight each task equally.

### Single-mode results

Declare `mode: parallel`, `mode: serial`, or `mode: team` in a Harbor spec. Export the
finished runs or sweep roots, then pass their export directories to `legion results`.

```sh
legion export runs/aops-parallel --output_dir exports/parallel
legion export runs/aops-serial --output_dir exports/serial
legion export runs/aops-team --output_dir exports/team
legion results exports/parallel exports/serial exports/team --baseline S1
```

| Arm | Accuracy | Derived latency |
| --- | --- | --- |
| S1 | Mean verifier accuracy over the independent Trials in the run | Mean worker clock |
| Vote@k | Majority vote among extracted answers, averaging tied choices | Largest worker clock |
| Pass@k | At least one of the k Trials passes | Largest worker clock |
| Select@k | The controller's chosen Trial passes | Largest worker clock plus selector calls |
| serial | One extended-budget Trial's verifier accuracy | Its worker clock |
| Team@k | Mean Trial accuracy for the collaborating team | Team critical path with message dependencies |
| Select(Team@k) | The controller's chosen team Trial passes | Team critical path plus selector calls |

Parallel exports include these metrics automatically, and team exports with a selector
include Select(Team@k) next to Team@k. Vote@k is included when an arm has
canonical answers. A fully graded task with no answers and no correct Trials scores zero.
Conflicting grades for the same answer leave vote accuracy unscored. Complete worker
latency and token usage still count. First-success parallel and team runs score a verified
win using the earliest winning Trial's derived clock and the recorded usage of searches
that ran. A winning clock requires its own session and any peer evidence it depends on.
A fully graded race with no winner uses the largest worker clock.
Incomplete evidence leaves the affected task metrics unscored. Each task has equal weight
in the arm summary. A selector response without a parseable choice leaves Select@k accuracy
unscored. Complete selector usage still contributes to latency and token totals. Both rate
flags replay the recorded calls, including those from the selector.

### Team selection

A `mode: team` spec can set `selector:` with the same fields and defaults as a parallel spec
([enabling a selector](#enabling-a-selector)).
It requires fixed roles with at least two agents in total, a loop, no spawn, one
`task.selector` shared by every agent (candidates must answer the same problem; a compiled
spec whose roles pin different tasks is refused) and
`stop_on_success: false`; roles with different models must name `selector.model` and
`selector.inference`. The controller selects once the team's loops have ended, its final
round included, and every worker has drained and synced. A role with `count: 0` has no
rounds to run and does not hold selection back. It records the choice in the same
`_selector` latency stream as a parallel run, joined after every team agent, and the export
reports the same `selector_configured`, `selection` and selector token fields.

The team selector reads exactly what a parallel selector reads, one candidate per agent from
its latest Trial: the first `selector.artifact` file found, else its ATIF trajectory or Pi
session (agent messages, tool calls with bounded arguments, bounded tool observations) followed
by its final answer, else the answer alone. Board traffic appears only as the agent's own
`message_board` calls and their observations; the board export is not read. Candidates are
ordered by agent name, rotated by a hash of the run's name, and share one prompt budget.

The selected team arm is `Select(Team@k)` (`<label> Select(Team@k)` for a labelled arm), next
to `Team@k`, which keeps the team's mean Trial accuracy. Following Avalon-M1 App. C.2:

- **Accuracy**: the chosen Trial's verifier passes. It is unscored when the team is incomplete
  or the selector gave no parseable choice.
- **Latency**: `team_critical_path_latency + selector_call_latency`. The team's critical path
  is its latest agent clock, message dependencies included; Team@k reports it alone.
- **Tokens**: `team_tokens + selector_tokens`: the team's output plus the selector's
  completion tokens, and the team's total plus the selector's prompt and completion tokens.

With `--metric reward`, Team@k reports the team's mean reward and its own critical path, and
Select(Team@k) reports the chosen Trial's reward with the same latency and tokens as above.

Team runs without a controller selection, such as exports of runs launched without an
enabled `selector:`, can be scored offline. `--select K` makes one selector call for each complete
K-agent team, over the same candidates in the same order, and caches it by prompt in
`--selector-cache`. Teams whose prompts are identical share one call and its choice, so a
cache-only replay reports what the live replay did. With `--selector-spec`, the spec's
`selector:` block is resolved as the controller resolves it, for a Harbor spec or a compiled
one: its model, inference, default output budget and `selector.artifact` candidate files, which
a repeated `--selector-artifact` overrides. Without a spec, the cache must already hold every
choice; pass the same `--selector-artifact` values the cache was made with. The replay uses the export's agent clocks and the recorded selector
usage at the comparison's rates. Teams whose export already has a controller selection keep it.

```sh
legion results exports/parallel exports/team --baseline S1 --select 4 \
  --selector-spec experiments/smallmath/team.yaml --selector-cache exports/team-selector.jsonl
legion results exports/parallel exports/team --baseline S1 --select 4 \
  --selector-cache exports/team-selector.jsonl   # offline: no model calls
```

The controller pins the model's served context window, which sets the candidate text budget.
Offline, the budget uses `inference.context_window` from the spec when it is set, else a
64,000-character starting budget.

Pairwise speedup is the ratio of the baseline's mean latency to the comparison arm's mean
latency over the same paired latency-complete tasks. The 95% interval resamples task pairs.
JSON also reports the median of defined per-task ratios. Zero-latency tasks stay in the
paired count. A zero denominator leaves its ratio undefined.

#### Enabling a selector

A spec's `selector:` block must set `enabled`:

```yaml
selector:
  enabled: true                # choose one Trial after the run
  artifact: [/app/proof.md]    # optional: the candidate file to read
```

A candidate file under `/workspace` is kept in the bucket and the export although the rest of
Harbor's `/workspace` copy is not ([in the bucket](#in-the-bucket)); only the spec's
`selector.artifact` does that, not a later `--selector-artifact`.

`selector: {}` is refused with an error that asks for `selector.enabled`. With
`enabled: false` the block is ignored, whatever else it sets, so the run has no selector and
none of its requirements (two agents, one shared task, no `stop_on_success`, a remote run's
`bucket_id`). A launch can therefore turn one off without editing the spec:
`legion launch experiments/imo-proofbench/team.yaml --selector.enabled false --agents.count 1`.
A disabled block's `${VAR}` placeholders are not filled, so it needs none of them; `enabled`
itself may be one (`enabled: ${SELECT:-false}`).
`--selector-spec` resolves an enabled block as the controller does; a spec without one falls
back to the workers' model and inference.

With `selector.enabled: true` and no `model` or `inference`, the first call uses the workers' explicit `inference.max_tokens` when
set. The fallback is the loop's per-agent output budget or 32,768 tokens, capped at half the
known context window. A selector with its own `inference` but no `max_tokens`, and an offline
`--select` replay whose inference sets none, get a worker's single-turn default the same way:
32,768 tokens, at most half a known window, so a thinking model is not cut short and the
candidates keep the other half. Selector requests use the worker turn timeout, with a minimum of 120
seconds. If the first response needs correction, the selector asks for the choice alone and
caps the second response at 128 tokens when thinking is disabled; a thinking model keeps its
full budget.

Selector requests sample as the workers do: with the workers' block, the `temperature`, `top_p`
and `top_k` their controller pinned ([sampling](open-models.md#sampling)); with
`selector.inference`, that block's own. Fields left unset are not sent, and the server's
generation config (vLLM's `generation_config.json` or `--override-generation-config`) or the
provider's default samples. A cache records the sampling and the model's `revision` with the
rest of the selector's settings, and refuses a selector that differs in either. A selector on
another revision never borrows the solo runs' `hf_jobs` servers. A selector cache records this; a cache written
by an earlier legion, which sent `temperature: 0`, is refused with an error that says so, live
or offline, so its choices are never mixed with these. Start a new cache.
The selector reads agent messages, tool names, bounded arguments, and bounded tool observations
from ATIF trajectories or Pi sessions. It budgets up to two characters per available context
token, with a 64,000-character starting budget when the window is unknown. If the provider
rejects a request for exceeding its context length, Legion halves the text budget and retries
while it can still shorten the prompt.

## Outcomes

`Outcome` is a string enum. `completed` is the only benchmark result. Every other value is an
infrastructure outcome, so there is nothing to score.

| outcome | meaning |
|---|---|
| `completed` | The verifier gave finite rewards and Harbor recorded no exception. A reward of 0 is completed. |
| `preempted` | The agent's worker exited preempted (Slurm exit 75), whether or not it was relaunched. |
| `worker_replaced` | The agent's worker was relaunched after a crash, a kill or a planned restart. A relaunched worker reuses its Trial names, so its Trial files can be overwritten ([#121](https://github.com/huggingface/legion/issues/121)). |
| `worker_lost` | The agent's worker started and never recorded an exit. |
| `timeout` | Harbor's `AgentTimeoutError`, `AgentSetupTimeoutError`, `VerifierTimeoutError` or `EnvironmentStartTimeoutError`, at the top level or in any step of a multi-step Trial. |
| `harness_error` | Any other exception in the Trial or one of its steps, from Pi or Harbor, including a cancelled Trial. |
| `unknown` | No evidence: no `result.json`, no verifier result, a missing planned agent, a spec that doesn't load, or a run that didn't end. |

- A **Trial**'s outcome comes from its own `result.json`.
- An **agent** takes an infrastructure outcome (`preempted`, `worker_replaced` or
  `worker_lost`) from the worker launches it was placed on, if they have one. An agent placed on
  two launches, the same worker relaunched or another worker, is `worker_replaced`: it starts
  its Trial names again there. Otherwise it takes its latest Trial's outcome, and an agent with
  no Trials is `unknown`. `agent.reward` is its latest Trial's reward when that Trial completed,
  even for an agent with an infrastructure outcome. So the Trial's own result stays visible
  next to the infrastructure outcome.
- The **run** is `completed` when every agent is and nothing else is wrong. Otherwise it takes
  the first outcome found, in table order. `reasons` lists every problem, for example
  `agent-002: worker_replaced, worker tiny-writer-w0001`.

A sweep attempt's receipt (`attempt.json` in its run directory) is evidence too. When it records
a failure, `reasons` keeps the receipt's own words, for example
`attempt.json: infrastructure_failure, worker_crash`. Every agent with no evidence of its own,
such as no Trials or an unverified one, takes the receipt's outcome instead of `unknown`:

| receipt `failure` | outcome |
|---|---|
| `worker_replacement`, or `worker_crash` where a worker shows another incarnation (a second launch or record) | `worker_replaced` |
| `worker_crash` with one launch per worker, `worker_launch_refused`, `worker_unavailable`, `released_before_completion`, `unsynced_workers`, `worker_accounting_failed`, `controller_lost`, `abandoned`, `egress_probe_failed` | `worker_lost` |
| `run_timeout` | `timeout` |
| `agent_execution_error` | `harness_error` |
| none, phase `setup_failed` | `harness_error` |
| any other, or an attempt that has not settled | `unknown` |

A sweep or your analysis decides what to retry. Every outcome except `completed` is an
infrastructure outcome. A sweep attempt ended cleanly by `stuck_timeout` after its loops stopped
(where each Trial still closed and verified without a Trial exception) records `phase: completed`
with a note in `attempt.json` and loads as `completed` (scoreable).

## Fields

- `RunResult`
  - `run_id`: the logical run. A sweep attempt's run directory holds its receipt,
    `attempt.json`. Its `run_id` and `attempt` are used when it records them (`legion sweep`
    does, matching its `rows.jsonl`), else the attempt's name without its `-rN` suffix and that
    `N`. Without a receipt, `run_id` is the swarm's name, even one ending in `-rN`, and
    `attempt` is 0.
  - `attempt_id`: this execution, the run directory's name.
  - `swarm`, `compute` (`local` or `slurm`), `root` (absolute where it was loaded), `outcome`
    and `reasons`.
  - `run_reasons`: those of `reasons` that are the run's own rather than one agent's: a local
    run didn't end or stopped on a failure (`stop_reason` `error`, `apply_failed` or
    `prompt_failed`), its spec doesn't load, a worker whose agents are unknown failed, its
    receipt records a failure, or planned agents are missing (or there are none). A receipt's
    `run_timeout` counts too: the sweep's drain still verifies the Trials it cut short, so they
    can read as completed.
  - `started_at`, `ended_at`, `duration_s`, a local run's `stop_reason`, and `latency_s`
    when derived latency metadata is available.
  - `limits`: the spec's limits, `task` (repo, dataset, revision, selector) and
    `planned_agents`.
  - `mode`, `stop_on_success`, and `selector_configured` describe the evaluation
    protocol and whether the controller is expected to select a Trial.
  - `agents`, `workers`, `exports` and `tokens` (including removed agents).
- `AgentResult`: `name`, `workers` (every worker it was placed on), `outcome`, `reward` and
  `trials`, oldest first, and `tokens`.
- `TrialResult`: `name`, `outcome`, `task` (Harbor's `task_name`), `reward` (`rewards["reward"]`,
  or the only reward), `rewards`,
  `exception_type`, `started_at`, `finished_at`, `result_path`, `result_sha256` and
  `verifier_dir` and `tokens`. A multi-step Trial's verifier files are under `steps/<name>/verifier/`, next to
  `result_path`.
- `WorkerResult`: `id`, `agents`, `crashes` (local runs) and `incarnations`. Each incarnation
  has `job_id`, `host`, `started_at`, `ended_at`, `exit` (`drained`, `preempted`, or `None`
  when no exit was recorded) and `agents`.
- `ResourceExport`: `worker`, `resource` and `path`, one per exported file, such as the
  message board's `board.jsonl` and `channels.json`. A Slurm worker exports into its own folder
  as it drains. A local run's workers share one folder, so `worker` is `None` there. A preempted
  worker exports nothing ([#121](https://github.com/huggingface/legion/issues/121)).

A local `run.json` records the compiled spec, so its `limits` are those of the compiled spec:
`agent_max_turns`, `agent_timeout_seconds`, `command_timeout_seconds`, `trial_hours` and the budget. A Slurm run's come from
its `experiment/spec.yaml`, resolved with `cluster.env` and `run.env`, and include
`run_timeout_seconds`. Secret values are never part of the result.

Token summaries on each Trial, agent and run are described in [Token accounting](export.md#token-accounting). Vote rows report the participating agents' `output_tokens` when all are known.

## Majority vote

`legion.results.majority_vote(runs)` scores maj@k from each agent's latest Trial: its reward
says whether it is correct, and its answer, read from the Trial directory, groups the wrong ones.
An experiment needs no scoring script of its own.

```sh
legion results --vote run runs/team-n4                      # a team: one vote over its 4 agents
legion results --vote task runs/solo-s0 runs/solo-s1 runs/solo-s2 runs/solo-s3  # 4 solo seeds
legion results --vote task --k 4 runs/solo-s*                # only tasks with all 4 seeds scored
legion results --vote run RUN_DIR --answer verifier/judgment.json:final.answer --threshold 0.5
```

```python
from legion import results

team = results.majority_vote(["runs/team-n4"])                      # by="run"
solo = results.majority_vote([f"runs/solo-s{n}" for n in range(4)], by="task", k=4)
solo.maj_at_k, solo.accuracy                     # means over the scored votes
[(v.task, v.k, v.score, v.groups) for v in solo.votes]
[(v.task, v.reason) for v in solo.votes if v.score is None]  # why a vote is not scored
```

- **Grouping.** `by="run"` votes over each run's agents, per task (a team's maj@N).
  `by="task"` pools every agent of the given runs that ran the same Harbor task (`task_name` in
  its `result.json`), so k runs of one agent give maj@k over k independent seeds. Pass the
  runs to pool, for example the selected attempts of a sweep's seed cells. An agent whose latest
  Trial names no task (it failed before Harbor wrote its `result.json`) takes an earlier Trial's,
  else its run's one task (when every agent of the run ran the same one), or the one task that
  the given runs of the same task repo, dataset and revision ran and that its selector matches. So a failed seed still
  votes in its task, which is then unscored instead of a silent maj@k-1. With a list selector,
  `agent-00N` ran the N-th one. Runs of one task name from a different task repo, dataset or
  revision (or one without a task source) are not compared: their vote is unscored. A run given twice is an error.
- **Correct.** An agent's answer is correct when its reward is at least `threshold` (default 1, so
  fractional rewards count only at the threshold). `threshold` must be a finite number and `k`
  an int of at least 1; anything else is a `ValueError` (`legion results` exits 1).
- **Answer.** The first of the `answer` sources present in the Trial directory: `PATH` is a
  file's text, `PATH:KEY` a JSON file's field (`a.b` for a nested one). The default,
  `verifier/grade.json:submission` then `artifacts/app/answer.txt`, reads what the
  HuggingFaceSwarms math verifiers record and else the task's `/app/answer.txt` artifact. A Slurm
  run dir keeps only each Trial's `result.json`, `config.json`, `agent/trajectory.json` and
  `verifier/`, so there the answer has to come from the verifier's files; a local run, and the
  bucket ([in the bucket](#in-the-bucket)), also keep Harbor's `artifacts/`. Only a regular file
  inside the Trial directory is read, after following links: an agent can leave a link to any
  host file among its artifacts, and that is never read into the result.
- **Vote.** Every correct answer is one group, `<correct>`. A wrong one is grouped by its text
  with whitespace removed; a wrong answer that reads `<correct>` is the group
  `<correct> (a wrong answer)`. An empty or missing wrong answer casts no vote. The vote is
  right (1) when the correct group is the largest. On a tie, it scores the chance that a random pick among the tied groups is the
  correct one, such as 0.5 for two groups of 2. No vote cast scores 0. These are the semantics of
  the `aops-math-bench` grader the team-size study used.
- **Scored.** A vote is scored only when every voter completed with a scalar reward, every
  correct voter has an answer (one without means the answer sources miss this Trial layout),
  no voting run has `run_reasons` (such as `2 of the 4 planned agents found`, a worker relaunch
  no agent shows, or a receipt's failure, a `run_timeout` included) and the runs share one
  task repo, dataset and revision. A `RunResult` saved before `run_reasons` existed, or built
  by hand, is judged on its other fields: its reasons not about one agent, missing planned
  agents, and a run outcome that is not `completed` though every agent is.
  Otherwise its `score` and `accuracy` are `None`, `reason` says why (a run's problems start
  with its `attempt_id`) and it counts in `unscored`. So several broken runs never add up to k
  voters. Its `outcome` is the voting runs' (`completed` when every run is).
- **k.** A vote's `k` is its voters, so a task with only 3 of its 4 seeds, or a run with fewer
  agents, is maj@3 and still averages into `maj_at_k`. Pass `k` (`--k`) to score only votes with
  exactly k voters: a shorter one is unscored ("3 voters, fewer than k=4"). A longer one is
  unscored too ("more than k"): it is usually a task that more runs share or a larger team,
  and scoring a subset would mean choosing which voters to drop. Without `k`, the summary's
  `k_counts` counts the scored votes per k (`{"4": 20, "3": 2}`) and its `k` is `null` when they
  differ, so a mixed set shows.

Each vote (`MajorityVote`) has `task`, `runs`, `k`, `score`, `accuracy` (the voters' mean
correctness), `reason` (why it is unscored), `outcome`, `groups` (`<correct>` or the wrong
answer: its votes), `output_tokens` and `votes` (each agent's `reward`, `correct` and `answer`). The summary adds
`maj_at_k` and `accuracy`, the means over the scored votes, with `k` (the k asked for, else the
scored votes' when they share one), `k_counts`, `scored` and `unscored`.

## Where it reads from

Nothing is copied or written. The result is read from what the run leaves:

```
local: .legion/<swarm>-<time>/
  run.json                                    the spec, the agents and their worker, workers' crashes
  agents/_harbor/<agent>/trials/<trial>/      Harbor's result.json and verifier/
  agents/_harbor/_worker/resources/<name>/    the resources' exports
  agents/_harbor/_workers/<worker>/<incarnation>.json
slurm: RUN_DIR/
  experiment/spec.yaml, cluster.env, run.env  the spec as the run resolved it
  attempt.json                                a sweep attempt's receipt, if any
  results/<swarm>/<agent>/trials/<trial>/     Harbor's result.json and verifier/
  results/<swarm>/<worker>/resources/<name>/  the resources' exports
  results/<swarm>/_workers/<worker>/<incarnation>.json
  launch/<worker>-<incarnation>.env           one per worker launch
```

Each worker launch writes an incarnation record: its Slurm job, host and start time, and the
agents placed on it as they arrive. `ended_at` and `exit` are added once the worker has drained
(its Trials ended and were verified) or has been preempted. A worker that was killed, stopped
before its drain finished or found itself stale leaves no exit. The records decide which
launches an agent ran on, so a crash before an agent arrived doesn't count against it.

Records are trusted per worker:
- A worker with records ignores its `launch/` env files. One is written before `sbatch` and stays
  when a submission is refused.
- A worker without records keeps its launch evidence. That covers older runs and failed record
  writes. Which agents it held is unknown, so the run itself is `worker_replaced` when it
  launched twice.
- An unreadable record is still a launch with nothing known about it. The worker's valid
  records keep counting (a preemption stays `preempted`), its launch files fill in, and its
  agents count it as one of their launches.
- An agent that no record names, though `run.json` places it on a worker, is judged on that
  worker's whole history. That placement counts as a launch even when the worker left no
  history.

Spec errors are reported by field and kind only (`spec: inference.api_key_env: value_error`),
never with the resolved value.

## In the bucket

A Harbor agent's Trials are also kept in the run's bucket, so a run can be read and viewed from
the bucket alone, without the Slurm run directory:

```
<bucket>/<swarm>/<type>/<agent>/harness/results/<trial>/
  result.json, config.json         Harbor's TrialResult and TrialConfig
  agent/trajectory.json            the ATIF trajectory Harbor writes when the agent phase ends
  verifier/, artifacts/            the verifier's files (reward, grade, judgment, stdout) and the
                                   collected artifacts, such as app/answer.txt; a multi-step
                                   Trial's are under steps/<name>/; not artifacts/workspace/
                                   (below)
  success.json                     the success check's last answer, if any
<bucket>/<swarm>/<type>/<agent>/harness/sessions/, latency.jsonl
                                   the harness's raw sessions and their latency summary
                                   (docs/export.md, "Derived latency")
<bucket>/<swarm>/_workers/<worker>/resources/<name>/  the resources' exports (board.jsonl, channels.json)
```

Harbor's copy of the task's `/workspace` is not kept: a Trial's `artifacts/workspace/` and a
step's `steps/<name>/artifacts/workspace/` (a folder of that name elsewhere, such as under
`verifier/`, is kept). A coding task's checkout there holds its build trees (Cargo's `target/`,
`node_modules/`), often gigabytes, and the `local_repo` resource exports the repository itself as
`program.tar` (under `_workers/`). A file there that the run's `selector.artifact` names
(`/workspace/answer.txt`, or a step's `steps/check/artifacts/workspace/answer.txt`) is still
kept, so the controller's selector can read it; `legion export` leaves out the same files.

The worker writes a Trial's folder when it closes the Trial after its verifier ran (drain,
unassign). A preempted or cancelled Trial, and an agent's earlier Trials that rolled over
(`trial_hours`) or failed, are not kept here: only in the Slurm run dir. The worker pushes the
exports once it has drained (a preempted, abandoned or terminated worker pushes none).

What is kept leaves the machine, so every file is read without following a symlink at any level
and only inside its Trial or resource folder, and is written with every secret the worker holds
replaced by `[redacted]`:

- the env values with a secret-looking name (`KEY`, `SECRET`, `TOKEN`, `PASSWORD`,
  `CREDENTIAL`, `AUTH`) and the model key of every Trial on the worker (rotated gateway tokens
  too), the task's verifier env and the agent's MCP header secrets;
- every value of the worker's secrets file, whatever its name (`BOARD_INVITE`);
- the resources' credentials (the board's operator token and invites, agents' tokens).

Each secret is replaced as written, JSON-escaped (ASCII or not, and twice), as `repr()` and a
URL write it, and as Harbor masks it (`"abcd****xyz"`). In `config.json` and the result's
`config`, every secret env value that is not a `${NAME}` template is `[redacted]`. A file larger
than `LEGION_REDACT_MAX_BYTES` (default 1 GiB) is dropped, never kept unscrubbed. One module,
`legion.redact`, does this for every path that writes run output for others to read. The agent's
`harness/sessions/` (its raw sessions, which a restore needs) are synced as written, not redacted.

The folders have Harbor's layout: `harbor view --jobs <folder>` shows them once each run's
Trial folders sit under one job folder.

Keeping Trial results across a relaunch is still open
([#121](https://github.com/huggingface/legion/issues/121)). Until it lands, the affected agents
are reported as `preempted` or `worker_replaced` rather than scored.

Compare exported arms with `legion results <export1> <export2> --baseline <arm>`. Add
`--json` for task-aligned accuracy, derived latency, token and paired comparison data.
