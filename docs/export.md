# Export runs for viewing

`legion export` writes finished runs as a Harbor jobs folder, which Harbor's own viewer
(`harbor view`) shows: each run's agents with their prompt, full trajectory (messages, thinking,
tool calls and results), verifier output and artifacts. `--push_to_hub` also uploads the runs
to a private eval bucket ([Track evals](#track-evals)).

```sh
legion export RUN... --output_dir PATH
  [--push_to_hub]               # upload leaves to a private bucket (default: <you>/legion-evals)
  [--hub_bucket_id NS/NAME]     # that bucket instead (needs --push_to_hub; bare NAME: <you>/NAME)
  [--secrets FILE]              # an extra env file whose values are scrubbed; repeatable
  [--num_proc N]                # runs exported concurrently (default: 16)
```

```sh
legion export "hf://buckets/my-org/my-run-bucket/sweep-c62e2fdf-*" --output_dir runs-view
harbor view runs-view --jobs                  # http://127.0.0.1:8080
legion export runs/aops-sweep --output_dir runs-view --push_to_hub
```

Every option also has a hyphenated spelling (`--output-dir`, `--push-to-hub`,
`--hub-bucket-id`, `--num-proc`).

A run is one of:

- its bucket folder, `hf://buckets/<ns>/<name>/<swarm>`. A glob in `<swarm>` selects several
  runs (a sweep's attempts are `sweep-<id>-<cell>-rN`), and no `<swarm>` selects every run in the
  bucket. Agents' workdirs are not downloaded;
- a finished local bundle, such as `.legion/parallel-4-YYYYMMDD-HHMMSS`;
- a local copy of a run's bucket folder;
- a Slurm run directory or sweep attempt ([run results](results.md)). Its bucket side
  (sessions, trajectories, board) comes from the `bucket_id` of its staged
  `experiment/spec.yaml`, with `${VAR}`s filled from its `cluster.env`, then `run.env` (later
  wins). A spec without `bucket_id` falls back to the `BUCKET_ID` those files set. A bare name
  is qualified by the spec's `namespace`, else HF_TOKEN's account. A run with neither, or with
  `bucket_id: ""`, is read offline. A `bucket_id` with an unset `${VAR}` stops the export;
  set the variable in the run's `run.env`;
- a sweep root: its `rows.jsonl` names every attempt (inside the root), and each attempt's job is
  named after its cell's axes, `arm` and `problem` first, then the others by name
  (`team4__0449505ca1df8892__sweep-...-r0`; a character other than letters, digits, `.`, `_`
  and `-` becomes `-`). Two runs that make the same job name stop the export.

For large sweeps, runs are fetched and exported concurrently, `--num_proc` at a time (16 by
default; 1 is serial). The runs of a sweep that share a bucket share one Hub client.

`--output_dir` must be a new or empty folder. An attempt the sweep had not settled (`preparing`,
`running`) shows its cancelled Trials as running, not errors; one with no Trials is an empty
job.

Workers keep each Trial in the bucket as Harbor wrote it ([in the bucket](results.md#in-the-bucket)),
so a run reads from its bucket alone. For a Trial kept before that, the export builds Harbor's
`TrialResult` from the kept summary and converts the agent's Pi sessions to the ATIF
`agent/trajectory.json` with Harbor's own Pi converter (the agent's latest Trial). Its verifier
files and the board export are then only in the Slurm run directory: export the run directory, which
reads its bucket side too.

## What it writes

`<out>` is `--output_dir`:

```
<out>/<job>/config.json, result.json         Harbor's JobConfig and JobResult (one job per run)
<out>/<job>/<trial>/result.json, config.json  Harbor's TrialResult and TrialConfig
<out>/<job>/<trial>/agent/trajectory.json     ATIF; agent/pi/sessions/ holds the raw sessions
<out>/<job>/<trial>/verifier/, artifacts/     the verifier's files and the collected artifacts
                                              (not artifacts/workspace/: below)
<out>/<job>/<trial>/artifacts/legion/
  run.json      the run's and the agent's outcome (legion.results), the sweep axes
  prompts.md    the team text, the loop, final and resume prompts (the run's compiled spec)
  events.jsonl  Legion's own log of the agent: loop prompts, turns, tokens
  board.md      the message board as one timeline; board.jsonl, channels.json as exported
<out>/<job>/latency.json                     the run's derived latency (below)
<out>/<job>/latency.jsonl                    every agent's latency summary (below), one after
                                              another, including spawned agents and the optional selector
<out>/index.jsonl                             one row per Trial: job, run, status (the sweep's),
                                              run_id, run_outcome, reasons, axes, selected, agent,
                                              agent_outcome, trial, task, reward, answer,
                                              exception_type, steps, tokens, agent_tokens, trial_tokens,
                                              mode, planned_agents, stop_on_success,
                                              latency_s, agent_latency_s (seconds at the replay rates),
                                              latency_complete, worker_latency_complete, agent_latency_complete,
                                              new_prefill,
                                              selector_configured, selector_called, selection,
                                              selector_input_tokens, selector_output_tokens
                                              An empty job's row has trial: null
<out>/summary.json                            task-aligned arm summaries (legion-summary/1)
```

The index distinguishes complete worker replay from complete run replay. With a configured
selector, `latency_complete` also requires complete selector call usage.
`selection` contains the chosen agent and Trial ID when available. Missing or corrupt selector
evidence leaves worker metrics available. Conventional and controller-side selector prefill
follow the same incremental rule as worker calls. Token totals use reported input and output counts.

Harbor's copy of the task's `/workspace` in a Trial (`artifacts/workspace/`, and a step's
`steps/<name>/artifacts/workspace/`) is neither downloaded nor exported, from a bucket, a local
copy of one or a Slurm run directory: a coding task's build trees there (Cargo's `target/`,
`node_modules/`) can be gigabytes, and the `local_repo` resource exports the repository itself
(`program.tar`, with the run's other resource exports in the bucket). The files there that the
run's `selector.artifact` names are kept: its compiled spec's whenever its controller left a
checkpoint (none when that spec has no selector), else, for a Slurm run, its staged
`experiment/spec.yaml`'s as the run resolved it (`${VAR}`s filled from its `cluster.env`, then
`run.env`, or their `:-` defaults; nothing while `selector.enabled` is not true). Everything else in
`artifacts/` (`app/`, `legion/`), `agent/` and `verifier/` is exported as before.

The compiled spec comes from the controller's checkpoint in the bucket
(`controller/<swarm>/state.db`). Only its `swarms` table is read, from a private temporary folder,
because the file also holds the agents' tokens.

## Track evals

`--push_to_hub` also uploads the exported runs to an eval bucket laid out for comparing models,
benchmarks and modes:

```sh
legion export runs/aops-sweep --output_dir runs-view --push_to_hub
legion export "hf://buckets/my-org/my-run-bucket/team-*" --output_dir runs-view \
  --push_to_hub --hub_bucket_id my-org/my-evals
```

The bucket is `--hub_bucket_id`'s, given as a spec's `bucket_id`:
`NS/NAME`, or a bare `NAME` in HF_TOKEN's account. Without it, the bucket is `legion-evals` in
HF_TOKEN's account. A missing bucket is created private, and a public one is refused, checked
before the export and again after the upload. `--hub_bucket_id` needs `--push_to_hub`. An
`hf://buckets/` URL or a prefix inside the bucket is refused, since leaves always start at the
bucket's root. Each run goes to one leaf:

```
<model org>/<model name>/main/<benchmark>/<mode>/<timestamp>_<digest>/
  summary.json     metadata, primary_metric and metrics; written last
  index.jsonl      the leaf's rows of index.jsonl
  manifest.json    the runs (job, attempt, status, spec_digest, spec source) and their compiled
                   specs by spec_digest
  runs/<job>/...   the exported job, as above; `legion results <leaf>` reads it there
```

- **One leaf per Legion arm.** A leaf holds the runs of one arm as `legion results` prints it
  for the export: a sweep `arm`, else the runs' mode (`serial`, `Team@k`). A parallel run's
  arms (`S1`, `Pass@k`, `Vote@k`, `Select@k`, `Parallel@k`) share one leaf. A token-matched
  sweep, whose cells differ only in their budgets, is one arm and one leaf, as are an arm's
  problems; each seed arm gets its own. Two configs of one mode, model and benchmark exported
  together are one arm, as `legion results` prints them (each task's scores averaged); the
  export prints a note naming the settings they differ in. An arm whose runs would need two
  paths (two models, benchmarks or team sizes) is not tracked ("not tracked: arm NAME spans
  ...": export them separately), nor an arm with a run that is not tracked.
- **Path parts** come from the runs' compiled specs: the controller's checkpoint in the run's
  bucket (`controller/<run>/state.db`, which HF Jobs and Slurm controllers both push), `run.json`
  for a local run, and else, for a Slurm run read offline or without a checkpoint, its
  `experiment/spec.yaml` compiled here (manifest.json says which). The model is the types'
  (`mixed/<hash>` when they differ), the revision is the types' `inference.revision` as one
  safe segment (`refs/pr/3` -> `refs-pr-3`), else `main`, the benchmark is the task's `dataset` name when it has one (also in
  `dataset_config`), else the task repo's name, and the mode is the spec's `mode:` with its
  planned agents k (as the index rows give them): `serial`, `parallel@k` or `team@k`
  (`team@dynamic` when spawned agents leave k unknown). A run without `mode:` is not tracked.
- **Leaf name**: the start of the leaf's newest run (a sweep attempt's start, else its
  job's), UTC to the millisecond, then the first 8 hex digits of a digest of the leaf's runs
  (each job, attempt and status) and the replay rates its latency is at, e.g.
  `2026-12-01T09:30:00.000_1a2b3c4d`. The full digest is in `manifest.json` and
  `summary.json`. A run with no known start is still in the leaf. The digest leaves out the
  Legion version and `--secrets`, so the same runs keep the same leaf name; the rest of the
  path comes from the Legion that exports them. Tracking again skips a leaf whose
  `summary.json` is there ("already tracked") and uploads again one without it (an upload that
  stopped). A leaf whose runs ended later since it was tracked (a stopped run resumed) is
  refused: delete it to track them again. Other runs, or the same runs at other replay rates,
  make another leaf, even with the same newest start, so two exports of other runs or rates
  never write to one leaf (bucket writes are not transactional). Tracking again never rewrites
  or re-redacts a leaf: delete it first. A retried cell or a new run makes a new leaf beside
  the old one.
- **Score**: copied from what `legion results` computes on the export
  ([single-mode results](results.md#single-mode-results)), never computed here. Each arm
  `legion results` prints by accuracy gets an entry (`name: accuracy`), and each arm it prints
  by reward gets one too (`name: reward`). Both entries have `value` (the mean) and `params`
  (its `ci95` and `tasks`). The two sets of arms are the same except in a parallel leaf: there
  the accuracy arms are `S1`, `Pass@k`, `Vote@k` (and `Select@k` with a selector), and the
  reward arms are `Parallel@k`, `S1` (and `Select@k`); a first-success run has
  `Pass@k` and `Parallel@k` only (in a sweep, `ARM S1`, ... and `ARM`). Each arm also gets the
  derived latency (`name: latency_s`: mean, with
  its median, ci95 and tasks) and token means (`output_tokens`, `total_tokens`). `reducer` is
  the arm's name, and metadata `rates` holds the token rates the latency uses.
  `primary_metric` is the accuracy entry of the arm the leaf's mode names: `serial`,
  `Pass@k` for `parallel@k` (every parallel run has it, races included), `Team@k`. For
  `team@dynamic` it is the `Team@k` of the agents the team ran. In a sweep it is the arm as
  `legion results` names the arm's runs (`ARM Pass@k`, else `ARM`). The leaf's other arms
  are only extra entries; a leaf without that arm isn't tracked. A sample is a task:
  `total_samples` is the primary arm's task count, `scored_samples` its scored tasks, and
  `status` is `success` when they are equal, else `error` (fewer scored than total). A leaf
  with no scored task is not uploaded ("not tracked: arm NAME (0 scored tasks of N)").
- **Metadata**: the leaf's arms and the settings that tell configs apart (agents, output
  budget, reasoning effort, loop limits, tools, board, `stop_on_success`, endpoint), each null
  when the leaf's runs, or a run's roles, disagree (a token-matched sweep's budgets), and so is
  the `spec_digest`, a hash of the compiled spec (infrastructure included) without the run
  name, task selector, endpoint URLs, board Space and the `tools_dir` / `resources_dir` paths
  a Slurm sweep stages per cell (the folders' content hashes stay in), so a sweep's cells of
  one config share one digest and one spec in manifest.json. manifest.json's specs are
  copies with the runs' secrets redacted, so a digest may not reproduce from them.
  `temperature`, `top_p` and `top_k` are the sampling the agents sent, as the controller
  pinned it (`resolved_model`, the model's Hub `generation_config.json` defaults included),
  else the spec's `inference`; null when none was sent. `revision` is the types'
  `inference.revision` as the spec pins it, else null: legion never claims a commit it did not
  pin. `inference_endpoint` is the spec's `{hf_router: ...}` or `{hf_jobs: ...}` block, null for
  `urls` (a Slurm run's node addresses). `context_length` is the window the model is served
  with, as the controller pins it (`resolved_model.context_window`, e.g. vLLM's `max_model_len`),
  else the spec's `inference.context_window`. A spec compiled offline (a Slurm run without its
  bucket checkpoint) has only what the spec itself sets: no pinned window or Hub sampling
  defaults.
- Only a sweep's selected attempts are tracked. A sweep with a cell not settled yet (`pending`,
  `preparing`, `running`, ...), a sweep attempt folder in such a phase, or a local run that has
  not ended is refused before anything is exported. A Slurm or bucket run has no end marker:
  track it after `legion stop`. A run without a spec, `mode:` or task repo, or whose
  spec doesn't compile, is skipped ("not tracked: NAME ..."). So is a Slurm run whose spec
  sets a `tools_dir` or `resources_dir` outside the run (or reached through a link out of
  it), or one with an unreadable file: the export hashes their content offline. A run with no
  Trial, which `legion results` leaves out, joins the one
  leaf of its path and sweep arm; with no such leaf it is skipped ("no scored rows"). Each
  leaf's line is printed as it is uploaded.

## Derived latency

A run's wall-clock time depends on serving load (queueing, batching, a slow lane), so the export
also gives a derived latency: each agent's raw harness sessions (`harness/sessions`) replayed under
the five rules of Appendix C.2 of the Avalon-M1 report (https://www.gr.inc/avalonm1.pdf), which
follows the Claude Opus 5.5 system card. It is time at reference serving speeds, not wall clock:
it can exceed the run's real duration (a fast endpoint) or fall short of it (a slow one).

`latency.json` holds `latency_s` (the run's), each agent's clock under `agents`, the
`critical_agent`, the rates, and the replayed `call_output_tokens` by agent. `missing_sessions`
names agents with absent or skipped session files and Antigravity agents whose SQLite
sessions cannot be replayed. `incomplete_agents` includes clocks that depend on missing
evidence. `board` records whether board evidence was supplied, `independent` indicates
parallel mode, and `skipped` counts unreadable evidence from the agents, selector, and board.
Missing required evidence makes the corresponding clock a lower bound.
An explicit `mode: parallel` needs only the independent worker streams. If the computation fails, `latency.json`
holds `latency_s: null` and the `error`, and the export goes on. Each index row has the run's
`latency_s` and its agent's clock, `agent_latency_s`.

1. **Model calls.** Each agent has its own clock. A call adds `n_in / prefill_rate + n_out /
   decode_rate`: `n_out` is its output tokens, reasoning included; `n_in` the prompt tokens new
   to the context, its prompt (cached tokens included) minus the previous call's in the same
   session file. The whole prompt is charged on a session file's first call, after a
   compaction, or when the prompt shrank. A Pi compaction is a call: its prompt in full and its
   output.
2. **Tools.** A tool adds its measured execution time; tools that overlap (a harness running
   read-only tools concurrently) add the union of their intervals, not the sum.
3. **Waiting is free.** Only calls and tools add time: idle time between turns adds nothing,
   nor does a `message_board.wait` call (a blocked wait for messages).
4. **Messages.** A spawned agent starts at its parent's clock at the spawn. An agent moves its
   clock to the sender's clock at the send, if that is later than its own, when it is shown a
   board message or gets a `spawn.prompt` (a child's report to its parent, or a parent's prompt to a
   child). Replay joins the sender's post result by message ID and falls back to the board's
   `created_at` for uncaptured posts. New wake prompts record the delivered IDs. Older
   prompts resolve each of their notice lines against the board.
5. **Latency.** The run's is the largest clock over its agents. For a parallel run or a team
   with a selector, the controller adds a `_selector` stream. Its `after` field names the workers
   whose completed clocks it joins. Its calls add prefill and output time to the largest
   worker clock. Rule 1 charges the first prompt in full and the growth of the retry prompt.
   A shorter retry prompt is charged in full. Provider cache counts are recorded for reference.
   A corrective retry asks for the choice alone and generates at most 128 tokens when thinking
   is disabled. Both calls contribute to the same replay stream.
   The controller writes this stream to the run's `latency.jsonl` in the local bundle or
   bucket. Export combines it with the worker streams and preserves the selected Trial ID.
   Missing selector usage leaves Select@k and Select(Team@k) latency unscored while worker metrics can still replay.
   Selector prompts can include ATIF tool calls and bounded tool observations alongside agent
   messages. The context window sets the candidate text budget when it is known.

A final round joins all participating pre-final clocks when its stop reason is `quiet`,
`agents_done`, `max_rounds`, `agent_output_tokens`, or `agent_usd`. Deadline and manual
releases can reach each participant independently. Legacy events without a reason
replay without a final-round join.

The rates are the report's 15,000 (prefill) and 50 (decode) tokens per second. Each agent's
summary in `<job>/latency.jsonl` counts tokens, so `legion.latency.derive` re-rates a run.
`legion export` always uses these rates, so `latency_s` compares across exports and tracked
leaves; `legion results --prefill-rate/--decode-rate` re-rates an export. The summary
contains task-weighted accuracy, complete derived latency, output and total tokens, and bootstrap
intervals. Declared modes supply their natural arms. Sweep rows use `axes.arm` for
additional grouping. See [single-mode results](results.md#single-mode-results) for the
metrics and a worked command.

What each harness records, and what is approximated:

| | Pi | Codex | Claude Code |
|---|---|---|---|
| calls | each assistant message's `usage` | each `token_count` (`last_token_usage`) | each assistant `message.id`'s `usage` |
| compaction | `compaction` records with their `usage`: charged | a `compacted` marker: the next prompt is charged in full; the summary call has no usage, so it is not charged | a `compact_boundary` marker: as Codex |
| tool time | `durationMs`: exact | call item to output item (record times) | `tool_use` entry to `tool_result` entry (record times) |

- The previous call's output counts as new prompt tokens of the next call (at the prefill rate,
  about 0.3 % of its decode time).
- Rule 2 uses the measured intervals, so read-only tools that a harness ran one after another
  count in full.
- Rule 3: a wait the agent writes itself (`sleep`, a polling loop) counts as tool time.
- Rule 4: a board message counts as shown when its ID appears in a tool result or a prompt's
  delivered message IDs. Legacy notices resolve to the newest message for each named sender
  in the thread before the prompt. Replay joins to the sender's post tool result when captured.
  The board timestamp is the fallback and can shift the join under clock skew. A
  `spawn.prompt` arrives as the target's next prompt after the call returned. A spawn happens when the parent's
  `spawn.spawn` result names the child, or just before the child's first event when that is
  earlier (or no result names it); the parent
  comes from the child's `session_started` event. `legion prompt --children` is the operator's,
  not an agent's, so it moves no clock.
- A Claude Code Task subagent's calls (its sidechain) are charged as calls of their own context
  on the agent's clock, one after another even when several ran at once, and its tools count as
  the agent's tools (in the union); the Task tool's own wall time is not counted, as it holds
  the subagent's calls at real speed.
- A tool call is classified by the first `legion-tool NAME` its command runs: words in its
  arguments (a report that mentions `message_board.wait`) do not change it.

**How it is computed.** Pass 1 turns each agent's session files into a summary that keeps no
text. The worker records it at the end of every burst, reading only the lines the burst added, as
`harness/latency.jsonl` next to the sessions it syncs. The export uses that record when it still
matches the sessions (its header's `sources` gives the bytes read of each file), and otherwise
reads the session files line by line itself (a process pool for many agents, at most as many as
its CPU quota allows and 16): older runs, or sessions that changed after the agent's last burst.
Both give the same summary. The export writes every agent's summary one after another to
`<job>/latency.jsonl` (each starts with its header line), scrubbed as it comes. Pass 2 indexes
the board once, builds a graph of agent steps and dependencies, and replays in topological
order at the given rates. Wall times and agent names break ties. Contradictory edges in a
cycle fall back to wall-clock order for the affected lane head and mark its clock incomplete.
The summary format, `legion-latency/1`, one JSON
object per line, times in epoch seconds and tokens (not seconds); pass 2 refuses another
format:

| line | fields |
|---|---|
| header (first) | `format`, `agent`, `harness`, `parent` (null in the worker's record; the export sets it from legion's event log), `skipped`, `sources` (bytes read of each session file) |
| selector header | `format`, `agent: _selector`, `after` (workers to join), `model`, `selected` (agent and Trial ID), `sources`, `skipped` |
| `call` | `ts` (call or selector batch completion), `new` (new prompt tokens), `out` (output tokens). Selector calls also record `prompt_tokens` and `cached_prompt_tokens`. |
| `tool` | `start`, `ts`: tools ran then (disjoint; waits left out) |
| `prompt` | `ts`, optional `message_ids` and `prompt_ids`, `final` (round ID, reason, participants), or legacy `notice` / `notices` |
| `posted` | `ts`, `ids` (messages returned by the sender's post tool) |
| `seen` | `ts`, `ids` (board messages in msgboard's serialization), `refs` (`[id, sender]` from compact lines) |
| `spawned` | `ts`, `child`: a `spawn.spawn` result named it |
| `sent` | `ts`, `to`: a `spawn.prompt` to that agent returned |

## Secrets

Every file goes through one writer, which replaces these with `[redacted]`:

- every value of each `--secrets FILE`, whatever its name (a missing file stops the export);
- the exporting shell's secrets (secret-looking names: `KEY`, `SECRET`, `TOKEN`, `PASSWORD`,
  `CREDENTIAL`, `AUTH`);
- per run, the values in its run directory's `run.env`, `cluster.env` and `board.env` under
  secret-looking names, names with `INVITE`, or names its spec gives secrets (`api_key_env`,
  `token_env`, `secrets:`);
- Harbor's masks of a secret (`abcd****xyz`), anywhere;
- anything shaped like a Hub, OpenAI, Anthropic, GitHub or Slack token, also right after a JSON
  escape or with a Markdown-escaped `_`.

Each value is replaced as written, JSON-escaped (twice too), as `repr()` and a URL write it, and
as Harbor masks it. Nothing is read through a symlink or from outside the run. Each run's job is
built in a staging folder, checked for anything the writer would replace, and only then moved
into `--output_dir`.


## Token accounting

Each index row carries `tokens` (run total), `agent_tokens` (all of that agent's
Trials), and `trial_tokens` (that Trial), or null when unavailable. Run and agent
totals repeat on each Trial row and must not be summed across rows. The same
summaries appear in `legion results` JSON; vote rows include `output_tokens`.

Legion's cumulative per-agent `run.json` tokens take precedence over worker
events, followed by the sum of Harbor Trial results. Events include final turns
and span Trial rollovers: duplicate event IDs are ignored, per-turn deltas are
summed, and cumulative snapshots establish a baseline or fill gaps. A counter
reset is accounted for when it is observed; snapshot-only logs without a worker
incarnation marker cannot always distinguish a reset from an out-of-order event.
For older events without snapshots, deduplicated per-turn deltas are used. Harbor's `n_input_tokens` includes cache reads and writes, so its
`total_input` is known but `input`, `cache_write`, and `reasoning` are unknown. Any total
with a missing contributor or field is null. Removed agents contribute to the run
total but do not become result agents or voters. `input` is uncached input, `cache_read`
and `cache_write` are separate input categories, and `total_input` is their
sum. `output` includes `reasoning`; never add reasoning to output. These are
provider-reported usage totals, not unique context tokens. Latency's incremental
prefill instead estimates changes in full prompt length across calls and is not
interchangeable with uncached input.
