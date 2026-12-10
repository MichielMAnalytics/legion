# Loops, final rounds and the budget stop

A type's `loop:` keeps its agents prompted on a cadence until a condition fails, then runs one
final round and leaves them idle. `limits.budget_usd` is a hard stop for the whole swarm.

Code: `models.py` (`LoopSpec`, `LoopMeta`, `LoopStartCommand`, `LoopStopCommand`,
`LoopStatus`), `controller/loop.py` (the engine), `worker/agents.py` + `worker/loop.py` (the
worker side and rendering), `cli.py` (`legion stop --final`, `legion status`).

## Spec

```yaml
loop:                          # a Harbor spec's run loop; a role's own `agents.roles.<r>.loop` replaces it
  prompt: "Round {round}: claim and paint. Repeat until the result says you are done."
  # or prompt_file: prompts/round.md (read by `legion launch`, relative to the spec)
  start_prompt: "Read the task, then claim and paint."   # optional: round 1's prompt instead
  every: turn_end            # turn_end (default) | a duration: 30s, 2m
  on: [message_board.mention]        # wake-ups from the board resource (see "Wake queue")
  wake:                      # how wake-ups spend rounds (all optional; these are the defaults)
    min_gap: 30s             # per agent, between two wake prompts; wakes in between coalesce
    max: 10                  # wake prompts per agent per run of the loop (null: no cap)
    # window: 10m            # set: `max` per this window instead of per run
    counts_as_round: false   # true: a wake prompt is a round and counts toward max_rounds
  while:                     # all set conditions must hold
    until: 2h                # wall time since the loop started (type-wide); or a clock time: 2026-10-28T20:00Z
    until_from: launch       # launch (default) | first_turn: count a duration `until` from the type's first turn
    quiet: 45s               # stop once every agent has been idle, nothing pending, this long (type-wide)
    max_rounds: 400          # loop prompts per agent
    budget_usd: 12           # the type's total cost (type-wide)
    agent_usd: 0.05          # per agent; alternatively use a mapping by model id (see below)
    agent_output_tokens: 32768  # per agent: output tokens, every model counted
  final:                     # optional: one last prompt per live agent once the loop stops
                             # (at once for an agent that reaches while.agent_output_tokens)
    prompt: "Final round: submit your best result with submit_final."
    # or prompt_file: prompts/final.md
    agent_output_tokens: 2048  # fresh per-agent final-round allowance
    reserve_usd: 0.60        # held back from limits.budget_usd for this round
    # timeout: 15m           # optional bound on the final phase (default: max(15m, 2 * turn_timeout + 3m))
limits:
  budget_usd: 15                 # hard stop for the swarm (below)
```

| field | meaning |
|---|---|
| `prompt` / `prompt_file` | the loop prompt, a template rendered on the worker (placeholders below); one is required |
| `start_prompt` | optional: each agent's round 1 of a run of the loop (same placeholders), when it must differ from later rounds' `prompt`. Also any wake prompt before round 1; a round 1 that was deferred or dropped goes again with it. Unset: round 1 is `prompt` |
| `every` | `turn_end`: the next loop prompt as soon as the agent's turn completes. A duration: an idle agent gets the next one that long after its previous loop prompt was sent |
| `on` | wake sources (`message_board.mention`, ...: the board resource's events): a wake queues the loop prompt early (2 s debounce). `world.*` needs a world. Write it plain: `legion launch` reads specs with YAML 1.2 booleans (only `true`/`false`), so `on:` stays a key |
| `wake.min_gap` | per agent: at least this long between two wake prompts (default `30s`; `0s` turns it off). Wakes that arrive in the gap are coalesced into one prompt when it ends |
| `wake.max`, `wake.window` | per agent: at most `max` wake prompts (default 10) per run of the loop, or per `window` when set; `null` for no cap. Past it, wakes are ignored (`wake()` returns false) |
| `wake.counts_as_round` | default `false`: a wake prompt is not a round. It carries the current `{round}`, does not advance it and does not count toward `max_rounds`; `wake.max` caps it instead. `true`: a wake prompt is the next round |
| `notices` | default `false`. `true`: the round prompts name the board notifications since the agent's last round in one line after the rendered prompt (see "Notices") |
| `while.until`, `while.budget_usd`, `while.quiet` | type-wide: when one fails the loop stops for every agent of the type, then the final round |
| `while.until_from` | `launch` (default): a duration `until` counts from the loop's start. `first_turn`: from the type's first turn (see "Stopping"); needs `until` as a duration |
| `while.quiet` | a duration: the loop stops (reason `quiet`) once every agent of the type has been idle with nothing pending that long (see "Stopping") |
| `while.max_rounds`, `while.agent_usd`, `while.agent_output_tokens` | per agent: the agent leaves the loop; when every agent has left, the loop stops. `agent_output_tokens` caps the agent's output tokens without a price (e.g. a self-hosted model). Turn usage is counted on `turn_ended` / `turn_interrupted` before any wake or next prompt, so an agent at the cap leaves the loop immediately and receives no further loop prompts, notices or board wakes; with `final` set it gets its final prompt right away, while its teammates loop on (see "Final round"). For Pi (`harness: pi`), a per-turn extension clamps each model call's output limit to the remaining budget and aborts the turn cleanly once cumulative output tokens reach the cap (reported as `reason: agent_output_tokens`, not a turn error); a tool call cut off by that last clamp is not run, and its result tells the model its budget is used up and to give its best final answer (instead of Pi's "Re-issue the tool call with complete arguments"; a cut at the per-call `max_tokens` keeps Pi's text); a text-only answer cut off at the budget is kept as a finished message (`stopReason: stop`, `rawStopReason: length`), so Pi does not compact at the start of the next turn and spend that turn's allowance on a summary, and the turn is logged as capped (`reason: agent_output_tokens`); behind a gateway (`resources.gateway`), further calls receive HTTP 402; worker-side `turn_end` loops also stop locally at the cap. The `final` round is exempt from this cap and can have its own fresh allowance (below). It counts provider-reported usage only: a model server that reports none never reaches the cap, so pair it with `max_rounds` or `until` |
| `final.prompt` / `prompt_file` | sent once to every live agent (`idle` or `stuck`) when the loop stops (any reason except a stop with `final: false` (`POST /swarms/{swarm}/loop`) and the hard budget stop), or earlier to an agent that reaches `while.agent_output_tokens` while the loop runs. Word it so it reads right at either point (not "the run is ending") |
| `final.agent_output_tokens` | optional positive per-agent output-token budget for the final round, independent of the main loop budget. Unset: no final output cap. Pi clamps model calls and finishes cleanly at the cap; the gateway rejects further calls with HTTP 402. Provider-reported usage is required |
| `final.reserve_usd` | subtracted from `limits.budget_usd` to get the point where loops stop; summed over the types that have a final round |
| `final.timeout` | optional duration bounding how long the final round waits for lingering or stuck agents before sending `stop` to any still-working agent and finishing the loop (default `max(15m, 2 * turn_timeout + 3m)`) |

Every field is optional except a prompt; a type without `loop:` is never re-prompted.

### Placeholders

The worker fills these in `prompt` and `final.prompt`, at send time:

| placeholder | value |
|---|---|
| `{round}` | this prompt's round (1, 2, ...; the final prompt carries the last round) |
| `{elapsed}` | minutes since the loop started (`until_from: first_turn`: since the first turn; 0 before it), rounded |
| `{wall}` | `while.until` in minutes, or `none` |
| `{spend}` | the agent's cost so far in USD, 3 decimals (worker-side, same price table as the controller) |
| `{cap}` | the agent's `while.agent_usd`, 2 decimals, or `none` |
| `{why}` | what sent it: `start`, `turn_end`, `every 120s`, `wake: message_board.mention`, `retry after error`, `final: max_rounds` |
| `{last_summary}` | the agent's last reply; `(none yet)` before any. A turn that stopped early (`max_turns`, `max_budget_usd`, an error) sets it to `previous turn ended (<reason>) after N tool call(s) without finishing (last calls: a, b, c)` instead, so the next prompt never repeats an older turn's summary |
| `{workspace}` | the agent's workdir at its last push: `12k files, 340 MB; largest: snaps/ 9k, src/ 2k` (sync excludes and `workdir.ephemeral` left out), or `not measured yet` |

Anything else in braces, and format specs such as `{cap:.2f}`, is left exactly as written, so
JSON and code in a prompt survive.

## How it runs

The controller runs a loop engine next to the reconcile loop: one tick per second
(`LEGION_LOOP_INTERVAL`). A tick first checks the budget, then for each type with a loop
evaluates `while` and sends what is due. Every controller-sent prompt goes through the
bulk-prompt path (`POST /swarms/{s}/prompts` with `state: idle, skip_pending: true`): an agent
that is working or already has an undelivered prompt is skipped, so prompts never stack, and
every turn is admitted under the provider's `max_working` like any other prompt.

**Who re-prompts on `turn_end`** (`legion status` shows it as the mode):

- `worker` (provider without `max_working`): the controller sends one `loop_start` command per
  agent. The worker then sends the rendered prompt when the agent is
  idle and again each time a turn ends `completed` (or at `max_turns`), with no controller round trip (no idle gap
  between turns). It stops at `max_rounds`, at the `until` deadline, on
  a `loop_stop` command, or after 3 failed turns in a row (a failed turn is retried after 2 s).
  A turn that failed on the model transport (`timeout`, `model_transport`) is retried with
  backoff and not counted, up to 20 in a row; each one after that counts.
  A turn that ends at the type's `max_turns` is not a failed turn, on either side. Each one is
  a `loop_max_turns` event.
  Each prompt it sends is a `loop_prompt` event, which is how the controller counts rounds. An
  agent idle for 30 s with no loop activity (a lost command, a relaunched worker) gets its
  `loop_start` again; the command is idempotent.
- `controller` (a duration `every`, or `turn_end` under `max_working`): the controller sends
  each round itself, on the `turn_ended` event or when `every` has passed. Under `max_working`
  this matters: a worker-side loop would keep its slot from turn to turn and starve the agents
  queued behind it, while controller-sent rounds queue FIFO with everybody else's. A `turn_end`
  round whose prompt never started a turn (deferred by a draining worker, or lost) is sent again
  after 30 s. Turns that failed on the model transport do not count toward the 3 failed turns
  for 30 min after the first of them in a row; after that each one counts.

In either mode, an agent whose harness fails to start 3 times in a row for the same reason on
its worker's infrastructure, with no turn between, leaves the loop with that reason. The worker
sends `loop_stopped {reason, round, active, start_failures}`. Today the only such reason is
`egress_probe_failed`, when Harbor's egress kernel probe keeps failing on a docker or podman
worker ([Slurm](slurm.md#containers-enrootpyxis)). `legion sweep` ends the attempt as an
infrastructure failure with that reason and retries it ([sweeps](sweeps.md)).

**Rounds.** A round is one loop prompt to one agent. The counter is per agent; `max_rounds`
counts loop prompts (not the final prompt, and wake prompts only with
`wake.counts_as_round: true`). In controller mode
an agent leaves the loop at `max_rounds` only once its last round's turn ended, so a queued
round is never dropped. When the controller does drop undelivered loop prompts (a loop stop, a
handover to the workers, the budget stop) their rounds are taken back: only delivered prompts
count.

**Stopping.** The loop stops when a type-wide condition fails (`until`, `budget_usd`, `quiet`, the
budget threshold), when every agent has left it (`max_rounds`, `agent_usd`, `agent_output_tokens`,
`errors`, `egress_probe_failed`; the reason is theirs if they agree, else `agents_done`), on `legion stop --final`, or
when `loop:` is removed from the spec (no final round then). Stopping drops the type's
undelivered loop prompts (and early final prompts, when no final round follows) and sends
`loop_stop` to worker-side loops.

`until` is a duration since the loop started (`2h`) or an ISO-8601 clock time
(`until: 2026-10-28T20:00Z`, or with an offset like `+02:00`; no zone means UTC). A clock time
ends the loop when `now >= until` whatever the start time, so the final round can be scheduled
for a wall-clock moment. `{wall}` is then the minutes from the loop start to that time.
A re-apply that moves `until` past now reopens a loop that ended on it (same run: start time
and rounds kept; a new final round at the new deadline), unless it was stopped by hand, is
under the budget stop, or no agent can loop again (the type at its `budget_usd`, or every agent
at `max_rounds`, `agent_usd`, `agent_output_tokens` or out).

`until_from: first_turn` counts a duration `until` from the type's first turn instead of the
loop's start, so a worker that waits in a queue (Slurm, a busy machine) does not eat the team's
time. The first turn is the first `turn_started` the controller receives from any agent of the
type in this run of the loop, whatever prompted it (round 1, a resume prompt, a hand prompt);
a team's clock starts with its first agent, not its last. Until then `until` cannot end the
loop, loop prompts carry no start time (`{elapsed}` is 0) and worker-side loops get no
deadline; at the first turn every running worker-side loop gets its `loop_start` again (same
run, so its round count stays) with the start time and the deadline, after the reports in the
same event batch. That `loop_start` is a refresh (`refresh: true`): the worker applies it only
to a loop of that run that is still running, keeping its error counters, and never restarts
one that ended. A new run of the loop (`POST /swarms/{swarm}/loop` start) waits for a new first turn.
`limits.run_timeout_seconds` still counts from the launch. `GET /swarms/{s}/loop` shows the
time as `first_turn_at` (also with `launch`), and the swarm stream gets `loop_first_turn`.

`quiet` stops the loop (reason `quiet`, then the final round) once every agent of the type has
been settled for that long, as the controller sees it on every tick. Settled: idle, with no
undelivered prompt, no `loop_start` in its worker's queue, no worker-side loop running or
stopping (a `loop_stop`, e.g. for a mode change, not confirmed yet; at most 60 s), no queued
wake, no board notice not yet named in a round (`notices: true`) and no hold. The
window opens at the first tick that sees every agent settled and restarts whenever one is
not, or has activity (a loop prompt sent or taken, a turn's end, the idle time of its
heartbeat), so time spent queued, unknown or working never counts, and an idle heartbeat
that comes before its turn's events cannot backdate it. An event batch's turn state and its
loop bookkeeping are applied with no tick in between, so a turn that starts and ends between
two ticks restarts the window. An agent that is working, not placed
yet, unknown or dead keeps the loop going, so does a held one (a pause never ends a loop).
Agents already out of the loop (`max_rounds`, ...) count as settled when idle; the wake and
the notices queued for one are dropped when it leaves (no round would deliver them). A `stuck`
agent (whose timed-out turn was killed) with no `resume_prompt` remaining also counts as settled. A `turn_end` loop run by the workers never goes quiet while
those loops run (they re-prompt at once): `quiet` is for a board-driven team
(`every: 24h`, `on: [message_board.*]`) that has stopped talking.

**Undelivered prompts.** A worker that takes a loop prompt and then defers it (draining,
stopping) reports `prompt_deferred` with the prompt's `{kind, round}`: the controller undoes
what the prompt advanced and sends the same prompt again (the same round number, the final
prompt again), without counting another round. A final prompt that no worker took within 30 s is sent again too (never once its turn has started or ended); both go through `skip_pending`, so a
retry never joins a running turn or stacks on a queued prompt.

**Final round.** Then, if `final:` is set, every live agent (`idle` or `stuck`) gets the final prompt once: after
its worker confirmed the `loop_stop` (or 60 s passed), and only when it is not working, so the final
prompt never joins a loop turn. Agents that are dead are skipped. When every final turn has
ended (including one that hit `turn_timeout`), the loop is `done` and the agents stay idle (or stuck).
If any agent is still unfinished or working after `final.timeout` (default `max(15m, 2 * turn_timeout + 3m)`),
the controller sends `stop` to each still-working agent, marks unfinished final rounds `skipped` and finishes
the loop (`final_done` with `note: "final timeout after ..."`). Final-round spend and output tokens are exempt from the `while` per-agent caps.
`final.agent_output_tokens` optionally sets a separate fresh output allowance for each agent;
final usage remains included in total token accounting.

**Early final round.** An agent that reaches `while.agent_output_tokens` while the loop runs and
other agents of its type are still looping gets the final prompt at once, under the same rules
(its worker-side loop's stop confirmed, the agent idle or stuck, sent again if no worker took it
within 30 s), with the `final.agent_output_tokens` allowance. It is its own final round
(`why: final: agent_output_tokens`, `final_id` `<run>:cap:<agent>`, the agent its only
participant), so the round at the loop's stop skips that agent; a dead agent is left for that
round to decide. `final.timeout` bounds it from its first send: past it the agent gets `stop`,
its undelivered final prompt is dropped and its final round is `skipped` (event
`final_timeout {type, agent, after_s}`), while the others go on. A stop with no final round to
come (`final: false`, the hard budget stop) and a re-apply that removes `final` drop undelivered
early final prompts like loop prompts. When the last looping agents stop together (every agent
out of the loop), the loop's final round reaches them as before. A loop without `final` is
unchanged: the capped agent just stays idle.

Which prompts make a turn is decided where the harness takes them: the turn server takes every
queued prompt for its next turn and only then reads that turn's budget, and the worker binds
the prompt IDs and loop kind sent so far to that turn; a prompt that comes after is the next
turn's. A turn that joins a wake and the final prompt is the final round's, whatever order they
came in. `turn_ended` and `turn_interrupted` say whether the turn was a final round's (`final`),
so the empty turn of a spent wake never settles a final round.

**Budget stop** (`limits.budget_usd`, swarm-wide, removed agents included; also checked at
spawn):

1. At `budget_usd - sum(final.reserve_usd)`: event `budget_stop {phase: final_reserve}`, every
   pending prompt of the swarm is dropped, every running loop stops (reason `budget`) and the
   final rounds run.
2. At `budget_usd`: event `budget_stop {phase: hard}`, loops and final rounds end, pending
   prompts are dropped, every placed agent gets `stop` (its harness is killed, it stays
   assigned), and the prompt routes answer 409 until the budget is raised.

While the hard stop holds, no pending prompt is delivered to any worker, a relaunched worker's
resume prompt is held as a pending prompt instead of riding in the assign, and any agent seen
working again (a worker that crashed before its `stop` arrived) gets `stop` again, at most every
30 s. Re-applying the spec with a budget above the cost lifts the stop (`budget_cleared`); held
prompts are then delivered. Cost is
what the controller's ledger knows, which is updated by heartbeats (every 30 s), so the overshoot
is bounded by about one heartbeat of spend of the working agents.

**Live settings.** `legion launch` with a changed `loop:` takes effect at the
next tick: controller-side settings (`every`, `while`, `final`) are read every tick,
and worker-side loops get a fresh `loop_start` with the new prompt and limits (`loop_updated`
event). The mode is recomputed on every tick from `every` and the provider's `max_working`, so a
re-apply can move the cadence: worker to controller sends `loop_stop {reason: mode_change}` and
the controller prompts an agent only after its worker confirmed (or 60 s passed); controller to
worker drops the type's queued loop prompts before the `loop_start`s go out, and since they
were never delivered their rounds are taken back, so the `loop_start` carries the rounds actually
sent. Removing `final`
while the final round is in flight ends it (`final_done`, note "final removed from the spec");
its final prompts not yet fetched by a worker are dropped, and one already fetched is not sent
again. Any end of a final round (also a stop with `final: false` during it, and the hard budget stop)
drops its undelivered final prompts.
A stopped loop stays stopped until the loop is started again (`POST /swarms/{swarm}/loop`; no CLI command). `limits.budget_usd` is live too.

**Restart.** Loop state is in the controller's SQLite (`loops`, `loop_agents`, `swarm_flags`),
so a controller restart resumes the loops; only queued wake-ups are lost.

### Pause and resume

A hold (`legion stop`) stops new work reaching some agents without ending their loop. Unlike
`legion stop --final` it resets nothing and runs no final round.

```
legion stop demo --type ds --reason "provider maintenance"      # one or more --type / --agent
legion stop demo --agent ds-0003 --interrupt --reason "look"    # also stop the turn in flight
legion stop demo                                                # no --type/--agent: every type
legion launch demo --type ds                                    # no --type/--agent: every hold
```

`legion stop demo --release` also frees the compute (docs/live.md "Lifecycle").

While an agent is held (its type or its name is held):

- the `commands` poll hands it no prompt: loop rounds, notices, hand prompts, spawn kickoffs and
  a relaunched worker's resume prompt stay queued and go out on the first poll after `resume`;
- the loop engine skips it: no round is sent or counted, loop errors ignore
  turns that end during the hold, and queued wakes stay queued (delivered after `resume`).
  Type-wide conditions keep running: `while.until` is wall-clock time and can end the loop
  during a hold (its final prompts then wait for `resume`);
- a worker-side loop gets `loop_stop {reason: held}` once; after `resume` it gets a
  `loop_start` of the same run, so its round count goes on;
- `--interrupt` sends `stop` (the hard budget stop's command) to its turns in flight, after a
  `loop_stop` to an active worker-side loop (else the worker would re-prompt the cut turn). It
  cuts only the named types and agents, also when they were already held. A
  hand prompt whose turn `--interrupt` cuts is lost, as with `stop`.

Holds are stored in `swarm_flags` (a controller restart keeps them). Events on the swarm stream:
`paused {types, agents, reason, by, auto, interrupt}` and `resumed {types, agents, by, auto}`
(only the names a call actually changed). `GET /swarms/{s}` has
`status.held: {types: {T: {since, reason, by, auto}}, agents: {...}}` (null when nothing is
held) and `legion status` prints a `HELD` line per held type or agent. An agent held through its
type is resumed with its type, not with `--agent`.

API: `POST /swarms/{s}/pause {types?, agents?, interrupt?, reason?, by?}` and
`POST /swarms/{s}/resume {types?, agents?, by?}`; both answer `{swarm, held}` and 404 for an
unknown type or agent. The controller makes holds of its own when the world is down
(`auto: true`, docs/health.md); an operator hold is never replaced or lifted by those.

### Wake queue (`on:`)

`LoopEngine.wake(agent, reason)` is fed by the board resource (docs/comms.md): every `resource`
event a worker posts for it (`{resource: board, kind: mention, ...}`) becomes
`wake(agent, "message_board.mention")`. A wake queues the agent's loop prompt (`why: wake: <reasons>`)
once 2 s have passed without a new wake for that agent, or at most 10 s after the first, and
not before `wake.min_gap` has passed since the agent's previous wake prompt, through the same
`state: idle, skip_pending: true` path. Everything queued until then (a thread's worth of
replies) becomes that one prompt. By default the prompt is not a round (`wake.counts_as_round`):
`max_rounds` stays a budget for the cadence, and `wake.max` (per run, or per `wake.window`)
caps the wakes. A wake is accepted only for an agent in a running loop whose `on:` lists the
reason (or its prefix before `:`, so `message_board.mention:42` matches `message_board.mention`), under
`wake.max`, and never in a swarm stopped by the hard budget stop; wakes for an agent that is
working wait until it is idle and then give one prompt. A cadence prompt that goes out first
takes the queued wakes with it. A wake prompt a worker defers, or one dropped while still
queued, is taken back from the wake count, and from the round count when it counted one
(`LoopMeta.wake` marks it either way); it is not sent again as a wake.

Why: in a thread of five agents each reply woke the four others, and each wake was a full round,
so `max_rounds` went on board chatter in minutes. With the defaults one agent gets at most one
wake prompt per 30 s and 10 per run, and they leave the round budget alone. `legion launch` warns when an `on:` source can never
fire: a `message_board.*` source in a run without a board resource, or any other source (only
`message_board.*` is fed).

### Notices (`notices: true`)

Wakes say only why a prompt went out; in a `turn_end` loop they mostly fold into the next round.
With `notices: true` the controller keeps each agent's board events (msg id, thread, sender) with its loop state in the store (a controller restart keeps
them) and appends one line to its next loop prompt, whatever sent it (turn end, `every`, wake):

    New for you since your last round: @alice mentioned you in thread 12; 2 replies in your thread 40 (tan-jackal, ochre-spoon). Read them if useful.

Grouped by (kind, thread): mentions by people (`@name`: a sender that is not an agent of the
controller) first, then other mentions, then replies; at most 5 groups and 3 names each, the
rest counted (`+N more`). Named once, then cleared; no line when nothing came in. Not the
final prompt. Controller mode puts it in the prompt text. Worker mode (the worker
renders each round from its loop_start text) sends a loop_start with the line (same run: the
round count stays), and once a round carried it (a `loop_prompt` that came at least 5 s after
the command left the queue), another loop_start with the plain prompt, or the next line. The
key never reaches workers (`worker_type_spec`).

### Events

Swarm stream (`GET /swarms/{s}/events`, `legion status <swarm> --events`): `loop_started {type, mode,
every, restart}`, `loop_tick {type, prompted, rounds}` (only on ticks that sent
something), `loop_updated {type}`, `loop_stopped {type, reason, rounds_total, dropped}`,
`final_round {type, agent, reason, agents, prompt_id, final_id}` (`reason: agent_output_tokens`
for an early final round), `final_done {type, sent, done, skipped}`,
`final_timeout {type, agent, after_s}` (an early final round cut at `final.timeout`; also in the agent's stream),
`budget_stop {phase, cost_usd, budget_usd, threshold_usd?}`, `budget_cleared`,
`loop_wake {type, agent, reason, events, coalesced, round, counted, wakes, prompt_id, message_ids?}` (a wake prompt was
sent: `reason` the wake sources, `events` the wakes folded into it, `coalesced = events - 1`,
`wakes` the agent's wake prompts so far; also in the agent's stream),
`loop_max_turns {type, agent, kind: loop|final, round, calls}` (a turn ended at
`max_turns`; also in the agent's stream), `loop_first_turn {type, agent, after_s}` (only with
`until_from: first_turn`: the type's first turn, `after_s` after the loop started).

Agent stream (from the worker): `loop_prompt {kind: loop|final, round, why}`
right before the turn it starts, `loop_stopped {reason, round, active}` when a worker-side loop
ends, and `turn_ended` carries `tool_calls` (tool calls in the turn) and `final` (a final round's turn). A wake
prompt outside the round count has `counted: false` in its `loop_prompt`. Prompts that carry board
messages also record their IDs. Final prompts carry their round ID and participant list. The
controller also writes `final_round` into the agent's stream.

### Commands and API

- `PromptCommand.loop: LoopMeta` (optional, omitted from the wire when unset): `text` is a
  template. The worker renders it using `LoopMeta {kind, type, round, started_at, wall_s, cap_usd, why, counted, wake, final_id, final_agents, message_ids}`.
  `round: null` lets the worker number it. `final_id` identifies a final round across retries,
  `final_agents` records its participants, and `message_ids` records the board messages delivered with the prompt.
- `LoopStartCommand {agent, text, start_text, meta, max_rounds, deadline, run, refresh}` and
  `LoopStopCommand {agent, reason}`: worker-side `turn_end`. `start_text` (`loop.start_prompt`)
  is sent instead of `text` while the worker's round count for the run is 0. Workers never
  see the spec's `start_prompt`, `while.quiet`, `while.until_from` or `final.timeout` (`worker_type_spec`), so
  an older worker still takes the spec (it then ignores `start_text`). `run` names one run of the loop: a new run (after `legion
  loop --start`) resets the worker's round counter, a repeat of the same run keeps it. Deploy the worker wheel with the controller.
- `GET /swarms/{s}/loop`: `LoopStatus` per type with per-agent detail (`rounds_total` counts rounds, `wakes_total` wake
prompts, so wakes and cadence rounds are apart; the same fields are in `run.json` `loops`); `POST /swarms/{s}/loop
  {type, action: start|stop, final: true}`; `TypeStatus.loop` and `SwarmStatus.budget_stop` in
  `GET /swarms/{s}`.

In a local run's `run.json`, top-level `stop_reason: "idle"` describes why the local run
process exited: the swarm settled and passed the idle check. The `reason` inside a type's
`loops` entry describes why that loop stopped; for example `"manual"` records an operator stop.
These are independent, so both can appear in the same run.

### CLI

```
legion stop demo --final --type ds                    # stop now, then the final round
# no final round, or starting a stopped loop again: POST /swarms/demo/loop (no CLI command)
legion status demo                                    # adds: loop ds: running (controller, every 120s), rounds 3-5, 0/3 agents done
legion status demo --events                           # the swarm stream
```

`--start` begins a new run of the loop: the clock (`until`, `{elapsed}`) and the round counters
start again. It is refused while the
budget stop is in effect.

## Examples

### A cadence loop

```yaml
loop:
  every: turn_end
  prompt: "Claim a task and work on it. Repeat until the result says you are done."
  while:
    until: 2h
    max_rounds: 400
    budget_usd: 12
```

Each agent gets the next round as soon as its turn completes, never a stacked prompt
(`skip_pending`), until the time, round or budget limit ends the loop.

### A board-driven loop with a final round

```yaml
agents:
  roles:                                    # a Harbor spec; models are the run's model ids
    ds:
      count: 3
      model: deepseek
    glm:
      count: 2
      model: glm
loop:
  prompt_file: prompts/round.md             # {round} {elapsed} {wall} {spend} {cap} {why} {last_summary} {workspace}
  every: 120s                               # an idle agent's next round
  on: [message_board.mention]               # a board mention wakes it early (2 s debounce)
  while:
    until: 2h
    max_rounds: 200
    agent_usd:
      deepseek: 3.60
      glm: 2.10
  final:
    prompt_file: prompts/final.md
    reserve_usd: 0.60
limits:
  agent_max_turns: 14                     # model calls per prompt
  budget_usd: 15                          # the swarm's budget
```

Final-round spend is exempt from `agent_usd` and bounded only by the reserve and the hard stop.

## Not supported yet

`on: world.*` is accepted by the model and refused by `legion launch` and `PUT /swarms` with
"needs a world (not in this version)". Not done: a `run_stopping` hook to a world, per-call
booking to tighten the budget overshoot, a `loop.start: manual` switch, and a swarm-level
`limits.final_reserve_usd` (the reserve is `final.reserve_usd` per type, summed for the swarm
threshold).


## Stop on task success

Set `stop_on_success: true` in a Harbor experiment and provide an operator-owned
a `success_check` specifying the sidecar service and command. The command runs in a trusted
Docker/Podman sidecar (not `main`) and returns JSON with a boolean `success` and
optional `evidence`. Commands must be read-only, bounded, and independent of agent-owned files.
A task with no check cannot use this policy.

For a task whose `puzzle` sidecar has Python installed and serves its authoritative state
at `http://127.0.0.1:8000/state`, add these fields to the experiment YAML:

```yaml
environment:
  backend: podman
stop_on_success: true
success_check:
  service: puzzle
  command: >-
    python -c 'import json, urllib.request;
    state=json.load(urllib.request.urlopen("http://127.0.0.1:8000/state", timeout=3));
    won=state.get("won") is True;
    print(json.dumps({"success": won, "evidence": {"won": won}}))'
```

The command runs inside `puzzle`, where the endpoint is local. It emits
`{"success": false, "evidence": {"won": false}}` until the task is solved, then
`{"success": true, "evidence": {"won": true}}`. Adapt the endpoint and success condition
to the task; the sidecar must already be defined in its Compose configuration.

Workers check immediately, then wait 30 seconds between checks, with a five-second timeout
per check, even between model turns.
Errors never count as success. The next authenticated heartbeat reports the first positive
result; the controller records `task_success`, interrupts active turns, blocks new work,
and releases workers. There are no final model turns. The decision survives restarts and
cannot be resumed; launch a new run to repeat the experiment. Default: disabled.

Status includes `success` (winner, trial, observation and acceptance times, evidence,
and verification). Environment success is distinct from native verification: trials close,
collect artifacts and run Harbor's verifier within the task's own verifier timeout
([tasks.md](tasks.md#grade-in-the-verifier)).
The winner passes verification only with native `reward == 1` and no trial exception.
Failures or missing verification are shown explicitly; release reports failed artifact syncs.
Actual usage includes detection delay and cleanup; interrupted requests can lack returned usage.
