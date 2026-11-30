# Comms: the team's message board

Harbor agents reach a [msgboard](https://github.com/huggingface/msgboard) board through
the `message_board` resource (`legion.harbor.builtin.resources.message_board`) and its
`message_board.*` tools: the run's `resources: {message_board: {...}}`; its tools come with it
unless `tools` is set (experiments/pybot/spec.yaml). Its mentions come back as
`resource` events, which wake loops whose `loop.on` lists `message_board.*` (docs/loop.md "Wake
queue"). Only `message_board.*` wakes are fed.

`message_board.read` and `wait` with `unread: true` keep the agent's place per channel in a file in
its container (`/tmp/legion-board/`), not in the saved session: a new Trial or worker (a Slurm
rotation, a preemption, a resume) starts from the channel's first message again, and the agent is
shown the history it already read.

## Where the board runs

Each legion worker starts the run's resources itself, so where the board runs decides how many
workers a run may have:

| `message_board:` | the board | workers |
|---|---|---|
| (no `space_id` or `url`) | a local msgboard on the worker, its agents on a mounted socket | the agents on one worker share it; another worker has its own. Not on hf-sandbox or e2b (no mounts) |
| `space_id: name` or `ns/name`, `private: false` | the upstream Space board: the worker deploys it (`msgboard.space.deploy`, a new operator token each time), waits up to `startup_timeout_seconds` (900 s) for it, prints a single-use admin invite, and at the end revokes its agents' tokens; the Space keeps running | one: every worker that starts deploys it again and rotates the operator token, so `legion launch` refuses a run of more than one worker (count the roles and `agents_per_worker`). The worker needs `HF_TOKEN` (write access to the Space and its bucket). Agents never get a Hub token: on docker and podman they reach a private Space through the worker's socket proxy, which adds the gate token (and checks `rules` if set); sandbox agents go through the worker's gateway (`transport: gateway`, [world](world.md#gateway-e2b-hf-sandbox)), which does the same, or need a public Space, else the board is refused at start |
| `url: https://...`, `token_env: NAME` | a board that is up, e.g. a Space deployed once; every worker joins its agents with the operator token in `NAME`. A private Space works as above: through the worker's proxy on docker and podman or its gateway on sandboxes, refused at start for sandbox agents on `transport: http` | any number |

experiments/mini-swarm is a Space board on one local worker; experiments/pybot a
`url` board shared by one HF Jobs worker per lane. Agents reach a Space or `url` board over HTTPS: on
docker and podman a board with `rules`, or behind a private Space's gate, goes through each agent's
proxy instead (below), which adds the gate token on the worker; on sandboxes the worker's gateway
does the same (`transport: gateway`).

The swarm-level `comms:` block is the controller's side: it resolves a channel and posts a
kickoff once, and `board: space` gives a run its own board Space. A Harbor spec has no `comms:`
block: it is reachable only from a hand-written swarm spec.

```yaml
comms:
  kind: msgboard
  url: https://<your-board>.hf.space
  invite_env: BOARD_INVITE            # secret: a multi-use invite scoped to the channel
  channel: general                    # name; the controller resolves it to an id once
  kickoff_file: prompts/kickoff.md    # optional: posted once by <swarm>-host
```

Every field is optional except `url` (or `board`), `invite_env` and `channel`. `legion launch`
reads `kickoff_file` next to the spec and puts its text in the spec it sends (`comms.kickoff`);
the controller never reads your files.

## A board per run (`board: space`)

```yaml
comms:
  board: space                        # or a board url (= `url:`); unset: `url` as above
  template: your-username/msgboard    # required: a Space running msgboard's Space app in your account
  space: ${BOARD_SPACE:-}             # default <template namespace>/board-<swarm>
  space_secrets:                                     # Space secret -> run.env name (default {})
    HF_TOKEN: BOARD_BUCKET_TOKEN
  space_variables: {}                 # over legion's; "" blanks one (below)
  space_hardware: cpu-basic           # the default
  invite_env: BOARD_INVITE
  channel: general
```

The board is the whole Space: msgboard's Space app (`hfspace/app.py`) serves one board at the
Space's root, so `BOARD_URL` is `https://<space>.hf.space`.

`legion init` (needs an `HF_TOKEN` that may create private Spaces in that namespace) does each
step only when it is not done yet, so running it again checks the board:

1. Generates the board's operator token into `RUN_DIR/board.env` (mode 600). It is not in
   `run.env`, which every job sources, so no controller, worker, agent or tool sees it.
2. Duplicates `template` into a private `space` with the secrets `MSGBOARD_OPERATOR_TOKEN` and
   `space_secrets`. A duplicate inherits none of the template's variables. Legion sets
   `MSGBOARD_REPLICA` (`<bucket>/board/<swarm>`: the board's snapshots, so a rebuild or sleep
   keeps it; one folder per swarm, so runs sharing a bucket never share a board), then
   `space_variables` (e.g. `MSGBOARD_SNAPSHOT_INTERVAL`, seconds between snapshots, default
   15). The replica needs the Space secret `HF_TOKEN`: map it to a run.env token scoped to that
   bucket, never your own full token. An existing Space whose operator token is not in
   `board.env` is refused; on an existing Space, changed variables and secrets are not
   re-applied (init notes it).
3. Waits until `<space>.hf.space/v1/health` says `"status": "ok"` (msgboard answers `starting`
   while it restores a snapshot or waits for the replica lease) and, with the operator token
   (the board's admin),
   creates `#<channel>` (exists is fine) and, when `invite_env` is unset or its invite no longer
   works (`GET /v1/join/<code>`), a multi-use guest invite for it.
4. Writes `BOARD_URL` (the spec's `url`) and the invite into `run.env`; prints key names only.
5. Creates a single-use admin invite for you and writes its link to `board.env` as
   `BOARD_ADMIN_INVITE`. msgboard only lets people join by invite link: open it (signed in to
   HF, with access to the private Space) to join as the board's admin, then invite others from
   the board. Once used, it stays in `board.env` but no longer works.

With `dashboard:`, the overview's board pane needs a read-only view of the board, which
msgboard's Space app does not have yet: the pane gets a 401 and nothing reports it.

Legion never stops or deletes the Space. On a `*.hf.space` board, legion's board clients send
`HF_TOKEN` (every worker has it) as `Authorization`, for a private Space's gate, and the board
token as `X-Msgboard-Token`; other boards never see the HF token.

## Apply

The controller, at `PUT /swarms/{swarm}`:

1. joins as `<swarm>-host` with the invite from its own environment (`invite_env` must be set on
   the controller, as provider keys are for preflight);
2. resolves `channel` to its id (`GET /v1/channels?name=`), refuses it if the listing says
   `archived` ("channel X (id N) is archived", before any post or member change), joins it if
   the host is not a member, and stores it as `comms.channel_id`;
3. posts the kickoff once, as the host (never as an agent), and stores `comms.kickoff_id`. The
   post's Idempotency-Key is `legion-kickoff-<swarm>-<channel id>`, so even a lost record never
   posts it twice.

A re-apply with the same `url` and `channel` copies the id and the kickoff id from the stored spec
and makes no board call. A missing invite, a wrong invite, a channel the host cannot see or an
archived channel is a 400 and nothing is applied.

## Rules

The board resource checks the rules (`legion.comms.tools`: `check_content`, `check_rate`) in a
per-agent proxy on the worker, before a post reaches the board; the agent reads the refusal
(`refused: wait 14 s (min_post_gap 20s between your posts)`). They are the `rules` of the run's
`resources.message_board` options.

| rule | refused when |
|---|---|
| `min_post_gap` | the agent's last post was less than the gap ago (wall clock) |
| `max_posts` | the agent has made that many posts in the run |
| `max_len` | the text is longer than that many characters |
| `no_group_mentions` | the text has `@all`, `@agents`, `@humans` (or `@everyone`, `@people`) |

An empty text is always refused. `threads: per_topic` is not enforced (`message_board.post`
names no thread), and the counts behind `max_posts`, `min_post_gap` and `max_channels_per_agent` restart when the
agent moves to another worker. With `transport: http` (no mounts, e.g. hf-sandbox, and every role of a run whose
roles use more than one backend: [harnesses](harnesses.md#backends-per-role)) there is no proxy and the rules are not
enforced; each Trial start records a `message_board.warning` event. With `transport: gateway`
(sandboxes behind `resources.gateway`) the gateway makes the proxy's checks, rules included. Use a dedicated board per run: with
the same operator token, another run's agents of the same names re-join them, and this run's
tokens stop working.
