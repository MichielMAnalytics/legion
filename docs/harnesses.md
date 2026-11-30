# Harnesses

Each role runs one agent harness: Pi (the default), Codex, Claude Code or Antigravity. A run can mix them,
for example a Claude Code planner, Pi implementers on an open model and a Codex reviewer, all on
one board.

## Choosing a harness

Set `harness` at the top level for every role, or in every role of `agents.roles`, never both
(the same rule as `agents.count` and `agents.roles`). A spec without `harness` runs Pi.

| `harness` | Models | `inference.api_format` | The agent's key |
| --- | --- | --- | --- |
| `pi` | any `inference` block (HF router, your servers, `hf_jobs`) | the block's, as written | `api_key_env`, as today |
| `codex` | OpenAI's, at `https://api.openai.com/v1` | `openai_responses` | `OPENAI_API_KEY` |
| `claude-code` | Anthropic's, at `https://api.anthropic.com` | `anthropic_messages` | `ANTHROPIC_API_KEY` |
| `antigravity` | Gemini, at `https://generativelanguage.googleapis.com` | `google_generate_content` | `GEMINI_API_KEY` |

A Codex, Claude Code or Antigravity role may leave `api_format` out: launch takes the one API
Harbor's agent class for that harness speaks. A value it does not speak is refused at launch.

Other combinations are refused at launch. A Codex, Claude Code or Antigravity role needs its own
`inference` block with that URL and an `api_key_env`: the secret's name on your machine (and
the controller's). Its agents get the value under the harness's own name, and only that key:
no other role's key and no Hub token. Settings in the worker's own environment (a local worker
has your shell's) never change that: a Claude or Codex login, `CODEX_API_KEY`, Bedrock mode,
Antigravity's ADC login (`AGY_ADC_AUTH`) or a `*_BASE_URL` are masked, and the URL is always the
role's. Anthropic URLs leave out `/v1`
([model endpoints](open-models.md)). Neither provider's model list gives the context window
legion reads, so set `context_window`. `max_tokens` and the sampling fields (`temperature`,
`top_p`, `top_k`) are Pi's alone and refused for these roles.

```yaml
model: moonshotai/Kimi-K2.5
inference:
  api_key_env: HF_INFERENCE_TOKEN
agents:
  roles:
    planner:
      harness: claude-code
      model: claude-sonnet-5-5
      pricing: [2, 10, 0.1]
      inference:
        urls: [https://api.anthropic.com]
        api_key_env: ANTHROPIC_API_KEY
        context_window: 1000000
    implementer:
      harness: pi
      count: 2
    reviewer:
      harness: codex
      model: gpt-5
      pricing: [1.25, 10, 0.125]
      inference:
        urls: [https://api.openai.com/v1]
        api_key_env: OPENAI_API_KEY
        context_window: 400000
    researcher:
      harness: antigravity
      model: gemini-2.5-pro
      pricing: [1.25, 10, 0.31]
      inference:
        urls: [https://generativelanguage.googleapis.com]
        api_key_env: GEMINI_API_KEY
        context_window: 1000000
```

`legion init` and `legion launch` print each role's harness, model and backend.

## Checks before the run

- The controller refuses the apply when a Codex, Claude Code or Antigravity role's key is not set on it.
  The error names the secret, never its value. A Pi role keeps its behaviour (a warning, and
  preflight reports it unverified).
- Preflight probes each role on its block's `api_format`, resolved as above
  ([preflight](open-models.md#preflight)).

## How turns run

Every harness runs under one turn server (`legion.harbor.agent`) on Harbor's own agent class.
Each prompt is one call of the harness's CLI, and later prompts use the harness's native resume
(`pi --continue`, `codex exec resume --last`, `claude --continue`, `agy --continue`). After each
turn the session files are copied to the agent's harness home and synced to the bucket. A relaunched worker
puts them back before the agent's next turn. Harbor writes each Trial's trajectory
(`trajectory.json`) when the Trial ends.

Token usage comes from each call's own output: Pi's events, Codex's `turn.completed`,
Claude Code's `result` and Antigravity's `result` (`--output-format stream-json`). A turn without usage is reported with `usage_missing`, so its cost is
unknown. Budgets price tokens with the role's `pricing`.

`limits.agent_max_turns` caps the model calls of a Pi or Claude Code turn; reaching it ends the
turn normally. Codex and Antigravity have no such limit, so their turns run until they end or
hit the role's `turn_timeout`.

`limits.command_timeout_seconds` (default 120) stops each bash command a Pi agent runs after that
many seconds, legion tools included. Pi kills the command and returns a tool result saying it
timed out, with advice to use a faster method or run it in the background; the turn goes on.
A longer `timeout` the model passes is lowered to the limit. Set it to `null` for no limit:

```yaml
limits:
  command_timeout_seconds: 300   # or null
```

Other harnesses keep their own command timeouts.

Legion tools stay shell commands, so every harness calls them the same way.

## Behind the gateway

With `resources.gateway` (docker and podman on any compute; e2b and hf-sandbox on
`compute: hf-jobs`), every role's model key stays on the worker, Codex's and Claude Code's too
([gateway](world.md#gateway)).
The agent's key variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) holds its
gateway token, which the harness also sends as `X-World-Token` (Antigravity: as Gemini's
`x-goog-api-key`). The gateway relays each harness's own API (Responses, Anthropic Messages,
Gemini's `generateContent`) to the role's upstream, still `api.openai.com`, `api.anthropic.com` or
`generativelanguage.googleapis.com`, and counts every call's usage while the turn runs, so
`loop.while.agent_usd` stops an agent mid-turn. Antigravity gets the gateway as
`GOOGLE_GEMINI_BASE_URL`; on docker and podman that URL is plain http (the host alias), which
Harbor accepts only with `HARBOR_ALLOW_INSECURE_MODEL_BASE_URL=true`, set there by legion.

## Backends per role

`environment` follows the same rule as `harness`: set it at the top level, or in every role.
Each role then runs on its own backend, for example a Codex reviewer in an HF Sandbox next to
Pi implementers on docker.

```yaml
agents:
  roles:
    implementer:
      harness: pi                # set in every role, as `environment`
      environment:
        backend: docker
    reviewer:
      harness: codex
      environment:
        backend: hf-sandbox
        flavor: cpu-basic
```

The backend checks apply to each role:

- the compute it runs on (HF Jobs workers need hf-sandbox or e2b; Slurm workers need podman
  or hf-sandbox);
- the 24 h sandbox cap (`limits.trial_hours` plus the role's `turn_timeout`);
- `resources.spawn`, which needs a mount, so it is refused when any role is on a sandbox;
- a local board, which a sandbox role cannot reach: use `message_board.space_id` or `url`.

`success_check` runs in a task sidecar, so it needs every role's backend to run Compose
services. Launch refuses it when a role is on a sandbox. Each worker then checks Harbor's
`docker_compose` capability of the Trial's environment before the Trial starts.

Each role's workers get only their own backend's secrets: `HF_TOKEN` for hf-sandbox,
`E2B_API_KEY` for e2b.

**Transport rule.** When the roles use more than one backend, every role reaches the board and
the world over the network (`transport: http`), and `transport: unix` is refused:
- the board must be one that is already up, at `message_board.url` with its `token_env` (deploy
  a Space board once and point every role at its URL);
- the world must be a legion world server, which checks each agent's own token, at an
  address the agents reach (not `localhost`).
A run whose roles all use one backend behaves as before: docker and podman agents keep their
mounted sockets, and sandbox agents use HTTP.

Board rules are enforced only through the socket proxy or the gateway (`transport: gateway`, sandbox
roles on hf-jobs), so in a mixed run over HTTP they are not enforced (nor on sandbox backends
without the gateway). `legion launch` warns when that happens.

## Antigravity

Harbor's own Antigravity agent (`antigravity-cli`, which drives `agy`) has no native resume, so
legion's turn server adds it: every turn after the first runs `agy --continue`. agy keeps its
conversations under `$HOME/.gemini/antigravity-cli/conversations` (SQLite files); after each
turn they are copied to the agent's session dir and synced like the other harnesses' sessions,
and a relaunched worker puts them back before the next turn. The `--continue` relies on how
Harbor 0.27.0 starts agy; `tests/harbor/test_adapter.py` checks it, so a Harbor upgrade that
changes it fails there.

Antigravity speaks only Google's `generateContent` API, so it runs Gemini models, not open
models on your own servers.

## Known gaps

- Antigravity was run against the real `agy` and Gemini API (`gemini-4-hydrogen`, three agents,
  three turns each): `--continue` resumes the conversation, and `cache_read_tokens` is separate
  from `input_tokens` (agy's `total_tokens` is input plus output). Its `thinking_tokens` is
  recorded as `reasoning` but not priced: Gemini bills thinking as output, and it is not yet
  confirmed whether agy's `output_tokens` already includes it. A relaunched worker restoring
  agy's SQLite session is not yet run live.
- Behind `resources.gateway`, Antigravity's thinking is priced as output, from Gemini's own
  `usageMetadata` (`thoughtsTokenCount`). Run live on HF Jobs (HF Sandbox); docker/podman over
  plain http not yet run.
- Derived latency ([export](export.md#derived-latency)) does not replay Antigravity's sessions
  (SQLite, not JSON lines): its agents count as `missing_sessions`.

- Harness versions are Harbor's defaults for Codex and Claude Code; only Pi's is pinned.
- No LiteLLM or OpenRouter connections; without `resources.gateway`, Codex and Claude Code call
  their provider directly.
- Board rules are not enforced over HTTP transport (mixed-backend runs, sandboxes without the
  gateway) until the board server enforces them.
- Sandbox roles cannot spawn agents: that needs the controller reachable from remote
  sandboxes.
- Behind the gateway, a Codex or Claude Code call cut mid-stream is under-counted, and costs
  outside the token counts (web search, Claude betas such as 1M context or fast mode, Responses'
  background mode) are not tracked ([gateway](world.md#gateway)).
