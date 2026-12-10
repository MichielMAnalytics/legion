# Experiments

Each folder is one swarm: one or more specs (plus their prompts) and, for most, a README with what it
needs, what it costs and how to launch it.

- [antbench](antbench/README.md): ten agents each steer one ant of a real-time AntBench game, in HF Sandboxes, on HF Jobs.
- [aops-math](aops-math/README.md): parallel agents with a selector, a serial agent, and a team solve AoPS competition problems; a verifier grades each answer exactly, with an LLM judge for structured answers the exact grader rejects.
- [cib](cib/README.md): one agent evaluated as a teammate on the Collaborative Intelligence Benchmark.
- [escape-room](escape-room/README.md): serial, independent parallel and team evaluation across 45 AgentEscapeBench rooms.
- [imo-answerbench](imo-answerbench/README.md): teams solve and cross-check short-answer IMO problems, graded offline by each task's Harbor verifier; a selector picks one agent's answer after the final round.
- [imo-proofbench](imo-proofbench/README.md): teams synthesize and review proofs, graded by each task's Harbor-native LLM verifier; a selector picks one agent's proof after the final round.
- [mini-swarm](mini-swarm/README.md): three agents greet each other on a Space board, each in an HF Sandbox.
- [programbench](programbench/README.md): a serial agent and a team sharing one repository reconstruct the 160 ProgramBench programs whose oracle scores at least 0.95, scored by each task's hidden-test pass rate.
- [pybot](pybot/README.md): a swarm in ten lanes builds a Python chatbot through pull requests, on HF Jobs.
- [s3-aggregation](s3-aggregation/team.yaml): agents each hold a private number and list the team's numbers in order ([docs](../docs/tasks.md#s3-aggregation)).
- [s3-maze](s3-maze/README.md): serial, independent parallel and team search over 32 trees of rooms ([docs](../docs/tasks.md#s3-maze)).
- [smallmath](smallmath/README.md): parallel, serial and team evaluations of exact-integer math tasks across difficulty levels 1–6, graded offline by each task's Harbor verifier.

## What goes in a folder

Everything legion-specific for one experiment lives in `experiments/<exp>/`; the dataset it runs
holds plain Harbor tasks only ([docs/tasks.md](../docs/tasks.md#where-things-live)).

```text
experiments/<exp>/
  team.yaml        # example entry point: `legion launch experiments/<exp>/team.yaml`
  sweep.yaml       # a `legion sweep` matrix over the spec, if any
  team.md          # the spec's team_file, if any
  prompts/         # role and loop prompts, if any
  README.md        # what it needs, what it costs, how to launch it
```

- No scorers, metrics or analysis scripts. Grading is the task's Harbor verifier
  ([docs/tasks.md](../docs/tasks.md#grade-in-the-verifier)); read rewards and outcomes across
  runs with [`legion.results`](../docs/results.md). Tools the agents call go in legion's built-in
  tools ([docs/tools.md](../docs/tools.md)), not a per-experiment `tools/`.
- The spec loads with `Spec.load` and launches with `legion launch`. No other config format or
  a dataset's own CLI as the entry point.
- Pin the dataset with `task.revision`. Never point `team_file`, a prompt or another path into
  a dataset download (`../../<dataset>/...`): the experiment then depends on where someone
  downloaded it and on files the pinned revision doesn't cover. Copy the team text and prompts
  here; tools go in the built-in tools.
- Task text and `team.md` don't name tool commands (`legion-tool ...`); legion's agent
  instructions describe the tools.
- Each folder is a stand-alone, current example: describe what the experiment does now, not past
  runs, earlier versions, other frameworks or how it used to be done.

For `legion init --from`, prepare a copy of the experiment folder with the chosen spec named
`spec.yaml`; `legion init` and folder shorthand expect that name.

## Where agents run

`environment.backend` picks where each agent's Harbor Trial runs; `compute` picks where legion's
workers run ([docs/local.md](../docs/local.md)). A spec has one `environment` block; uncomment the one you want:

```yaml
# Rootless podman on the worker's machine (the default): the one container engine on Slurm and
# the HF cluster (hopper-cpu nodes).
environment:
  backend: podman

# One HF Sandbox (an HF Job) per agent. Needs HF_TOKEN on the workers and a task with a
# public docker_image; billed to `namespace`, else HF_TOKEN's account.
# environment:
#   backend: hf-sandbox
#   flavor: cpu-basic   # HF Jobs hardware; cpu-basic is the default

# One E2B sandbox per agent. Needs E2B_API_KEY on the workers; billed to that key's
# E2B account. Not on Slurm.
# environment:
#   backend: e2b
```

The two sandbox backends have no mounts or local network: give their agents a Space or HTTP
board, and a model at a public URL. `compute: hf-jobs` workers need one of them.

### Local runs

`backend: docker` runs the Trials on a Docker engine with Compose, for `compute: local` on a
machine that already runs dockerd. It is refused on Slurm, and the
HF cluster's nodes have no Docker. A spec without `backend` gets podman, so set it:

```yaml
environment:
  backend: docker
```
