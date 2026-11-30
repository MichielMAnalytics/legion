"""legion's run spec: the upstream `Config` plus legion's blocks (loop, ramps, workers, compute, spawn).

One `spec.yaml` (plus its prompt files) per run. An upstream config loads unchanged.
`Spec.load` fills `${VAR}` / `${VAR:-default}` in string values and inlines prompt files.
`compile_spec` turns a Spec into the `SwarmSpec` legion's controller and workers run: one type
per role, `harness: harbor`, each agent one Harbor Trial on the upstream Harbor task path.

Each role is a legion type, so a loop's `while.budget_usd` is per role; `limits.budget_usd` is
the run's.
"""

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from harbor.utils.env import is_sensitive_env_key
from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from legion.buckets import BucketId
from legion.models import (
    DEFAULT_MAX_NUDGES,
    DRAIN_HEADROOM_S,
    ComputeSpec,
    DashboardSpec,
    EvalMode,
    Inference,
    LoopSpec,
    Namespace,
    RunSelector,
    SpawnRule,
    SwarmSpec,
    TypeSpec,
    WorkerKnobs,
    load_spec_yaml,
    loopback_url,
    max_workers,
    parse_duration,
    selector_off,
    selector_switch,
)
from legion.selector_config import workspace_artifacts
from legion.world.protocol import ADMIN_TOKEN_ENV

from .config import (
    E2B_SETUP_S,
    HARNESSES,
    SANDBOX_MAX_S,
    SANDBOXES,
    AgentSettings,
    Config,
    EnvironmentSettings,
    HarnessName,
    Limits,
    RoleName,
    RoleSettings,
    Settings,
    api_format,
    reasoning_effort,
)
from .verifier import OWN_PREFIX

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
# the tools a role without `spawn:` rules is not shown (it may still prompt its parent)
SPAWNING = ("spawn.spawn", "spawn.remove")
# an `hf_jobs` server's lifetime without `timeout`: its startup_timeout, the run's
# run_timeout_seconds and this margin, at least the task's verify wait plus DRAIN_HEADROOM_S (the
# run's end, the verifiers); the run cancels it sooner
SERVER_MARGIN_S = 900


def seconds(value):
    """'30s', '10m', '48h', '2d' or a number of seconds -> seconds."""
    if isinstance(value, int | float):
        return value
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd])\s*", str(value))
    if not m:
        raise ValueError(f"bad duration {value!r}; use e.g. 30s, 10m, 48h")
    return float(m[1]) * _UNITS[m[2]]


Duration = Annotated[float, BeforeValidator(seconds), Field(gt=0)]
# [input, output, cached] USD per 1M tokens; Harbor reports no cost for router models.
Pricing = Annotated[list[Annotated[float, Field(ge=0)]], Field(min_length=3, max_length=3)]


def legion_duration(value: float) -> str:
    """Seconds as legion writes durations: a whole number of a unit."""
    return f"{value:.0f}s" if value == int(value) else f"{round(value * 1000)}ms"


class Ramp(Settings):
    """Start `start` agents of the role, then `add` more every `every`, up to the role's count."""

    start: int = Field(ge=0, strict=True)
    add: int = Field(ge=1, strict=True)
    every: Duration


class Loop(LoopSpec):
    """legion's loop (docs/loop.md) plus `resume_prompt`, the type's prompt after a restart.
    Board wakes are `message_board.<kind>`."""

    resume_prompt: str = (
        "Your session was restarted. Check your notes and state, and continue your work."
    )
    max_nudges: int = Field(default=DEFAULT_MAX_NUDGES, ge=0, strict=True)


class Workers(Settings):
    """How legion packs agents on workers: main's per-type keys (unset: main's defaults). A
    role's `workers:` overrides keys. `initial` + `max_extra`: worker slots for spawned agents."""

    agents_per_worker: int | None = Field(default=None, ge=1, strict=True)
    max_working_per_worker: int | None = Field(default=None, ge=1, strict=True)
    flavor: str | None = None
    worker_lifetime: str | None = None
    lifetime_jitter: str | None = None
    drain_window: str | None = None
    idle_grace: str | None = None
    turn_timeout: str | None = None
    worker: WorkerKnobs | None = None
    # the workers' own env: what a task's `[environment.env]` `${VAR}` reads, as Harbor fills
    # it from the worker's environment. Stored in the spec, so compile_spec refuses
    # secret-looking names (a task secret goes in the worker host's env, e.g. Slurm's run.env)
    env: dict[str, str] | None = None
    initial: int | None = Field(default=None, ge=0, strict=True)
    max_extra: int | None = Field(default=None, ge=0, strict=True)

    @field_validator(
        "worker_lifetime", "lifetime_jitter", "drain_window", "idle_grace", "turn_timeout"
    )
    @classmethod
    def _duration(cls, value):
        if value is not None:
            parse_duration(value)
        return value


class Role(RoleSettings):
    count: int = Field(default=1, ge=0, strict=True)  # 0: spawned agents only (`spawn:`)
    harness: HarnessName | None = None  # in every role or none (the run's then)
    environment: EnvironmentSettings | None = None  # the same
    model: str | None = Field(default=None, min_length=1)  # the run's model otherwise
    inference: Inference | None = None  # its own endpoints (a whole block); the run's otherwise
    ramp: Ramp | None = None
    loop: Loop | None = None  # replaces the run's loop for this role
    workers: Workers | None = None  # overrides keys of the run's workers
    pricing: Pricing | None = None  # its own `model`'s; budgets need it (else the run's)
    # `naming: words` only: put before every name of the role, e.g. "steward-" (TypeSpec's)
    name_prefix: Annotated[str | None, AfterValidator(TypeSpec._name_prefix)] = None

    @model_validator(mode="after")
    def ramp_within_count(self):
        if self.ramp is not None and self.ramp.start > self.count:
            raise ValueError("ramp.start must be <= count")
        return self


class Agents(AgentSettings):
    roles: dict[RoleName, Role] | None = Field(default=None, min_length=1)


class SpecLimits(Limits):
    trial_hours: float = Field(default=23, gt=0)  # a new Trial after this; sandboxes cap at 24 h
    budget_usd: float | None = Field(default=None, ge=0)  # the whole run
    alive: int | None = Field(default=None, ge=0, strict=True)  # agents not removed
    spawned_total: int | None = Field(default=None, ge=0, strict=True)


class Spec(Config):
    mode: EvalMode | None = None
    snapshot_interval_s: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    selector: RunSelector | None = None
    stop_on_success: bool = False
    agents: Agents = Field(default_factory=Agents)
    environment: EnvironmentSettings = Field(default_factory=EnvironmentSettings)
    limits: SpecLimits = Field(default_factory=SpecLimits)
    loop: Loop | None = None
    pricing: Pricing | None = None
    workers: Workers = Field(default_factory=Workers)
    # Where legion's workers run (docs/local.md); an upstream config runs here, on its engine.
    compute: ComputeSpec = Field(default_factory=lambda: ComputeSpec(kind="local"))
    namespace: Namespace = ""  # bills Jobs, sandboxes and router calls (unset: each token's account)
    bucket_id: BucketId = ""
    dashboard: DashboardSpec | None = None
    spawn: dict[str, SpawnRule] = Field(default_factory=dict)
    # agent names: legion's random `<adjective>-<noun>` (words), or the upstream roster() names
    # (`agent-001`, ... numbered across the roles in order) for a task that relies on them
    naming: Literal["words", "consecutive-id"] = "words"

    @field_validator("compute", mode="before")
    @classmethod
    def _compute_short(cls, value):
        return {"kind": value} if isinstance(value, str) else value

    @field_validator("selector", mode="before")
    @classmethod
    def _selector_switch(cls, value):
        """`selector.enabled` is required; `enabled: false` is no selector at all."""
        return selector_switch(value)

    def roles(self):
        """Role name -> Role; `agents.count` is one role, `agent`, whose agents have no role."""
        return self.agents.roles or {"agent": Role(count=self.agents.count)}

    def harness_of(self, role: Role) -> str:
        return role.harness or self.harness

    def backend_of(self, role: Role) -> str:
        return (role.environment or self.environment).backend

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        """Without the run's harness or environment when the roles set them, nor an
        `api_format` a block left unset (a harness's default then): the dump validates and
        compiles again (_top_or_every_role, api_format)."""
        data = handler(self)
        roles = self.agents.roles or {}
        for field in ("harness", "environment"):
            if any(getattr(r, field) is not None for r in roles.values()):
                data.pop(field, None)
        native = {r.inference is None for r in self.roles().values()  # blocks Codex or
                  if self.harness_of(r) != "pi"}  # Claude Code resolve: True, the run's
        dumped_roles = (data.get("agents") or {}).get("roles") or {}  # a partial dump has fewer
        dumped = [(data, self.inference, True in native)] + [
            (dumped_roles.get(n) or {}, r.inference, self.harness_of(r) != "pi")
            for n, r in roles.items() if r.inference]
        for where, block, resolved in dumped:
            if (resolved and "api_format" not in block.model_fields_set
                    and isinstance(where.get("inference"), dict)):
                where["inference"].pop("api_format", None)
        return data

    def _top_or_every_role(self, field):
        """`field` is the run's (no role sets it) or every role's, never both: as agents.count
        and agents.roles."""
        own = [getattr(r, field) is not None for r in (self.agents.roles or {}).values()]
        if any(own) and not all(own):
            raise ValueError(f"set {field} in every role of agents.roles, or only at the top level")
        if any(own) and field in self.model_fields_set:
            raise ValueError(f"set {field} at the top level or in every role, not both")

    def type_loops(self):
        """Each role's loop: its own, else the run's. Roles sharing the run's loop split its
        `final.reserve_usd`, which is held back once (legion sums its types' reserves)."""
        roles = self.roles()
        shared = sum(r.loop is None for r in roles.values())
        out = {}
        for name, role in roles.items():
            loop = role.loop or self.loop
            if loop is not None and role.loop is None and loop.final is not None:
                final = loop.final.model_copy(
                    update={"reserve_usd": loop.final.reserve_usd / shared}
                )
                loop = loop.model_copy(update={"final": final})
            if loop is not None:
                out[name] = loop
        return out

    @model_validator(mode="after")
    def checks(self):
        limits = self.limits
        self._top_or_every_role("harness")
        self._top_or_every_role("environment")
        backends = {name: self.backend_of(role) for name, role in self.roles().items()}
        sandboxed = {name: b for name, b in backends.items() if b in SANDBOXES}
        if self.stop_on_success and self.success_check is None:
            raise ValueError("stop_on_success requires success_check")
        if self.success_check and sandboxed:
            # shortcut: Harbor's docker_compose capability needs a built environment, so the
            # worker checks it per Trial; here the sandboxes are known not to have it
            raise ValueError("success_check requires a docker or podman sidecar: role "
                             f"{next(iter(sandboxed))} runs on {next(iter(sandboxed.values()))}")
        roles = self.roles()
        if self.snapshot_interval_s is not None and (
                self.mode in ("team", "parallel") or self.spawn or "local_repo" in self.resources
                or sum(r.count for r in roles.values()) != 1 or any(r.ramp for r in roles.values())):
            raise ValueError("snapshot_interval_s requires one fixed solo agent without local_repo")
        if self.mode == "parallel" and (
                len(roles) != 1 or self.resources or self.spawn or
                any(r.count < 2 or r.ramp for r in roles.values()) or not self.type_loops()):
            raise ValueError("parallel mode requires one fixed role with at least two agents, "
                             "a loop, and no shared resources or spawn")
        if self.mode == "parallel" and (self.team_file is not None or isinstance(self.task.selector, list)):
            raise ValueError("parallel mode requires one task.selector and no team_file")
        if self.mode == "serial" and (self.spawn or sum(r.count for r in roles.values()) != 1
                                      or any(r.ramp for r in roles.values())):
            raise ValueError("serial mode requires one fixed agent")
        if self.selector is not None:
            if self.mode not in ("parallel", "team") or self.stop_on_success:
                raise ValueError("selector requires parallel or team mode with stop_on_success disabled")
            loops = self.type_loops()
            if self.mode == "team" and (
                    self.spawn or sum(r.count for r in roles.values()) < 2
                    or any(r.ramp or loops.get(name) is None for name, r in roles.items())):
                raise ValueError("a team selector requires fixed roles with at least two agents, "
                                 "a loop, and no spawn")
            if isinstance(self.task.selector, list):  # candidates must answer the same problem
                raise ValueError("a selector requires one task.selector shared by every agent")
            workers = [(role.model or self.model, role.inference or self.inference) for role in roles.values()]
            if any(w != workers[0] for w in workers[1:]) and (
                    self.selector.model is None or self.selector.inference is None):
                raise ValueError("roles use different models: set selector.model and selector.inference")
            for role in roles.values():
                worker = role.inference or self.inference
                if self.selector.inference is None:
                    worker = worker.model_copy(update={"api_format": api_format(self.harness_of(role), worker)})
                self.selector.check_inference(worker)
            if self.compute.kind != "local" and not self.bucket_id:
                raise ValueError(f"a remote {self.mode} selector requires bucket_id")
        loops = self.type_loops().values()
        for loop in loops:
            try:
                until = parse_duration(loop.while_.until).total_seconds()
            except (TypeError, ValueError):  # unset, or a time of day
                until = None
            if until is not None and limits.run_timeout_seconds <= until:
                raise ValueError("limits.run_timeout_seconds must be longer than loop.while.until")
            if loop.while_.until is None and "run_timeout_seconds" not in limits.model_fields_set:
                raise ValueError(
                    "a loop without while.until runs for limits.run_timeout_seconds: set it "
                    "(the default is 900 s, 15 minutes) or while.until"
                )
        shared = sum(role.loop is None for role in self.roles().values())
        if self.loop is not None and self.loop.while_.budget_usd is not None and shared > 1:
            raise ValueError(
                f"loop.while.budget_usd would apply to each of the {shared} roles sharing the "
                "run's loop: set limits.budget_usd for the run, or a budget in each role's loop"
            )
        reserve = sum(loop.final.reserve_usd for loop in loops if loop.final)
        if limits.budget_usd is not None and reserve > limits.budget_usd:
            raise ValueError(
                f"loop final.reserve_usd ({reserve:g}) is more than limits.budget_usd"
            )
        for name, backend in sandboxed.items():
            if backend == "boxd":  # a boxd machine has no lifetime cap
                continue
            role = self.roles()[name]
            turn = ((role.workers and role.workers.turn_timeout) or self.workers.turn_timeout
                    or TypeSpec.model_fields["turn_timeout"].default)
            setup = E2B_SETUP_S if backend == "e2b" else 0  # in an e2b sandbox's lifetime
            if (limits.trial_hours * 3600 + parse_duration(turn).total_seconds() + setup
                    >= SANDBOX_MAX_S):
                raise ValueError(
                    f"{backend} caps a sandbox at 24 h: limits.trial_hours plus {name}'s "
                    f"turn_timeout ({turn}, a Trial's last turn)"
                    f"{' and 10 min of setup' if setup else ''} must stay below it"
                )
        if self.naming == "consecutive-id" and (
                named := [n for n, r in self.roles().items() if r.name_prefix]):
            raise ValueError(f"agents.roles.{named[0]}.name_prefix needs naming: words "
                             "(consecutive-id names are agent-001, ...)")
        if sandboxed and "spawn" in self.resources:
            raise ValueError("resources.spawn needs a mount: use backend docker or podman "
                             f"(role {next(iter(sandboxed))} runs on a sandbox)")
        gateway = "gateway" in self.resources
        if gateway and sandboxed and (len(sandboxed) != len(backends)
                                      or self.compute.kind != "hf-jobs"):
            # docker and podman reach it on their host; a sandbox only on an HF Job's public port
            raise ValueError("resources.gateway with a sandbox backend (e2b, hf-sandbox) needs "
                             "compute hf-jobs and every role on a sandbox: sandboxes reach it on "
                             "the worker job's public port")
        if gateway and not all((r.inference or self.inference).preflight
                               for r in self.roles().values()):
            raise ValueError("resources.gateway with inference preflight: false: that endpoint "
                             "exists only inside the Trial, and the gateway calls it from the "
                             "worker")
        if "local_repo" in self.resources and not gateway:
            raise ValueError("resources.local_repo needs resources.gateway: agents reach the "
                             "repository through it")
        if (self.resources.get("world") or {}).get("transport") == "gateway" and not gateway:
            raise ValueError("resources.world transport gateway needs resources.gateway")
        if (self.resources.get("message_board") or {}).get("transport") == "gateway" and \
                not gateway:
            raise ValueError("resources.message_board transport gateway needs resources.gateway")
        if (self.resources.get("world") or {}).get("env") and self.naming != "consecutive-id":
            raise ValueError("resources.world.env needs naming: consecutive-id (agent i of the "
                             "roster has the env's seat i-1)")
        kinds = set(backends.values())
        mixed = len(kinds) > 1  # every role reaches the board and the world over the network
        board = self.resources.get("message_board")
        if (sandboxed or mixed) and board is not None and not board.get("space_id") and not \
                board.get("url"):
            why = (f"role {next(iter(sandboxed))} runs on a sandbox" if sandboxed
                   else "the roles use different backends")
            raise ValueError(f"{why}: agents reach the board over the network, so it can't be a "
                             "local board: set message_board.url or space_id")
        if sandboxed and (board or {}).get("rules"):
            # no mounts, no rule proxy: the board runs its rules unenforced and warns
            board.setdefault("transport", "http")
        for name in ("message_board", "world") if mixed or sandboxed else ():
            options = self.resources.get(name)
            if options is not None and options.get("transport") == "unix":
                raise ValueError(f"resources.{name}.transport: roles on a sandbox or on "
                                 "different backends reach it over the network: remove "
                                 "transport: unix")
            if options is not None and mixed:  # http, unless it goes through the gateway
                options.setdefault("transport", "http")
        if mixed and loopback_url((self.resources.get("world") or {}).get("url") or ""):
            raise ValueError("resources.world.url: roles on different backends reach the world "
                             "over the network, so not on localhost: use an address their "
                             "containers and sandboxes reach")
        budgets = limits.budget_usd is not None or any(
            loop.while_.agent_usd is not None or loop.while_.budget_usd is not None
            for loop in loops
        )
        if budgets and self.pricing is None:
            raise ValueError("budgets need pricing: [input, output, cached] USD per 1M tokens")
        for name, role in self.roles().items():
            inference = role.inference or self.inference
            where = f"agents.roles.{name}.inference" if role.inference else "inference"
            inference.check_reasoning(self.harness_of(role), role.model or self.model, where)
            if budgets and role.model not in (None, self.model) and role.pricing is None:
                raise ValueError(f"agents.roles.{name} has its own model: budgets need its pricing")
        if self.compute.kind == "hf-jobs" and kinds - set(SANDBOXES):
            raise ValueError("compute hf-jobs cannot run containers: use backend hf-sandbox, e2b or boxd")
        if self.compute.kind == "slurm" and "docker" in kinds:
            raise ValueError("compute slurm runs rootless: use backend podman or hf-sandbox")
        if self.compute.kind == "slurm" and "boxd" in kinds:
            # as with e2b below: Harbor's boxd environment reads BOXD_API_KEY from os.environ by
            # default; pass api_key from secret_env() to lift this
            raise ValueError("compute slurm keeps BOXD_API_KEY out of the worker's environment, "
                             "where Harbor's boxd environment reads it: use backend podman or hf-sandbox")
        if self.compute.kind == "slurm" and "e2b" in kinds:
            # shortcut: the E2B client reads E2B_API_KEY from os.environ only, and a Slurm worker
            # has it in LEGION_WORKER_SECRETS_FILE; pass api_key from secret_env() to lift this
            raise ValueError("compute slurm keeps E2B_API_KEY out of the worker's environment, "
                             "where the E2B client reads it: use backend podman or hf-sandbox")
        return self

    @classmethod
    def load(cls, path: Path, env=None, *, data=None):
        """`env` fills `${VAR}` (default: the process environment)."""
        path = Path(path).resolve()
        here = path.parent
        # YAML 1.2 booleans, as legion's specs: `on:` stays a key
        if data is None:
            data = substitute(load_spec_yaml(path.read_text()), os.environ if env is None else env)
        spec = cls.model_validate(data)
        # as the upstream Config.load: a path set in the YAML is relative to it
        for field in ("output_dir", "tools_dir", "resources_dir"):
            value = getattr(spec, field)
            if field in spec.model_fields_set:
                value = here / value.expanduser()
            setattr(spec, field, value.resolve())
        if spec.team_file is not None:
            spec.team_file = (here / spec.team_file.expanduser()).resolve()
        roles = (spec.agents.roles or {}).values()
        for role in roles:
            if role.role_file is not None:
                role.role_file = (here / role.role_file.expanduser()).resolve()
        for loop in (spec.loop, *(role.loop for role in roles)):
            for prompted in (loop, loop and loop.final):
                if prompted and prompted.prompt_file is not None:
                    prompted.prompt = (here / Path(prompted.prompt_file).expanduser()).read_text(
                        encoding="utf-8"
                    )
                    prompted.prompt_file = None  # run.json carries the text
        return spec


def compile_spec(spec: Spec, task: dict, bundle=None, folders: str | None = None) -> SwarmSpec:
    """The SwarmSpec legion runs `spec` as: one type per role, `harness: harbor`, whose `harbor:`
    block holds what a worker needs to start each agent's Trial. `task` is the pinned task
    (`ResolvedTask.manifest()`); `bundle` the built tool bundle (None: no tools); `folders` the
    version of `pack_folders` (None: workers read tools_dir and resources_dir where they are)."""
    team = spec.team_file.read_text(encoding="utf-8") if spec.team_file is not None else ""
    roles, loops = spec.roles(), spec.type_loops()
    label = {name: name if spec.agents.roles else None for name in roles}
    # the folders: a worker builds the tool bundle and loads the resource modules from them
    # inference is the types' (`resolved_model`), outside the harbor block: `legion update` may
    # change it while the run's Trials keep the rest
    config = spec.model_dump(mode="json", include={
        "task", "environment", "tools_dir", "tools", "resources_dir", "namespace", "success_check"})
    if spec.success_check is None:
        config.pop("success_check", None)
    if spec.snapshot_interval_s is not None:
        config["snapshot_interval_s"] = spec.snapshot_interval_s
        config["agents"] = {"count": 1}  # the worker's reduced spec still validates as solo
    if spec.stop_on_success:
        config["stop_on_success"] = True
    config["limits"] = spec.limits.model_dump(
        include={"agent_max_turns", "agent_timeout_seconds", "command_timeout_seconds", "trial_hours"}
    )
    # the inference key goes into every agent's container: never the token a remote worker
    # syncs the bucket and starts sandboxes with
    hub_compute = spec.compute.kind in ("slurm", "hf-jobs")
    remote = hub_compute or any(spec.backend_of(r) in SANDBOXES for r in roles.values())
    # the blocks the roles run on: a role's own, else the run's (unused when every role has one)
    for name, role in roles.items():
        where = f"agents.roles.{name}.inference" if role.inference else "inference"
        if remote and (role.inference or spec.inference).key_env == "HF_TOKEN":
            raise ValueError(f"{where}.api_key_env: HF_TOKEN is the workers' Hub token (bucket, "
                             "sandboxes; the router's default key) and would reach every "
                             "agent's container: name an inference-only token, e.g. "
                             "HF_INFERENCE_TOKEN")
    own, inherit = {}, {}  # each role's compiled block; the roles on the run's: their API
    for name, role in roles.items():  # here, not in Spec: a worker's config has no inference
        kind, harness = spec.harness_of(role), HARNESSES[spec.harness_of(role)]
        inference = role.inference or spec.inference
        where = f"agents.roles.{name}.inference" if role.inference else "inference"
        if harness.host and not (inference.urls and all(
                (p := urlsplit(u)).scheme == "https" and p.hostname == harness.host
                and p.port in (None, 443) for u in inference.urls)):
            raise ValueError(f"agents.roles.{name}: harness {kind} runs only models at "
                             f"https://{harness.host}: set the role's inference.urls to it and "
                             "its api_key_env")
        if harness.host and not inference.api_key_env:
            raise ValueError(f"{where}.api_key_env: name the secret holding the role's "
                             f"{harness.key} (its agents get it under that name)")
        api = api_format(kind, inference, where)
        reasoning_effort(kind, inference, where)  # one the harness does not take: refused here
        if kind != "pi" and inference.max_tokens is not None:
            raise ValueError(f"{where}.max_tokens: Pi's maxTokens; harness {kind} does "
                             "not take it")
        if kind != "pi" and (given := inference.sampling_params()):
            raise ValueError(f"{where}: {', '.join(given)}: harness {kind} does not take "
                             "sampling settings (Pi only)")
        if role.inference is None:
            inherit[name] = api
        own[name] = (role.inference.model_copy(update={"api_format": api})
                     if role.inference and api != role.inference.api_format else role.inference)
    # the roles on the run's block share it (one provider, one max_working): resolved there when
    # they agree, else each gets its own copy
    run_inference, apis = spec.inference, set(inherit.values())
    if len(apis) == 1:
        run_inference = spec.inference.model_copy(update={"api_format": apis.pop()})
    else:
        for name, api in inherit.items():
            if api != spec.inference.api_format:
                own[name] = spec.inference.model_copy(update={"api_format": api})
    board = spec.resources.get("message_board") or {}
    # agents without the worker's proxy socket or gateway
    direct = board.get("transport") != "gateway" and (
        any(spec.backend_of(r) in SANDBOXES for r in roles.values())
        or board.get("transport") == "http")
    if direct and board.get("space_id") and board.get("private") is not False:
        raise ValueError("resources.message_board.private: set it to false: agents never get a "
                         "Hub token, and agents without the worker's proxy socket (sandboxes, "
                         "transport http) cannot pass a private Space's gate")
    for where, w in [("workers", spec.workers)] + [
            (f"agents.roles.{n}.workers", r.workers) for n, r in roles.items() if r.workers]:
        if bad := sorted(k for k in w.env or {} if is_sensitive_env_key(k)):
            # Harbor's check is a loose substring match: KEY, TOKEN, SECRET, PASSWORD,
            # CREDENTIAL, AUTH anywhere in a name refuse it, harmless or not
            raise ValueError(f"{where}.env: {', '.join(bad)} cannot be set here: the block is "
                             "stored in the spec and lands in the worker job's plain env, so "
                             "names containing KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL/AUTH are "
                             "refused (even if harmless). Name a secret the task's verifier "
                             "reads in task.secrets; for another task secret, use the worker "
                             "host's environment: on Slurm add NAME=value to run.env, which "
                             "every worker job sources, and the task's ${NAME} reads it there")
    for name, options in spec.resources.items():
        if options.get("token_env") == ADMIN_TOKEN_ENV:
            raise ValueError(f"resources.{name}.token_env: {ADMIN_TOKEN_ENV} is the world's "
                             "admin secret, never a worker's: name the world's agent secret "
                             "(its LEGION_WORLD_TOKEN)")
    # the task's verifier reads exactly these from the worker (legion.harbor.verifier): never
    # legion's own tokens, nor the workers' Hub or sandbox token where it is theirs
    worker_tokens = (["HF_TOKEN"] if remote else []) + (
        ["E2B_API_KEY"] if any(spec.backend_of(r) == "e2b" for r in roles.values()) else []) + (
        ["BOXD_API_KEY"] if any(spec.backend_of(r) == "boxd" for r in roles.values()) else [])
    for name in spec.task.secrets:
        if name.startswith(OWN_PREFIX):
            raise ValueError(f"task.secrets: {name} is legion's own (its controller and world "
                             "tokens, the worker's settings), never a task's: name the "
                             "verifier's own key, e.g. JUDGE_API_KEY")
        if name in worker_tokens:
            raise ValueError(f"task.secrets: {name} is the workers' own token on this run "
                             "(bucket, Hub, sandboxes) and would reach the task's verifier: name "
                             "a verifier-only key, e.g. JUDGE_API_KEY")
    # besides the inference key (the provider's): what the workers read on their own host
    # sandboxes start with the worker's HF token (hf-sandbox) or E2B key (e2b); an HF Jobs
    # worker needs the HF token for its bucket either way; the task's verifier its `secrets`
    shared = resource_secrets(spec) + spec.task.secrets

    def secrets(backend):
        """A role's workers' secrets: the resources', and its backend's (and compute's)."""
        own = (["HF_TOKEN"] if backend == "hf-sandbox" or spec.compute.kind == "hf-jobs" else []
               ) + (["E2B_API_KEY"] if backend == "e2b" else []
               ) + (["BOXD_API_KEY"] if backend == "boxd" else [])
        return list(dict.fromkeys(shared + own))  # a Space board's HF_TOKEN may be the sandboxes'
    def lifetime(inference: Inference | None) -> Inference | None:
        """An `hf_jobs` block's `timeout` filled in: the job outlives the run by a margin."""
        hj = inference.hf_jobs if inference is not None else None
        if hj is None or hj.timeout is not None:
            return inference
        # past the run's end: its drains and the Trials' grading (the task's verify wait)
        margin = max(SERVER_MARGIN_S, math.ceil(task.get("verify_wait") or 0) + DRAIN_HEADROOM_S)
        s = parse_duration(hj.startup_timeout).total_seconds() + spec.limits.run_timeout_seconds + margin
        return inference.model_copy(update={"hf_jobs": hj.model_copy(
            update={"timeout": legion_duration(math.ceil(s))})})

    # [input, output, cached] by model: a role's own model at its own pricing, any other at the
    # run's (none: $0)
    prices = {"*": spec.pricing} | {
        role.model: role.pricing for role in roles.values() if role.model and role.pricing}
    types = {}
    for name, role in roles.items():
        model, harness = role.model or spec.model, spec.harness_of(role)
        environment = role.environment or spec.environment
        packing = spec.workers.model_dump(exclude_none=True)
        packing |= role.workers.model_dump(exclude_none=True) if role.workers else {}
        slots = {k: packing.pop(k) for k in ("initial", "max_extra") if k in packing}
        ramp, loop = role.ramp, loops.get(name)
        if loop is not None and loop.while_.until is None:  # the run's timeout ends the loop
            until = legion_duration(spec.limits.run_timeout_seconds)
            loop = loop.model_copy(update={"while_": loop.while_.model_copy(
                update={"until": until})})
        tools = bundle.manifest if bundle is not None else {}
        if tools and name not in spec.spawn:
            tools = {**tools, "tools": {k: v for k, v in tools["tools"].items()
                                        if k not in SPAWNING}}
        types[name] = {
            **packing,
            "harness": "harbor",
            "model": model,
            "inference": lifetime(own[name]),
            "pricing": prices.get(model) or prices["*"],
            "name_prefix": role.name_prefix,
            "replicas": 0 if ramp else role.count,  # the ramp raises them
            "replicas_ramp": ramp and {
                "start": ramp.start, "add": ramp.add, "every": legion_duration(ramp.every),
                "max": role.count,
            },
            "workers": slots or None,
            "max_turns": spec.limits.agent_max_turns,
            "secrets": secrets(environment.backend),
            "loop": loop and loop.model_dump(exclude={"resume_prompt", "max_nudges"}),
            "resume_prompt": loop and loop.resume_prompt,
            "max_nudges": loop.max_nudges if loop else DEFAULT_MAX_NUDGES,
            "harbor": {
                "task": task,
                # Pi's is the default: a Pi run compiles as before (a stored spec still matches)
                "config": {**config, "model": model,
                           "environment": environment.model_dump(mode="json")} | (
                    {"harness": harness} if harness != "pi" else {}),
                "team": team,
                "role": label[name],
                "role_text": role.role_file.read_text(encoding="utf-8") if role.role_file else "",
                "tools": tools,
                "tools_sha256": bundle.sha256 if bundle is not None else None,
                "resources": spec.resources,
                # consecutive names and roles; words: none here, each assign carries the run's
                "roster": spec.agents.roster() if spec.naming == "consecutive-id" and spec.mode != "parallel" else {},
                "folders": folders,
                "keep_artifacts": workspace_artifacts(spec.selector.artifact if spec.selector else []),
            },
        }
    swarm = SwarmSpec.model_validate({
        "swarm": spec.name,
        "namespace": spec.namespace,
        "bucket_id": spec.bucket_id,
        "inference": lifetime(run_inference),
        "types": types,
        "dashboard": spec.dashboard,
        "stop_on_success": spec.stop_on_success,
        "mode": spec.mode,
        "selector": spec.selector,
        "spawn": spec.spawn,
        "limits": spec.limits.model_dump(include={"alive", "spawned_total", "budget_usd"}),
        "compute": spec.compute,
        "naming": spec.naming,
    })
    for name, ts in swarm.types.items():  # the task's grading is known only now
        backend = ts.harbor.config["environment"]["backend"]
        if backend not in SANDBOXES or backend == "boxd":  # a boxd machine has no lifetime cap
            continue
        grading = math.ceil(ts.harbor.agent_env_wait)
        setup = E2B_SETUP_S if backend == "e2b" else 0  # as Spec.checks counts it
        if (spec.limits.trial_hours * 3600 + parse_duration(ts.turn_timeout).total_seconds()
                + setup + grading >= SANDBOX_MAX_S):
            raise ValueError(
                f"role {name}: {backend} caps a sandbox at 24 h: limits.trial_hours "
                f"({spec.limits.trial_hours:g} h), the turn_timeout ({ts.turn_timeout})"
                f"{', 10 min of setup' if setup else ''} and the task's grading in the agent's "
                f"sandbox ({grading} s, from its task.toml's verifier timeout) must stay below "
                "it: lower limits.trial_hours")
    most = [max_workers(ts.model_copy(update={"replicas": ts.replicas_ramp.max}) if ts.replicas_ramp
                        else ts) for ts in swarm.types.values()]  # a ramp's max, not its start
    if board.get("space_id") and sum(most) > 1:
        # each worker runs its own resources, and each deploy() rotates the board's operator token
        raise ValueError("resources.message_board.space_id: the worker that starts the board "
                         "deploys it, so a run of more than one worker (a role each, or "
                         "agents_per_worker below the count) cannot: deploy the board once and "
                         "set message_board.url and token_env, or fit the run on one worker")
    if "local_repo" in spec.resources and sum(most) > 1:
        # each worker runs its own resources: a second worker would hold a second repository
        raise ValueError("resources.local_repo: the team's repository lives on one worker, so a "
                         "run of more than one worker (a role each, agents_per_worker below the "
                         "count, or workers.max_extra) cannot share it: fit the run on one worker")
    return swarm


def pack_folders(tools_dir, resources_dir):
    """The run's tools and resources folders (`tools/`, `resources/`; a missing one left out,
    a link inside either refused) as one legion tools bundle (legion.tools.bundle): `legion launch`
    uploads it to the controller as the swarm's tools version, and every worker fetches it by
    that content hash and unpacks it in its own run dir (legion.worker.harbor)."""
    from legion.tools.bundle import pack
    from legion.tools.loader import Manifest

    with tempfile.TemporaryDirectory() as d:
        for name, src in (("tools", Path(tools_dir)), ("resources", Path(resources_dir))):
            if src.is_dir():  # a link inside is kept, so `pack` refuses it (the folder may be one)
                shutil.copytree(src, Path(d) / name, symlinks=True,
                                ignore=shutil.ignore_patterns("__pycache__"))
        return pack(d, Manifest())  # no legion folder tools: Harbor's bundle carries the tools


def resource_secrets(spec: Spec) -> list[str]:
    """The env names resources read a token from on the worker: a plugin's `token_env` (its
    default too) when it connects to a `url` or `repo_id`, HF_TOKEN when it deploys
    a Space (`space_id`), an env world's `secret_env`. Missing modules are refused before
    workers or sandboxes start."""
    from .resources import load_module

    names = []
    for name, options in spec.resources.items():
        path = spec.resources_dir / f"{name}.py"
        if not path.is_file():
            raise ValueError(f"resources.{name}: no resource module {path}")
        schema = getattr(load_module(path), "Options", None)
        settings = schema.model_validate(options) if schema is not None else None
        if (getattr(settings, "url", None) or getattr(settings, "repo_id", None)) and getattr(
                settings, "token_env", None):
            names.append(settings.token_env)
        if getattr(settings, "space_id", None):
            names.append("HF_TOKEN")
        if getattr(settings, "env", None) is not None:  # resources.world.env: the run's secret
            names.append(settings.env.secret_env)
    return names


# From legion's specrender: only UPPERCASE names are variables, so `{spend}` and `${spend}` in
# prompts pass through; `$${` is a literal `${`.
_VAR = re.compile(r"\$\$(?=\{)|\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")


def substitute(data, env):
    """Fill placeholders in every string value. A string that is one placeholder takes the
    value's JSON type (`"${N:-20}"` -> 20, `"0123"` stays a string). Raises naming every unset
    variable without a default."""
    missing = set()

    def rep(m):
        name, default = m.groups()
        if name is None:
            return "$"
        value = env.get(name)
        if value or (value is not None and default is None):  # `:-` as in sh: empty = unset
            return value
        if default is not None:
            return default
        missing.add(name)
        return m.group(0)

    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if not isinstance(v, str):
            return v
        out = _VAR.sub(rep, v)
        whole = _VAR.fullmatch(v)
        if whole and whole.group(1) and out:
            try:
                typed = json.loads(out)
            except ValueError:
                return out
            if isinstance(typed, bool | int | float):
                return typed
        return out

    result = walk(selector_off(data, lambda v: substitute(v, env)))  # a disabled selector's variables aren't needed
    if missing:
        raise ValueError("unset variables without a default: " + ", ".join(sorted(missing)))
    return result
