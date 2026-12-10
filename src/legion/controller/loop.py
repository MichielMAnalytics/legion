"""The loop engine (docs/loop.md): per-type prompting loops, final rounds and the budget stop.

`LoopEngine.tick()` runs every second next to the reconcile loop. Per swarm it first checks
`limits.budget_usd` (at `budget_usd - sum(final.reserve_usd)`: stop loops, drop pending
prompts, run final rounds; at `budget_usd`: stop every agent), then per type with a `loop:`
evaluates `while` and sends what is due. Every prompt goes through the bulk-prompt path
(`state: idle, skip_pending: true`), so a loop never stacks prompts and every turn is admitted
under `max_working` like any other.

Who sends the loop prompt (`mode`):
- `worker`: `every: turn_end` on a provider without `max_working`. The controller sends one
  `loop_start` per agent; the worker re-sends the prompt each time a turn completes, until
  `max_rounds`, the deadline, a `loop_stop` or 3 failed turns in a row (a turn that hit
  `max_turns` is not a failure; the controller logs it as `loop_max_turns`).
- `controller`: a duration `every`, or `turn_end` under `max_working` (a worker-side loop
  would keep its slot from turn to turn and starve the agents queued behind it). The controller
  prompts on `turn_ended` events or when `every` has passed since the agent's last loop prompt.

Wake-ups
(`wake(agent, reason)`, fed by the workers' resource events for `on: message_board.*`) queue the loop
prompt after a 2 s debounce, at most one per `wake.min_gap` per agent and `wake.max` per run
(or `wake.window`); by default a wake prompt is not a round (`wake.counts_as_round`). Each one
sent is a `loop_wake` event.

State lives in the store (`loops`, `loop_agents`, `swarm_flags`), so a controller restart
picks the loops up where they were. Swarm-level events go to the stream `_swarm.<swarm>`
(`GET /swarms/{swarm}/events`); per-agent ones (`final_round`) also to the agent's stream.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from legion.controller.reconcile import agent_state, can_resume, swarm_stream
from legion.controller.store import Row, Store, agent_tokens
from legion.models import (
    INFRA_STOP_REASONS,
    AgentState,
    Event,
    LoopMeta,
    LoopSpec,
    LoopStartCommand,
    LoopStatus,
    LoopStopCommand,
    PromptCommand,
    StopCommand,
    SwarmSpec,
    TypeSpec,
    agent_cap,
    hit_max_turns,
    parse_duration,
    until_deadline,
)

log = logging.getLogger("legion.loop")

WAKE_DEBOUNCE = 2.0  # s of quiet after the last wake before the prompt goes out
WAKE_MAX_DELAY = 10.0  # s, a wake is never held longer than this by a stream of new wakes
STALL_AFTER = 30.0  # s idle in a worker-side loop with nothing in flight: send loop_start again
ACK_TIMEOUT = 60.0  # s to wait for a worker's loop_stopped before the final prompt goes anyway
ERROR_LIMIT = 3  # failed loop turns in a row (not max_turns) end an agent's loop (both sides)
# s since the first of a run of timeout / model_transport turns during which they do not count
# toward ERROR_LIMIT (about the worker side's retry span); after it each one counts, so a model
# server that stays down still ends the loop
TRANSIENT_FOR = 1800.0
RESTOP_EVERY = 30.0  # s, hard budget stop: min gap between repeated stops to one working agent
# Default bound on the final round (and on lingering turns after a loop stops): at least 15 min,
# or two turn timeouts plus 3 min margin (in-flight turn + final turn + grace).
FINAL_TIMEOUT_FLOOR = 900.0
FINAL_TIMEOUT_MARGIN = 180.0
LOOP_KINDS = ("loop",)
NOTICE_KEEP = 100  # pending notices kept per agent (the oldest go first)
NOTICE_GROUPS = 5  # (kind, thread) groups named in the notice line; the rest are counted
NOTICE_NAMES = 3  # names shown per group
NOTICE_HEAD = "New for you since your last round: "
# s after the controller saw the armed loop_start leave the queue before a `loop_prompt` counts
# as the round that carried it: one emitted just before the fetch can arrive up to a worker
# event flush (3 s) later. Erring late shows the line twice, never drops it.
NOTICE_FETCH_MARGIN = 5.0


def _ts(t: float) -> datetime:
    return datetime.fromtimestamp(t, UTC)


def _spec_hash(lp: LoopSpec) -> str:
    """Defaults left out: deleting a field (or adding one with a default) keeps the hash."""
    return hashlib.sha256(lp.model_dump_json(exclude_defaults=True).encode()).hexdigest()[:12]


def _clock_start(lp: LoopSpec, L: dict) -> float | None:
    """Where `while.until`, `{elapsed}` and `{wall}` count from: the loop's start, or with
    `until_from: first_turn` the type's first turn in this run of the loop (None before it)."""
    if lp.while_.until_from == "first_turn":
        return L.get("first_turn_at")
    return L["started_at"]


def _round_text(lp: LoopSpec, st: dict) -> str:
    """`start_prompt` while the agent has had no round in this run of the loop, else `prompt`."""
    if lp.start_prompt is not None and st["rounds"] == 0:
        return lp.start_prompt
    return lp.prompt or ""


def _custom(ev: Event) -> dict[str, Any]:
    """A worker custom event's own payload (pi `custom` entry: data.data)."""
    inner = ev.data.get("data") if isinstance(ev.data, dict) else None
    return inner if isinstance(inner, dict) else {}


def _prompt_ids(data: dict[str, Any]) -> set[str]:
    """Prompt IDs carried by a `turn_ended` or `turn_interrupted` event payload."""
    ids: set[str] = set()
    if isinstance(pid := data.get("prompt_id"), str) and pid:
        ids.add(pid)
    if isinstance(pids := data.get("prompt_ids"), list):
        ids.update(p for p in pids if isinstance(p, str) and p)
    return ids


def _is_loop_body(body: str, kinds: tuple[str, ...] = LOOP_KINDS) -> bool:
    try:
        meta = json.loads(body).get("loop") or {}
    except ValueError:
        return False
    return meta.get("kind") in kinds


def _wake_capped(lp: LoopSpec, st: dict, now: float) -> bool:
    """The agent has had `wake.max` wake prompts in this run (or in the last `wake.window`)."""
    cap = lp.wake.max
    if cap is None:
        return False
    if lp.wake.window is None:
        return st.get("wakes", 0) >= cap
    window = parse_duration(lp.wake.window).total_seconds()
    return sum(1 for t in st.get("wake_times", []) if now - t < window) >= cap


def _is_wake(meta: dict) -> bool:
    """A loop prompt's meta (or a worker's `loop` report) names a wake prompt. A worker older
    than `wake` reports only `counted: false`, which is always a wake."""
    return meta.get("wake") is True or meta.get("counted") is False


def _unwake(st: dict) -> None:
    """A wake prompt was dropped or deferred: not a wake after all (its wake allowance comes
    back; the round, when it counted one, is rolled back by the caller)."""
    st["wakes"] = max(0, st.get("wakes", 0) - 1)
    if st.get("wake_times"):
        st["wake_times"] = st["wake_times"][:-1]
    st["wake_last"] = st["wake_times"][-1] if st.get("wake_times") else None


def _who(n: dict) -> str:
    # no braces (the worker's renderer would take `{round}` in a name for a placeholder)
    name = "".join(c for c in str(n.get("from") or "?") if c not in "{}\n\r")[:64]
    return f"@{name}" if n.get("human") else name


def notice_line(notices: list[dict]) -> str:
    """The one line appended to a round prompt (`loop.notices`): the board notifications since
    the agent's last round, grouped by (kind, thread): mentions by humans first, then other
    mentions, then replies in the agent's threads, each in the order they came; at most
    NOTICE_GROUPS groups and NOTICE_NAMES names per group (humans first), the rest counted."""
    if any(n.get("channel") or n["kind"] in ("dm", "channel") for n in notices):
        return extended_notice_line(notices)
    groups: dict[tuple[str, int], list[dict]] = {}
    for n in notices:
        groups.setdefault((n["kind"], n["thread"]), []).append(n)

    def rank(item: tuple[tuple[str, int], list[dict]]) -> int:
        (kind, _), ns = item
        return (0 if kind == "mention" else 2) + (0 if any(n.get("human") for n in ns) else 1)

    ordered = sorted(groups.items(), key=rank)  # stable: first come first within a rank
    parts = []
    for (kind, thread), ns in ordered[:NOTICE_GROUPS]:
        names = list(dict.fromkeys(_who(n) for n in sorted(ns, key=lambda n: not n.get("human"))))
        shown = ", ".join(names[:NOTICE_NAMES])
        if len(names) > NOTICE_NAMES:
            shown += f", +{len(names) - NOTICE_NAMES} more"
        k = len(ns)
        if kind == "mention":
            parts.append(f"{shown} mentioned you in thread {thread}" if k == 1
                         else f"{k} mentions of you in thread {thread} ({shown})")
        else:
            parts.append(f"{k} {'reply' if k == 1 else 'replies'} in your thread {thread} ({shown})")
    rest = ordered[NOTICE_GROUPS:]
    if rest:
        more = sum(len(ns) for _, ns in rest)
        threads = list(dict.fromkeys(str(t) for (_, t), _ in rest))
        parts.append(f"+{more} more in thread{'s' if len(threads) > 1 else ''} "
                     + ", ".join(threads[:NOTICE_GROUPS]) + (", ..." if len(threads) > NOTICE_GROUPS else ""))
    return NOTICE_HEAD + "; ".join(parts) + ". Read them if useful."


def with_notices(text: str, line: str | None) -> str:
    return f"{text.rstrip()}\n\n{line}" if line else text


def _new_agent() -> dict[str, Any]:
    return {"phase": "new", "rounds": 0, "last_sent": None,
            "wstarted": None, "stop_sent": None, "acked": False, "last_activity": None,
            "turn_done": False, "errors": 0, "transient_since": None, "done_reason": None,
            "final": None, "final_sent": None, "final_prompt_ids": [],
            "wakes": 0, "wake_last": None, "wake_times": [],  # wake prompts sent (`on:`)
            "inflight": None}  # {kind, round} of a loop prompt the worker took, until its turn starts


def _agent_output_tokens(a: Row, st: dict | None = None) -> int:
    """Cumulative output tokens for `a` from the store's monotonic token accounting."""
    return sum(u.output for u in agent_tokens(a).values())


def _final_timeout(ts: TypeSpec) -> float:
    """How long the final round waits for lingering or stuck agents before stopping them and
    finishing: explicit `loop.final.timeout`, else at least 15 min (or 2 * turn_timeout + 3 min)."""
    if ts.loop is not None and ts.loop.final is not None and ts.loop.final.timeout_s is not None:
        return ts.loop.final.timeout_s
    return max(FINAL_TIMEOUT_FLOOR, 2 * parse_duration(ts.turn_timeout).total_seconds() + FINAL_TIMEOUT_MARGIN)


def _agent_budget_reason(a: Row, ts: TypeSpec, st: dict | None = None) -> str | None:
    """Per-agent loop budget exceeded: `agent_usd` or `agent_output_tokens`, else None."""
    cap = agent_cap(ts)
    if cap is not None and a["cost"] >= cap:
        return "agent_usd"
    max_output = ts.loop.while_.agent_output_tokens if ts.loop else None
    if max_output is not None and _agent_output_tokens(a) >= max_output:
        return "agent_output_tokens"
    return None


def extended_notice_line(notices: list[dict]) -> str:
    groups = {}
    for n in notices:
        groups.setdefault((n["kind"], n.get("channel", ""), n["thread"]), []).append(n)
    parts = []
    ordered = sorted(groups.items(), key=lambda x: {"dm": 0, "mention": 1, "reply": 2}.get(x[0][0], 3))
    for (kind, channel, thread), ns in ordered[:NOTICE_GROUPS]:
        names = list(dict.fromkeys(_who(n) for n in ns))
        shown = ", ".join(names[:NOTICE_NAMES])
        if len(names) > NOTICE_NAMES:
            shown += f", +{len(names) - NOTICE_NAMES} more"
        where = "".join(c for c in str(channel) if c not in "{}\n\r")[:64]
        suffix = f" in #{where}" if where else ""
        if kind == "dm":
            parts.append(f"DM from {shown} (channel {where})")
        elif kind == "mention":
            parts.append(f"{shown} mentioned you{suffix}, thread {thread}")
        elif kind == "channel":
            parts.append(f"new topic{suffix}, thread {thread} ({shown})")
        else:
            parts.append(f"{len(ns)} replies{suffix}, thread {thread} ({shown})")
    if len(ordered) > NOTICE_GROUPS:
        parts.append(f"+{len(ordered) - NOTICE_GROUPS} more groups")
    return NOTICE_HEAD + "; ".join(parts) + ". Read them if useful."


# A prompt sender: (swarm, type, agents, build) -> names of the agents that got a prompt.
# `build(agent_row)` makes the agent's PromptCommand. It is the bulk-prompt path with
# state=idle and skip_pending=true (api.py `prompt_many`).
Sender = Callable[[str, str, list[Row], Callable[[Row], PromptCommand]], list[str]]
# (swarm spec, type) -> True when the type's provider enforces max_working.
Capped = Callable[[SwarmSpec, str], bool]
# (agent row, worker row, now) -> working/idle as the controller knows it (api.py turn_state).
TurnState = Callable[[Row, Row | None, float], AgentState]


class LoopEngine:
    def __init__(self, store: Store, *, send: Sender, clock: Callable[[], datetime],
                 capped: Capped | None = None, turn_state: TurnState | None = None) -> None:
        self.store = store
        self.send = send
        self.clock = clock
        self.capped = capped or (lambda spec, t: False)
        self.turn_state = turn_state or (
            lambda a, w, now: agent_state(a, w, now, store.liveness(a["swarm"])))
        self._lock = threading.RLock()
        # agent -> first, last, why, events, message IDs: queued wakes not yet sent
        self._wakes: dict[str, tuple[float, float, list[str], int, set[int]]] = {}
        self._stops: dict[str, float] = {}  # agent -> last StopCommand under the hard budget stop

    # ------------------------------------------------------------------ events out
    def _event(self, swarm: str, kind: str, data: dict[str, Any], agent: str | None = None) -> None:
        now = _ts(self.clock().timestamp())
        self.store.append_events(swarm, swarm_stream(swarm),
                                 [Event(type=kind, ts=now, agent=agent or "", data=data)])
        if agent:
            self.store.append_events(swarm, agent, [Event(type=kind, ts=now, agent=agent, data=data)])

    # ------------------------------------------------------------------ public seams
    def ingesting(self) -> threading.RLock:
        """Held around one agent's event batch: its turn state going public (`turn_seen`) and
        `on_events` happen with no tick in between, so `while.quiet` never sees an agent idle
        before the activity of the turn that just ended."""
        return self._lock

    def wake(self, agent: str, reason: str, *, msg_id: int | None = None) -> bool:
        """Queue the agent's loop prompt (debounced WAKE_DEBOUNCE s, held until `wake.min_gap`
        after its last wake prompt, skip_pending), e.g. for a comms mention. Only for a running
        loop whose `on:` lists `reason` (or its prefix before ':') in a swarm the hard budget
        stop has not stopped, and while the agent is under `wake.max`; returns False when the
        wake was ignored."""
        with self._lock:
            a = self.store.get_agent(agent)
            if a is None or self.hard_stopped(a["swarm"]):
                return False
            sw = self.store.get_swarm(a["swarm"])
            ts = sw["spec"].types.get(a["type"]) if sw else None
            if ts is None or ts.loop is None:
                return False
            if reason not in ts.loop.on and reason.split(":", 1)[0] not in ts.loop.on:
                return False
            L = self.store.get_loops(a["swarm"]).get(a["type"])
            st = self.store.get_loop_agent(agent)
            if not L or L["state"] != "running" or not st or st["phase"] != "looping":
                return False
            now = self.clock().timestamp()
            if done := _agent_budget_reason(a, ts, st):
                self._agent_done(a, st, L, done, now)
                self.store.put_loop_agent(agent, a["swarm"], a["type"], st)
                return False
            if _wake_capped(ts.loop, st, now):
                self._wakes.pop(agent, None)
                return False
            first, _, why, n, ids = self._wakes.get(agent, (now, now, [], 0, set()))
            if type(msg_id) is int:
                ids.add(msg_id)
            self._wakes[agent] = (first, now, [*why, reason][-10:], n + 1, ids)
            return True

    def notice(self, agent: str, reason: str, data: dict[str, Any]) -> bool:
        """A board notification for the agent (a message_board `resource` event from its
        worker): kept, with the loop agent's state in the store, until its next round prompt
        names it (`loop.notices`). Ignored for a type without `loop.notices`, an agent out of
        its loop and a message already kept. `reason`: mention or thread."""
        with self._lock:
            a = self.store.get_agent(agent)
            if a is None:
                return False
            sw = self.store.get_swarm(a["swarm"])
            ts = sw["spec"].types.get(a["type"]) if sw else None
            if ts is None or ts.loop is None or not ts.loop.notices:
                return False
            st = self.store.get_loop_agent(agent)
            thread, mid = data.get("thread"), data.get("msg_id")
            if (st is None or st["phase"] == "done" or not isinstance(thread, int)
                    or _agent_budget_reason(a, ts, st) is not None):
                return False
            kind = reason if reason in ("mention", "dm", "channel") else "reply"
            pending = st.get("notices") or []
            if mid is not None and any(n["msg_id"] == mid and n["kind"] == kind for n in pending):
                return False
            sender = str(data.get("from") or "?")
            human = data.get("identity_type") == "user" if "identity_type" in data else (
                sender != "?" and self.store.get_agent(sender) is None)  # not one of ours
            pending.append({"msg_id": mid, "thread": thread, "from": sender, "kind": kind,
                            "human": human})
            if data.get("channel"):
                pending[-1]["channel"] = str(data["channel"])
            st["notices"] = pending[-NOTICE_KEEP:]
            self.store.put_loop_agent(agent, a["swarm"], a["type"], st)
            return True

    def board(self, agent: str, source: str, reason: str, data: dict[str, Any]) -> bool:
        """A board event for the agent: its notice (`notice`) and its wake (`wake`) under one
        lock, so no tick (`while.quiet`) sees the one without the other. Returns whether it
        woke the agent."""
        with self._lock:
            try:
                self.notice(agent, reason, data)
            except Exception:  # a notice never costs the wake
                log.exception("loop notice failed for %s", agent)
            return self.wake(agent, f"{source}.{reason}", msg_id=data.get("msg_id"))

    def control(self, swarm: str, type_name: str, action: str, final: bool = True) -> LoopStatus:
        """POST /swarms/{swarm}/loop start|stop: stop (optionally without the final round) or start
        the loop again from round 0."""
        with self._lock:
            sw = self.store.get_swarm(swarm)
            ts = sw["spec"].types.get(type_name) if sw else None
            if ts is None or ts.loop is None:
                raise KeyError(f"type {type_name!r} in swarm {swarm!r} has no loop")
            L = self.store.get_loops(swarm).get(type_name)
            now = self.clock().timestamp()
            if action == "stop":
                if L is None:
                    L = self._new_loop(sw["spec"], type_name, ts, now)
                if L["state"] == "running":
                    self._stop(swarm, type_name, ts, L, "manual", final=final, now=now)
                elif L["state"] == "final":  # a hand stop: a raised `until` must not reopen it
                    L["reason"] = "manual"
                    self.store.put_loop(swarm, type_name, L)
                    if not final:
                        self._finish(swarm, type_name, L, now, "final round skipped")
            else:
                if self.store.swarm_flags(swarm).get("budget_stop"):
                    raise ValueError(f"swarm {swarm!r} is stopped by limits.budget_usd; raise it "
                                     "(legion update) before starting a loop again")
                if L is None or L["state"] in ("final", "done"):
                    self._start(sw["spec"], type_name, ts, now, restart=L is not None)
            return self.status(swarm, type_name, detail=False)

    def _put_budget(self, swarm: str, body: dict[str, Any]) -> None:
        """Write the budget-stop flags, keeping the swarm's pause holds."""
        flags = self.store.swarm_flags(swarm)
        self.store.put_swarm_flags(swarm, {**body, **{k: flags[k] for k in ("holds", "released")
                                                      if flags.get(k)}})

    # ------------------------------------------------------------------ pause / resume
    def pause(self, swarm: str, types: list[str] | None = None, agents: list[str] | None = None,
              *, interrupt: bool = False, reason: str = "", by: str = "operator",
              auto: bool = False, release: bool = False) -> dict[str, Any]:
        """Hold types and/or agents (both None: every type): no new prompt reaches them and
        their loops skip them without counting rounds, until `resume`. `interrupt` also stops
        the turns in flight (`stop`). An automatic hold never replaces an operator's one.
        `release` (`legion stop --release`) also marks the swarm released: reconcile drains
        every worker and launches none until `resume(release=True)`. Returns the swarm's holds."""
        with self._lock:
            sw = self.store.get_swarm(swarm)
            if sw is None:
                raise KeyError(f"no swarm {swarm!r}")
            if types is None and agents is None:
                types = sorted(sw["spec"].types)
            unknown = [t for t in types or [] if t not in sw["spec"].types]
            unknown += [n for n in agents or [] if (a := self.store.get_agent(n)) is None
                        or a["swarm"] != swarm]
            if unknown:
                raise KeyError(f"not in swarm {swarm!r}: {', '.join(unknown)}")
            flags = self.store.swarm_flags(swarm)
            h = flags.setdefault("holds", {"types": {}, "agents": {}})
            entry = {"since": self.clock().timestamp(), "reason": reason, "by": by, "auto": auto}
            new: dict[str, list[str]] = {"types": [], "agents": []}
            for key, names in (("types", types or []), ("agents", agents or [])):
                for n in names:
                    if n not in h[key] or (not auto and h[key][n].get("auto")):
                        h[key][n] = entry
                        new[key].append(n)
            released = release and not flags.get("released")
            if released:
                flags["released"] = {"since": entry["since"], "reason": reason, "by": by}
                self.store.put_control(swarm, "unsynced", {})  # this release's report starts empty
                self._event(swarm, "released", {"reason": reason, "by": by})
            changed = released or new["types"] or new["agents"]
            if not changed and not interrupt:
                return h
            if changed:  # already held: `interrupt` still cuts the turns below
                self.store.put_swarm_flags(swarm, flags)
                self._event(swarm, "paused", {**new, "reason": reason, "by": by, "auto": auto,
                                              "interrupt": interrupt})
            if interrupt:
                workers = {w["id"]: w for w in self.store.list_workers(swarm)}
                loops = self.store.get_loops(swarm)
                now = self.clock().timestamp()
                for a in self.store.list_agents(swarm):
                    named = a["type"] in (types or []) or a["name"] in (agents or [])
                    if (named and a["worker"] and not a["removing"]
                            and self.turn_state(a, workers.get(a["worker"]), now)
                            == AgentState.working):
                        # a worker-side loop would re-prompt the stopped turn: end it first
                        st = self.store.get_loop_agent(a["name"])
                        if ((loops.get(a["type"]) or {}).get("mode") == "worker" and st
                                and st["wstarted"] and not st["acked"]):
                            self.store.enqueue_command(a["worker"], LoopStopCommand(
                                agent=a["name"], reason="held").model_dump_json())
                            st["stop_sent"] = now
                            self.store.put_loop_agent(a["name"], swarm, a["type"], st)
                        self.store.enqueue_command(a["worker"],
                                                   StopCommand(agent=a["name"]).model_dump_json())
                        self._stops[a["name"]] = now
            return h

    def resume(self, swarm: str, types: list[str] | None = None, agents: list[str] | None = None,
               *, by: str = "operator", auto_only: bool = False,
               reason: str | None = None, release: bool = False) -> dict[str, Any]:
        """Lift holds: the named ones, or all (both None). `auto_only`: only the holds the
        controller made itself (world down), never an operator's. `reason`: only
        holds with that reason (each automatic source lifts its own). Queued prompts and wakes
        go out on the next poll / tick. `release` also clears `released` (`legion launch`):
        the workers relaunch. Returns the swarm's holds."""
        with self._lock:
            if self.store.get_control(swarm, "success"):
                raise ValueError("this swarm succeeded; launch a new run")
            flags = self.store.swarm_flags(swarm)
            if release and flags.pop("released", None) is not None:
                self.store.put_swarm_flags(swarm, flags)
                self._event(swarm, "unreleased", {"by": by})
            h = flags.get("holds")
            if not h:
                return {"types": {}, "agents": {}}
            gone: dict[str, list[str]] = {"types": [], "agents": []}
            for key, names in (("types", types), ("agents", agents)):
                pick = names if names is not None else (list(h[key]) if types is None
                                                        and agents is None else [])
                for n in pick:
                    if n in h[key] and (not auto_only or h[key][n].get("auto")) and (
                            reason is None or h[key][n].get("reason") == reason):
                        del h[key][n]
                        gone[key].append(n)
            if not gone["types"] and not gone["agents"]:
                return h
            if not h["types"] and not h["agents"]:
                del flags["holds"]
            self.store.put_swarm_flags(swarm, flags)
            self._event(swarm, "resumed", {**gone, "by": by, "auto": auto_only})
            for w in self.store.list_workers(swarm):  # wake parked command polls
                self.store.listener("commands", w["id"])
            return flags.get("holds") or {"types": {}, "agents": {}}

    def task_success(self, spec: SwarmSpec, worker_id: str, incarnation: str | None, agents) -> None:
        """Accept only worker heartbeat evidence, never model/transcript events."""
        with self._lock:
            winner = self.store.get_control(spec.swarm, "success")
            if not spec.stop_on_success and winner is None:
                return
            for report in agents:
                agent = self.store.get_agent(report.name)
                trial = report.trial or {}
                evidence = trial.get("success")
                if (not agent or agent["swarm"] != spec.swarm or agent["worker"] != worker_id
                        or not isinstance(evidence, dict) or not trial.get("id")
                        or evidence.get("trial_id") != trial["id"]):
                    continue
                ts = spec.types.get(agent["type"])
                if not ts or not ts.harbor or not ts.harbor.config.get("success_check"):
                    continue
                if winner is None and spec.stop_on_success:
                    winner = {**evidence, "agent": report.name, "worker": worker_id,
                              "incarnation": incarnation,
                              "accepted_at": self.clock().isoformat()}
                    self.store.put_control(spec.swarm, "success", winner)
                    self._event(spec.swarm, "task_success", winner)
                elif (winner and winner["agent"] == report.name
                      and winner["worker"] == worker_id and winner.get("incarnation") == incarnation
                      and winner["trial_id"] == trial["id"]
                      and evidence.get("verification") in ("passed", "failed")
                      and (winner.get("verification") != evidence["verification"]
                           or winner.get("artifact_error") != evidence.get("artifact_error"))):
                    winner.update(verification=evidence["verification"], rewards=evidence.get("rewards"),
                                  artifact_error=evidence.get("artifact_error"))
                    self.store.put_control(spec.swarm, "success", winner)
                    self._event(spec.swarm, "success_verified", winner)
            if winner:
                self._stop_success(spec)

    def _stop_success(self, spec: SwarmSpec) -> None:
        if not self.store.swarm_flags(spec.swarm).get("released"):  # once; _keep_stopped re-stops
            self.pause(spec.swarm, interrupt=True, release=True, reason="task_success",
                       by="controller")
        self._drop(spec.swarm)
        now = self.clock().timestamp()
        for name, loop in self.store.get_loops(spec.swarm).items():
            if name in spec.types and loop["state"] in ("running", "final"):
                self._stop(spec.swarm, name, spec.types[name], loop, "task_success",
                           final=False, now=now)
        self._keep_stopped(spec, now)

    def hard_stopped(self, swarm: str) -> bool:
        return (self.store.swarm_flags(swarm).get("budget_stop") == "hard"
                or bool(self.store.get_control(swarm, "success")))

    # ------------------------------------------------------------------ status
    def status(self, swarm: str, type_name: str, *, detail: bool = False) -> LoopStatus | None:
        return loop_status(self.store, swarm, type_name, detail=detail)

    # ------------------------------------------------------------------ events in
    def on_events(self, a: Row, events: list[Event], spec: SwarmSpec | None = None) -> None:
        """Turn and loop events from the agent's worker (post_events), in worker order. `spec`
        is the agent's swarm spec when the caller has it at hand."""
        if not any(ev.type in ("loop_prompt", "loop_stopped", "turn_started", "turn_ended",
                               "turn_interrupted", "prompt_deferred") for ev in events):
            return
        with self._lock:
            if spec is None:
                sw = self.store.get_swarm(a["swarm"])
                spec = sw["spec"] if sw else None
            ts = spec.types.get(a["type"]) if spec else None
            L = self.store.get_loops(a["swarm"]).get(a["type"])
            if ts is None or ts.loop is None or L is None:
                return
            now = self.clock().timestamp()
            # after this batch's own reports (a worker loop that ended in it is not refreshed)
            first = (L.get("first_turn_at") is None and L["state"] == "running"
                     and any(ev.type == "turn_started" for ev in events))
            st = self.store.get_loop_agent(a["name"])
            if st is None:
                if first:
                    self._first_turn(spec, a, ts, L, now)
                return
            stop_reason = None
            for ev in events:
                d = _custom(ev)
                if ev.type == "loop_prompt":
                    st["last_activity"] = now
                    arm = st.get("notice_armed")
                    if (arm and not arm.get("used") and d.get("kind") == "loop" and not d.get("wake")
                            and self._fetched(a, arm, now)
                            and now - arm["fetched"] >= NOTICE_FETCH_MARGIN):
                        arm["used"] = True  # this round carried the line: plain again next tick
                    st["inflight"] = {"kind": d.get("kind"), "round": d.get("round"),
                                      "counted": d.get("counted", True), "wake": d.get("wake", False)}
                    if d.get("kind") == "final":
                        st["final"] = "delivered"
                    elif isinstance(d.get("round"), int):
                        st["rounds"] = max(st["rounds"], d["round"])
                elif ev.type == "turn_started":
                    st["inflight"] = None
                elif ev.type == "prompt_deferred":
                    self._undeliver(st, d.get("loop") or st.get("inflight"), now)
                elif ev.type == "loop_stopped":
                    st["acked"] = True
                    st["wstarted"] = None
                    # an infrastructure reason (a worker whose Trials cannot start) ends a
                    # controller-side loop's agent too: nothing would start its turns
                    if (d.get("reason") in ("max_rounds", "errors", "deadline",
                                            "agent_output_tokens", "agent_usd",
                                            *INFRA_STOP_REASONS)
                            and st["phase"] == "looping"):
                        st["phase"], st["done_reason"] = "done", d["reason"]
                elif ev.type in ("turn_ended", "turn_interrupted"):
                    st["last_activity"] = now
                    max_turns = ev.type == "turn_ended" and hit_max_turns(d)
                    if max_turns:  # not an error (below), but the operator sees each one
                        kind = "final" if st["final"] == "delivered" else "loop"
                        self._event(a["swarm"], "loop_max_turns",
                                    {"type": a["type"], "kind": kind, "round": st["rounds"],
                                     "calls": d.get("num_turns")}, agent=a["name"])
                    # Only completion of an actual final-round prompt settles the final round:
                    # ignore delayed completions from the preceding loop turn, while accepting
                    # completion from any outstanding final prompt attempt (including one whose
                    # event flush trailed a retry) and dropping queued final retries once done.
                    known_final_pids = set(st.get("final_prompt_ids") or ())
                    if legacy_pid := st.get("final_prompt_id"):
                        known_final_pids.add(legacy_pid)
                    ev_pids = _prompt_ids(d)
                    matched_pid = bool(known_final_pids & ev_pids)
                    # the worker says whether the turn was the final round's (an older one: unsaid)
                    if d.get("final") is not False and (
                        (st["final"] == "delivered" and (not known_final_pids or not ev_pids or matched_pid))
                        or (st["final"] == "sent" and matched_pid)
                    ):
                        st["final"] = "done"
                        st["final_prompt_ids"] = []
                        st.pop("final_prompt_id", None)
                        self.store.drop_prompts(
                            a["swarm"],
                            keep=lambda body: not _is_loop_body(body, ("final",)),
                            agent=a["name"],
                        )
                        continue
                    if st["phase"] != "looping":
                        continue
                    held = self.store.held(a)  # a turn cut or ended under a pause hold: not counted
                    status = d.get("status") if ev.type == "turn_ended" else "interrupted"
                    budget_cut = d.get("reason") == "agent_output_tokens"
                    if L.get("mode") == "controller" and held:
                        st["turn_done"] = True
                    elif L.get("mode") == "controller":
                        transient = d.get("reason") in ("timeout", "model_transport")
                        if status == "completed" or max_turns or budget_cut:
                            st["errors"], st["transient_since"] = 0, None
                        elif not transient:
                            st["errors"] += 1
                        elif st.get("transient_since") is None:
                            st["transient_since"] = now
                        elif now - st["transient_since"] > TRANSIENT_FOR:
                            st["errors"] += 1
                        if st["errors"] >= ERROR_LIMIT:
                            stop_reason = "errors"
                        st["turn_done"] = True
                    if stop_reason is None:
                        if budget_cut:
                            stop_reason = "agent_output_tokens"
                        elif budget_done := _agent_budget_reason(a, ts, st):
                            stop_reason = budget_done
            if stop_reason and st["phase"] == "looping":
                self._agent_done(a, st, L, stop_reason, now)
            self.store.put_loop_agent(a["name"], a["swarm"], a["type"], st)
            if first:
                self._first_turn(spec, a, ts, L, now)

    def _first_turn(self, spec: SwarmSpec, a: Row, ts: TypeSpec, L: dict, now: float) -> None:
        """The type's first turn in this run of the loop (any agent's, whatever prompted it):
        `until_from: first_turn` counts `until` from here. Kept whatever `until_from` says, so
        a re-apply that switches to `first_turn` finds it. With `first_turn`: the event, and the
        running worker-side loops get their `loop_start` again (same run, so their round counts
        stay) with the clock and deadline they were sent without."""
        L["first_turn_at"] = now
        self.store.put_loop(a["swarm"], a["type"], L)
        if ts.loop is None or ts.loop.while_.until_from != "first_turn":
            return
        self._event(a["swarm"], "loop_first_turn", {
            "type": a["type"], "agent": a["name"], "after_s": round(now - L["started_at"], 3)})
        if L.get("mode") != "worker":
            return
        flags = self.store.swarm_flags(a["swarm"])
        for b in self.store.list_agents(a["swarm"], a["type"]):
            st = self.store.get_loop_agent(b["name"])
            if (st is None or st["phase"] != "looping" or not st["wstarted"] or st["acked"]
                    or st["stop_sent"] or not b["worker"] or b["removing"]
                    or self.store.held(b, flags)):
                continue  # no worker loop running, or a stop on its way: not undone here
            self._loop_start(spec, a["type"], ts, L, b, st, now, refresh=True)
            self.store.put_loop_agent(b["name"], a["swarm"], a["type"], st)

    def _fetched(self, a: Row, arm: dict, now: float) -> bool:
        """The armed loop_start left its worker's command queue (`arm["fetched"]`: when the
        controller first saw it gone)."""
        if arm.get("fetched") is None:
            for c in self.store.commands_for(a["worker"]) if a["worker"] else []:
                try:
                    body = json.loads(c["body"])
                except ValueError:
                    continue
                if body.get("kind") == "loop_start" and body.get("agent") == a["name"]:
                    return False
            arm["fetched"] = now
        return True

    def _undeliver(self, st: dict, took: dict | None, now: float) -> None:
        """The worker refused a loop prompt it had taken (draining, stopping): undo what its
        `loop_prompt` advanced, so the same prompt goes again on a later tick. Not counted as
        another round."""
        st["inflight"] = None
        if not took:
            return
        kind = took.get("kind")
        if kind == "loop" and _is_wake(took):
            _unwake(st)
        if kind == "final":
            if st["final"] in ("sent", "delivered"):
                st["final"], st["final_sent"] = None, None
        elif kind == "loop" and took.get("counted") is False:
            st["turn_done"] = True  # no turn runs; the cadence (`last_sent`) is left as it was
        elif kind == "loop" and isinstance(took.get("round"), int):
            st["rounds"] = min(st["rounds"], max(0, took["round"] - 1))
            st["last_sent"], st["turn_done"] = None, True
            if st["phase"] == "done" and st["done_reason"] == "max_rounds":
                st["phase"], st["done_reason"] = "looping", None

    # ------------------------------------------------------------------ the tick
    def tick(self) -> None:
        with self._lock:
            for sw in self.store.list_swarms():
                if sw["removing"]:
                    continue
                try:
                    self._tick_swarm(sw["spec"])
                except Exception:
                    log.exception("loop tick for %s failed", sw["spec"].swarm)

    def _tick_swarm(self, spec: SwarmSpec) -> None:
        if self.store.get_control(spec.swarm, "success"):
            self._stop_success(spec)
            return
        now = self.clock().timestamp()
        loops = self.store.get_loops(spec.swarm)
        phase = self._budget(spec, loops, now)
        for type_name in set(loops) - set(spec.types):
            self.store.delete_loop(spec.swarm, type_name)
        for type_name, ts in sorted(spec.types.items()):
            L = loops.get(type_name)
            if ts.loop is None:
                if L is not None:
                    if L["state"] in ("running", "final"):
                        self._event(spec.swarm, "loop_stopped", {"type": type_name, "reason": "loop_removed"})
                        self._stop_workers(spec.swarm, type_name, L, "loop_removed", now)
                    # its undelivered loop and (early) final prompts go before its state does
                    self._drop(spec.swarm, type_name, kinds=("loop", "final"))
                    self.store.delete_loop(spec.swarm, type_name)
                continue
            if L is None:
                L = self._start(spec, type_name, ts, now)
            elif not L.get("hv"):  # stored under the old full-dump hash: re-hash, not a change
                L["hash"], L["hv"] = _spec_hash(ts.loop), 1
                self.store.put_loop(spec.swarm, type_name, L)
            if (L.get("hash") != _spec_hash(ts.loop)
                    or L.get("mode") != self._mode(spec, type_name, ts.loop)):
                self._updated(spec, type_name, ts, L, now)
            if L["state"] == "final" and ts.loop.final is None:  # final removed by a re-apply
                self._finish(spec.swarm, type_name, L, now, "final removed from the spec")
            until, start = ts.loop.while_.until, _clock_start(ts.loop, L)
            if (L["state"] == "done" and L.get("reason") == "until" and phase is None and until
                    and start is not None and now < until_deadline(until, start)
                    and (loopers := self._loopers(spec.swarm, type_name, ts)) is not None):
                self._reopen(spec.swarm, type_name, L, loopers)  # a re-apply moved `until` past now
            if L["state"] == "running":
                self._run(spec, type_name, ts, L, now, budget=phase)
            if L["state"] == "final":
                self._final(spec, type_name, ts, L, now)

    # ------------------------------------------------------------------ budget
    def _budget(self, spec: SwarmSpec, loops: dict[str, dict], now: float) -> str | None:
        flags = self.store.swarm_flags(spec.swarm)
        phase = flags.get("budget_stop")
        budget = spec.limits.budget_usd
        reserve = sum(ts.loop.final.reserve_usd for ts in spec.types.values()
                      if ts.loop is not None and ts.loop.final is not None)
        cost = self.store.swarm_cost(spec.swarm)
        if phase and (budget is None or budget != flags.get("budget_usd")):
            limit = None if budget is None else budget - reserve if phase == "final_reserve" else budget
            if limit is None or cost < limit:  # re-applied with more room: lift the stop
                self._put_budget(spec.swarm, {})
                self._event(spec.swarm, "budget_cleared", {"cost_usd": round(cost, 6),
                                                           "budget_usd": budget})
                phase = None
        if budget is None:
            return phase
        if phase == "hard":
            self._keep_stopped(spec, now)
            return phase
        if cost >= budget and phase != "hard":
            self._event(spec.swarm, "budget_stop", {"phase": "hard", "cost_usd": round(cost, 6),
                                                    "budget_usd": budget})
            self._put_budget(spec.swarm, {"budget_stop": "hard", "budget_usd": budget,
                                                    "at": now})
            for type_name, L in loops.items():
                ts = spec.types.get(type_name)
                if ts is not None and L["state"] == "running":
                    self._stop(spec.swarm, type_name, ts, L, "budget", final=False, now=now)
                elif L["state"] == "final":
                    self._finish(spec.swarm, type_name, L, now, "budget exhausted")
            dropped = self._drop(spec.swarm)
            stopped = 0
            for a in self.store.list_agents(spec.swarm):
                if a["worker"] and not a["removing"]:
                    self.store.enqueue_command(a["worker"], StopCommand(agent=a["name"]).model_dump_json())
                    self._stops[a["name"]] = now
                    stopped += 1
            log.warning("%s: budget $%.2f reached ($%.4f): stopped %d agents, dropped %d prompts",
                        spec.swarm, budget, cost, stopped, dropped)
            return "hard"
        if phase is None and cost >= budget - reserve:
            self._event(spec.swarm, "budget_stop", {
                "phase": "final_reserve", "cost_usd": round(cost, 6), "budget_usd": budget,
                "threshold_usd": round(budget - reserve, 6)})
            self._put_budget(spec.swarm, {"budget_stop": "final_reserve",
                                                    "budget_usd": budget, "at": now})
            dropped = self._drop(spec.swarm)
            for type_name, L in loops.items():
                ts = spec.types.get(type_name)
                if ts is not None and L["state"] == "running":
                    self._stop(spec.swarm, type_name, ts, L, "budget", final=True, now=now)
            log.warning("%s: budget $%.2f minus final reserve $%.2f reached ($%.4f): loops "
                        "stopped, %d prompts dropped", spec.swarm, budget, reserve, cost, dropped)
            return "final_reserve"
        return phase

    def _drop(self, swarm: str, type_name: str | None = None,
              kinds: tuple[str, ...] = LOOP_KINDS) -> int:
        """Drop undelivered prompts: every prompt of the swarm, or one type's loop prompts of
        `kinds`. A dropped loop prompt was never a round (docs/loop.md: a round is one prompt
        to one agent), so its agent's counters go back to before it was queued. Prompts a
        worker already fetched are not pending any more, so they are never dropped twice or
        sent again."""
        out: list[tuple[str, str]] = []
        keep = None if type_name is None else (lambda b: not _is_loop_body(b, kinds))
        n = self.store.drop_prompts(swarm, keep=keep, type_name=type_name, dropped=out)
        for agent, body in out:
            try:
                prompt = json.loads(body)
            except ValueError:
                continue
            meta = prompt.get("loop") or {}
            if meta and (prompt_id := prompt.get("prompt_id")):
                self._event(swarm, "prompt_deferred", {"prompt_id": prompt_id, "reason": "dropped"}, agent=agent)
            st = self.store.get_loop_agent(agent)
            if st is None or not meta:
                continue
            kind, rnd = meta.get("kind"), meta.get("round")
            if kind == "loop" and _is_wake(meta):
                _unwake(st)
            if kind == "loop" and meta.get("counted") is False:
                st["turn_done"] = True  # a wake outside the round count: the cadence stays
            elif kind == "loop" and isinstance(rnd, int):
                st["rounds"] = min(st["rounds"], max(0, rnd - 1))
                st["last_sent"], st["turn_done"] = None, True
                if st["phase"] == "done" and st["done_reason"] == "max_rounds":
                    st["phase"], st["done_reason"] = "looping", None
            elif kind == "final" and st["final"] == "sent":
                st["final"], st["final_sent"] = None, None
            else:
                continue
            a = self.store.get_agent(agent)
            if a is not None:
                self.store.put_loop_agent(agent, a["swarm"], a["type"], st)
        return n

    def _keep_stopped(self, spec: SwarmSpec, now: float) -> None:
        """Hard-stopped: any agent seen working again (a relaunched worker, a stop that never
        arrived) gets `stop` again, at most every RESTOP_EVERY s."""
        workers = {w["id"]: w for w in self.store.list_workers(spec.swarm)}
        for a in self.store.list_agents(spec.swarm):
            if not a["worker"] or a["removing"]:
                continue
            if self.turn_state(a, workers.get(a["worker"]), now) != AgentState.working:
                continue
            if now - self._stops.get(a["name"], -RESTOP_EVERY) < RESTOP_EVERY:
                continue
            self.store.enqueue_command(a["worker"], StopCommand(agent=a["name"]).model_dump_json())
            self._stops[a["name"]] = now
            if self.store.swarm_flags(spec.swarm).get("budget_stop") == "hard":
                self._event(spec.swarm, "budget_stop", {"phase": "hard", "restop": a["name"],
                                                       "budget_usd": spec.limits.budget_usd})

    # ------------------------------------------------------------------ lifecycle
    def _mode(self, spec: SwarmSpec, type_name: str, lp: LoopSpec) -> str:
        """Who sends the loop prompt: the worker for `turn_end` on an uncapped provider."""
        return "worker" if lp.every == "turn_end" and not self.capped(spec, type_name) else "controller"

    def _new_loop(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, now: float) -> dict:
        lp = ts.loop
        assert lp is not None
        return {"state": "running", "mode": self._mode(spec, type_name, lp), "every": lp.every,
                "started_at": now, "stopped_at": None, "reason": None, "hash": _spec_hash(lp), "hv": 1,
                "final_at": None, "run": uuid.uuid4().hex[:12], "first_turn_at": None}

    def _start(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, now: float,
               restart: bool = False) -> dict:
        L = self._new_loop(spec, type_name, ts, now)
        self.store.put_loop(spec.swarm, type_name, L)
        if restart:  # a new run of the loop: rounds from 0
            for name, st in self.store.loop_agents(spec.swarm, type_name).items():
                fresh = _new_agent()
                if st["phase"] != "new":
                    fresh["phase"] = "looping"
                self.store.put_loop_agent(name, spec.swarm, type_name, fresh)
                self._wakes.pop(name, None)
        self._event(spec.swarm, "loop_started", {"type": type_name, "mode": L["mode"],
                                                 "every": L["every"], "restart": restart})
        return L

    def _updated(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict, now: float) -> None:
        """A re-applied loop or provider: controller-side settings apply from this tick. When
        the owner of the cadence changes (`every`, or `max_working` on the provider), the old
        owner stops first: worker loops get `loop_stop` and the controller waits for their
        `loop_stopped` before it prompts; queued controller prompts are dropped before the
        workers take over. Worker loops that stay worker loops get a fresh `loop_start`."""
        assert ts.loop is not None
        old, new = L.get("mode"), self._mode(spec, type_name, ts.loop)
        L["hash"], L["hv"], L["mode"], L["every"] = _spec_hash(ts.loop), 1, new, ts.loop.every
        self.store.put_loop(spec.swarm, type_name, L)
        if ts.loop.final is None and L["state"] == "running":  # `final` removed: none to come
            self._drop(spec.swarm, type_name, kinds=("final",))
        self._event(spec.swarm, "loop_updated", {"type": type_name, "mode": new,
                                                 "every": ts.loop.every, "previous_mode": old})
        if L["state"] != "running":
            return
        if old == "worker" and new == "controller":
            for a in self.store.list_agents(spec.swarm, type_name):
                st = self.store.get_loop_agent(a["name"])
                if st is None:
                    continue
                if st["wstarted"] and not st["acked"] and a["worker"]:
                    self.store.enqueue_command(a["worker"], LoopStopCommand(
                        agent=a["name"], reason="mode_change").model_dump_json())
                    st["stop_sent"] = now
                st["wstarted"], st["turn_done"], st["last_sent"] = None, True, now
                self.store.put_loop_agent(a["name"], spec.swarm, type_name, st)
        elif old == "controller" and new == "worker":
            self._drop(spec.swarm, type_name)
        elif new == "worker":
            for a in self.store.list_agents(spec.swarm, type_name):
                st = self.store.get_loop_agent(a["name"])
                if st and st["phase"] == "looping" and st["wstarted"]:
                    self._loop_start(spec, type_name, ts, L, a, st, now)
                    self.store.put_loop_agent(a["name"], spec.swarm, type_name, st)

    def _loopers(self, swarm: str, type_name: str, ts: TypeSpec) -> set[str] | None:
        """The agents that would loop again after a reopen: the type below its `budget_usd`, and
        the agent not done (a worker loop's own `deadline` end aside) and below `max_rounds`,
        `agent_usd` and `agent_output_tokens`. None when the type has agents but none can: a
        reopen would only send a second final round."""
        assert ts.loop is not None
        w, cap = ts.loop.while_, agent_cap(ts)
        agents = self.store.list_agents(swarm, type_name)
        if w.budget_usd is not None and sum(a["cost"] for a in agents) >= w.budget_usd:
            return None
        states = self.store.loop_agents(swarm, type_name)

        def can(a: Row) -> bool:
            st = states.get(a["name"]) or _new_agent()
            return ((st["phase"] != "done" or st["done_reason"] == "deadline")
                    and (w.max_rounds is None or st["rounds"] < w.max_rounds)
                    and (cap is None or a["cost"] < cap)
                    and (w.agent_output_tokens is None
                         or _agent_output_tokens(a, st) < w.agent_output_tokens))
        loopers = {a["name"] for a in agents if not a["removing"] and can(a)}
        return loopers if loopers or not agents else None

    def _reopen(self, swarm: str, type_name: str, L: dict, loopers: set[str]) -> None:
        """A re-applied `while.until` moved past now: the loop that ended on it runs on, same run
        (started_at and rounds kept), and gets a new final round at the new deadline. Worker
        loops get `loop_start` from `_run` once idle. Only `loopers` get the new final round."""
        L["state"], L["stopped_at"], L["reason"], L["final_at"] = "running", None, None, None
        L["quiet_since"] = None  # `while.quiet` gets a fresh window
        self.store.put_loop(swarm, type_name, L)
        for name, st in self.store.loop_agents(swarm, type_name).items():
            if name not in loopers:  # out on a cap: it had its final round
                continue
            if st["phase"] == "done" and st["done_reason"] == "deadline":  # the worker-side end
                st["phase"], st["done_reason"] = "looping", None
            st["final"], st["final_sent"], st["final_prompt_ids"] = None, None, []
            st.pop("final_prompt_id", None)
            st.pop("final_early", None)
            self.store.put_loop_agent(name, swarm, type_name, st)
        self._event(swarm, "loop_started", {"type": type_name, "mode": L["mode"], "every": L["every"],
                                            "restart": False, "reopened": True})

    def _stop(self, swarm: str, type_name: str, ts: TypeSpec, L: dict, reason: str, *,
              final: bool, now: float) -> None:
        L["stopped_at"], L["reason"] = now, reason
        # no final round to come: undelivered early final prompts go too
        to_final = final and ts.loop is not None and ts.loop.final is not None
        dropped = self._drop(swarm, type_name, kinds=LOOP_KINDS if to_final else ("loop", "final"))
        rounds = [st["rounds"] for st in self.store.loop_agents(swarm, type_name).values()]
        self._event(swarm, "loop_stopped", {"type": type_name, "reason": reason,
                                            "rounds_total": sum(rounds), "dropped": dropped})
        self._stop_workers(swarm, type_name, L, reason, now)
        if to_final:
            L["state"], L["final_at"] = "final", now
            L["final_agents"] = sorted(a["name"] for a in self.store.list_agents(swarm, type_name)
                                       if not a["removing"])
        else:
            L["state"] = "done"
        self.store.put_loop(swarm, type_name, L)

    def _stop_workers(self, swarm: str, type_name: str, L: dict, reason: str, now: float) -> None:
        if L.get("mode") != "worker":
            return
        for a in self.store.list_agents(swarm, type_name):
            st = self.store.get_loop_agent(a["name"])
            if st and st["wstarted"] and not st["acked"] and a["worker"]:
                self.store.enqueue_command(
                    a["worker"], LoopStopCommand(agent=a["name"], reason=reason).model_dump_json())
                st["stop_sent"] = now
                self.store.put_loop_agent(a["name"], swarm, type_name, st)

    def _finish(self, swarm: str, type_name: str, L: dict, now: float, note: str = "") -> None:
        """The final round is over (or cut short): its undelivered final prompts are dropped."""
        dropped = self._drop(swarm, type_name, kinds=("final",))
        agents = self.store.loop_agents(swarm, type_name).values()
        L["state"] = "done"
        self.store.put_loop(swarm, type_name, L)
        self._event(swarm, "final_done", {
            "type": type_name, "sent": sum(1 for s in agents if s["final"]),
            "done": sum(1 for s in agents if s["final"] == "done"),
            "skipped": sum(1 for s in agents if s["final"] == "skipped"), "dropped": dropped,
            "note": note})

    def _agent_done(self, a: Row, st: dict, L: dict, reason: str, now: float) -> None:
        st["phase"], st["done_reason"] = "done", reason
        # out of the loop: a queued wake, the notices and an unused notice line are never sent
        self._wakes.pop(a["name"], None)
        st["notices"], st["notice_armed"] = [], None
        if L.get("mode") == "worker" and st["wstarted"] and not st["acked"] and a["worker"]:
            self.store.enqueue_command(
                a["worker"], LoopStopCommand(agent=a["name"], reason=reason).model_dump_json())
            st["stop_sent"] = now

    # ------------------------------------------------------------------ running
    def _meta(self, ts: TypeSpec, type_name: str, L: dict, kind: str, *, round: int | None,
              why: str, now: float, counted: bool = True, wake: bool = False) -> LoopMeta:
        assert ts.loop is not None
        until = ts.loop.while_.until
        start = _clock_start(ts.loop, L)  # None before the first turn: the worker renders
        return LoopMeta(                   # {elapsed} as 0 until a loop_start carries it
            kind=kind, type=type_name, round=round,
            final_id=f"{L.get('run')}:{L.get('final_at')}" if kind == "final" else None,
            final_agents=L.get("final_agents") if kind == "final" else None,
            started_at=None if start is None else _ts(start),
            wall_s=max(0.0, until_deadline(until, start if start is not None else now)
                       - (start if start is not None else now)) if until else None,
            cap_usd=agent_cap(ts), why=why, counted=counted, wake=wake)

    def _loop_start(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict, a: Row,
                    st: dict, now: float, refresh: bool = False) -> None:
        lp = ts.loop
        assert lp is not None and lp.prompt is not None
        until = lp.while_.until
        start = _clock_start(lp, L)
        arm = st.get("notice_armed")
        line = arm["line"] if arm and not arm.get("used") and lp.notices else None
        if line:
            arm["fetched"] = None  # a new command to wait for
        cmd = LoopStartCommand(
            agent=a["name"], text=with_notices(lp.prompt, line),
            meta=self._meta(ts, type_name, L, "loop", round=st["rounds"], why="turn_end", now=now).model_copy(
                update={"message_ids": (arm.get("message_ids") or None) if line else None}),
            max_rounds=lp.while_.max_rounds, run=L.get("run"),
            start_text=None if lp.start_prompt is None else with_notices(lp.start_prompt, line),
            # until_from: first_turn before the first turn: no deadline yet; the controller's
            # `until` stop (loop_stop) ends the worker's loop
            deadline=_ts(until_deadline(until, start)) if until and start is not None else None,
            refresh=refresh)
        self.store.enqueue_command(a["worker"], cmd.model_dump_json())
        st["wstarted"], st["acked"], st["last_activity"] = now, False, now
        st["stop_sent"] = None  # an earlier stop (a pause hold) is answered by this start

    def _type_reason(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict, now: float,
                     budget: str | None) -> str | None:
        w = ts.loop.while_ if ts.loop else None
        if budget is not None:
            return "budget"
        if w is None:
            return None
        start = _clock_start(ts.loop, L) if ts.loop else None
        if w.until and start is not None and now >= until_deadline(w.until, start):
            return "until"
        if w.budget_usd is not None:
            cost = sum(a["cost"] for a in self.store.list_agents(spec.swarm, type_name))
            if cost >= w.budget_usd:
                return "budget_usd"
        if w.quiet is not None and self._quiet(spec, type_name, L, now, w.quiet_s or 0.0):
            return "quiet"
        return None

    def _quiet(self, spec: SwarmSpec, type_name: str, L: dict, now: float, quiet: float) -> bool:
        """`while.quiet`: True once every agent of the type has been seen quiet (`_settled`)
        on every tick for `quiet` s in a row (`L["quiet_since"]`, the first such tick), and
        none had activity in that window: a loop prompt sent or taken, a turn's end, a
        `loop_start`, the idle time of its last heartbeat. Time spent queued, unknown or
        working never counts: the window starts when the controller first sees all of them
        settled, so a late idle heartbeat or event batch cannot backdate it."""
        settled, last = self._settled(spec, type_name, L)
        if not settled:
            if L.get("quiet_since") is not None:
                L["quiet_since"] = None
                self.store.put_loop(spec.swarm, type_name, L)
            return False
        if L.get("quiet_since") is None:
            L["quiet_since"] = now
            self.store.put_loop(spec.swarm, type_name, L)
        return now - max(L["quiet_since"], last) >= quiet

    def _settled(self, spec: SwarmSpec, type_name: str, L: dict) -> tuple[bool, float]:
        """Every agent of the type idle with nothing on its way: no undelivered prompt, no
        `loop_start` in its worker's queue, no worker-side loop running or stopping (its
        `loop_stop` not confirmed, for at most ACK_TIMEOUT s), no queued wake and no board notice
        not yet named in a round (`loop.notices`; neither counts for an agent out of the loop,
        which never gets them), no hold. An agent working, not placed yet, unknown or dead is not
        settled. Also returns the latest activity time among them."""
        now = self.clock().timestamp()
        agents = [a for a in self.store.list_agents(spec.swarm, type_name) if not a["removing"]]
        if not agents:
            return False, 0.0
        states = self.store.loop_agents(spec.swarm, type_name)
        workers = {w["id"]: w for w in self.store.list_workers(spec.swarm, type_name)}
        ts = spec.types.get(type_name)
        resume_text = ts.resume_prompt if ts is not None else None
        pending = self.store.pending_counts(spec.swarm)
        flags = self.store.swarm_flags(spec.swarm)
        starts = self._queued_starts({a["worker"] for a in agents if a["worker"]})
        last = L["started_at"]
        for a in agents:
            name, st = a["name"], states.get(a["name"])
            if st is None or not a["worker"] or pending.get(name) or name in starts:
                return False, 0.0
            arm = st.get("notice_armed")
            looping = st["phase"] != "done"  # a done agent's wakes and notices are never sent
            state = self.turn_state(a, workers.get(a["worker"]), now)
            # A stuck agent whose timed-out turn was killed and has no resume_prompt to come is
            # settled (mirrors localrun.Tracker.idle), so a timed-out solo turn still reaches quiet.
            stuck_settled = state == AgentState.stuck and not can_resume(resume_text, a["nudges"], st)
            if ((looping and (name in self._wakes or st.get("notices")
                              or (arm and not arm.get("used"))))
                    or (st["wstarted"] and not st["acked"])
                    # a worker loop's stop not confirmed yet (a mode change, a done agent)
                    or (st["stop_sent"] and not st["acked"] and now - st["stop_sent"] < ACK_TIMEOUT)
                    or self.store.held(a, flags)
                    or (state != AgentState.idle and not stuck_settled)):
                return False, 0.0
            last = max(last, st["last_activity"] or 0.0, a["idle_since"] or 0.0)
        return True, last

    def _queued_starts(self, worker_ids: set[str]) -> set[str]:
        """Agents with a `loop_start` still in their worker's command queue."""
        out: set[str] = set()
        for wid in worker_ids:
            for c in self.store.commands_for(wid):
                try:
                    body = json.loads(c["body"])
                except ValueError:
                    continue
                if body.get("kind") == "loop_start":
                    out.add(body.get("agent"))
        return out

    def _run(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict, now: float,
             budget: str | None) -> None:
        lp = ts.loop
        assert lp is not None
        if reason := self._type_reason(spec, type_name, ts, L, now, budget):
            self._stop(spec.swarm, type_name, ts, L, reason, final=budget != "hard", now=now)
            return
        agents = [a for a in self.store.list_agents(spec.swarm, type_name) if not a["removing"]]
        states = self.store.loop_agents(spec.swarm, type_name)
        for name in set(states) - {a["name"] for a in agents}:
            self.store.delete_loop_agent(name)
            self._wakes.pop(name, None)
        workers = {w["id"]: w for w in self.store.list_workers(spec.swarm, type_name)}
        max_rounds = lp.while_.max_rounds
        every = lp.every_s
        flags = self.store.swarm_flags(spec.swarm)
        due: dict[str, PromptCommand] = {}
        wakes: dict[str, int] = {}  # agent -> wake events folded into its due prompt
        changed: set[str] = set()
        for a in sorted(agents, key=lambda r: r["name"]):
            name = a["name"]
            st = states.get(name)
            if st is None:
                st = states[name] = _new_agent()
                changed.add(name)
            if st["phase"] == "done":
                self._wakes.pop(name, None)  # out of the loop: never sent
                continue
            if self.store.held(a, flags):  # paused: no prompt, no round; wakes stay queued
                if (L["mode"] == "worker" and st["wstarted"] and not st["acked"] and a["worker"]
                        and (st["stop_sent"] or 0) < st["wstarted"]):
                    self.store.enqueue_command(a["worker"], LoopStopCommand(
                        agent=name, reason="held").model_dump_json())
                    st["stop_sent"] = now
                    changed.add(name)
                continue
            if budget_done := _agent_budget_reason(a, ts, st):
                self._agent_done(a, st, L, budget_done, now)
                changed.add(name)
                continue
            if st["phase"] == "new":
                st["phase"] = "looping"
                changed.add(name)
            if st["phase"] != "looping":
                continue
            woken = self._woken(name, st, lp, now)
            if L["mode"] == "worker":
                if not a["worker"]:
                    continue
                w = workers.get(a["worker"])
                if not st["wstarted"]:
                    if self.turn_state(a, w, now) == AgentState.idle:
                        self._loop_start(spec, type_name, ts, L, a, st, now)
                        changed.add(name)
                    continue
                idle = self.turn_state(a, w, now) == AgentState.idle
                if idle and now - (st["last_activity"] or now) >= STALL_AFTER:
                    self._loop_start(spec, type_name, ts, L, a, st, now)  # lost, or a new worker
                    changed.add(name)
                elif woken and idle:
                    due[name] = self._prompt(a, _round_text(lp, st), self._meta(
                        ts, type_name, L, "loop", round=None, why=woken[0], now=now,
                        counted=lp.wake.counts_as_round, wake=True))
                    wakes[name] = woken[1]
                else:
                    arm = st.get("notice_armed")
                    if (arm and not arm.get("used") and arm.get("fetched") is None
                            and self._fetched(a, arm, now)):
                        changed.add(name)  # seen leaving the queue: when, for `used`
                    if self._arm_notices(lp, st, waiting=bool(st["stop_sent"] and not st["acked"]),
                                         now=now):
                        self._loop_start(spec, type_name, ts, L, a, st, now)
                        changed.add(name)
                continue
            if st["stop_sent"] and not st["acked"] and now - st["stop_sent"] < ACK_TIMEOUT:
                continue  # its worker-side loop (before a mode change) has not confirmed the stop
            if max_rounds is not None and st["rounds"] >= max_rounds:
                if st["turn_done"]:  # its last round's turn ended (a pending one is never dropped)
                    self._agent_done(a, st, L, "max_rounds", now)
                    changed.add(name)
                continue
            why = None
            if woken:
                why, wakes[name] = woken
            elif st["rounds"] == 0:
                why = "start"
            elif every is None and st["turn_done"]:
                why = "turn_end"
            elif every is None and now - (st["last_activity"] or 0.0) >= STALL_AFTER:
                why = "turn_end"  # its prompt never started a turn (deferred, or lost): again
            elif every is not None and now - (st["last_sent"] or 0.0) >= every:
                why = f"every {lp.every}"
            if why:
                counted = name not in wakes or lp.wake.counts_as_round
                due[name] = self._prompt(a, _round_text(lp, st), self._meta(
                    ts, type_name, L, "loop", round=st["rounds"] + int(counted), why=why,
                    now=now, counted=counted, wake=name in wakes))
        noticed: dict[str, int] = {}  # agent -> pending notices its due loop prompt names
        for name, cmd in due.items():
            pending = states[name].get("notices") if lp.notices else None
            ids = self._wakes[name][4].copy() if name in wakes else set()
            if pending and cmd.loop is not None and cmd.loop.kind == "loop":
                cmd = cmd.model_copy(update={"text": with_notices(cmd.text, notice_line(pending))})
                ids.update(n["msg_id"] for n in pending if type(n["msg_id"]) is int)
                noticed[name] = len(pending)
            elif states[name].get("notices") and not lp.notices:
                states[name]["notices"] = []  # switched off: nothing kept for later
                changed.add(name)
            if ids and cmd.loop is not None:
                cmd = cmd.model_copy(update={"loop": cmd.loop.model_copy(update={"message_ids": sorted(ids)})})
            due[name] = cmd
        sent = set(self.send(spec.swarm, type_name, [a for a in agents if a["name"] in due],
                             lambda a: due[a["name"]])) if due else set()
        for name in sent:
            st, meta = states[name], due[name].loop
            assert meta is not None
            if name in noticed:  # named once; what came in meanwhile waits for the next round
                st["notices"] = st["notices"][noticed[name]:]
            st["rounds"] = meta.round if meta.round is not None else st["rounds"]
            st["last_sent"], st["turn_done"] = now, False
            st["last_activity"] = now
            self._wakes.pop(name, None)
            changed.add(name)
            if name in wakes:
                st["wakes"] = st.get("wakes", 0) + 1
                st["wake_last"] = now
                st["wake_times"] = [*st.get("wake_times", []), now][-(lp.wake.max or 1):]
                self._event(spec.swarm, "loop_wake", {
                    "type": type_name, "agent": name, "reason": meta.why.removeprefix("wake: "),
                    "events": wakes[name], "coalesced": wakes[name] - 1, "round": meta.round,
                    "counted": meta.counted, "wakes": st["wakes"], "prompt_id": due[name].prompt_id,
                    **({"message_ids": meta.message_ids} if meta.message_ids else {})}, agent=name)
        live = [states[a["name"]] for a in agents]
        all_done = bool(live) and all(st["phase"] == "done" for st in live)
        if lp.final is not None and not all_done:
            # out on `agent_output_tokens` while teammates loop on: its final round now, not at
            # the run's end (once every agent is out, the run's final round reaches the rest)
            self._expire_early(spec.swarm, type_name, ts, agents, states, workers, now, changed)
            capped = [a for a in agents if states[a["name"]]["phase"] == "done"
                      and states[a["name"]]["done_reason"] == "agent_output_tokens"
                      and states[a["name"]]["final"] in (None, "sent")]
            if capped:
                self._send_finals(spec, type_name, ts, L, capped, states, workers, now, changed,
                                  early=True)
        for name in changed:
            self.store.put_loop_agent(name, spec.swarm, type_name, states[name])
        if sent:
            self._event(spec.swarm, "loop_tick", {
                "type": type_name, "prompted": len(sent),
                "rounds": {n: due[n].loop.round for n in sorted(sent) if due[n].loop.kind == "loop"}})
        if all_done:
            reasons = {st["done_reason"] for st in live}
            self._stop(spec.swarm, type_name, ts, L, reasons.pop() if len(reasons) == 1
                       else "agents_done", final=True, now=now)

    def _arm_notices(self, lp: LoopSpec, st: dict, *, waiting: bool, now: float) -> bool:
        """Worker-side loop (`loop.notices`): the worker renders each round from the text of its
        last loop_start, so the line rides in a fresh loop_start (same run: the round count
        stays) and, once a round carried it (its `loop_prompt` after the command was fetched),
        another loop_start puts the plain prompt back, or the line of what came in meanwhile.
        True when a loop_start is due now (`notice_armed` updated)."""
        arm = st.get("notice_armed")
        if not st["wstarted"] or st["acked"] or waiting:
            return False
        if not lp.notices:  # switched off: nothing kept for later
            if st.get("notices"):
                st["notices"] = []
            if arm:
                st["notice_armed"] = None
                return not arm.get("used")  # take the line out of the worker's loop text
            return False
        if arm and not arm.get("used"):
            return False  # its round has not come yet
        pending = st.get("notices") or []
        if pending:
            st["notice_armed"] = {"line": notice_line(pending), "at": now, "n": len(pending),
                                  "fetched": None,
                                  "message_ids": sorted({n["msg_id"] for n in pending if type(n["msg_id"]) is int}) or None}
            st["notices"] = []
            return True
        if arm:  # used, nothing new: the plain prompt again
            st["notice_armed"] = None
            return True
        return False

    def _woken(self, name: str, st: dict, lp: LoopSpec, now: float) -> tuple[str, int] | None:
        """The queued wake that is due now, as (why, events): after WAKE_DEBOUNCE s of quiet
        (at most WAKE_MAX_DELAY s after the first), and `wake.min_gap` after the agent's last
        wake prompt; wakes held by the gap are coalesced into this one."""
        w = self._wakes.get(name)
        if w is None:
            return None
        if _wake_capped(lp, st, now):  # e.g. `wake.max` lowered by a re-apply
            self._wakes.pop(name, None)
            return None
        first, last, why, n, _ = w
        if now - last < WAKE_DEBOUNCE and now - first < WAKE_MAX_DELAY:
            return None
        gap = parse_duration(lp.wake.min_gap).total_seconds()
        if st.get("wake_last") is not None and now - st["wake_last"] < gap:
            return None
        return "wake: " + ", ".join(dict.fromkeys(why)), n

    def _prompt(self, a: Row, text: str, meta: LoopMeta) -> PromptCommand:
        return PromptCommand(agent=a["name"], prompt_id=uuid.uuid4().hex, loop=meta, text=text)

    # ------------------------------------------------------------------ final round
    def _final(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict, now: float) -> None:
        lp = ts.loop
        if lp is None or lp.final is None:
            self._finish(spec.swarm, type_name, L, now, "final removed from the spec")
            return
        if L.get("final_at") is None:
            L["final_at"] = now
            self.store.put_loop(spec.swarm, type_name, L)
        agents = [a for a in self.store.list_agents(spec.swarm, type_name) if not a["removing"]]
        states = self.store.loop_agents(spec.swarm, type_name)
        workers = {w["id"]: w for w in self.store.list_workers(spec.swarm, type_name)}
        limit = _final_timeout(ts)
        if L.get("final_at") is not None and now - L["final_at"] >= limit:
            # Bound the final round: stop any agent still stuck in a turn and finish the loop so a
            # wedged agent cannot hold the run open until run_timeout.
            for a in agents:
                name = a["name"]
                st = states.setdefault(name, _new_agent())
                w = workers.get(a["worker"])
                if a["worker"] and self.turn_state(a, w, now) == AgentState.working:
                    self.store.enqueue_command(a["worker"], StopCommand(agent=name).model_dump_json())
                    self._stops[name] = now
                if st["final"] not in ("done", "skipped"):
                    st["final"] = "skipped"
                    self.store.put_loop_agent(name, spec.swarm, type_name, st)
            self._finish(spec.swarm, type_name, L, now, f"final timeout after {int(limit)}s")
            return
        changed: set[str] = set()
        self._expire_early(spec.swarm, type_name, ts, agents, states, workers, now, changed)
        self._send_finals(spec, type_name, ts, L, agents, states, workers, now, changed)
        for name in changed:
            self.store.put_loop_agent(name, spec.swarm, type_name, states[name])
        live = [states[a["name"]] for a in agents]
        if all(st["final"] in ("done", "skipped") for st in live):
            self._finish(spec.swarm, type_name, L, now)

    def _expire_early(self, swarm: str, type_name: str, ts: TypeSpec, agents: list[Row],
                      states: dict[str, dict], workers: dict[str, Row], now: float,
                      changed: set[str]) -> None:
        """`final.timeout` for each early final round, from its first send: an agent still in it
        gets `stop`, its undelivered final prompt is dropped and its final round is `skipped`;
        its teammates go on. A round whose prompt was deferred or dropped (`final` back to None)
        is still running on that clock: it expires before any resend."""
        limit = _final_timeout(ts)
        for a in agents:
            name, st = a["name"], states.get(a["name"])
            if (st is None or not st.get("final_early")
                    or st["final"] not in (None, "sent", "delivered")
                    or now - (st.get("final_early_at") or now) < limit):
                continue
            if a["worker"] and self.turn_state(a, workers.get(a["worker"]), now) == AgentState.working:
                self.store.enqueue_command(a["worker"], StopCommand(agent=name).model_dump_json())
                self._stops[name] = now
            self.store.drop_prompts(swarm, keep=lambda b: not _is_loop_body(b, ("final",)), agent=name)
            st["final"], st["final_prompt_ids"] = "skipped", []
            changed.add(name)
            self._event(swarm, "final_timeout", {"type": type_name, "agent": name,
                                                 "after_s": round(now - st["final_early_at"], 3)},
                        agent=name)

    def _send_finals(self, spec: SwarmSpec, type_name: str, ts: TypeSpec, L: dict,
                     agents: list[Row], states: dict[str, dict], workers: dict[str, Row],
                     now: float, changed: set[str], *, early: bool = False) -> None:
        """Send `final.prompt` to each of `agents` that has not had it (or whose final prompt no
        worker took within STALL_AFTER s) once it can take it: its worker-side loop's stop
        confirmed (or ACK_TIMEOUT s passed) and the agent idle or stuck, so the final prompt
        never joins a loop turn. A dead agent is skipped in the run's final round; `early` (an
        agent out on `agent_output_tokens` while its teammates loop on) waits for it instead.
        An early final round is the agent's own (`final_id` `<run>:cap:<agent>`, the agent its
        only participant): the run's final round never sends that agent another."""
        lp = ts.loop
        assert lp is not None and lp.final is not None
        due: dict[str, PromptCommand] = {}
        for a in agents:
            name = a["name"]
            st = states.setdefault(name, _new_agent())
            never_taken = st["final"] == "sent" and now - (st["final_sent"] or now) >= STALL_AFTER
            if st["final"] is not None and not never_taken:
                continue
            state = self.turn_state(a, workers.get(a["worker"]), now)
            if state == AgentState.dead or not a["worker"]:
                if not early:  # mid-run its worker may come back; the run's final round decides
                    st["final"] = "skipped"
                    changed.add(name)
                continue
            if st["stop_sent"] and not st["acked"] and now - st["stop_sent"] < ACK_TIMEOUT:
                continue  # the worker-side loop has not confirmed its stop yet
            if state not in (AgentState.idle, AgentState.stuck):
                continue
            meta = self._meta(ts, type_name, L, "final", round=st["rounds"],
                              why=f"final: {L.get('reason') or 'stop'}", now=now)
            if early or st.get("final_early"):  # its own round, also when sent again
                meta = meta.model_copy(update={
                    "final_id": f"{L.get('run')}:cap:{name}", "final_agents": [name],
                    "why": "final: agent_output_tokens"})
            due[name] = self._prompt(a, lp.final.prompt or "", meta)
        sent = self.send(spec.swarm, type_name, [a for a in agents if a["name"] in due],
                         lambda a: due[a["name"]]) if due else []
        for name in sent:
            st = states[name]
            again = st["final"] == "sent"
            st["final"], st["final_sent"] = "sent", now
            if early and not st.get("final_early"):
                st["final_early"], st["final_early_at"] = True, now
            pids = list(st.get("final_prompt_ids") or ())
            if due[name].prompt_id not in pids:
                pids.append(due[name].prompt_id)
            st["final_prompt_ids"] = pids
            changed.add(name)
            if again:
                continue
            meta = due[name].loop
            assert meta is not None
            self._event(spec.swarm, "final_round", {
                "type": type_name, "agent": name,
                "reason": meta.why.removeprefix("final: ") if st.get("final_early") else L.get("reason"),
                "agents": meta.final_agents, "prompt_id": due[name].prompt_id,
                "final_id": meta.final_id,
            }, agent=name)


def loop_status(store: Store, swarm: str, type_name: str, *, detail: bool = False) -> LoopStatus | None:
    L = store.get_loops(swarm).get(type_name)
    if L is None:
        return None
    agents = store.loop_agents(swarm, type_name)
    rounds = [st["rounds"] for st in agents.values()]
    per = None
    if detail:
        per = {name: {**{k: st[k] for k in ("phase", "rounds", "done_reason", "final", "errors")},
                      "wakes": st.get("wakes", 0)}
               for name, st in sorted(agents.items())}
    return LoopStatus(
        type=type_name, state=L["state"], mode=L["mode"], every=L["every"],
        started_at=_ts(L["started_at"]) if L.get("started_at") else None,
        first_turn_at=_ts(L["first_turn_at"]) if L.get("first_turn_at") else None,
        stopped_at=_ts(L["stopped_at"]) if L.get("stopped_at") else None,
        reason=L.get("reason"), agents=len(agents),
        agents_done=sum(1 for st in agents.values() if st["phase"] == "done"),
        rounds_min=min(rounds, default=0), rounds_max=max(rounds, default=0),
        rounds_total=sum(rounds), wakes_total=sum(st.get("wakes", 0) for st in agents.values()),
        final_sent=sum(1 for st in agents.values() if st["final"] in ("sent", "delivered", "done")),
        final_done=sum(1 for st in agents.values() if st["final"] == "done"),
        per_agent=per)
