"""Controller side of `loop:` (docs/loop.md), driven tick by tick on a fake clock:
loop / final ordering, `every` as a duration and as turn_end (worker- and controller-side),
`while` conditions, the wake queue's debounce, the loop stop/start route and the
`limits.budget_usd` thresholds. The worker is simulated by posting its heartbeats and events."""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import datetime, timedelta

import httpx
import pytest

from legion.controller.api import create_app
from legion.controller.localrun import release_when_over
from legion.models import AgentHeartbeat, SwarmSpec, TokenUsage

from .conftest import HB, PRICED, TOKEN, make_spec, wire
from .test_api import W0, hb_body

A0, A1 = "researcher-0000", "researcher-0001"


class Sim:
    """The app on a fake clock plus a pretend worker W0 hosting both agents."""

    def __init__(self, store, clock, tick, client) -> None:
        self.store, self.clock, self.reconcile, self.c = store, clock, tick, client
        self.loops = None
        self.cost = {A0: 0, A1: 0}  # output tokens, for heartbeats

    async def apply(self, loop: dict | None = None, limits: dict | None = None, **type_kw):
        types = {"researcher": {"replicas": 2, "agents_per_worker": 2,
                                **({"loop": loop} if loop else {}), **type_kw}}
        spec = make_spec(**types)
        if limits:
            spec.limits = spec.limits.model_validate(limits)
        r = await self.c.put("/swarms/demo", json=spec.model_dump(mode="json"))
        assert r.status_code == 200, r.text
        self.reconcile()
        await self.commands()  # drop the assigns
        return r

    async def heartbeat(self, working: tuple[str, ...] = (), stuck: tuple[str, ...] = (),
                        idle_since=None) -> None:
        agents = [AgentHeartbeat(name=n, state="working" if n in working else
                                 "stuck" if n in stuck else "idle",
                                 turn_id="t-1" if n in working else None,
                                 idle_since=None if n in working else idle_since,
                                 tokens={PRICED: TokenUsage(output=self.cost[n])})
                  for n in (A0, A1)]
        r = await self.c.post(f"/workers/{W0}/heartbeat", json=hb_body(self.clock, W0, agents))
        assert r.status_code == 200, r.text

    async def commands(self) -> list[dict]:
        r = await self.c.get(f"/workers/{W0}/commands", params={"wait": 0})
        return r.json()["commands"]

    async def events(self, agent: str, *kinds: tuple[str, dict]) -> None:
        """Post worker custom events (pi `custom` entries) for `agent`."""
        evs = [{"type": k, "ts": self.clock().isoformat(), "agent": agent,
                "data": {"type": "custom", "customType": k, "data": d}} for k, d in kinds]
        r = await self.c.post(f"/workers/{W0}/events", json={"worker": W0, "events": evs})
        assert r.status_code == 200, r.text

    async def turn(self, agent: str, prompt: dict | None = None, status: str = "completed",
                   tool_calls: int = 1, **ended) -> None:
        """The worker delivered `prompt` (its loop meta) and ran one turn."""
        kinds = []
        if prompt is not None and prompt.get("loop"):
            m = prompt["loop"]
            kinds.append(("loop_prompt", {"kind": m["kind"], "round": m["round"], "why": m["why"]}))
        kinds += [("turn_started", {}), ("turn_ended", {"status": status, "tool_calls": tool_calls, **ended})]
        await self.events(agent, *kinds)

    def tick(self, seconds: float = 0) -> None:
        if seconds:
            self.clock.advance(seconds)
        self.loops.tick()
        assert all(n <= 1 for n in self.store.pending_counts("demo").values())  # never stacked

    def swarm_events(self) -> list[tuple[str, dict]]:
        return [(e["type"], e["data"]) for e in self.store.read_events("_swarm.demo", 0)
                if e["type"] not in ("launch", "spec_applied")]  # control-plane events


@pytest.fixture
async def sim(store, clock, tick, priced):
    app = create_app(store, TOKEN, clock=clock, loop_interval=0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t",
                                 headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        s = Sim(store, clock, tick, c)
        s.loops = app.state.loops
        yield s


def board(kind: str, data: dict) -> tuple[str, dict]:
    """A message_board `resource` event, as the worker posts it."""
    return ("resource", {"resource": "message_board", "kind": kind, "data": data})


def at(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def prompts(cmds: list[dict]) -> dict[str, dict]:
    out = {}
    for c in cmds:
        if c["kind"] == "prompt":
            assert c["agent"] not in out, "two prompts for one agent in one batch"
            out[c["agent"]] = c
    return out


async def test_a_self_driven_swarm_releases_itself_once_over_on_any_compute(sim, jobs):
    # the controller's `--until idle` (hf-jobs, Slurm): released as by `stop --release`
    await sim.apply({"prompt": "p", "every": "10s", "while": {"max_rounds": 1},
                     "final": {"prompt": "fin"}})
    trackers, streak = {}, Counter()

    def check() -> dict | None:
        release_when_over(sim.store, sim.loops, jobs, trackers, streak, sim.clock().timestamp())
        return sim.store.swarm_flags("demo").get("released")

    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.tick(10)
    fin = prompts(await sim.commands())
    assert not check() and not check()  # the final round is still to come
    for a in (A0, A1):
        await sim.turn(a, fin[a])
    await sim.heartbeat()
    sim.tick()
    assert not check()  # idle once
    assert check()["reason"] == "idle" and check()["by"] == "controller"  # twice: released
    spec = sim.store.get_swarm("demo")["spec"]
    sim.store.put_swarm(make_spec("aaa"), sim.clock().timestamp())  # another swarm, listed first
    sim.clock.advance(spec.stop_grace + 1)  # a worker still there after the grace is cancelled
    check()
    assert jobs.cancels == [jobs.job_for(W0)]
    flags = sim.store.swarm_flags("demo")  # a release by an operator: never cancelled here
    flags["released"]["by"] = "operator"
    sim.store.put_swarm_flags("demo", flags)
    check()
    assert jobs.cancels == [jobs.job_for(W0)]


async def test_duration_loop_rounds_then_final(sim):
    await sim.apply({"prompt": "round {round}", "every": "30s", "while": {"max_rounds": 2},
                     "final": {"prompt": "wrap up"}})
    sim.tick()
    assert await sim.commands() == []  # no heartbeat yet: unknown agents are not prompted
    await sim.heartbeat()
    sim.tick()
    r1 = prompts(await sim.commands())
    assert set(r1) == {A0, A1} and r1[A0]["text"] == "round {round}"  # rendered on the worker
    assert r1[A0]["loop"] | {"started_at": None} == {
        "kind": "loop", "type": "researcher", "round": 1, "started_at": None, "wall_s": None,
        "cap_usd": None, "why": "start", "counted": True, "wake": False}
    sim.tick()
    assert await sim.commands() == []  # handed out: working as far as the controller knows

    await sim.turn(A0, r1[A0])
    await sim.turn(A1, r1[A1])
    sim.tick(10)
    assert await sim.commands() == []  # 30 s not up yet
    sim.tick(21)
    r2 = prompts(await sim.commands())
    assert set(r2) == {A0, A1} and r2[A0]["loop"] | {"started_at": None} == {
        **r1[A0]["loop"], "started_at": None, "round": 2, "why": "every 30s"}
    await sim.turn(A0, r2[A0])
    sim.tick()
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "running" and st["per_agent"][A0] == {
        "phase": "done", "rounds": 2, "done_reason": "max_rounds", "final": None, "errors": 0,
        "wakes": 0}
    sim.tick()
    assert await sim.commands() == []  # A0 waits for A1: the final round is type-wide

    await sim.turn(A1, r2[A1])
    sim.tick()
    fin = prompts(await sim.commands())
    assert set(fin) == {A0, A1} and fin[A0]["text"] == "wrap up"
    assert fin[A0]["loop"]["kind"] == "final" and fin[A0]["loop"]["why"] == "final: max_rounds"
    assert fin[A0]["loop"]["round"] == 2
    recorded = [data for kind, data in sim.swarm_events() if kind == "final_round"]
    assert {d["agent"]: d["prompt_id"] for d in recorded} == {a: p["prompt_id"] for a, p in fin.items()}
    assert all(d["reason"] == "max_rounds" and d["agents"] == [A0, A1] for d in recorded)
    for a in (A0, A1):
        await sim.turn(a, fin[a])
    sim.tick()
    sim.tick(600)
    assert await sim.commands() == []  # then idle
    st = (await sim.c.get("/swarms/demo")).json()["status"]["types"]["researcher"]["loop"]
    assert (st["state"], st["reason"], st["final_sent"], st["final_done"]) == ("done", "max_rounds", 2, 2)
    kinds = [k for k, _ in sim.swarm_events()]
    assert kinds == ["loop_started", *["loop_tick"] * 2, "loop_stopped", "final_round",
                     "final_round", "final_done"]
    assert dict(sim.swarm_events())["loop_stopped"]["reason"] == "max_rounds"
    agent_kinds = [e["type"] for e in sim.store.read_events(A0, 0)]
    assert agent_kinds.index("final_round") > max(
        i for i, k in enumerate(agent_kinds) if k == "loop_prompt" and i < agent_kinds.index("final_round"))


async def test_worker_loop_is_resent_when_it_stalls(sim):
    await sim.apply({"prompt": "go", "while": {"max_rounds": 9}})
    await sim.heartbeat()
    sim.tick()
    assert len(await sim.commands()) == 2
    sim.tick(29)
    assert await sim.commands() == []
    sim.tick(2)  # idle, nothing heard for 30 s: the loop_start was lost (or a new worker)
    assert [c["kind"] for c in await sim.commands()] == ["loop_start", "loop_start"]


async def test_turn_end_under_max_working_runs_on_the_controller(store, clock, tick):
    from .test_inference_controller import CAP

    app = create_app(store, TOKEN, clock=clock, loop_interval=0, enforce_max_working=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t",
                                 headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        sim = Sim(store, clock, tick, c)
        sim.loops = app.state.loops
        spec = SwarmSpec.model_validate({
            "swarm": "demo", "namespace": "ns", "bucket_id": "ns/sh",
            "inference": CAP, "types": {"researcher": {
                "replicas": 2, "agents_per_worker": 2, **HB, "model": "m",
                "loop": {"prompt": "go", "while": {"max_rounds": 2}}}}})
        assert (await c.put("/swarms/demo", json=spec.model_dump(mode="json"))).status_code == 200
        sim.reconcile()
        await sim.commands()
        await sim.heartbeat()
        sim.tick()
        st = (await c.get("/swarms/demo/loop")).json()[0]
        assert st["mode"] == "controller"
        got = prompts(await sim.commands())
        assert list(got) == [A0]  # max_working 1: admission holds A1's round 1
        assert store.pending_counts("demo") == {A1: 1}
        await sim.turn(A0, got[A0])
        sim.tick()  # A0's turn ended: its round 2 is due at once, but A1 is first in line
        got = prompts(await sim.commands())
        assert list(got) == [A1] and got[A1]["loop"]["round"] == 1
        # A1's prompt is deferred on the worker (draining): no turn_ended ever comes for it
        await sim.events(A1, ("prompt_deferred", {"reason": "draining"}))
        sim.tick(29)
        assert list(prompts(await sim.commands())) == [A0]  # A0's round 2
        sim.tick(2)  # queued again after 30 s, behind A0's slot (max_working 1)
        [row] = [r for r in store.prompts_for_worker(W0) if r["agent"] == A1]
        assert json.loads(row["body"])["loop"]["round"] == 2


async def test_max_turns_is_not_a_failed_turn_but_is_logged(sim):
    """A controller-side loop counts real errors (3 in a row end the agent's loop)
    but not turns that ended at max_turns (each is a `loop_max_turns` event) or stalled in
    transport."""
    await sim.apply({"prompt": "p", "every": "5s"})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for _ in range(4):
        await sim.turn(A0, got[A0], status="error", reason="max_turns", num_turns=8)
        sim.tick(5)
        got = prompts(await sim.commands())
        assert A0 in got
    for reason in ("model_transport", "timeout") * 3:  # transport stalls are not errors either
        await sim.turn(A0, got[A0], status="error", reason=reason)
        sim.tick(5)
        got = prompts(await sim.commands())
        assert A0 in got
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]
    assert (st["phase"], st["errors"]) == ("looping", 0)
    hits = [d for k, d in sim.swarm_events() if k == "loop_max_turns"]
    assert hits == [{"type": "researcher", "kind": "loop", "round": r, "calls": 8} for r in (1, 2, 3, 4)]
    assert [e["type"] for e in sim.store.read_events(A0, 0)].count("loop_max_turns") == 4

    for i in range(3):  # real errors still count
        await sim.turn(A0, got[A0], status="error", reason="api_error")
        sim.tick(5)
        got = prompts(await sim.commands())
        assert (A0 in got) == (i < 2)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]
    assert (st["phase"], st["done_reason"], st["errors"]) == ("done", "errors", 3)


async def test_an_agent_whose_trials_cannot_start_leaves_the_loop(sim):
    """A worker whose Trial starts keep failing on its infrastructure (legion.worker.agents:
    START_FAILURE_LIMIT, here Harbor's egress probe) sends `loop_stopped` with that reason. A
    controller-side loop takes the agent out with it, as legion sweep reads it, and stops
    sending it the prompt its failed starts deferred; the other agent loops on."""
    await sim.apply({"prompt": "p", "every": "5s"})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    loop = {k: got[A0]["loop"][k] for k in ("kind", "round")}
    await sim.events(A0, ("loop_prompt", {**loop, "why": "start"}),
                     ("prompt_deferred", {"reason": "start_failed", "loop": loop}),
                     ("loop_stopped", {"reason": "egress_probe_failed", "round": 0,
                                       "active": False, "start_failures": 3}))
    status = (await sim.c.get("/swarms/demo")).json()["status"]["types"]["researcher"]["loop"]
    assert status["agents_done"] == 1
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"]
    assert (st[A0]["phase"], st[A0]["done_reason"]) == ("done", "egress_probe_failed")
    await sim.turn(A1, got[A1])
    sim.tick(5)
    assert set(prompts(await sim.commands())) == {A1}


async def test_while_until_clock_time_stops_regardless_of_start(sim):
    at = (sim.clock() + timedelta(seconds=90)).isoformat()
    await sim.apply({"prompt": "p", "every": "10s", "while": {"until": at}, "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    assert 85 <= got[A0]["loop"]["wall_s"] <= 90
    await sim.turn(A0, got[A0])
    await sim.turn(A1, got[A1])
    sim.tick(60)  # before the clock time: still looping
    mid = prompts(await sim.commands())
    assert {p["loop"]["kind"] for p in mid.values()} == {"loop"}
    await sim.turn(A0, mid[A0])
    await sim.turn(A1, mid[A1])
    await sim.heartbeat()  # the worker stays alive past the heartbeat timeout
    sim.tick(31)
    fin = prompts(await sim.commands())
    assert fin[A0]["loop"]["why"] == "final: until"


async def test_transport_stalls_count_after_the_transient_window(sim, monkeypatch):
    monkeypatch.setattr("legion.controller.loop.TRANSIENT_FOR", 10.0)
    await sim.apply({"prompt": "p", "every": "5s"})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for i in range(6):  # free for 10 s, then each one counts: a model server that stays down
        await sim.turn(A0, got[A0], status="error", reason="model_transport")
        sim.tick(5)
        got = prompts(await sim.commands())
        assert (A0 in got) == (i < 5)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]
    assert (st["phase"], st["done_reason"], st["errors"]) == ("done", "errors", 3)


async def test_raising_until_reopens_a_loop_that_ended_on_it(sim):
    loop = {"prompt": "p", "every": "10s", "while": {"until": "60s", "agent_usd": 0.5},
            "final": {"prompt": "fin"}}
    await sim.apply(loop)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.tick(61)
    fin = prompts(await sim.commands())
    sim.cost[A0] = 25_000  # A0's final round reaches its agent_usd ($0.50)
    for a in (A0, A1):
        await sim.turn(a, fin[a])
    await sim.heartbeat()
    sim.tick()
    (lp,) = (await sim.c.get("/swarms/demo/loop")).json()
    assert (lp["state"], lp["reason"]) == ("done", "until")
    await sim.apply({**loop, "while": {"until": "600s", "agent_usd": 0.5}})  # a later until
    sim.tick()
    got = prompts(await sim.commands())
    assert {n: (p["loop"]["kind"], p["loop"]["round"]) for n, p in got.items()} == {A1: ("loop", 2)}
    (again,) = (await sim.c.get("/swarms/demo/loop")).json()
    assert (again["state"], again["started_at"]) == ("running", lp["started_at"])
    assert again["per_agent"][A0]["done_reason"] == "agent_usd"
    await sim.turn(A1, got[A1])
    r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
    assert r.status_code == 200, r.text
    sim.tick()
    fin = prompts(await sim.commands())
    assert list(fin) == [A1]  # A0, out on its cap, gets no second final round
    await sim.turn(A1, fin[A1])
    await sim.heartbeat()
    sim.tick(10)
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "done"  # a hand stop stays


@pytest.mark.parametrize("cap", [{"budget_usd": 0.5}, {"agent_usd": 0.5},
                                 {"agent_output_tokens": 25_000}, None])
async def test_raising_until_leaves_a_loop_no_agent_can_go_on_with_done(sim, cap):
    # a reopen would only send a second final round; None: stopped by hand in the final round
    loop = {"prompt": "p", "every": "10s", "while": {"until": "60s", **(cap or {})},
            "final": {"prompt": "fin"}}
    await sim.apply(loop)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.tick(61)
    fin = prompts(await sim.commands())
    if cap is None:
        r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
        assert r.status_code == 200, r.text
    sim.cost.update({A0: 25_000, A1: 25_000})  # the final round's spend: $0.50 each
    for a in (A0, A1):
        await sim.turn(a, fin[a])
    await sim.heartbeat()
    sim.tick()
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "done"
    await sim.apply({**loop, "while": {"until": "600s", **(cap or {})}})
    sim.tick()
    sim.tick(10)
    assert await sim.commands() == []
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "done"


async def test_while_quiet_stops_once_every_agent_was_idle_that_long(sim):
    await sim.apply({"prompt": "p", "every": "24h", "on": ["message_board.mention"],
                     "wake": {"min_gap": "0s"}, "while": {"until": "1h", "quiet": "45s"},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.turn(A0, got[A0])
    sim.tick(40)
    await sim.heartbeat(working=(A1,))  # A1 still in its round-1 turn: not quiet
    sim.tick(10)
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"
    await sim.turn(A1, got[A1])
    sim.tick(30)
    assert sim.loops.wake(A0, "message_board.mention")  # a queued wake is not quiet either
    sim.tick(3)
    woke = prompts(await sim.commands())
    assert list(woke) == [A0]
    await sim.turn(A0, woke[A0])
    await sim.heartbeat()
    sim.tick()  # the first tick that sees everybody settled opens the window
    sim.tick(44)
    assert await sim.commands() == []
    sim.tick(1)
    fin = prompts(await sim.commands())
    assert set(fin) == {A0, A1} and fin[A0]["loop"]["why"] == "final: quiet"
    assert dict(sim.swarm_events())["loop_stopped"]["reason"] == "quiet"


async def test_quiet_never_counts_time_spent_queued(sim):
    # review #1: a worker queued for 10 min, then its first idle heartbeat: round 1, not final
    await sim.apply({"prompt": "p", "every": "24h", "while": {"until": "1h", "quiet": "45s"},
                     "final": {"prompt": "fin"}})
    sim.tick()
    sim.tick(600)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    assert {p["loop"]["kind"] for p in got.values()} == {"loop"}
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"


async def test_quiet_window_opens_when_the_idle_heartbeat_comes_not_at_the_old_activity(sim):
    # review #1: a 10-min turn whose idle heartbeat arrives before its turn_ended batch
    await sim.apply({"prompt": "p", "every": "24h", "while": {"until": "1h", "quiet": "45s"},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    await sim.events(A1, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    for _ in range(20):
        await sim.heartbeat(working=(A0, A1))
        sim.tick(30)
    await sim.heartbeat(idle_since=sim.clock())  # the turns' ends, not yet as events
    sim.tick()
    assert await sim.commands() == []
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"
    for a in (A0, A1):
        await sim.events(a, ("turn_ended", {"status": "completed", "tool_calls": 1}))
    sim.tick(44)
    assert await sim.commands() == []
    await sim.heartbeat(idle_since=sim.clock() - timedelta(seconds=44))
    sim.tick(1)
    assert prompts(await sim.commands())[A0]["loop"]["why"] == "final: quiet"
    assert got  # round 1 went out


async def test_delayed_idle_heartbeat_does_not_hide_a_new_turn(sim):
    await sim.apply({"prompt": "p", "every": "24h", "while": {"until": "1h", "quiet": "45s"},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for agent in (A0, A1):
        await sim.turn(agent, got[agent])
    await sim.heartbeat(idle_since=sim.clock())
    sim.tick()  # quiet window starts
    sim.tick(44)
    old_idle = hb_body(sim.clock, W0, [AgentHeartbeat(name=n, state="idle", idle_since=sim.clock())
                                     for n in (A0, A1)])
    assert (await sim.c.post(f"/agents/{A0}/prompt", json={"text": "hand"})).status_code == 200
    assert A0 in prompts(await sim.commands())
    sim.clock.advance(0.1)
    await sim.events(A0, ("turn_started", {}))
    await sim.heartbeat(working=(A0,))  # even a newer working report must retain the evidence
    assert (await sim.c.post(f"/workers/{W0}/heartbeat", json=old_idle)).status_code == 200
    sim.tick(0.9)
    assert await sim.commands() == []
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"
    await sim.events(A0, ("turn_ended", {"status": "completed"}))
    await sim.heartbeat(idle_since=sim.clock())
    sim.tick()
    sim.tick(45)
    assert prompts(await sim.commands())[A0]["loop"]["why"] == "final: quiet"


async def test_a_pending_notice_keeps_the_loop_from_going_quiet(sim):
    # review #2: a board notice not named in a round yet is pending work (here no `on:` wake)
    await sim.apply({"prompt": "p", "every": "2m", "notices": True,
                     "while": {"until": "1h", "quiet": "45s"}, "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    await sim.events(A0, board("mention", {"thread": 7, "msg_id": 70, "from": A1}))
    sim.tick()
    sim.tick(45)
    await sim.heartbeat()
    sim.tick(45)
    assert await sim.commands() == []  # waits for the round that names it
    sim.tick(30)
    got = prompts(await sim.commands())
    assert "mentioned you in thread 7" in got[A0]["text"]
    for a in (A0, A1):
        await sim.turn(a, got[a])
    await sim.heartbeat()
    sim.tick()
    sim.tick(45)
    assert prompts(await sim.commands())[A0]["loop"]["why"] == "final: quiet"


async def test_a_wake_queued_for_an_agent_leaving_the_loop_does_not_block_quiet(sim):
    # review #3: A0's queued wake dies with its loop (agent_output_tokens), quiet still comes
    await sim.apply({"prompt": "p", "every": "24h", "on": ["message_board.mention"],
                     "while": {"until": "1h", "quiet": "45s", "agent_output_tokens": 1000},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    assert sim.loops.wake(A0, "message_board.mention")  # queued while A0 works
    await sim.turn(A1, got[A1])
    sim.cost[A0] = 1000
    await sim.events(A0, ("turn_ended", {"status": "completed", "tool_calls": 1}))
    await sim.heartbeat()
    sim.tick(3)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_output_tokens"
    early = prompts(await sim.commands())  # no wake prompt for an agent out of the loop:
    assert list(early) == [A0] and early[A0]["loop"]["kind"] == "final"  # its final round
    await sim.turn(A0, early[A0])
    sim.tick(1)  # the next tick sees both settled (old code: A0's wake blocked it for good)
    await sim.heartbeat()
    sim.tick(44)
    assert await sim.commands() == []
    sim.tick(1)
    assert list(fin := prompts(await sim.commands())) == [A1]  # A0 had its final round
    assert fin[A1]["loop"]["why"] == "final: quiet"


async def test_quiet_waits_for_worker_loops_and_their_queued_loop_start(sim):
    # review #4: `turn_end` on the workers: unfetched loop_starts and running loops are not quiet
    await sim.apply({"prompt": "p", "while": {"until": "1h", "quiet": "5s"},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    sim.tick(10)  # the loop_starts are still in the queue
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"
    assert [c["kind"] for c in await sim.commands()] == ["loop_start", "loop_start"]
    sim.tick(10)  # fetched; the worker loops are running (between two turns, say)
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"


async def test_first_turn_reaches_the_running_worker_loops(sim):
    # review #5: loop_starts sent before the first turn carry no clock; the first turn re-sends
    await sim.apply({"prompt": "r{round} {elapsed}",
                     "while": {"until": "1h", "until_from": "first_turn"}})
    sim.tick()
    sim.tick(600)
    await sim.heartbeat()
    sim.tick()
    cmds = await sim.commands()
    assert [c["meta"]["started_at"] for c in cmds] == [None, None]
    assert [c["deadline"] for c in cmds] == [None, None]
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    again = {c["agent"]: c for c in await sim.commands()}
    assert set(again) == {A0, A1} and {c["run"] for c in again.values()} == {cmds[0]["run"]}
    assert {at(c["meta"]["started_at"]) for c in again.values()} == {sim.clock()}
    assert {at(c["deadline"]) for c in again.values()} == {sim.clock() + timedelta(hours=1)}


async def test_a_turn_ending_between_ticks_restarts_the_quiet_window(sim):
    # review #2 #1: a hand-prompted turn starts and ends between the T44 and T45 ticks; the
    # T45 tick lands while its events are being ingested (after the idle state went public)
    await sim.apply({"prompt": "p", "every": "24h", "while": {"until": "1h", "quiet": "45s"},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.tick()  # T0: everybody settled, the window opens
    await sim.heartbeat()
    sim.tick(44)
    assert (await sim.c.post(f"/agents/{A0}/prompt", json={"text": "hand"})).status_code == 200
    assert list(prompts(await sim.commands())) == [A0]
    sim.clock.advance(1)
    racers, real = [], sim.loops.on_events

    def on_events(a, evs, spec=None):  # a spy on the real method: the T45 tick starts here
        t = threading.Thread(target=sim.loops.tick)
        t.start()
        t.join(0.3)  # it must wait for the batch's bookkeeping, not run in between
        racers.append(t)
        return real(a, evs, spec)

    sim.loops.on_events = on_events
    try:
        await sim.events(A0, ("turn_started", {}),
                         ("turn_ended", {"status": "completed", "tool_calls": 1}))
    finally:
        sim.loops.on_events = real
    for t in racers:
        t.join()
    assert await sim.commands() == []  # no final: the turn's end restarted the window
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "running"
    await sim.heartbeat()
    sim.tick(44)
    assert await sim.commands() == []
    sim.tick(1)
    assert prompts(await sim.commands())[A0]["loop"]["why"] == "final: quiet"


async def test_notices_of_an_agent_leaving_the_loop_do_not_block_quiet(sim):
    # review #2 #6: with notices, A0's mention dies with its loop (agent_output_tokens)
    await sim.apply({"prompt": "p", "every": "24h", "notices": True,
                     "on": ["message_board.mention"],
                     "while": {"until": "1h", "quiet": "45s", "agent_output_tokens": 1000},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    await sim.events(A0, board("mention", {"thread": 7, "msg_id": 70, "from": A1}))
    await sim.turn(A1, got[A1])
    sim.cost[A0] = 1000
    await sim.events(A0, ("turn_ended", {"status": "completed", "tool_calls": 1}))
    await sim.heartbeat()
    sim.tick(3)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_output_tokens"
    early = prompts(await sim.commands())  # its final round, not the mention
    assert list(early) == [A0] and early[A0]["loop"]["kind"] == "final"
    assert early[A0]["text"] == "fin"
    await sim.turn(A0, early[A0])
    sim.tick(1)
    await sim.heartbeat()
    sim.tick(44)
    assert await sim.commands() == []
    sim.tick(1)
    assert list(fin := prompts(await sim.commands())) == [A1]
    assert fin[A1]["loop"]["why"] == "final: quiet"


async def test_first_turn_refresh_spares_a_worker_loop_that_ended_in_the_same_batch(sim):
    # review #2 #7: A0's first batch comes late: round 1, three failed turns, loop_stopped
    await sim.apply({"prompt": "p", "while": {"until": "1h", "until_from": "first_turn"}})
    await sim.heartbeat()
    sim.tick()
    assert {c["agent"] for c in await sim.commands()} == {A0, A1}
    fail = ("turn_ended", {"status": "error", "tool_calls": 0})
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}), fail, ("turn_started", {}), fail,
                     ("turn_started", {}), fail,
                     ("loop_stopped", {"reason": "errors", "round": 1, "active": True}))
    again = await sim.commands()
    assert [(c["kind"], c["agent"]) for c in again] == [("loop_start", A1)]  # not A0's
    assert again[0]["refresh"] is True
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "errors"


async def test_quiet_waits_for_a_mode_change_stop_to_be_confirmed(sim):
    # review #2 #8: turn_end on the workers, then every: 24h; the loop_stops are not confirmed
    loop = {"prompt": "p", "while": {"until": "1h", "quiet": "5s"}, "final": {"prompt": "fin"}}
    await sim.apply(loop)
    await sim.heartbeat()
    sim.tick()
    assert [c["kind"] for c in await sim.commands()] == ["loop_start", "loop_start"]
    for a in (A0, A1):  # round 1 on the workers' loops
        await sim.events(a, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                         ("turn_started", {}), ("turn_ended", {"status": "completed"}))
    await sim.apply({**loop, "every": "24h"})
    sim.tick()
    for _ in range(3):
        sim.tick(5)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert (st["mode"], st["state"]) == ("controller", "running")
    assert [c["kind"] for c in await sim.commands()] == ["loop_stop", "loop_stop"]  # fetched now
    for a in (A0, A1):
        await sim.events(a, ("loop_stopped", {"reason": "mode_change", "round": 0, "active": True}))
    await sim.heartbeat()
    sim.tick()  # confirmed: the window opens now
    sim.tick(4)
    assert await sim.commands() == []
    sim.tick(1)
    assert prompts(await sim.commands())[A0]["loop"]["why"] == "final: quiet"


async def test_until_from_first_turn_counts_from_the_first_turn(sim):
    await sim.apply({"prompt": "p", "every": "10s",
                     "while": {"until": "60s", "until_from": "first_turn"},
                     "final": {"prompt": "fin"}})
    sim.tick()  # the loop starts at launch
    sim.tick(600)  # the worker is queued for 10 min: no heartbeat, no turn
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "running" and st["first_turn_at"] is None
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    assert got[A0]["loop"]["wall_s"] == 60
    assert got[A0]["loop"]["started_at"] is None  # no first turn yet: {elapsed} is 0
    await sim.turn(A1, got[A1])
    await sim.turn(A0, got[A0])
    first = (await sim.c.get("/swarms/demo/loop")).json()[0]["first_turn_at"]
    assert at(first) == sim.clock()
    ev = dict(sim.swarm_events())["loop_first_turn"]
    assert ev == {"type": "researcher", "agent": A1, "after_s": 600.0}
    sim.tick(59)
    mid = prompts(await sim.commands())
    assert {p["loop"]["kind"] for p in mid.values()} == {"loop"}
    assert at(mid[A0]["loop"]["started_at"]) == at(first)
    await sim.turn(A0, mid[A0])
    await sim.turn(A1, mid[A1])
    await sim.heartbeat()
    sim.tick(1)
    fin = prompts(await sim.commands())
    assert fin[A0]["loop"]["why"] == "final: until"


async def test_start_prompt_is_round_one(sim):
    await sim.apply({"prompt": "again {round}", "start_prompt": "begin", "every": "5s"})
    await sim.heartbeat()
    sim.tick()
    r1 = prompts(await sim.commands())
    assert r1[A0]["text"] == "begin" and r1[A0]["loop"]["round"] == 1
    await sim.turn(A0, r1[A0])
    sim.tick(5)
    got = prompts(await sim.commands())
    assert got[A0]["text"] == "again {round}" and got[A0]["loop"]["round"] == 2
    # worker-side (`turn_end`): the loop_start carries both; the worker picks by its round
    await sim.apply({"prompt": "again {round}", "start_prompt": "begin"})
    await sim.turn(A1, r1[A1])
    sim.tick()
    cmds = [c for c in await sim.commands() if c["kind"] == "loop_start"]
    assert [(c["agent"], c["text"], c["start_text"]) for c in cmds] == [(A1, "again {round}", "begin")]


async def test_agent_usd_takes_an_agent_out(sim):
    # PRICED output: $20 per 1M tokens, so 25,000 tokens = $0.50
    await sim.apply({"prompt": "p", "every": "5s", "while": {"agent_usd": 0.5}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick(5)
    got = prompts(await sim.commands())
    assert list(got) == [A1]  # A0 reached agent_usd
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_usd" and st["state"] == "running"


async def test_agent_output_tokens_takes_an_agent_out(sim):
    await sim.apply({"prompt": "p", "every": "5s", "while": {"agent_output_tokens": 25_000}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost[A0] = 25_000  # output tokens
    await sim.heartbeat()
    sim.tick(5)
    got = prompts(await sim.commands())
    assert list(got) == [A1]  # A0 reached agent_output_tokens
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_output_tokens" and st["state"] == "running"



async def test_an_agent_at_agent_output_tokens_gets_its_final_round_at_once(sim):
    # its teammates loop on; it gets `final` once (its own round), never again at the run end
    await sim.apply({"prompt": "p", "every": "5s", "while": {"agent_output_tokens": 25_000},
                     "final": {"prompt": "fin", "agent_output_tokens": 2048}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick(5)
    got = prompts(await sim.commands())
    assert got[A1]["loop"]["kind"] == "loop"
    early = got[A0]
    assert (early["text"], early["loop"]["kind"], early["loop"]["why"]) == (
        "fin", "final", "final: agent_output_tokens")
    assert early["loop"]["final_id"].endswith(f":cap:{A0}") and early["loop"]["final_agents"] == [A0]
    (ev,) = [d for k, d in sim.swarm_events() if k == "final_round"]
    assert (ev["agent"], ev["reason"], ev["agents"]) == (A0, "agent_output_tokens", [A0])
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "running" and st["per_agent"][A0]["final"] == "sent"
    sim.clock.advance(31)  # no worker took it: sent again, the same round
    await sim.heartbeat()
    sim.tick()
    again = prompts(await sim.commands())
    assert again[A0]["loop"]["final_id"] == early["loop"]["final_id"]
    await sim.turn(A1, got[A1])
    await sim.turn(A0, again[A0])
    sim.clock.advance(40)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    assert list(got) == [A1]  # A0's final round is done
    await sim.turn(A1, got[A1])
    r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
    assert r.status_code == 200, r.text
    sim.tick()
    fin = prompts(await sim.commands())
    assert list(fin) == [A1] and fin[A1]["loop"]["final_id"] != early["loop"]["final_id"]
    await sim.turn(A1, fin[A1])
    sim.tick()
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done" and st["per_agent"][A0]["final"] == "done"


async def test_an_early_final_round_has_its_own_final_timeout(sim):
    # final.timeout from its first send: the agent still in it is stopped, the others go on, and
    # a quiet loop still settles; the loop's final round skips it
    await sim.apply({"prompt": "p", "every": "24h",
                     "while": {"until": "1h", "quiet": "45s", "agent_output_tokens": 1000},
                     "final": {"prompt": "fin", "timeout": "60s"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.turn(A1, got[A1])
    sim.cost[A0] = 1000
    await sim.turn(A0, got[A0])
    await sim.heartbeat()
    sim.tick()
    early = prompts(await sim.commands())
    assert list(early) == [A0] and early[A0]["loop"]["kind"] == "final"
    await sim.events(A0, ("loop_prompt", {"kind": "final", "round": 1,
                                          "why": "final: agent_output_tokens"}),
                     ("turn_started", {}))
    await sim.heartbeat(working=(A0,))
    sim.tick(30)
    assert await sim.commands() == []
    sim.clock.advance(30)
    await sim.heartbeat(working=(A0,))
    sim.tick()
    assert [(c["kind"], c["agent"]) for c in await sim.commands()] == [("stop", A0)]
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "running" and st["per_agent"][A0]["final"] == "skipped"
    (ev,) = [d for k, d in sim.swarm_events() if k == "final_timeout"]
    assert (ev["agent"], ev["after_s"]) == (A0, 60)
    await sim.events(A0, ("turn_interrupted", {"reason": "stop", "final": True}))
    await sim.heartbeat()
    sim.tick()
    sim.tick(1)
    await sim.heartbeat()
    sim.tick(44)
    sim.tick(1)
    fin = prompts(await sim.commands())
    assert list(fin) == [A1] and fin[A1]["loop"]["why"] == "final: quiet"


async def test_a_deferred_early_final_still_expires_at_its_final_timeout(sim):
    # its worker deferred it (final back to None): past final.timeout from its first send it is
    # skipped, never sent again, while its teammate works on
    await sim.apply({"prompt": "p", "every": "5s", "while": {"agent_output_tokens": 25_000},
                     "final": {"prompt": "fin", "timeout": "60s"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick(5)
    got = prompts(await sim.commands())
    assert got[A0]["loop"]["kind"] == "final"
    await sim.events(A0, ("loop_prompt", {"kind": "final", "round": 1,
                                          "why": "final: agent_output_tokens"}),
                     ("prompt_deferred", {"prompt_id": got[A0]["prompt_id"], "reason": "draining",
                                          "loop": {"kind": "final", "round": 1}}))
    await sim.events(A1, ("loop_prompt", {"kind": "loop", "round": 2, "why": "every 5s"}),
                     ("turn_started", {}))
    sim.clock.advance(61)
    await sim.heartbeat(working=(A1,))
    sim.tick()
    assert A0 not in prompts(await sim.commands())
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "running" and st["per_agent"][A0]["final"] == "skipped"
    (ev,) = [d for k, d in sim.swarm_events() if k == "final_timeout"]
    assert ev["agent"] == A0

@pytest.mark.parametrize("how", ["stop", "reapply", "remove_loop"])
async def test_an_undelivered_early_final_goes_with_the_final_round(sim, how):
    # `stop` with final: false, or `final` (or the whole `loop`) removed by a re-apply: no final
    # round to come
    loop = {"prompt": "p", "every": "5s", "while": {"agent_output_tokens": 25_000},
            "final": {"prompt": "fin"}}
    await sim.apply(loop)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick(5)  # A0's early final is queued, not fetched
    if how == "stop":
        r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop",
                                                        "final": False})
        assert r.status_code == 200 and r.json()["state"] == "done", r.text
    else:
        kept = {k: v for k, v in loop.items() if k != "final"}
        spec = make_spec(researcher={"replicas": 2, "agents_per_worker": 2,
                                     **({"loop": kept} if how == "reapply" else {})})
        r = await sim.c.put("/swarms/demo", json=spec.model_dump(mode="json"))
        assert r.status_code == 200, r.text
        sim.tick()
    cmds = await sim.commands()
    assert not [c for c in cmds if c["kind"] == "prompt" and c["loop"]["kind"] == "final"]
    if how == "remove_loop":  # its loop prompts go too, and its state
        assert not [c for c in cmds if c["kind"] == "prompt"]
        assert (await sim.c.get("/swarms/demo/loop")).json() == []
    else:
        st = (await sim.c.get("/swarms/demo/loop")).json()[0]
        assert st["per_agent"][A0]["final"] is None  # taken back, as any dropped prompt
    assert (A0, "dropped") in [(e["agent"], e["data"]["reason"]) for e in
                               sim.store.read_events("_swarm.demo", 0) if e["type"] == "prompt_deferred"]


@pytest.mark.parametrize("final", [{"prompt": "fin"}, {"prompt": "fin", "agent_output_tokens": 2048}])
async def test_a_lone_agent_at_agent_output_tokens_gets_one_final_round(sim, final):
    # a solo spec (`legion sweep --match-tokens` sets its agent_output_tokens): the loop ends with
    # its only agent, and the loop's final round is its one final turn (final cap set or not)
    await sim.apply({"prompt": "p", "every": "5s", "while": {"agent_output_tokens": 25_000},
                     "final": final}, replicas=1, agents_per_worker=1)
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    assert list(got) == [A0]
    await sim.turn(A0, got[A0])
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick(5)
    fin = prompts(await sim.commands())
    assert list(fin) == [A0] and fin[A0]["loop"]["why"] == "final: agent_output_tokens"
    assert ":cap:" not in fin[A0]["loop"]["final_id"]  # the loop's own final round
    await sim.turn(A0, fin[A0])
    await sim.heartbeat()
    sim.tick(40)
    assert prompts(await sim.commands()) == {}
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done" and st["per_agent"][A0]["final"] == "done"
    assert len([k for k, _ in sim.swarm_events() if k == "final_round"]) == 1

async def test_budget_thresholds_final_reserve_then_hard_stop(sim):
    # $1 budget, $0.20 held for the final round: loops stop at $0.80, everything at $1
    await sim.apply({"prompt": "p", "every": "5s", "final": {"prompt": "fin", "reserve_usd": 0.2}},
                    limits={"budget_usd": 1.0})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    r = await sim.c.post(f"/agents/{A0}/prompt", json={"text": "manual"})
    assert r.status_code == 200
    sim.cost.update({A0: 20_000, A1: 20_000})  # $0.40 each: $0.80
    await sim.heartbeat()
    sim.tick(5)
    kinds = [k for k, _ in sim.swarm_events()]
    assert kinds[-4:] == ["budget_stop", "loop_stopped", "final_round", "final_round"]
    stop = dict(sim.swarm_events())["budget_stop"]
    assert stop == {"phase": "final_reserve", "cost_usd": 0.8, "budget_usd": 1.0, "threshold_usd": 0.8}
    fin = prompts(await sim.commands())  # the manual prompt was dropped; only finals go out
    assert {a: p["text"] for a, p in fin.items()} == {A0: "fin", A1: "fin"}
    assert fin[A0]["loop"]["why"] == "final: budget"
    assert (await sim.c.get("/swarms/demo")).json()["status"]["budget_stop"] == "final_reserve"

    sim.cost[A0] = 30_000  # $1.00
    await sim.heartbeat()
    sim.tick()
    cmds = await sim.commands()
    assert sorted((c["kind"], c["agent"]) for c in cmds) == [("stop", A0), ("stop", A1)]
    assert dict(sim.swarm_events())["budget_stop"]["phase"] == "hard"
    r = await sim.c.post("/swarms/demo/prompts", json={"type": "researcher", "text": "x"})
    assert r.status_code == 409 and "budget" in r.text
    assert (await sim.c.post(f"/agents/{A1}/prompt", json={"text": "x"})).status_code == 409
    r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "start"})
    assert r.status_code == 409

    await sim.apply({"prompt": "p", "every": "5s", "final": {"prompt": "fin", "reserve_usd": 0.2}},
                    limits={"budget_usd": 5.0})  # more room: the stop is lifted
    sim.tick()
    assert (await sim.c.get("/swarms/demo")).json()["status"]["budget_stop"] is None
    assert (await sim.c.post(f"/agents/{A1}/prompt", json={"text": "x"})).status_code == 200


async def test_budget_without_reserve_is_one_hard_stop(sim):
    await sim.apply(None, limits={"budget_usd": 0.5})
    sim.cost[A0] = 25_000
    await sim.heartbeat()
    sim.tick()
    assert [e for e, _ in sim.swarm_events()] == ["budget_stop"]
    assert {c["kind"] for c in await sim.commands()} == {"stop"}


async def test_wake_queue_debounces_and_skips_pending(sim):
    # wake: no gap, no cap, wakes are rounds
    await sim.apply({"prompt": "p {why}", "every": "1h", "on": ["message_board.mention"],
                     "wake": {"min_gap": "0s", "max": None, "counts_as_round": True}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    assert not sim.loops.wake(A0, "message_board.thread")  # not in `on`
    assert sim.loops.wake(A0, "message_board.mention")
    sim.tick(1)
    assert sim.loops.wake(A0, "message_board.mention:42")  # a burst of mentions...
    sim.tick(1.5)
    assert await sim.commands() == []  # ...is held until 2 s of quiet
    sim.tick(0.6)
    got = prompts(await sim.commands())
    assert list(got) == [A0] and got[A0]["loop"]["why"] == "wake: message_board.mention, message_board.mention:42"
    assert got[A0]["loop"]["round"] == 2
    # wakes while the prompt is out (working) wait for idle, and give one prompt, not several
    for _ in range(3):
        sim.loops.wake(A0, "message_board.mention")
        sim.tick(3)
    assert await sim.commands() == []
    await sim.turn(A0, got[A0])
    sim.tick()
    got = prompts(await sim.commands())
    assert list(got) == [A0] and got[A0]["loop"]["round"] == 3
    # a steady stream of wakes is not held forever: at most 10 s
    await sim.turn(A0, got[A0])
    for _ in range(12):
        sim.loops.wake(A0, "message_board.mention")
        sim.tick(1)
    assert list(prompts(await sim.commands())) == [A0]


async def test_comms_events_wake_the_loop(sim):
    """The worker's board events reach the wake queue (`wake(agent, message_board.<kind>)`):
    two mentions of A0 give it one prompt; a thread reply to A1 (not in `on:`) gives none."""
    await sim.apply({"prompt": "p {why}", "every": "1h", "on": ["message_board.mention"]})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    msg = {"msg_id": 7, "thread": 7, "from": "alice"}
    await sim.events(A0, board("mention", msg), board("mention", {**msg, "msg_id": 8}))
    await sim.events(A1, board("thread", msg))
    sim.tick(2.1)
    got = prompts(await sim.commands())
    assert list(got) == [A0] and got[A0]["loop"]["why"] == "wake: message_board.mention"
    # by default a wake is not a round: it carries round 1 again and leaves the count alone
    assert got[A0]["loop"]["round"] == 1 and got[A0]["loop"]["counted"] is False
    assert got[A0]["loop"]["message_ids"] == [7, 8]
    await sim.turn(A0, got[A0])
    sim.tick(3)
    assert await sim.commands() == []
    wake = [d for k, d in sim.swarm_events() if k == "loop_wake"]
    assert wake == [{"type": "researcher", "agent": A0, "reason": "message_board.mention", "events": 2,
                     "coalesced": 1, "round": 1, "counted": False, "wakes": 1,
                     "message_ids": [7, 8], "prompt_id": got[A0]["prompt_id"]}]
    assert [e["type"] for e in sim.store.read_events(A0, 0)].count("loop_wake") == 1
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["rounds_total"] == 2 and st["wakes_total"] == 1


async def test_hard_stopped_swarm_ignores_comms_wakes(sim):
    await sim.apply({"prompt": "p {why}", "every": "1h", "on": ["message_board.mention"]},
                    limits={"budget_usd": 1.0})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.store.put_swarm_flags("demo", {"budget_stop": "hard", "budget_usd": 1.0, "at": 0})
    assert not sim.loops.wake(A0, "message_board.mention")  # the loop has not seen the stop yet
    await sim.events(A0, board("mention", {"msg_id": 7, "thread": 7, "from": "alice"}))
    sim.tick(2.1)
    assert not [c for c in await sim.commands() if c["kind"] == "prompt"]


async def test_cli_loop_stop_start_and_status(sim, monkeypatch):
    from typer.testing import CliRunner

    from legion import cli
    from legion.client import Client

    await sim.apply({"prompt": "p", "every": "5s", "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    app = sim.c._transport.app
    wire(monkeypatch, app)
    run = CliRunner()
    r = run.invoke(cli.app, ["status", "demo"])
    assert r.exit_code == 0 and "loop researcher: running (controller, every 5s), round 1, 0/2" in r.output
    body = {"type": "researcher", "action": "stop", "final": False}  # the route (no CLI command)
    line = cli._loop_line(Client()._call("POST", "/swarms/demo/loop", json=body))
    assert "loop researcher: done" in line and "stopped: manual" in line
    sim.tick(10)
    assert await sim.commands() == []  # stopped without a final round
    body = {"type": "researcher", "action": "start", "final": True}
    assert "running" in cli._loop_line(Client()._call("POST", "/swarms/demo/loop", json=body))
    sim.tick()
    got = prompts(await sim.commands())
    assert {p["loop"]["round"] for p in got.values()} == {1}  # a new run of the loop: from round 1
    (lp,) = Client()._call("GET", "/swarms/demo/loop")
    assert lp["per_agent"][A0]["phase"] == "looping"
    r = run.invoke(cli.app, ["status", "demo", "--events", "--only", "loop.", "--json"])
    got = [json.loads(x)["name"] for x in r.output.splitlines()]
    assert got[:2] == ["loop.started", "loop.tick"]


async def test_live_change_and_removal(sim):
    loop = {"prompt": "v1", "while": {"max_rounds": 5}}
    await sim.apply(loop)
    await sim.heartbeat()
    sim.tick()
    assert {c["text"] for c in await sim.commands()} == {"v1"}
    await sim.apply({**loop, "prompt": "v2"})  # re-applied: workers get the new prompt
    sim.tick()
    cmds = await sim.commands()
    assert {(c["kind"], c["text"]) for c in cmds} == {("loop_start", "v2")}
    assert "loop_updated" in [k for k, _ in sim.swarm_events()]
    await sim.apply(None)  # loop removed from the spec
    sim.tick()
    assert {c["kind"] for c in await sim.commands()} == {"loop_stop"}
    assert sim.swarm_events()[-1] == ("loop_stopped", {"type": "researcher", "reason": "loop_removed"})
    assert (await sim.c.get("/swarms/demo/loop")).json() == []


async def test_type_budget_usd_stops_the_loop(sim):
    await sim.apply({"prompt": "p", "every": "5s", "while": {"budget_usd": 0.6},
                     "final": {"prompt": "fin"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    sim.cost.update({A0: 15_000, A1: 15_000})  # $0.30 each
    await sim.heartbeat()
    sim.tick(5)
    fin = prompts(await sim.commands())
    assert {p["loop"]["why"] for p in fin.values()} == {"final: budget_usd"}


# --------------------------------------------------------------------------- capped endpoints


def provider_spec(loop: dict, max_working: int | None = None) -> dict:
    inference = {"urls": ["http://unused/v1"], "api_key_env": "K",
                 **({"max_working": max_working} if max_working else {})}
    return {"swarm": "demo", "namespace": "ns", "bucket_id": "ns/sh", "inference": inference,
            "types": {"researcher": {**HB, "model": "m", "replicas": 2,
                                     "agents_per_worker": 2, "loop": loop}}}


@pytest.mark.parametrize("change", ["max_working", "every"])
async def test_live_change_moves_the_loop_between_worker_and_controller(store, clock, tick, change):
    """Finding 1: a provider gaining max_working, or `every` leaving turn_end, takes the
    cadence away from the workers (loop_stop first), and the controller sends the rounds."""
    app = create_app(store, TOKEN, clock=clock, loop_interval=0, enforce_max_working=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t",
                                 headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        sim = Sim(store, clock, tick, c)
        sim.loops = app.state.loops
        loop = {"prompt": "go", "every": "turn_end"}
        assert (await c.put("/swarms/demo", json=provider_spec(loop))).status_code == 200
        sim.reconcile()
        await sim.commands()
        await sim.heartbeat()
        sim.tick()
        assert {x["kind"] for x in await sim.commands()} == {"loop_start"}
        body = (provider_spec(loop, max_working=1) if change == "max_working"
                else provider_spec({**loop, "every": "30s"}))
        assert (await c.put("/swarms/demo", json=body)).status_code == 200
        sim.tick()
        assert {(x["kind"], x["reason"]) for x in await sim.commands()} == {("loop_stop", "mode_change")}
        st = (await c.get("/swarms/demo/loop")).json()[0]
        assert st["mode"] == "controller" and st["every"] == ("turn_end" if change == "max_working" else "30s")
        sim.tick(31)
        assert await sim.commands() == []  # no worker loop_start again, and no prompt before the ack
        for a in (A0, A1):
            await sim.events(a, ("loop_stopped", {"reason": "mode_change", "round": 0, "active": True}))
        sim.tick()
        got = prompts(await sim.commands())
        assert got and all(p["loop"]["kind"] == "loop" for p in got.values())
        if change == "max_working":
            assert len(got) == 1 and sum(store.pending_counts("demo").values()) == 1  # admitted one at a time
        back = provider_spec(loop)  # and back to the workers: queued controller rounds are dropped
        assert (await c.put("/swarms/demo", json=back)).status_code == 200
        sim.tick()
        assert store.pending_counts("demo") == {}
        assert (await c.get("/swarms/demo/loop")).json()[0]["mode"] == "worker"


async def test_hard_stop_survives_a_worker_relaunch(sim, jobs):
    """Finding 2: a worker crashing before its `stop` arrived is relaunched without its resume
    prompt running, and an agent seen working again under the stop gets `stop` again."""
    await sim.apply(None, limits={"budget_usd": 0.5}, resume_prompt="continue after crash")
    sim.cost[A0] = 25_000
    await sim.heartbeat(working=(A0,))
    sim.tick()
    assert sim.loops.hard_stopped("demo")
    jobs.set_stage(jobs.job_for(W0), "ERROR", "crash before the stop arrived")
    for dt in (61, 600, 61):
        sim.clock.advance(dt)
        sim.reconcile()
    cmds = await sim.commands()
    assert [x["kind"] for x in cmds] == ["assign", "assign"]
    assert all(x["resume_prompt"] is None for x in cmds)  # held, not run inside the assign
    assert [r["agent"] for r in sim.store.prompts_for_worker(W0)] == [A0]
    sim.tick()
    assert await sim.commands() == []  # and not delivered while the budget is exhausted
    await sim.heartbeat(working=(A1,))  # something runs anyway: stop it again
    sim.tick()
    assert [(x["kind"], x["agent"]) for x in await sim.commands()] == [("stop", A1)]
    sim.tick(5)
    assert await sim.commands() == []  # at most every 30 s
    sim.tick(30)
    assert [(x["kind"], x["agent"]) for x in await sim.commands()] == [("stop", A1)]


@pytest.mark.parametrize("case", ["last_round", "final"])
async def test_a_deferred_loop_prompt_is_sent_again(sim, case):
    """Finding 3: the worker took a last-round / final prompt, then deferred it (draining): the
    same prompt goes again, not counted as another round, and the loop ends."""
    await sim.apply({"prompt": "go", "every": "1s", "while": {"max_rounds": 1},
                     "final": {"prompt": "finish"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    if case == "final":
        for a in (A0, A1):
            await sim.turn(a, got[a])
        sim.tick()
        got = prompts(await sim.commands())
    kind = got[A0]["loop"]["kind"]
    for a in (A0, A1):
        m = got[a]["loop"]
        await sim.events(a, ("loop_prompt", {"kind": m["kind"], "round": m["round"]}),
                         ("prompt_deferred", {"reason": "draining",
                                              "loop": {"kind": m["kind"], "round": m["round"]}}))
    sim.clock.advance(60)
    await sim.heartbeat()
    sim.tick()
    again = prompts(await sim.commands())
    assert {(p["loop"]["kind"], p["loop"]["round"], p["text"]) for p in again.values()} == {
        (kind, got[A0]["loop"]["round"], got[A0]["text"])}
    assert set(again) == {A0, A1}
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["rounds_max"] <= 1
    # now the turns run: the loop goes on to its end
    for _ in range(4):
        for a, p in again.items():
            await sim.turn(a, p)
        sim.tick(1)
        again = prompts(await sim.commands())
        if not again:
            break
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert (st["state"], st["rounds_max"], st["final_done"]) == ("done", 1, 2)


async def test_removing_final_during_the_final_round_ends_it(sim):
    """Finding 5: a re-apply without `final` while the final round is in flight."""
    await sim.apply({"prompt": "round", "every": "30s", "final": {"prompt": "final"}})
    await sim.heartbeat()
    sim.tick()
    r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
    assert r.json()["state"] == "final"
    await sim.apply({"prompt": "round", "every": "30s"})
    sim.tick()
    sim.tick(10)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done"
    assert sim.swarm_events()[-1][1]["note"] == "final removed from the spec"


async def test_handover_to_the_workers_rolls_back_dropped_rounds(store, clock, tick, tmp_path):
    """Capped turn_end with max_rounds 1, round 1 queued for both agents, then
    max_working removed before any command poll. The queued rounds are dropped, so they were
    never rounds: the workers start from round 0 and each sends exactly one prompt."""
    from legion.models import LoopStartCommand

    from .worker_fakes import runtime, until

    app = create_app(store, TOKEN, clock=clock, loop_interval=0, enforce_max_working=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t",
                                 headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        sim = Sim(store, clock, tick, c)
        sim.loops = app.state.loops
        loop = {"prompt": "go {round}", "every": "turn_end", "while": {"max_rounds": 1}}
        assert (await c.put("/swarms/demo", json=provider_spec(loop, max_working=1))).status_code == 200
        sim.reconcile()
        await sim.commands()
        await sim.heartbeat()
        sim.tick()
        assert store.pending_counts("demo") == {A0: 1, A1: 1}  # round 1 queued, not yet polled
        assert (await c.put("/swarms/demo", json=provider_spec(loop))).status_code == 200
        sim.tick()
        assert store.pending_counts("demo") == {}
        starts = {x["agent"]: x for x in await sim.commands()}
        assert {x["kind"] for x in starts.values()} == {"loop_start"}
        assert {(x["meta"]["round"], x["max_rounds"]) for x in starts.values()} == {(0, 1)}
        st = (await c.get("/swarms/demo/loop")).json()[0]
        assert (st["mode"], st["rounds_total"], st["agents_done"]) == ("worker", 0, 0)

        rt, ad = runtime(tmp_path, A0, idle_grace="5s")  # the worker side of that command
        await rt.setup(restore=False)
        rt.start_loop(LoopStartCommand.model_validate(starts[A0]))
        await until(lambda: [e for e in list(rt.outbox._q) if e.type == "loop_stopped"], timeout=5)
        assert ad.sent == ["go 1"]
        await rt.stop()


async def test_removing_final_drops_its_queued_prompts(sim):
    """Third pass: finals queued, `final` removed before any worker fetched them, a tick: the
    queued finals are dropped (a command poll delivers nothing); one already fetched by its
    worker is not sent again."""
    await sim.apply({"prompt": "round", "every": "30s", "final": {"prompt": "submit final"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    r = await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
    assert r.json()["state"] == "final"
    sim.tick()
    assert sim.store.pending_counts("demo") == {A0: 1, A1: 1}  # finals queued, not fetched
    spec = make_spec(researcher={"replicas": 2, "agents_per_worker": 2,
                                 "loop": {"prompt": "round", "every": "30s"}})  # final removed
    assert (await sim.c.put("/swarms/demo", json=spec.model_dump(mode="json"))).status_code == 200
    sim.tick()
    assert await sim.commands() == []
    assert sim.store.pending_counts("demo") == {}
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert (st["state"], st["final_sent"]) == ("done", 0)
    assert sim.swarm_events()[-1][1]["dropped"] == 2
    queued = {d["prompt_id"] for kind, d in sim.swarm_events() if kind == "final_round"}
    dropped = {d["prompt_id"] for kind, d in sim.swarm_events()
               if kind == "prompt_deferred" and d["reason"] == "dropped"}
    assert len(queued) == 2 and queued == dropped


async def test_finish_never_resends_a_fetched_final(sim):
    await sim.apply({"prompt": "round", "every": "30s", "final": {"prompt": "submit final"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    await sim.c.post("/swarms/demo/loop", json={"type": "researcher", "action": "stop"})
    sim.tick()
    fin = prompts(await sim.commands())  # both fetched by the worker
    assert set(fin) == {A0, A1}
    await sim.turn(A0, fin[A0])  # A0 ran it; A1's is still running
    await sim.apply({"prompt": "round", "every": "30s"})
    sim.tick()
    sim.tick(1)
    assert await sim.commands() == []
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert (st["state"], st["final_done"]) == ("done", 1)


async def test_until_idle_ignores_a_dormant_looping_type(sim):
    """`--until idle` (localrun.Tracker): a `replicas: 0` type with a loop and no
    agents never runs a round, so it must not hold a finished run open. A type whose replicas
    are not created yet, or one just spawned into, still counts."""
    from legion.controller.api import swarm_status
    from legion.controller.localrun import Tracker, loops_settled

    lp = {"prompt": "work", "every": "30s", "while": {"max_rounds": 1}}
    spec = make_spec(researcher={"replicas": 2, "agents_per_worker": 2, "loop": lp},
                     unused={"replicas": 0, "loop": lp})
    r = await sim.c.put("/swarms/demo", json=spec.model_dump(mode="json"))
    assert r.status_code == 200, r.text
    sim.loops.tick()
    now = sim.clock().timestamp()
    assert not loops_settled(spec, swarm_status(sim.store, spec, now))  # replicas not created yet
    sim.reconcile()
    await sim.commands()
    await sim.heartbeat()
    sim.tick()
    for a, p in prompts(await sim.commands()).items():
        await sim.turn(a, p)
    tracker = Tracker(sim.store, "demo")
    for _ in range(3):
        sim.clock.advance(60)
        await sim.heartbeat()
        sim.tick()
    assert {k: v["state"] for k, v in sim.store.get_loops("demo").items()} == {
        "researcher": "done", "unused": "running"}
    snap = tracker.snapshot(spec, sim.clock().timestamp())
    assert snap["completed"] == 2 and snap["pending"] == 0
    assert snap["loops_settled"] and tracker.idle(snap)

    # spawned into: the type has an agent now, and its running loop counts again
    sim.store.insert_child("researcher-0000-unused-1", "demo", "unused", 1, A0, 1,
                           sim.clock().timestamp())
    snap = tracker.snapshot(spec, sim.clock().timestamp())
    assert not snap["loops_settled"] and not tracker.idle(snap)


@pytest.mark.parametrize("every", ["30s", "turn_end"])
async def test_until_idle_ends_after_a_turn_timeout(sim, every):
    """`--until idle` (localrun.Tracker): one round per agent, A0's turn hits turn_timeout and
    A0 stays stuck. Its loop is over, so no resume_prompt comes, and the run is idle."""
    from legion.controller.localrun import Tracker

    await sim.apply({"prompt": "work", "every": every, "while": {"max_rounds": 1}},
                    resume_prompt="go on")
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    start = {"kind": "loop", "round": 1, "why": "start"}
    if every == "30s":  # controller-side rounds
        await sim.turn(A1, got[A1])
        await sim.events(A0, ("loop_prompt", start), ("turn_started", {}),
                         ("turn_interrupted", {"reason": "timeout"}))
    else:  # worker-side: the worker ends its loop at max_rounds
        await sim.events(A1, ("loop_prompt", start), ("turn_started", {}),
                         ("turn_ended", {"status": "completed", "tool_calls": 1}),
                         ("loop_stopped", {"reason": "max_rounds", "round": 1, "active": True}))
        await sim.events(A0, ("loop_prompt", start), ("turn_started", {}),
                         ("turn_interrupted", {"reason": "timeout"}),
                         ("loop_stopped", {"reason": "max_rounds", "round": 1, "active": True}))
    tracker = Tracker(sim.store, "demo")
    spec = sim.store.get_swarm("demo")["spec"]
    for _ in range(4):
        sim.clock.advance(70)
        await sim.heartbeat(stuck=(A0,))
        sim.tick()
        sim.reconcile()
    snap = tracker.snapshot(spec, sim.clock().timestamp())
    assert snap["states"][A0] == "stuck" and snap["pending"] == 0 and snap["loops_settled"]
    assert tracker.idle(snap)


async def test_wake_min_gap_coalesces_and_max_caps(sim):
    """Defaults: a wake is not a round, two wake prompts are at least 30 s apart (wakes in
    between become one prompt when the gap ends), and `wake.max` caps them per run. Each wake
    prompt is a `loop_wake` event (swarm and agent stream) and counts in `wakes_total`."""
    await sim.apply({"prompt": "p {why}", "every": "1h", "on": ["message_board.mention"],
                     "while": {"max_rounds": 2}, "wake": {"max": 2}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])  # round 1 each
    assert sim.loops.wake(A0, "message_board.mention")
    sim.tick(2.1)
    w1 = prompts(await sim.commands())
    assert list(w1) == [A0] and (w1[A0]["loop"]["round"], w1[A0]["loop"]["counted"]) == (1, False)
    await sim.turn(A0, w1[A0])
    for i in range(3):  # a thread's worth of chatter inside the gap
        assert sim.loops.wake(A0, f"message_board.mention:{i}")
        sim.tick(5)
    sim.tick(10)  # 25 s after the first wake prompt: still held
    assert await sim.commands() == []
    sim.tick(5.5)
    w2 = prompts(await sim.commands())
    assert list(w2) == [A0] and w2[A0]["loop"]["round"] == 1
    assert w2[A0]["loop"]["why"] == "wake: message_board.mention:0, message_board.mention:1, message_board.mention:2"
    await sim.turn(A0, w2[A0])
    assert not sim.loops.wake(A0, "message_board.mention")  # wake.max: 2 reached for this run
    sim.tick(60)
    assert await sim.commands() == []
    wakes = [d for k, d in sim.swarm_events() if k == "loop_wake"]
    assert [(d["agent"], d["events"], d["coalesced"], d["wakes"]) for d in wakes] == [
        (A0, 1, 0, 1), (A0, 3, 2, 2)]
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert (st["state"], st["rounds_total"], st["wakes_total"]) == ("running", 2, 2)
    assert st["per_agent"][A0]["phase"] == "looping"  # two wakes used no rounds


async def test_wake_window_cap_and_deferred_wake(sim):
    """`wake.max` per `wake.window`; a wake prompt the worker deferred is taken back from the
    wake count and never from the round count."""
    await sim.apply({"prompt": "p", "every": "1h", "on": ["message_board.mention"],
                     "wake": {"min_gap": "0s", "max": 1, "window": "1m"}})
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    assert sim.loops.wake(A0, "message_board.mention")
    sim.tick(2.1)
    w = prompts(await sim.commands())[A0]["loop"]
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": w["round"], "why": w["why"],
                                          "counted": False}),
                     ("prompt_deferred", {"reason": "draining",
                                          "loop": {"kind": "loop", "round": 1, "counted": False}}))
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]
    assert (st["rounds"], st["wakes"]) == (1, 0)
    sim.tick()
    assert await sim.commands() == []  # no cadence round in its place
    assert sim.loops.wake(A0, "message_board.mention")  # under the cap again
    sim.tick(2.1)
    w = prompts(await sim.commands())[A0]
    assert w["loop"]["why"] == "wake: message_board.mention" and w["loop"]["round"] == 1
    await sim.turn(A0, w)
    assert not sim.loops.wake(A0, "message_board.mention")  # 1 per minute
    sim.tick(61)
    assert sim.loops.wake(A0, "message_board.mention")
    sim.tick(2.1)
    assert list(prompts(await sim.commands())) == [A0]


@pytest.mark.parametrize("how", ["deferred", "dropped"])
async def test_a_counted_wake_taken_back_restores_wake_and_round(sim, how):
    """With `counts_as_round: true` and `wake.max: 1`, a wake prompt the worker
    deferred, or one dropped while still queued, gives back both its round and its wake, so
    the next wake is accepted and is round 2 again."""
    await sim.apply({"prompt": "round {round}", "every": "100s", "on": ["message_board.mention"],
                     "wake": {"max": 1, "counts_as_round": True}})
    await sim.heartbeat()
    sim.tick()
    for a, p in prompts(await sim.commands()).items():
        await sim.turn(a, p)
    sim.clock.advance(50)
    await sim.heartbeat()
    assert sim.loops.wake(A0, "message_board.mention")
    sim.tick(2.1)
    if how == "deferred":
        w = prompts(await sim.commands())[A0]["loop"]
        assert (w["round"], w["counted"], w["wake"]) == (2, True, True)
        await sim.events(A0, ("loop_prompt", w), ("prompt_deferred", {
            "reason": "draining", "loop": {"kind": "loop", "round": 2, "wake": True}}))
    else:  # still queued for the worker when the loop drops its prompts
        with sim.loops._lock:
            assert sim.loops._drop("demo", "researcher") == 1
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]
    assert (st["rounds"], st["wakes"]) == (1, 0)
    assert sim.loops.wake(A0, "message_board.mention")  # the allowance is back
    sim.tick(2.1)
    w = prompts(await sim.commands())[A0]["loop"]
    assert (w["round"], w["why"], w["wake"]) == (2, "wake: message_board.mention", True)


async def test_a_loop_hashed_before_the_field_deletions_resumes_quietly(sim):
    await sim.apply({"prompt": "p"})  # turn_end on the worker: loop_start commands
    await sim.heartbeat()
    sim.tick()
    assert {c["kind"] for c in await sim.commands()} == {"loop_start"}
    L = sim.store.get_loops("demo")["researcher"]
    L.pop("hv")
    L["hash"] = "0123456789ab"  # the full-dump hash of the spec with first/stagger/... in it
    sim.store.put_loop("demo", "researcher", L)
    before = len(sim.swarm_events())
    sim.tick()
    sim.tick(1)
    assert await sim.commands() == []
    assert "loop_updated" not in [k for k, _ in sim.swarm_events()[before:]]
    assert sim.store.get_loops("demo")["researcher"]["hv"] == 1


@pytest.mark.parametrize("enabled", [False, True])
async def test_success_heartbeat_stops_once_and_survives_restart(sim, enabled):
    from legion.controller.loop import LoopEngine

    await sim.apply({"prompt": "work", "every": "30s", "while": {"max_rounds": 3}})
    spec = sim.store.get_swarm("demo")["spec"]
    spec.stop_on_success = enabled
    spec.types["researcher"].harbor.config["success_check"] = {
        "service": "puzzle", "command": "check"}
    response = await sim.c.put("/swarms/demo", json=spec.model_dump(mode="json"))
    assert response.status_code == 200
    await sim.heartbeat()
    sim.tick()
    queued = {row["agent"]: json.loads(row["body"])["prompt_id"] for row in sim.store.prompts_for_worker(W0)}
    assert queued.keys() == {A0, A1}
    # A transcript claim must never invoke the policy.
    await sim.events(A0, ("task_success", {"success": True}))
    assert sim.store.get_control("demo", "success") is None
    evidence = {"trial_id": "trial-1", "observed_at": sim.clock().isoformat(),
                "evidence": {"won": True}, "verification": "pending"}
    report = AgentHeartbeat(name=A0, state="working", trial={"id": "trial-1", "success": evidence})
    body = hb_body(sim.clock, W0, [report, AgentHeartbeat(name=A1, state="working")])
    # Old workers cannot stop a new incarnation.
    r = await sim.c.post(f"/workers/{W0}/heartbeat", params={"incarnation": "stale"}, json=body)
    assert r.status_code == 409
    for _ in range(2):
        r = await sim.c.post(f"/workers/{W0}/heartbeat", json=body)
        assert r.status_code == 200
    winner = sim.store.get_control("demo", "success")
    assert bool(winner) is enabled
    if not enabled:
        assert sim.store.pending_counts("demo") == {A0: 1, A1: 1}
        return
    for agent, prompt_id in queued.items():
        dropped = [e["data"] for e in sim.store.read_events(agent, 0) if e["type"] == "prompt_deferred"]
        assert dropped == [{"prompt_id": prompt_id, "reason": "dropped"}]
    assert winner["agent"] == A0
    assert sim.store.swarm_flags("demo")["released"]["reason"] == "task_success"
    commands = await sim.commands()
    stops = [c["agent"] for c in commands if c["kind"] == "stop"]
    assert sorted(stops) == sorted([A0, A1])
    assert not sim.store.pending_counts("demo")
    events = [e for e in sim.swarm_events() if e[0] == "task_success"]
    assert len(events) == 1
    competing = {**evidence, "trial_id": "trial-2"}
    body["agents"][1]["trial"] = {"id": "trial-2", "success": competing}
    assert (await sim.c.post(f"/workers/{W0}/heartbeat", json=body)).status_code == 200
    assert sim.store.get_control("demo", "success") == winner
    r = await sim.c.post("/swarms/demo/resume", json={"release": True})
    assert r.status_code == 409
    assert "launch a new run" in r.json()["detail"]
    # A new engine replays the persisted decision rather than starting more loops.
    restarted = LoopEngine(sim.store, clock=sim.clock, send=sim.loops.send)
    restarted.tick()
    assert restarted.hard_stopped("demo")
    body["agents"][0]["trial"]["success"].update(verification="passed", rewards={"reward": 1})
    assert (await sim.c.post(f"/workers/{W0}/heartbeat", json=body)).status_code == 200
    status = (await sim.c.get("/swarms/demo")).json()["status"]
    assert status["success"]["verification"] == "passed"


async def test_turn_ended_usage_blocks_board_wake_before_next_heartbeat(sim):
    """Turn usage reported on turn_ended is counted immediately before any board wake in the same
    batch or after, never double-counted on the next heartbeat, and still allows the exempt final round."""
    await sim.apply({
        "prompt": "p", "every": "24h", "notices": True,
        "on": ["message_board.mention"],
        "while": {"until": "1h", "quiet": "45s", "agent_output_tokens": 1000},
        "final": {"prompt": "fin"},
    })
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    # Same batch carries turn_ended crossing the cap AND a board mention: no wake may be queued.
    usage = {"test/model": {"input": 200, "output": 1000, "cache_read": 0, "cache_write": 0}}
    await sim.events(
        A0,
        ("turn_ended", {"status": "completed", "tool_calls": 1, "tokens": usage, "total_tokens": usage}),
        board("mention", {"thread": 7, "msg_id": 70, "from": A1}),
    )
    assert not sim.loops.wake(A0, "message_board.mention")
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_output_tokens"
    # Store already reflects the turn's tokens; a subsequent heartbeat with the same cumulative
    # totals must not double-count.
    a0 = (await sim.c.get(f"/agents/{A0}")).json()
    assert a0["tokens"]["test/model"]["output"] == 1000
    sim.cost[A0] = 1000
    await sim.heartbeat()
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["output"] == 1000
    await sim.turn(A1, got[A1])
    sim.tick(3)
    # no wake prompt ever reaches A0: its exempt final prompt comes at once, A1's at the run end
    early = prompts(await sim.commands())
    assert list(early) == [A0] and early[A0]["loop"]["kind"] == "final"
    await sim.turn(A0, early[A0])
    await sim.heartbeat()
    sim.tick(45)
    final = prompts(await sim.commands())
    assert set(final) == {A1}
    assert all(p["loop"]["kind"] == "final" for p in final.values())


async def test_solo_and_team_output_budget_cut_is_not_an_error(sim):
    """A turn cut cleanly at agent_output_tokens ends the agent's loop without counting as an error,
    stops the loop when all agents hit budget, and sends the exempt final round."""
    await sim.apply({
        "prompt": "p", "every": "24h",
        "while": {"until": "1h", "agent_output_tokens": 1000},
        "final": {"prompt": "fin", "agent_output_tokens": 2048},
    })
    await sim.heartbeat()
    sim.tick()
    initial = prompts(await sim.commands())
    assert all("final_id" not in prompt["loop"] for prompt in initial.values())
    usage = {"test/model": {"input": 100, "output": 1000, "cache_read": 0, "cache_write": 0}}
    for a in (A0, A1):
        await sim.events(
            a,
            ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
            ("turn_started", {}),
            ("turn_ended", {"status": "completed", "reason": "agent_output_tokens",
                            "tool_calls": 3, "tokens": usage, "total_tokens": usage}),
        )
    sim.tick(1)
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "final" and st["reason"] == "agent_output_tokens"
    assert all(p["errors"] == 0 and p["done_reason"] == "agent_output_tokens"
               for p in st["per_agent"].values())
    finals = prompts(await sim.commands())
    assert set(finals) == {A0, A1}
    assert finals[A0]["loop"]["final_id"]
    assert finals[A0]["loop"]["final_id"] == finals[A1]["loop"]["final_id"]
    for a in (A0, A1):
        await sim.events(a, ("loop_prompt", {"kind": "final", "round": 1}),
                         ("turn_started", {"prompt_id": finals[a]["prompt_id"]}),
                         ("turn_ended", {"status": "completed", "reason": "agent_output_tokens",
                                         "prompt_id": finals[a]["prompt_id"]}))
    sim.tick()
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done"
    assert all(p["final"] == "done" and p["errors"] == 0 for p in st["per_agent"].values())


async def test_stuck_agent_reaches_quiet_gets_final_once_and_final_timeout_ends_stuck_turn(sim):
    """A stuck agent without resume_prompt counts as settled for while.quiet, receives its final
    prompt once (even while stuck), does not repeat after a final turn timeout, and final.timeout
    stops an agent still stuck working."""
    await sim.apply({
        "prompt": "p", "every": "24h",
        "while": {"until": "1h", "quiet": "45s"},
        "final": {"prompt": "fin", "timeout": "60s"},
    })
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    # A0 times out its first turn and reports stuck; A1 finishes normally.
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}), ("turn_interrupted", {"reason": "timeout"}))
    await sim.turn(A1, got[A1])
    await sim.heartbeat(stuck=(A0,))
    sim.tick()  # quiet window opens even though A0 is stuck (no resume_prompt)
    sim.tick(45)
    # Loop stops on quiet and sends final prompts to both stuck A0 and idle A1.
    final = prompts(await sim.commands())
    assert set(final) == {A0, A1}
    assert all(p["loop"]["kind"] == "final" for p in final.values())
    # A0's final turn times out: marked done and never repeated. A1 stays stuck working past 60s.
    await sim.events(A0, ("loop_prompt", {"kind": "final", "round": 1, "why": "final: quiet"}),
                     ("turn_started", {}), ("turn_interrupted", {"reason": "timeout"}))
    await sim.events(A1, ("loop_prompt", {"kind": "final", "round": 1, "why": "final: quiet"}),
                     ("turn_started", {}))
    await sim.heartbeat(working=(A1,), stuck=(A0,))
    sim.tick(35)  # past STALL_AFTER: A0's final must NOT be re-sent
    assert await sim.commands() == []
    sim.tick(25)  # reaches final.timeout (60s): stops working A1 and finishes the loop
    cmds = await sim.commands()
    assert [(c["kind"], c["agent"]) for c in cmds] == [("stop", A1)]
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done"
    assert st["per_agent"][A0]["final"] == "done"
    assert st["per_agent"][A1]["final"] == "skipped"
    done_ev = [d for k, d in sim.swarm_events() if k == "final_done"][-1]
    assert "final timeout" in done_ev["note"]


async def test_delayed_heartbeat_and_replayed_turn_ended_do_not_double_count(sim):
    """Out-of-order delayed heartbeats and replayed turn_ended event batches must use a single
    monotonic cumulative counter per worker incarnation and never double-count or close an
    agent's loop early."""
    await sim.apply({
        "prompt": "p", "every": "10s",
        "while": {"until": "1h", "agent_output_tokens": 1000},
        "final": {"prompt": "fin"},
    })
    await sim.heartbeat()
    sim.tick()
    await sim.commands()
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}),
                     ("turn_started", {}))
    usage_600 = {"test/model": {"input": 100, "output": 600, "cache_read": 0, "cache_write": 0}}
    turn_ev = ("turn_ended", {"status": "completed", "tool_calls": 1,
                              "tokens": usage_600, "total_tokens": usage_600})
    await sim.events(A0, turn_ev)
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["output"] == 600

    # Delayed heartbeat captured mid-turn with older tokens (200 < 600) must NOT fold 600 into base.
    sim.cost[A0] = 200
    await sim.heartbeat()
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["output"] == 600

    # Replaying the same turn_ended event batch multiple times is idempotent (no += double-counting).
    for _ in range(3):
        await sim.events(A0, turn_ev)
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["output"] == 600
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["phase"] == "looping"
    assert st["per_agent"][A0]["done_reason"] is None

    # A second turn advancing cumulative output to 1000 now cleanly ends A0's loop.
    sim.tick(10)
    got2 = prompts(await sim.commands())
    assert A0 in got2
    usage_400 = {"test/model": {"input": 50, "output": 400, "cache_read": 0, "cache_write": 0}}
    usage_1000 = {"test/model": {"input": 150, "output": 1000, "cache_read": 0, "cache_write": 0}}
    await sim.events(
        A0,
        ("loop_prompt", {"kind": "loop", "round": 2, "why": "every"}),
        ("turn_started", {}),
        ("turn_ended", {"status": "completed", "tool_calls": 1,
                        "tokens": usage_400, "total_tokens": usage_1000}),
    )
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["output"] == 1000
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["done_reason"] == "agent_output_tokens"


async def test_delayed_loop_turn_completion_does_not_settle_queued_final_prompt(sim):
    """Only completion of an actually delivered final-round prompt may settle the final round:
    a delayed turn_started / turn_ended from the preceding loop turn must not drop a queued
    final prompt."""
    await sim.apply({
        "prompt": "p", "every": "24h",
        "while": {"until": "60s"},
        "final": {"prompt": "fin"},
    })
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    p1_a0 = got[A0]["prompt_id"]
    await sim.turn(A1, got[A1])
    # A0's first turn took loop_prompt; after ADMIT_GRACE passes a heartbeat reports idle and loop hits until.
    await sim.events(A0, ("loop_prompt", {"kind": "loop", "round": 1, "why": "start"}))
    sim.tick(60)
    await sim.heartbeat()
    sim.tick()
    # Loop stopped on until and queued final prompts (st["final"] == "sent", NOT yet delivered).
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "final"
    assert st["per_agent"][A0]["final"] == "sent"

    # Delayed turn_started + turn_ended from round 1 arrive BEFORE the worker takes the final prompt.
    await sim.events(
        A0,
        ("turn_started", {"prompt_id": p1_a0}),
        ("turn_ended", {"status": "completed", "tool_calls": 1, "prompt_id": p1_a0}),
    )
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "final"
    assert st["per_agent"][A0]["final"] == "sent"

    # Now worker actually fetches and runs both final prompts.
    final = prompts(await sim.commands())
    assert set(final) == {A0, A1}
    assert all(p["loop"]["kind"] == "final" for p in final.values())
    # Even after loop_prompt(kind="final") marks A0 delivered, a late turn_ended with p1_a0 does not settle it.
    await sim.events(A0, ("loop_prompt", {"kind": "final", "round": 1, "why": "final: until"}))
    await sim.events(A0, ("turn_ended", {"status": "completed", "tool_calls": 1, "prompt_id": p1_a0}))
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["per_agent"][A0]["final"] == "delivered"

    # Completing the actual final prompts settles the final round and finishes the loop.
    await sim.events(
        A0,
        ("turn_started", {"prompt_id": final[A0]["prompt_id"]}),
        ("turn_ended", {"status": "completed", "tool_calls": 1, "prompt_id": final[A0]["prompt_id"]}),
    )
    await sim.turn(A1, final[A1])
    sim.tick()
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["state"] == "done"
    assert st["per_agent"][A0]["final"] == "done"
    assert st["per_agent"][A1]["final"] == "done"


async def test_delayed_first_final_completion_after_retry_settles_round_and_drops_retry(sim):
    """If the first final finishes and its event flush trails an idle heartbeat past STALL_AFTER
    so the controller queues a retry with a new prompt_id, the delayed completion of the first
    final still settles the final round and drops the queued retry."""
    await sim.apply({
        "prompt": "p", "every": "24h",
        "while": {"until": "60s"},
        "final": {"prompt": "fin"},
    })
    await sim.heartbeat()
    sim.tick()
    got = prompts(await sim.commands())
    for a in (A0, A1):
        await sim.turn(a, got[a])
    await sim.heartbeat()
    sim.tick(60)  # hits until -> queues first final for A0 and A1
    first_finals = prompts(await sim.commands())
    pid1 = first_finals[A0]["prompt_id"]
    await sim.turn(A1, first_finals[A1])

    # A0 ran pid1 and heartbeated idle, but its event flush trails by > STALL_AFTER (30s).
    sim.tick(35)
    await sim.heartbeat()
    sim.tick()  # queues retry final with a new prompt_id in pending_prompts
    assert sim.store.pending_counts("demo").get(A0, 0) == 1

    # Delayed events from the actual first final (pid1) arrive now.
    await sim.events(
        A0,
        ("loop_prompt", {"kind": "final", "round": 1, "why": "final: until"}),
        ("turn_started", {"prompt_id": pid1}),
        ("turn_ended", {"status": "completed", "tool_calls": 1, "prompt_id": pid1}),
    )
    st = (await sim.c.get("/swarms/demo/loop")).json()[0]
    assert st["per_agent"][A0]["final"] == "done"
    # Pending retry final was dropped: no second exempt final is delivered to A0.
    assert sim.store.pending_counts("demo").get(A0, 0) == 0
    assert await sim.commands() == []
    sim.tick()
    assert (await sim.c.get("/swarms/demo/loop")).json()[0]["state"] == "done"


async def test_repeated_heartbeats_and_turn_events_preserve_reasoning_tokens(sim):
    """Same-incarnation heartbeat merges, event total_tokens aggregation, and direct monotonic
    fallback preserve every TokenUsage field including `reasoning`."""
    from legion.controller.store import agent_tokens

    await sim.apply({"prompt": "p", "every": "24h", "while": {"until": "1h"}})
    hb_usage = TokenUsage(input=50, output=100, cache_read=10, cache_write=5, reasoning=25)
    body = hb_body(sim.clock, W0, [
        AgentHeartbeat(name=A0, state="idle", tokens={"test/model": hb_usage}),
        AgentHeartbeat(name=A1, state="idle"),
    ])
    for _ in range(2):
        r = await sim.c.post(f"/workers/{W0}/heartbeat", json=body)
        assert r.status_code == 200, r.text
        tok = (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]
        assert tok == {"input": 50, "output": 100, "cache_read": 10, "cache_write": 5, "reasoning": 25}

    # Turn event advances reasoning to 60; delayed heartbeat (25) and older replay (40) keep 60.
    ev_tokens = {"test/model": {"input": 80, "output": 150, "cache_read": 20,
                                "cache_write": 5, "reasoning": 60}}
    await sim.events(A0, ("turn_ended", {"status": "completed", "tool_calls": 1,
                                         "tokens": ev_tokens, "total_tokens": ev_tokens}))
    assert (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]["reasoning"] == 60
    assert (await sim.c.post(f"/workers/{W0}/heartbeat", json=body)).status_code == 200
    older_ev = {"test/model": {"input": 70, "output": 120, "cache_read": 15,
                               "cache_write": 5, "reasoning": 40}}
    await sim.events(A0, ("turn_ended", {"status": "completed", "tool_calls": 1,
                                         "tokens": older_ev, "total_tokens": older_ev}))
    tok = (await sim.c.get(f"/agents/{A0}")).json()["tokens"]["test/model"]
    assert tok == {"input": 80, "output": 150, "cache_read": 20, "cache_write": 5, "reasoning": 60}

    # Direct store fallback (incarnation=None) also preserves reasoning monotonically.
    sim.store.insert_agent("direct-0000", "demo", "researcher", 99, 0.0)
    sim.store.record_agent_tokens_monotonic(
        "direct-0000",
        {"test/model": TokenUsage(input=10, output=20, reasoning=15)},
        lambda _: 0.0,
    )
    sim.store.record_agent_tokens_monotonic(
        "direct-0000",
        {"test/model": TokenUsage(input=10, output=25, reasoning=5)},
        lambda _: 0.0,
    )
    assert agent_tokens(sim.store.get_agent("direct-0000"))["test/model"] == TokenUsage(
        input=10, output=25, reasoning=15
    )
