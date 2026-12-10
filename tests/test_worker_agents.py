"""AgentRuntime: process-per-burst, stuck, heartbeat, restore, unassign."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import ValidationError

from legion.models import LoopFinal, LoopMeta, LoopSpec, LoopWhile, TokenUsage
from legion.worker.adapters.base import AdapterEvent
from legion.worker.agents import AgentState

from .test_worker_main import FakeController, make_worker
from .worker_fakes import (
    GatedStore,
    MemoryStore,
    RecordingSync,
    ScriptedAdapter,
    event_types,
    runtime,
    until,
)


async def test_burst_lifecycle(tmp_path):
    adapter = ScriptedAdapter(tmp_path / "home", start_delay=0.1, turn_time=0.3)
    rt, _ = runtime(tmp_path, adapter=adapter)
    await rt.setup(restore=False)

    # first prompt starts the process; prompts during startup are buffered, then forwarded in order
    await rt.prompt("a")
    assert rt.phase == "starting"
    await until(lambda: adapter.starts == [None])
    await rt.prompt("b")
    await rt.prompt("c")
    assert adapter.sent == []
    assert rt.heartbeat().state == "working"
    await until(lambda: adapter.sent == ["a", "b", "c"])
    await until(lambda: rt.turn_id == "t-1")

    # a prompt during a turn is forwarded immediately
    await rt.prompt("d")
    assert adapter.sent[-1] == "d"
    assert rt.buffer == []

    # turn ends, then the process stops after idle_grace (200ms)
    await until(lambda: rt.turn_id is None)
    assert rt.phase == "running"
    await until(lambda: rt.phase == "none")
    assert adapter.stops == 1

    # the next prompt restarts the harness, resuming the session
    await rt.prompt("e")
    await until(lambda: adapter.sent[-1:] == ["e"])
    assert adapter.starts == [None, "s-1"]
    assert rt.resumed is True
    await until(lambda: rt.state.turns == 2)
    types = event_types(rt)
    assert types.count("session_started") == 1 and types.count("session_resumed") == 1
    assert types.count("turn_started") == 2 and types.count("turn_ended") == 2
    # turn ids are t-<n> per agent and land on the events
    ended = [e for e in rt.outbox._q if e.type == "turn_ended"]
    assert [e.turn_id for e in ended] == ["t-1", "t-2"]


async def test_stuck_on_turn_timeout(tmp_path):
    adapter = ScriptedAdapter(tmp_path / "home", hang=True)
    rt, _ = runtime(tmp_path, adapter=adapter, turn_timeout="300ms", idle_grace="5s")
    await rt.setup(restore=False)
    await rt.prompt("loop forever")
    await until(lambda: rt.turn_id == "t-1")
    await until(lambda: rt.phase == "none", timeout=3)
    hb = rt.heartbeat()
    assert hb.state == "stuck" and hb.turn_id is None and hb.idle_since is not None
    assert adapter.stops == 1
    interrupted = [e for e in rt.outbox._q if e.type == "turn_interrupted"]
    assert interrupted[0].data["data"]["reason"] == "timeout" and interrupted[0].turn_id == "t-1"
    assert interrupted[0].data["data"]["tokens"] == {}  # the cut turn's usage, as turn_ended
    # cleared by the next turn
    adapter.hang = False
    await rt.prompt("again")
    await until(lambda: rt.turn_id == "t-2")
    assert rt.heartbeat().state == "working"


async def test_per_prompt_timeout_overrides_spec(tmp_path):
    adapter = ScriptedAdapter(tmp_path / "home", hang=True)
    rt, _ = runtime(tmp_path, adapter=adapter, turn_timeout="30m", idle_grace="5s")
    await rt.setup(restore=False)
    await rt.prompt("x", timeout="200ms")
    await until(lambda: rt.stuck, timeout=3)


async def test_heartbeat_payload(tmp_path):
    rt, _ = runtime(tmp_path)
    await rt.setup(restore=False)
    hb = rt.heartbeat()
    assert hb.state == "idle" and hb.session_id is None and hb.resumed is None and hb.turns == 0
    await rt.prompt("one")
    await until(lambda: rt.state.turns == 1)
    await rt.prompt("two")
    await until(lambda: rt.state.turns == 2)
    hb = rt.heartbeat()
    assert hb.name == "researcher-0001" and hb.state == "idle" and hb.idle_since is not None
    assert hb.session_id == "s-1" and hb.resumed is False and hb.turns == 2
    # per-turn usage from the harness, reported cumulative by model
    assert hb.tokens == {"m-1": TokenUsage(input=20, output=10, cache_read=200)}
    ended = [e for e in rt.outbox._q if e.type == "turn_ended"]
    assert ended[1].data["data"]["tokens"]["m-1"]["input"] == 10
    # size budget: about 100-200 bytes per agent
    assert len(hb.model_dump_json(exclude_none=True)) < 400


async def test_assign_with_restore_restores_before_first_start(tmp_path):
    order: list = []
    store = MemoryStore()
    pre = "sw/researcher/researcher-0001/"
    store.files[pre + "workdir/notes.txt"] = b"PELICAN-7"
    store.files[pre + "sessions/researcher-0001.state.json"] = AgentState(
        session_id="old", turn_seq=7, turns=7, tokens={"m-1": TokenUsage(input=5)}).model_dump_json().encode()
    store.files[pre + "harness/old.jsonl"] = b"{}\n"
    sync = RecordingSync(store, log=order)
    adapter = ScriptedAdapter(tmp_path / "home", log=order)
    rt, _ = runtime(tmp_path, adapter=adapter, sync=sync)
    setup = asyncio.create_task(rt.setup(restore=True))
    await rt.prompt("continue")  # arrives before setup finished: waits for the restore
    await setup
    await until(lambda: adapter.sent == ["continue"])
    assert order[0] == ("restore", "researcher-0001") and order[1] == ("start", "old")
    assert (rt.workdir / "notes.txt").read_text() == "PELICAN-7"
    assert rt.resumed is True and rt.turn_id == "t-8"
    assert rt.heartbeat().tokens["m-1"].input == 5


async def test_restore_without_harness_files_restarts_fresh(tmp_path):
    store = MemoryStore()
    pre = "sw/researcher/researcher-0001/"
    store.files[pre + "sessions/researcher-0001.state.json"] = AgentState(session_id="gone").model_dump_json().encode()
    rt, adapter = runtime(tmp_path, sync=RecordingSync(store))
    await rt.setup(restore=True)
    await rt.prompt("hello")
    await until(lambda: len(adapter.sent) == 2)
    assert adapter.starts == ["gone", None]
    assert "could not be resumed" in adapter.sent[0] and adapter.sent[1] == "hello"
    restarted = next(e for e in rt.outbox._q if e.type == "session_restarted")
    assert restarted.data["data"]["resumed"] is False
    assert restarted.data["data"]["previous_session_id"] == "gone"
    assert rt.heartbeat().resumed is False


async def test_unassign_stops_and_pushes(tmp_path):
    store = MemoryStore()
    sync = RecordingSync(store)
    adapter = ScriptedAdapter(tmp_path / "home", turn_time=5)
    rt, _ = runtime(tmp_path, adapter=adapter, sync=sync, idle_grace="10s")
    await rt.setup(restore=False)
    (rt.workdir).mkdir(parents=True, exist_ok=True)
    (rt.workdir / "out.txt").write_text("result")
    await rt.prompt("long job")
    await until(lambda: rt.turn_id is not None)
    await rt.unassign()
    assert adapter.stops == 1 and rt.phase == "none"
    assert sync.pushed == ["researcher-0001"]
    pre = "sw/researcher/researcher-0001/"
    assert store.files[pre + "workdir/out.txt"] == b"result"
    assert pre + "harness/s-1.jsonl" in store.files
    log_lines = store.files[pre + "sessions/researcher-0001.jsonl"].decode().splitlines()
    assert json.loads(log_lines[0])["type"] == "session"
    assert "turn_interrupted" in event_types(rt)
    await rt.prompt("after unassign")  # no new process
    assert rt.phase == "none" and "prompt_deferred" in event_types(rt)


async def test_stop_keeps_agent_assigned(tmp_path):
    adapter = ScriptedAdapter(tmp_path / "home", turn_time=5)
    rt, _ = runtime(tmp_path, adapter=adapter, idle_grace="10s")
    await rt.setup(restore=False)
    await rt.prompt("x")
    await until(lambda: rt.turn_id is not None)
    await rt.stop()
    assert rt.phase == "none" and adapter.stops == 1
    await rt.prompt("y")
    await until(lambda: adapter.sent[-1:] == ["y"])
    assert adapter.starts == [None, "s-1"]


async def test_drain_finishes_inflight_turn(tmp_path):
    sync = RecordingSync(MemoryStore())
    adapter = ScriptedAdapter(tmp_path / "home", turn_time=0.3)
    rt, _ = runtime(tmp_path, adapter=adapter, sync=sync, idle_grace="10s")
    await rt.setup(restore=False)
    await rt.prompt("finish me")
    await until(lambda: rt.turn_id is not None)
    await rt.drain()
    types = event_types(rt)
    assert "turn_ended" in types and "turn_interrupted" not in types
    assert sync.pushed == ["researcher-0001"] and rt.phase == "none"
    await rt.prompt("too late")
    assert adapter.starts == [None] and "prompt_deferred" in event_types(rt)


async def test_drain_and_unassign_during_restore_do_not_push(tmp_path):
    """A drain, preemption or unassign that lands while setup() still restores leaves the
    bucket copy as it is: nothing is pushed for that agent."""
    from .worker_fakes import GatedStore

    store = GatedStore()
    pre = "sw/researcher/researcher-0001/"
    store.files = {pre + "workdir/a.txt": b"A", pre + "workdir/b.txt": b"B"}
    before = dict(store.files)
    sync = RecordingSync(store)
    rt, _ = runtime(tmp_path, sync=sync)
    setup = asyncio.create_task(rt.setup(restore=True))
    try:
        await until(lambda: store.waiting > 0)
        await rt.sync_now("preempt")
        await rt.drain()
        await rt.unassign()
        assert sync.pushed == [] and store.files == before
        assert await sync.push(rt) == 0 and store.files == before  # BucketSync refuses too
    finally:
        store.gate.set()
    await setup
    assert rt.setup_done
    await rt.sync_now("after")
    assert sync.pushed == ["researcher-0001", "researcher-0001"]
    assert store.files[pre + "workdir/a.txt"] == b"A"


async def test_turn_events_carry_prompt_ids(tmp_path):
    """Prompt ids on turn events: the turn a prompt started or joined names it."""
    adapter = ScriptedAdapter(tmp_path / "home", start_delay=0.05, turn_time=0.3)
    rt, _ = runtime(tmp_path, adapter=adapter)
    await rt.setup(restore=False)
    await rt.prompt("a", prompt_id="b-1")
    await until(lambda: rt.turn_id == "t-1")
    await rt.prompt("b", prompt_id="b-2")  # joins the turn in flight
    await until(lambda: rt.state.turns == 1)
    evs = {e.type: e.data.get("data", e.data) for e in rt.outbox._q
           if e.type in ("turn_started", "turn_ended")}
    assert evs["turn_started"]["prompt_id"] == "b-1"
    assert evs["turn_ended"]["prompt_id"] == "b-2"
    assert evs["turn_ended"]["prompt_ids"] == ["b-1", "b-2"]


async def test_start_failure_defers_final_prompt(tmp_path):
    from legion.models import LoopMeta

    class FailingAdapter(ScriptedAdapter):
        async def start(self, *args, **kwargs):
            raise RuntimeError("start failed")

    rt, _ = runtime(tmp_path, adapter=FailingAdapter(tmp_path / "home"))
    await rt.setup(restore=False)
    await rt.prompt("finish", loop=LoopMeta(kind="final", type="researcher"))
    await until(lambda: rt.phase == "none")
    deferred = [e for e in rt.outbox._q if e.type == "prompt_deferred"]
    assert deferred[0].data["data"]["loop"]["kind"] == "final"


async def test_output_budget_reported_on_turn_ended_and_stops_worker_loop(tmp_path):
    """turn_ended carries cumulative total_tokens, worker-side loops stop at agent_output_tokens,
    and remaining_output_tokens returns None during the exempt final round."""
    from legion.models import LoopMeta, LoopStartCommand, TokenUsage
    from legion.worker.adapters.base import AdapterEvent

    class BudgetAdapter(ScriptedAdapter):
        def __init__(self, home):
            super().__init__(home, turn_time=0.01)
            self.remaining_seen: list[int | None] = []
            self._remaining = None

        def set_output_budget(self, fn):
            self._remaining = fn

        async def send(self, text: str) -> None:
            self.remaining_seen.append(self._remaining())
            self._q.put(AdapterEvent("turn_started"))
            self._q.put(AdapterEvent("usage", model="test-model", usage=TokenUsage(input=50, output=600)))
            self._q.put(AdapterEvent("turn_ended", status="completed"))

    adapter = BudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter)
    rt.spec = rt.spec.model_copy(update={"loop": LoopSpec(prompt="go", while_=LoopWhile(agent_output_tokens=1000))})
    await rt.setup(restore=False)
    rt.start_loop(LoopStartCommand(
        agent=rt.name, text="go",
        meta=LoopMeta(kind="loop", type="researcher", round=0, why="turn_end"),
        run="r1",
    ))
    await until(lambda: any(e.type == "loop_stopped" for e in rt.outbox._q))
    ended = [e.data["data"] for e in rt.outbox._q if e.type == "turn_ended"]
    stopped = [e.data["data"] for e in rt.outbox._q if e.type == "loop_stopped"]
    assert len(ended) == 2
    assert ended[0]["total_tokens"]["test-model"]["output"] == 600
    assert ended[1]["total_tokens"]["test-model"]["output"] == 1200
    assert stopped[-1]["reason"] == "agent_output_tokens"
    assert adapter.remaining_seen == [1000, 400]
    # Final round is exempt from agent_output_tokens.
    await rt.prompt("final", loop=LoopMeta(kind="final", type="researcher", round=2, why="final"))
    await until(lambda: rt.state.turns == 3)
    assert adapter.remaining_seen[-1] is None


class FinalBudgetAdapter(ScriptedAdapter):
    """A controllable harness that reports usage on demand and records its turn budgets."""

    def __init__(self, home):
        super().__init__(home)
        self.budgets = []
        self.pending = []
        self.late_usage = 0

    def set_output_budget(self, fn):
        self.remaining = fn

    async def send(self, text):
        self.sent.append(text)
        if self._turn is not None:
            self.pending.append(text)
        else:
            self.begin()

    def begin(self):
        self.budgets.append(self.remaining())
        self._turn = True
        self._q.put(AdapterEvent("turn_started"))

    def usage(self, output):
        self._q.put(AdapterEvent("usage", model="m-1", usage=TokenUsage(output=output)))

    def finish(self):
        self._q.put(AdapterEvent("turn_ended", status="completed",
                                 data={"reason": "agent_output_tokens"}))
        self._turn = None
        if self.pending:
            self.pending.pop(0)
            # The harness begins the queued turn after the worker observes turn_ended.
            asyncio.get_running_loop().call_later(0.05, self.begin)

    async def stop(self):
        if self.live:
            if self.late_usage:
                self.usage(self.late_usage)
            self.live = False
            self._turn = None
            self._q.put(AdapterEvent("exited"))


def final_spec():
    return {"loop": {"prompt": "go", "while": {"agent_output_tokens": 32768},
                     "final": {"prompt": "finish", "agent_output_tokens": 2048}}}


async def test_final_budget_restore_and_retry(tmp_path):
    adapter = FinalBudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter, **final_spec())
    await rt.setup(restore=False)
    await rt.prompt("loop")
    await until(lambda: rt.turn_id is not None)
    adapter.usage(32768)
    adapter.finish()
    await until(lambda: rt.state.turns == 1)
    meta = LoopMeta(kind="final", type="researcher", final_id="round-1")
    await rt.prompt("final", loop=meta)
    await until(lambda: rt.turn_id is not None)
    assert adapter.budgets == [32768, 2048]
    adapter.usage(1000)
    adapter.usage(1048)
    adapter.finish()
    await until(lambda: rt.state.turns == 2)
    ended = [e.data["data"] for e in rt.outbox._q if e.type == "turn_ended"][-1]
    assert ended["total_tokens"]["m-1"]["output"] == 34816
    await until(lambda: rt.phase == "none")
    restored_adapter = FinalBudgetAdapter(tmp_path / "home")
    restored, _ = runtime(tmp_path, adapter=restored_adapter, **final_spec())
    await restored.setup(restore=False)
    await restored.prompt("retry", loop=meta)
    await until(lambda: restored.turn_id is not None)
    assert restored_adapter.budgets == [0]
    restored_adapter.finish()
    await until(lambda: restored.state.turns == 3)
    await restored.prompt("new final", loop=meta.model_copy(update={"final_id": "round-2"}))
    await until(lambda: restored.turn_id is not None)
    assert restored_adapter.budgets[-1] == 2048
    restored_adapter.finish()
    await until(lambda: restored.state.turns == 4)



@pytest.mark.parametrize("order", [("loop", "final"), ("final", "loop")])
async def test_a_loop_prompt_joined_with_a_final_prompt_runs_as_the_final_round(tmp_path, order):
    """A wake and the final prompt taken during the turn that spent agent_output_tokens join the
    next turn: it is the final round's, with its allowance, not a loop turn with none left."""
    adapter = FinalBudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter, **final_spec())
    await rt.setup(restore=False)
    await rt.prompt("loop", loop=LoopMeta(kind="loop", type="researcher", why="start"))
    await until(lambda: rt.turn_id is not None)
    metas = {"loop": LoopMeta(kind="loop", type="researcher", why="wake: message_board.mention",
                              wake=True),
             "final": LoopMeta(kind="final", type="researcher", final_id="r:cap:a")}
    for kind in order:
        await rt.prompt(kind, loop=metas[kind])
    adapter.usage(32768)
    adapter.finish()
    await until(lambda: len(adapter.budgets) == 2 and rt.turn_id is not None)
    assert adapter.budgets == [32768, 2048] and rt.in_final()

@pytest.mark.parametrize("new_id,expected", [("round-1", 1348), ("round-2", 2048)])
async def test_final_prompt_waits_for_restore_before_resetting_budget(tmp_path, new_id, expected):
    store = GatedStore()
    state = AgentState(session_id="s-1", turns=4, tokens={"m-1": TokenUsage(output=33000)},
                       final_id="round-1", final_output_tokens=700)
    prefix = "sw/researcher/researcher-0001/"
    store.files[prefix + "sessions/researcher-0001.state.json"] = state.model_dump_json().encode()
    store.files[prefix + "harness/s-1.jsonl"] = b"{}\n"
    adapter = FinalBudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter, sync=RecordingSync(store), **final_spec())
    setup = asyncio.create_task(rt.setup())
    try:
        await until(lambda: store.waiting > 0)
        await rt.prompt("final", loop=LoopMeta(kind="final", type="researcher", final_id=new_id))
        assert not rt.state_path.exists()
    finally:
        store.gate.set()
    await setup
    await until(lambda: rt.turn_id is not None)
    assert adapter.starts == ["s-1"] and adapter.budgets == [expected]
    assert rt.state.tokens["m-1"].output == 33000 and rt.state.turns == 4
    adapter.finish()
    await until(lambda: rt.state.turns == 5)


async def test_queued_final_does_not_change_running_turn_cap_or_usage(tmp_path):
    adapter = FinalBudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter, **final_spec())
    worker, _ = make_worker(tmp_path, FakeController())
    worker.agents[rt.name] = rt
    await rt.setup(restore=False)
    await rt.prompt("loop")
    await until(lambda: rt.turn_id is not None)
    await rt.prompt("final", loop=LoopMeta(kind="final", type="researcher", final_id="f"))
    adapter.usage(32768)
    await until(lambda: rt.output_tokens() == 32768)
    assert worker._capped(rt.name) and rt.state.final_output_tokens == 0
    assert rt.remaining_output_tokens() == 2048  # next turn may start before events drain
    adapter.finish()
    await until(lambda: len(adapter.budgets) == 2 and rt.turn_id is not None)
    assert adapter.budgets[-1] == 2048 and not worker._capped(rt.name)
    adapter.usage(2048)
    await until(lambda: rt.state.final_output_tokens == 2048)
    assert worker._capped(rt.name)
    adapter.finish()
    await until(lambda: rt.state.turns == 2)
    rt.spec.loop.final.agent_output_tokens = None
    await rt.prompt("uncapped", loop=LoopMeta(kind="final", type="researcher", final_id="g"))
    await until(lambda: rt.turn_id is not None)
    assert adapter.budgets[-1] is None and not worker._capped(rt.name)
    adapter.finish()
    await until(lambda: rt.state.turns == 3)


async def test_interrupted_final_late_usage_and_dropped_prompt(tmp_path):
    adapter = FinalBudgetAdapter(tmp_path / "home")
    rt, _ = runtime(tmp_path, adapter=adapter, turn_timeout="150ms", **final_spec())
    await rt.setup(restore=False)
    meta = LoopMeta(kind="final", type="researcher", final_id="f")
    adapter.late_usage = 800
    await rt.prompt("final", loop=meta)
    await until(lambda: rt.phase == "none", timeout=3)
    assert rt.state.final_output_tokens == 800 and rt.state.tokens["m-1"].output == 800
    adapter.late_usage = 0
    await rt.prompt("retry", loop=meta)
    await until(lambda: rt.turn_id is not None)
    assert adapter.budgets[-1] == 1248
    adapter.finish()
    await until(lambda: rt.state.turns == 2)

    # A forwarded prompt whose harness exits before turn_started must not taint later turns.
    class DroppingAdapter(FinalBudgetAdapter):
        async def send(self, text):
            self.sent.append(text)
            if text == "drop":
                self._q.put(AdapterEvent("exited"))
            else:
                self.begin()

    drop = DroppingAdapter(tmp_path / "other-home")
    other, _ = runtime(tmp_path / "other", adapter=drop, **final_spec())
    await other.setup(restore=False)
    await other.prompt("first")
    await until(lambda: other.turn_id is not None)
    drop.finish()
    await until(lambda: other.state.turns == 1)
    await other.prompt("drop", loop=meta)
    await until(lambda: other.phase == "none")
    await other.prompt("ordinary")
    await until(lambda: other.turn_id is not None)
    assert drop.budgets[-1] == 32768
    drop.usage(50)
    drop.finish()
    await until(lambda: other.state.turns == 2)
    assert other.state.final_output_tokens == 0


def test_final_output_budget_validation():
    assert LoopFinal(prompt="finish").agent_output_tokens is None
    assert LoopFinal(prompt="finish", agent_output_tokens=2048).agent_output_tokens == 2048
    for value in (0, -1, True, "2048"):
        with pytest.raises(ValidationError):
            LoopFinal(prompt="finish", agent_output_tokens=value)
