"""resources.gateway on 127.0.0.1: per-Trial tokens, the world route (the socket proxy's checks,
against a real legion.world server, or an env world against a fake upstream API) and the
inference route against a fake model server."""

import asyncio
import http.server
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from harbor.models.trial.config import AgentConfig

from legion.harbor import env as env_world
from legion.harbor.tools.runner import load_module
from legion.models import TokenUsage

from ..worker_fakes import until
from . import test_world
from .test_world import SECRET, TOOLS_DIR, WorldResource, world_tools

served = test_world.served  # the fixture: a legion.world server
gateway_module = load_module(TOOLS_DIR.parent / "resources" / "gateway.py")
Gateway = gateway_module.Resource
KEY = "hf_real-inference-key"
MODEL = "moonshotai/Kimi-K2.5:deepinfra"
USAGE = {"prompt_tokens": 1500, "completion_tokens": 100,
         "prompt_tokens_details": {"cached_tokens": 500},
         "completion_tokens_details": {"reasoning_tokens": 40}}
CHUNKS = [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
          b'data: {"choices":[],"usage":' + json.dumps(USAGE).encode() + b"}\n\n",
          b"data: [DONE]\n\n"]


# A streamed Responses (Codex) and Messages (Claude Code) answer, each with its usage
NATIVE = {
    "/v1/responses": [
        {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
        {"type": "response.completed", "response": {"id": "r1", "status": "completed", "usage": {
            "input_tokens": 1500, "input_tokens_details": {"cached_tokens": 500},
            "output_tokens": 100, "output_tokens_details": {"reasoning_tokens": 40}}}}],
    "/v1/messages": [
        {"type": "message_start", "message": {"id": "m1", "usage": {
            "input_tokens": 1000, "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 20, "output_tokens": 1}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"output_tokens": 100}},
        {"type": "message_stop"}],
}


class Model(http.server.BaseHTTPRequestHandler):
    """A fake chat completions server. Streamed: the first chunk, then the rest once `go` is set
    (its usage line split in two writes); otherwise one JSON answer. Responses and Messages:
    NATIVE's stream."""

    seen, go = [], threading.Event()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Model.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        self.send_response(200)
        if events := NATIVE.get(self.path.split("?")[0]):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()
                                      for e in events))
            return
        if not body.get("stream"):
            data = json.dumps({"choices": [], "usage": {"prompt_tokens": 10,
                                                        "completion_tokens": 2}}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        first, usage, done = CHUNKS
        for i, part in enumerate([first, usage[:30], usage[30:], done]):
            if i == 1:
                Model.go.wait(5)
            try:
                self.wfile.write(part)
                self.wfile.flush()
            except BrokenPipeError:  # the gateway ended the call
                return

    def log_message(self, *args):
        pass


@pytest.fixture
def model():
    Model.seen.clear()
    Model.go.clear()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    Model.go.set()
    server.shutdown()


async def started(tmp_path, world=None):
    gw = Gateway({"port": 0}, state_dir=tmp_path, agents=[], secrets=[])
    gw.world, events = world, []
    await gw.start()
    watching = asyncio.create_task(gw.watch(lambda *e: events.append(e)))
    await asyncio.sleep(0)
    return gw, events, watching


def status(url, request):
    """The status of a raw request (sent as written: no client tidies its path)."""
    with socket.create_connection((urlsplit(url).hostname, urlsplit(url).port), 5) as sock:
        sock.sendall(request)
        return int(sock.recv(64).split()[1])


async def test_world_calls_act_only_as_the_tokens_agent(served, tmp_path, monkeypatch):
    monkeypatch.setenv("LEGION_WORLD_TOKEN", SECRET)
    world = WorldResource({"url": served.url, "transport": "gateway"}, state_dir=tmp_path,
                          agents=[], secrets=[])
    await world.start()
    gw, _, watching = await started(tmp_path, world)
    try:
        assert world.bind("agent-001") == {"metadata": {"agent": "agent-001"}}
        binding = gw.bind("agent-001")
        env, token = binding["env"], binding["env"]["WORLD_TOKEN"]
        assert env["WORLD_URL"] == f"{gw.url}/world" and binding["allowed_hosts"] == ["127.0.0.1"]
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("WORLD_AGENT", "agent-002")  # ignored: the gateway names the agent
        assert await asyncio.to_thread(world_tools.call, "submit", {"path": "main"}) == {
            "by": "agent-001", "path": "main"}

        def call(line):
            return status(gw.url, line + b"\r\nX-World-Token: " + token.encode() + b"\r\n"
                          + b"Content-Length: 2\r\n\r\n{}")

        assert await asyncio.to_thread(call, b"POST /world/tools/../hooks HTTP/1.1") == 403
        too_big = b"POST /world/tools/submit HTTP/1.1\r\nX-World-Token: " + token.encode() + (
            b"\r\nContent-Length: 999999999999\r\n\r\n")
        assert await asyncio.to_thread(status, gw.url, too_big) == 413
        assert await asyncio.to_thread(call, b"GET /board HTTP/1.1") == 404
        assert await asyncio.to_thread(call, b"GET /world/manifest HTTP/1.1") == 200
        assert await asyncio.to_thread(
            status, gw.url, b"GET /world/manifest HTTP/1.1\r\n\r\n") == 401

        new = gw.bind("agent-001")["env"]["WORLD_TOKEN"]  # a new Trial: the old token is dead
        assert await asyncio.to_thread(call, b"GET /world/manifest HTTP/1.1") == 401
        await gw.remove(["agent-001"])
        token = new
        assert await asyncio.to_thread(call, b"GET /world/manifest HTTP/1.1") == 401
    finally:
        watching.cancel()
        await gw.stop()
        await world.stop()


ENV_SECRET = "env-secret-0123456789"
CREDS = [env_world.credential(ENV_SECRET, f"agent-00{i}") for i in (1, 2)]  # seat order


class Upstream(http.server.BaseHTTPRequestHandler):
    """A fake upstream API, one bearer token per seat. It echoes each request with the token it
    got, also in its refusals (a careless API): the env world must redact them."""

    seen = []

    def answer(self):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        length = int(self.headers.get("Content-Length") or 0)
        url = urlsplit(self.path)
        seat = CREDS.index(token) if token in CREDS else None
        out = {"seat": seat, "path": url.path, "query": url.query, "token": token,
               "body": json.loads(self.rfile.read(length)) if length else None}
        Upstream.seen.append(out)
        data = json.dumps(out).encode()
        self.send_response(200 if seat is not None and url.path != "/v1/refuse" else 403)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = answer

    def log_message(self, *args):
        pass


def env_spec(tmp_path):
    """A run's spec.yaml with an env world (resources.world.env), and that block."""
    route = {"type": "object", "properties": {"limit": {"type": "integer"}}}
    block = {"name": "ants", "upstream": "http://${UPSTREAM_HOST}:${UPSTREAM_PORT}",
             "secret_env": "ANT_ENV_SECRET", "credential_env": "ANT_TOKEN_{seat}",
             "headers": {"Authorization": "Bearer {credential}"},
             "tools": {"observe": {"method": "GET", "path": "/v1/observe", "query": ["limit"],
                                   "read_only": True, "parameters": route},
                       "act": {"method": "POST", "path": "/v1/action", "parameters": route},
                       "refused": {"method": "POST", "path": "/v1/refuse"}}}
    spec = {"naming": "consecutive-id", "agents": {"count": 2},
            "resources": {"world": {"transport": "gateway", "env": block}}}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return tmp_path / "spec.yaml", block


async def test_an_env_world_acts_as_each_agent_with_its_own_credential(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    Upstream.seen.clear()
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    _, block = env_spec(tmp_path)
    # as on a worker: launch keeps `$${...}` literal, the worker fills it from its environment
    monkeypatch.setenv("UPSTREAM_HOST", "127.0.0.1")
    monkeypatch.setenv("UPSTREAM_PORT", str(upstream.server_port))
    monkeypatch.setenv("ANT_ENV_SECRET", ENV_SECRET)
    world = WorldResource({"transport": "gateway", "env": block}, state_dir=tmp_path,
                          agents=["agent-001", "agent-002"], secrets=[])
    await world.start()
    gw, _, watching = await started(tmp_path, world)

    def call(agent, name, args):
        for key, value in gw.bind(agent)["env"].items():
            monkeypatch.setenv(key, value)
        return world_tools.call(name, args)

    try:
        a = await asyncio.to_thread(call, "agent-001", "observe", {"limit": 3})
        assert (a["seat"], a["path"], a["query"], a["body"]) == (0, "/v1/observe", "limit=3", None)
        b = await asyncio.to_thread(call, "agent-002", "act", {"limit": 1})
        assert (b["seat"], b["path"], b["body"]) == (1, "/v1/action", {"limit": 1})
        with pytest.raises(RuntimeError, match="unknown argument"):  # no identity override
            await asyncio.to_thread(call, "agent-001", "act", {"seat": 1})
        with pytest.raises(RuntimeError, match=r"upstream_403: .*\[redacted\]") as refused:
            await asyncio.to_thread(call, "agent-001", "refused", {})
        assert "agent-001 /world/tools/refused: 200 upstream_403" in caplog.text  # its code, logged
        assert [s["seat"] for s in Upstream.seen] == [0, 1, 0]
        for secret in [ENV_SECRET, *CREDS]:
            assert secret not in str(refused.value) and secret not in caplog.text
            assert secret in world.secrets  # the worker redacts its logs with them
    finally:
        watching.cancel()
        await gw.stop()
        await world.stop()
        upstream.shutdown()


def test_the_env_launcher_hands_each_seat_the_gateways_credential(tmp_path):
    spec, _ = env_spec(tmp_path)
    show = [sys.executable, "-c", "import json, os; print(json.dumps(dict(os.environ)))"]
    env = {**os.environ, "ANT_ENV_SECRET": ENV_SECRET, "UPSTREAM_HOST": "u", "UPSTREAM_PORT": "1"}
    out = subprocess.run([sys.executable, "-m", "legion.harbor.env", str(spec), "--", *show],
                         env=env, capture_output=True, text=True, check=True).stdout
    child = json.loads(out)
    assert [child["ANT_TOKEN_0"], child["ANT_TOKEN_1"]] == CREDS  # agent-001, agent-002
    assert "ANT_ENV_SECRET" not in child and "ANT_TOKEN_2" not in child


async def test_inference_streams_through_with_the_key_and_counts_each_call_once(
    model, tmp_path, caplog
):
    caplog.set_level(logging.DEBUG)
    gw, events, watching = await started(tmp_path)
    agent = AgentConfig(name="pi", model_name=MODEL, base_url=f"{model}/v1/",
                        model_api_key_name="HF_INFERENCE_TOKEN", env={"HF_INFERENCE_TOKEN": KEY})
    try:
        gw.bind("agent-001")
        gw.route("agent-001", agent, KEY, {"X-HF-Bill-To": "ns"})
        token = agent.env["HF_INFERENCE_TOKEN"]
        assert token != KEY and agent.base_url == f"{gw.url}/inference"
        headers = {"Authorization": f"Bearer {token}", "X-Legion-Agent": "agent-002"}
        ask = {"model": MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        answers = []
        async with httpx.AsyncClient(base_url=agent.base_url, headers=headers) as client:
            async with client.stream("POST", "/chat/completions", json=ask) as r:
                assert await asyncio.wait_for(anext(r.aiter_raw()), 5) == CHUNKS[0]
            # the agent went away mid-answer: the upstream call ends too, and its slot is free
            await until(lambda: gw.inflight["agent-001"] == 0)
            assert not Model.go.is_set() and events == [] and "broken off" in caplog.text
            Model.seen.clear()
            async with client.stream("POST", "/chat/completions", json=ask) as r:
                chunks = r.aiter_raw()
                first = await asyncio.wait_for(anext(chunks), 5)  # the model holds the rest
                assert first == CHUNKS[0] and events == []
                Model.go.set()
                answers.append(first + b"".join([c async for c in chunks]))
            assert answers[0] == b"".join(CHUNKS)
            (seen,) = Model.seen
            assert seen["path"] == "/v1/chat/completions"
            assert seen["headers"]["Authorization"] == f"Bearer {KEY}"
            assert seen["headers"]["X-HF-Bill-To"] == "ns"
            assert "X-Legion-Agent" not in seen["headers"]
            assert seen["body"]["stream_options"] == {"include_usage": True}  # forced on
            assert events == [("agent-001", "usage", {"input": 1000, "output": 100,
                                                      "cache_read": 500, "cache_write": 0,
                                                      "reasoning": 40})]

            r = await client.post("/chat/completions?stray=1", json={**ask, "stream": False})
            answers.append(r.content)
            assert Model.seen[-1]["path"] == "/v1/chat/completions"  # the query stays here
            assert r.json()["usage"]["prompt_tokens"] == 10
            assert events[1] == ("agent-001", "usage", {"input": 10, "output": 2, "cache_read": 0,
                                                        "cache_write": 0, "reasoning": 0})
            r = await client.post("/chat/completions", json={**ask, "model": "other"})
            assert r.status_code == 403
            gw.capped = lambda name: name == "agent-001"
            r = await client.post("/chat/completions", json=ask)
            assert r.status_code == 402
            answers.append(r.content)
        assert len(Model.seen) == 2 and len(events) == 2  # refusals never reach the model
        assert (await gw.export(tmp_path)) == {"usage": "usage.json"}
        assert json.loads((tmp_path / "usage.json").read_text())["agent-001"]["calls"] == 3
        assert not [a for a in answers if KEY.encode() in a] and KEY not in caplog.text
        # the agent hung up after the usage line, before [DONE]: answered, not broken off
        done = SimpleNamespace(status_code=200, headers={}, aclose=lambda: asyncio.sleep(0))
        relay, gw.inflight["agent-001"] = gateway_module.Relay(gw, "agent-001", done, True, 0.0), 1
        relay.last = TokenUsage(input=1)
        await relay.close()
        assert "agent-001 /inference/chat/completions: 200, 1 in, 0 out" in caplog.text
    finally:
        watching.cancel()
        await gw.stop()


@pytest.mark.parametrize("harness, api, key_env, upstream, path", [
    ("codex", "openai_responses", "OPENAI_API_KEY", "/v1", "/responses?stray=1"),
    ("claude-code", "anthropic_messages", "ANTHROPIC_API_KEY", "", "/v1/messages?beta=true"),
])
async def test_codex_and_claude_code_go_through_the_gateway(
        model, tmp_path, caplog, harness, api, key_env, upstream, path):
    """Each harness's own API to the role's upstream, with the real key added as the provider
    takes it: the Trial holds only its gateway token, which it also sends as X-World-Token (the
    jobs proxy drops `Authorization`), and its harness is set up to send it on every call."""
    from harbor.agents.factory import AgentFactory

    from legion.harbor import launch
    from legion.harbor.config import HARNESSES
    from legion.world.protocol import TOKEN_HEADER

    caplog.set_level(logging.DEBUG)
    gw, events, watching = await started(tmp_path)
    agent = AgentConfig(name=None, import_path=HARNESSES[harness].agent, model_name=MODEL,
                        skip_model_parsing=True, base_url=f"{model}{upstream}",
                        model_api_key_name=key_env, model_api_format=api, env={key_env: KEY})
    try:
        gw.bind("agent-001")
        gw.route("agent-001", agent, KEY, {})
        launch.behind_gateway(agent, harness)
        token = agent.env[key_env]
        assert token != KEY and KEY not in json.dumps(agent.model_dump(mode="json"))
        assert agent.base_url == f"{gw.url}/inference"
        # the Trial config as Harbor builds the harness from it
        built = AgentFactory.create_agent_from_config(agent, logs_dir=tmp_path / harness)
        if harness == "codex":
            config = built._build_effective_config(built._resolved_base_url())
            assert config["model_providers"]["legion"] == {
                "name": "legion", "env_key": key_env, "wire_api": "responses",
                "env_http_headers": {TOKEN_HEADER: key_env}, "base_url": agent.base_url}
        else:
            assert built._resolve_auth_env()["ANTHROPIC_BASE_URL"] == agent.base_url
            assert agent.env["ANTHROPIC_CUSTOM_HEADERS"] == f"{TOKEN_HEADER}: {token}"
        ask = {"model": MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        # the upstream's path: only Claude Code's query goes on (Codex's, as Pi's, is dropped)
        sent = "/v1" + path.removeprefix("/v1") if harness == "claude-code" else "/v1/responses"
        async with httpx.AsyncClient(base_url=agent.base_url,
                                     headers={TOKEN_HEADER: token}) as client:
            r = await client.post(path, json=ask)
            assert r.status_code == 200
            assert r.text.count("data: ") == len(NATIVE[sent.split("?")[0]])  # all of it
            (seen,) = Model.seen
            assert seen["path"] == sent
            if harness == "codex":
                assert seen["headers"]["Authorization"] == f"Bearer {KEY}"
            else:
                assert seen["headers"]["x-api-key"] == KEY and "Authorization" not in seen["headers"]
                assert seen["headers"]["anthropic-version"] == "2023-06-01"
            assert "stream_options" not in seen["body"]
            assert events == [("agent-001", "usage", {
                "input": 1000, "output": 100, "cache_read": 500,
                "cache_write": 20 if harness == "claude-code" else 0,
                "reasoning": 40 if harness == "codex" else 0})]
            if harness == "codex":  # a call cut short (incomplete) or failed is billed too
                for kind in ("response.incomplete", "response.failed"):
                    assert gateway_module.api_usage(api, {"type": kind, "response": {"usage": {
                        "input_tokens": 9, "output_tokens": 2}}}) == TokenUsage(input=9, output=2)
            else:  # a null field in message_delta keeps the value that came before
                assert gateway_module.api_usage(api, {"type": "message_delta", "usage": {
                    "input_tokens": None, "output_tokens": 7}}, TokenUsage(
                        input=1000, cache_read=500)) == TokenUsage(input=1000, cache_read=500,
                                                                   output=7)
            assert (await client.post(path, json={**ask, "model": "other"})).status_code == 403
            assert (await client.post("/chat/completions", json=ask)).status_code == 404
            assert (await client.post(path, json=ask, headers={TOKEN_HEADER: "x"})).status_code == 401
            gw.capped = lambda name: name == "agent-001"
            assert (await client.post(path, json=ask)).status_code == 402
        assert len(Model.seen) == 1 and len(events) == 1  # refusals never reach the model
        assert KEY not in caplog.text
    finally:
        watching.cancel()
        await gw.stop()
