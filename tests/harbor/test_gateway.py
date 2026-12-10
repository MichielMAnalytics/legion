"""resources.gateway on 127.0.0.1: per-Trial tokens, the world route (the socket proxy's checks,
against a real legion.world server, or an env world against a fake upstream API) and the
inference route against a fake model server."""

import asyncio
import gzip
import http.server
import json
import logging
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from harbor.models.trial.config import AgentConfig

from legion.harbor import env as env_world
from legion.harbor.builtin.resources import local_repo
from legion.harbor.tools.runner import load_module
from legion.models import TokenUsage

from ..worker_fakes import until
from . import test_world
from .test_local_repo import make_seed
from .test_world import SECRET, TOOLS_DIR, WorldResource, world_tools

served = test_world.served  # the fixture: a legion.world server
clone = test_world.clone  # the fixture: a clone with a change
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


# A streamed Responses (Codex), Messages (Claude Code) and Gemini (Antigravity) answer, each with
# its usage (Gemini's on every chunk, the last one whole)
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
    f"/v1beta/models/{MODEL}:streamGenerateContent": [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}}],
         "usageMetadata": {"promptTokenCount": 1500, "cachedContentTokenCount": 500,
                           "candidatesTokenCount": 1}},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "!"}]},
                         "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": 1500, "cachedContentTokenCount": 500,
                           "candidatesTokenCount": 60, "thoughtsTokenCount": 40,
                           "toolUsePromptTokenCount": 7}}],
}


class Model(http.server.BaseHTTPRequestHandler):
    """A fake chat completions server. Streamed: the first chunk, then the rest once `go` is set
    (its usage line split in two writes); otherwise one JSON answer. Responses, Messages and
    Gemini: NATIVE's stream (Gemini's `generateContent`: its last chunk)."""

    seen, go = [], threading.Event()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Model.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        self.send_response(200)
        if events := NATIVE.get(self.path.split("?")[0]):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"".join((f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" if "type" in e
                                       else f"data: {json.dumps(e)}\r\n\r\n").encode()
                                      for e in events))
            return
        if not body.get("stream"):
            data = json.dumps(NATIVE[self.path.replace(":generateContent", ":streamGenerateContent")][-1]
                              if self.path.endswith(":generateContent") else
                              {"choices": [], "usage": {"prompt_tokens": 10,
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


async def test_board_long_polls_never_starve_other_agents_calls(tmp_path):
    """A board call blocks (an activity long-poll: 25 s). The gateway runs it on threads of its
    own, so agents waiting on the board never hold the worker's pool (small on a cpu-basic
    worker) and another agent's post goes through at once."""
    from concurrent.futures import ThreadPoolExecutor

    release = threading.Event()

    class Board:
        options, upload_max = SimpleNamespace(transport="gateway"), 1 << 20

        def forward(self, name, method, path, headers, body):
            if path.startswith("/v1/activity"):
                release.wait(10)
            return 201, {}, b"{}"

    pool = ThreadPoolExecutor(2)  # the worker's default pool, smaller than the waiting agents
    asyncio.get_running_loop().set_default_executor(pool)
    agents = [f"agent-00{i}" for i in range(1, 5)]
    gw = Gateway({"port": 0}, state_dir=tmp_path, agents=agents, secrets=[])
    gw.board = Board()
    await gw.start()
    tokens = {a: gw.bind(a)["env"]["MSGBOARD_TOKEN"] for a in agents}
    try:
        async with httpx.AsyncClient(base_url=gw.url, timeout=5) as client:
            polls = [asyncio.create_task(client.get("/board/v1/activity?wait=25",
                                                    headers={"X-World-Token": tokens[a]}))
                     for a in agents[:3]]
            await until(lambda: sum(gw.inflight.values()) == 3)
            posted = await client.post("/board/v1/channels/1/messages", content=b"{}",
                                       headers={"X-World-Token": tokens["agent-004"]})
            assert posted.status_code == 201 and not any(p.done() for p in polls)
            release.set()
            assert [r.status_code for r in await asyncio.gather(*polls)] == [201] * 3
    finally:
        release.set()
        await gw.stop()
        pool.shutdown()


async def test_git_goes_to_the_repository_as_the_tokens_agent(tmp_path, monkeypatch):
    """Git's smart HTTP reaches the repository of resources.local_repo through `git
    http-backend`; its hooks see the agent the token names as REMOTE_USER (its push log) and
    enforce its policy. Nothing else under /git, no call without a token, and no body above the
    repository's upload_max gets through."""
    seed = make_seed(tmp_path / "seed", {"f": "0"})
    repo = local_repo.Resource({"seed_repository": str(tmp_path / "seed"), "seed_commit": seed,
                                "workspace": "/app", "upload_max": 1 << 16},
                               state_dir=tmp_path / "state", agents=[], secrets=[])
    await repo.start()
    base = {"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    gw = Gateway({"port": 0}, state_dir=tmp_path / "gateway", agents=[], secrets=[])
    gw.git = repo
    await gw.start()
    env = gw.bind("agent-001")["env"]
    url, token = env["LEGION_LOCAL_REPO_URL"], env["LEGION_LOCAL_REPO_TOKEN"]
    assert url == f"{gw.url}/git/repo.git"

    async def git(*args, cwd=tmp_path, token=token):
        process = await asyncio.create_subprocess_exec(
            "git", *args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**base, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
                 "GIT_CONFIG_KEY_0": "http.extraHeader",
                 "GIT_CONFIG_VALUE_0": f"X-World-Token: {token}", "GIT_AUTHOR_NAME": "a",
                 "GIT_AUTHOR_EMAIL": "a@a", "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@a"})
        out, _ = await process.communicate()
        return process.returncode, out.decode()

    try:
        assert (await git("clone", "-q", url, "one"))[0] == 0
        one, two = tmp_path / "one", tmp_path / "two"
        (one / "f").write_text("1")
        await git("add", "f", cwd=one)
        await git("commit", "-qm", "one", cwd=one)
        assert (await git("push", "-q", "origin", "HEAD:main", cwd=one))[0] == 0
        assert (await git("clone", "-q", url, "two"))[0] == 0
        assert (two / "f").read_text() == "1"
        await git("commit", "-q", "--allow-empty", "-m", "two", cwd=two)
        assert (await git("push", "-q", "origin", "HEAD:main", cwd=two))[0] == 0
        assert (await git("fetch", "-q", cwd=one))[0] == 0
        await git("commit", "-q", "--amend", "-m", "rewritten", cwd=one)
        code, out = await git("push", "-q", "-f", "origin", "HEAD:main", cwd=one)
        assert code and "only fast-forward updates" in out
        log = (tmp_path / "state" / "pushes.jsonl").read_text().splitlines()
        assert [(p["agent"], p["accepted"]) for p in map(json.loads, log)] == [
            ("agent-001", True), ("agent-001", True), ("agent-001", False)]
        assert (await git("ls-remote", url, token="wrong"))[0]
        monkeypatch.setattr(gateway_module, "GIT_TIMEOUT", 1)  # a hung hook: killed, slot freed
        hook_file = Path(repo.hooks) / "pre-receive"
        policy = hook_file.read_text()
        hook_file.write_text(f"#!/bin/sh\necho $$ > {tmp_path / 'slow'}\nexec sleep 30\n")
        await git("commit", "-q", "--allow-empty", "-m", "three", cwd=two)
        assert (await asyncio.wait_for(git("push", "-q", "origin", "HEAD:main", cwd=two), 10))[0]
        assert gw.inflight["agent-001"] == 0
        hook = Path(f"/proc/{(tmp_path / 'slow').read_text().strip()}/stat")
        await until(lambda: not hook.exists() or hook.read_text().split()[2] == "Z")
        monkeypatch.setattr(gateway_module, "GIT_TIMEOUT", 120)
        hook_file.write_text(policy)  # the repository takes pushes again after the kill
        assert (await git("push", "-q", "origin", "HEAD:main", cwd=two))[0] == 0
        async with httpx.AsyncClient(base_url=gw.url, timeout=5) as client:
            auth = {"X-World-Token": token}
            refs = "/git/repo.git/info/refs?service=git-upload-pack"
            assert (await client.get(refs)).status_code == 401
            assert (await client.get(refs, headers=auth)).status_code == 200
            for path in ("/git/repo.git/info/refs", "/git/repo.git/HEAD",
                         "/git/repo.git/objects/info/packs", "/git/other.git/info/refs"):
                assert (await client.get(path, headers=auth)).status_code == 404, path
            big = await client.post("/git/repo.git/git-receive-pack", content=b"0" * (1 << 17),
                                    headers=auth)
            assert big.status_code == 413
            # Git gzips a large fetch request: inflated here, under the same cap
            pack = "/git/repo.git/git-upload-pack"
            v2 = {**auth, "Content-Encoding": "gzip", "Git-Protocol": "version=2",
                  "Content-Type": "application/x-git-upload-pack-request"}
            refs = await client.post(pack, content=gzip.compress(b"0014command=ls-refs\n0000"),
                                     headers=v2)
            assert refs.status_code == 200 and b"refs/heads/main" in refs.content
            bomb = await client.post(pack, content=gzip.compress(b"0" * (1 << 17)), headers=v2)
            assert bomb.status_code == 413
        assert gw.inflight["agent-001"] == 0
    finally:
        await gw.stop()
        await repo.stop()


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
                       "act": {"method": "POST", "path": "/v1/action", "parameters": route,
                               "timeout_s": 300},
                       "refused": {"method": "POST", "path": "/v1/refuse"},
                       "submit": {"method": "POST", "path": "/v1/submit",
                                  "workspace": {"arg": "path", "skip": ["main"]},
                                  "parameters": {"type": "object",
                                                 "properties": {"path": {"type": "string"}}}}}}
    spec = {"naming": "consecutive-id", "agents": {"count": 2},
            "resources": {"world": {"transport": "gateway", "env": block}}}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return tmp_path / "spec.yaml", block


async def test_an_env_world_acts_as_each_agent_with_its_own_credential(
    tmp_path, monkeypatch, caplog, clone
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
        manifest = world.env.manifest()
        specs = {t["name"]: t for t in manifest["tools"]}
        assert specs["act"]["x-legion-timeout_s"] == 330 and "x-legion-timeout_s" not in specs["observe"]
        assert manifest["capabilities"] == ["workspace-upload-v1", "workspace-upload-v2"]
        assert specs["submit"]["x-legion-workspace"] == {"arg": "path", "skip": ["main"]}
        assert "x-legion-workspace" not in specs["act"]  # so act's body above had no workspace
        s = await asyncio.to_thread(call, "agent-001", "submit", {"path": str(clone)})
        assert s["body"]["path"] == str(clone) and set(s["body"]["workspace"]) == {"base_sha", "patch"}
        s = await asyncio.to_thread(call, "agent-001", "submit", {"path": "main"})
        assert s["body"] == {"path": "main"}  # skipped: no upload
        sent, bodies = [], []
        client = httpx.AsyncClient(base_url="http://up", timeout=30, transport=httpx.MockTransport(
            lambda r: sent.append(r.extensions["timeout"]) or bodies.append(r.content)
            or httpx.Response(200, json={})))
        for tool in ("act", "observe"):  # a workspace sent to a route without one is dropped
            await env_world.call(world.env, client, tool, {}, "c", [], {"base_sha": "x", "patch": "y"})
        assert [(t["connect"], t["read"]) for t in sent] == [(10, 300), (30, 30)]
        assert b"workspace" not in bodies[0] and bodies[1] == b""
        status, _, body = await world.call("agent-001", "POST", "/tools/act", {}, b"[]")
        assert status == 200 and json.loads(body)["ok"]  # not an object: no arguments, no crash
        for bad in ({"method": "GET", "path": "/x", "workspace": {"arg": "path"}, "query": ["path"],
                     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
                    {"method": "POST", "path": "/x", "workspace": {"arg": "path"}},
                    {"method": "POST", "path": "/x", "workspace": {"arg": "path"},
                     "parameters": {"type": "object", "properties": {
                         "path": {"type": "string"}, "workspace": {"type": "object"}}}}):
            with pytest.raises(ValueError, match="workspace"):
                env_world.Route.model_validate(bad)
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
    model, tmp_path, caplog, monkeypatch
):
    caplog.set_level(logging.DEBUG)
    gw, events, watching = await started(tmp_path)
    # the Trial's URL as a podman container reaches the model; the gateway calls it as written
    agent = AgentConfig(name="pi", model_name=MODEL, base_url="http://host.containers.internal:9/v1",
                        model_api_key_name="HF_INFERENCE_TOKEN", env={"HF_INFERENCE_TOKEN": KEY})
    try:
        gw.bind("agent-001")
        gw.route("agent-001", agent, KEY, {"X-HF-Bill-To": "ns"}, f"{model}/v1/")
        token = agent.env["HF_INFERENCE_TOKEN"]
        assert token != KEY and agent.base_url == f"{gw.url}/inference"
        headers = {"Authorization": f"Bearer {token}", "X-Legion-Agent": "agent-002"}
        ask = {"model": MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        answers = []
        async with httpx.AsyncClient(base_url=agent.base_url, headers=headers) as client:
            async with client.stream("POST", "/chat/completions", json=ask) as r:
                assert await asyncio.wait_for(anext(r.aiter_raw()), 5) == CHUNKS[0]
            # the agent went away mid-answer: the upstream call ends too, and its slot is free
            await until(lambda: gw.inferring["agent-001"] == 0)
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

            gw.inflight["agent-001"] = gateway_module.CALLS_MAX  # world and board: all taken
            r = await client.post("/chat/completions?stray=1", json={**ask, "stream": False})
            gw.inflight["agent-001"] = 0  # inference has calls in flight of its own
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
        relay, gw.inferring["agent-001"] = gateway_module.Relay(gw, "agent-001", done, True, 0.0), 1
        relay.last = TokenUsage(input=1)
        await relay.close()
        assert "agent-001 /inference/chat/completions: 200, 1 in, 0 out" in caplog.text
    finally:
        watching.cancel()
        await gw.stop()
    # a container's gateway (docker, podman): any free port at its host alias, even on an HF Job
    monkeypatch.setenv("JOB_ID", "j")
    gw = Gateway({"host": "host.containers.internal"}, state_dir=tmp_path, agents=[], secrets=[])
    await gw.start()
    try:
        port = int(gw.url.rsplit(":", 1)[1])
        assert gw.url == f"http://host.containers.internal:{port}" and port != gateway_module.PORT
        assert gw.bind("agent-001")["allowed_hosts"] == ["host.containers.internal"]
    finally:
        await gw.stop()
    # a sandbox's (e2b, hf-sandbox): the HF Job's exposed port (PORT; a free one stands in here)
    with socket.socket() as sock:
        sock.bind(("", 0))
        monkeypatch.setattr(gateway_module, "PORT", sock.getsockname()[1])
    gw = Gateway({}, state_dir=tmp_path, agents=[], secrets=[])
    await gw.start()
    try:
        assert gw.url == f"https://j--{gateway_module.PORT}.hf.jobs"
    finally:
        await gw.stop()


async def test_agent_header_names_the_tokens_agent_to_the_upstream(model, tmp_path):
    """With `agent_header`, every inference call carries X-Legion-Agent set to the token's agent, so
    an upstream (a capture proxy) can keep each agent's calls apart; an agent's own header is
    replaced, never passed. Off (the default), the upstream sees no agent name (the test above)."""
    gw = Gateway({"port": 0, "agent_header": True}, state_dir=tmp_path, agents=[], secrets=[])
    await gw.start()
    agent = AgentConfig(name="pi", model_name=MODEL, base_url=f"{model}/v1",
                        model_api_key_name="HF_INFERENCE_TOKEN", env={"HF_INFERENCE_TOKEN": KEY})
    try:
        gw.bind("agent-001")
        gw.route("agent-001", agent, KEY, {})
        headers = {"Authorization": f"Bearer {agent.env['HF_INFERENCE_TOKEN']}",
                   "X-Legion-Agent": "agent-002"}  # what the agent claims
        ask = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
        async with httpx.AsyncClient(base_url=agent.base_url, headers=headers) as client:
            r = await client.post("/chat/completions", json=ask)
        assert r.status_code == 200
        (seen,) = Model.seen
        assert seen["headers"]["X-Legion-Agent"] == "agent-001"
        assert seen["headers"]["Authorization"] == f"Bearer {KEY}"
    finally:
        await gw.stop()


@pytest.mark.parametrize("harness, api, key_env, upstream, path", [
    ("codex", "openai_responses", "OPENAI_API_KEY", "/v1", "/responses?stray=1"),
    ("claude-code", "anthropic_messages", "ANTHROPIC_API_KEY", "", "/v1/messages?beta=true"),
    ("antigravity", "google_generate_content", "GEMINI_API_KEY", "",
     f"/v1beta/models/{MODEL}:streamGenerateContent?alt=sse&stray=1"),
])
async def test_codex_claude_code_and_antigravity_go_through_the_gateway(
        model, tmp_path, caplog, harness, api, key_env, upstream, path):
    """Each harness's own API to the role's upstream, with the real key added as the provider
    takes it: the Trial holds only its gateway token, which it also sends as X-World-Token (the
    jobs proxy drops `Authorization`) or, Antigravity, as Gemini's `x-goog-api-key`, and its
    harness is set up to send it on every call."""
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
        elif harness == "antigravity":  # GOOGLE_GEMINI_BASE_URL and GEMINI_API_KEY in the Trial
            assert built.model_connection.execution_base_url == agent.base_url
            assert built._resolve_api_key() == token
            built._validate_base_url(agent.base_url)  # plain http: allowed by the opt-out
        else:
            assert built._resolve_auth_env()["ANTHROPIC_BASE_URL"] == agent.base_url
            assert agent.env["ANTHROPIC_CUSTOM_HEADERS"] == f"{TOKEN_HEADER}: {token}"
        ask = {"model": MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        # the upstream's path: only Claude Code's query goes on (Codex's, as Pi's, is dropped);
        # Gemini's stream is always asked for as SSE
        sent = {"codex": "/v1/responses", "claude-code": path,
                "antigravity": path.split("?")[0] + "?alt=sse"}[harness]
        gemini = harness == "antigravity"
        async with httpx.AsyncClient(base_url=agent.base_url, headers={
                "x-goog-api-key" if gemini else TOKEN_HEADER: token}) as client:
            r = await client.post(path, json=ask)
            assert r.status_code == 200
            assert r.text.count("data: ") == len(NATIVE[sent.split("?")[0]])  # all of it
            (seen,) = Model.seen
            assert seen["path"] == sent
            if harness == "codex":
                assert seen["headers"]["Authorization"] == f"Bearer {KEY}"
            elif gemini:
                assert seen["headers"]["x-goog-api-key"] == KEY
                assert "Authorization" not in seen["headers"] and "model" not in seen["body"]
            else:
                assert seen["headers"]["x-api-key"] == KEY and "Authorization" not in seen["headers"]
                assert seen["headers"]["anthropic-version"] == "2023-06-01"
            assert "stream_options" not in seen["body"]
            assert events == [("agent-001", "usage", {
                "input": 1007 if gemini else 1000, "output": 100, "cache_read": 500,
                "cache_write": 20 if harness == "claude-code" else 0,
                "reasoning": 0 if harness == "claude-code" else 40})]
            if gemini:  # not streamed: one answer, its usage the same
                r = await client.post(f"/v1beta/models/{MODEL}:generateContent", json={"contents": []})
                assert r.json()["usageMetadata"]["thoughtsTokenCount"] == 40
                assert Model.seen[-1]["path"] == f"/v1beta/models/{MODEL}:generateContent"
                assert events[-1] == events[0]
            elif harness == "codex":  # a call cut short (incomplete) or failed is billed too
                for kind in ("response.incomplete", "response.failed"):
                    assert gateway_module.api_usage(api, {"type": kind, "response": {"usage": {
                        "input_tokens": 9, "output_tokens": 2}}}) == TokenUsage(input=9, output=2)
            else:  # a null field in message_delta keeps the value that came before
                assert gateway_module.api_usage(api, {"type": "message_delta", "usage": {
                    "input_tokens": None, "output_tokens": 7}}, TokenUsage(
                        input=1000, cache_read=500)) == TokenUsage(input=1000, cache_read=500,
                                                                   output=7)
            other = path.replace(MODEL, "other")  # Gemini's model is in the path
            assert (await client.post(other, json={**ask, "model": "other"})).status_code == 403
            assert (await client.post("/chat/completions", json=ask)).status_code == 404
            assert (await client.post(f"/v1beta/models/{MODEL}:countTokens", json=ask)
                    ).status_code == 404
            assert (await client.post(path, json=ask, headers={TOKEN_HEADER: "x"})).status_code == 401
            gw.capped = lambda name: name == "agent-001"
            assert (await client.post(path, json=ask)).status_code == 402
        calls = 2 if gemini else 1  # refusals never reach the model
        assert len(Model.seen) == calls and len(events) == calls
        assert KEY not in caplog.text
    finally:
        watching.cancel()
        await gw.stop()
