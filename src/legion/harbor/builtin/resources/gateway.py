"""The worker's gateway (docs/world.md "Gateway"): an agent's sandbox (e2b, hf-sandbox) or container
(docker, podman) calls it instead of holding service keys. On an HF Job it listens on a port of
the worker job, which the controller exposes publicly (`https://<JOB_ID>--<port>.hf.jobs`);
elsewhere on any free port, which containers reach at their host alias (`host`, set per backend
by legion.harbor.resources.for_backend).

- Each Trial gets a random token at `bind`, its only credential; the Trial's end (`end`), the
  next bind and `remove` revoke it. The gateway names the agent itself, never trusting its
  headers. The token comes as `X-World-Token`, Gemini's `x-goog-api-key` (or a bearer): the jobs
  proxy drops `Authorization`.
- `POST /inference/chat/completions`, `/inference/responses` (Codex), `/inference/v1/messages`
  (Claude Code), `/inference/v1beta/models/<model>:generateContent` or `:streamGenerateContent`
  (Antigravity): the one of the agent's API (its `inference.api_format`), to the agent's own
  upstream (`route`: what the Trial would have called) with the real key added as that API takes
  it, only for the agent's model; with `agent_header`, also `X-Legion-Agent`, the token's agent.
  The answer streams through as it arrives; each call's usage
  (Chat Completions: forced on with `stream_options.include_usage`; Responses: its
  `response.completed`; Messages: `message_start` and `message_delta`; Gemini: its last
  `usageMetadata`, streamed as SSE, forced with `alt=sse`) is emitted as a `usage`
  event (`watch`), which the worker counts as the agent's, live.
  Once the agent reaches its current per-agent budget (`capped`, the worker's), 402,
  except in its final round.
- `GET /world/manifest`, `POST /world/tools/<name>`: to resources.world (transport gateway),
  which adds the world secret and the agent's name after the socket proxy's checks, or for an
  env world (`env`) calls the env's upstream with the agent's own credential.
- `/board/v1/...`: to resources.message_board (transport gateway), whose `forward` makes the rule
  proxy's checks (its routes, the comms rules) and adds the agent's board token and a private
  Space's gate token. The agent's board client sends its gateway token as `X-World-Token`
  (`MSGBOARD_TOKEN_HEADER`).
- `/git/repo.git/...`, Git's smart HTTP only (`info/refs?service=...`, `git-upload-pack`,
  `git-receive-pack`): to the repository of `git` (resources.local_repo, set by the worker:
  `repository`, `hooks`, `upload_max`, `git_env()`) through `git http-backend`, with the agent's
  name as REMOTE_USER for its hooks. Each call is killed after GIT_TIMEOUT; the answer streams.
  The agent gets LEGION_LOCAL_REPO_URL and LEGION_LOCAL_REPO_TOKEN (sent as `X-World-Token`).
Every other path is 404, a call without a live token 401, a call past CALLS_MAX in flight 429
(inference has its own; world, board and git calls share one). One log line per call; refusals at
WARNING. `export` writes each agent's calls and tokens.
"""

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import urlsplit

import httpx
import uvicorn
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from legion.harbor.results import write_json
from legion.models import TokenUsage
from legion.world.protocol import AGENT_HEADER, TOKEN_HEADER

PORT = 8790
CALLS_MAX = 8  # inference calls, and world, board and git calls, one agent has in flight; more: 429
INFERENCE_MAX = 16 << 20  # a chat request's body; a world call's is resources.world's cap
GIT_TIMEOUT = 120  # s for one git call, its answer included; then its process is killed
GIT_ROUTES = {("GET", "/info/refs"), ("POST", "/git-upload-pack"), ("POST", "/git-receive-pack")}
GIT_SERVICES = ("service=git-upload-pack", "service=git-receive-pack")
FORWARD_IN = ("content-type", "accept", "anthropic-version", "anthropic-beta")
# `inference.api_format` -> its path, under /inference here and after the upstream's URL
APIS = {"openai_chat_completions": "/chat/completions", "openai_responses": "/responses",
        "anthropic_messages": "/v1/messages", "google_generate_content": "/v1beta/models/"}
GEMINI = APIS["google_generate_content"]  # then `<model>:<method>`, the model in the path
GEMINI_METHODS = ("generateContent", "streamGenerateContent")
ANTHROPIC_VERSION = "2023-06-01"
FORWARD_OUT = ("content-type", "retry-after")
log = logging.getLogger("legion.gateway")


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # None: PORT on an HF Job (the port the controller exposes), any free port elsewhere
    port: int | None = Field(default=None, ge=0, le=65535)
    host: str | None = None  # the name containers reach this machine by (resources.for_backend)
    # Name the caller to its model upstream: `X-Legion-Agent` on every inference call, set from the
    # token (never the agent's own header), so an upstream can key sessions per agent (a capture
    # proxy recording each agent's tokens for training). Off: upstreams learn no agent names.
    agent_header: bool = False


@dataclass
class Upstream:
    url: str
    key: str
    model: str
    headers: dict
    api: str = "openai_chat_completions"


class Server(uvicorn.Server):
    def capture_signals(self):  # the worker's own SIGTERM handling stays
        return contextlib.nullcontext()


def usage(u):
    """One call's usage as Pi counts it (pi-ai parseChunkUsage): `input` without cached tokens,
    reasoning inside `output`."""
    details = u.get("prompt_tokens_details") or {}
    read = next((v for v in (details.get("cached_tokens"), u.get("prompt_cache_hit_tokens"),
                             u.get("cached_tokens")) if v is not None), 0)
    write = details.get("cache_write_tokens") or 0
    return TokenUsage(input=max(0, (u.get("prompt_tokens") or 0) - read - write),
                      output=u.get("completion_tokens") or 0, cache_read=read, cache_write=write,
                      reasoning=(u.get("completion_tokens_details") or {}).get("reasoning_tokens")
                      or 0)


def _chunk_usage(data):
    """The usage in one answer or stream chunk, if any (some servers put it in the choice)."""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices") or [{}]
    u = data.get("usage") or (choices[0].get("usage") if isinstance(choices[0], dict) else None)
    return u if isinstance(u, dict) else None


def api_usage(api, data, last=None):
    """The usage one answer or stream event of `api` reports, as Pi counts it, or None. Messages
    streams it in parts (`message_start`, then `message_delta`): `last` is what came before."""
    if not isinstance(data, dict):
        return None
    if api == "openai_responses":  # input_tokens holds the cached ones
        # any terminal event (completed, incomplete, failed) is billed; the others carry null
        answer = data.get("response", data)
        u = answer.get("usage") if isinstance(answer, dict) else None
        if not isinstance(u, dict):
            return None
        read = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
        return TokenUsage(input=max(0, (u.get("input_tokens") or 0) - read), cache_read=read,
                          output=u.get("output_tokens") or 0,
                          reasoning=(u.get("output_tokens_details") or {}).get("reasoning_tokens")
                          or 0)
    if api == "anthropic_messages":  # input_tokens leaves the cache reads and writes out
        u = (data.get("message") or {}).get("usage") if data.get("type") == "message_start" \
            else data.get("usage")
        if not isinstance(u, dict):
            return None
        last = last or TokenUsage()

        def kept(key, before):  # a missing or null field keeps what came before
            return before if u.get(key) is None else u[key]

        return TokenUsage(input=kept("input_tokens", last.input),
                          cache_read=kept("cache_read_input_tokens", last.cache_read),
                          cache_write=kept("cache_creation_input_tokens", last.cache_write),
                          output=kept("output_tokens", last.output))
    if api == "google_generate_content":  # the prompt holds the cached; thinking billed as output
        u = data.get("usageMetadata")
        if not isinstance(u, dict):
            return None
        read, thoughts = u.get("cachedContentTokenCount") or 0, u.get("thoughtsTokenCount") or 0
        return TokenUsage(input=max(0, (u.get("promptTokenCount") or 0) - read
                                    + (u.get("toolUsePromptTokenCount") or 0)),
                          cache_read=read, output=(u.get("candidatesTokenCount") or 0) + thoughts,
                          reasoning=thoughts)
    u = _chunk_usage(data)
    return usage(u) if u else None


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")  # NaN, Infinity: json.loads takes them otherwise


async def _body(request, limit):
    """The request body, or None past `limit` bytes (refused before reading when declared)."""
    try:
        if int(request.headers.get("content-length") or 0) > limit:
            return None
    except ValueError:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return None
    return bytes(body)


async def _feed(process, body):
    with contextlib.suppress(ConnectionError):  # the backend answered without reading it all
        process.stdin.write(body)
        await process.stdin.drain()
        process.stdin.close()


async def _end(process):
    """Kill a git call's process group (one that finished leaves none) and reap it."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


def _tool_error(content):
    """A World API tool's error code (`{"ok": false, "error": {"code"}}`, sent as a 200), or None.
    Only the code is logged: the message may quote the upstream."""
    try:
        body = json.loads(content)
    except ValueError:
        return None
    if isinstance(body, dict) and body.get("ok") is False and isinstance(body.get("error"), dict):
        return str(body["error"].get("code"))
    return None


class Resource:
    def __init__(self, options, *, state_dir, agents, secrets):
        self.options = Options.model_validate(options or {})
        self.secrets = secrets
        # resources.world and resources.message_board, set by the worker (legion.worker.harbor)
        self.world = self.board = self.git = None
        self.capped = lambda name: False  # the worker's: the agent's cost reached its cap
        self.emit = None  # watch()'s
        self.tokens, self.names, self.upstreams = {}, {}, {}  # name -> token, token -> name
        self.inflight, self.inferring = Counter(), Counter()  # world and board; inference
        self.totals = {}  # name -> {"calls", "tokens"}
        self.metadata, self.url = {}, None
        self.client = self.server = self.task = None
        # The board's calls block (a long-poll: 25 s), so they get their own threads, never the
        # worker's default pool that sandbox calls share. Enough for every agent of the type
        # (`agents`) to hold CALLS_MAX at once; threads start only when used.
        self.board_pool = ThreadPoolExecutor(CALLS_MAX * max(len(agents), 1),
                                             thread_name_prefix="gateway-board")

    async def start(self):
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(1800, connect=10))
        # an HF Job's exposed port, as sandboxes reach it; a container reaches its host alias
        job = None if self.options.host else os.environ.get("JOB_ID")
        port = self.options.port if self.options.port is not None else PORT if job else 0
        self.server = Server(uvicorn.Config(self.app, host="0.0.0.0", port=port,
                                            interface="asgi3", lifespan="off", log_level="warning",
                                            timeout_graceful_shutdown=5))
        self.task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            if self.task.done():
                self.task.result()
                raise RuntimeError(f"the gateway did not start on port {port}")
            await asyncio.sleep(0.02)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = (f"https://{job}--{port}.hf.jobs" if job
                    else f"http://{self.options.host or '127.0.0.1'}:{port}")
        self.metadata = {"url": self.url}
        print(f"Gateway: {self.url}", flush=True)

    def bind(self, name):
        """A new token for the agent's new Trial; its last Trial's stops working."""
        self.names.pop(self.tokens.get(name), None)
        token = self.tokens[name] = token_urlsafe(32)
        self.names[token] = name
        self.secrets.append(token)
        env = {}
        if self.world is not None and self.world.options.transport == "gateway":
            env = {"WORLD_URL": f"{self.url}/world", "WORLD_AGENT": name, "WORLD_TOKEN": token}
        if self.board is not None and self.board.options.transport == "gateway":
            env |= {"MSGBOARD_URL": f"{self.url}/board", "MSGBOARD_TOKEN": token,
                    "MSGBOARD_TOKEN_HEADER": TOKEN_HEADER}
        if self.git is not None:
            env |= {"LEGION_LOCAL_REPO_URL": f"{self.url}/git/repo.git",
                    "LEGION_LOCAL_REPO_TOKEN": token}
        return {"env": env, "allowed_hosts": [urlsplit(self.url).hostname],
                "metadata": {"agent": name}}

    def route(self, name, agent, key, headers, url=None):
        """The agent's inference through here: keep its upstream (`agent`, its Trial's Harbor
        AgentConfig after the bind, and `key`) and give the Trial this URL and its token in place
        of the key. `headers`: the upstream's own (the router's bill-to). `url`: the upstream as
        this machine reaches it, when the Trial's differs (podman's host alias for localhost)."""
        api = getattr(agent.model_api_format, "value", agent.model_api_format)
        self.upstreams[name] = Upstream((url or agent.base_url).rstrip("/"), key, agent.model_name,
                                        dict(headers), api or "openai_chat_completions")
        agent.env[agent.model_api_key_name] = self.tokens[name]
        agent.base_url = f"{self.url}/inference"

    def end(self, token):
        """A Trial ended: its token stops working (its sandbox may outlive it)."""
        if (name := self.names.pop(token, None)) is not None and self.tokens.get(name) == token:
            del self.tokens[name]

    async def remove(self, names):
        for name in names:
            self.names.pop(self.tokens.pop(name, None), None)
            self.upstreams.pop(name, None)

    async def watch(self, emit):
        self.emit = emit
        await asyncio.Event().wait()

    async def wait(self):
        await asyncio.shield(self.task)

    async def export(self, directory):
        write_json(directory / "usage.json", self.totals)
        return {"usage": "usage.json"}

    async def stop(self):
        if self.server is not None:
            self.server.should_exit = True
            await asyncio.gather(self.task, return_exceptions=True)
        if self.client is not None:
            await self.client.aclose()
        self.board_pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ calls
    async def app(self, scope, receive, send):
        if scope["type"] != "http":
            return
        response = await self._handle(Request(scope, receive), time.monotonic())
        try:
            await response(scope, receive, send)
        finally:
            if isinstance(response, Relay | GitCall):
                await response.close()

    def _refuse(self, name, path, status, why):
        log.warning("gateway %s %s: %d %s", name or "-", path, status, why)
        return JSONResponse({"error": {"message": why, "code": status}}, status,
                            headers={"Retry-After": "1"} if status == 429 else None)

    async def _handle(self, request, started):
        scope = request.scope
        path = (scope.get("raw_path") or scope["path"].encode()).decode("latin-1")
        token = (request.headers.get(TOKEN_HEADER) or request.headers.get("x-goog-api-key")
                 or request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        name = self.names.get(token) if token else None
        if name is None:
            return self._refuse(None, path, 401, "no valid gateway token")
        api_path = path.split("?")[0].removeprefix("/inference")
        inference = request.method == "POST" and (api_path in APIS.values()
                                                  or api_path.startswith(GEMINI))
        world = (path.startswith("/world/") and self.world is not None
                 and self.world.options.transport == "gateway")
        board = (path.startswith("/board/") and self.board is not None
                 and self.board.options.transport == "gateway")
        query = scope.get("query_string", b"").decode("latin-1")
        rest = path.removeprefix("/git/repo.git")
        git = (self.git is not None and path.startswith("/git/repo.git/")
               and (request.method, rest) in GIT_ROUTES
               and (query in GIT_SERVICES if rest == "/info/refs" else not query))
        if not (inference or world or board or git):
            return self._refuse(name, path, 404, "not a gateway route")
        calls = self.inferring if inference else self.inflight
        if calls[name] >= CALLS_MAX:
            return self._refuse(name, path, 429, f"more than {CALLS_MAX} calls in flight")
        calls[name] += 1
        relay = None
        try:
            body = await _body(request, self.world.upload_max if world
                               else self.board.upload_max if board
                               else self.git.upload_max if git else INFERENCE_MAX)
            if git and request.headers.get("content-encoding") in ("gzip", "x-gzip"):
                try:  # inflated here, under the same cap: http-backend would inflate it uncapped
                    body = await asyncio.to_thread(zlib.decompressobj(31).decompress, body,
                                                   self.git.upload_max + 1)
                except zlib.error:
                    return self._refuse(name, path, 400, "not a gzip body")
                if len(body) > self.git.upload_max:
                    body = None
            if body is None:
                return self._refuse(name, path, 413, "request body too large")
            if git:
                relay = await self._git(name, request, path, rest, query, body, started)
                return relay
            if world or board:
                route = path.removeprefix("/world" if world else "/board") + (
                    f"?{query}" if query else "")
                status, headers, content = await (
                    self.world.call(name, request.method, route, request.headers, body) if world
                    else asyncio.get_running_loop().run_in_executor(
                        self.board_pool, self.board.forward, name, request.method, route,
                        request.headers, body))
                error = _tool_error(content) if status == 200 else None
                (log.info if status < 400 and not error else log.warning)(
                    "gateway %s %s: %d%s, %.0f ms", name, path, status,
                    f" {error}" if error else "", (time.monotonic() - started) * 1000)
                return Response(content, status, headers=headers)
            relay = await self._inference(name, request, body, started)
            return relay
        finally:
            if not isinstance(relay, Relay | GitCall):
                calls[name] -= 1

    async def _git(self, name, request, path, route, query, body, started):
        """One smart-HTTP call through `git http-backend` (CGI): its headers here, then the rest
        streams (GitCall)."""
        repository = Path(self.git.repository)
        env = {**self.git.git_env(), "GIT_PROJECT_ROOT": str(repository.parent),
               "GIT_HTTP_EXPORT_ALL": "1", "PATH_INFO": f"/{repository.name}{route}",
               "QUERY_STRING": query, "REQUEST_METHOD": request.method,
               "CONTENT_TYPE": request.headers.get("content-type", ""),
               "CONTENT_LENGTH": str(len(body)), "REMOTE_USER": name}
        if "git-protocol" in request.headers:
            env["GIT_PROTOCOL"] = request.headers["git-protocol"]
        process = await asyncio.create_subprocess_exec(
            "git", "-c", f"core.hooksPath={self.git.hooks}", "http-backend", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            start_new_session=True)  # its own group: a kill also ends receive-pack and the hooks
        feed = asyncio.create_task(_feed(process, body))
        status, headers, line, call = 200, {}, b"", None
        try:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout_at(started + GIT_TIMEOUT):
                    while (line := await process.stdout.readline()).strip():  # the CGI headers
                        key, _, value = line.decode("latin-1").partition(":")
                        if key.lower() == "status":
                            status = int(value.split()[0])
                        else:
                            headers[key.strip()] = value.strip()
            if line:
                call = GitCall(self, name, process, feed, status, headers, path, started)
                return call
            return self._refuse(name, path, 502, "git http-backend gave no answer")
        finally:
            if call is None:  # it ended, timed out or was cancelled before its headers
                feed.cancel()
                await _end(process)

    async def _inference(self, name, request, body, started):
        path = request.scope["path"]  # without the query (Claude Code's `?beta=true`)
        query = request.scope.get("query_string", b"").decode("latin-1")
        up = self.upstreams.get(name)
        if up is None:
            return self._refuse(name, path, 403, "no inference route for this agent")
        gemini = up.api == "google_generate_content"
        model, _, method = path.removeprefix(f"/inference{GEMINI}").rpartition(":")
        known = method in GEMINI_METHODS if gemini else path == f"/inference{APIS[up.api]}"
        if not known:
            return self._refuse(name, path, 404, f"the agent's API is {up.api}")
        if self.capped(name):
            return self._refuse(name, path, 402, "the agent's budget is used up")
        try:
            payload = json.loads(body, parse_constant=_no_constant)
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            return self._refuse(name, path, 400, "the body is not a JSON object")
        if (model if gemini else payload.get("model")) != up.model:
            return self._refuse(name, path, 403, f"model must be {up.model}")
        stream = method == "streamGenerateContent" if gemini else bool(payload.get("stream"))
        if stream and up.api == "openai_chat_completions":  # usage on the last chunk, also
            payload["stream_options"] = {**(payload.get("stream_options") or {}),  # unasked
                                         "include_usage": True}
        headers = {k: v for k, v in request.headers.items() if k in FORWARD_IN} | up.headers
        if self.options.agent_header:  # the token's agent: an agent's own header never passes
            headers[AGENT_HEADER] = name
        if up.api == "anthropic_messages":  # Anthropic's own key header
            headers |= {"x-api-key": up.key,
                        "anthropic-version": headers.get("anthropic-version", ANTHROPIC_VERSION)}
        elif gemini:
            headers["x-goog-api-key"] = up.key
            payload.pop("model", None)  # the path's model, checked, is the only one it gets
        else:
            headers["Authorization"] = f"Bearer {up.key}"
        # only Claude Code's Messages calls need their query (`?beta=true`)
        url = f"{up.url}{APIS[up.api]}" + (
            f"?{query}" if query and up.api == "anthropic_messages" else "")
        if gemini:  # its stream is SSE only when asked (`alt=sse`), which the usage needs
            url = f"{up.url}{GEMINI}{up.model}:{method}" + ("?alt=sse" if stream else "")
        try:
            r = await self.client.send(self.client.build_request(
                "POST", url, json=payload, headers=headers), stream=True)
        except httpx.HTTPError as exc:
            return self._refuse(name, path, 502, f"upstream unreachable ({type(exc).__name__})")
        return Relay(self, name, r, stream, started, up.api, path)

    def _count(self, name, used, status, started, path="/inference/chat/completions"):
        """One inference call's end: its usage to the agent's counters (emit) and the totals."""
        total = self.totals.setdefault(name, {"calls": 0, "tokens": TokenUsage().model_dump()})
        total["calls"] += 1
        if used is not None and used != TokenUsage():
            total["tokens"] = (TokenUsage(**total["tokens"]) + used).model_dump()
            if self.emit is not None:
                self.emit(name, "usage", used.model_dump())
        tokens = (f"{used.input + used.cache_read} in, {used.output} out" if used is not None
                  else "no usage")
        (log.info if isinstance(status, int) and status < 400 else log.warning)(
            "gateway %s %s: %s, %s, %.0f ms", name, path, status, tokens,
            (time.monotonic() - started) * 1000)


class Relay(StreamingResponse):
    """An upstream answer, sent on as it arrives. Its usage is counted before the body ends (the
    agent's turn may end on it). `close` (the app's, always) ends the upstream call too, so a
    client that goes away stops the generation; its usage is then unknown. A stream whose usage
    arrived was answered in full (usage comes on its last chunk): a client that hangs up after
    it, before `[DONE]`, is not a broken-off call. Gemini reports usage on every chunk: a hang-up
    mid-stream counts the usage so far and is logged as answered."""

    def __init__(self, gateway, name, response, stream, started,
                 api="openai_chat_completions", path="/inference/chat/completions"):
        self.gateway, self.name, self.r, self.stream, self.started = (
            gateway, name, response, stream, started)
        self.api, self.path = api, path
        self.last, self.done, self.closed = None, False, False
        super().__init__(self.relay(), response.status_code,
                         {k: response.headers[k] for k in FORWARD_OUT if k in response.headers})

    async def relay(self):
        buf = b""
        async for chunk in self.r.aiter_bytes():
            buf += chunk
            if self.stream:  # SSE: parse whole `data:` lines on the side
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                        self.last = self._usage(line[5:]) or self.last
            yield chunk
        if not self.stream:
            self.last = self._usage(buf)
        self.done = True
        await self.close()

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.gateway.inferring[self.name] -= 1
        answered = self.done or (self.stream and self.last is not None)
        self.gateway._count(self.name, self.last, self.status_code if answered else "broken off",
                            self.started, self.path)
        await self.r.aclose()

    def _usage(self, data):
        try:
            return api_usage(self.api, json.loads(data), self.last)
        except (ValueError, TypeError):  # not JSON, or not numbers: no usage from it
            return None


class GitCall(StreamingResponse):
    """A git call's answer as `git http-backend` writes it, until GIT_TIMEOUT. `close` (the
    app's, always) kills the process if it still runs, frees the agent's slot and logs the call."""

    def __init__(self, gateway, name, process, feed, status, headers, path, started):
        self.gateway, self.name, self.process, self.feed = gateway, name, process, feed
        self.path, self.started, self.closed, self.timed_out = path, started, False, False
        super().__init__(self.relay(), status, headers)

    async def relay(self):
        try:
            async with asyncio.timeout_at(self.started + GIT_TIMEOUT):
                while chunk := await self.process.stdout.read(1 << 16):
                    yield chunk
        except TimeoutError:
            self.timed_out = True  # the client sees a cut answer, which Git reports
        await self.close()

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.gateway.inflight[self.name] -= 1
        self.feed.cancel()
        await _end(self.process)
        failed = self.timed_out or self.status_code >= 400
        (log.warning if failed else log.info)(
            "gateway %s %s: %d%s, %.0f ms", self.name, self.path, self.status_code,
            " timed out" if self.timed_out else "", (time.monotonic() - self.started) * 1000)
