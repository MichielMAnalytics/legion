"""legion's turn server: a Harbor installed agent (Pi, Codex, Claude Code, Antigravity) inside one long-lived
Trial, one native CLI call per prompt.

A HarborAdapter (legion.worker.adapters.harbor) selects it through AgentConfig(import_path=the
harness's `agent`, legion.harbor.config.HARNESSES) and sets `channel` after Trial.create.

run(): put back the agent's saved sessions if the channel says so, signal ready, then one turn
per prompt: turn 1 is Harbor's instruction plus the prompt, later turns Harbor's native resume
(`pi --continue`, `codex exec resume --last`, `claude --continue`, `agy --continue`). Prompts queued during a turn
are joined into the next one. After each turn the turn's messages and token usage (from the
harness's own output of that call: `read_turn`) go back as legion events, and the session files
are copied to the channel's `home`, where legion's BucketSync pushes them. Harbor writes the
Trial's trajectory when run() returns. While idle it probes the environment every PROBE seconds;
a failed probe ends the Trial with an error.
run() returns when the channel closes, after `trial_seconds` (queued prompts wait for the next
Trial), after MAX_ERRORS failed turns in a row (rate-limited ones do not count), or when the
first turn on restored sessions fails without a model error; the Trial then runs its
verifier. That first failure, or MAX_ERRORS with none working on the restored sessions, sets
`restore_error`: the next start begins a fresh session. The worker's loop engine and
controller do loops, steering, budgets and stops.

Each harness adds only its hooks: where its sessions live (SESSIONS, SESSION_GLOB), its turn's
output file (OUTPUT), what its command line contains (PROCESS, for kill) and `read_turn`.
"""

import asyncio
import json
import os
import re
import shlex
import shutil
import stat
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from harbor.agents.installed.antigravity_cli import AntigravityCli
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.models.agent.context import AgentContext
from harbor.utils.trajectory_utils import load_model_usage_from_trajectory

from legion.latency import CODEX_ROLLOUT, MISSING_SESSIONS
from legion.models import DEFAULT_PI_MAX_TOKENS, OUTPUT_MARGIN_TOKENS, TokenUsage
from legion.worker.adapters.base import AdapterEvent, pi_tokens, transient_error
from legion.world.protocol import TOKEN_HEADER

from .harnesses.pi import (
    COMPACTION_BUDGET_EVENT,
    OUTPUT_BUDGET_EXTENSION_PATH,
    PI_CONFIG_DIR,
    ImagePi,
    build_output_budget_extension,
    pi_output_capped,
    terminal_pi_error,
)
from .results import open_agent_file, read_agent_text, safe_error
from .workspace_snapshots import WorkspaceSnapshots

PROBE = 60  # seconds between idle probes (`exec true`); also hf-sandbox activity
MAX_ERRORS = 3  # failed turns in a row before the Trial ends
SYNC = 600  # seconds between session downloads when /logs/agent is not mounted (hf-sandbox)
PULL_WAIT = 15  # seconds pull_sessions() may take
SESSION_CAP = 1 << 30  # bytes of one session file kept or converted on the host
STOP_GRACE = 30  # seconds stop() waits for a killed turn to report
# a harness's own error that came from the model's API (an HTTP status, an API error, an SDK's
# connection error), not a local failure
API_ERROR = re.compile(r"\b[45]\d\d\b|\bapi|rate.?limit|overloaded|auth|connection",
                       re.IGNORECASE)


def kill_command(process: str) -> str:
    """Ends the turn's CLI and its tool processes without procps (absent from slim images):
    command lines containing `process` and their descendants (parent pids from /proc/*/stat,
    read before any kill so none is reparented first). `[x]` keeps this shell's own command line
    from matching; it fails when nothing matched."""
    return (
        "k=' '; t=; for d in /proc/[0-9]*; do p=${d#/proc/}; "
        "read -r s 2>/dev/null < $d/stat || continue; s=${s##*) }; set -- $s; t=\"$t $p:$2\"; "
        "case \"$(tr '\\0' ' ' 2>/dev/null < $d/cmdline)\" in "
        f"*[{process[0]}]'{process[1:]}'*) k=\"$k$p \";; esac; "
        "done; [ \"$k\" != ' ' ] || exit 1; n=0; while [ $n != ${#k} ]; do n=${#k}; "
        "for e in $t; do case \"$k\" in *\" ${e%:*} \"*) ;; *\" ${e#*:} \"*) k=\"$k${e%:*} \";; esac; "
        "done; done; kill $k 2>/dev/null; true"
    )



@dataclass
class Channel:
    """Between a HarborAdapter and the turn server of its Trial."""

    emit: Callable[[AdapterEvent], None]
    prompts: asyncio.Queue  # one str per prompt; None ends run()
    home: Path  # session files are copied to home/sessions after each turn
    model: str  # the model id legion prices the usage under
    trial_seconds: float  # run() returns once idle after this long
    max_turns: int | None = None  # Pi calls per turn (limits.agent_max_turns)
    restore: bool = False  # upload home/sessions before the first turn and --continue
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    restore_error: str | None = None
    # Pi's endpoint, written into its models.json at every turn (the adapter keeps them to the
    # live spec, so new `urls` reach a running Trial): the server's base URL as the container
    # reaches it, the context window it serves, the output cap and request headers (the router's
    # bill-to)
    base_url: str | None = None
    context_window: int | None = None
    max_tokens: int | None = None  # Pi's maxTokens (inference.max_tokens; None -> DEFAULT_PI_MAX_TOKENS)
    chat_template_kwargs: dict[str, bool | str] | None = None
    # Pi's samplingParams (resolved_model's temperature, top_p, top_k): sent on every request
    sampling: dict[str, float | int] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    metered: bool = False  # the gateway counts each call (resources.gateway): no turn usage
    # Remaining output budget for the loop or final round; None when its cap is unset.
    # Evaluated right before each turn starts.
    remaining_output_tokens: Callable[[], int | None] | None = None
    # Called when the turn server has taken every queued prompt for its next turn, right
    # before that turn's budget is read: the prompts sent so far are that turn's, later ones
    # the next turn's (the worker binds their prompt IDs and loop kind here).
    take: Callable[[], None] | None = None
    snapshots: WorkspaceSnapshots | None = None


def _events(path):
    """The JSON objects of a turn's JSON-lines output (none if it is missing)."""
    for line in (read_agent_text(path) or "").split("\n"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def read_turn(path, max_output_tokens: int | None = None):
    """(messages, usage) of one turn's pi.txt."""
    messages, usage = [], TokenUsage()
    reserved_compaction = 0
    accounted_failed_compactions = 0
    failed_compactions = 0
    for event in _events(path):
        kind = event.get("type")
        if kind == COMPACTION_BUDGET_EVENT:
            # Structured reservation emitted by Legion's output-budget extension when a
            # compaction call fails and Pi omits response.usage.
            reserved = int(event.get("reserved") or 0)
            if reserved > 0:
                reserved_compaction += reserved
                accounted_failed_compactions += 1
            continue
        if kind == "compaction_end":  # Pi's summary call counts too
            result_usage = (event.get("result") or {}).get("usage")
            if result_usage:
                usage += pi_tokens(result_usage)
            elif not event.get("aborted"):
                failed_compactions += 1
            continue
        if kind != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict):
            messages.append(message)
            if message.get("role") in ("assistant", "toolResult"):  # as Harbor counts them
                usage += pi_tokens(message.get("usage"))
    if reserved_compaction:
        usage += TokenUsage(output=reserved_compaction)
    if max_output_tokens is not None and failed_compactions > accounted_failed_compactions:
        # Fallback when a non-aborted compaction failed without a structured reservation line
        # (e.g. stdout-only capture): conservatively charge the remaining turn budget so
        # subsequent turns cannot exceed the hard cap.
        remainder = max(0, max_output_tokens - usage.output)
        if remainder:
            usage += TokenUsage(output=remainder)
    return messages, usage


def codex_turn(path):
    """(messages, usage, error, ended) of one `codex exec --json` call: its agent messages and
    tool items as legion's messages, `turn.completed` usage, a failure it did not recover from,
    and whether its turn completed."""
    messages, usage, error, ended = [], TokenUsage(), None, False
    for event in _events(path):
        kind, item = event.get("type"), event.get("item")
        if kind == "item.completed" and isinstance(item, dict):
            if item.get("type") == "agent_message":
                messages.append({"role": "assistant",
                                 "content": [{"type": "text", "text": item.get("text") or ""}]})
            elif item.get("type") not in ("reasoning", "todo_list"):  # a command, edit, tool
                messages.append({"role": "assistant", "content": [
                    {"type": "toolCall", "name": item.get("tool") or item.get("type")}]})
        elif kind == "turn.completed":
            u = event.get("usage") or {}
            cached = int(u.get("cached_input_tokens") or 0)  # inside input_tokens
            usage += TokenUsage(input=max(0, int(u.get("input_tokens") or 0) - cached),
                                cache_read=cached, output=int(u.get("output_tokens") or 0))
            error, ended = None, True  # reconnect notices before it were recovered
        elif kind == "turn.failed":
            error = str((event.get("error") or {}).get("message") or "Codex turn failed")
            ended = False
        elif kind == "error":
            error = str(event.get("message") or "Codex error")
            ended = False
    return messages, usage, error, ended


def claude_turn(path):
    """(messages, usage, error, ended) of one `claude --output-format=stream-json` call: its
    assistant messages (tool_use blocks as legion's toolCall), the `result` usage, its error,
    and whether it ended on its own (a turn limit too)."""
    messages, usage, error, ended = [], TokenUsage(), None, False
    for event in _events(path):
        message = event.get("message")
        if event.get("type") == "assistant" and isinstance(message, dict):
            messages.append({"role": "assistant", "content": [
                {"type": "toolCall", "name": b.get("name"), "arguments": b.get("input")}
                if b.get("type") == "tool_use" else b
                for b in message.get("content") or [] if isinstance(b, dict)]})
        elif event.get("type") == "result":
            u = event.get("usage") or {}
            usage += TokenUsage(input=int(u.get("input_tokens") or 0),
                                output=int(u.get("output_tokens") or 0),
                                cache_read=int(u.get("cache_read_input_tokens") or 0),
                                cache_write=int(u.get("cache_creation_input_tokens") or 0))
            # the turn limit (limits.agent_max_turns) ends a turn, as Pi's does, without error
            subtype = str(event.get("subtype") or "")
            ended = subtype == "error_max_turns" or not (
                event.get("is_error") or subtype.startswith("error"))
            if not ended:
                error = str(event.get("result") or "; ".join(map(str, event.get("errors") or ()))
                            or subtype or "Claude Code failed")
    return messages, usage, error, ended


def antigravity_turn(path, last=None):
    """(messages, usage, error, ended) of one `agy --output-format stream-json` call: its steps
    in order, tool steps as legion's toolCall and its replies as text (the `result`'s response
    when nothing streamed), the `result` usage (else each step's, the largest seen per step: a
    repeat restates a running total, as Harbor reads it; cache reads are not part of
    input_tokens), and the `result` status. Under `--continue` the `result` usage is the
    conversation's running total: with `last` (each conversation's last total, updated here)
    the call's own is the difference (each field at least 0: an older restored conversation
    never counts its history again), the whole total for a conversation not seen before."""
    steps, usage, result, conversation = {}, {}, None, None
    for event in _events(path):
        if event.get("event") == "init":
            conversation = event.get("conversation_id")
        if event.get("event") == "result":
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            continue
        step = event.get("step_update") if event.get("event") == "step_update" else None
        if not isinstance(step, dict):
            continue
        index = step.get("step_index")
        index = index if isinstance(index, int) and not isinstance(index, bool) else -1
        if step.get("step_type") == "tool":
            steps.setdefault(index, {"type": "toolCall", "name": step.get("tool_name") or "tool"})
        elif step.get("step_type") == "agent_response" and step.get("text_delta"):
            # deltas add up while ACTIVE; a DONE update restates the step's text
            text = step["text_delta"]
            if step.get("state") != "DONE":
                text = steps.get(index, {}).get("text", "") + text
            steps[index] = {"type": "text", "text": text}
        if isinstance(step.get("usage"), dict):
            u, seen = _agy_usage(step["usage"]), usage.get(index, TokenUsage())
            usage[index] = TokenUsage(**{k: max(getattr(seen, k), getattr(u, k))
                                         for k in ("input", "output", "cache_read")})
    blocks = [steps[i] for i in sorted(steps)]
    if not any(b["type"] == "text" for b in blocks) and (result or {}).get("response"):
        blocks.append({"type": "text", "text": str(result["response"])})
    messages = [{"role": "assistant", "content": [b]} for b in blocks]
    if result is not None and isinstance(result.get("usage"), dict):
        total = _agy_usage(result["usage"])
        if last is not None and isinstance(conversation, str):
            seen, now = last.get(conversation) or {}, total.model_dump()
            last[conversation] = now
            total = TokenUsage(**{k: max(0, now[k] - seen.get(k, 0)) for k in now})
    else:
        total = sum(usage.values(), TokenUsage())
    if result is None:  # cut off: Harbor's exec error (with agy's AGY_ERROR line) says why
        return messages, total, None, False
    status = str(result.get("status") or "")
    if status == "SUCCESS":
        return messages, total, None, True
    return messages, total, str(result.get("error") or f"agy: {status or 'no status'}"), False


def _agy_usage(u):
    """agy's usage block. Its `thinking_tokens` is kept as `reasoning` (reported, not priced):
    `output_tokens` already includes them."""
    return TokenUsage(input=int(u.get("input_tokens") or 0), output=int(u.get("output_tokens") or 0),
                      cache_read=int(u.get("cache_read_tokens") or 0),
                      reasoning=int(u.get("thinking_tokens") or 0))


class TurnServer:
    """The turn server, mixed into a Harbor installed agent that declares `capabilities.resume`
    (before it in the bases, so `super().run` is the harness's own)."""

    SESSIONS: Path  # the harness's session dir under its logs dir (/logs/agent)
    SESSION_GLOB = "*.jsonl"  # the session files in it that `--continue` needs
    OUTPUT: str  # the file under the logs dir the harness writes a call's output to
    PROCESS: str  # what the turn's command line contains, for kill()
    channel: Channel  # set by the HarborAdapter after Trial.create
    why: str | None = None  # why run() returned: closed, trial_hours, errors, probe
    busy = False  # a turn is in flight
    _killed = False
    _env = None
    _totals = None  # run()'s tokens, for populate_context_post_run
    _turn_output_budget: int | None = None
    _output_budget_written = False

    def read_turn(self, path):
        """(messages, TokenUsage, the harness's own error or None, whether the call ended
        normally by its own account: then a non-zero exit is no error) of one call's output."""
        raise NotImplementedError

    def capped(self, path):
        """The call stopped at limits.agent_max_turns (its turn ends with reason max_turns)."""
        return False

    def cap_reason(self, path) -> str | None:
        """Reason the call stopped at a budget cap (`max_turns` or `agent_output_tokens`), else None."""
        return "max_turns" if self.capped(path) else None

    async def _prepare_turn(self, environment, budget: int | None) -> None:
        """Per-turn harness hook run before the CLI call (`budget`: remaining output tokens, or None)."""

    def model_error(self, error):
        """`error` (the harness's own) if it is the model API's, not a local failure such as a
        session `--continue` cannot read: only the latter makes a restored session start fresh."""
        return error if error and (API_ERROR.search(error) or transient_error(error)) else None

    def populate_context_post_run(self, context):
        """Harbor's conversion of the sessions (trajectory.json), then the Trial's totals: the
        context run() leaves empty, so Harbor calls this when it ends."""
        if (start := getattr(self, "_trial_usage_start", None)) is not None:
            # Harbor's Pi resets this on every resumed turn, which would mark every turn but
            # the last as copied context: the Trial's own turns start where it started
            self._session_usage_start = start
        # Harbor's converter reads a private copy of the output and the sessions, never the
        # agent's logs dir itself: no link the agent planted, FIFO or endless file there. Its
        # usage ({} without one) keeps Harbor from reading trajectory.json there again.
        context.model_usage, private, logs_dir = {}, None, self.logs_dir
        try:
            private = Path(tempfile.mkdtemp(prefix=".agent-logs-", dir=logs_dir.parent))
            self.logs_dir = private
            for path in [logs_dir / self.OUTPUT,
                         *(logs_dir / self.SESSIONS).glob(self.SESSION_GLOB)]:
                if (source := open_agent_file(path, logs_dir)) is not None:
                    with source:
                        target = private / path.relative_to(logs_dir)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        self._copy_agent_file(path, source, os.fstat(source.fileno()), target)
            with suppress(Exception):  # a trajectory that fails to convert never fails the Trial
                super().populate_context_post_run(AgentContext())
            context.model_usage = load_model_usage_from_trajectory(
                private / "trajectory.json") or {}
            with suppress(OSError):  # a stale one (or a link, a FIFO) is not read in its place
                (logs_dir / "trajectory.json").unlink()
            for name in ("trajectory.json", "images"):  # a rename replaces a planted link
                with suppress(OSError):
                    os.replace(private / name, logs_dir / name)
        except OSError as exc:  # a full disk, say: no trajectory, but the Trial goes on
            self.logger.warning(f"the agent's logs were not converted: {exc}")
        finally:
            self.logs_dir = logs_dir
            if private is not None:
                shutil.rmtree(private, ignore_errors=True)
        for name, value in (self._totals or AgentContext()).model_dump(exclude_none=True).items():
            setattr(context, name, value)

    async def run(self, instruction, environment, context):
        # resume() sets this private flag around run(); that call is one --continue turn.
        if self._resume:
            return await super().run(instruction, environment, context)
        # cleared as it returns: a later stop() must not pull the sessions as the verifier's
        # user (root), so the last ones come with Harbor's download of /logs/agent (_ended)
        try:
            ch, self._env = self.channel, environment
            self.idle = asyncio.Event()
            self.idle.set()
            self._synced = float("-inf")  # unmounted: the first turn's sessions are pulled at once
            self._totals = totals = AgentContext(n_input_tokens=0, n_output_tokens=0,
                                                 n_cache_tokens=0)
            deadline = time.monotonic() + ch.trial_seconds
            fresh = not ch.restore  # no Pi session in this environment yet
            if ch.restore:
                try:
                    await self._restore(environment)
                except Exception as exc:
                    ch.restore_error = safe_error(exc)[:500]
                    raise
            if hasattr(self, "_session_positions"):  # Pi: the restored history is copied context
                # None when it cannot be read: the first call's own baseline is latched then (_turn)
                self._trial_usage_start = {} if not ch.restore else None
                if ch.restore:
                    with suppress(Exception):
                        self._trial_usage_start = await self._session_positions(environment)
            if ch.snapshots is not None:
                ch.snapshots.start(environment)
            ch.ready.set()
            errors = 0
            check = ch.restore  # until a turn runs on the restored sessions
            while errors < MAX_ERRORS:
                prompt = await self._next_prompt(environment, deadline)
                if prompt is None:
                    return
                # an empty first prompt (`loop.prompt: ""`): the task's instruction alone, as
                # the upstream launcher sends it
                text = ((f"{instruction}\n\n{prompt}" if prompt else instruction) if fresh
                        else prompt)
                ended, used, model_error = await self._turn(text, fresh, environment, totals)
                transient = ended.data.get("reason") == "model_transport"
                # the model's own error (a 500) says nothing about the restored sessions
                if check and ended.status == "error" and not model_error and not used:
                    ch.restore_error = f"--continue failed: {ended.error}"[:500]
                    self.why = "resume failed"  # the adapter's next start raises ResumeError
                    return
                check = check and ended.status != "completed" and not used
                # A first turn that failed before using tokens left nothing to --continue.
                fresh = fresh and ended.status != "completed" and not used
                if ended.status != "error":
                    errors = 0
                elif not transient:  # a 429 storm is the loop's to back off, not a failure
                    errors += 1
            self.why = f"{MAX_ERRORS} failed turns in a row"
            # none worked on the restored sessions, and the model refused the history itself (a
            # 500 or 401 outage over two Trial starts must not wipe every agent's context): the
            # next start begins a fresh one
            if check and re.search(r"\b(400|413|422)\b", ended.error or ""):
                ch.restore_error = f"{self.why} on the restored sessions: {ended.error}"[:500]
        finally:
            if self.channel.snapshots is not None:
                if asyncio.current_task().cancelling():
                    await self.channel.snapshots.cancel()
                else:
                    await self.channel.snapshots.finish(environment)
            self._env = None

    async def _next_prompt(self, environment, deadline):
        """The next prompt, every queued one joined; None when the channel closes or, while
        idle, the Trial's time is up. Probes the environment while it waits."""
        queue = self.channel.prompts
        while True:
            left = deadline - time.monotonic()
            if left <= 0:  # queued prompts go to the next Trial
                self.why = "trial_hours"
                return None
            try:
                texts = [await asyncio.wait_for(queue.get(), min(PROBE, max(left, 0.01)))]
                break
            except TimeoutError:
                try:
                    result = await asyncio.wait_for(environment.exec("true", timeout_sec=30), 60)
                    if result.return_code != 0:
                        raise RuntimeError(f"exit code {result.return_code}")
                except Exception as exc:
                    self.why = f"idle probe failed: {safe_error(exc)[:300]}"
                    raise RuntimeError(self.why) from None
        while not queue.empty():
            texts.append(queue.get_nowait())
        if None in texts:
            self.why = "closed"
            return None
        return "\n\n".join(texts)

    async def _turn(self, text, first, environment, totals):
        """One harness call; reports it and returns (its turn_ended event, used tokens, the
        harness's own error if any)."""
        ch = self.channel
        self.busy, self._killed = True, False
        self.idle.clear()
        if ch.take is not None:  # no await since the queue was drained: these are its prompts
            ch.take()
        self._turn_output_budget = (
            ch.remaining_output_tokens() if ch.remaining_output_tokens is not None else None
        )
        ch.emit(AdapterEvent("turn_started", data={"trial": self.logs_dir.parent.name}))
        output = self.logs_dir / self.OUTPUT
        with suppress(OSError):
            output.unlink()  # a turn that never ran must not recount the last one
        error = None
        cleared = environment.is_path_mounted(self.environment_logs_dir, self.logs_dir)
        try:
            if self._turn_output_budget is not None and self._turn_output_budget <= 0:
                ended = AdapterEvent("turn_ended", status="completed",
                                     data={"reason": "agent_output_tokens"})
                ch.emit(ended)
                return ended, False, None
            try:
                if not cleared:
                    remote = (self.environment_logs_dir / self.OUTPUT).as_posix()
                    await self.exec_as_agent(environment, f"rm -f {shlex.quote(remote)}")
                    cleared = True
                await self._prepare_turn(environment, self._turn_output_budget)
                if first:
                    await super().run(text, environment, AgentContext())
                else:
                    await self.resume(text, environment, AgentContext())
                if hasattr(self, "_session_usage_start") and getattr(
                        self, "_trial_usage_start", {}) is None:
                    # the restored baseline could not be read: the first call's (Harbor's,
                    # taken before it ran) stands for it, not the last call's
                    self._trial_usage_start = dict(self._session_usage_start)
            except Exception as exc:
                error = safe_error(exc)  # Harbor's: the command (with the prompt), then output
                error = error if len(error) <= 500 else f"{error[:60]} ... {error[-400:]}"
            try:
                if cleared:
                    await self._pull(environment, output)
            except Exception as exc:
                ch.emit(AdapterEvent("error", error=f"session sync: {safe_error(exc)[:300]}"))
            messages, usage, own_error, ended_well = self.read_turn(output)
            error = own_error or (None if ended_well else error)  # the harness's own words first
            reason = self.cap_reason(output)
            for message in messages:
                ch.emit(AdapterEvent("message", message=message))
            if usage != TokenUsage() and not ch.metered:
                ch.emit(AdapterEvent("usage", model=ch.model, usage=usage))
            totals.n_input_tokens += usage.input + usage.cache_read + usage.cache_write
            totals.n_output_tokens += usage.output
            totals.n_cache_tokens += usage.cache_read
            if self._killed:
                status, data = "interrupted", {}
            elif error:
                status = "error"
                transient = own_error and transient_error(own_error)
                data = {"reason": "model_transport"} if transient else {}
            else:
                status, data = "completed", {"reason": reason} if reason else {}
            ended = AdapterEvent("turn_ended", status=status, data=data,
                                 error=error if status == "error" else None)
            ch.emit(ended)
            return ended, usage != TokenUsage(), self.model_error(own_error)
        finally:
            self._turn_output_budget = None
            self.busy = False
            self.idle.set()

    async def _pull(self, environment, output):
        """This turn's output and the session files: to the host when /logs/agent is not
        mounted (sessions every SYNC s), then the sessions to the channel's home."""
        local = self.logs_dir / self.SESSIONS
        if not environment.is_path_mounted(self.environment_logs_dir, self.logs_dir):
            remote = self.environment_logs_dir / self.OUTPUT
            await environment.download_file(remote.as_posix(), output)
            if time.monotonic() - self._synced >= SYNC:
                await environment.download_dir(
                    (self.environment_logs_dir / self.SESSIONS).as_posix(), local
                )
                self._synced = time.monotonic()
        self.keep_sessions()

    async def pull_sessions(self):
        """Unmounted (hf-sandbox): download the session files now (at most PULL_WAIT s) and
        keep them, so a push between turns is not up to SYNC s old. A failure is an `error`."""
        env = self._env
        if env is None or env.is_path_mounted(self.environment_logs_dir, self.logs_dir):
            return
        remote = (self.environment_logs_dir / self.SESSIONS).as_posix()
        try:
            await asyncio.wait_for(
                env.download_dir(remote, self.logs_dir / self.SESSIONS), PULL_WAIT)
        except Exception as exc:
            self._synced = float("-inf")  # maybe half a file here: the next turn downloads again
            self.channel.emit(AdapterEvent("error", error=f"session sync: {safe_error(exc)[:300]}"))
            return
        self._synced = time.monotonic()
        self.keep_sessions()

    def keep_sessions(self):
        """The host's copy of the session files to the channel's home, where BucketSync pushes
        them; also when the Trial ended (Harbor then downloaded /logs/agent)."""
        home = self.channel.home / "sessions"
        home.mkdir(parents=True, exist_ok=True)
        root = self.logs_dir / self.SESSIONS
        for path in root.glob(self.SESSION_GLOB):
            # a regular file of the logs dir only: never a link the agent planted (mounted)
            if (source := open_agent_file(path, self.logs_dir)) is None:
                continue
            with source:
                kept, now = home / path.relative_to(root), os.fstat(source.fileno())
                kept.parent.mkdir(parents=True, exist_ok=True)
                with suppress(FileNotFoundError):
                    old = kept.stat()
                    if (old.st_size, old.st_mtime_ns) == (now.st_size, now.st_mtime_ns):
                        continue  # unchanged since the last copy (which keeps the mtime)
                if not self._copy_agent_file(path, source, now, kept):
                    marker = home.parent / MISSING_SESSIONS
                    with suppress(FileExistsError):
                        marker.touch(exist_ok=False)

    def _copy_agent_file(self, path, source, now, target):
        """Copy the agent's file `path` (open as `source`, its fstat `now`) to `target` with its
        mode and mtime, through a temporary (BucketSync never sees half a file). One over
        SESSION_CAP bytes, or one with holes, is skipped: a sparse file costs the agent no disk
        (appended JSON lines have no holes)."""
        try:
            sparse = os.lseek(source.fileno(), 0, os.SEEK_HOLE) < now.st_size
            source.seek(0)
        except OSError:  # no SEEK_HOLE here, or an empty file
            sparse = False
        if now.st_size > SESSION_CAP or sparse:
            self.logger.warning(f"{path}: {now.st_size} bytes{', sparse' if sparse else ''}, "
                                f"over {SESSION_CAP} or with holes: not copied")
            return False
        temporary = target.with_name(f".{target.name}.tmp")
        with temporary.open("wb") as out:
            left = SESSION_CAP  # it may grow after the fstat
            while left > 0 and (chunk := source.read(min(1 << 20, left))):
                out.write(chunk)
                left -= len(chunk)
            os.fchmod(out.fileno(), stat.S_IMODE(now.st_mode))
        os.utime(temporary, ns=(now.st_atime_ns, now.st_mtime_ns))
        os.replace(temporary, target)
        return os.fstat(source.fileno()).st_size <= SESSION_CAP

    async def _restore(self, environment):
        """Upload the saved sessions, so the first turn continues them."""
        target = (self.environment_logs_dir / self.SESSIONS).as_posix()
        await self.exec_as_agent(environment, f"mkdir -p {shlex.quote(target)}")
        await environment.upload_dir(self.channel.home / "sessions", target)
        if environment.default_user is not None:  # upload_dir copies as root
            user = shlex.quote(str(environment.default_user))
            await self.exec_as_root(environment, f"chown -R {user} {shlex.quote(target)}")

    async def kill(self):
        """End the running call; its turn ends `interrupted`. Unverified in a real container
        (whether resuming works after it is untested). A failed kill is an `error` event."""
        if not self.busy or self._env is None:
            return
        self._killed = True
        try:
            await self.exec_as_root(self._env, kill_command(self.PROCESS), timeout_sec=30)
        except Exception as exc:  # reported; the turn timeout still applies
            what = self.PROCESS.split()[0]
            self.channel.emit(AdapterEvent("error", error=f"kill {what}: {safe_error(exc)[:300]}"))
        with suppress(TimeoutError):
            await asyncio.wait_for(self.idle.wait(), STOP_GRACE)


def _default_pi_max_tokens(window: object) -> int | None:
    """Default Pi `maxTokens` when `inference.max_tokens` is unset: `DEFAULT_PI_MAX_TOKENS`,
    clamped to `window - OUTPUT_MARGIN_TOKENS` when a positive context window is known.
    Returns None if that leaves no room (< 1) so Pi's existing value is left untouched."""
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        return DEFAULT_PI_MAX_TOKENS
    room = window - OUTPUT_MARGIN_TOKENS
    return None if room < 1 else min(DEFAULT_PI_MAX_TOKENS, room)


class LegionPi(TurnServer, ImagePi):
    SESSIONS = ImagePi._SESSIONS_DIRECTORY
    OUTPUT = ImagePi._OUTPUT_FILENAME
    PROCESS = "pi --print"

    async def _prepare_turn(self, environment, budget: int | None) -> None:
        if budget is not None:
            directory = f"{PI_CONFIG_DIR}/extensions"
            extension = build_output_budget_extension(budget)
            await self.exec_as_agent(
                environment,
                f"mkdir -p {directory} && printf %s {shlex.quote(extension)} "
                f"> {OUTPUT_BUDGET_EXTENSION_PATH}",
                timeout_sec=30,
            )
            self._output_budget_written = True
        elif self._output_budget_written:
            await self.exec_as_agent(
                environment,
                f"rm -f {OUTPUT_BUDGET_EXTENSION_PATH}",
                timeout_sec=30,
            )
            self._output_budget_written = False

    def read_turn(self, path):
        return (
            *read_turn(path, max_output_tokens=self._turn_output_budget),
            terminal_pi_error(path, self.channel.max_turns,
                              max_output_tokens=self._turn_output_budget),
            False,
        )

    def model_error(self, error):
        return error  # Pi's own error is always its provider's (terminal_pi_error)

    def capped(self, path):
        max_turns = self.channel.max_turns
        return (max_turns is not None and terminal_pi_error(path, max_turns) is None
                and terminal_pi_error(path) == "This operation was aborted")

    def cap_reason(self, path) -> str | None:
        if pi_output_capped(path, self._turn_output_budget):
            return "agent_output_tokens"
        return "max_turns" if self.capped(path) else None

    def _build_custom_models_json(self, access, model_id):
        """Harbor's models.json with the channel's endpoint: its base URL, the model's
        `contextWindow` (Pi's default is 128000, more than many servers take), `maxTokens`
        (`inference.max_tokens`, else `DEFAULT_PI_MAX_TOKENS` clamped to the known context
        window minus `OUTPUT_MARGIN_TOKENS`; Pi also clamps each request to the room left),
        `samplingParams` (the resolved temperature, top_p and top_k, which Pi merges into every
        OpenAI Chat Completions or Responses request, compaction included) and the provider's
        `headers` (behind a gateway also X-World-Token, `$NAME` like the key: Pi
        resolves header values as it does apiKey). A copy (no secret: the key is a `$NAME`
        reference) goes to the Trial's agent dir, for the operator."""
        models = super()._build_custom_models_json(access, model_id)
        ch = getattr(self, "channel", None)
        if models is None or ch is None:
            return models
        for provider in models["providers"].values():
            if ch.base_url:
                provider["baseUrl"] = ch.base_url
            if ch.headers:
                provider["headers"] = dict(ch.headers)
            if ch.metered:  # the jobs proxy drops `Authorization`: the gateway token goes here too
                provider["headers"] = {**provider.get("headers", {}),
                                       TOKEN_HEADER: provider["apiKey"]}
            for model in provider["models"]:
                if ch.chat_template_kwargs is not None:
                    # Pi uses the same model compat for regular requests and compaction.
                    # Qwen's template expects system instructions in the system role.
                    model["reasoning"] = True
                    model.setdefault("compat", {}).update(
                        supportsDeveloperRole=False,
                        thinkingFormat="chat-template",
                        chatTemplateKwargs=ch.chat_template_kwargs,
                    )
                if ch.context_window:
                    model["contextWindow"] = ch.context_window
                if ch.sampling:
                    model["samplingParams"] = dict(ch.sampling)
                if ch.max_tokens is not None:
                    model["maxTokens"] = ch.max_tokens
                else:
                    max_tokens = _default_pi_max_tokens(model.get("contextWindow"))
                    if max_tokens is not None:
                        model["maxTokens"] = max_tokens
                if self._turn_output_budget is not None and self._turn_output_budget > 0:
                    existing = model.get("maxTokens")
                    model["maxTokens"] = (
                        min(existing, self._turn_output_budget)
                        if isinstance(existing, int) and not isinstance(existing, bool)
                        else self._turn_output_budget
                    )
        with suppress(OSError):
            (self.logs_dir / "models.json").write_text(json.dumps(models, indent=2) + "\n")
        return models


class LegionCodex(TurnServer, Codex):
    SESSIONS = Path("sessions")  # Harbor copies $CODEX_HOME/sessions here after each call
    SESSION_GLOB = CODEX_ROLLOUT
    OUTPUT = Codex._OUTPUT_FILENAME
    PROCESS = "codex exec"

    def read_turn(self, path):
        return codex_turn(path)


class LegionClaudeCode(TurnServer, ClaudeCode):
    SESSIONS = Path("sessions")  # Harbor's CLAUDE_CONFIG_DIR
    SESSION_GLOB = "projects/**/*.jsonl"
    OUTPUT = "claude-code.txt"
    PROCESS = "claude --verbose"

    def read_turn(self, path):
        return claude_turn(path)

    def capped(self, path):
        return any(e.get("type") == "result" and e.get("subtype") == "error_max_turns"
                   for e in _events(path))

    def _model_alias_env(self, model, *, all_aliases):
        """Harbor's model aliases, all the role's model: never the worker's own settings."""
        return dict.fromkeys(super()._model_alias_env(model, all_aliases=all_aliases), model)


class LegionAntigravity(TurnServer, AntigravityCli):
    """Harbor's AntigravityCli has no native resume: legion declares it and adds agy's own
    `--continue` to the turn's command on later turns. agy keeps its conversations under
    $HOME, so after each turn they are copied to SESSIONS (and back on a restore)."""

    capabilities = AntigravityCli.capabilities.model_copy(update={"resume": True})
    SESSIONS = Path("sessions")
    SESSION_GLOB = "conversations/*"  # <uuid>.db, with its -wal/-shm while agy has it open
    OUTPUT = AntigravityCli._STREAM_LOG_FILENAME
    PROCESS = "agy --dangerously-skip-permissions"
    # how Harbor 0.27.0's run() starts the turn: tests/harbor/test_adapter.py checks it, so a
    # Harbor upgrade that changes it fails there instead of every later turn starting afresh
    AGY = "$HOME/.local/bin/agy --dangerously-skip-permissions"
    HOME = '"$HOME/.gemini/antigravity-cli/conversations"'

    async def exec_as_agent(self, environment, command, *args, **kwargs):
        if self._resume and command.startswith(self.AGY):
            command = command.replace(self.AGY, f"{self.AGY} --continue", 1)
        return await super().exec_as_agent(environment, command, *args, **kwargs)

    def read_turn(self, path):
        # each conversation's last running total, in the agent's home (synced with its
        # artifact_files): a restored conversation goes on from its own
        kept = self.channel.home / "agy-usage.json"
        try:
            last = json.loads(kept.read_text())
        except (OSError, ValueError):
            last = {}
        turn = antigravity_turn(path, last)
        temporary = kept.with_name(kept.name + ".tmp")
        with suppress(OSError):
            temporary.write_text(json.dumps(last))
            os.replace(temporary, kept)  # the bucket's push never reads half a file
        return turn

    def _saved(self):
        return shlex.quote((self.environment_logs_dir / self.SESSIONS / "conversations").as_posix())

    async def _pull(self, environment, output):
        await self.exec_as_agent(environment, f"mkdir -p {self._saved()} && "
                                 f"if [ -d {self.HOME} ]; then cp -a {self.HOME}/. {self._saved()}/; fi")
        await super()._pull(environment, output)

    async def _restore(self, environment):
        await super()._restore(environment)
        await self.exec_as_agent(environment, f"mkdir -p {self.HOME} && "
                                 f"if [ -d {self._saved()} ]; then cp -a {self._saved()}/. {self.HOME}/; fi")
