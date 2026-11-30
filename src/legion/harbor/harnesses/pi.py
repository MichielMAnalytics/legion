"""Compatibility setup for native Pi against Hugging Face's chat API."""

import io
import json
import shlex
from pathlib import Path

from harbor.agents.installed.pi import Pi
from harbor.trial.hooks import TrialEvent

from ..config import PI_VERSION
from ..results import read_agent_text

# Harbor 0.27 writes models.json after AGENT_START and does not expose Pi's
# supportsDeveloperRole setting. Use Pi's native extension hook instead.
PI_CONFIG_DIR = "/tmp/harbor-pi-agent"
OUTPUT_BUDGET_EXTENSION_PATH = f"{PI_CONFIG_DIR}/extensions/legion-output-budget.js"
COMMAND_TIMEOUT_EXTENSION_PATH = f"{PI_CONFIG_DIR}/extensions/legion-command-timeout.js"
COMPACTION_BUDGET_EVENT = "legion_compaction_budget"
# What the model reads instead of Pi's "Re-issue the tool call with complete arguments" when its
# last call was cut at the output budget (not at the per-call max_tokens): the turn ends there,
# and the final prompt that may follow asks for the answer, so it must not start over.
BUDGET_CUT_TOOL_RESULT = ("Not executed: your output budget is used up. Do not run more code. "
                          "Write your current best final answer now, as your task asks, then stop.")
HF_CHAT_EXTENSION = """export default function (pi) {
  pi.on("before_provider_request", (event) => {
    const payload = event.payload;
    if (!Array.isArray(payload?.messages)) return;
    return {
      ...payload,
      messages: payload.messages.map((message) =>
        message.role === "developer" ? { ...message, role: "system" } : message
      ),
    };
  });
}
"""


def build_output_budget_extension(budget: int) -> str:
    """Pi extension that enforces a remaining per-agent output token budget within one turn:
    clamps each provider call (including automatic/manual context compaction) to the remaining
    room and aborts the turn once cumulative output tokens reach `budget`. When that last call
    stops at `length` with tool calls, Pi fails them with "...was not executed... Re-issue the
    tool call..."; that tool result is replaced (message_end, in place: the model's context,
    the session and Pi's JSON output) by BUDGET_CUT_TOOL_RESULT. A cut at the per-call
    max_tokens (budget left) keeps Pi's text. A text-only message cut at the budget is kept
    with `stopReason: "stop"` (`rawStopReason` stays "length"): Pi would otherwise take it for
    a recoverable truncation (`length` below the next turn's smaller maxTokens) and compact
    at the start of the next (final) turn, out of that turn's allowance."""
    return f"""export default function (pi) {{
  const budget = {int(budget)};
  const budgetCutText = {json.dumps(BUDGET_CUT_TOOL_RESULT)};
  let spent = 0;
  let pendingCompactionCap = 0;
  let cancelledByBudget = false;
  let budgetCut = false;  // the last assistant message stopped at `length` on the budget

  const addUsage = (usage) => {{
    const out = Number(usage?.output ?? 0);
    if (Number.isFinite(out) && out > 0) spent += out;
  }};

  const clampModel = (ctx, ceiling) => {{
    const model = ctx?.model;
    if (model && typeof model.maxTokens === "number") {{
      model.maxTokens = Math.min(model.maxTokens, Math.max(1, ceiling));
    }}
  }};

  pi.on("before_provider_request", (event) => {{
    const payload = event.payload;
    if (!payload || typeof payload !== "object") return;
    const left = Math.max(1, budget - spent);
    const next = {{ ...payload }};
    if (typeof next.max_tokens === "number") next.max_tokens = Math.min(next.max_tokens, left);
    if (typeof next.max_completion_tokens === "number") {{
      next.max_completion_tokens = Math.min(next.max_completion_tokens, left);
    }}
    if (typeof next.max_output_tokens === "number") {{
      next.max_output_tokens = Math.min(next.max_output_tokens, left);
    }}
    return next;
  }});

  const notExecuted = (message) => {{
    if (!message?.isError || !Array.isArray(message.content)) return false;
    const text = message.content.map((part) => (part?.type === "text" ? part.text : "")).join("");
    return text.startsWith('Tool call "') && text.includes("was not executed");
  }};

  pi.on("message_end", (event, ctx) => {{
    const message = event?.message;
    if (!message || (message.role !== "assistant" && message.role !== "toolResult")) return;
    addUsage(message.usage);
    clampModel(ctx, budget - spent);
    if (message.role === "assistant") {{
      budgetCut = message.stopReason === "length" && spent >= budget;
      const calls = Array.isArray(message.content)
        && message.content.some((part) => part?.type === "toolCall");
      if (budgetCut && !calls) {{  // tool calls keep "length": Pi must refuse truncated ones
        return {{ message: {{ ...message, stopReason: "stop",
                             rawStopReason: message.rawStopReason ?? "length" }} }};
      }}
      return;
    }}
    if (budgetCut && notExecuted(message)) {{
      return {{ message: {{ ...message, content: [{{ type: "text", text: budgetCutText }}] }} }};
    }}
  }});

  // Automatic and manual compaction call streamFn without onPayload/before_provider_request,
  // sizing their output cap from model.maxTokens. Enforce the remaining budget before each
  // compaction and account for its usage when it finishes (or conservatively charge its capped
  // reservation if compaction fails and the SDK drops response.usage).
  pi.on("session_before_compact", (event, ctx) => {{
    if (spent >= budget) {{
      cancelledByBudget = true;
      pendingCompactionCap = 0;
      ctx?.abort?.();
      return {{ cancel: true }};
    }}
    const left = budget - spent;
    const prep = event?.preparation;
    const calls = (
      prep?.isSplitTurn
      && Array.isArray(prep.messagesToSummarize) && prep.messagesToSummarize.length > 0
      && Array.isArray(prep.turnPrefixMessages) && prep.turnPrefixMessages.length > 0
    ) ? 2 : 1;
    const perCall = Math.floor(left / calls);
    if (perCall < 1) {{
      cancelledByBudget = true;
      pendingCompactionCap = 0;
      ctx?.abort?.();
      return {{ cancel: true }};
    }}
    clampModel(ctx, perCall);
    const effective = (ctx?.model && typeof ctx.model.maxTokens === "number")
      ? ctx.model.maxTokens
      : perCall;
    cancelledByBudget = false;
    pendingCompactionCap = Math.min(left, effective * calls);
  }});

  pi.on("session_compact", (event, ctx) => {{
    pendingCompactionCap = 0;
    cancelledByBudget = false;
    addUsage(event?.compactionEntry?.usage);
    clampModel(ctx, budget - spent);
    if (spent >= budget) ctx?.abort?.();
  }});

  pi.on("session_compact_failed", (event, ctx) => {{
    const reserved = pendingCompactionCap;
    const selfCancelled = cancelledByBudget;
    pendingCompactionCap = 0;
    cancelledByBudget = false;
    if (!selfCancelled && reserved > 0 && !event?.aborted) {{
      spent += reserved;
      clampModel(ctx, budget - spent);
      if (typeof process !== "undefined" && process.stderr?.write) {{
        process.stderr.write(
          JSON.stringify({{
            type: "{COMPACTION_BUDGET_EVENT}",
            reserved,
            spent,
            budget,
            exhausted: spent >= budget,
          }}) + "\\n",
        );
      }}
    }}
    if (spent >= budget) ctx?.abort?.();
  }});

  pi.on("turn_end", (_event, ctx) => {{
    budgetCut = false;  // every tool result of the cut message has had its message_end
    if (spent >= budget) ctx?.abort?.();
  }});
}}
"""


COMMAND_TIMEOUT_EXTENSION = """export default function (pi) {
  const limit = LIMIT;
  const timedOut = /Command timed out after (\\S+) seconds$/;

  pi.on("tool_call", (event) => {
    if (event?.toolName !== "bash" || !event.input) return;
    const asked = event.input.timeout;
    if (!(typeof asked === "number" && Number.isFinite(asked) && asked > 0 && asked <= limit)) {
      event.input.timeout = limit;
    }
  });

  pi.on("tool_result", (event) => {
    if (event?.toolName !== "bash" || !event.isError || !Array.isArray(event.content)) return;
    let changed = false;
    const content = event.content.map((part) => {
      if (part?.type !== "text" || !timedOut.test(part.text)) return part;
      changed = true;
      return { ...part, text: part.text.replace(timedOut, (_, seconds) =>
        `Command timed out after ${seconds} s and was stopped. Use a faster method, a smaller `
        + "search, or run it in the background (`nohup CMD > out.log 2>&1 &`) and check the log.") };
    });
    if (changed) return { content };
  });
}
"""


def build_command_timeout_extension(seconds: float) -> str:
    """Pi extension that stops each bash command after `seconds` (limits.command_timeout_seconds).
    It sets the bash tool's own `timeout` argument (and lowers a longer one the model asked for),
    so Pi kills the command's process tree and returns an error tool result while the turn goes
    on. The result's status line is replaced with advice the model can act on."""
    return COMMAND_TIMEOUT_EXTENSION.replace("LIMIT", f"{float(seconds):g}", 1)


class ImagePi(Pi):
    """Use an image's pinned Pi on PATH, including when setup has no internet."""

    _preinstalled = False

    async def install(self, environment):
        # Keep Harbor's version checks and separate adapter install for MCP tasks.
        if self.version() == PI_VERSION and not self.mcp_servers:
            result = await environment.exec(
                command="command -v node >/dev/null && pi --version", timeout_sec=30)
            if result.return_code == 0 and (result.stdout or "").strip() == PI_VERSION:
                self._preinstalled = True
                self._extra_env["PI_OFFLINE"] = "1"
                return
        await super().install(environment)

    async def exec_as_agent(self, environment, command, *args, **kwargs):
        if self._preinstalled:
            # Harbor 0.27 sources nvm before every turn (after reading the instruction
            # variable), even with a system Node.
            command = command.replace(". ~/.nvm/nvm.sh; ", "", 1)
        return await super().exec_as_agent(environment, command, *args, **kwargs)


def attach_pi_setup(trial, inference, command_timeout: float | None = None):
    """`inference`: the agent's block (legion.models.Inference); `command_timeout`: seconds each
    bash command may run (limits.command_timeout_seconds), None for no limit."""
    directory = f"{PI_CONFIG_DIR}/extensions"
    extensions = {}
    if inference.hf_router is not None and inference.reasoning_effort not in (None, "off"):
        extensions[f"{directory}/legion-hf.js"] = HF_CHAT_EXTENSION
    if command_timeout is not None:
        extensions[COMMAND_TIMEOUT_EXTENSION_PATH] = build_command_timeout_extension(
            command_timeout)
    if not extensions:
        return

    prepared = False

    async def prepare_pi(event):
        nonlocal prepared
        if prepared:
            return
        writes = " && ".join(f"printf %s {shlex.quote(text)} > {path}"
                             for path, text in extensions.items())
        await trial.agent.exec_as_agent(
            trial.agent_environment, f"mkdir -p {directory} && {writes}", timeout_sec=30,
        )
        prepared = True

    trial.add_hook(TrialEvent.AGENT_START, prepare_pi)


def terminal_pi_error(
    path: Path, max_turns: int | None = None, max_output_tokens: int | None = None
) -> str | None:
    """Read native Pi events without treating recovered errors or expected budget aborts
    (Harbor's max_turns or Legion's output-budget extension) as failures."""
    return _pi_turn_end(path, max_turns, max_output_tokens)[0]


def _pi_turn_end(
    path: Path, max_turns: int | None = None, max_output_tokens: int | None = None
) -> tuple[str | None, int]:
    """terminal_pi_error's result, and the turn's output tokens (compactions included)."""
    if (text := read_agent_text(path)) is None:  # never a link the agent planted (mounted)
        return None, 0
    last = None
    completed_turns = 0
    turns_before_last = 0
    output_tokens = 0
    reserved_compaction_tokens = 0
    accounted_failed_compactions = 0
    failed_compactions = 0
    compaction_after_last = False
    with io.StringIO(text) as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "turn_end":
                completed_turns += 1
            elif kind == COMPACTION_BUDGET_EVENT:
                reserved = int(event.get("reserved") or 0)
                if reserved > 0:
                    reserved_compaction_tokens += reserved
                    accounted_failed_compactions += 1
                if last is not None:
                    compaction_after_last = True
            elif kind == "compaction_end":
                usage = (event.get("result") or {}).get("usage") or {}
                compaction_out = int(usage.get("output") or 0)
                if compaction_out:
                    output_tokens += compaction_out
                elif not event.get("aborted"):
                    failed_compactions += 1
                if last is not None:
                    compaction_after_last = True
            if kind != "message_end":
                continue
            message = event.get("message")
            if isinstance(message, dict):
                if message.get("role") in ("assistant", "toolResult"):
                    usage = message.get("usage") or {}
                    output_tokens += int(usage.get("output") or 0)
                if message.get("role") == "assistant":
                    last = message
                    turns_before_last = completed_turns
                    compaction_after_last = False
    output_tokens += reserved_compaction_tokens
    if max_output_tokens is not None and failed_compactions > accounted_failed_compactions:
        output_tokens = max(output_tokens, max_output_tokens)
    # Harbor's turn-budget extension and Legion's output-budget extension both abort the next
    # request via ctx.abort() after the budget is exhausted (including aborting a post-compaction
    # overflow retry once the compaction call itself finishes the budget).
    if (
        last
        and not last.get("content")
        and (
            (
                last.get("errorMessage") == "This operation was aborted"
                and (
                    (max_turns is not None and turns_before_last >= max_turns)
                    or (max_output_tokens is not None and output_tokens >= max_output_tokens)
                )
            )
            or (
                compaction_after_last
                and max_output_tokens is not None
                and output_tokens >= max_output_tokens
            )
        )
    ):
        return None, output_tokens
    if last and (last.get("errorMessage") or last.get("stopReason") == "error"):
        return str(last.get("errorMessage") or "Pi ended with a provider error"), output_tokens
    return None, output_tokens


def pi_output_capped(path: Path, max_output_tokens: int | None) -> bool:
    """The Pi turn ended at Legion's per-turn output token budget: aborted cleanly at it, or
    its output reached it (a text-only cut ends the turn with no aborted call after it)."""
    if max_output_tokens is None:
        return False
    error, output = _pi_turn_end(path, max_output_tokens=max_output_tokens)
    return error is None and (terminal_pi_error(path) is not None or output >= max_output_tokens)
