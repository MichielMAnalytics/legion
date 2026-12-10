import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.trial.hooks import TrialEvent

from legion.harbor.agent import read_turn as read_pi_turn
from legion.harbor.harnesses.pi import (
    BUDGET_CUT_TOOL_RESULT,
    COMMAND_TIMEOUT_EXTENSION_PATH,
    COMPACTION_BUDGET_EVENT,
    HF_CHAT_EXTENSION,
    PI_CONFIG_DIR,
    attach_pi_setup,
    build_command_timeout_extension,
    build_output_budget_extension,
    pi_output_capped,
    terminal_pi_error,
)
from legion.models import Inference


def make_trial():
    hooks = {}
    return SimpleNamespace(
        agent=SimpleNamespace(exec_as_agent=AsyncMock()),
        agent_environment=object(),
        add_hook=lambda event, callback: hooks.setdefault(event, callback),
        hooks=hooks,
    )


async def test_hf_reasoning_installs_extension_once():
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort="low"))
    prepare = trial.hooks[TrialEvent.AGENT_START]
    await prepare(None)
    await prepare(None)
    trial.agent.exec_as_agent.assert_awaited_once()
    args, kwargs = trial.agent.exec_as_agent.call_args
    assert args[0] is trial.agent_environment
    assert f"{PI_CONFIG_DIR}/extensions/legion-hf.js" in args[1]
    assert HF_CHAT_EXTENSION in args[1]
    assert kwargs["timeout_sec"] == 30


async def test_setup_failure_propagates():
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort="low"))
    trial.agent.exec_as_agent.side_effect = RuntimeError("setup failed")
    prepare = trial.hooks[TrialEvent.AGENT_START]
    with pytest.raises(RuntimeError, match="setup failed"):
        await prepare(None)
    trial.agent.exec_as_agent.assert_awaited_once()


@pytest.mark.parametrize(
    "overrides",
    [
        {"reasoning_effort": None},
        {"reasoning_effort": "off"},
        {"urls": ["https://api.example.com/v1"]},
        {"urls": ["https://router.huggingface.co.example.com/v1"]},
    ],
)
def test_other_connections_need_no_extension(overrides):
    trial = make_trial()
    inference = Inference(**{"reasoning_effort": "low", **overrides})
    attach_pi_setup(trial, inference)
    assert not trial.hooks


@pytest.mark.parametrize("effort", [None, "low"])
async def test_command_timeout_installs_its_extension(effort):
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort=effort), command_timeout=120)
    await trial.hooks[TrialEvent.AGENT_START](None)
    command = trial.agent.exec_as_agent.call_args.args[1]
    assert f"> {COMMAND_TIMEOUT_EXTENSION_PATH}" in command
    assert ("legion-hf.js" in command) == (effort is not None)


def test_no_command_timeout_installs_nothing():
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort=None), command_timeout=None)
    assert not trial.hooks


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_command_timeout_extension_sets_and_caps_bash_timeouts_with_node(tmp_path):
    ext = tmp_path / "ext.mjs"
    ext.write_text(build_command_timeout_extension(120))
    driver = tmp_path / "driver.mjs"
    driver.write_text(f"""
import init from {json.dumps(str(ext))};
const handlers = {{}};
init({{ on(name, fn) {{ handlers[name] = fn; }} }});
const timeouts = [undefined, 30, 600, -1].map((timeout) => {{
  const event = {{ toolName: "bash", input: {{ command: "x", timeout }} }};
  handlers.tool_call(event);
  return event.input.timeout;
}});
const other = {{ toolName: "read", input: {{ path: "x" }} }};
handlers.tool_call(other);
const timedOut = handlers.tool_result({{ toolName: "bash", isError: true, content: [
  {{ type: "text", text: "partial\\n\\nCommand timed out after 30 seconds" }}] }});
const failed = handlers.tool_result({{ toolName: "bash", isError: true, content: [
  {{ type: "text", text: "Command exited with code 1" }}] }});
console.log(JSON.stringify({{ timeouts, other: other.input, text: timedOut.content[0].text, failed }}));
""")
    proc = subprocess.run(["node", str(driver)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["timeouts"] == [120, 30, 120, 120]  # unset, shorter kept, longer/invalid capped
    assert out["other"] == {"path": "x"}
    assert out["text"].startswith("partial\n\nCommand timed out after 30 s and was stopped.")
    assert "run it in the background" in out["text"]
    assert out.get("failed") is None


@pytest.mark.skipif(not shutil.which("pi"), reason="needs pinned pi CLI")
def test_command_timeout_stops_a_slow_command_against_pi(tmp_path):
    """Real Pi with a fake model: a slow bash command stops at the limit, the model sees the
    advice, and the same turn goes on to run another command and finish."""
    seen: list[dict] = []

    def call(n, command, extra=None):
        arguments = json.dumps({"command": command, **(extra or {})})
        return {"index": 0, "delta": {"role": "assistant", "tool_calls": [{
            "index": 0, "id": f"call_{n}", "type": "function",
            "function": {"name": "bash", "arguments": arguments}}]}, "finish_reason": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            n = len(seen)
            if n == 1:  # a longer timeout than the limit is lowered to it
                choice, finish = call(n, "sleep 30; echo never", {"timeout": 600}), "tool_calls"
            elif n == 2:
                choice, finish = call(n, "echo alive"), "tool_calls"
            else:
                choice = {"index": 0, "delta": {"role": "assistant", "content": "done"},
                          "finish_reason": None}
                finish = "stop"
            chunks = [
                {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [choice]},
                {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "extensions").mkdir()
        (tmp_path / "extensions" / "legion-command-timeout.js").write_text(
            build_command_timeout_extension(1))
        (tmp_path / "models.json").write_text(json.dumps({"providers": {"custom": {
            "baseUrl": f"http://127.0.0.1:{srv.server_address[1]}/v1",
            "api": "openai-completions", "apiKey": "FAKE_KEY",
            "models": [{"id": "test-model", "name": "test-model", "reasoning": False,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 10000, "maxTokens": 1000}]}}}))
        env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path), "FAKE_KEY": "sk-test"}
        proc = subprocess.run(
            ["pi", "--print", "--mode", "json", "--provider", "custom", "--model", "test-model",
             "--session-dir", str(tmp_path / "sessions"), "go"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=False,
        )
    finally:
        srv.shutdown()
    assert proc.returncode == 0, proc.stderr
    assert len(seen) == 3

    def last_tool_text(body):
        message = body["messages"][-1]
        assert message["role"] == "tool"
        content = message["content"]
        return content if isinstance(content, str) else "".join(p["text"] for p in content)

    assert "Command timed out after 1 s and was stopped." in last_tool_text(seen[1])
    assert "never" not in last_tool_text(seen[1])
    assert last_tool_text(seen[2]).strip() == "alive"
    out = tmp_path / "pi.txt"
    out.write_text(proc.stdout + proc.stderr)
    assert terminal_pi_error(out) is None


@pytest.mark.parametrize("recovered", [False, True])
def test_terminal_pi_error_ignores_noise_and_recovered_errors(tmp_path, recovered):
    import json

    from legion.harbor.harnesses.pi import terminal_pi_error

    path = tmp_path / "pi.txt"
    events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "Connection error.",
            },
        }
    ]
    if recovered:
        events.append(
            {
                "type": "message_end",
                "message": {"role": "assistant", "stopReason": "stop", "content": []},
            }
        )
    path.write_text("console noise\n[]\n" + "\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path) == (None if recovered else "Connection error.")


@pytest.mark.parametrize(
    "completed,expected", [(1, "This operation was aborted"), (2, None)]
)
def test_only_expected_turn_budget_abort_is_normal(tmp_path, completed, expected):
    import json

    from legion.harbor.harnesses.pi import terminal_pi_error

    path = tmp_path / "pi.txt"
    events = [{"type": "turn_end"}] * completed + [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [],
                "stopReason": "error",
                "errorMessage": "This operation was aborted",
            },
        }
    ]
    path.write_text("\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path, max_turns=2) == expected
    assert terminal_pi_error(path) == "This operation was aborted"


def test_output_budget_extension_and_terminal_pi_error(tmp_path):
    js = build_output_budget_extension(1000)
    assert "const budget = 1000;" in js and "ctx?.abort?.()" in js
    if shutil.which("node"):
        ext = tmp_path / "ext.mjs"
        ext.write_text(js)
        r = subprocess.run(["node", "--check", str(ext)], check=False, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    path = tmp_path / "pi.txt"
    events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "step 1"}],
                "usage": {"input": 50, "output": 1000},
            },
        },
        {"type": "turn_end"},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [],
                "stopReason": "error",
                "errorMessage": "This operation was aborted",
            },
        },
    ]
    path.write_text("\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path, max_output_tokens=1000) is None
    assert pi_output_capped(path, max_output_tokens=1000) is True
    assert terminal_pi_error(path, max_output_tokens=1001) == "This operation was aborted"
    assert pi_output_capped(path, max_output_tokens=1001) is False

    # A text-only cut at the budget: no aborted call follows, the output reaching the budget
    # is the cap (as the extension leaves it: stopReason "stop", rawStopReason "length").
    text_cut = tmp_path / "pi_text_cut.txt"
    text_cut.write_text("\n".join(map(json.dumps, [
        {"type": "message_end", "message": {
            "role": "assistant", "content": [{"type": "text", "text": "half an argu"}],
            "stopReason": "stop", "rawStopReason": "length", "usage": {"output": 1000}}},
        {"type": "turn_end"}, {"type": "agent_end"}])))
    assert terminal_pi_error(text_cut, max_output_tokens=1000) is None
    assert pi_output_capped(text_cut, max_output_tokens=1000) is True
    assert pi_output_capped(text_cut, max_output_tokens=1001) is False

    # Failed compaction (any non-aborted failure, e.g. content_filter or length) drops
    # result.usage: structured legion_compaction_budget carries the exact reservation, and
    # stdout-only fallback conservatively charges the remaining turn budget.
    cap_path = tmp_path / "pi_compact_content_filter.txt"
    cap_events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "step 1"}],
                "usage": {"input": 50, "output": 600},
            },
        },
        {
            "type": "compaction_end",
            "reason": "threshold",
            "aborted": False,
            "errorMessage": "Auto-compaction failed: content_filter",
        },
        {
            "type": COMPACTION_BUDGET_EVENT,
            "reserved": 250,
            "spent": 850,
            "budget": 1000,
            "exhausted": False,
        },
    ]
    cap_path.write_text("\n".join(map(json.dumps, cap_events)))
    _, cap_usage = read_pi_turn(cap_path, max_output_tokens=1000)
    assert cap_usage.output == 850
    assert terminal_pi_error(cap_path, max_output_tokens=1000) is None

    stdout_only = tmp_path / "pi_compact_stdout_only.txt"
    stdout_only.write_text("\n".join(map(json.dumps, cap_events[:2])))
    _, fallback_usage = read_pi_turn(stdout_only, max_output_tokens=1000)
    assert fallback_usage.output == 1000
    assert terminal_pi_error(stdout_only, max_output_tokens=1000) is None


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_output_budget_extension_enforces_compaction_hooks_with_node(tmp_path):
    """Extension hooks clamp ctx.model.maxTokens for single and split-turn compactions, cancel
    compaction when budget is exhausted, and abort once compaction usage reaches the cap."""
    ext = tmp_path / "ext.mjs"
    ext.write_text(build_output_budget_extension(500))
    driver = tmp_path / "driver.mjs"
    driver.write_text(
        f"""
import init from {json.dumps(str(ext))};
const handlers = {{}};
init({{ on(name, fn) {{ handlers[name] = fn; }} }});
let aborts = 0;
const model = {{ maxTokens: 500 }};
const ctx = {{ model, abort() {{ aborts++; }} }};

// Turn 1 spends 300 -> 200 left; split-turn compaction has 2 calls -> perCall=100.
handlers.message_end({{ message: {{ role: "assistant", usage: {{ output: 300 }} }} }}, ctx);
const resSplit = handlers.session_before_compact({{
  preparation: {{ isSplitTurn: true, messagesToSummarize: [1], turnPrefixMessages: [1] }},
}}, ctx);
if (resSplit?.cancel || model.maxTokens !== 100) {{
  throw new Error(`expected split compaction clamp=100, got cancel=${{resSplit?.cancel}} maxTokens=${{model.maxTokens}}`);
}}

// Compaction spends 200 -> total 500 >= budget -> aborts and cancels any further compaction.
handlers.session_compact({{ compactionEntry: {{ usage: {{ output: 200 }} }} }}, ctx);
if (aborts !== 1) throw new Error(`expected abort after session_compact, got ${{aborts}}`);
const resExhausted = handlers.session_before_compact({{ preparation: {{ isSplitTurn: false }} }}, ctx);
if (!resExhausted?.cancel || aborts !== 2) {{
  throw new Error(`expected cancelled compaction when exhausted, got ${{JSON.stringify(resExhausted)}} aborts=${{aborts}}`);
}}

// Separate instance: failed compaction (e.g. content_filter, no token-cap string) charges
// reserved remainder, emits structured budget event, and aborts when exhausted.
const h2 = {{}};
init({{ on(name, fn) {{ h2[name] = fn; }} }});
let aborts2 = 0;
const model2 = {{ maxTokens: 500 }};
const ctx2 = {{ model: model2, abort() {{ aborts2++; }} }};
h2.message_end({{ message: {{ role: "assistant", usage: {{ output: 400 }} }} }}, ctx2);
h2.session_before_compact({{ preparation: {{ isSplitTurn: false }} }}, ctx2);
h2.session_compact_failed({{
  aborted: false,
  errorMessage: "Auto-compaction failed: content_filter",
}}, ctx2);
if (aborts2 !== 1) throw new Error(`expected abort after failed compaction, got ${{aborts2}}`);
const resAfterFail = h2.session_before_compact({{ preparation: {{ isSplitTurn: false }} }}, ctx2);
if (!resAfterFail?.cancel) {{
  throw new Error(`expected subsequent compaction cancelled after failed compaction charged remainder`);
}}
console.log("OK");
"""
    )
    proc = subprocess.run(["node", str(driver)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() == "OK"
    budget_events = [
        json.loads(line) for line in proc.stderr.splitlines() if line.strip().startswith("{")
    ]
    assert budget_events == [{
        "type": COMPACTION_BUDGET_EVENT,
        "reserved": 100,
        "spent": 500,
        "budget": 500,
        "exhausted": True,
    }]


PI_NOT_EXECUTED = ('Tool call "bash" was not executed: the response hit the output token limit, '
                   "so its arguments may be truncated. Re-issue the tool call with complete arguments.")


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_output_budget_extension_replaces_the_reissue_text_after_a_budget_cut(tmp_path):
    """Pi's "Re-issue the tool call" result for a call cut at the budget becomes
    BUDGET_CUT_TOOL_RESULT; a cut at the per-call max_tokens (budget left) and other tool
    results keep their text, and the flag does not outlive its turn. A text-only message cut
    at the budget becomes a `stop` (rawStopReason `length`); a tool-call cut stays `length`."""
    ext = tmp_path / "ext.mjs"
    ext.write_text(build_output_budget_extension(500))
    driver = tmp_path / "driver.mjs"
    driver.write_text(f"""
import init from {json.dumps(str(ext))};
const h = {{}};
init({{ on(name, fn) {{ h[name] = fn; }} }});
const ctx = {{ model: {{ maxTokens: 16384 }}, abort() {{}} }};
const cut = (output) => h.message_end({{ message: {{ role: "assistant", stopReason: "length",
  usage: {{ output }}, content: [{{ type: "toolCall", name: "bash", arguments: {{}} }}] }} }}, ctx);
const result = (text, isError = true) => h.message_end({{ message: {{ role: "toolResult",
  toolCallId: "c1", toolName: "bash", isError, content: [{{ type: "text", text }}] }} }}, ctx);
const out = {{}};
const text = (output) => h.message_end({{ message: {{ role: "assistant", stopReason: "length",
  usage: {{ output }}, content: [{{ type: "text", text: "half" }}] }} }}, ctx);
cut(300);  // the per-call max_tokens: 200 left
out.perCall = result({json.dumps(PI_NOT_EXECUTED)});
h.turn_end({{}}, ctx);
out.toolCut = cut(200);  // the budget: 500 spent; a tool-call cut keeps "length"
out.other = result("command failed");
out.budget = result({json.dumps(PI_NOT_EXECUTED)});
out.second = result({json.dumps(PI_NOT_EXECUTED.replace('"bash"', '"write"'))});
out.ok = result({json.dumps(PI_NOT_EXECUTED)}, false);
h.turn_end({{}}, ctx);
out.after = result({json.dumps(PI_NOT_EXECUTED)});
out.textCut = text(0);  // text-only, at the budget: kept, as a stop
const h2 = {{}};
init({{ on(name, fn) {{ h2[name] = fn; }} }});
out.textPerCall = h2.message_end({{ message: {{ role: "assistant", stopReason: "length",
  usage: {{ output: 300 }}, content: [{{ type: "text", text: "half" }}] }} }}, ctx);
console.log(JSON.stringify(out));
""")
    proc = subprocess.run(["node", str(driver)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    out = json.loads(proc.stdout)
    for key in ("perCall", "other", "ok", "after", "toolCut", "textPerCall"):
        assert key not in out, key  # undefined: the message is kept as Pi made it
    cut = out["textCut"]["message"]
    assert (cut["stopReason"], cut["rawStopReason"], cut["content"]) == (
        "stop", "length", [{"type": "text", "text": "half"}])
    for key in ("budget", "second"):
        message = out[key]["message"]
        assert message["content"] == [{"type": "text", "text": BUDGET_CUT_TOOL_RESULT}]
        assert (message["role"], message["toolCallId"], message["isError"]) == ("toolResult", "c1", True)


@pytest.mark.skipif(not shutil.which("pi"), reason="needs pinned pi CLI")
@pytest.mark.parametrize("cap, replaced", [(500, True), (300, False)])
def test_a_budget_cut_tool_call_reads_the_budget_text_against_pi_sdk(tmp_path, cap, replaced):
    """The real Pi SDK, budget 500: a tool call cut at `length` by the budget (models.json
    maxTokens 500) shows BUDGET_CUT_TOOL_RESULT in Pi's JSON output, its session and
    read_turn; cut at a per-call maxTokens of 300 (200 left) it keeps Pi's own text."""
    reqs: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reqs.append(body)
            limit = body.get("max_completion_tokens") or body.get("max_tokens")
            if len(reqs) == 1:  # a tool call cut mid-arguments
                chunks = [
                    {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                         {"index": 0, "id": "call_1", "type": "function",
                          "function": {"name": "bash", "arguments": "{\"command\":\"python3 -c 'pri"}}
                     ]}, "finish_reason": None}]},
                    {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": limit,
                               "total_tokens": 100 + limit}},
                ]
            else:
                chunks = [
                    {"id": "c2", "object": "chat.completion.chunk", "model": "test-model",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "done"},
                                  "finish_reason": None}]},
                    {"id": "c2", "object": "chat.completion.chunk", "model": "test-model",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}},
                ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "extensions").mkdir()
        (tmp_path / "extensions" / "legion-output-budget.js").write_text(build_output_budget_extension(500))
        (tmp_path / "models.json").write_text(json.dumps({"providers": {"custom": {
            "baseUrl": f"http://127.0.0.1:{srv.server_address[1]}/v1",
            "api": "openai-completions", "apiKey": "FAKE_KEY",
            "models": [{"id": "test-model", "name": "test-model", "reasoning": False,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 100000, "maxTokens": cap}]}}}))
        env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path), "FAKE_KEY": "sk-test"}
        proc = subprocess.run(
            ["pi", "--print", "--mode", "json", "--provider", "custom", "--model", "test-model",
             "--session-dir", str(tmp_path / "sessions"), "solve it"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
    finally:
        srv.shutdown()
    out = tmp_path / "pi.txt"
    out.write_text(proc.stdout + proc.stderr)
    messages, _ = read_pi_turn(out, max_output_tokens=500)
    (result,) = [m for m in messages if m.get("role") == "toolResult"]
    text = result["content"][0]["text"]
    assert text == (BUDGET_CUT_TOOL_RESULT if replaced else PI_NOT_EXECUTED)
    assert len(reqs) == (1 if replaced else 2)  # the budget cut ends the turn
    (session,) = (tmp_path / "sessions").glob("*.jsonl")
    saved = [json.loads(line) for line in session.read_text().splitlines()]
    assert [e["message"]["content"][0]["text"] for e in saved
            if e.get("type") == "message" and e["message"].get("role") == "toolResult"] == [text]

@pytest.mark.skipif(not shutil.which("pi"), reason="needs pinned pi CLI")
def test_a_text_cut_at_the_budget_does_not_compact_the_final_turn_against_pi_sdk(tmp_path):
    """The real Pi SDK: a loop turn (budget 500, maxTokens 500) cut while writing text, then a
    final turn (allowance 2048, maxTokens 2048) on the same session. Pi would take the cut
    (`length`, 500 < 2048) for a recoverable truncation and compact first; with the extension
    the final turn runs on the cut text at once, and the trace keeps rawStopReason `length`."""
    reqs: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reqs.append(body)
            limit = body.get("max_completion_tokens") or body.get("max_tokens")
            first = len(reqs) == 1
            text, finish, out = ("so the answer is pro", "length", limit) if first else ("42", "stop", 3)
            chunks = [
                {"id": "c", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                              "finish_reason": None}]},
                {"id": "c", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": out, "total_tokens": 100 + out}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def turn(budget: int, prompt: str, *flags: str):
        (tmp_path / "extensions").mkdir(exist_ok=True)
        (tmp_path / "extensions" / "legion-output-budget.js").write_text(
            build_output_budget_extension(budget))
        (tmp_path / "models.json").write_text(json.dumps({"providers": {"custom": {
            "baseUrl": f"http://127.0.0.1:{srv.server_address[1]}/v1",
            "api": "openai-completions", "apiKey": "FAKE_KEY",
            "models": [{"id": "test-model", "name": "test-model", "reasoning": False,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 100000, "maxTokens": budget}]}}}))
        env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path), "FAKE_KEY": "sk-test"}
        proc = subprocess.run(
            ["pi", "--print", "--mode", "json", "--provider", "custom", "--model", "test-model",
             "--session-dir", str(tmp_path / "sessions"), *flags, prompt],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
        assert proc.returncode == 0, proc.stderr
        out = tmp_path / f"{prompt}.txt"
        out.write_text(proc.stdout + proc.stderr)
        return out, [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]

    try:
        loop_out, _ = turn(500, "solve")
        final_out, final_events = turn(2048, "wrap", "--continue")
    finally:
        srv.shutdown()
    (cut,) = [m for m in read_pi_turn(loop_out, max_output_tokens=500)[0] if m["role"] == "assistant"]
    assert (cut["stopReason"], cut["rawStopReason"]) == ("stop", "length")
    assert pi_output_capped(loop_out, max_output_tokens=500) is True
    assert not [e for e in final_events if e["type"].startswith("compaction")]
    assert len(reqs) == 2 and reqs[1]["max_completion_tokens"] == 2048
    assert any("so the answer is pro" in json.dumps(m) for m in reqs[1]["messages"])
    assert pi_output_capped(final_out, max_output_tokens=2048) is False

@pytest.mark.skipif(not shutil.which("pi"), reason="needs pinned pi CLI")
def test_output_budget_extension_caps_auto_compaction_against_pi_sdk(tmp_path):
    """Against the real Pi SDK with a local fake OpenAI backend, automatic context compaction
    (threshold and overflow) respects the remaining output budget and never pushes total output
    tokens past the hard cap."""
    def run_pi_scenario(*, budget: int, scenario: str, first_out: int | None = None):
        reqs: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reqs.append(body)
                n = len(reqs)
                cap = body.get("max_completion_tokens") or body.get("max_tokens")
                if scenario in ("overflow", "overflow_length_limit") and n == 1:
                    chunks = [
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                             {"index": 0, "id": "call_1", "type": "function",
                              "function": {"name": "bash", "arguments": "{\"command\":\"printf 'a%.0s' {1..400}\"}"}}
                         ]}, "finish_reason": None}]},
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                         "usage": {"prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300}},
                    ]
                elif scenario in ("overflow", "overflow_length_limit") and n == 2:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {
                        "message": "This model's maximum context length is 10000 tokens. However, you requested 10500 tokens."
                    }}).encode())
                    return
                elif n == 1:
                    out_1 = (
                        first_out if first_out is not None
                        else (400 if scenario in ("threshold_room", "threshold_length_limit") else 500)
                    )
                    chunks = [
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "working on it " * 20}, "finish_reason": None}]},
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 8500, "completion_tokens": out_1, "total_tokens": 8500 + out_1}},
                    ]
                else:
                    out_toks = min(cap or 9999, 9999)
                    if scenario.endswith("_length_limit"):
                        finish = "length"
                    elif scenario == "threshold_content_filter":
                        finish = "content_filter"
                    else:
                        finish = "stop"
                    chunks = [
                        {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "summary"}, "finish_reason": None}]},
                        {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 200, "completion_tokens": out_toks, "total_tokens": 200 + out_toks}},
                    ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            d = tmp_path / scenario
            (d / "extensions").mkdir(parents=True)
            (d / "extensions" / "legion-output-budget.js").write_text(build_output_budget_extension(budget))
            (d / "settings.json").write_text(json.dumps({
                "compaction": {"enabled": True, "reserveTokens": 2000, "keepRecentTokens": 50}
            }))
            (d / "models.json").write_text(json.dumps({
                "providers": {
                    "custom": {
                        "baseUrl": f"http://127.0.0.1:{port}/v1",
                        "api": "openai-completions",
                        "apiKey": "FAKE_KEY",
                        "models": [{
                            "id": "test-model", "name": "test-model", "reasoning": False,
                            "input": ["text"],
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            "contextWindow": 10000, "maxTokens": budget,
                        }],
                    }
                }
            }))
            env = {**os.environ, "PI_CODING_AGENT_DIR": str(d), "FAKE_KEY": "sk-test"}
            proc = subprocess.run(
                ["pi", "--print", "--mode", "json", "--provider", "custom", "--model", "test-model",
                 "--session-dir", str(d / "sessions"), "solve " + ("x " * 200)],
                cwd=d, env=env, capture_output=True, text=True, timeout=30, check=False,
            )
            assert proc.returncode == 0, proc.stderr
            # Mirror Harbor's `> /logs/agent/pi.txt 2>&1` (stdout + stderr).
            out = d / "pi.txt"
            out.write_text(proc.stdout + proc.stderr)
            (d / "pi_stdout.txt").write_text(proc.stdout)
            return reqs, out
        finally:
            srv.shutdown()

    # 1. Threshold auto-compaction with 100 tokens remaining: compaction request clamped to 100.
    reqs, out = run_pi_scenario(budget=500, scenario="threshold_room")
    assert len(reqs) == 2
    assert reqs[0]["max_completion_tokens"] == 500
    assert reqs[1]["max_completion_tokens"] == 100
    assert terminal_pi_error(out, max_output_tokens=500) is None

    # 2. Threshold auto-compaction when budget already exhausted (500/500): compaction cancelled.
    reqs_exhausted, _ = run_pi_scenario(budget=500, scenario="threshold_exhausted")
    assert len(reqs_exhausted) == 1

    # 3. Overflow auto-compaction (willRetry=True): clamped to remaining 200, then retry aborted.
    reqs_overflow, out_overflow = run_pi_scenario(budget=500, scenario="overflow")
    assert len(reqs_overflow) == 3
    assert reqs_overflow[2]["max_completion_tokens"] == 200
    assert terminal_pi_error(out_overflow, max_output_tokens=500) is None
    assert pi_output_capped(out_overflow, max_output_tokens=500) is True

    # 4. Threshold auto-compaction hitting length limit (finish_reason="length"): SDK drops
    #    compaction usage, so Legion accounts the capped remainder and leaves 0 for the next turn.
    reqs_len, out_len = run_pi_scenario(budget=500, scenario="threshold_length_limit")
    assert len(reqs_len) == 2
    assert reqs_len[1]["max_completion_tokens"] == 100
    _, usage_len = read_pi_turn(out_len, max_output_tokens=500)
    assert usage_len.output == 500
    assert max(0, 500 - usage_len.output) == 0
    assert terminal_pi_error(out_len, max_output_tokens=500) is None

    # 5. Overflow auto-compaction hitting length limit: aborts retry, accounts all 500 output
    #    tokens, and reports a clean output-budget cap rather than an error.
    reqs_olen, out_olen = run_pi_scenario(budget=500, scenario="overflow_length_limit")
    assert len(reqs_olen) == 3
    assert reqs_olen[2]["max_completion_tokens"] == 200
    _, usage_olen = read_pi_turn(out_olen, max_output_tokens=500)
    assert usage_olen.output == 500
    assert terminal_pi_error(out_olen, max_output_tokens=500) is None
    assert pi_output_capped(out_olen, max_output_tokens=500) is True

    # 6. Threshold auto-compaction failing with finish_reason="content_filter" (no token-cap text)
    #    after spending 600/1000: structured reservation event + stdout fallback both account all
    #    1000 output tokens so the subsequent turn receives 0 remaining budget.
    reqs_cf, out_cf = run_pi_scenario(
        budget=1000, scenario="threshold_content_filter", first_out=600
    )
    assert len(reqs_cf) == 2
    assert reqs_cf[1]["max_completion_tokens"] == 400
    assert COMPACTION_BUDGET_EVENT in out_cf.read_text()
    _, usage_cf = read_pi_turn(out_cf, max_output_tokens=1000)
    assert usage_cf.output == 1000
    assert max(0, 1000 - usage_cf.output) == 0
    _, usage_cf_stdout = read_pi_turn(out_cf.with_name("pi_stdout.txt"), max_output_tokens=1000)
    assert usage_cf_stdout.output == 1000
    assert terminal_pi_error(out_cf, max_output_tokens=1000) is None
