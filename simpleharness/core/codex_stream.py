"""Codex app-server NDJSON transport. No model tools and no simulation access."""
import base64
import json
import subprocess
from threading import Event, Thread
from time import monotonic


class CodexPlanner:
    """One ephemeral thread per episode. Restart after interruption or an invalid stream."""

    def __init__(self, prompt, workspace, model, env, *, binary="codex", effort="high", config=(), fast=False):
        self.prompt, self.workspace, self.model = prompt, workspace, model
        self.env, self.binary, self.effort = env, binary, effort
        self.fast = fast
        self.service_tier = None
        self.config = tuple(config) + (('service_tier="fast"',) if fast else ())
        self.process = None
        self.number = 0

    def _send(self, obj):
        self.process.stdin.write(json.dumps(obj) + "\n")
        self.process.stdin.flush()

    def _receive(self):
        raw = self.process.stdout.readline(2**22)
        if not raw.endswith("\n"):
            raise RuntimeError("disconnected or oversized planner message")
        msg = json.loads(raw)
        if ("id" in msg and "method" in msg) or "error" in msg:
            raise RuntimeError("unexpected planner request or transport failure")
        return msg

    def _rpc(self, method, params):
        self.number += 1
        self._send(dict(id=self.number, method=method, params=params))
        while True:
            msg = self._receive()
            if msg.get("method") == "error":
                raise RuntimeError("planner error during RPC")
            if msg.get("id") == self.number:
                return msg["result"]
            if msg.get("method") in ("item/agentMessage/delta", "turn/completed"):
                raise RuntimeError("out-of-order planner reply")

    def close(self):
        proc, self.process = self.process, None
        if proc:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def __call__(self, snapshot, cancel, deadline):
        if cancel.is_set() or monotonic() >= deadline:
            return
        fresh = self.process is None
        if fresh:
            cmd = [self.binary, "app-server", "-c", "project_doc_max_bytes=0",
                   "-c", 'web_search="disabled"', "-c", "mcp_servers={}"]
            for setting in self.config:
                cmd += ["-c", setting]
            for name in ("apps", "shell_tool", "memories", "image_generation", "multi_agent_v2", "shell_snapshot"):
                cmd += ["--disable", name]
            self.workspace.mkdir(parents=True, exist_ok=True)
            with (self.workspace.parent / "planner.log").open("ab") as log:
                self.process = subprocess.Popen(cmd, cwd=self.workspace, env=self.env, text=True,
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        proc = self.process
        finished = Event()

        def watchdog():
            while not finished.wait(.05):
                if cancel.is_set() or monotonic() >= deadline:
                    proc.kill()
                    return

        guard = Thread(target=watchdog, daemon=True)
        guard.start()
        valid = False
        try:
            if fresh:
                self._rpc("initialize", dict(clientInfo=dict(name="simpleharness", title="Duplex", version="1.0")))
                self._send(dict(method="initialized", params={}))
                thread = self._rpc("thread/start", dict(model=self.model, cwd=str(self.workspace),
                                   ephemeral=True, sandbox="read-only", approvalPolicy="never"))
                if thread["model"] != self.model:
                    raise RuntimeError("unexpected planner model")
                self.service_tier = thread.get("serviceTier")
                if self.fast and self.service_tier != "priority":
                    raise RuntimeError("Fast requested but planner did not confirm priority")
                self.tid = thread["thread"]["id"]
            state, images = snapshot
            text = (self.prompt + "\n" if fresh else "") + state
            inputs = [dict(type="text", text=text, text_elements=[])]
            for im in images:
                inputs.append(dict(type="image", url="data:image/png;base64," + base64.b64encode(im).decode()))
            response = self._rpc("turn/start", dict(threadId=self.tid, model=self.model,
                                                       effort=self.effort, input=inputs))
            turn_id = response["turn"]["id"]
            message_id = None
            joined = ""
            sealed = False
            while True:
                msg = self._receive()
                method, p = msg.get("method"), msg.get("params") or {}
                if method == "error":
                    # Only the server retries. Never replay an already dispatched
                    # prefix or start a new turn in response to a notification.
                    if (p.get("willRetry") is True and p.get("threadId") == self.tid
                            and p.get("turnId") == turn_id and message_id is None and not sealed):
                        continue
                    raise RuntimeError("planner turn failed or retry after output")
                if p.get("threadId") != self.tid:
                    continue
                if method == "turn/completed":
                    if p["turn"]["id"] != turn_id or p["turn"]["status"] != "completed" or not sealed:
                        raise RuntimeError("incomplete model turn")
                    valid = True
                    return
                if method not in ("item/agentMessage/delta", "item/completed"):
                    continue
                if p.get("turnId") != turn_id:
                    raise RuntimeError("stale model event")
                if method == "item/agentMessage/delta":
                    if sealed or (message_id is not None and p["itemId"] != message_id):
                        raise RuntimeError("unexpected extra planner output")
                    message_id = p["itemId"]
                    joined += p["delta"]
                    if len(joined) > 65536:
                        raise RuntimeError("model reply too large")
                    yield p["delta"]
                elif p["item"]["type"] == "agentMessage":
                    item = p["item"]
                    if sealed or item["id"] != message_id or item["text"] != joined:
                        raise RuntimeError("stream content mismatch")
                    sealed = True
        except (OSError, RuntimeError):
            if monotonic() >= deadline:
                raise TimeoutError("planner timeout") from None
            if not cancel.is_set():
                raise
        finally:
            finished.set()
            guard.join()
            if not valid or cancel.is_set():
                self.close()
