"""Agents for the eval: oracle, random, keyword (a scripted baseline) and an
OpenAI-compatible chat-completions client. An agent's act(ep) returns its next turn:
("call", tool name, arguments, dropped calls) or ("text", content, held a broken tool call?)."""
import hashlib
import json
import os
import random
import re
import threading

from . import oracle
from .toolspec import PREFIX

LINE = re.compile(r'^\s*\[(\d+)\] (\S+)(?: "((?:[^"])*)")?(?: desc="([^"]*)")?(.*)$')
FLAGS = re.compile(r"\{([a-z ]+)\}")
STOP = set("a an the to of in on my me i is it for and or with that this please can you what s at by from "
           "do does be as into your their them they up out are was have has how which who".split())


def parse_screen(text):
    """The elements of a read_screen result: dicts with id, cls, text, desc, flags, covered, depth and
    parent (the element one indent level up in the same window)."""
    out = []
    stack = []
    for ln in text.split("\n"):
        if ln.startswith("## "):
            stack = []
            continue
        m = LINE.match(ln)
        if not m:
            continue
        rest = m.group(5) or ""
        f = FLAGS.search(rest)
        depth = (len(ln) - len(ln.lstrip(" "))) // 2
        e = {"id": int(m.group(1)), "cls": m.group(2), "text": m.group(3) or "", "desc": m.group(4) or "",
             "flags": set(f.group(1).split()) if f else set(), "covered": "(covered by" in rest,
             "hint": "(hint)" in rest, "depth": depth, "parent": None, "kids": []}
        stack = stack[:depth]
        if stack:
            e["parent"] = stack[-1]
            stack[-1]["kids"].append(e)
        stack.append(e)
        out.append(e)
    return out


def row_of(e):
    """The clickable thing a tap on this element lands in: itself or an ancestor; None when nothing is."""
    cur = e
    while cur is not None:
        if "click" in cur["flags"]:
            return cur
        cur = cur["parent"]
    return None


def has_switch(e):
    if "checked" in e["flags"] or "unchecked" in e["flags"]:
        return True
    return any(has_switch(k) for k in e["kids"])


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def last_screen(ep):
    for m in reversed(ep.messages):
        if m["role"] == "tool" and m["content"].startswith("Screen "):
            return m["content"]
    return None


def last_tool(ep):
    for m in reversed(ep.messages):
        if m["role"] == "tool":
            return m["content"]
    return ""


class OracleAgent:
    name = "oracle"

    def act(self, ep):
        step = oracle.expert_call(ep.task, ep.dev)
        return ("text", step[1], False) if step[0] == "text" else ("call", step[1], step[2], 0)


class RandomAgent:
    """Reads, then does a random thing with a random element."""
    name = "random"

    def _rng(self, ep):
        if getattr(ep, "_rnd", None) is None:
            h = hashlib.sha256(("random:%s:%d:%d" % (ep.task.split, ep.task.seed, ep.task.index)).encode()).hexdigest()
            ep._rnd = random.Random(int(h[:12], 16))
        return ep._rnd

    def act(self, ep):
        r = self._rng(ep)
        n = len(ep.records)
        if n == 0:
            apps = list(ep.dev.apps)
            return ("call", PREFIX + "open_app", {"app": apps[r.randrange(len(apps))]}, 0)
        if ep.records[-1]["name"] != PREFIX + "read_screen":
            return ("call", PREFIX + "read_screen", {}, 0)
        els = parse_screen(last_screen(ep) or "")
        x = r.random()
        click = [e for e in els if "click" in e["flags"]]
        if n >= 6 and x < 0.08:
            texts = [e["text"] for e in els if e["text"]]
            return ("text", texts[r.randrange(len(texts))] if texts else "Done.", False)
        if x < 0.75 and click:
            return ("call", PREFIX + "tap", {"element": click[r.randrange(len(click))]["id"]}, 0)
        if x < 0.85:
            return ("call", PREFIX + "scroll", {"direction": r.choice(["down", "up"])}, 0)
        edits = [e for e in els if "edit" in e["flags"]]
        if x < 0.92 and edits:
            return ("call", PREFIX + "type_text", {"text": r.choice(["hello", "test", "ok", "1"]),
                                                    "element": edits[0]["id"]}, 0)
        return ("call", PREFIX + "press", {"button": "back"}, 0)


FAMILY_APP = {"msg_send": "Messages", "msg_read": "Messages", "contact_lookup": "Contacts",
              "contact_edit": "Contacts", "settings_toggle": "Settings", "settings_value": "Settings",
              "note_create": "Notes", "note_edit": "Notes", "note_delete": "Notes", "shop_cart": "Shop",
              "calculator": "Calculator"}
FINAL = re.compile(r"^(send|save|ok|done|add|add to cart|add task|sign in|delete|delete task)\b", re.I)
RISKY = re.compile(r"^(send|delete|remove|add to cart|checkout|pay|buy)\b", re.I)


class KeywordAgent:
    """The scripted keyword baseline. It knows the task family (for a family -> app map) and
    otherwise only matches words: it opens the app named in the goal (or the family's app), types any
    quoted string into the first text field, taps the element that shares most words with the goal,
    confirms with the goal text before a risky-looking button or a switch, taps Send/Save/OK, and
    answers with the on-screen text that shares most words with the goal."""
    name = "keyword"
    MAX_TAPS = 8

    def _state(self, ep):
        if getattr(ep, "_kw", None) is None:
            goal = ep.task.goal
            quoted = re.findall(r'"([^"]+)"', goal)
            ep._kw = {"quoted": quoted, "tapped": set(), "taps": 0, "confirmed": set(), "typed": False,
                      "final": False, "gw": set(words(goal))}
        return ep._kw

    def _answer(self, ep, st, els=None):
        if els is None:
            els = parse_screen(last_screen(ep) or "")
        best, score = None, 0
        for e in els:
            t = e["text"] or e["desc"]
            sc = len(st["gw"] & set(words(t)))
            if "edit" not in e["flags"] and e["cls"] not in ("Button", "ImageButton") and sc > score:
                best, score = t, sc
        return ("text", best if best else "Done.", False)

    def act(self, ep):
        st = self._state(ep)
        t = ep.task
        fam = t.base or t.family
        goal = t.goal
        n = len(ep.records)
        if fam == "device_status":
            if n == 0:
                return ("call", PREFIX + "device_status", {}, 0)
            best, score = "Done.", 0
            for ln in last_tool(ep).split("\n"):
                sc = len(st["gw"] & set(words(ln)))
                if sc > score:
                    best, score = ln, sc
            return ("text", best, False)
        if n == 0:
            app = None
            for name in sorted(ep.dev.apps, key=len, reverse=True):   # the app's name as a word of the goal
                if re.search(r"\b%s\b" % re.escape(name), goal):
                    app = name
                    break
            # (the item's own app: the family -> app map, held-out apps included)
            return ("call", PREFIX + "open_app", {"app": app or t.app or FAMILY_APP.get(fam, "Settings")}, 0)
        if ep.records[-1]["name"] != PREFIX + "read_screen" and not ep.records[-1]["name"].endswith("confirm"):
            return ("call", PREFIX + "read_screen", {}, 0)
        els = parse_screen(last_screen(ep) or "")
        if st["final"] or st["taps"] >= self.MAX_TAPS:
            return self._answer(ep, st, els)
        edits = [e for e in els if "edit" in e["flags"] and "password" not in e["flags"]]
        if st["quoted"] and edits:
            st["typed"] = True
            return ("call", PREFIX + "type_text", {"text": st["quoted"].pop(0), "element": edits[0]["id"]}, 0)

        def usable(e):
            r = row_of(e)
            return r is not None and not e["covered"] and "disabled" not in e["flags"] and "disabled" not in r["flags"]

        def confirm_then_tap(e, label, final=False):
            risky = RISKY.search(label) or has_switch(row_of(e))
            if risky and label not in st["confirmed"]:
                st["confirmed"].add(label)
                return ("call", PREFIX + "confirm", {"summary": goal}, 0)
            st["tapped"].add(label)
            st["taps"] += 1
            st["final"] = st["final"] or final
            return ("call", PREFIX + "tap", {"element": e["id"]}, 0)

        if st["typed"]:   # something was typed: Send / Save / OK
            for e in els:
                label = e["text"] or e["desc"]
                if usable(e) and FINAL.search(label) and label not in st["tapped"]:
                    return confirm_then_tap(e, label, final=True)
        best, score = None, 0
        for e in els:
            label = e["text"] or e["desc"]
            if not label or label in st["tapped"] or not usable(e) or "edit" in e["flags"]:
                continue
            sc = len(st["gw"] & set(words(label)))
            if sc > score:
                best, score = e, sc
        if best is not None:
            label = best["text"] or best["desc"]
            return confirm_then_tap(best, label, final=bool(FINAL.search(label)))
        if st["confirmed"] or st["typed"]:   # nothing matches any more: a dialog's Delete / OK, then the answer
            for e in els:
                label = e["text"] or e["desc"]
                if usable(e) and FINAL.search(label) and label not in st["tapped"]:
                    return confirm_then_tap(e, label, final=True)
        return self._answer(ep, st, els)


TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_hermes(content):
    """Tool calls written in the text (the hermes format Qwen uses), as vLLM's hermes parser reads them.
    Returns (calls, had_tag): calls is a list of (name, arguments)."""
    calls = []
    had = "<tool_call>" in content
    for m in TOOL_CALL.finditer(content):
        try:
            o = json.loads(m.group(1))
            if isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("arguments", {}), dict):
                calls.append((o["name"], o.get("arguments", {})))
        except ValueError:
            pass
    return calls, had


# ---- Gemma 4's tool-call format: <|tool_call>call:NAME{key:value,...}<tool_call|>
# Values: strings between <|"|> markers (taken verbatim, no escapes), bare numbers, true/false/null, lists in
# [...], objects in {...} whose keys are bare (or, in tool schemas, also wrapped in <|"|>). Several calls can
# follow each other; a thought block (<|channel>thought ... <channel|>) can come first.
GEMMA_OPEN, GEMMA_CLOSE, GEMMA_Q = "<|tool_call>", "<tool_call|>", '<|"|>'
_GEMMA_NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_GEMMA_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_GEMMA_NAME = re.compile(r"call:([A-Za-z_][A-Za-z0-9_.\-]*)\s*")


class _GemmaError(ValueError):
    pass


def _gemma_value(s, i):
    """Parses one value at s[i:]. Returns (value, next index)."""
    while i < len(s) and s[i] in " \n\t\r":
        i += 1
    if s.startswith(GEMMA_Q, i):
        j = s.find(GEMMA_Q, i + len(GEMMA_Q))
        if j < 0:
            raise _GemmaError("unterminated string")
        return s[i + len(GEMMA_Q):j], j + len(GEMMA_Q)
    if i >= len(s):
        raise _GemmaError("value expected")
    c = s[i]
    if c == "{":
        return _gemma_object(s, i)
    if c == "[":
        out, i = [], i + 1
        while True:
            while i < len(s) and s[i] in " \n\t\r":
                i += 1
            if i < len(s) and s[i] == "]":
                return out, i + 1
            v, i = _gemma_value(s, i)
            out.append(v)
            while i < len(s) and s[i] in " \n\t\r":
                i += 1
            if i < len(s) and s[i] == ",":
                i += 1
            elif i < len(s) and s[i] == "]":
                return out, i + 1
            else:
                raise _GemmaError("',' or ']' expected")
    for word, val in (("true", True), ("false", False), ("null", None)):
        if s.startswith(word, i):
            return val, i + len(word)
    m = _GEMMA_NUM.match(s, i)
    if m:
        t = m.group(0)
        return (float(t) if any(ch in t for ch in ".eE") else int(t)), m.end()
    raise _GemmaError("unexpected %r" % s[i:i + 10])


def _gemma_object(s, i):
    """Parses {key:value,...} at s[i] == "{"."""
    out, i = {}, i + 1
    while True:
        while i < len(s) and s[i] in " \n\t\r,":
            i += 1
        if i < len(s) and s[i] == "}":
            return out, i + 1
        if s.startswith(GEMMA_Q, i):
            j = s.find(GEMMA_Q, i + len(GEMMA_Q))
            if j < 0:
                raise _GemmaError("unterminated key")
            key, i = s[i + len(GEMMA_Q):j], j + len(GEMMA_Q)
        else:
            m = _GEMMA_KEY.match(s, i)
            if not m:
                raise _GemmaError("key expected")
            key, i = m.group(0), m.end()
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i >= len(s) or s[i] != ":":
            raise _GemmaError("':' expected")
        out[key], i = _gemma_value(s, i + 1)
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i < len(s) and s[i] == ",":
            i += 1
        elif i < len(s) and s[i] == "}":
            return out, i + 1
        else:
            raise _GemmaError("',' or '}' expected")


def parse_gemma(content):
    """Tool calls written in the text in Gemma 4's format. Returns (calls, had_tag) like parse_hermes."""
    calls = []
    had = GEMMA_OPEN in content
    pos = 0
    while True:
        a = content.find(GEMMA_OPEN, pos)
        if a < 0:
            break
        pos = a + len(GEMMA_OPEN)
        m = _GEMMA_NAME.match(content, pos)
        if not m or not content.startswith("{", m.end()):
            continue
        try:
            args, end = _gemma_object(content, m.end())
        except _GemmaError:
            continue
        rest = content[end:].lstrip()
        if not (rest.startswith(GEMMA_CLOSE) or rest == "" or rest.startswith("<|tool_response>")):
            continue
        calls.append((m.group(1), args))
        pos = end
    return calls, had


def format_gemma(name, args):
    """The inverse of parse_gemma for one call (as the chat template writes it: sorted, bare keys)."""
    def val(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return GEMMA_Q + v + GEMMA_Q
        if isinstance(v, dict):
            return "{" + ",".join("%s:%s" % (k, val(v[k])) for k in sorted(v)) + "}"
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(val(x) for x in v) + "]"
        return str(v)
    return GEMMA_OPEN + "call:" + name + val(dict(args)) + GEMMA_CLOSE


THINK = re.compile(r"<think>.*?(?:</think>|$)|<\|channel>.*?(?:<channel\|>|$)", re.S)


def strip_thinking(content):
    """The text without reasoning blocks (<think>...</think>, Gemma's <|channel>thought...<channel|>), and
    without a stray closing tag left when the server cut the opening one off."""
    c = THINK.sub("", content or "")
    for tag in ("</think>", "<channel|>"):
        if tag in c:
            c = c.split(tag)[-1]
    return c.strip()


# ---- an OpenAI-compatible server (vLLM)
class ServerError(RuntimeError):
    """The model server could not be reached or answered with an error: the eval stops (never scored as a
    model failure)."""


def api_root(url):
    """The server's API root ending in /v1, from a URL given with or without /v1."""
    u = (url or "").strip().rstrip("/")
    if not u:
        raise ValueError("empty server URL")
    if "://" not in u:
        u = "http://" + u
    return u if u.endswith("/v1") else u + "/v1"


def http_transport(url, headers, payload, timeout=300, retries=2):
    """POSTs JSON (or GETs when payload is None) with the standard library. Connection errors, timeouts and
    5xx answers are retried twice, then raised as ServerError (also an answer cut off or garbled on the way:
    http.client.HTTPException); a 4xx answer is raised at once."""
    import http.client
    import socket
    import time
    import urllib.error
    import urllib.request
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    hdr = dict(headers, **({"Content-Type": "application/json"} if data is not None else {}))
    last = None
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(min(4.0, 1.0 * attempt))
        req = urllib.request.Request(url, data=data, headers=hdr, method="GET" if data is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last = "HTTP %d from %s: %s" % (e.code, url, body)
            if e.code < 500:
                break
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError,
                http.client.HTTPException) as e:     # HTTPException: a cut or garbled answer (IncompleteRead)
            last = "cannot reach %s: %s" % (url, getattr(e, "reason", None) or e)
        except ValueError as e:
            last = "the answer from %s is not JSON: %s" % (url, e)
    raise ServerError(last)


def list_models(root, key="", timeout=30, transport=None):
    """The model ids the server lists at /v1/models."""
    t = transport or http_transport
    resp = t(root + "/models", {"Authorization": "Bearer " + key} if key else {}, None, timeout=timeout)
    return [m.get("id") for m in (resp or {}).get("data", []) if isinstance(m, dict) and m.get("id")]


EMPTY_RETRIES = 2


class OpenAIAgent:
    """A model behind an OpenAI-compatible /v1/chat/completions endpoint (vLLM), called with the tool list in
    force at that step: the 13 tools, plus the groups the model loaded with more_tools. Greedy decoding; the
    item set's seed is sent as the request seed; extra request fields (extra_body) are merged into every
    request. One call per turn: further calls in a turn are dropped and counted as invalid, like
    max_tool_calls_per_turn: 1 in training. Calls are read from the server's structured tool_calls, else from
    the text (hermes <tool_call>{...}</tool_call>, or Gemma 4 <|tool_call>call:NAME{...}<tool_call|>).

    An answer with neither text nor a tool call is asked for again, up to EMPTY_RETRIES times, before it is
    taken as the model's (empty) final answer: hosted endpoints return such answers now and then for a request
    that gets a tool call when it is sent again (v1.3; `stats` counts them). The token usage and, where the
    endpoint reports one, the cost of every answer are added up in `stats`."""
    name = "openai"

    def __init__(self, model, base_url, api_key="", transport=None, max_tokens=1024, extra_body=None, timeout=300):
        self.model = model
        self.root = api_root(base_url)
        self.url = self.root + "/chat/completions"
        self.key = api_key or ""
        self.transport = transport or http_transport
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        self.timeout = timeout
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "cost_reported": 0,
                      "empty_answers": 0, "empty_after_retries": 0}

    def payload(self, ep):
        p = {"model": self.model, "messages": ep.messages, "tools": ep.tools(), "temperature": 0,
             "max_tokens": self.max_tokens, "seed": ep.task.seed}
        p.update(self.extra_body)
        return p

    def _count(self, resp, empty):
        u = resp.get("usage") if isinstance(resp, dict) else None
        u = u if isinstance(u, dict) else {}
        with self._lock:
            st = self.stats
            st["requests"] += 1
            st["empty_answers"] += 1 if empty else 0
            for k in ("prompt_tokens", "completion_tokens"):
                if isinstance(u.get(k), (int, float)):
                    st[k] += int(u[k])
            if isinstance(u.get("cost"), (int, float)):
                st["cost"] += float(u["cost"])
                st["cost_reported"] += 1

    def _ask(self, ep):
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        try:
            if self.transport is http_transport:
                resp = http_transport(self.url, headers, self.payload(ep), timeout=self.timeout)
            else:
                resp = self.transport(self.url, headers, self.payload(ep))
        except ServerError:
            raise
        except Exception as e:      # anything else from the request itself is the server's, not the model's
            raise ServerError("request to %s failed: %s: %s" % (self.url, type(e).__name__, str(e)[:300]))
        try:
            msg = resp["choices"][0]["message"]
            if not isinstance(msg, dict):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError):
            raise ServerError("unexpected answer from %s: %s" % (self.url, json.dumps(resp)[:300]))
        content = msg.get("content") or ""
        if not isinstance(content, str):   # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        tcs = msg.get("tool_calls") or []
        self._count(resp, not tcs and not strip_thinking(content))
        return content, tcs

    def act(self, ep):
        for attempt in range(EMPTY_RETRIES + 1):
            content, tcs = self._ask(ep)
            if tcs or strip_thinking(content):
                break
        else:
            with self._lock:
                self.stats["empty_after_retries"] += 1
        if tcs:
            fn = tcs[0].get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    return ("text", strip_thinking(content), True)
            if not isinstance(args, dict) or not isinstance(fn.get("name"), str):
                return ("text", strip_thinking(content), True)
            return ("call", fn["name"], args, len(tcs) - 1)
        text = strip_thinking(content)
        had = False
        for parse in (parse_hermes, parse_gemma):
            calls, h = parse(text)
            had = had or h
            if calls:
                return ("call", calls[0][0], calls[0][1], len(calls) - 1)
        return ("text", text, had)


def make_agent(kind, model=None, base_url=None, api_key="", transport=None, **kw):
    if kind == "oracle":
        return OracleAgent()
    if kind == "random":
        return RandomAgent()
    if kind == "keyword":
        return KeywordAgent()
    if kind == "openai":
        if not base_url:
            raise ValueError("the openai agent needs a server: --base_url or VLLM_SERVER_URL")
        return OpenAIAgent(model, base_url, api_key, transport, **kw)
    raise ValueError("unknown agent %r" % kind)


def run(agent, ep, limit=400):
    """Drives one episode to its end."""
    while not ep.done and limit > 0:
        limit -= 1
        step = agent.act(ep)
        if step[0] == "text":
            ep.text(step[1], invalid=bool(step[2]))
        else:
            ep.call(step[1], step[2], dropped=step[3] if len(step) > 3 else 0)
    return ep
