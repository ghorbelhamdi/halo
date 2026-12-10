"""The model calls of ac.fill and ac.judge: one client for the Nebius Token Factory API.

Standard library only. What it guarantees:

* **The key** is read inside this process, only when a call has to reach the API: from the environment
  variable ``NEBIUS_API_KEY``, else from the file named by ``NEBIUS_KEY_FILE`` (default ``~/.env``; the
  line ``NEBIUS_API_KEY=...`` and nothing else of that file). It is sent only in the Authorization header
  to the API host, and is never printed, logged or written anywhere.
* **Every call is logged** with its time, kind, model, the whole request and the whole response and the
  token usage: first as a line of ``ac_data/llm_spool/<kind>.jsonl`` (written and flushed the moment the
  answer is in), then packed into ``llm_logs/<kind>.jsonl.gz`` (``compact``; gzip members are
  appended, so the file reads as one stream).
* **Answers are cached by a hash of the request** (model, messages, sampling parameters): asking the same
  thing again costs nothing and gives the same answer, so a run can be stopped and started again, and the
  files made from the answers are reproducible. The cache is the log itself: the first logged answer to a
  request stands, and two threads never send the same request at the same time (two steps of an episode
  can have the same screen and the same action). A call that failed in transport is logged but never
  cached.
* **The budget**: spending is counted from the API's reported usage and the listed prices over all logs
  in llm_logs/; a call that could take the total past ``STOP_AT_USD`` is not started (``BudgetError``).
* HTTP 408/429/5xx and network errors are retried with a growing, jittered pause (``Retry-After`` is
  honoured).
* **Replay**: a run whose requests are all in the log is served from it with no key and no network; the
  live price list is checked (``need_prices``) only before the first call that goes out.
"""
import datetime
import gzip
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.tokenfactory.nebius.com/v1"
LOG_DIR = os.path.join(HERE, "llm_logs")
SPOOL_DIR = os.path.join(HERE, "ac_data", "llm_spool")
BUDGET_USD = 30.0
STOP_AT_USD = 28.0      # no call is started that could take the total past this
KINDS = ("ac-judge", "ac-final", "ac-confirm")

#: Open-weight models. Prices in USD per token as listed by GET /v1/models?verbose=true on 2026-12-02
#: (``check_prices`` compares them with the live list). The licences are the ones this repository
#: recorded from the model cards on 2026-12-01 (tools/gen_content.py); the cards could not be opened
#: from here (network: the API host only).
MODELS = {
    "openai/gpt-oss-120b": {
        "short": "gpt-oss", "family": "OpenAI gpt-oss", "in": 0.15e-6, "out": 0.60e-6, "licence": "Apache-2.0",
        "temperature": True, "extra": {"reasoning_effort": "low"},
        "card": "https://huggingface.co/openai/gpt-oss-120b"},
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {
        "short": "qwen3", "family": "Alibaba Qwen3", "in": 0.10e-6, "out": 0.30e-6, "licence": "Apache-2.0",
        "temperature": True, "extra": {},
        "card": "https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507"},
    "zai-org/GLM-5.3-Flash": {
        "short": "glm", "family": "Z.ai GLM", "in": 0.15e-6, "out": 0.50e-6, "licence": "MIT",
        "temperature": False, "extra": {"reasoning_effort": "low"},
        "card": "https://huggingface.co/zai-org/GLM-5.3-Flash"},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
        "short": "deepseek", "family": "DeepSeek", "in": 0.30e-6, "out": 1.20e-6, "licence": "MIT",
        "temperature": False, "extra": {"reasoning_effort": "low"},
        "card": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"},
}
BY_SHORT = {m["short"]: mid for mid, m in MODELS.items()}


class BudgetError(RuntimeError):
    pass


def model_id(name):
    """A model id from its id or its short name."""
    if name in MODELS:
        return name
    if name in BY_SHORT:
        return BY_SHORT[name]
    raise KeyError("unknown model %r (known: %s)" % (name, ", ".join(sorted(BY_SHORT))))


def request_hash(body):
    """The cache key: a hash of everything the answer depends on."""
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def cost_of(model, usage):
    u = usage or {}
    m = MODELS[model]
    return (u.get("prompt_tokens") or 0) * m["in"] + (u.get("completion_tokens") or 0) * m["out"]


def answer_text(response):
    """(text, finish_reason) of a chat completion; text is None when there is none."""
    try:
        ch = response["choices"][0]
        return ch["message"].get("content"), ch.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None, None


def log_path(kind):
    return os.path.join(LOG_DIR, kind + ".jsonl.gz")


def spool_path(kind):
    return os.path.join(SPOOL_DIR, kind + ".jsonl")


def records(kind):
    """Every logged call of a kind: the packed log, then what is still in the spool. A record that was
    packed and, after a crash, is still in the spool is given once."""
    seen = set()
    for path, opener in ((log_path(kind), gzip.open), (spool_path(kind), open)):
        if not os.path.exists(path):
            continue
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue            # a line cut by a crash
                if rec.get("uid") in seen:
                    continue
                seen.add(rec.get("uid"))
                yield rec


def compact(kind):
    """Packs the spool of a kind into its gzip log and empties the spool. Returns the lines packed."""
    sp = spool_path(kind)
    if not os.path.exists(sp) or os.path.getsize(sp) == 0:
        return 0
    have = set()
    if os.path.exists(log_path(kind)):
        with gzip.open(log_path(kind), "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    have.add(json.loads(line).get("uid"))
                except ValueError:
                    pass
    lines = []
    with open(sp, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("uid") not in have:
                lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
    os.makedirs(LOG_DIR, exist_ok=True)
    if lines:
        with open(log_path(kind), "ab") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
                gz.write(("\n".join(lines) + "\n").encode("utf-8"))
            raw.flush()
            os.fsync(raw.fileno())
    open(sp, "w").close()
    return len(lines)


def spent_by_kind():
    """{kind: {model: [calls, prompt tokens, completion tokens, usd]}} over all logs in llm_logs/."""
    out = {}
    for kind in KINDS:
        for rec in records(kind):
            if rec.get("cached"):
                continue
            row = out.setdefault(kind, {}).setdefault(rec["model"], [0, 0, 0, 0.0])
            u = rec.get("usage") or {}
            row[0] += 1
            row[1] += u.get("prompt_tokens") or 0
            row[2] += u.get("completion_tokens") or 0
            row[3] += rec.get("cost_usd") or 0.0
    return out


def total_spent():
    return sum(r[3] for models in spent_by_kind().values() for r in models.values())


class Client:
    """Chat completions with the cache, the log and the budget. ``transport`` (body -> response dict, or
    an exception) can be replaced in tests; the default is the HTTPS call."""

    def __init__(self, kind, transport=None, spool=None, load=True, budget=STOP_AT_USD, spent=None):
        self.kind = kind
        self.transport = transport or self._http
        self.spool = spool or spool_path(kind)
        self.budget = budget
        self.lock = threading.Lock()
        self.cache = {}
        self.inflight = {}      # request hash -> Event: the same request is never in the air twice
        self.calls = 0          # calls that reached the API in this run
        self.hits = 0
        self.failed = 0
        self.run_usd = 0.0
        self._key = None
        self._price_models = None   # checked against the live list before the first call that goes out
        self._price_lock = threading.Lock()
        self._price_error = None
        if load:
            for rec in records(kind):
                self._remember(rec)
        self.spent = total_spent() if spent is None else spent
        self.reserved = 0.0
        os.makedirs(os.path.dirname(self.spool), exist_ok=True)
        self._fh = open(self.spool, "a", encoding="utf-8")

    def _remember(self, rec):
        text, finish = answer_text(rec.get("response"))
        # the first answer to a request stands: a later record of the same request never replaces it
        if rec.get("hash") and rec.get("response") is not None and finish is not None and rec["hash"] not in self.cache:
            self.cache[rec["hash"]] = {"text": text, "finish": finish, "usage": rec.get("usage") or {},
                                       "model": rec["model"], "hash": rec["hash"]}

    def _api_key(self):
        """NEBIUS_API_KEY from the environment, else from the file named by NEBIUS_KEY_FILE (default ~/.env);
        only that variable is read, and it stays in this process."""
        if self._key is None:
            self._key = (os.environ.get("NEBIUS_API_KEY") or "").strip()
        if not self._key:
            path = os.path.expanduser(os.environ.get("NEBIUS_KEY_FILE") or "~/.env")
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if line.startswith("export "):
                            line = line[7:].lstrip()
                        if line.startswith("NEBIUS_API_KEY="):
                            self._key = line.split("=", 1)[1].strip().strip("\"'")
                            break
            except FileNotFoundError:
                pass
            if not self._key:
                raise SystemExit("NEBIUS_API_KEY is not set and is not in %s (NEBIUS_KEY_FILE)" % path)
        return self._key

    def _http(self, body):
        req = urllib.request.Request(
            API + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": "Bearer " + self._api_key(), "Content-Type": "application/json",
                     "User-Agent": "ac-fill/1.0"})
        with urllib.request.urlopen(req, timeout=150) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def prices(self):
        """The live price list: {model id: (prompt, completion)} in USD per token."""
        req = urllib.request.Request(API + "/models?verbose=true", headers={
            "Authorization": "Bearer " + self._api_key(), "User-Agent": "ac-fill/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data", [])
        return {m["id"]: (float((m.get("pricing") or {}).get("prompt") or 0),
                          float((m.get("pricing") or {}).get("completion") or 0)) for m in data}

    def need_prices(self, models):
        """Checks the listed prices of these models against the live list before the first call that goes
        out (never when every answer comes from the log)."""
        self._price_models = list(models)

    def _prices_once(self):
        with self._price_lock:
            if self._price_models is not None:
                models, self._price_models = self._price_models, None
                try:
                    self.check_prices(models)
                except BaseException as e:
                    self._price_error = e
            if self._price_error is not None:
                raise self._price_error

    def check_prices(self, models):
        live = self.prices()
        for mid in models:
            if mid not in live:
                raise SystemExit("model %s is not listed by the API" % mid)
            if abs(live[mid][0] - MODELS[mid]["in"]) > 1e-12 or abs(live[mid][1] - MODELS[mid]["out"]) > 1e-12:
                raise SystemExit("the price of %s changed: %r" % (mid, live[mid]))

    @staticmethod
    def body(model, messages, max_tokens, temperature=0.0):
        m = MODELS[model]
        body = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if m["temperature"]:
            body["temperature"] = temperature
        body.update(m["extra"])
        return body

    def chat(self, model, messages, max_tokens, temperature=0.0, meta=None):
        """One chat completion. Returns {"text", "finish", "usage", "model", "hash", "cached"}; None when
        the call failed in transport (it is not cached: ask again later)."""
        body = self.body(model, messages, max_tokens, temperature)
        h = request_hash(body)
        while True:
            with self.lock:
                hit = self.cache.get(h)
                if hit is not None:
                    self.hits += 1
                    return dict(hit, cached=True)
                waiting = self.inflight.get(h)
                if waiting is None:
                    self.inflight[h] = threading.Event()
                    break
            waiting.wait()      # another thread asks exactly this: take its answer, or ask if it failed
        try:
            return self._call(model, body, h, messages, max_tokens, meta)
        finally:
            with self.lock:
                self.inflight.pop(h).set()

    def _call(self, model, body, h, messages, max_tokens, meta):
        self._prices_once()
        with self.lock:
            m = MODELS[model]
            worst = sum(len(x["content"]) for x in messages) / 2.5 * m["in"] + max_tokens * m["out"]
            if self.spent + self.reserved + worst > self.budget:
                raise BudgetError("budget: %.4f USD spent, %.4f reserved, this call could add %.4f; stopping"
                                  % (self.spent, self.reserved, worst))
            self.reserved += worst
        rec = {"uid": uuid.uuid4().hex[:16], "kind": self.kind, "hash": h, "model": model, "meta": meta or {},
               "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "request": body, "response": None}
        tries = 0
        for attempt in range(6):
            tries += 1
            pause = min(60.0, 2.0 * 2 ** attempt) * (0.5 + random.random())
            try:
                rec["response"] = self.transport(body)
                rec.pop("error", None)
                break
            except urllib.error.HTTPError as e:
                rec["error"] = "HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[:400])
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529):
                    break
                after = e.headers.get("Retry-After") if e.headers else None
                if after and after.isdigit():
                    pause = max(pause, min(120.0, float(after)))
            except Exception as e:      # timeouts, connection errors, a body that is not JSON
                rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            time.sleep(pause)
        resp = rec["response"] or {}
        rec["tries"] = tries
        rec["usage"] = resp.get("usage") or {}
        rec["cost_usd"] = round(cost_of(model, rec["usage"]), 8)
        text, finish = answer_text(resp)
        with self.lock:
            self.reserved -= worst
            self.spent += rec["cost_usd"]
            self.run_usd += rec["cost_usd"]
            self.calls += 1
            self._fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            self._fh.flush()
            if rec["response"] is None or finish is None:
                self.failed += 1
                return None
            self._remember(rec)
            return dict(self.cache[h], cached=False)

    def close(self):
        with self.lock:
            if not self._fh.closed:
                self._fh.close()
