#!/usr/bin/env python3
"""Linkup calls for F25 (real recent events) and the held-out realevent8 set: Rewind (search and fetch as of a past
date) and a little live search. Runs on the phone only.

  python3 tools/linkup_rewind.py search "QUERY" YYYY-MM-DD      # one Rewind search (cached), prints titles and urls
  python3 tools/linkup_rewind.py fetch URL YYYY-MM-DD           # one Rewind fetch (cached), prints the first 600 chars
  python3 tools/linkup_rewind.py stats                          # calls, cache hits and errors in the logs

Keys: LINKUP_TRAINING_KEY (Rewind) and LINKUP_API_KEY (live search) are read inside this process from the file named
by LINKUP_KEY_FILE (default .env in the current folder). They are never printed, logged, written or passed on a command
line, and the responses are cached so that only page text (urls and text) ever leaves the phone.

Every call is logged (without the key) to llm_logs/linkup-rewind.jsonl or llm_logs/linkup-live.jsonl: time,
endpoint, body, status, attempts, seconds, the cache file and its sha256. Each response body is cached as
llm_logs/linkup/<sha256 of endpoint+body>.json.gz; a cached call makes no request. Rate: a token bucket at RATE calls a
second (the API allows 100), 429 and 5xx retried with exponential backoff (5 tries). Rewind answers 422 when it has
no data for that day: the caller moves the date (see `rewind_search`).
"""
import datetime
import gzip
import hashlib
import html
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(HERE, "llm_logs")
CACHE = os.path.join(LOGDIR, "linkup")
REWIND = "https://wc-rewind.rl.linkup.so/v1/rewind"
LIVE = "https://api.linkup.so/v1/search"
INDEX_END = "2026-10-23"        # the last day the Rewind index holds (as told by the organisers, 2026-12)
RATE = 5.0                      # calls a second, far below the 100 allowed
TRIES = 5
# Live search price: an ESTIMATE (EUR 5 per 1,000 standard searches, Linkup's usual list price; not read from the
# pricing page in this run). Rewind calls with the training key are the organisers' and are not billed to us.
LIVE_EUR_PER_CALL = 0.005

_keys = {}
_lock = threading.Lock()
_bucket = {"t": 0.0}


def _key(name):
    """A key from the env file; stays in this process."""
    if name not in _keys:
        path = os.path.expanduser(os.environ.get("LINKUP_KEY_FILE") or ".env")
        val = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:].lstrip()
                if line.startswith(name + "="):
                    val = line.split("=", 1)[1].strip().strip("\"'")
                    break
        if not val:
            raise SystemExit("%s not found in the key file (LINKUP_KEY_FILE)" % name)
        _keys[name] = val
    return _keys[name]


def _wait():
    with _lock:
        now = time.monotonic()
        t = max(now, _bucket["t"])
        _bucket["t"] = t + 1.0 / RATE
    if t > now:
        time.sleep(t - now)


def cache_path(url, body):
    h = hashlib.sha256((url + "\n" + json.dumps(body, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
    return os.path.join(CACHE, h + ".json.gz"), h


def _log(kind, rec):
    os.makedirs(LOGDIR, exist_ok=True)
    with _lock:
        with open(os.path.join(LOGDIR, "linkup-%s.jsonl" % kind), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def post(url, body, keyname, kind, purpose=None, offline=False):
    """(status, parsed body or None). Cached by url+body; a cached 2xx or 422 makes no request.
    offline: never call, return (None, None) when not cached."""
    path, h = cache_path(url, body)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            c = json.load(fh)
        return c["status"], c.get("response", c.get("body"))
    if offline:
        return None, None
    rec = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "url": url,
           "body": body, "purpose": purpose, "cache": h}
    status, data, err = None, None, None
    t0 = time.time()
    for attempt in range(TRIES):
        _wait()
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Authorization": "Bearer " + _key(keyname),
                                              "Content-Type": "application/json", "User-Agent": "phone-agent-data/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = resp.status
                raw = resp.read().decode("utf-8", "replace")
            data = json.loads(raw)
            err = None
            break
        except urllib.error.HTTPError as e:
            status = e.code
            err = e.read().decode("utf-8", "replace")[:300]
            if e.code not in (408, 429, 500, 502, 503, 504):
                break
        except Exception as e:   # timeouts, connection errors, a body that is not JSON
            status, err = None, "%s: %s" % (type(e).__name__, str(e)[:200])
        time.sleep(min(60, 2 * 2 ** attempt))
    rec.update(status=status, attempts=attempt + 1, seconds=round(time.time() - t0, 2))
    if err:
        rec["error"] = err
    if status is not None and (200 <= status < 300 or status == 422):
        os.makedirs(CACHE, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump({"url": url, "request": body, "status": status, "key": h,
                       "response": data if data is not None else {"detail": err}}, fh, ensure_ascii=False)
        rec["cached"] = True
    if kind == "live":
        rec["eur"] = LIVE_EUR_PER_CALL
    _log(kind, rec)
    return status, (data if data is not None else ({"detail": err} if status == 422 else None))


def _day(s, add=0):
    return (datetime.date.fromisoformat(s) + datetime.timedelta(days=add)).isoformat()


def rewind_search(query, as_of, purpose=None, moves=2, step=3, offline=False):
    """Rewind search. On 422 (no data that day) the date moves `step` days later, at most `moves` times, never past
    INDEX_END. Returns (as_of used, results list) or (None, None)."""
    day = as_of
    for _ in range(moves + 1):
        if day > INDEX_END:
            return None, None
        st, data = post(REWIND + "/search", {"query": query, "as_of": day}, "LINKUP_TRAINING_KEY", "rewind",
                        purpose, offline)
        if st is not None and 200 <= st < 300 and isinstance(data, dict):
            return day, results_of(data)
        if st != 422:
            return None, None
        day = _day(day, step)
    return None, None


def rewind_fetch(url, as_of, purpose=None, offline=False):
    """Rewind fetch of one page as of a day. Returns the page's text (markdown) or None."""
    st, data = post(REWIND + "/fetch", {"url": url, "as_of": as_of}, "LINKUP_TRAINING_KEY", "rewind", purpose,
                    offline)
    if st is None or not (200 <= st < 300) or not isinstance(data, dict):
        return None
    for k in ("markdown", "content", "text", "rawContent", "raw_content"):
        if isinstance(data.get(k), str) and data[k].strip():
            return data[k]
    d = data.get("data") or data.get("result")
    if isinstance(d, dict):
        for k in ("markdown", "content", "text"):
            if isinstance(d.get(k), str) and d[k].strip():
                return d[k]
    return None


def live_search(query, purpose=None, offline=False):
    """Live Linkup search (depth standard, searchResults). Returns the results list or None."""
    st, data = post(LIVE, {"q": query, "depth": "standard", "outputType": "searchResults"}, "LINKUP_API_KEY", "live",
                    purpose, offline)
    if st is None or not (200 <= st < 300) or not isinstance(data, dict):
        return None
    return results_of(data)


def results_of(data):
    """[{"title", "url", "content"}] from a search response, whatever the key names."""
    items = data.get("results") or data.get("data") or data.get("searchResults") or []
    if isinstance(items, dict):
        items = items.get("results") or []
    out = []
    for x in items if isinstance(items, list) else []:
        if not isinstance(x, dict):
            continue
        url = x.get("url") or x.get("link")
        if not url:
            continue
        out.append({"title": html.unescape(x.get("name") or x.get("title") or "").strip(), "url": url,
                    "content": x.get("content") or x.get("snippet") or "", "date": x.get("date") or x.get(
                        "published_date") or x.get("publishedDate"),
                    "valid_from": x.get("valid_from"), "valid_to": x.get("valid_to")})
    return out


def stats():
    out = {}
    for kind in ("rewind", "live"):
        p = os.path.join(LOGDIR, "linkup-%s.jsonl" % kind)
        if not os.path.exists(p):
            continue
        recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        by = {}
        for r in recs:
            k = str(r.get("status"))
            by[k] = by.get(k, 0) + 1
        o = {"calls": len(recs), "by_status": by,
             "fetch": sum(1 for r in recs if r["url"].endswith("/fetch")),
             "search": sum(1 for r in recs if not r["url"].endswith("/fetch"))}
        if kind == "live":
            o["eur"] = round(sum(r.get("eur", 0) for r in recs), 4)
        out[kind] = o
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return
    if argv[0] == "search":
        day, res = rewind_search(argv[1], argv[2], purpose="cli")
        print(json.dumps({"as_of": day, "n": len(res or []),
                          "results": [{"title": r["title"], "url": r["url"], "date": r["date"],
                                       "content": r["content"][:200]} for r in (res or [])]},
                         indent=1, ensure_ascii=False))
    elif argv[0] == "fetch":
        t = rewind_fetch(argv[1], argv[2], purpose="cli")
        print(json.dumps({"chars": len(t or ""), "head": (t or "")[:600]}, indent=1, ensure_ascii=False))
    elif argv[0] == "stats":
        print(json.dumps(stats(), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
