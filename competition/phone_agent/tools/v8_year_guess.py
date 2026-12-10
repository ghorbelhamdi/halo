"""Rows that teach the model to guess the year (v8 fix): the model types a year into a search that nothing in the
conversation gave it.

Definition (one for every family and both stages): a row is a year guess when an assistant search call holds a year
that no earlier system or user message holds, in a row without a date line. A search call is phone_browser_open
(its url / query) or phone_type_text submitted as a search (submit true, or the next call is phone_press of
enter/search). A year is a number 1950-2099 standing alone (no digit on either side). A date line is "Today's
date:" in the system prompt or in a user turn.

--with_tool_text also lets earlier tool results (screens, pages; coordinates "@x,y" and "WxH px" taken out) give the
year; the report gives both counts, the ids are those of the main definition.

--general (v8 fix 2): the same question for the general function-calling rows (F9, F9b and their stage-2 replays),
whose tools are not the phone's: a row is a date guess when a non-phone assistant call puts a date in an argument
(a "YYYY-MM..." value, or a field named like year/date holding just a year) whose year no system or user message
of the row holds and no earlier tool result holds, the user did not give it as a decade ("the 90s"), and the row has
no date line. Example: "meeting tomorrow" -> create_calendar_event{"start_time": "2022-04-15T10:00:00"}.

  python3 tools/v8_year_guess.py phone-mix-v8/train.jsonl [more.jsonl] --out drops/year_guess.txt
  python3 tools/v8_year_guess.py --general phone-mix-v8/train.jsonl --out drops/date_guess_general.txt
"""
import argparse
import collections
import json
import re
import sys

YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20\d\d)(?!\d)")
SEARCH_CALLS = ("phone_type_text", "phone_browser_open")
DATE_LINE = "Today's date:"
COORDS = re.compile(r"@\d+,\d+|\d+x\d+ px")


def _args(fn):
    a = fn.get("arguments")
    if isinstance(a, dict):
        return a
    try:
        a = json.loads(a or "{}")
    except ValueError:
        return {}
    return a if isinstance(a, dict) else {}


def guess(r, with_tool_text=False):
    """(call name, searched text, [years]) of the first year guess of a row, or None."""
    msgs = list(r.get("prompt") or []) + list(r.get("completion") or [])
    if any(m.get("role") in ("system", "user") and isinstance(m.get("content"), str) and DATE_LINE in m["content"]
           for m in msgs):
        return None
    calls = [tc.get("function") or {} for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]
    seen, k = [], 0
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                k += 1
                if fn.get("name") not in SEARCH_CALLS:
                    continue
                a = _args(fn)
                if fn["name"] == "phone_type_text" and a.get("submit") is not True:
                    nxt = calls[k] if k < len(calls) else None
                    if not (nxt and nxt.get("name") == "phone_press" and re.search(r"(?i)enter|search",
                                                                                   json.dumps(_args(nxt)))):
                        continue
                text = " ".join(str(a.get(x, "")) for x in ("text", "url", "query")).strip()
                ctx = "\n".join(seen)
                new = [y for y in YEAR.findall(text) if y not in ctx]
                if new:
                    return fn["name"], text, new
            continue
        c = m.get("content")
        c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) if c else ""
        if role in ("system", "user"):
            seen.append(c)
        elif with_tool_text and role == "tool":
            seen.append(COORDS.sub(" ", c))
    return None


DATE_YEAR = re.compile(r"(?<!\d)(19[5-9]\d|20\d\d)-\d\d")
DATE_KEY = re.compile(r"(?i)year|date")


def _leaves(o, key=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from _leaves(v, key)
    else:
        yield key, o


def general_guess(r):
    """(call name, field, value, year) of the first date guess in a non-phone call of a row (see --general), or None."""
    msgs = list(r.get("prompt") or []) + list(r.get("completion") or [])
    su = "\n".join(m["content"] for m in msgs if m.get("role") in ("system", "user") and isinstance(m.get("content"), str))
    if DATE_LINE in su:
        return None
    seen = [su]
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if str(fn.get("name", "")).startswith("phone_"):
                    continue
                ctx = "\n".join(seen)
                for k, v in _leaves(_args(fn)):
                    if not isinstance(v, (str, int)) or isinstance(v, bool):
                        continue
                    sv = str(v)
                    ys = set(DATE_YEAR.findall(sv)) if isinstance(v, str) else set()
                    if DATE_KEY.search(k) and re.fullmatch(r"19[5-9]\d|20\d\d", sv):
                        ys.add(sv)
                    for y in sorted(ys):
                        if y in ctx or re.search(r"%s'?s\b" % y[2:], su):
                            continue
                        return fn.get("name"), k, sv[:40], y
        elif role == "tool":
            c = m.get("content")
            c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) if c else ""
            seen.append(COORDS.sub(" ", c))
    return None


def main_general(paths, out):
    ids, rep = [], {}
    for path in paths:
        by, ex, n = collections.Counter(), [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                n += 1
                if not YEAR.search(line):
                    continue
                r = json.loads(line)
                g = general_guess(r)
                if g:
                    ids.append(r["id"])
                    by[r.get("source")] += 1
                    ex.append({"id": r["id"], "call": g[0], "field": g[1], "value": g[2], "year": g[3]})
        rep[path] = {"rows": n, "date_guess_rows": sum(by.values()), "by_source": dict(sorted(by.items())),
                     "rows_found": ex}
    if out:
        with open(out, "w") as f:
            f.write("".join(i + "\n" for i in ids))
    json.dump(rep, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", nargs="+")
    ap.add_argument("--out", default=None, help="write the ids (main definition), one per line")
    ap.add_argument("--general", action="store_true", help="date guesses in non-phone calls (see above)")
    a = ap.parse_args(argv)
    if a.general:
        return main_general(a.train, a.out)
    ids, rep = [], {}
    for path in a.train:
        by, by_tool, ex, n = collections.Counter(), collections.Counter(), [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                g = guess(r)
                n += 1
                if guess(r, True):
                    by_tool[r.get("source")] += 1
                if g:
                    ids.append(r["id"])
                    by[(r.get("source"), g[0])] += 1
                    ex.append({"id": r["id"], "call": g[0], "text": g[1][:160], "years": g[2]})
        rep[path] = {"rows": n, "year_guess_rows": sum(by.values()),
                     "by_source_and_call": {"%s %s" % k: v for k, v in sorted(by.items())},
                     "with_tool_text_rows": sum(by_tool.values()),
                     "with_tool_text_by_source": dict(sorted(by_tool.items())), "rows_found": ex}
    if a.out:
        with open(a.out, "w") as f:
            f.write("".join(i + "\n" for i in ids))
    json.dump(rep, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
