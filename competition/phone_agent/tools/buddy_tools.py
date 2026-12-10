#!/usr/bin/env python3
"""Copies Buddy's tool list out of its Java source into phone_sim/assets/lite-tools.json.

  python tools/buddy_tools.py <buddy-source>            # writes the file
  python tools/buddy_tools.py <buddy-source> --check    # compares with the file, changes nothing

Tools.list() (Tools.java) and PhoneTools.list() (PhoneTools.java) build the list with a small set of calls
(tool, props, strProp, intProp, boolProp, enumProp, marksProp, new JSONObject().put(...)). This script does not
retype them: it takes the two method bodies, drops the comments, and runs them as they stand against Python
stand-ins for those calls, so every name, description and schema is the source's own text. What a chat's list
depends on is fixed to a fresh install: no computer set up, no saved routine, the GitHub build (not F-Droid),
the background browser off, and the tools that are off until the user turns them on (ToolSwitch.DEFAULT_OFF)
left out. Lite mode's own changes (Lite.filter) are made in phone_sim/toolspec.py, not here.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "phone_sim", "assets", "lite-tools.json")
JAVA = "app/src/main/java/app/buddy/assistant"
STRING = r'"(?:[^"\\\n]|\\.)*"'
TOKEN = re.compile(r'(%s)|(//[^\n]*)|(/\*.*?\*/)' % STRING, re.S)


class J(dict):
    """org.json.JSONObject as far as the list uses it (it keeps the order things were put in)."""

    def put(self, k, v):
        self[k] = v
        return self

    def getJSONObject(self, k):
        return self[k]


class A(list):
    def put(self, v):
        self.append(v)
        return self

    def getJSONObject(self, i):
        return self[i]

    def length(self):
        return len(self)


def tool(name, desc, properties, *required):       # Tools.tool
    schema = J().put("type", "object").put("properties", properties)
    if required:
        schema.put("required", list(required))
    return J().put("name", name).put("description", desc).put("inputSchema", schema)


def int_prop(d):
    return J().put("type", "integer").put("description", d)


def str_prop(d):
    return J().put("type", "string").put("description", d)


def bool_prop(d):
    return J().put("type", "boolean").put("description", d)


def enum_prop(*values):
    return J().put("type", "string").put("enum", list(values))


def marks_prop(d):                                  # Tools.marksProp
    mark = J().put("type", "object").put("properties", J()
                                         .put("element", int_prop("Element id from the last read_screen"))
                                         .put("x", int_prop("Or a point in screen pixels, when read_screen can't see it (from screenshot)"))
                                         .put("y", int_prop("With x"))
                                         .put("label", str_prop("A few words shown next to it, e.g. \"Your first name\"")))
    return J().put("type", "array").put("maxItems", 6).put("items", mark).put("description", d)


def body(src, start, end):
    """(text, first line, last line) of the source between two markers."""
    a = src.index(start) + len(start)
    b = src.index(end, a)
    return src[a:b], src.count("\n", 0, a) + 1, src.count("\n", 0, b) + 1


def statements(text):
    """The method body as Python statements: comments dropped, split at the semicolons outside strings."""
    out, cur, depth = [], [], [0]

    def code(piece):
        for ch in piece:
            if ch == ";" and depth[0] == 0:
                out.append("".join(cur).strip())
                del cur[:]
                continue
            depth[0] += ch in "({"
            depth[0] -= ch in ")}"
            cur.append(ch)

    pos = 0
    for m in TOKEN.finditer(text):
        code(text[pos:m.start()])
        pos = m.end()
        if m.group(1):
            cur.append(m.group(1))
    code(text[pos:])
    if "".join(cur).strip():
        raise SystemExit("the list does not end with a full statement: %r" % "".join(cur)[:80])
    return [s for s in out if s]


def to_python(stmt):
    """One Java statement of the list in Python. Only what stands outside the string literals is changed."""
    parts = []
    pos = 0
    for m in re.finditer(STRING, stmt):
        parts.append((False, stmt[pos:m.start()]))
        parts.append((True, m.group(0)))
        pos = m.end()
    parts.append((False, stmt[pos:]))
    out = []
    for is_str, p in parts:
        if not is_str:
            p = p.replace("new JSONObject()", "J()").replace("new JSONArray()", "A()")
            p = re.sub(r"\b(?:Tools\.)?props\(\)", "J()", p)
            p = re.sub(r"\b(?:Tools\.)?tool\(", "tool(", p)
            for java, py in (("strProp", "str_prop"), ("intProp", "int_prop"), ("boolProp", "bool_prop"),
                             ("enumProp", "enum_prop"), ("marksProp", "marks_prop")):
                p = re.sub(r"\b(?:Tools\.)?%s\(" % java, py + "(", p)
            p = p.replace("Routines.MAX_STEPS", "MAX_STEPS")
            p = re.sub(r"^\s*(?:JSONObject|String)\s+(\w+)\s*=", r"\1 =", p)
        out.append(p)
    s = "".join(out)
    m = re.match(r"^(\w+) =(.*)$", s, re.S)
    return "%s = (%s)" % (m.group(1), m.group(2)) if m else "(%s)" % s


def build(buddy):
    """Returns (tools, sources)."""
    base = os.path.join(os.path.expanduser(buddy), JAVA)
    with open(os.path.join(base, "Tools.java"), encoding="utf-8") as f:
        tools_src = f.read()
    with open(os.path.join(base, "PhoneTools.java"), encoding="utf-8") as f:
        phone_src = f.read()
    with open(os.path.join(base, "ToolSwitch.java"), encoding="utf-8") as f:
        switch_src = f.read()
    with open(os.path.join(base, "Routines.java"), encoding="utf-8") as f:
        max_steps = int(re.search(r"MAX_STEPS = (\d+);", f.read()).group(1))
    read_max = re.search(r"READ_MAX = (\d+);", phone_src).group(1)   # (only ever joined into a text)
    off = re.search(r"DEFAULT_OFF = new HashSet<>\(Arrays\.asList\(([^)]*)\)\)", switch_src).group(1)
    default_off = re.findall(r'"(\w+)"', off)

    t_body, t_a, t_b = body(tools_src, "JSONArray list() throws JSONException {\n        JSONArray t = new JSONArray();",
                            "PhoneTools.list(t);")
    # the two things that depend on the user's set-up, as on a fresh install: no computer, no saved routine
    t_body, n1 = re.subn(r"\(pcs\.isEmpty\(\) \? (%s)\s*:[^)]*\)" % STRING, r"\1", t_body)
    t_body, n2 = re.subn(r"\(saved\.isEmpty\(\) \? (%s)\s*:[^)]*\)" % STRING, r"\1", t_body)
    # the GitHub build's update_buddy, not F-Droid's
    t_body, n3 = re.subn(r"if \(Flavor\.FDROID\) \{.*?\} else \{(.*?)\n        \}\n", r"\1\n", t_body, flags=re.S)
    if (n1, n2, n3) != (1, 1, 1):
        raise SystemExit("Tools.list() is not shaped as expected (pcs, saved, FDROID: %r)" % ((n1, n2, n3),))
    p_body, p_a, p_b = body(phone_src, "static void list(JSONArray t) throws org.json.JSONException {", "\n    }\n")
    env = {"J": J, "A": A, "tool": tool, "str_prop": str_prop, "int_prop": int_prop, "bool_prop": bool_prop,
           "enum_prop": enum_prop, "marks_prop": marks_prop, "MAX_STEPS": max_steps, "READ_MAX": read_max,
           "t": A(), "len": len}
    for src in (t_body, p_body):
        for st in statements(src):
            if re.match(r"^String (pcs|saved) =", st):
                continue
            py = to_python(st).replace("t.length()", "len(t)")
            exec(compile(py, "<Tools.list>", "exec"), env)   # noqa: S102  (our own source text, see the docstring)
    tools = [x for x in env["t"] if x["name"] not in default_off]
    names = [x["name"] for x in tools]
    if len(set(names)) != len(names):
        raise SystemExit("a tool is listed twice")
    return tools, {"Tools.java": "l.%d-%d (list())" % (t_a - 1, t_b), "PhoneTools.java": "l.%d-%d (list())" % (p_a, p_b),
                   "left out, off by default (ToolSwitch.DEFAULT_OFF)": default_off,
                   "fixed": "no computer set up, no saved routine, the GitHub build, the background browser off"}


BROWSER_OUT = os.path.join(HERE, "phone_sim", "assets", "browser-tools.json")


def build_browser(buddy):
    """The eight tools of the background browser, BrowserTools.list() (v1.4.0). Returns (tools, sources)."""
    with open(os.path.join(os.path.expanduser(buddy), JAVA, "BrowserTools.java"), encoding="utf-8") as f:
        src = f.read()
    b, a_line, b_line = body(src, "static void list(JSONArray t) throws JSONException {", "\n    }\n")
    env = {"J": J, "A": A, "tool": tool, "str": str_prop, "integer": int_prop, "bool": bool_prop, "t": A()}
    for st in statements(b):
        exec(compile(to_python(st), "<BrowserTools.list>", "exec"), env)   # noqa: S102  (our own source text)
    return list(env["t"]), {"BrowserTools.java": "l.%d-%d (list())" % (a_line, b_line)}


def main(argv):
    if not argv:
        sys.exit(__doc__)
    bad = 0
    for out, (tools, sources) in ((OUT, build(argv[0])), (BROWSER_OUT, build_browser(argv[0]))):
        data = {"from": "Buddy (Apache-2.0), " + JAVA, "sources": sources, "tools": tools}
        text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
        if "--check" in argv:
            same = os.path.exists(out) and open(out, encoding="utf-8").read() == text
            sys.stdout.write("%s: %d tools, %s\n" % (out, len(tools), "the same as Buddy's source" if same else "DIFFERENT"))
            bad += not same
            continue
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        sys.stdout.write("%s: %d tools\n" % (out, len(tools)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
