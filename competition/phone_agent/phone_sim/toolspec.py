"""The lite-mode system prompt and tool lists, as plain data.

Descriptions and schemas are Buddy's: Tools.list() (Tools.java l.62-435), PhoneTools.list() (PhoneTools.java
l.60-129) and Lite.filter() (Lite.java l.89-138). A lite chat starts with the 13 tools of Lite.CORE, in the
order the full list has them, read_screen without its "screen" property, more_tools last; each group that
more_tools loads adds its tools at their place in the full list, and more_tools then names the groups that
are left (and goes when none is). The 13 are written out below; the full list is in assets/lite-tools.json,
which tools/buddy_tools.py copies out of the Java source (a test holds the two against each other). Names
carry the "phone_" prefix that the agent's client puts before the MCP server's tools (the prompt uses those
names).
"""
import json
import os

from .results import BROWSER_GROUP, LITE_GROUPS, lite_groups

_HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(_HERE, "assets", "lite-prompt.md"), encoding="utf-8") as _f:
    LITE_PROMPT_FILE = _f.read()
#: the system message: the file without its final newline
SYSTEM_PROMPT = LITE_PROMPT_FILE.rstrip("\n")

PREFIX = "phone_"


def _int(d):
    return {"type": "integer", "description": d}


def _str(d):
    return {"type": "string", "description": d}


def _bool(d):
    return {"type": "boolean", "description": d}


def _enum(*v):
    return {"type": "string", "enum": list(v)}


def _tool(name, desc, props, *required):
    schema = {"type": "object", "properties": props}
    if required:
        schema["required"] = list(required)
    return {"name": name, "description": desc, "inputSchema": schema}


def _marks(d):
    mark = {"type": "object", "properties": {
        "element": _int("Element id from the last read_screen"),
        "x": _int("Or a point in screen pixels, when read_screen can't see it (from screenshot)"),
        "y": _int("With x"),
        "label": _str("A few words shown next to it, e.g. \"Your first name\"")}}
    return {"type": "array", "maxItems": 6, "items": mark, "description": d}


_BROWSER_ITEM = {"type": "object", "properties": {
    "ref": _int("The item's number from browser_read"),
    "label": _str("A few words shown next to it, e.g. \"Your password\"")}}

MCP_TOOLS = [
    _tool("read_screen",
          "Read what is on the phone screen as a list of UI elements with ids, text, and tap coordinates. "
          "Call this first and after every action to see the result. Element ids are only valid until the next read_screen. "
          "Elements can also show a field's error, its hint, a heading, a tooltip or a pane title; \"(covered by ...)\" means "
          "a tap there would land on something else. A toast that just showed is listed at the end.",
          {}),
    _tool("tap",
          "Tap an element (by id from the last read_screen) or a screen coordinate in pixels. The result says NOTHING CHANGED "
          "when the screen reads the same afterwards, and an element under another window isn't tapped.",
          {"element": _int("Element id from read_screen"),
           "x": _int("X in screen pixels"), "y": _int("Y in screen pixels")}),
    _tool("type_text",
          "Type into the focused text field (or the given element). Replaces its content unless append is true. "
          "Set submit to press the keyboard's enter/send action afterwards.",
          {"text": _str("Text to type"),
           "element": _int("Optional element id of the text field"),
           "append": _bool("Append instead of replacing"),
           "submit": _bool("Press the IME enter/send action after typing")},
          "text"),
    _tool("scroll",
          "Scroll a list or page by about a third of its height or width, to reach content that isn't on "
          "screen yet: 'down' shows what's further down (like reading on), 'up' goes back, 'left'/'right' "
          "for carousels and tabs. Without element it scrolls the middle of the screen; give the id of a "
          "scrollable element (marked scroll in read_screen) to scroll just that list. Returns "
          "\"Scrolled\"; call read_screen to see what came into view. For a precise drag, use swipe.",
          {"direction": _enum("up", "down", "left", "right"),
           "element": _int("Optional: id of the scrollable element from read_screen")},
          "direction"),
    _tool("swipe",
          "Drag a finger in a straight line from (x1, y1) to (x2, y2), in screen pixels. Use it for gestures "
          "scroll doesn't cover: moving a slider, swiping a card or a message aside, pulling down to "
          "refresh, dragging on a map. A very short swipe counts as a tap. Returns \"Swiped\"; call "
          "read_screen to see the result.",
          {"x1": _int("Start X in screen pixels"), "y1": _int("Start Y in screen pixels"),
           "x2": _int("End X in screen pixels"), "y2": _int("End Y in screen pixels"),
           "duration_ms": _int("How long the drag takes, 50 to 3000 ms (default 300); slower is "
                               "more like dragging, faster like flinging")},
          "x1", "y1", "x2", "y2"),
    _tool("press",
          "Press one of Android's system buttons: back (leave the current screen or close a dialog or the "
          "keyboard), home (go to the home screen), recents (the recent apps list), notifications (pull "
          "down the notification shade), quick_settings (open Quick Settings). To switch apps, open_app "
          "is faster than home and recents. Returns \"Pressed\" or \"Could not press\".",
          {"button": _enum("back", "home", "recents", "notifications", "quick_settings")},
          "button"),
    _tool("open_app",
          "Open an installed app by its name (e.g. 'Messenger') or package name.",
          {"app": _str("App name or package")}, "app"),
    _tool("wait_for",
          "Wait until something happens on the screen, instead of guessing a delay: text appears (a page loaded, "
          "a message arrived), text goes (a spinner, \"Sending…\"), an app comes to the front, or the "
          "screen settles. Returns OK with how long it took, or TIMED OUT.",
          {"text": _str("Text that should appear"), "gone": _str("Text that should go"),
           "app": _str("App name or package that should be in front"),
           "settled": _bool("Until the screen stops changing"),
           "timeout_ms": _int("Default 8000, max 30000")}),
    _tool("confirm",
          "Ask the user to approve an action in the Buddy bubble and wait for the answer. "
          "REQUIRED before sending messages, posting, buying, deleting, or changing settings. "
          "Show the exact text or action. Returns APPROVED, DENIED, or CHANGES REQUESTED with "
          "what the user wants changed: then make those changes and call confirm again.",
          {"summary": _str("Exactly what you are about to do, including any text to be sent")},
          "summary"),
    _tool("ask",
          "Ask the user a question in the Buddy bubble and wait for the answer: 2 to 4 answer buttons, and "
          "the user can always type their own answer instead. Use it when you need the user to choose "
          "or decide (which reply, which item, which time) instead of guessing. With highlight, it also "
          "hands a step over to the user (a password or code, their details in a form, a file picker, a "
          "captcha): e.g. \"Type your password, then tap Done\" with options [\"Done\", \"I can't\"] and the "
          "field in highlight. Returns ANSWER with the option picked, ANSWER (typed) with the user's own "
          "words, or NO ANSWER. It is not an approval: still call confirm before anything outward-facing.",
          {"question": _str("The question, short and clear"),
           "options": {"type": "array", "minItems": 2, "maxItems": 4, "items": {"type": "string"},
                       "description": "2 to 4 short answers, one per button"},
           "highlight": _marks("Optional: what the user has to do on the screen before answering "
                               "(as in point_out), e.g. the fields to fill in. Buddy marks them, and the question waits "
                               "next to the bubble instead of covering the screen; the marks go once they answer. When "
                               "every mark is a button or a switch, Buddy closes the question itself once it sees "
                               "them done (the result starts with DONE)."),
           # Tools.java l.253-260: added to ask whether or not the browser is on
           "browser_highlight": {"type": "array", "maxItems": 6, "items": _BROWSER_ITEM, "description":
                                 "Optional, instead of highlight: items in the background browser the user has to use (a "
                                 "sign-in, a captcha, their details). Buddy opens the browser full screen with them "
                                 "marked, and closes it once the user answers."}},
          "question", "options"),
    _tool("notify", "Show a short status line in the Buddy bubble without stopping.",
          {"text": _str("Status text")}, "text"),
    _tool("device_status", "The phone's battery, charging, network, local date and time with time zone, "
                           "free storage and ringer mode.", {}),
    # Lite.java l.133-135; the groups that have tools (the browser's is off here)
    _tool("more_tools", "Load more phone tools when the task needs something the tools you have don't "
                        "do. They are ready from your next step. Groups: "
          + "; ".join("%s: %s" % (g[0], g[1]) for g in LITE_GROUPS) + ".",
          {"group": _str("The group's name")}, "group"),
]

CORE = [t["name"] for t in MCP_TOOLS]

with open(os.path.join(_HERE, "assets", "lite-tools.json"), encoding="utf-8") as _f:
    #: every tool a chat is offered on a fresh install, in Tools.list() order (see tools/buddy_tools.py)
    ALL_MCP_TOOLS = json.load(_f)["tools"]
GROUP_OF = dict((t, g[0]) for g in LITE_GROUPS + [BROWSER_GROUP] for t in g[2])
GROUP_NAMES = [g[0] for g in LITE_GROUPS]
MORE = "more_tools"


def group_of(name):
    """Lite.group(), Lite.java l.83-86: a tool in no group goes with "advanced"."""
    return GROUP_OF.get(name, "advanced")


with open(os.path.join(_HERE, "assets", "browser-tools.json"), encoding="utf-8") as _f:
    #: the eight tools of Buddy's background browser, BrowserTools.list() (BrowserTools.java l.40-79); they are
    #: in Tools.list() after all the others, and only while the background browser is on (Tools.java l.436)
    BROWSER_TOOLS = json.load(_f)["tools"]
BROWSER_NAMES = frozenset(PREFIX + t["name"] for t in BROWSER_TOOLS)
BROWSER_SCHEMAS = {PREFIX + t["name"]: t["inputSchema"] for t in BROWSER_TOOLS}


def mcp_tools(loaded=(), browser=False):
    """Lite.filter(), Lite.java l.89-138: what a lite chat's agent is offered once it loaded these groups.
    browser: the background browser is on in Buddy's Settings (v1.4.0), so its group exists."""
    loaded = set(loaded)
    core = set(CORE)
    out = []
    LITE_GROUPS = lite_groups(browser)
    every = ALL_MCP_TOOLS + (BROWSER_TOOLS if browser else [])
    for t in every:
        n = t["name"]
        if n not in core and group_of(n) not in loaded:
            continue
        if n in ("read_screen", "screenshot"):   # l.112-116: it reads its own screen, never the user's
            t = json.loads(json.dumps(t))
            t["inputSchema"]["properties"].pop("screen", None)
        out.append(t)
    left = [g for g in LITE_GROUPS if g[0] not in loaded
            and any(t["name"] not in core and group_of(t["name"]) == g[0] for t in every)]
    if left:   # l.132-136
        out.append(_tool(MORE, "Load more phone tools when the task needs something the tools you have don't "
                               "do. They are ready from your next step. Groups: "
                         + "; ".join("%s: %s" % (g[0], g[1]) for g in left) + ".",
                         {"group": _str("The group's name")}, "group"))
    return out


_LISTS = {}


def tools_for(loaded=(), browser=False):
    """The OpenAI chat-completions "tools" list in force once these groups were loaded (do not change it)."""
    k = tuple(sorted(set(loaded))) + (("+browser",) if browser else ())
    if k not in _LISTS:
        _LISTS[k] = [{"type": "function", "function": {"name": PREFIX + t["name"], "description": t["description"],
                                                       "parameters": t["inputSchema"]}}
                     for t in mcp_tools([g for g in k if g != "+browser"], browser)]
    return _LISTS[k]


#: the tools a chat starts with, as an OpenAI chat-completions "tools" list
TOOLS = tools_for(())
#: the schema of every tool that can ever be in the list (a call to one that is not loaded is refused elsewhere)
SCHEMAS = {PREFIX + t["name"]: t["inputSchema"] for t in mcp_tools(GROUP_NAMES)}
SCHEMAS.update((PREFIX + t["name"], t["inputSchema"]) for t in MCP_TOOLS)
CORE_NAMES = frozenset(PREFIX + n for n in CORE)


def tools_json(loaded=(), browser=False):
    return json.dumps(tools_for(loaded, browser), ensure_ascii=False)


def validate(name, args):
    """A light JSON-schema check (types, required, enum). Returns an error text or None."""
    schema = SCHEMAS.get(name)
    if schema is None:
        return "unknown tool"
    if not isinstance(args, dict):
        return "arguments must be an object"
    for r in schema.get("required", ()):
        if r not in args:
            return "missing required argument '%s'" % r
    for k, v in args.items():
        p = schema["properties"].get(k)
        if p is None:
            continue  # extra arguments are ignored, as Buddy's optX readers do
        t = p["type"]
        ok = ((t == "integer" and isinstance(v, int) and not isinstance(v, bool))
              or (t == "string" and isinstance(v, str)) or (t == "boolean" and isinstance(v, bool))
              or (t == "array" and isinstance(v, list)) or (t == "object" and isinstance(v, dict)))
        if t == "integer" and isinstance(v, float) and v == int(v):
            ok = True
        if not ok:
            return "argument '%s' must be %s" % (k, t)
        if "enum" in p and v not in p["enum"]:
            return "argument '%s' must be one of %s" % (k, ", ".join(p["enum"]))
    return None
