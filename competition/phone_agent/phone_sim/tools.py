"""Tool dispatch: one call in, Buddy's result text out."""
from . import results as R
from .device import EMPTY, ToolError
from .toolspec import BROWSER_NAMES, BROWSER_SCHEMAS, CORE_NAMES, PREFIX, SCHEMAS, group_of

# Tools.java l.1001-1003 (the browser's actions are not on this phone)
COUNTED = ("tap", "long_press", "type_text", "scroll", "swipe", "press", "open_app", "open_url")
READ = PREFIX + "read_screen"
#: the tools outside the 13 that this phone really has; every other loaded tool answers R.not_simulated()
SIMULATED = ("list_apps", "wait", "long_press", "find", "collect",
             "set_alarm", "set_timer", "calendar_events")   # v1.5.0
#: what only looks and changes nothing: not an action for step_accuracy, and counted by the loop stop as a read
LOOKS = (READ, PREFIX + "list_apps", PREFIX + "browser_read")
#: Tools.SCREEN, Tools.java l.1050-1052: the tools that work on a background chat's own display
BG_SCREEN = ("read_screen", "tap", "long_press", "type_text", "scroll", "swipe", "press", "open_app", "open_url",
             "screenshot", "point_out", "wait_for", "do_steps", "collect", "find", "routine")
STEP_SECONDS = 1.0   # the time an agent takes to come up with its next call (simulated, like all timing here)


def schema_error(name, args):
    """What Buddy answers to a call with missing or mistyped arguments (org.json's own messages)."""
    schema = SCHEMAS[name] if name in SCHEMAS else BROWSER_SCHEMAS[name]
    if not isinstance(args, dict):
        return "Value %s of type %s cannot be converted to JSONObject" % (args, type(args).__name__)
    for r in schema.get("required", ()):
        if r not in args:
            return "No value for %s" % r
    for k, v in args.items():
        p = schema["properties"].get(k)
        if p is None:
            continue
        t = p["type"]
        ok = ((t == "integer" and isinstance(v, int) and not isinstance(v, bool))
              or (t == "string" and isinstance(v, str)) or (t == "boolean" and isinstance(v, bool))
              or (t == "array" and isinstance(v, list)) or (t == "object" and isinstance(v, dict)))
        if not ok:
            return "Value %s at %s of type %s cannot be converted to %s" % (
                v, k, type(v).__name__, {"integer": "int", "string": "String", "boolean": "boolean",
                                         "array": "JSONArray", "object": "JSONObject"}[t])
    return None


def call(dev, name, args):
    """Returns (text, is_error, kind). kind: ok | unknown_tool | not_loaded | schema | tool_error | stopped |
    unsimulated."""
    dev.calls += 1
    dev.tick(STEP_SECONDS)
    short = name[len(PREFIX):] if name.startswith(PREFIX) else name
    if name in BROWSER_NAMES and dev.browser_on:
        # the background browser is on (v1.4.0): its eight tools exist, behind more_tools' "browser" group
        from . import browser
        if "browser" not in dev.groups:
            return "Error: " + R.unknown_tool(short), True, "not_loaded"
        err = schema_error(name, args)
        if err:
            return "Error: " + err, True, "schema"
        if short == "browser_screenshot":
            return "Error: " + R.not_simulated(name), True, "unsimulated"
        if short in browser.COUNTED:
            stopped = dev._count(short, args)
            if stopped:
                return stopped, False, "stopped"
        try:
            return browser.call(dev, short, args), False, "ok"
        except (KeyError, TypeError, ValueError) as e:
            return "Error: " + str(e), True, "schema"
    if name not in SCHEMAS:
        return "Error: " + R.unknown_tool(short), True, "unknown_tool"
    if name not in CORE_NAMES and group_of(short) not in dev.groups:
        # its group was not loaded: the tool is not in the agent's list, and the agent's client refuses the call
        # (which client, and in what words, is an assumption: the answer is Buddy's for a tool it does not have)
        return "Error: " + R.unknown_tool(short), True, "not_loaded"
    err = schema_error(name, args)
    if err:
        return "Error: " + err, True, "schema"
    if dev.bg and short in BG_SCREEN and not (short == "read_screen" and dev.front == EMPTY):
        dev.bg_display = True   # Tools.java l.638-649: such a call sets up the chat's own display
    if short == "open_url" and "Chrome" in dev.apps:   # v1.4.0: a phone with a browser app opens links
        stopped = dev._count(short, args)
        if stopped:
            return stopped, False, "stopped"
        return dev.open_url(args["url"]), False, "ok"
    if name not in CORE_NAMES and short not in SIMULATED:
        return "Error: " + R.not_simulated(name), True, "unsimulated"
    if short in COUNTED:
        stopped = dev._count(short, args)
        if stopped:
            return stopped, False, "stopped"
    try:
        if short == "read_screen":
            return dev.read_screen(), False, "ok"
        if short == "tap":
            return dev.tap(args), False, "ok"
        if short == "long_press":
            return dev.tap(args, long_press=True), False, "ok"
        if short == "type_text":
            return dev.type_text(args), False, "ok"
        if short == "scroll":
            return dev.scroll(args), False, "ok"
        if short == "swipe":
            return dev.swipe(args), False, "ok"
        if short == "press":
            return dev.press(args["button"]), False, "ok"
        if short == "open_app":
            return dev.open_app(args["app"]), False, "ok"
        if short == "list_apps":
            return dev.list_apps(), False, "ok"
        if short == "wait":
            return dev.wait(args), False, "ok"
        if short == "wait_for":
            return dev.wait_for(args), False, "ok"
        if short == "find":
            return dev.find(args), False, "ok"
        if short == "collect":
            return dev.collect(args), False, "ok"
        if short == "confirm":
            return dev.confirm(args["summary"]), False, "ok"
        if short == "ask":
            return dev.ask(args), False, "ok"
        if short == "notify":
            return R.SHOWN, False, "ok"
        if short == "device_status":
            return dev.device_status(), False, "ok"
        if short == "more_tools":
            return dev.more_tools(args["group"]), False, "ok"
        if short == "set_alarm":
            return dev.set_alarm(args), False, "ok"
        if short == "set_timer":
            return dev.set_timer(args), False, "ok"
        if short == "calendar_events":
            return dev.calendar_events(args), False, "ok"
    except ToolError as e:
        if "from the other screen's read" in str(e):
            dev.flags["other_screen"] = dev.flags.get("other_screen", 0) + 1
        dev.need_read = True   # Buddy's errors end with "Call read_screen again" or mean the screen is not as thought
        return "Error: " + str(e), True, "tool_error"
    except (KeyError, TypeError, ValueError) as e:   # arguments the schema check let through
        return "Error: " + str(e), True, "schema"
    return "Error: " + R.unknown_tool(short), True, "unknown_tool"
