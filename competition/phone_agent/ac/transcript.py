"""Cleaned episodes -> Buddy-format chat rows, in the shape export.py writes for the simulator.

``episode_row(cleaned, ...)`` gives one row: ``prompt`` is the conversation (system prompt, the goal as
the user turn, assistant turns with one tool call each, tool results, and for a complete episode the
final assistant message), ``tools`` the 13 lite tool schemas. ``step_rows(row)`` gives the per-step
rows: ``prompt`` the history up to a turn, ``completion`` that one assistant turn.

The turns, as the simulator's expert takes them:

* ``phone_read_screen`` before every action (its result: the recorded screen rendered by ac.render),
  except before an ``open_app`` that is the very first step (the expert opens the app at once);
* the action, with Buddy's result string from ``phone_sim.results`` (one string is not there and is
  copied from Tools.typeText here: typing into a web page's field is a paste, ``TYPED_WEB_TAIL``). The tap result names the centre of
  the element, as Buddy's does, and carries Buddy's "the point tapped is on ..., not the element you
  aimed at" note where Buddy's own hit test would see another control there (``Call.note``). When Buddy's own before/after comparison (``core.screen_print``) of
  the two recorded screens says nothing changed, the result is Buddy's NOTHING CHANGED wording, not
  "Call read_screen to see the result" (counted in the stats as ``kept_no_change``);
* for a complete episode: a last ``phone_read_screen`` of the final recorded screen, then the final
  message.

No model is called. Where a language model has to write text later, a placeholder stands in the message
and ``needs`` lists it (``message`` is the index in ``prompt``):

``needs_confirm``       before a tap that ``phone_sim.guard`` treats as risky (a risky button word, or a
                        switch or checkbox in a Settings app), and before a type call with ``submit``
                        outside a search field (Buddy's "Press Enter to send" card). The transcript holds
                        a ``phone_confirm`` call whose summary is ``CONFIRM_PLACEHOLDER`` and the result
                        "APPROVED by the user. Go ahead."; the mark carries ``kind`` (tap or enter),
                        ``app``, ``window``, ``label``, ``risk`` (the matched word, or settings_switch),
                        ``send``, ``text`` (the draft in the focused field for a send, the typed text for
                        an enter), ``key`` (for an enter: the keyboard key that was tapped, e.g. Done,
                        Next, Send), ``texts`` (the texts inside the tapped element) and the step
                        ``instruction``. A later stage writes the summary, or takes the two messages out
                        where a confirm is not wanted (the simulator's expert does not confirm "Add to
                        cart").
``needs_final_report``  the last message of a complete episode is ``FINAL_PLACEHOLDER``.
``needs_reason``        optional: one per action turn, with the step's ``instruction`` (for a scroll,
                        wording made from the action, not the recorded instruction) and, for a tap,
                        ``label`` (Buddy's label of the element), ``identified_by`` (own, inside, beside,
                        only_field: see clean.identify) and ``named`` (the instruction shares a word with
                        the element's texts). The turn's ``content`` is "" as in the simulator's rows.
"""
import json

from phone_sim import core, guard
from phone_sim import results as R
from phone_sim.toolspec import PREFIX, SYSTEM_PROMPT, TOOLS

from . import actions

#: Tools.typeText: in a web page Buddy pastes the text (not in phone_sim.results: the simulator has no
#: web pages). "Typed N characters (pasted, as this is a web page; the clipboard now holds them)."
TYPED_WEB_TAIL = " (pasted, as this is a web page; the clipboard now holds them)."
CONFIRM_PLACEHOLDER = "<<NEEDS_CONFIRM>>"
FINAL_PLACEHOLDER = "<<NEEDS_FINAL_REPORT>>"
SOURCE = "androidcontrol"


def utf16_len(s):
    """Java's String.length(), which is what "Typed N characters." counts."""
    return len(s.encode("utf-16-le")) // 2


def _norm(s):
    return " ".join((s or "").split())


def texts_in(n, limit=6):
    """The distinct texts and descriptions of an element and what is inside it, in reading order."""
    return actions.texts(n, limit)


def tap_guard(screen, call):
    """What Device._guard (Tools.guard on "Hard") would ask about for this tap, or None.
    target: the element aimed at, else what is under the point; hit: what is under the tapped point."""
    hw, hit = core.node_at(screen.windows, call.x, call.y)
    target = call.element if call.element is not None else hit
    if target is None:
        return None
    pkg = screen.window_of(target).pkg
    hp = hw.pkg if hw is not None else None
    floor = guard.floor(pkg, target) or (hit is not None and guard.floor(hp, hit))
    risky = guard.risky_label(target)
    if risky is None and hit is not None:
        risky = guard.risky_label(hit)
    if not floor and risky is None:
        return None
    send = guard.sends(target) or (hit is not None and guard.sends(hit))
    f = actions.focused_input(screen)
    draft = None if f is None or f.showing_hint else f.value
    m = guard.RISKY.search(risky.strip()) if risky is not None else None
    w = screen.window_of(target)
    return {"kind": "tap", "app": pkg, "window": w.title, "label": guard.button_label(target),
            "risk": m.group(1).lower() if m else "settings_switch", "send": bool(send),
            "text": draft if send else None, "texts": texts_in(target)}


def enter_guard(screen, call, key=None):
    """Tools.typeText with submit on "Hard": a card unless the field is a search field.
    key: the label of the keyboard's action key that was tapped (Search, Done, Next, Send, ...)."""
    field = call.element
    if actions.search_field(screen, field):
        return None
    w = screen.window_of(field)
    return {"kind": "enter", "app": w.pkg, "window": w.title, "label": R.ENTER_WHAT, "risk": "enter", "key": key,
            "send": True, "text": call.args["text"], "texts": texts_in(field),
            "web": actions.in_web(field), "browser": w.pkg in actions.BROWSERS}


def result_text(step, app_label=None):
    """Buddy's result string for a kept step."""
    call = step.call
    if call.tool == "tap":
        note = R.other_button_note(call.note[0]) if call.note else ""
        return R.tapped(call.x, call.y, note, "" if step.changed else R.NOTHING_CHANGED_TAIL)
    if call.tool == "type_text":
        text = call.args["text"]
        out = R.typed(utf16_len(text))
        if text and actions.in_web(call.element):
            out = out[:-1] + TYPED_WEB_TAIL
        got = call.key
        if got is not None:
            old = "" if call.element.showing_hint else (call.element.value or "")
            value = old + text if call.args.get("append") else text
            if _norm(got) != _norm(value):
                out += R.field_now_reads(got)
        if call.args.get("submit"):
            out += R.PRESSED_ENTER
        return out
    if call.tool == "scroll":
        return R.scrolled(call.args["direction"], step.changed)
    if call.tool == "press":
        return R.pressed(call.args["button"])
    if call.tool == "open_app":
        return R.opened(call.args["app"], step.package)
    raise ValueError("no result for %r" % (call,))


class _Chat:
    def __init__(self, goal):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": goal}]
        self.calls = 0
        self.turns = []     # (message index, kind, recorded step index or None)

    def call(self, name, args, result, kind, step=None):
        """One assistant turn with a tool call and its result, built as phone_sim.episode.Episode.call does."""
        self.calls += 1
        cid = "call_%d" % self.calls
        self.turns.append((len(self.messages), kind, step))
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": PREFIX + name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "content": result})
        return len(self.messages) - 2

    def text(self, content):
        self.turns.append((len(self.messages), "final", None))
        self.messages.append({"role": "assistant", "content": content})
        return len(self.messages) - 1


def ordered_args(call):
    """Arguments in the schema's order (text, element, append, submit; element or x, y; ...)."""
    a = call.args
    order = ("text", "direction", "element", "x", "y", "append", "submit", "button", "app")
    return {k: a[k] for k in order if k in a}


def episode_row(cleaned, split=None, subsplits=(), reasons=True):
    """One cleaned episode (complete or cut) as a row. Returns None for a dropped episode."""
    if cleaned.status == "dropped" or not cleaned.steps:
        return None
    ep = cleaned.episode
    chat = _Chat(ep.goal.strip())
    needs = []
    packages = []
    screens_chars = []
    screens_elements = []

    def read(index):
        s = cleaned.screen(index)
        chat.call("read_screen", {}, s.text, "read")
        screens_chars.append(len(s.text))
        screens_elements.append(len(s.nodes))
        p = s.front_package()
        if p and p not in packages:
            packages.append(p)

    for k, st in enumerate(cleaned.steps):
        call = st.call
        if not (k == 0 and call.tool == "open_app"):
            read(st.index)
        ask = None
        if call.tool == "tap":
            ask = tap_guard(st.screen, call)
        elif call.tool == "type_text" and call.args.get("submit"):
            ask = enter_guard(st.screen, call, st.enter_key)
        if ask is not None:
            at = chat.call("confirm", {"summary": CONFIRM_PLACEHOLDER}, R.APPROVED, "confirm", st.index)
            mark = {"mark": "needs_confirm", "message": at, "step": st.index, "instruction": st.source_instruction}
            mark.update(ask)
            needs.append(mark)
        at = chat.call(call.tool, ordered_args(call), result_text(st), "action", st.index)
        if reasons:
            mark = {"mark": "needs_reason", "message": at, "step": st.index, "instruction": st.instruction}
            if call.tool == "tap" and call.element is not None:
                mark["label"] = guard.button_label(call.element)
                mark["identified_by"] = st.ident
                mark["named"] = actions.names(st.source_instruction, " ".join(texts_in(call.element, 12)))
            needs.append(mark)
    complete = cleaned.status == "complete"
    if complete:
        read(cleaned.final_index)
        at = chat.text(FINAL_PLACEHOLDER)
        needs.append({"mark": "needs_final_report", "message": at})
    p = cleaned.screen(cleaned.steps[-1].after_index).front_package()
    if p and p not in packages:
        packages.append(p)
    return {
        "prompt": chat.messages, "tools": TOOLS, "source": SOURCE, "episode_id": ep.episode_id,
        "split": split, "subsplits": list(subsplits), "goal": ep.goal.strip(),
        "complete": complete, "cut_reason": None if complete else cleaned.reason,
        "steps": len(cleaned.steps), "recorded_steps": len(ep.actions), "packages": packages,
        "screen": list(ep.size(0)), "chars": sum(len(m["content"]) for m in chat.messages),
        "needs": needs,
        "_turns": chat.turns, "_screens_chars": screens_chars, "_screens_elements": screens_elements,
    }


def public(row):
    """The row without the working fields (those whose name starts with an underscore)."""
    return {k: v for k, v in row.items() if not k.startswith("_")}


def step_rows(row, reads=False):
    """Per-step rows of one episode row: for every action turn (and confirm turn, and the final message;
    with reads=True also every read_screen turn) the history before it and the turn itself."""
    out = []
    msgs = row["prompt"]
    meta = {k: row[k] for k in ("source", "episode_id", "split", "subsplits", "goal", "complete", "cut_reason",
                                "packages")}
    for at, kind, step in row["_turns"]:
        if kind == "read" and not reads:
            continue
        r = {"prompt": msgs[:at], "completion": [msgs[at]], "tools": row["tools"],
             "step": sum(1 for m in msgs[:at] if m["role"] == "assistant"), "turn": kind, "recorded_step": step}
        r.update(meta)
        # the marks this row depends on: placeholders in its history, and its own turn
        r["needs"] = [m for m in row["needs"] if m["message"] < at and m["mark"] == "needs_confirm"] \
            + [m for m in row["needs"] if m["message"] == at]
        out.append(r)
    return out
