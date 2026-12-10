"""The cleaning rules: which recorded steps become transcript steps.

``clean_episode(ep)`` returns a ``Cleaned``: the kept steps in order, the episode's status and a log with
one entry per recorded step (kept, merged, dropped or cut, with the rule's name). No screen text goes
into the log.

The one invariant: **a kept step's history is exactly the kept steps before it.** A recorded step may be
left out only when leaving it out hides nothing:

* a ``wait`` (rule ``wait``): the next read simply shows the later screen;
* a broken step after which Buddy's own comparison (``core.screen_print``) reads the same as before it
  (``<rule>:no_effect``): the phone is where the history says it is. A screen with a system panel never
  counts as the same (``same_screen``): what changes inside a panel is not read.

Any other broken step ends the episode there (status ``cut``, ``cut_reason`` = the rule): the steps before
it are kept as step rows, the episode gets no final report. Rules that break a step:

==========================  =====================================================================
``wait_hides_action``       a wait whose instruction is neither that of the last step that was not a
                            wait nor that of the next one: an instructed action was not recorded
``empty_screen``            tap, long press, typing or scroll on a screen with no listed element in
                            any App window, or with an App window Buddy cannot read (loading, splash)
``tap_unidentifiable``      the tapped element has no text or description in it or around it
                            (``identify`` below says what "around" is)
``tap_coords``              the tapped control is known but Buddy's tap on its centre would not do
                            the same (see actions.map_tap); kept as an x/y tap with keep_coords=True
``tap_ambiguous``           two clickable elements, neither inside the other, hold the tapped point,
                            and neither the drawing order nor the instruction says which was tapped
``tap_not_clickable``       nothing clickable is under the point and the element there is not
                            clearly the thing tapped
``scroll_contradicted``     the content moved the way it would for the opposite direction (the
                            paired elements' median displacement, ``content_shift``)
``tap_keyboard_key``        a tap on a key of the on-screen keyboard other than the action key
``enter_without_typing``    a tap on the keyboard's action key that does not follow a type step
``tap_unread_window``       the tap is on a window that is not read (a system panel, a window
                            without a tree)
``tap_no_element``          nothing listed holds the tapped point
``tap_no_window``           the point is outside every window
``long_press``              not one of the lite tools
``type_no_field``           typing with no text field on the screen
``type_field_unknown``      several text fields, none focused, and the screen after does not tell which
``type_password_field``     Buddy refuses to type into a password field
``open_app_no_name``        open_app without an app name
``open_app_not_opened``     after open_app no App window with a package is in front, or the launcher
                            that was in front still is
``scroll_bad_direction``    a direction that is not up, down, left or right
``scroll_list_not_listed``  the list whose content moved is not where Buddy's default scroll gesture
                            starts, and it is not among the listed elements to be named instead
``scroll_start_covered``    the same, and Buddy's gesture inside that element would start under
                            another window (the keyboard)
``unknown_action``          an action type this converter does not know
==========================  =====================================================================

Merged, not dropped: a tap on the keyboard's action key right after a type step becomes
``submit: true`` on that type call (``merged:keyboard_enter``).

Whole episodes are dropped (status ``dropped``) when: the record is malformed (``malformed``: not one
tree more than actions, or not one instruction per action); the goal is empty (``no_goal``); the last
recorded step is a wait whose instruction differs from the step before it, i.e. the instructed final
action was never recorded (``final_action_not_recorded``; with several waits at the end, any of them);
or no step is kept (``no_kept_steps``).

An episode whose last screen is empty or unreadable is kept with all its steps but as ``cut``
(``final_screen_empty``): there is nothing to check the result on, so no final report is asked for.

"Tap then back" is not filtered.
"""
from phone_sim import core, guard

from . import actions, render

NEEDS_TARGET = ("click", "long_press", "input_text", "scroll")
SCROLL_WORDING = {"down": "Scroll down to see what is further down.", "up": "Scroll back up.",
                  "left": "Scroll left.", "right": "Scroll right."}


class Step:
    """One kept step. index: the recorded step (and its tree) it comes from; call: actions.Call."""

    __slots__ = ("index", "action", "call", "screen", "instruction", "source_instruction", "merged", "ident",
                 "after_index", "changed", "package", "enter_key")

    def __init__(self, index, action, call, screen, instruction, source_instruction, ident=None):
        self.index, self.action, self.call, self.screen = index, action, call, screen
        self.instruction, self.source_instruction, self.ident = instruction, source_instruction, ident
        self.merged = []
        self.after_index = self.changed = self.package = self.enter_key = None


class Cleaned:
    __slots__ = ("episode", "status", "reason", "steps", "log", "final_index", "screens", "counts")

    def __init__(self, episode):
        self.episode = episode
        self.status, self.reason = "complete", None
        self.steps, self.log, self.counts = [], [], {}
        self.final_index = None
        self.screens = {}

    def screen(self, i):
        s = self.screens.get(i)
        if s is None:
            w, h = self.episode.size(i)
            s = self.screens[i] = render.build(self.episode.forest(i), w, h)
        return s

    def count(self, key, n=1):
        self.counts[key] = self.counts.get(key, 0) + n


def has_label(n):
    return not core.empty(n.shown_text) or not core.empty(n.desc) or not core.empty(n.tooltip)


def _labelled(n):
    for d in n.walk():
        lab = guard._short_label(d)
        if lab is not None and not guard.GENERIC.fullmatch(lab.strip()):
            return True
    return False


def _has_control(n):
    return any(d.click or d.checkable or d.edit for d in n.walk())


def identify(screen, n):
    """What a reader of the screen text can tell this element by, or None:

    ``own``         its own text, description or tooltip;
    ``inside``      a text or description of any element inside it (they are listed indented under it);
    ``beside``      "around", kept narrow: going up at most two parents (as Buddy's own rule for the label
                    beside a button, Guard.buttonLabel, does), the element's branch is the only child of
                    that parent holding anything clickable, checkable or editable, and another of the
                    parent's first 8 children carries a text or description that is not a generic word
                    (ok, button, submit, ...). A row "Wi-Fi  [switch]" passes; a toolbar "Inbox [icon]
                    [icon]" does not, since its title tells neither icon apart;
    ``only_field``  it is the only text field on the screen.
    """
    if has_label(n):
        return "own"
    for d in n.walk():
        if d is not n and has_label(d):
            return "inside"
    branch, p = n, n.parent
    for _ in range(2):
        if p is None:
            break
        others = [k for k in p.kids if k is not branch]
        if any(_has_control(k) for k in others):
            break
        if any(_labelled(k) for k in others[:8]):
            return "beside"
        branch, p = p, p.parent
    if n.edit and sum(1 for e in actions.editables(screen) if screen.id_of(e) is not None) == 1:
        return "only_field"
    return None


content_shift = actions.content_shift


def same_screen(a, b):
    """Does Buddy's own before/after comparison (Tools.screenPrint) read the same? Never with a system
    panel on either screen: a panel is not read, so a change inside it would not show."""
    if a.panel or b.panel:
        return False
    before = a.print()
    return before is not None and before == b.print()


def opened(before, after):
    """Did open_app bring an app to the front? Not when no App window with a package is there afterwards,
    and not when the launcher that was in front still is."""
    pkg = after.front_package()
    if not pkg:
        return False
    return not ("launcher" in pkg.lower() and pkg == before.front_package())


def is_empty(screen):
    return screen.app_elements() == 0 or screen.unreadable_app_window()


def _same(a, b):
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


def clean_episode(ep, keep_coords=False):
    c = Cleaned(ep)
    acts, ins = ep.actions, ep.instructions
    n = len(acts)
    types = [a.get("action_type") for a in acts]
    c.count("episodes_in")
    c.count("steps_in", n)
    for t in types:
        c.count("action_in:%s" % t)

    def drop_episode(reason):
        c.status, c.reason, c.steps = "dropped", reason, []
        c.log.append({"step": None, "verdict": "episode_dropped", "rule": reason})
        c.count("episodes_dropped")
        c.count("episode_dropped:%s" % reason)
        return render_counts(c)

    if len(ep.trees) != n + 1 or len(ins) != n or len(ep.widths) != n + 1 or len(ep.heights) != n + 1:
        return drop_episode("malformed")
    if not ep.goal.strip():
        return drop_episode("no_goal")
    if n == 0 or all(t == "wait" for t in types):
        return drop_episode("no_kept_steps")
    last = max(k for k, t in enumerate(types) if t != "wait")
    if any(not _same(ins[k], ins[last]) for k in range(last + 1, n)):
        return drop_episode("final_action_not_recorded")

    def after_index(i):
        """The screen the next read would show: the tree before the next step that is not a wait."""
        j = i + 1
        while j < n and types[j] == "wait":
            j += 1
        return j

    last_real = None        # index of the last recorded step that was not a wait
    i = 0
    while i < n:
        a, t = acts[i], types[i]
        if t == "wait":
            # the instruction of a wait is the one of the step it waits for: the last step that was not a
            # wait, or the next one. Waits before the first step hide nothing the transcript shows.
            nxt = after_index(i)
            if last_real is None or _same(ins[i], ins[last_real]) or (nxt < n and _same(ins[i], ins[nxt])):
                c.log.append({"step": i, "action": t, "verdict": "dropped", "rule": "wait"})
                c.count("dropped:wait")
                i += 1
                continue
            rule, call = "wait_hides_action", None
        else:
            screen = c.screen(i)
            call = actions.map_action(a, screen, c.screen(i + 1), ins[i])
            rule = None
            if t in ("click", "long_press"):
                c.count("tap_case:%s" % call.case)
            elif t == "input_text":
                c.count("type_case:%s" % call.case)
            elif t == "scroll" and call.why is not None:
                d = str(a.get("direction")).lower()
                c.count("scroll_evidence:%s:%s" % (d, call.why))
                if call.why == "moved_" + d:
                    rule = "scroll_contradicted"
            if t in NEEDS_TARGET and is_empty(screen):
                rule = "empty_screen"
            elif rule is not None:
                pass
            elif call.case == "keyboard_enter":
                prev = c.steps[-1] if c.steps else None
                if (prev is not None and prev.index == last_real and prev.call.tool == "type_text"
                        and not prev.call.args.get("submit")):
                    prev.call.args["submit"] = True
                    prev.enter_key = call.key
                    prev.merged.append(i)
                    prev.source_instruction += " / " + ins[i]
                    c.log.append({"step": i, "action": t, "verdict": "merged", "rule": "keyboard_enter",
                                  "into": prev.index})
                    c.count("merged:keyboard_enter")
                    last_real = i
                    i += 1
                    continue
                rule = "enter_without_typing"
            elif call.tool is None:
                if call.case in ("not_clickable", "ambiguous"):
                    c.count("tap_%s_why:%s" % (call.case, call.why))
                rule = {"keyboard_key": "tap_keyboard_key", "unread_window": "tap_unread_window",
                        "not_clickable": "tap_not_clickable", "ambiguous": "tap_ambiguous",
                        "no_element": "tap_no_element", "no_window": "tap_no_window", "long_press": "long_press",
                        "no_field": "type_no_field", "field_unknown": "type_field_unknown",
                        "password_field": "type_password_field", "open_app_no_name": "open_app_no_name",
                        "bad_direction": "scroll_bad_direction", "unlisted": "scroll_list_not_listed",
                        "start_covered": "scroll_start_covered",
                        }.get(call.case, "unknown_action")
            elif call.tool == "tap" and call.case == "coords":
                c.count("tap_coords_why:%s" % call.why)
                if not keep_coords:
                    rule = "tap_coords"
            elif call.tool == "open_app" and not opened(screen, c.screen(after_index(i))):
                rule = "open_app_not_opened"
            ident = None
            if rule is None and call.tool == "tap" and call.element is not None:
                ident = identify(screen, call.element)
                c.count("tap_identified_by:%s" % (ident or "nothing"))
                if ident is None:
                    rule = "tap_unidentifiable"
        if rule is None:
            src = ins[i]
            wording = SCROLL_WORDING[call.args["direction"]] if call.tool == "scroll" else src
            c.steps.append(Step(i, a, call, screen, wording, src, ident))
            c.log.append({"step": i, "action": t, "verdict": "kept", "rule": call.case})
            last_real = i
            i += 1
            continue
        # a broken step: leave it out if that hides nothing, else the episode ends here
        if rule != "wait_hides_action" and same_screen(c.screen(i), c.screen(after_index(i))):
            c.log.append({"step": i, "action": t, "verdict": "dropped", "rule": rule + ":no_effect"})
            c.count("dropped:%s:no_effect" % rule)
            last_real = i
            i += 1
            continue
        c.status, c.reason = "cut", rule
        c.log.append({"step": i, "action": t, "verdict": "cut", "rule": rule})
        c.count("cut:%s" % rule)
        c.count("steps_after_cut", sum(1 for x in types[i:] if x != "wait"))
        break

    if not c.steps:
        return drop_episode("no_kept_steps" if c.status != "cut" else "no_kept_steps:" + c.reason)
    # what each kept step led to: the screen the next read shows
    for k, st in enumerate(c.steps):
        if k + 1 < len(c.steps):
            st.after_index = c.steps[k + 1].index
        elif c.status == "complete":
            st.after_index = n
        else:
            st.after_index = after_index(st.merged[-1] if st.merged else st.index)
        st.changed = not same_screen(st.screen, c.screen(st.after_index))
        if st.call.tool == "open_app":
            st.package = c.screen(st.after_index).front_package() \
                or c.screen(after_index(st.index)).front_package()
    if c.status == "complete":
        c.final_index = n
        if is_empty(c.screen(n)):
            c.status, c.reason, c.final_index = "cut", "final_screen_empty", None
            c.log.append({"step": n, "action": None, "verdict": "cut", "rule": "final_screen_empty"})
            c.count("cut:final_screen_empty")
    c.count("episodes_%s" % c.status)
    c.count("steps_kept", len(c.steps))
    for st in c.steps:
        c.count("kept:%s" % st.call.tool)
        if st.call.tool == "tap":
            c.count("kept_tap:%s" % st.call.case)
            if st.call.note:
                c.count("kept_tap_with_other_control_note")
        elif st.call.tool == "type_text":
            c.count("kept_type:%s" % st.call.why)
            if actions.in_web(st.call.element):
                c.count("kept_type_in_web_page")
        elif st.call.tool == "scroll":
            c.count("kept_scroll:%s" % st.call.case)
        if not st.changed:
            c.count("kept_no_change:%s" % st.call.tool)
    return render_counts(c)


def render_counts(c):
    """What ac.render left out of the screens this episode needed."""
    c.count("screens_built", len(c.screens))
    for s in c.screens.values():
        for k, v in s.dropped.items():
            if v:
                c.count("render:%s" % k, v)
        if s.panel:
            c.count("screens_with_system_panel")
    return c
