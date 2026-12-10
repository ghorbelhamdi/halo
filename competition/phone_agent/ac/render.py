"""A recorded accessibility forest -> Buddy's read_screen text, through phone_sim.core's renderer.

``build(forest, width, height)`` turns the windows and nodes of one recorded screen into
``phone_sim.core.Window`` / ``Node`` objects and renders them with ``phone_sim.core.render``, so a recorded
screen and a simulated one with the same node content give the same bytes. Nothing in phone_sim is changed.

What the adapter does that ``core.render`` does not know about (each is counted in ``Screen.dropped``):

* **Invisible nodes.** Buddy's walk stops at a node whose ``isVisibleToUser()`` is false and never looks
  at its children (Tools.java ``walk``; the same in ``Guard.nodeAt``, ``print`` and ``collectEditable``).
  The simulator only ever builds visible nodes, so the test is made here: such a node and its whole
  subtree are left out.
* **Broken trees.** A window's tree is walked from its first recorded node along ``child_ids`` with a
  visited set: a node named twice (a cycle or a shared child) is taken once (``repeated_node``), an
  unknown child id is skipped (``unknown_child``), nodes no parent names are never reached.
* **The status bar** (privacy and noise). In a System window of ``com.android.systemui`` in the top half
  of the screen, only the subtrees of the nodes whose resource id is in ``STATUS_KEEP_IDS`` (clock, system
  icons, battery, Wi-Fi and mobile signal) are read. Left out: the notification icons (the subtree of an id
  in ``NOTIFICATION_IDS``, or any node described as "<app> notification: <text>": counted as
  ``notification``) and every other node that would have been listed (a heads-up notification's text in
  the bar, a privacy chip, a carrier name: ``status_other``).
* **System panels.** When such a window is more than a status bar (the notification shade, Quick
  Settings, a heads-up notification, a system dialog: its bounds, or a node in it that would be listed,
  reach below a tenth of the screen height), none of it is read: the window keeps its place, layer and
  bounds, so it still covers what is under it and takes the taps, but it has no root, which is how a
  window Buddy cannot read looks to ``core.render`` (a System window without a root prints nothing).
  ``Screen.panel`` is set (``system_panel``).
  A SystemUI window in the bottom half of the screen that is not the navigation bar but would list
  something (the clipboard preview with the copied text, a rotation suggestion) is a panel as well.
* Every other window is read as recorded: App windows, the keyboard (its keys are in the recording and are
  used to recognise the Enter key; ``core.render`` only prints the keyboard line), the navigation bar
  (a SystemUI window in the bottom half with a Back, Home or Recents button) and System windows of other
  packages (chat heads, overlays).

What the recording does not hold, and how it is filled in:

* ``isShowingHintText``: taken as true when an editable node has a hint and its text is empty or equal to
  the hint. Then the line reads ``"<hint>" (hint)``, as Buddy's does for a field showing its hint.
* heading, error, state description and pane title are not recorded: never printed.
* a window title of "" is taken as no title (the recording cannot tell "" from null).
* the screen size is the screenshot's size (Buddy prints the display metrics).
"""
import re

from phone_sim import core

WINDOW_KIND = {1: core.APP, 2: core.IME, 3: core.SYSTEM, 4: core.OVERLAY, 5: "Divider"}   # else "Other"
SYSTEMUI = "com.android.systemui"

#: resource ids (after ":id/") whose subtree is all that is read of a status bar
STATUS_KEEP_IDS = frozenset(("clock", "system_icons", "statusIcons", "battery", "battery_percentage_view",
                             "wifi_combo", "wifi_signal", "mobile_combo", "mobile_signal"))
#: resource ids whose subtree holds the notification icons
NOTIFICATION_IDS = frozenset(("notification_icon_area", "notification_icon_area_inner", "notificationIcons",
                              "notification_icon_container"))
#: a status-bar icon's description: "Gmail notification: 6 new messages"
NOTIFICATION_DESC = re.compile(r"^.{0,80}\bnotification: ", re.S | re.I)

COUNTERS = ("repeated_node", "unknown_child", "notification", "status_other", "system_panel")


def rid_name(rid):
    """'com.android.systemui:id/clock' -> 'clock'."""
    return rid.rsplit("/", 1)[-1] if rid else ""


def is_notification(d):
    """A status-bar notification icon, or the container of them."""
    if rid_name(d["view_id_resource_name"]) in NOTIFICATION_IDS:
        return True
    return bool(d["content_description"]) and bool(NOTIFICATION_DESC.match(d["content_description"]))


def _listed(d):
    """Would Buddy list this node (Tools.walk's `interesting`), as far as the recording tells?"""
    return bool(d["text"].strip() or d["content_description"].strip() or d["tooltip_text"].strip()
                or d["is_clickable"] or d["is_editable"] or d["is_scrollable"] or d["is_checkable"]
                or d["is_long_clickable"])


class Screen:
    """One recorded screen, rendered. windows: phone_sim.core.Window list in recorded order;
    text, nodes: what core.render returned (nodes[i] is element i)."""

    __slots__ = ("windows", "width", "height", "dropped", "text", "nodes", "ids", "panel", "_print")

    def __init__(self, windows, width, height, dropped, panel):
        self.windows, self.width, self.height, self.dropped, self.panel = windows, width, height, dropped, panel
        self.text, self.nodes = core.render(windows, width, height)
        self.ids = {id(n): i for i, n in enumerate(self.nodes)}
        self._print = False

    def id_of(self, n):
        """The element id read_screen gave this node, or None when it is not listed."""
        return self.ids.get(id(n))

    def window_of(self, n):
        return self.windows[n.meta["w"]]

    @property
    def keyboard(self):
        return any(w.type == core.IME for w in self.windows)

    def app_elements(self):
        """How many listed elements belong to App windows."""
        return sum(1 for n in self.nodes if self.windows[n.meta["w"]].type == core.APP)

    def unreadable_app_window(self):
        """An App window without a tree: Buddy says it cannot read it."""
        return any(w.type == core.APP and w.root is None for w in self.windows)

    def front_package(self):
        """The package of the active App window, else of the first App window that has one."""
        best = None
        for w in self.windows:
            if w.type != core.APP or not w.pkg:
                continue
            if w.active:
                return w.pkg
            if best is None:
                best = w.pkg
        return best

    def print(self):
        """Tools.screenPrint: what Buddy compares before and after an action."""
        if self._print is False:
            self._print = core.screen_print(self.windows, self.width, self.height)
        return self._print


def _node(d, w_index):
    edit = d["is_editable"]
    text = d["text"] if d["text"] != "" else None
    hint = d["hint_text"] if d["hint_text"] != "" else None
    n = core.Node(d["class_name"] if d["class_name"] != "" else None, None if edit else text, d["bounds"])
    if edit:
        n.edit = True
        n.hint = hint
        # isShowingHintText is not recorded: a field showing its hint reports the hint as its text
        n.value = None if (hint is not None and (text is None or text == hint)) else text
    n.desc = d["content_description"] if d["content_description"] != "" else None
    n.tooltip = d["tooltip_text"] if d["tooltip_text"] != "" else None
    n.click, n.longclick = d["is_clickable"], d["is_long_clickable"]
    n.password, n.scroll = d["is_password"], d["is_scrollable"]
    n.checkable, n.checked = d["is_checkable"], d["is_checked"]
    n.focused, n.selected, n.enabled = d["is_focused"], d["is_selected"], d["is_enabled"]
    n.rid = d["view_id_resource_name"] or None
    n.meta = {"w": w_index, "uid": d["unique_id"], "z": d["drawing_order"]}
    return n


def _walk(wd, dropped):
    """The visible records of one window, parents before children: yields (record, parent record or None).
    The caller may send True to skip the record's subtree."""
    nodes = wd["nodes"]
    if not nodes or not nodes[0]["is_visible_to_user"]:
        return
    by_id = {}
    for d in nodes:
        by_id.setdefault(d["unique_id"], d)       # an id recorded twice: the first record wins
    first = nodes[0]
    seen = {first["unique_id"]}
    stack = [(first, None)]
    while stack:
        d, parent = stack.pop()
        skip = yield d, parent
        if skip:
            yield None
            continue
        kids = []
        for cid in d["child_ids"]:
            c = by_id.get(cid)
            if c is None:
                dropped["unknown_child"] += 1
            elif cid in seen:
                dropped["repeated_node"] += 1
            else:
                seen.add(cid)
                if c["is_visible_to_user"]:
                    kids.append((c, d))
        stack.extend(reversed(kids))


def _tree(wd, w_index, dropped):
    """A window read as recorded: its visible tree as core.Node objects, or None."""
    made = {}
    root = None
    for d, parent in _walk(wd, dropped):
        n = _node(d, w_index)
        made[id(d)] = n
        if parent is None:
            root = n
        else:
            made[id(parent)].add(n)
    return root


def _status_scan(wd, height, dropped_probe):
    """Is this SystemUI window more than a status bar? True when its bounds, or a node outside the kept
    zones that would be listed, reach below a tenth of the screen height."""
    limit = height // 10
    l, t, r, b = wd["bounds"]
    if b - t > limit:
        return True
    it = _walk(wd, dropped_probe)
    for d, parent in it:
        if rid_name(d["view_id_resource_name"]) in STATUS_KEEP_IDS or is_notification(d):
            it.send(True)
            continue
        if _listed(d) and d["bounds"][3] > limit:
            return True
    return False


def _status_tree(wd, w_index, dropped):
    """The status bar: only the kept zones are read."""
    made = {}
    root = None
    zone = set()          # ids of records inside a kept zone
    it = _walk(wd, dropped)
    for d, parent in it:
        inside = parent is not None and id(parent) in zone
        if not inside:
            if is_notification(d):
                dropped["notification"] += 1
                it.send(True)
                continue
            if rid_name(d["view_id_resource_name"]) in STATUS_KEEP_IDS:
                inside = True
            elif _listed(d) and parent is not None:
                dropped["status_other"] += 1
                it.send(True)
                continue
        if inside:
            zone.add(id(d))
        n = _node(d, w_index)
        if not inside:
            # a plain container on the way to the kept zones (the root too): it prints nothing
            n.text = n.desc = n.tooltip = None
            n.click = n.longclick = n.scroll = n.checkable = n.edit = False
        made[id(d)] = n
        if parent is None:
            root = n
        else:
            made[id(parent)].add(n)
    return root


NAV_IDS = frozenset(("back", "home", "home_button", "recent_apps"))


def window_mode(wd, height):
    """How a window is read: 'plain' (as recorded), 'status' (a SystemUI System window in the top half of
    the screen: the status bar, unless it turns out to be a panel) or 'panel' (not read). In the bottom
    half only the navigation bar (a window with a Back, Home or Recents button) is SystemUI's to be read;
    any other SystemUI window there that would list something (the clipboard preview, a rotation
    suggestion) is a panel."""
    if wd["window_type"] != 3 or not wd["nodes"] or wd["nodes"][0]["package_name"] != SYSTEMUI:
        return "plain"
    if wd["bounds"][1] < height // 2:
        return "status"
    visible = [d for d in wd["nodes"] if d["is_visible_to_user"]]
    if any(rid_name(d["view_id_resource_name"]) in NAV_IDS for d in visible):
        return "plain"
    return "panel" if any(_listed(d) for d in visible) else "plain"


def build(forest, width, height):
    """forest: reader.forest() output. Returns a Screen."""
    dropped = dict.fromkeys(COUNTERS, 0)
    windows = []
    panel = False
    for i, wd in enumerate(forest):
        kind = WINDOW_KIND.get(wd["window_type"], "Other")
        pkg = wd["nodes"][0]["package_name"] if wd["nodes"] else ""
        mode = window_mode(wd, height)
        if mode == "panel" or (mode == "status" and _status_scan(wd, height, dict.fromkeys(COUNTERS, 0))):
            panel = True
            dropped["system_panel"] += 1
            root = None
        elif mode == "status":
            root = _status_tree(wd, i, dropped)
        else:
            root = _tree(wd, i, dropped)
        windows.append(core.Window(kind, pkg or None, root, wd["bounds"], wd["layer"],
                                   title=wd["title"] if wd["title"] != "" else None, active=wd["is_active"],
                                   wid=wd["id"]))
    return Screen(windows, width, height, dropped, panel)
