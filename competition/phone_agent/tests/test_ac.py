"""Tests of the AndroidControl converter (ac/). Standard library only.

The synthetic tests build their own protobuf bytes with the little encoder below, so the reader is
checked against bytes it did not produce. Tests that need the recorded sample
(ac_data/sample60.tfrecord.gz, not in git) are skipped when it is absent.
"""
import contextlib
import gzip
import io
import json
import os
import struct
import tempfile
import unittest

from ac import actions, clean, convert, reader, render, transcript
from phone_sim import core
from phone_sim import results as R
from phone_sim.toolspec import PREFIX, SYSTEM_PROMPT, TOOLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "ac_data", "sample60.tfrecord.gz")
SPLITS = os.path.join(ROOT, "ac_data", "splits.json")
SUBSPLITS = os.path.join(ROOT, "ac_data", "test_subsplits.json")
GOLDEN = os.path.join(ROOT, "ac", "testdata", "golden_episode0.json")
HAVE_SAMPLE = os.path.exists(SAMPLE) and os.path.exists(SPLITS) and os.path.exists(SUBSPLITS)
SYSUI = "com.android.systemui"
W, H = 1080, 2400


# ------------------------------------------------------------------ a tiny protobuf encoder

def vint(v):
    v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def fv(num, v):
    return vint(num << 3) + vint(int(v))


def fb(num, b):
    if isinstance(b, str):
        b = b.encode("utf-8")
    return vint(num << 3 | 2) + vint(len(b)) + b


def enc_rect(r):
    return b"".join(fv(i + 1, v) for i, v in enumerate(r))


_STR = {"class_name": 3, "content_description": 4, "hint_text": 5, "package_name": 6, "text": 7,
        "view_id_resource_name": 10, "tooltip_text": 31}
_BOOL = {"is_checkable": 12, "is_checked": 13, "is_clickable": 14, "is_editable": 15, "is_enabled": 16,
         "is_focusable": 17, "is_focused": 18, "is_long_clickable": 19, "is_password": 20, "is_scrollable": 21,
         "is_selected": 22, "is_visible_to_user": 23}


def enc_node(d, packed=False):
    out = fv(1, d["unique_id"]) + fb(2, enc_rect(d["bounds"]))
    for k, num in _STR.items():
        out += fb(num, d.get(k, ""))
    for k, num in _BOOL.items():
        out += fv(num, 1 if d.get(k) else 0)
    out += fv(30, d.get("drawing_order", 0))
    kids = d.get("child_ids", [])
    if packed:
        if kids:
            out += fb(25, b"".join(vint(k) for k in kids))
    else:
        out += b"".join(fv(25, k) for k in kids)
    return out


def enc_window(w, packed=False):
    tree = b"".join(fb(1, enc_node(n, packed)) for n in w["nodes"])
    return (fb(1, enc_rect(w["bounds"])) + fv(3, w["id"]) + fv(4, w["layer"]) + fb(5, w["title"])
            + fv(6, w["window_type"]) + fv(8, 1 if w["is_active"] else 0) + fb(11, tree))


def enc_forest(windows, packed=False):
    return b"".join(fb(1, enc_window(w, packed)) for w in windows)


def enc_example(features):
    """features: {name: ("bytes", [bytes...]) | ("int64", [ints], packed)}"""
    entries = b""
    for name, spec in features.items():
        if spec[0] == "bytes":
            feat = fb(1, b"".join(fb(1, x) for x in spec[1]))
        else:
            vals = spec[1]
            feat = fb(3, fb(1, b"".join(vint(v) for v in vals)) if spec[2] else b"".join(fv(1, v) for v in vals))
        entries += fb(1, fb(1, name) + fb(2, feat))
    return fb(1, entries)


def tfrecord(payloads):
    return b"".join(struct.pack("<Q", len(p)) + b"\0\0\0\0" + p + b"\0\0\0\0" for p in payloads)


# ------------------------------------------------------------------ builders for synthetic screens

def T(cls, bounds, text="", kids=(), **kw):
    """A node spec: (class, bounds, text, children, other fields). Short names for the usual flags."""
    short = {"desc": "content_description", "hint": "hint_text", "rid": "view_id_resource_name",
             "click": "is_clickable", "edit": "is_editable", "focused": "is_focused", "scroll": "is_scrollable",
             "checkable": "is_checkable", "checked": "is_checked", "password": "is_password",
             "selected": "is_selected", "longclick": "is_long_clickable", "tooltip": "tooltip_text"}
    d = {"class_name": cls, "bounds": bounds, "text": text, "is_visible_to_user": True, "is_enabled": True}
    for k, v in kw.items():
        d[short.get(k, k)] = v
    d["_kids"] = list(kids)
    return d


def flatten(spec, pkg):
    """Nested specs -> the recorded form: a flat node list with unique ids and child_ids."""
    out = []

    def go(s):
        d = {k: v for k, v in s.items() if k != "_kids"}
        d["unique_id"] = len(out)
        d.setdefault("package_name", pkg)
        out.append(d)
        d["child_ids"] = [go(c) for c in s["_kids"]]
        return d["unique_id"]
    go(spec)
    return out


def window(spec, pkg="org.example.app", type=1, bounds=(0, 0, W, H), layer=0, title="Example", active=True, id=7):
    return {"nodes": flatten(spec, pkg) if spec is not None else [], "window_type": type, "bounds": bounds,
            "layer": layer, "title": title, "is_active": active, "id": id}


def status_bar(extra=()):
    spec = T("android.widget.FrameLayout", (0, 0, W, 136), kids=[
        T("android.widget.TextView", (145, 1, 229, 136), "8:41", desc="8:41 AM", rid=SYSUI + ":id/clock"),
        T("android.widget.FrameLayout", (229, 1, 461, 136), rid=SYSUI + ":id/notification_icon_area", kids=[
            T("android.widget.ImageView", (229, 1, 287, 136), desc="Mail notification: Lunch at noon with Sam Doe"),
            T("android.widget.ImageView", (287, 1, 345, 136), desc="Chat notification: Rent is due on Friday")]),
        T("android.widget.LinearLayout", (924, 1, 1006, 136), rid=SYSUI + ":id/system_icons", kids=[
            T("android.widget.FrameLayout", (924, 39, 970, 97), desc="Wifi three bars.", rid=SYSUI + ":id/wifi_combo"),
            T("android.widget.LinearLayout", (986, 1, 1006, 136), desc="Battery 80 percent.", rid=SYSUI + ":id/battery")]),
    ] + list(extra))
    return window(spec, pkg=SYSUI, type=3, bounds=(0, 0, W, 136), layer=1, title="", active=False, id=5)


def app(*kids, **kw):
    return window(T("android.widget.FrameLayout", (0, 136, W, H), kids=kids), **kw)


def keyboard(enter="Search"):
    spec = T("android.widget.FrameLayout", (0, 1500, W, H), kids=[
        T("android.view.View", (0, 1500, W, 2274), kids=[]),
        T("android.widget.FrameLayout", (10, 1700, 110, 1800), desc="q", click=True),
        T("android.widget.FrameLayout", (950, 2150, 1070, 2270), desc=enter, click=True)])
    return window(spec, pkg="com.example.keyboard", type=2, bounds=(0, 1500, W, H), layer=2, title="Keyboard",
                  active=False, id=9)


def button(text, bounds, **kw):
    return T("android.widget.Button", bounds, text, click=True, **kw)


def label(text, bounds, **kw):
    return T("android.widget.TextView", bounds, text, **kw)


def field(bounds, text="", hint="", **kw):
    return T("android.widget.EditText", bounds, text, hint=hint, edit=True, click=True, **kw)


def screen(*windows):
    """The windows as recorded bytes, read back and rendered."""
    return render.build(reader.forest(enc_forest(list(windows))), W, H)


def episode(steps, final, goal="Do the thing", eid=1):
    """steps: [(forest, action dict, instruction)]; final: the last forest."""
    forests = [s[0] for s in steps] + [final]
    return reader.Episode(eid, goal, [s[1] for s in steps], [s[2] for s in steps],
                          [enc_forest(f) for f in forests], [W] * len(forests), [H] * len(forests))


def click(x, y):
    return {"action_type": "click", "x": x, "y": y}


HOME = [status_bar(), app(label("Apps", (40, 200, 300, 280)), button("Example", (40, 400, 300, 500)),
                          pkg="com.example.launcher", title="Launcher")]
LIST = [status_bar(), app(label("Inbox", (40, 200, 300, 280)), button("Compose", (40, 400, 300, 500)),
                          button("Archive", (40, 600, 300, 700)))]
COMPOSE = [status_bar(), app(label("New message", (40, 200, 500, 280)),
                             field((40, 400, 1040, 500), "", "Message", focused=True),
                             button("Send", (800, 600, 1040, 700)))]
TYPED = [status_bar(), app(label("New message", (40, 200, 500, 280)),
                           field((40, 400, 1040, 500), "See you at 5", "Message", focused=True),
                           button("Send", (800, 600, 1040, 700)))]
SENT = [status_bar(), app(label("Inbox", (40, 200, 300, 280)), label("See you at 5", (40, 400, 800, 480)),
                          button("Compose", (40, 600, 300, 700)))]
EMPTY = [status_bar(), app()]
OPEN = {"action_type": "open_app", "app_name": "Example"}


def calls(row):
    out = []
    for m in row["prompt"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            f = m["tool_calls"][0]["function"]
            out.append((f["name"][len(PREFIX):], json.loads(f["arguments"])))
    return out


def run_convert(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        convert.main(args)
    return json.loads(buf.getvalue())


def tree_files(root):
    out = {}
    for d, _, names in os.walk(root):
        for n in names:
            with open(os.path.join(d, n), "rb") as f:
                out[os.path.relpath(os.path.join(d, n), root)] = f.read()
    return out


# ------------------------------------------------------------------ 1. the wire decoder

class Wire(unittest.TestCase):
    def test_varint(self):
        self.assertEqual(reader.varint(b"\x00", 0), (0, 1))
        self.assertEqual(reader.varint(b"\x7f", 0), (127, 1))
        self.assertEqual(reader.varint(b"\x80\x01", 0), (128, 2))
        self.assertEqual(reader.varint(b"\xac\x02", 0), (300, 2))          # the protobuf documentation's example
        self.assertEqual(reader.varint(b"\xff" * 9 + b"\x01", 0), ((1 << 64) - 1, 10))
        self.assertEqual(reader.signed(reader.varint(b"\xff" * 9 + b"\x01", 0)[0]), -1)
        with self.assertRaises(reader.WireError):
            reader.varint(b"\x80", 0)
        with self.assertRaises(reader.WireError):
            reader.varint(b"\xff" * 11, 0)

    def test_fields_of_every_wire_type(self):
        # 08 96 01: field 1 varint 150; 12 07 "testing": field 2 bytes (both from the protobuf documentation)
        buf = b"\x08\x96\x01" + b"\x12\x07testing" + b"\x1d\x01\x02\x03\x04" + b"\x21" + bytes(range(8))
        got = [(n, w, bytes(v) if not isinstance(v, int) else v) for n, w, v in reader.fields(buf)]
        self.assertEqual(got, [(1, 0, 150), (2, 2, b"testing"), (3, 5, b"\x01\x02\x03\x04"), (4, 1, bytes(range(8)))])

    def test_broken_messages_raise(self):
        for bad in (b"\x12\x07test", b"\x1d\x01", b"\x21\x01\x02", b"\x0b", b"\x00\x01"):
            with self.assertRaises(reader.WireError):
                list(reader.fields(bad))

    def test_rect_with_negative_numbers(self):
        self.assertEqual(reader.rect(enc_rect((-5, 0, 1080, 136))), (-5, 0, 1080, 136))
        # an int32 written as four bytes' worth of varint, without sign extension
        self.assertEqual(reader.rect(fv(1, 0xFFFFFFFB) + fv(3, 7)), (-5, 0, 7, 0))

    def test_node_child_ids_packed_and_not(self):
        d = {"unique_id": 3, "bounds": (1, 2, 30, 40), "class_name": "android.widget.Button", "text": "Günstig ✓",
             "content_description": "d", "is_clickable": True, "is_visible_to_user": True, "child_ids": [4, 5, 300]}
        for packed in (False, True):
            n = reader.node(enc_node(d, packed))
            self.assertEqual(n["child_ids"], [4, 5, 300])
            self.assertEqual((n["unique_id"], n["bounds"], n["class_name"], n["text"]),
                             (3, (1, 2, 30, 40), "android.widget.Button", "Günstig ✓"))
            self.assertTrue(n["is_clickable"] and n["is_visible_to_user"])
            self.assertFalse(n["is_editable"] or n["is_enabled"])

    def test_node_field_numbers(self):
        # hand-written bytes, field numbers from android_accessibility_node_info.proto
        buf = (b"\x08\x07"                      # 1 unique_id = 7
               + b"\x2a\x02hi"                  # 5 hint_text
               + b"\x3a\x03abc"                 # 7 text
               + b"\x52\x04a:id"                # 10 view_id_resource_name
               + b"\x78\x01"                    # 15 is_editable
               + b"\x90\x01\x01"                # 18 is_focused
               + b"\xa0\x01\x01"                # 20 is_password
               + b"\xb8\x01\x01"                # 23 is_visible_to_user
               + b"\xc2\x01\x02\x08\x10"        # 24 actions (one message, counted)
               + b"\xc8\x01\x09"                # 25 child_ids, not packed
               + b"\xca\x01\x02\x0a\x0b"        # 25 child_ids, packed
               + b"\xd8\x01\x04"                # 27 depth
               + b"\xfa\x01\x03tip")            # 31 tooltip_text
        n = reader.node(buf)
        self.assertEqual((n["unique_id"], n["hint_text"], n["text"], n["view_id_resource_name"]), (7, "hi", "abc", "a:id"))
        self.assertTrue(n["is_editable"] and n["is_focused"] and n["is_password"] and n["is_visible_to_user"])
        self.assertEqual((n["child_ids"], n["depth"], n["tooltip_text"], n["n_actions"]), ([9, 10, 11], 4, "tip", 1))

    def test_window_and_forest(self):
        w = window(T("a.B", (0, 0, 10, 10), "x", kids=[T("a.C", (1, 1, 5, 5), "y")]), title="Title", layer=3, id=42)
        for packed in (False, True):
            f = reader.forest(enc_forest([w, status_bar()], packed))
            self.assertEqual(len(f), 2)
            self.assertEqual((f[0]["title"], f[0]["layer"], f[0]["id"], f[0]["window_type"], f[0]["is_active"]),
                             ("Title", 3, 42, 1, True))
            self.assertEqual([n["text"] for n in f[0]["nodes"]], ["x", "y"])
            self.assertEqual(f[0]["nodes"][0]["child_ids"], [1])
            self.assertEqual((f[1]["window_type"], f[1]["bounds"]), (3, (0, 0, W, 136)))

    def test_example_features(self):
        ex = enc_example({"goal": ("bytes", [b"Open it"]), "episode_id": ("int64", [77], True),
                          "screenshot_widths": ("int64", [1080, 1080], False),
                          "screenshots": ("bytes", [b"\x89PNG" * 100]), "actions": ("bytes", [b"{}", b"{}"])})
        got = reader.example(ex)
        self.assertEqual(got["goal"], [b"Open it"])
        self.assertEqual(got["episode_id"], [77])
        self.assertEqual(got["screenshot_widths"], [1080, 1080])
        self.assertEqual(got["screenshots"], [])                 # skipped, not copied
        self.assertEqual(got["actions"], [b"{}", b"{}"])
        neg = reader.example(enc_example({"n": ("int64", [-3], True)}))
        self.assertEqual(neg["n"], [-3])


# ------------------------------------------------------------------ 2. the record reader

class Records(unittest.TestCase):
    def _write(self, data, gz):
        fd, path = tempfile.mkstemp()
        os.close(fd)
        self.addCleanup(os.remove, path)
        with (gzip.open(path, "wb") if gz else open(path, "wb")) as f:
            f.write(data)
        return path

    def test_gzip_and_plain_by_magic_bytes(self):
        payloads = [b"one", b"", b"three" * 1000]
        for gz in (True, False):
            path = self._write(tfrecord(payloads), gz)        # no .gz suffix either way
            self.assertEqual(list(reader.records(path)), payloads)

    def test_truncated_final_record(self):
        full = tfrecord([b"first", b"second-record"])
        first_len = len(tfrecord([b"first"]))
        for gz in (True, False):
            for cut in range(first_len + 1, len(full)):
                path = self._write(full[:cut], gz)
                said = []
                self.assertEqual(list(reader.records(path, on_truncated=said.append)), [b"first"])
                self.assertEqual(len(said), 1)
                with self.assertRaises(reader.Truncated):
                    list(reader.records(path, strict=True))
        # a gzip stream that itself stops short
        path = self._write(full, True)
        with open(path, "rb") as f:
            raw = f.read()
        with open(path, "wb") as f:
            f.write(raw[:len(raw) - 9])
        self.assertIn(list(reader.records(path)), ([b"first"], [b"first", b"second-record"], []))

    def test_episode_from_bytes(self):
        ex = enc_example({
            "episode_id": ("int64", [5], True), "goal": ("bytes", ["Öffne die App".encode()]),
            "actions": ("bytes", [json.dumps(OPEN).encode(), b"not json"]),
            "step_instructions": ("bytes", [b"Open", b"Then"]),
            "accessibility_trees": ("bytes", [enc_forest(HOME), enc_forest(LIST), enc_forest(LIST)]),
            "screenshot_widths": ("int64", [W, W, W], True), "screenshot_heights": ("int64", [H, H, H], True)})
        path = self._write(tfrecord([ex]), True)
        eps = list(reader.episodes(path))
        self.assertEqual(len(eps), 1)
        ep = eps[0]
        self.assertEqual((ep.episode_id, ep.goal, ep.instructions), (5, "Öffne die App", ["Open", "Then"]))
        self.assertEqual(ep.actions, [OPEN, {"action_type": "unparsed"}])
        self.assertEqual(ep.size(1), (W, H))
        self.assertEqual(ep.forest(1)[1]["nodes"][2]["text"], "Compose")

    @unittest.skipUnless(HAVE_SAMPLE, "ac_data sample not present")
    def test_sample(self):
        n = acts = trees = 0
        types = set()
        for ep in reader.episodes(SAMPLE):
            n += 1
            acts += len(ep.actions)
            trees += len(ep.trees)
            self.assertEqual(len(ep.trees), len(ep.actions) + 1)
            self.assertEqual(len(ep.instructions), len(ep.actions))
            self.assertEqual(len(ep.widths), len(ep.trees))
            types.update(a["action_type"] for a in ep.actions)
            self.assertTrue(ep.goal)
        self.assertEqual((n, acts, trees), (60, 353, 413))
        self.assertEqual(types, {"click", "long_press", "scroll", "input_text", "open_app", "navigate_back", "wait"})
        ep = next(reader.episodes(SAMPLE))
        f = ep.forest(0)
        self.assertTrue(all(w["window_type"] in (1, 2, 3) for w in f))
        self.assertTrue(any(nd["view_id_resource_name"].endswith(":id/clock") for w in f for nd in w["nodes"]))


# ------------------------------------------------------------------ 3. the renderer

def core_app_window():
    """The same content as APP_SPEC below, built by hand with phone_sim.core."""
    N = core.Node
    root = N("android.widget.FrameLayout", None, (0, 136, W, H), kids=[
        N("android.widget.TextView", "Inbox", (40, 200, 300, 280)),
        N("android.widget.LinearLayout", None, (0, 300, W, 500), click=True, kids=[
            N("android.widget.TextView", 'Say "hi"\nnow', (40, 320, 700, 400)),
            N("android.widget.Switch", None, (900, 340, 1040, 460), click=True, checkable=True, checked=True)]),
        N("android.widget.EditText", None, (40, 600, 1040, 700), edit=True, click=True, hint="Search mail"),
        N("android.widget.EditText", None, (40, 800, 1040, 900), edit=True, click=True, hint="Name", value="Ana",
          focused=True),
        N("android.widget.EditText", None, (40, 1000, 1040, 1100), edit=True, password=True, value="••••"),
        N("android.widget.ImageButton", None, (900, 2200, 1040, 2340), click=True, longclick=True, desc="More",
          tooltip="More options", enabled=False, selected=True),
        N("androidx.recyclerview.widget.RecyclerView", None, (0, 1200, W, 2100), scroll=True, kids=[
            N("android.widget.TextView", "x" * 200, (40, 1700, 1040, 1800))]),
    ])
    return core.Window(core.APP, "org.example.app", root, (0, 136, W, H), 0, title="Example", active=True)


APP_SPEC = T("android.widget.FrameLayout", (0, 136, W, H), kids=[
    label("Inbox", (40, 200, 300, 280)),
    T("android.widget.LinearLayout", (0, 300, W, 500), click=True, kids=[
        label('Say "hi"\nnow', (40, 320, 700, 400)),
        T("android.widget.Switch", (900, 340, 1040, 460), click=True, checkable=True, checked=True),
        T("android.widget.TextView", (40, 420, 700, 480), "not visible", is_visible_to_user=False, kids=[
            label("child of an invisible node", (40, 420, 700, 480))])]),
    field((40, 600, 1040, 700), "Search mail", "Search mail"),
    field((40, 800, 1040, 900), "Ana", "Name", focused=True),
    T("android.widget.EditText", (40, 1000, 1040, 1100), "••••", edit=True, password=True),
    T("android.widget.ImageButton", (900, 2200, 1040, 2340), click=True, longclick=True, desc="More",
      tooltip="More options", is_enabled=False, selected=True),
    T("androidx.recyclerview.widget.RecyclerView", (0, 1200, W, 2100), scroll=True, kids=[
        label("x" * 200, (40, 1700, 1040, 1800))]),
])


class Render(unittest.TestCase):
    def test_same_bytes_as_phone_sim_core(self):
        ime = core.Window(core.IME, "com.example.keyboard", core.Node("android.widget.FrameLayout", None,
                                                                    (0, 1500, W, H)), (0, 1500, W, H), 2,
                          title="Keyboard")
        want, nodes = core.render([ime, core_app_window()], W, H)
        s = screen(keyboard(), window(APP_SPEC))
        self.assertEqual(s.text, want)
        self.assertEqual(len(s.nodes), len(nodes))
        # and the text is what Buddy prints: spot checks of the lines
        self.assertIn('## App window [org.example.app] "Example" (active)\n', want)
        self.assertIn("  [2] TextView \"Say 'hi' now\" @370,360\n", want)
        self.assertIn("  [3] Switch @970,400 {click checked}\n", want)
        self.assertIn('[4] EditText "Search mail" (hint) @540,650 {click edit}\n', want)
        self.assertIn('[5] EditText "Ana" hint="Name" @540,850 {click edit focused}\n', want)
        self.assertIn('[6] EditText "••••" @540,1050 {edit password}\n', want)
        self.assertIn('[7] ImageButton desc="More" tooltip="More options" @970,2270 '
                      "{click longclick selected disabled} (covered by the keyboard)\n", want)
        self.assertIn("\n(The on-screen keyboard is open.)\n", want)
        self.assertNotIn("invisible", want)

    def test_status_bar_keeps_clock_signal_battery_only(self):
        heads_up = T("android.widget.TextView", (300, 20, 800, 110), "Sam Doe: are you coming tonight?",
                     rid=SYSUI + ":id/text")
        s = screen(status_bar(extra=[heads_up]), *LIST[1:])
        self.assertEqual(s.text.split("\n\n")[1],
                         '## System window [com.android.systemui]\n'
                         '[0] TextView "8:41" desc="8:41 AM" @187,68\n'
                         '[1] FrameLayout desc="Wifi three bars." @947,68\n'
                         '[2] LinearLayout desc="Battery 80 percent." @996,68')
        for private in ("notification", "Lunch", "Rent", "Sam Doe"):
            self.assertNotIn(private, s.text)
        self.assertEqual((s.dropped["notification"], s.dropped["status_other"], s.panel), (1, 1, False))

    def test_notification_icon_without_the_usual_id(self):
        bar = status_bar(extra=[T("android.widget.ImageView", (500, 1, 560, 136),
                                  desc="Bank notification: Your code is 123456")])
        s = screen(bar, *LIST[1:])
        self.assertNotIn("123456", s.text)
        self.assertEqual(s.dropped["notification"], 2)

    def test_system_panel_is_not_read_but_still_covers(self):
        shade = window(T("android.widget.FrameLayout", (0, 0, W, 1400), kids=[
            label("8:41", (40, 20, 200, 100), rid=SYSUI + ":id/clock"),
            label("Sam Doe: the door code is 4411", (40, 400, 1000, 500), rid=SYSUI + ":id/text")]),
            pkg=SYSUI, type=3, bounds=(0, 0, W, 1400), layer=3, title="", active=False, id=6)
        s = screen(shade, *LIST[1:])
        self.assertTrue(s.panel)
        self.assertNotIn("4411", s.text)
        self.assertNotIn("systemui", s.text)
        self.assertIn('[1] Button "Compose" @170,450 {click} (covered by another window)\n', s.text)
        # a status bar whose heads-up row hangs below the bar is a panel too
        hanging = status_bar(extra=[label("Sam Doe: call me", (0, 100, W, 400), click=True)])
        self.assertTrue(screen(hanging, *LIST[1:]).panel)

    def test_navigation_bar_and_other_system_windows_are_read(self):
        nav = window(T("android.widget.FrameLayout", (0, 2274, W, H), kids=[
            T("android.widget.ImageView", (200, 2280, 320, 2390), desc="Back", click=True, rid=SYSUI + ":id/back"),
            T("android.widget.ImageView", (480, 2280, 600, 2390), desc="Home", click=True, rid=SYSUI + ":id/home_button")]),
            pkg=SYSUI, type=3, bounds=(0, 2274, W, H), layer=2, title="Navigation bar", active=False, id=8)
        s = screen(nav, *LIST)
        self.assertIn('## System window [com.android.systemui] "Navigation bar"\n[0] ImageView desc="Back"', s.text)
        self.assertFalse(s.panel)

    def test_bottom_system_overlay_is_a_panel(self):
        clip = window(T("android.widget.FrameLayout", (0, 2100, W, H), kids=[
            label("the copied door code 4411", (40, 2150, 600, 2250), rid=SYSUI + ":id/text_preview")]),
            pkg=SYSUI, type=3, bounds=(0, 2100, W, H), layer=4, title="", active=False, id=11)
        s = screen(clip, *LIST)
        self.assertTrue(s.panel)
        self.assertNotIn("4411", s.text)
        handle = window(T("android.widget.FrameLayout", (0, 2300, W, H), kids=[T("android.view.View", (400, 2340, 680, 2360))]),
                        pkg=SYSUI, type=3, bounds=(0, 2300, W, H), layer=4, title="", active=False, id=12)
        self.assertFalse(screen(handle, *LIST).panel)

    def test_cycles_repeats_and_orphans(self):
        w = window(T("a.Root", (0, 0, W, H), kids=[label("one", (0, 0, 10, 10)), label("two", (0, 20, 10, 30))]))
        w["nodes"][1]["child_ids"] = [0, 2, 99]          # back to the root, a shared child, an unknown id
        w["nodes"].append({"unique_id": 50, "class_name": "a.Orphan", "bounds": (0, 0, 5, 5), "text": "orphan",
                           "is_visible_to_user": True, "is_enabled": True, "child_ids": [],
                           "package_name": "org.example.app"})
        s = render.build(reader.forest(enc_forest([w])), W, H)
        self.assertEqual(s.text.count('"one"'), 1)
        self.assertEqual(s.text.count('"two"'), 1)
        self.assertNotIn("orphan", s.text)
        self.assertEqual((s.dropped["repeated_node"], s.dropped["unknown_child"]), (2, 1))

    def test_cap_at_350_elements(self):
        w = app(*[label("row %d" % i, (0, 200 + i, 500, 201 + i)) for i in range(400)])
        s = screen(w)
        self.assertEqual(len(s.nodes), 350)
        self.assertTrue(s.text.endswith("\n(Truncated at 350 elements; scroll for more.)\n"))

    def test_window_kinds_titles_and_unreadable_windows(self):
        divider = window(T("a.V", (0, 1190, W, 1210), desc="Split divider"), type=5, title="", active=False)
        blank = window(None, title="Secret", active=True)
        s = screen(divider, blank)
        self.assertIn("\n## Divider window [org.example.app]\n", s.text)
        self.assertIn('\n## App window "Secret" (active)' + core.HIDDEN_WINDOW, s.text)
        self.assertTrue(s.unreadable_app_window())
        self.assertEqual(s.app_elements(), 0)

    def test_screen_helpers(self):
        s = screen(*COMPOSE)
        self.assertEqual(s.front_package(), "org.example.app")
        self.assertFalse(s.keyboard)
        self.assertEqual(s.app_elements(), 3)
        n = s.nodes[4]
        self.assertEqual((n.shown_text, s.id_of(n), s.window_of(n).pkg), ("Message", 4, "org.example.app"))
        self.assertIsNone(s.id_of(s.windows[1].root))
        self.assertNotEqual(s.print(), screen(*TYPED).print())
        self.assertEqual(s.print(), screen(status_bar(), *COMPOSE[1:]).print())


# ------------------------------------------------------------------ 4. the action mapping

class Taps(unittest.TestCase):
    def test_smallest_clickable(self):
        row = T("android.widget.LinearLayout", (0, 300, W, 500), click=True, kids=[
            label("Wi-Fi", (40, 320, 400, 480)), button("Edit", (800, 340, 1000, 460))])
        s = screen(status_bar(), app(row))
        c = actions.map_tap(s, 900, 400)
        self.assertEqual((c.tool, c.case, s.nodes[c.args["element"]].text, c.x, c.y), ("tap", "clickable_smallest", "Edit", 900, 400))
        c = actions.map_tap(s, 100, 400)                      # on the label: the row is the control
        self.assertEqual((c.case, core.short_class(c.element.cls), c.x, c.y), ("clickable_smallest", "LinearLayout", 540, 400))

    def test_see_through_layer_over_a_button(self):
        s = screen(status_bar(), app(button("Save", (40, 400, 300, 500)),
                                     T("android.view.View", (0, 136, W, H))))       # drawn last, not clickable
        top, hit = core.node_at(s.windows, 100, 450)
        self.assertEqual(core.short_class(hit.cls), "View")     # Buddy's own hit test stops at the layer
        c = actions.map_tap(s, 100, 450)
        self.assertEqual((c.case, c.element.text), ("clickable_smallest", "Save"))

    def test_two_unnested_clickables(self):
        def pair(z_icon, z_card):
            return screen(status_bar(), app(
                T("android.widget.ImageView", (900, 320, 1000, 420), desc="Like", click=True, drawing_order=z_icon),
                T("android.widget.LinearLayout", (0, 300, W, 700), click=True, drawing_order=z_card, kids=[
                    label("Shoes", (40, 320, 400, 400))])))
        # the drawing order puts the icon on top although it comes first: the icon, and Buddy's note,
        # since Buddy's own hit test goes by position and lands on the card
        s = pair(2, 1)
        c = actions.map_tap(s, 950, 370)
        self.assertEqual((c.case, c.element.desc, c.note), ("clickable_smallest", "Like", ("Shoes",)))
        # the card is drawn over the icon
        c = actions.map_tap(pair(1, 2), 950, 370)
        self.assertEqual((c.case, core.short_class(c.element.cls), c.note), ("clickable_on_top", "LinearLayout", None))
        # no drawing order (virtual nodes): the instruction decides, or nobody does
        s = pair(0, 0)
        c = actions.map_tap(s, 950, 370, "Tap the like icon")
        self.assertEqual((c.case, c.element.desc), ("clickable_named", "Like"))
        c = actions.map_tap(s, 950, 370, "Open the shoes card")
        self.assertEqual((c.case, core.short_class(c.element.cls)), ("clickable_named", "LinearLayout"))
        for said in ("Tap the heart", "Like the shoes", ""):
            c = actions.map_tap(s, 950, 370, said)
            self.assertEqual((c.tool, c.case), (None, "ambiguous"))
        self.assertEqual(c.why, "neither_named")

    def test_other_control_note_reaches_the_result(self):
        icon = lambda on: [status_bar(), app(  # noqa: E731
            T("android.widget.ImageView", (900, 320, 1000, 420), desc="Liked" if on else "Like", click=True, drawing_order=2),
            T("android.widget.LinearLayout", (0, 300, W, 700), click=True, drawing_order=1, kids=[
                label("Shoes", (40, 320, 400, 400))]))]
        ep = episode([(icon(False), click(950, 370), "Tap the like icon")], icon(True))
        c = clean.clean_episode(ep)
        row = transcript.episode_row(c)
        self.assertEqual(row["prompt"][5]["content"], "Tapped (950, 370). Note: the point tapped is on \"Shoes\", "
                         "not the element you aimed at. Call read_screen to see the result.")
        self.assertEqual(c.counts["kept_tap_with_other_control_note"], 1)

    def test_inner_label_when_the_centre_is_another_button(self):
        row = T("android.widget.LinearLayout", (0, 300, W, 500), click=True, kids=[
            label("Flight mode", (40, 320, 400, 480)), button("Info", (440, 340, 640, 460))])
        s = screen(status_bar(), app(row))
        c = actions.map_tap(s, 900, 400)                      # the row itself; its centre is on "Info"
        self.assertEqual((c.case, c.element.text, c.x, c.y), ("inner_label", "Flight mode", 220, 400))

    def test_covered_centre_falls_back_to_coordinates(self):
        tall = button("Agree", (0, 1300, W, 1560))            # its centre is in the clear, a tap at its foot is not
        s = screen(keyboard(), status_bar(), app(tall))
        self.assertEqual(actions.map_tap(s, 500, 1400).case, "clickable_smallest")
        low = button("Agree", (0, 1300, W, 2300))             # the centre is under the keyboard
        s = screen(keyboard(), status_bar(), app(low))
        c = actions.map_tap(s, 500, 1400)
        self.assertEqual((c.tool, c.case, c.why, c.args), ("tap", "coords", "covered", {"x": 500, "y": 1400}))

    def test_position_matters(self):
        s = screen(status_bar(), app(T("android.widget.SeekBar", (40, 400, 1040, 460), desc="Volume", click=True)))
        self.assertEqual((actions.map_tap(s, 900, 430).case, actions.map_tap(s, 900, 430).why), ("coords", "position"))
        self.assertEqual(actions.map_tap(s, 545, 432).case, "clickable_smallest")
        canvas = T("android.widget.TextView", (0, 300, W, 2200), "", click=True)
        s = screen(status_bar(), app(canvas))
        self.assertEqual(actions.map_tap(s, 200, 500).why, "position")

    def test_not_clickable_needs_a_named_small_label(self):
        s = screen(status_bar(), app(label("Buses", (40, 400, 300, 480)), label("in 7 days", (40, 600, 300, 680)),
                                     T("android.webkit.WebView", (0, 800, W, 2200), "Schedule a meeting")))
        c = actions.map_tap(s, 100, 440, "Tap on the bus icon, Buses")
        self.assertEqual((c.tool, c.case, c.element.text), ("tap", "listed_smallest", "Buses"))
        c = actions.map_tap(s, 100, 640, "Click on the share icon")
        self.assertEqual((c.tool, c.case, c.why), (None, "not_clickable", "not_named"))
        c = actions.map_tap(s, 500, 1500, "Click on Schedule a meeting")
        self.assertEqual((c.case, c.why), ("not_clickable", "position"))
        c = actions.map_tap(s, 900, 250, "Tap the blank part")
        self.assertEqual(c.case, "no_element")

    def test_keyboard_keys(self):
        s = screen(keyboard("Search"), status_bar(), *COMPOSE[1:])
        c = actions.map_tap(s, 1000, 2200)
        self.assertEqual((c.tool, c.case, c.key), (None, "keyboard_enter", "Search"))
        self.assertEqual(actions.map_tap(s, 50, 1750).case, "keyboard_key")
        self.assertEqual(actions.map_tap(s, 500, 2000).case, "keyboard_key")
        for name in ("Done", "Go", "Next", "Send", "Enter"):
            self.assertEqual(actions.map_tap(screen(keyboard(name), *COMPOSE), 1000, 2200).case, "keyboard_enter")

    def test_navigation_bar_buttons_become_press(self):
        nav = window(T("android.widget.FrameLayout", (0, 2274, W, H), kids=[
            T("android.widget.ImageView", (200, 2280, 320, 2390), desc="Back", click=True, rid=SYSUI + ":id/back"),
            T("android.widget.ImageView", (480, 2280, 600, 2390), desc="Home", click=True, rid=SYSUI + ":id/home_button")]),
            pkg=SYSUI, type=3, bounds=(0, 2274, W, H), layer=2, title="Navigation bar", active=False, id=8)
        s = screen(nav, *LIST)
        self.assertEqual((actions.map_tap(s, 250, 2300).tool, actions.map_tap(s, 250, 2300).args), ("press", {"button": "back"}))
        self.assertEqual(actions.map_tap(s, 500, 2300).args, {"button": "home"})

    def test_windows_that_cannot_take_the_tap(self):
        shade = window(T("a.F", (0, 0, W, 1400), kids=[label("Sam: hi", (40, 400, 900, 500))]), pkg=SYSUI, type=3,
                       bounds=(0, 0, W, 1400), layer=3, title="", active=False, id=6)
        s = screen(shade, *LIST[1:])
        self.assertEqual(actions.map_tap(s, 100, 450).case, "unread_window")
        self.assertEqual(actions.map_tap(s, 100, 2000).case, "no_element")
        small = window(T("a.F", (0, 0, 500, 500), kids=[button("x", (10, 10, 100, 100))]), bounds=(0, 0, 500, 500))
        self.assertEqual(actions.map_tap(screen(small), 900, 900).case, "no_window")

    def test_touch_target(self):
        s = screen(app(T("a.Card", (0, 300, W, 700), click=True, kids=[
            label("Title", (40, 320, 400, 400)), button("Buy", (800, 320, 1000, 420))])))
        root = s.windows[0].root
        self.assertEqual(actions.touch_target(root, 900, 370).text, "Buy")
        self.assertEqual(core.short_class(actions.touch_target(root, 100, 370).cls), "Card")
        self.assertIsNone(actions.touch_target(root, 100, 1000))


class OtherActions(unittest.TestCase):
    def test_type_into_the_focused_field(self):
        c = actions.map_type(screen(*COMPOSE), screen(*TYPED), "See you at 5")
        self.assertEqual((c.tool, c.args, c.case, c.why, c.key), ("type_text", {"text": "See you at 5"}, "focused",
                                                                 "reads_text", "See you at 5"))

    def test_type_into_the_only_field(self):
        before = [status_bar(), app(field((40, 400, 1040, 500), "", "Message"))]
        c = actions.map_type(screen(*before), screen(*TYPED), "See you at 5")
        self.assertEqual((c.args, c.case), ({"text": "See you at 5"}, "only_field"))

    def test_type_field_found_from_the_screen_after(self):
        two = lambda a, b: [status_bar(), app(field((40, 400, 1040, 500), a, "From", rid="x:id/from"),  # noqa: E731
                                              field((40, 600, 1040, 700), b, "To", rid="x:id/to"))]
        s = screen(*two("", ""))
        c = actions.map_type(s, screen(*two("", "Lyon")), "Lyon")
        self.assertEqual((c.args, c.case), ({"text": "Lyon", "element": 4}, "element_from_after"))
        self.assertEqual(s.nodes[4].hint, "To")
        c = actions.map_type(s, screen(*two("", "")), "Lyon")
        self.assertEqual((c.tool, c.case), (None, "field_unknown"))

    def test_type_append(self):
        before = [status_bar(), app(field((40, 400, 1040, 500), "Dear Ana, ", "Message", focused=True))]
        after = [status_bar(), app(field((40, 400, 1040, 500), "Dear Ana, see you", "Message", focused=True))]
        c = actions.map_type(screen(*before), screen(*after), "see you")
        self.assertEqual((c.args, c.why), ({"text": "see you", "append": True}, "reads_old_plus_text"))
        other = [status_bar(), app(field((40, 400, 1040, 500), "See You", "Message", focused=True))]
        c = actions.map_type(screen(*before), screen(*other), "see you")
        self.assertEqual((c.args, c.why, c.key), ({"text": "see you"}, "reads_other", "See You"))
        c = actions.map_type(screen(*before), screen(*LIST), "see you")
        self.assertEqual((c.why, c.key), ("field_gone", None))

    def test_type_refusals(self):
        pw = [status_bar(), app(T("android.widget.EditText", (40, 400, 1040, 500), "", edit=True, password=True,
                                  focused=True))]
        self.assertEqual(actions.map_type(screen(*pw), screen(*pw), "hunter2").case, "password_field")
        self.assertEqual(actions.map_type(screen(*LIST), screen(*LIST), "x").case, "no_field")

    def test_the_rest(self):
        s = screen(*LIST)
        m = lambda a: actions.map_action(a, s, s)  # noqa: E731
        self.assertEqual((m({"action_type": "scroll", "direction": "down"}).tool,
                          m({"action_type": "scroll", "direction": "down"}).args), ("scroll", {"direction": "down"}))
        self.assertEqual(m({"action_type": "scroll", "direction": "Left"}).args, {"direction": "left"})
        self.assertEqual(m({"action_type": "scroll", "direction": "diagonal"}).case, "bad_direction")
        self.assertEqual((m(OPEN).tool, m(OPEN).args), ("open_app", {"app": "Example"}))
        self.assertEqual(m({"action_type": "open_app", "app_name": " "}).case, "open_app_no_name")
        self.assertEqual(m({"action_type": "navigate_back"}).args, {"button": "back"})
        self.assertEqual(m({"action_type": "navigate_home"}).args, {"button": "home"})
        self.assertEqual((m({"action_type": "wait"}).tool, m({"action_type": "wait"}).case), (None, "wait"))
        self.assertEqual((m({"action_type": "long_press", "x": 1, "y": 1}).tool,
                          m({"action_type": "long_press", "x": 1, "y": 1}).case), (None, "long_press"))
        self.assertEqual(m({"action_type": "teleport"}).case, "unknown_action")
        self.assertEqual(m(click(170, 450)).args, {"element": 4})

    def test_scroll_names_the_list_that_moved_when_the_default_gesture_misses_it(self):
        def page(dx, dy):
            return screen(status_bar(), app(
                T("android.widget.HorizontalScrollView", (0, 200, W, 500), scroll=True, kids=[
                    label("Card A", (40 + dx, 250, 400 + dx, 450)), label("Card B", (500 + dx, 250, 860 + dx, 450))]),
                T("androidx.recyclerview.widget.RecyclerView", (0, 500, W, H), scroll=True, kids=[
                    label("Row 1", (40, 900 + dy, 400, 980 + dy)), label("Row 2", (40, 1300 + dy, 400, 1380 + dy))])))
        s = page(0, 0)
        c = actions.map_scroll("right", s, page(-300, 0))       # the carousel at the top moved
        self.assertEqual((c.args, c.case, c.why), ({"direction": "right", "element": 3}, "element", "moved_left"))
        self.assertTrue(s.nodes[3].scroll)
        c = actions.map_scroll("down", s, page(0, -400))        # the list under the middle of the screen moved
        self.assertEqual((c.args, c.case, c.why), ({"direction": "down"}, "default", "moved_up"))
        c = actions.map_scroll("down", s, page(0, 0))
        self.assertEqual((c.args, c.case, c.why), ({"direction": "down"}, "default", "no_shift"))
        # a see-through layer over the list does not take the gesture away from it
        veil = screen(status_bar(), app(
            T("androidx.recyclerview.widget.RecyclerView", (0, 500, W, H), scroll=True, kids=[
                label("Row 1", (40, 900, 400, 980)), label("Row 2", (40, 1300, 400, 1380))]),
            T("android.view.View", (0, 136, W, H))))
        veil2 = screen(status_bar(), app(
            T("androidx.recyclerview.widget.RecyclerView", (0, 500, W, H), scroll=True, kids=[
                label("Row 1", (40, 500, 400, 580)), label("Row 2", (40, 900, 400, 980))]),
            T("android.view.View", (0, 136, W, H))))
        self.assertEqual(actions.map_scroll("down", veil, veil2).args, {"direction": "down"})
        # the keyboard is where the default gesture would start: name the list above it; when the
        # list's own gesture would start under the keyboard too, there is no call
        def typing(dy, bottom):
            return screen(keyboard(), status_bar(), app(
                T("androidx.recyclerview.widget.RecyclerView", (0, 200, W, bottom), scroll=True, kids=[
                    label("Row 1", (40, 600 + dy, 400, 680 + dy)), label("Row 2", (40, 900 + dy, 400, 980 + dy))])))
        c = actions.map_scroll("down", typing(0, 1500), typing(-300, 1500))
        self.assertEqual((c.args, c.case), ({"direction": "down", "element": 3}, "element"))
        c = actions.map_scroll("down", typing(0, H), typing(-300, H))
        self.assertEqual((c.tool, c.case), (None, "start_covered"))
        # Tools.scroll: the middle 70% of the screen, the finger starts 35% of it from the centre
        self.assertEqual(actions.default_scroll_start(s, "down"), (540, 1788))
        self.assertEqual(actions.default_scroll_start(s, "up"), (540, 612))
        self.assertEqual(actions.default_scroll_start(s, "right"), (918, 1200))

    def test_search_field(self):
        def f(**kw):
            s = screen(status_bar(), app(field((40, 400, 1040, 500), **kw), pkg=kw.pop("pkg", "org.example.app")))
            return actions.search_field(s, s.nodes[3])
        self.assertTrue(f(hint="Search products"))
        self.assertTrue(f(text="shoes", rid="org.example.app:id/searchBar"))
        self.assertTrue(f(text="shoes", rid="org.example.app:id/search_src_text"))
        self.assertFalse(f(hint="Message"))
        self.assertFalse(f(hint="Research notes", rid="org.example.app:id/research_note"))
        self.assertFalse(f(hint="Search or type URL", rid="org.example.app:id/url_bar"))
        chrome = screen(status_bar(), app(field((40, 400, 1040, 500), hint="Search"), pkg="com.android.chrome"))
        self.assertFalse(actions.search_field(chrome, chrome.nodes[3]))
        web = screen(status_bar(), app(T("android.webkit.WebView", (0, 300, W, 2000), kids=[
            field((40, 400, 1040, 500), hint="Search")])))
        self.assertFalse(actions.search_field(web, next(n for n in web.nodes if n.edit)))

    def test_names(self):
        self.assertTrue(actions.names("Click on the Past section", "PAST"))
        self.assertTrue(actions.names("Select the hour as 4", "4"))
        self.assertFalse(actions.names("Click on the share icon", "in 7 days"))
        self.assertFalse(actions.names("Click on the button at the top", "Top button"))


# ------------------------------------------------------------------ 5. the cleaning rules

class Cleaning(unittest.TestCase):
    def kept(self, c):
        return [(s.index, s.call.tool) for s in c.steps]

    def rules(self, c):
        return [(e["step"], e["verdict"], e["rule"]) for e in c.log]

    def test_a_clean_episode(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                      (COMPOSE, {"action_type": "input_text", "text": "See you at 5"}, "Type the message"),
                      (TYPED, click(900, 650), "Tap Send")], SENT)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, c.final_index), ("complete", None, 4))
        self.assertEqual(self.kept(c), [(0, "open_app"), (1, "tap"), (2, "type_text"), (3, "tap")])
        self.assertEqual([s.after_index for s in c.steps], [1, 2, 3, 4])
        self.assertTrue(all(s.changed for s in c.steps))
        self.assertEqual(c.steps[0].package, "org.example.app")
        self.assertEqual(c.counts["steps_kept"], 4)
        self.assertEqual(c.counts["render:notification"], 5)

    def test_wait_steps_are_dropped(self):
        ep = episode([(HOME, OPEN, "Open Example"), (EMPTY, {"action_type": "wait"}, "Open Example"),
                      (LIST, {"action_type": "wait"}, "Tap Compose"), (LIST, click(170, 450), "Tap Compose")], COMPOSE)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(0, "open_app"), (3, "tap")]))
        self.assertEqual(c.steps[0].after_index, 3)        # the read after open_app shows the settled screen
        self.assertEqual(c.counts["dropped:wait"], 2)
        self.assertEqual(self.rules(c)[1:3], [(1, "dropped", "wait"), (2, "dropped", "wait")])

    def test_wait_that_hides_an_action_cuts(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, {"action_type": "wait"}, "Tap Compose"),
                      (COMPOSE, click(900, 650), "Tap Send")], SENT)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, self.kept(c)), ("cut", "wait_hides_action", [(0, "open_app")]))

    def test_two_waits_in_a_row_do_not_vouch_for_each_other(self):
        wait = {"action_type": "wait"}
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, wait, "Tap Compose"), (COMPOSE, wait, "Tap Compose"),
                      (COMPOSE, click(900, 650), "Tap Send")], SENT)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, self.kept(c)), ("cut", "wait_hides_action", [(0, "open_app")]))
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                      (COMPOSE, wait, "Tap Send"), (SENT, wait, "Tap Send")], SENT)
        self.assertEqual(clean.clean_episode(ep).reason, "final_action_not_recorded")
        # waits before the first step hide nothing the transcript shows
        ep = episode([(HOME, wait, "Open the app drawer"), (LIST, click(170, 450), "Tap Compose")], COMPOSE)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(1, "tap")]))

    def test_a_panel_never_reads_as_unchanged(self):
        shade = window(T("android.widget.FrameLayout", (0, 0, W, 1400), kids=[
            T("android.widget.Switch", (40, 400, 300, 500), "Wi-Fi", click=True, checkable=True)]),
            pkg=SYSUI, type=3, bounds=(0, 0, W, 1400), layer=3, title="", active=False, id=6)
        under = [shade] + LIST[1:]
        self.assertFalse(clean.same_screen(screen(*under), screen(*under)))
        self.assertTrue(clean.same_screen(screen(*LIST), screen(*LIST)))
        ep = episode([(HOME, OPEN, "Open Example"), (under, click(170, 450), "Tap the Wi-Fi tile"),
                      (under, {"action_type": "navigate_back"}, "Close the panel")], LIST)
        c = clean.clean_episode(ep)             # the tile tap is not "without effect": it is not seen
        self.assertEqual((c.status, c.reason, self.kept(c)), ("cut", "tap_unread_window", [(0, "open_app")]))

    def test_final_action_never_recorded_drops_the_episode(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                      (COMPOSE, {"action_type": "wait"}, "Tap Send")], COMPOSE)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, c.steps), ("dropped", "final_action_not_recorded", []))
        self.assertIsNone(transcript.episode_row(c))
        # a final wait that repeats the last instruction is only a wait
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                      (COMPOSE, {"action_type": "wait"}, "tap compose ")], COMPOSE)
        self.assertEqual(clean.clean_episode(ep).status, "complete")

    def test_empty_screen(self):
        ep = episode([(HOME, OPEN, "Open Example"), (EMPTY, click(170, 450), "Tap Compose")], COMPOSE)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, self.kept(c)), ("cut", "empty_screen", [(0, "open_app")]))
        # back needs no target: kept on an empty screen
        ep = episode([(HOME, OPEN, "Open Example"), (EMPTY, {"action_type": "navigate_back"}, "Go back")], HOME)
        self.assertEqual(clean.clean_episode(ep).status, "complete")
        # an episode that ends on an empty screen gets no final report
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose")], EMPTY)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, len(c.steps), c.final_index), ("cut", "final_screen_empty", 2, None))

    def test_identify(self):
        icon = T("android.widget.ImageButton", (900, 340, 1000, 440), click=True)
        row = T("android.widget.LinearLayout", (0, 300, W, 500), kids=[label("Oscar and the Wolf", (40, 320, 700, 480)), icon])
        # one level further: the switch sits in its own frame beside the texts
        row2 = T("android.widget.LinearLayout", (0, 1800, W, 2000), kids=[
            T("android.widget.LinearLayout", (0, 1800, 800, 2000), kids=[label("Dark theme", (40, 1820, 700, 1900))]),
            T("android.widget.FrameLayout", (800, 1800, W, 2000), kids=[
                T("android.widget.Switch", (900, 1840, 1040, 1960), click=True, checkable=True)])])
        # a toolbar: the title is beside two buttons, so it tells neither apart
        bar = T("android.widget.LinearLayout", (0, 1300, W, 1500), kids=[
            label("Inbox", (40, 1320, 400, 1480)),
            T("android.widget.ImageButton", (700, 1340, 800, 1440), click=True),
            T("android.widget.ImageButton", (900, 1340, 1000, 1440), click=True)])
        card = T("android.widget.FrameLayout", (0, 600, W, 900), click=True, kids=[
            T("android.widget.LinearLayout", (0, 600, W, 900), kids=[label("Deep text", (40, 620, 700, 700))])])
        s = screen(status_bar(), app(row, bar, card, row2, button("OK", (40, 1000, 300, 1100)),
                                     T("android.widget.EditText", (40, 1600, 1040, 1700), "", edit=True, click=True)))
        by = {(core.short_class(n.cls), n.l, n.t): n for n in s.nodes}
        self.assertEqual(clean.identify(s, by[("Button", 40, 1000)]), "own")
        self.assertEqual(clean.identify(s, by[("FrameLayout", 0, 600)]), "inside")
        self.assertEqual(clean.identify(s, by[("ImageButton", 900, 340)]), "beside")
        self.assertEqual(clean.identify(s, by[("Switch", 900, 1840)]), "beside")
        self.assertIsNone(clean.identify(s, by[("ImageButton", 700, 1340)]))
        self.assertIsNone(clean.identify(s, by[("ImageButton", 900, 1340)]))
        self.assertEqual(clean.identify(s, by[("EditText", 40, 1600)]), "only_field")
        two = screen(status_bar(), app(field((40, 400, 1040, 500)), field((40, 600, 1040, 700))))
        self.assertIsNone(clean.identify(two, two.nodes[3]))

    def test_unidentifiable_tap_cuts(self):
        icons = [status_bar(), app(label("Inbox", (40, 200, 300, 280)), button("Archive", (40, 600, 300, 700)),
                                   T("android.widget.ImageButton", (900, 340, 1000, 440), click=True))]
        ep = episode([(HOME, OPEN, "Open Example"), (icons, click(950, 390), "Tap the pencil"),
                      (COMPOSE, click(900, 650), "Tap Send")], SENT)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason, self.kept(c)), ("cut", "tap_unidentifiable", [(0, "open_app")]))
        self.assertEqual(c.counts["steps_after_cut"], 2)
        self.assertEqual(c.steps[0].after_index, 1)
        row = transcript.episode_row(c)
        self.assertFalse(row["complete"])
        self.assertEqual([n["mark"] for n in row["needs"]], ["needs_reason"])
        self.assertEqual(row["prompt"][-1]["role"], "tool")

    def test_broken_step_without_effect_is_left_out(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(900, 2000), "Tap the empty part"),
                      (LIST, click(170, 450), "Tap Compose")], COMPOSE)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(0, "open_app"), (2, "tap")]))
        self.assertEqual(self.rules(c)[1], (1, "dropped", "tap_no_element:no_effect"))
        # the same step cuts when the screen is another one afterwards
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(900, 2000), "Tap the empty part"),
                      (COMPOSE, click(900, 650), "Tap Send")], SENT)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason), ("cut", "tap_no_element"))

    def test_coordinates_fallback_is_cut_unless_kept(self):
        slider = [status_bar(), app(label("Volume", (40, 200, 300, 280)),
                                    T("android.widget.SeekBar", (40, 400, 1040, 460), desc="Volume", click=True))]
        slid = [status_bar(), app(label("Volume 90", (40, 200, 300, 280)),
                                  T("android.widget.SeekBar", (40, 400, 1040, 460), desc="Volume", click=True))]
        ep = episode([(HOME, OPEN, "Open Example"), (slider, click(900, 430), "Set the volume")], slid)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason), ("cut", "tap_coords"))
        c = clean.clean_episode(ep, keep_coords=True)
        self.assertEqual((c.status, c.steps[1].call.args), ("complete", {"x": 900, "y": 430}))
        self.assertEqual(calls(transcript.episode_row(c))[-2], ("tap", {"x": 900, "y": 430}))
        self.assertIn("Tapped (900, 430).", transcript.episode_row(c)["prompt"][-4]["content"])

    def test_enter_key_becomes_submit(self):
        search = lambda t: [keyboard("Search"), status_bar(), app(  # noqa: E731
            field((40, 400, 1040, 500), t, "Search products", focused=True))]
        results = [status_bar(), app(label("Results for laptop", (40, 200, 900, 280)), button("Laptop A", (40, 400, 900, 500)))]
        ep = episode([(HOME, OPEN, "Open Example"),
                      (search(""), {"action_type": "input_text", "text": "laptop"}, "Type laptop"),
                      (search("laptop"), click(1000, 2200), "Tap the search key")], results)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(0, "open_app"), (1, "type_text")]))
        self.assertEqual(c.steps[1].call.args, {"text": "laptop", "submit": True})
        self.assertEqual((c.steps[1].merged, c.steps[1].after_index), ([2], 3))
        self.assertEqual(self.rules(c)[2], (2, "merged", "keyboard_enter"))
        row = transcript.episode_row(c)
        self.assertEqual(calls(row)[2], ("type_text", {"text": "laptop", "submit": True}))
        self.assertEqual(row["prompt"][7]["content"], "Typed 6 characters. Pressed enter.")
        self.assertFalse([n for n in row["needs"] if n["mark"] == "needs_confirm"])      # a search field: no card

    def test_keyboard_taps_that_are_not_a_submit(self):
        kb = lambda t: [keyboard("Search"), status_bar(), app(field((40, 400, 1040, 500), t, "Search", focused=True))]  # noqa: E731
        # a letter key changes the field: an edit the transcript cannot show
        ep = episode([(HOME, OPEN, "Open Example"), (kb(""), click(50, 1750), "Type q")], kb("q"))
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason), ("cut", "tap_keyboard_key"))
        # the enter key without a type step before it
        ep = episode([(HOME, OPEN, "Open Example"), (kb("old"), click(1000, 2200), "Tap search")], LIST)
        self.assertEqual(clean.clean_episode(ep).reason, "enter_without_typing")
        # a key that changes nothing Buddy can see is left out
        ep = episode([(HOME, OPEN, "Open Example"), (kb(""), click(500, 2000), "Tap shift"),
                      (kb(""), {"action_type": "input_text", "text": "q"}, "Type q")], kb("q"))
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(0, "open_app"), (2, "type_text")]))

    def test_long_press_password_and_unknown_actions(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, {"action_type": "long_press", "x": 170, "y": 450}, "Hold Compose")], COMPOSE)
        self.assertEqual(clean.clean_episode(ep).reason, "long_press")
        pw = [status_bar(), app(label("Sign in", (40, 200, 300, 280)),
                                T("android.widget.EditText", (40, 400, 1040, 500), "", edit=True, password=True, focused=True))]
        pw2 = [status_bar(), app(label("Sign in", (40, 200, 300, 280)),
                                 T("android.widget.EditText", (40, 400, 1040, 500), "•••", edit=True, password=True, focused=True))]
        ep = episode([(HOME, OPEN, "Open Example"), (pw, {"action_type": "input_text", "text": "abc"}, "Type the password")], pw2)
        self.assertEqual(clean.clean_episode(ep).reason, "type_password_field")
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, {"action_type": "teleport"}, "Beam up")], COMPOSE)
        self.assertEqual(clean.clean_episode(ep).reason, "unknown_action")
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, {"action_type": "input_text", "text": "x"}, "Type x")], COMPOSE)
        self.assertEqual(clean.clean_episode(ep).reason, "type_no_field")

    def test_scroll_wording_and_contradiction(self):
        page = lambda dy: [status_bar(), app(T("android.widget.ScrollView", (0, 136, W, H), scroll=True, kids=[  # noqa: E731
            label("Row A", (40, 800 + dy, 400, 880 + dy)), label("Row B", (40, 1000 + dy, 400, 1080 + dy)),
            label("Row C", (40, 1200 + dy, 400, 1280 + dy))]))]
        down = {"action_type": "scroll", "direction": "down"}
        self.assertEqual(clean.content_shift(screen(*page(0)), screen(*page(-500))), "moved_up")
        ep = episode([(HOME, OPEN, "Open Example"), (page(0), down, "Swipe up to see more")], page(-500))
        c = clean.clean_episode(ep)
        self.assertEqual(c.status, "complete")
        st = c.steps[1]
        self.assertEqual((st.call.args, st.instruction, st.source_instruction),
                         ({"direction": "down"}, "Scroll down to see what is further down.", "Swipe up to see more"))
        self.assertEqual(c.counts["scroll_evidence:down:moved_up"], 1)
        row = transcript.episode_row(c)
        self.assertEqual(row["prompt"][7]["content"], "Scrolled down. Call read_screen to see the new content.")
        self.assertEqual(row["needs"][1]["instruction"], "Scroll down to see what is further down.")
        # the content went the other way: the recorded direction is not what happened
        ep = episode([(HOME, OPEN, "Open Example"), (page(-500), down, "Scroll")], page(0))
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason), ("cut", "scroll_contradicted"))
        # nothing moved: Buddy's own wording for that
        ep = episode([(HOME, OPEN, "Open Example"), (page(0), down, "Scroll")], page(0))
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual(row["prompt"][7]["content"], R.scrolled("down", False))
        self.assertIn("NOTHING CHANGED", row["prompt"][7]["content"])

    def test_open_app_that_opened_nothing_and_malformed_records(self):
        gone = [status_bar()]
        ep = episode([(HOME, OPEN, "Open Example")], gone)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, c.reason), ("dropped", "no_kept_steps:open_app_not_opened"))
        ep = episode([(HOME, OPEN, "Open Example"), (HOME, click(170, 450), "Tap the icon")], LIST)
        c = clean.clean_episode(ep)                 # the launcher is still in front, unchanged: left out
        self.assertEqual((c.status, self.kept(c)), ("complete", [(1, "tap")]))
        self.assertEqual(self.rules(c)[0], (0, "dropped", "open_app_not_opened:no_effect"))
        drawer = [status_bar(), app(label("All apps", (40, 200, 300, 280)), button("Example", (40, 400, 300, 500)),
                                    pkg="com.example.launcher", title="Launcher")]
        ep = episode([(HOME, OPEN, "Open Example"), (drawer, click(170, 450), "Tap the icon")], LIST)
        c = clean.clean_episode(ep)                 # the launcher changed, but it is still the launcher
        self.assertEqual((c.status, c.reason), ("dropped", "no_kept_steps:open_app_not_opened"))
        ep = episode([(HOME, OPEN, "Open Example")], LIST)
        ep.trees.append(ep.trees[-1])
        self.assertEqual(clean.clean_episode(ep).reason, "malformed")
        ep = episode([(HOME, OPEN, "Open Example")], LIST, goal="  ")
        self.assertEqual(clean.clean_episode(ep).reason, "no_goal")
        ep = episode([(HOME, {"action_type": "wait"}, "Wait")], LIST)
        self.assertEqual(clean.clean_episode(ep).reason, "no_kept_steps")

    def test_the_remaining_rules_by_name(self):
        pair = [status_bar(), app(
            T("android.widget.ImageView", (900, 320, 1000, 420), desc="Like", click=True),
            T("android.widget.LinearLayout", (0, 300, W, 700), click=True, kids=[label("Shoes", (40, 320, 400, 400))]))]
        texts = [status_bar(), app(label("Buses", (40, 400, 300, 480)), label("in 7 days", (40, 600, 300, 680)))]
        small = [window(T("a.F", (0, 0, 500, 500), kids=[button("x", (10, 10, 100, 100))]), bounds=(0, 0, 500, 500))]
        two = [status_bar(), app(field((40, 400, 1040, 500), "", "From", rid="x:id/from"),
                                 field((40, 600, 1040, 700), "", "To", rid="x:id/to"))]

        def typing(dy):
            return [keyboard(), status_bar(), app(
                T("androidx.recyclerview.widget.RecyclerView", (0, 200, W, H), scroll=True, kids=[
                    label("Row 1", (40, 600 + dy, 400, 680 + dy)), label("Row 2", (40, 900 + dy, 400, 980 + dy))]))]

        def crowded(dx):         # the carousel comes after 350 listed rows: it has no element id
            rows = [label("row %d" % i, (0, 600 + i, 500, 601 + i)) for i in range(350)]
            return [status_bar(), app(*(rows + [T("android.widget.HorizontalScrollView", (0, 200, W, 500), scroll=True, kids=[
                label("Card A", (40 + dx, 250, 400 + dx, 450)), label("Card B", (500 + dx, 250, 860 + dx, 450))])]))]
        down, right = {"action_type": "scroll", "direction": "down"}, {"action_type": "scroll", "direction": "right"}
        cases = [
            ("tap_ambiguous", pair, click(950, 370), "Tap the heart", LIST),
            ("tap_not_clickable", texts, click(100, 640), "Tap the share icon", LIST),
            ("tap_no_window", small, click(900, 900), "Tap outside", LIST),
            ("type_field_unknown", two, {"action_type": "input_text", "text": "Lyon"}, "Type Lyon", LIST),
            ("scroll_start_covered", typing(0), down, "Swipe up", typing(-300)),
            ("scroll_list_not_listed", crowded(0), right, "Swipe left", crowded(-300)),
            ("open_app_no_name", LIST, {"action_type": "open_app", "app_name": ""}, "Open it", COMPOSE),
            ("scroll_bad_direction", LIST, {"action_type": "scroll", "direction": "diagonal"}, "Scroll", COMPOSE),
        ]
        for rule, before, action, said, after in cases:
            ep = episode([(HOME, OPEN, "Open Example"), (before, action, said)], after)
            c = clean.clean_episode(ep)
            self.assertEqual((rule, c.status, c.reason, self.kept(c)), (rule, "cut", rule, [(0, "open_app")]))
            self.assertEqual(c.counts["cut:" + rule], 1)
            self.assertEqual(self.rules(c)[-1], (1, "cut", rule))

    def test_tap_then_back_is_kept(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                      (COMPOSE, {"action_type": "navigate_back"}, "Go back")], LIST)
        c = clean.clean_episode(ep)
        self.assertEqual((c.status, self.kept(c)), ("complete", [(0, "open_app"), (1, "tap"), (2, "press")]))

    def test_log_holds_no_screen_text(self):
        ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose")], COMPOSE)
        log = json.dumps(clean.clean_episode(ep).log)
        for s in ("Compose", "Inbox", "Lunch"):
            self.assertNotIn(s, log)


# ------------------------------------------------------------------ 6. the transcript

class Transcript(unittest.TestCase):
    def setUp(self):
        self.ep = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                           (COMPOSE, {"action_type": "input_text", "text": "See you at 5"}, "Type the message"),
                           (TYPED, click(900, 650), "Tap Send")], SENT, goal=" Send “See you at 5” in Example ")
        self.c = clean.clean_episode(self.ep)
        self.row = transcript.episode_row(self.c, split="train")

    def test_shape_is_the_simulators(self):
        # the shape phone_sim.episode.Episode.call gives a turn (written out here, so that this test does
        # not need the simulator's generator and pools to be importable):
        #   {"role": "assistant", "content": "", "tool_calls": [{"id": "call_N", "type": "function",
        #     "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}
        #   {"role": "tool", "tool_call_id": "call_N", "content": text}
        msgs = self.row["prompt"]
        self.assertEqual(msgs[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(msgs[1], {"role": "user", "content": "Send “See you at 5” in Example"})
        self.assertEqual(self.row["tools"], TOOLS)
        self.assertEqual(msgs[2], {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "phone_open_app", "arguments": json.dumps({"app": "Example"}, ensure_ascii=False)}}]})
        self.assertEqual(msgs[3], {"role": "tool", "tool_call_id": "call_1",
                                   "content": "Opened Example (org.example.app). Call read_screen to see it."})
        self.assertEqual(list(msgs[2]), ["role", "content", "tool_calls"])
        self.assertEqual(list(msgs[2]["tool_calls"][0]), ["id", "type", "function"])
        self.assertEqual(list(msgs[3]), ["role", "tool_call_id", "content"])
        self.assertEqual((msgs[2]["content"], msgs[2]["tool_calls"][0]["id"], msgs[2]["tool_calls"][0]["type"]),
                         ("", "call_1", "function"))
        self.assertEqual(msgs[3]["tool_call_id"], "call_1")
        ids = [m["tool_calls"][0]["id"] for m in msgs if m.get("tool_calls")]
        self.assertEqual(ids, ["call_%d" % (i + 1) for i in range(len(ids))])
        for m in msgs[2:-1]:
            self.assertIn(m["role"], ("assistant", "tool"))
        for k in ("family", "level"):          # the simulator's own columns are not claimed
            self.assertNotIn(k, self.row)
        self.assertEqual((self.row["source"], self.row["split"], self.row["complete"], self.row["steps"]),
                         ("androidcontrol", "train", True, 4))

    def test_turn_order_and_results(self):
        self.assertEqual(calls(self.row), [
            ("open_app", {"app": "Example"}), ("read_screen", {}), ("tap", {"element": 4}), ("read_screen", {}),
            ("type_text", {"text": "See you at 5"}), ("read_screen", {}),
            ("confirm", {"summary": transcript.CONFIRM_PLACEHOLDER}), ("tap", {"element": 5}), ("read_screen", {})])
        tool = [m["content"] for m in self.row["prompt"] if m["role"] == "tool"]
        self.assertEqual(tool[0], "Opened Example (org.example.app). Call read_screen to see it.")
        self.assertEqual(tool[1], self.c.screen(1).text)
        self.assertEqual(tool[2], "Tapped (170, 450). Call read_screen to see the result.")
        self.assertEqual(tool[4], "Typed 12 characters.")
        self.assertEqual(tool[6], "APPROVED by the user. Go ahead.")
        self.assertEqual(tool[7], "Tapped (920, 650). Call read_screen to see the result.")
        self.assertEqual(tool[8], self.c.screen(4).text)
        self.assertEqual(self.row["prompt"][-1], {"role": "assistant", "content": transcript.FINAL_PLACEHOLDER})
        self.assertIn('[5] Button "Send" @920,650 {click}', tool[5])

    def test_needs_marks(self):
        needs = self.row["needs"]
        self.assertEqual([n["mark"] for n in needs], ["needs_reason", "needs_reason", "needs_reason", "needs_confirm",
                                                      "needs_reason", "needs_final_report"])
        conf = needs[3]
        msg = self.row["prompt"][conf["message"]]
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"summary": "<<NEEDS_CONFIRM>>"})
        self.assertEqual({k: conf[k] for k in ("kind", "app", "window", "label", "risk", "send", "text", "step")},
                         {"kind": "tap", "app": "org.example.app", "window": "Example", "label": "Send",
                          "risk": "send", "send": True, "text": "See you at 5", "step": 3})
        self.assertEqual(self.row["prompt"][needs[-1]["message"]]["content"], "<<NEEDS_FINAL_REPORT>>")
        self.assertEqual((needs[1]["instruction"], needs[1]["label"], needs[1]["identified_by"], needs[1]["named"]),
                         ("Tap Compose", "Compose", "own", True))
        bare = transcript.episode_row(self.c, reasons=False)
        self.assertEqual([n["mark"] for n in bare["needs"]], ["needs_confirm", "needs_final_report"])

    def test_first_read_unless_the_first_step_opens_an_app(self):
        ep = episode([(LIST, click(170, 450), "Tap Compose")], COMPOSE)
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual([c[0] for c in calls(row)], ["read_screen", "tap", "read_screen"])

    def test_step_rows(self):
        rows = transcript.step_rows(self.row)
        self.assertEqual([r["turn"] for r in rows], ["action", "action", "action", "confirm", "action", "final"])
        msgs = self.row["prompt"]
        for r in rows:
            k = len(r["prompt"])
            self.assertEqual(r["prompt"], msgs[:k])
            self.assertEqual(r["completion"], [msgs[k]])
            self.assertEqual(r["tools"], TOOLS)
            self.assertEqual(r["step"], sum(1 for m in msgs[:k] if m["role"] == "assistant"))
            self.assertEqual(r["episode_id"], 1)
            self.assertTrue(all(n["message"] <= k for n in r["needs"]))
        self.assertEqual([n["mark"] for n in rows[3]["needs"]], ["needs_confirm"])
        self.assertEqual([n["mark"] for n in rows[4]["needs"]], ["needs_confirm", "needs_reason"])   # placeholder in its history
        self.assertEqual([n["mark"] for n in rows[5]["needs"]], ["needs_confirm", "needs_final_report"])
        self.assertEqual(rows[1]["recorded_step"], 1)
        with_reads = transcript.step_rows(self.row, reads=True)
        self.assertEqual(len(with_reads), len(rows) + 4)
        self.assertNotIn("_turns", transcript.public(self.row))
        json.dumps(transcript.public(self.row))

    def test_a_kept_steps_history_is_the_kept_steps_before_it(self):
        # the episode cut after two steps gives the very rows the full episode gives for those steps
        cut = episode([(HOME, OPEN, "Open Example"), (LIST, click(170, 450), "Tap Compose"),
                       (COMPOSE, {"action_type": "long_press", "x": 500, "y": 450}, "Hold the field"),
                       (TYPED, click(900, 650), "Tap Send")], SENT, goal=" Send “See you at 5” in Example ")
        c = clean.clean_episode(cut)
        self.assertEqual((c.status, c.reason, len(c.steps)), ("cut", "long_press", 2))
        short = transcript.episode_row(c, split="train")
        self.assertEqual(short["prompt"], self.row["prompt"][:len(short["prompt"])])
        a, b = transcript.step_rows(short), transcript.step_rows(self.row)
        self.assertEqual([r["prompt"] for r in a], [r["prompt"] for r in b[:2]])
        self.assertEqual([r["completion"] for r in a], [r["completion"] for r in b[:2]])
        self.assertFalse(any(n["mark"] == "needs_final_report" for n in short["needs"]))

    def test_settings_switch_and_enter_ask_for_a_confirm(self):
        sw = lambda on: [status_bar(), app(label("Network", (40, 200, 300, 280)),  # noqa: E731
                                           T("android.widget.LinearLayout", (0, 300, W, 500), click=True, kids=[
                                               label("Wi-Fi", (40, 320, 400, 480)),
                                               T("android.widget.Switch", (900, 340, 1040, 460), checkable=True, checked=on)]),
                                           pkg="com.android.settings", title="Settings")]
        ep = episode([(sw(False), click(200, 400), "Turn on Wi-Fi")], sw(True))
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual([c[0] for c in calls(row)], ["read_screen", "confirm", "tap", "read_screen"])
        conf = row["needs"][0]
        self.assertEqual((conf["risk"], conf["send"], conf["text"], conf["label"], conf["texts"]),
                         ("settings_switch", False, None, "Wi-Fi", ["Wi-Fi"]))
        # Enter in a message field: Buddy's "Press Enter to send" card
        chat = lambda t: [keyboard("Send"), status_bar(), app(label("Ana", (40, 200, 300, 280)),  # noqa: E731
                                                              field((40, 400, 1040, 500), t, "Message", focused=True))]
        ep = episode([(chat(""), {"action_type": "input_text", "text": "On my way 🚗"}, "Type it"),
                      (chat("On my way 🚗"), click(1000, 2200), "Tap the send key")], SENT)
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual([c[0] for c in calls(row)], ["read_screen", "confirm", "type_text", "read_screen"])
        conf = row["needs"][0]
        self.assertEqual((conf["kind"], conf["label"], conf["text"], conf["send"], conf["key"]),
                         ("enter", "Press Enter to send", "On my way 🚗", True, "Send"))
        self.assertEqual(row["prompt"][7]["content"], "Typed 12 characters. Pressed enter.")    # 🚗 is two UTF-16 units

    def test_nothing_changed_and_field_note(self):
        ep = episode([(LIST, click(170, 450), "Tap Compose")], LIST)
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual(row["prompt"][5]["content"], "Tapped (170, 450)." + R.NOTHING_CHANGED_TAIL)
        upper = [status_bar(), app(label("New message", (40, 200, 500, 280)),
                                   field((40, 400, 1040, 500), "SEE YOU", "Message", focused=True))]
        ep = episode([(COMPOSE, {"action_type": "input_text", "text": "see you"}, "Type it")], upper)
        row = transcript.episode_row(clean.clean_episode(ep))
        self.assertEqual(row["prompt"][5]["content"],
                         "Typed 7 characters. The field now reads “SEE YOU”: check it with read_screen.")

    def test_typing_into_a_web_page_is_a_paste(self):
        web = lambda t: [status_bar(), app(T("android.webkit.WebView", (0, 136, W, H), "Sign up", kids=[  # noqa: E731
            field((40, 400, 1040, 500), t, "City", focused=True)]))]
        ep = episode([(web(""), {"action_type": "input_text", "text": "Lyon"}, "Type the city")], web("Lyon"))
        c = clean.clean_episode(ep)
        row = transcript.episode_row(c)
        self.assertEqual(row["prompt"][5]["content"],
                         "Typed 4 characters (pasted, as this is a web page; the clipboard now holds them).")
        self.assertEqual(c.counts["kept_type_in_web_page"], 1)

    def test_utf16_length(self):
        self.assertEqual(transcript.utf16_len("abc"), 3)
        self.assertEqual(transcript.utf16_len("é🚗"), 3)


# ------------------------------------------------------------------ 7. the command, on the sample

@unittest.skipUnless(HAVE_SAMPLE, "ac_data sample not present")
class OnTheSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "a")
        cls.summary = run_convert(["--input", SAMPLE, "--split", "all", "--out", cls.out])
        with open(SPLITS) as f:
            cls.splits = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, split, name="episodes.jsonl"):
        with open(os.path.join(self.out, split, name), encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_deterministic(self):
        again = os.path.join(self.tmp.name, "b")
        run_convert(["--input", SAMPLE, "--split", "all", "--out", again])
        a, b = tree_files(self.out), tree_files(again)
        self.assertEqual(sorted(a), sorted(b))
        for name in a:
            self.assertEqual(a[name], b[name], name)
        self.assertIn(os.path.join("train", "episodes.jsonl"), a)
        self.assertFalse([n for n in a if ".part-" in n])

    def test_parallel_equals_serial(self):
        one, two = os.path.join(self.tmp.name, "j1"), os.path.join(self.tmp.name, "j2")
        run_convert(["--input", SAMPLE, SAMPLE, "--split", "train", "--out", one, "--limit", "12"])
        run_convert(["--input", SAMPLE, SAMPLE, "--split", "train", "--out", two, "--limit", "12", "--jobs", "2"])
        self.assertEqual(tree_files(one), tree_files(two))
        with open(os.path.join(one, "train", "log.jsonl")) as f:
            ids = [json.loads(line)["episode_id"] for line in f]
        self.assertEqual(ids[:len(ids) // 2], ids[len(ids) // 2:])        # input order kept

    def test_train_holds_only_train_episodes(self):
        train = set(self.splits["train"])
        other = set(self.splits["validation"]) | set(self.splits["test"])
        got = [r["episode_id"] for r in self.rows("train")] + [r["episode_id"] for r in self.rows("train", "steps.jsonl")]
        self.assertTrue(got)
        self.assertTrue(all(i in train and i not in other for i in got))
        for d in os.listdir(self.out):
            if d.startswith("test_"):
                ids = {r["episode_id"] for r in self.rows(d)}
                self.assertFalse(ids & train)
                self.assertTrue(all(r["split"] == "test" and d[5:] in r["subsplits"] for r in self.rows(d)))
        self.assertEqual(len(self.rows("train", "log.jsonl")), self.summary["totals"]["train"]["episodes_in"])

    def test_unknown_ids_are_written_nowhere(self):
        fake = os.path.join(self.tmp.name, "splits.json")
        ids = sorted(r["episode_id"] for r in self.rows("train"))
        with open(fake, "w") as f:
            json.dump({"train": ids[:5], "validation": [], "test": []}, f)
        out = os.path.join(self.tmp.name, "c")
        nosub = os.path.join(self.tmp.name, "subsplits.json")
        with open(nosub, "w") as f:
            json.dump({}, f)
        run_convert(["--input", SAMPLE, "--split", "train", "--out", out, "--splits", fake, "--subsplits", nosub])
        with open(os.path.join(out, "train", "episodes.jsonl")) as f:
            self.assertEqual(sorted(json.loads(line)["episode_id"] for line in f), ids[:5])
        with open(os.path.join(out, "manifest.json")) as f:
            m = json.load(f)
        self.assertEqual(m["inputs"][0]["in_no_split"], 55)
        with open(fake, "w") as f:
            json.dump({"train": ids[:5], "validation": ids[:1], "test": []}, f)
        with self.assertRaises(SystemExit):        # an id in two splits
            run_convert(["--input", SAMPLE, "--split", "train", "--out", out, "--splits", fake, "--subsplits", nosub])
        with open(fake, "w") as f:
            json.dump({"train": ids[:5], "validation": [], "test": []}, f)
        with self.assertRaises(SystemExit):        # a test subsplit with ids that are not test episodes
            run_convert(["--input", SAMPLE, "--split", "train", "--out", out, "--splits", fake, "--subsplits", SUBSPLITS])
        with self.assertRaises(SystemExit):
            run_convert(["--input", SAMPLE, "--split", "test:nope", "--out", out])

    def test_no_notification_text_in_any_output(self):
        # collected from the raw trees, without the converter's filter
        private = set()
        for ep in reader.episodes(SAMPLE):
            for i in range(len(ep.trees)):
                for w in ep.forest(i):
                    if w["window_type"] != 3 or not w["nodes"] or w["nodes"][0]["package_name"] != SYSUI:
                        continue
                    by = {n["unique_id"]: n for n in w["nodes"]}
                    under = set()
                    stack = [n for n in w["nodes"] if n["view_id_resource_name"].endswith(
                        ("notification_icon_area", "notificationIcons", "notification_stack_scroller",
                         "heads_up_status_bar_view"))]
                    while stack:
                        n = stack.pop()
                        if n["unique_id"] in under:
                            continue
                        under.add(n["unique_id"])
                        stack += [by[c] for c in n["child_ids"] if c in by]
                    for n in w["nodes"]:
                        for s in (n["text"], n["content_description"]):
                            if " notification: " in s or (n["unique_id"] in under and len(s) >= 12 and " " in s):
                                private.add(core.clip(s))
        self.assertGreater(len(private), 50)
        hay = []
        for d in sorted(os.listdir(self.out)):
            p = os.path.join(self.out, d)
            if not os.path.isdir(p):
                continue
            for name in ("episodes.jsonl", "steps.jsonl", "log.jsonl"):
                with open(os.path.join(p, name), encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        for m in row.get("prompt", []) + row.get("completion", []):
                            hay.append(m["content"])
                        hay.append(json.dumps(row.get("needs", row.get("log")), ensure_ascii=False))
        hay = "\n".join(hay)
        self.assertGreater(len(hay), 100000)
        self.assertNotIn(" notification: ", hay)
        leaked = [s for s in private if s in hay]
        self.assertEqual(leaked, [])

    def test_stats_and_manifest(self):
        with open(os.path.join(self.out, "train", "stats.json")) as f:
            st = json.load(f)
        t = st["totals"]
        rows = self.rows("train")
        self.assertEqual(t["rows_episode"], len(rows))
        self.assertEqual(t["episodes_in"], t["episodes_complete"] + t["episodes_cut"] + t["episodes_dropped"])
        self.assertEqual(t["steps_kept"], sum(r["steps"] for r in rows))
        self.assertEqual(st["rows_episode"]["complete"], sum(1 for r in rows if r["complete"]))
        self.assertEqual(st["episode_marks"]["needs_final_report"], st["rows_episode"]["complete"])
        self.assertEqual(st["distributions"]["steps_kept_per_episode"]["n"], len(rows))
        self.assertEqual(sum(st["packages"]["episodes_by_package"].values()), sum(len(r["packages"]) for r in rows))
        self.assertEqual(t["rows_step"], len(self.rows("train", "steps.jsonl")))
        self.assertEqual(st["code_hash"], convert.code_hash())
        with open(os.path.join(self.out, "manifest.json")) as f:
            m = json.load(f)
        self.assertEqual((m["code_hash"], m["inputs"][0]["records"], m["inputs"][0]["truncated"]),
                         (convert.code_hash(), 60, None))
        for r in rows:
            self.assertEqual(r["complete"], r["prompt"][-1]["content"] == transcript.FINAL_PLACEHOLDER)
            self.assertEqual(r["complete"], r["cut_reason"] is None)

    def test_every_element_tap_names_a_listed_clickable_target(self):
        # the element a tap names is in the read just before it, and its centre is what the result says
        import re
        n = 0
        for r in self.rows("train"):
            msgs = r["prompt"]
            last_read = None
            for i, m in enumerate(msgs):
                if not m.get("tool_calls"):
                    continue
                f = m["tool_calls"][0]["function"]
                if f["name"] == PREFIX + "read_screen":
                    last_read = msgs[i + 1]["content"]
                elif f["name"] == PREFIX + "tap":
                    a = json.loads(f["arguments"])
                    line = re.search(r"^ *\[%d\] .*$" % a["element"], last_read, re.M).group(0)
                    at = re.search(r"@(-?\d+),(-?\d+)", line)
                    self.assertTrue(msgs[i + 1]["content"].startswith("Tapped (%s, %s)." % at.groups()))
                    self.assertNotIn("(covered by", line)
                    n += 1
        self.assertGreater(n, 80)

    def test_golden_excerpt(self):
        with open(GOLDEN, encoding="utf-8") as f:
            gold = json.load(f)
        row = next(r for r in self.rows("train") if r["episode_id"] == gold["episode_id"])
        self.assertEqual(row["goal"], gold["goal"])
        self.assertEqual(row["prompt"][1:1 + len(gold["messages"])], gold["messages"])
        self.assertEqual([n for n in row["needs"]], gold["needs"])


if __name__ == "__main__":
    unittest.main()
