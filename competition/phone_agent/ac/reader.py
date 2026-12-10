"""Reads AndroidControl's TFRecord pieces with the standard library only.

Three layers, none of which needs TensorFlow or protobuf:

* ``records(path)``: the TFRecord framing (8-byte little-endian length, 4-byte CRC, payload, 4-byte CRC),
  gzip or plain (told apart by the magic bytes, not the file name). It streams, keeps one record in memory
  and stops quietly at a truncated final record (``Truncated`` says so to callers who ask). CRCs are not
  checked: the sample's are zero.
* ``fields(buf)``: the protobuf wire format (varint, 64-bit, length-delimited, 32-bit).
* ``example(payload)`` / ``forest(buf)``: ``tf.train.Example`` and android_env's
  ``AndroidAccessibilityForest`` (android_env/proto/a11y/*.proto), by field number.

``episodes(path)`` puts them together and yields ``Episode`` objects whose trees stay undecoded bytes until
``Episode.forest(i)`` is called. The "screenshots" feature is skipped without being copied.
"""
import gzip
import json
import struct
import zlib

# ---------------------------------------------------------------- protobuf wire format

VARINT, FIXED64, BYTES, FIXED32 = 0, 1, 2, 5


class WireError(ValueError):
    pass


def varint(buf, i):
    """Returns (value, next index). The value is the unsigned 64-bit reading."""
    result = shift = 0
    n = len(buf)
    while True:
        if i >= n:
            raise WireError("varint runs past the end")
        c = buf[i]
        i += 1
        result |= (c & 0x7F) << shift
        if c < 0x80:
            return result & 0xFFFFFFFFFFFFFFFF, i
        shift += 7
        if shift > 63:
            raise WireError("varint longer than 10 bytes")


def signed(v):
    """An int32/int64 field as protobuf stores a negative number: 64-bit two's complement."""
    return v - (1 << 64) if v >= 1 << 63 else v


def fields(buf):
    """Yields (field number, wire type, value) for one message. Length-delimited values are memoryviews
    (no copy); varints are unsigned ints; fixed values are their raw bytes."""
    if not isinstance(buf, memoryview):
        buf = memoryview(buf)
    i, n = 0, len(buf)
    while i < n:
        key, i = varint(buf, i)
        num, wt = key >> 3, key & 7
        if num == 0:
            raise WireError("field number 0")
        if wt == VARINT:
            v, i = varint(buf, i)
        elif wt == BYTES:
            ln, i = varint(buf, i)
            if i + ln > n:
                raise WireError("length-delimited field runs past the end")
            v = buf[i:i + ln]
            i += ln
        elif wt == FIXED64:
            if i + 8 > n:
                raise WireError("fixed64 runs past the end")
            v = bytes(buf[i:i + 8])
            i += 8
        elif wt == FIXED32:
            if i + 4 > n:
                raise WireError("fixed32 runs past the end")
            v = bytes(buf[i:i + 4])
            i += 4
        else:
            raise WireError("unsupported wire type %d" % wt)
        yield num, wt, v


def _ints(wt, v, out):
    """A repeated integer field, packed (one length-delimited run) or not (one varint per entry)."""
    if wt == VARINT:
        out.append(v)
    elif wt == BYTES:
        j, n = 0, len(v)
        while j < n:
            x, j = varint(v, j)
            out.append(x)
    else:
        raise WireError("integer field with wire type %d" % wt)


def _text(v):
    return bytes(v).decode("utf-8", "replace")


# ---------------------------------------------------------------- tf.train.Example

def example(payload, skip=("screenshots",)):
    """Example{features=1}; Features{feature=1 (map entry: key=1, value=2)};
    Feature{bytes_list=1, float_list=2, int64_list=3}; each list{value=1}.
    Returns {name: list of bytes | list of int | list of float}. Features named in `skip` come back as []."""
    out = {}
    for num, wt, feats in fields(payload):
        if num != 1 or wt != BYTES:
            continue
        for num2, wt2, entry in fields(feats):
            if num2 != 1 or wt2 != BYTES:
                continue
            key, value = None, None
            for num3, wt3, v in fields(entry):
                if num3 == 1 and wt3 == BYTES:
                    key = _text(v)
                elif num3 == 2 and wt3 == BYTES:
                    value = v
            if key is None:
                continue
            if key in skip or value is None:
                out[key] = []
                continue
            vals = []
            for num4, wt4, lst in fields(value):
                if wt4 != BYTES:
                    continue
                if num4 == 1:      # BytesList
                    vals.extend(bytes(x) for n5, w5, x in fields(lst) if n5 == 1 and w5 == BYTES)
                elif num4 == 3:    # Int64List
                    for n5, w5, x in fields(lst):
                        if n5 == 1:
                            tmp = []
                            _ints(w5, x, tmp)
                            vals.extend(signed(t) for t in tmp)
                elif num4 == 2:    # FloatList
                    for n5, w5, x in fields(lst):
                        if n5 != 1:
                            continue
                        if w5 == FIXED32:
                            vals.append(struct.unpack("<f", x)[0])
                        elif w5 == BYTES:
                            vals.extend(struct.unpack("<%df" % (len(x) // 4), bytes(x[:len(x) // 4 * 4])))
            out[key] = vals
    return out


# ---------------------------------------------------------------- the accessibility forest

WINDOW_TYPES = {1: "application", 2: "input_method", 3: "system", 4: "accessibility_overlay", 5: "split_divider"}

# AndroidAccessibilityNodeInfo: field number -> (name, kind)
_NODE_STR = {3: "class_name", 4: "content_description", 5: "hint_text", 6: "package_name", 7: "text",
             10: "view_id_resource_name", 31: "tooltip_text"}
_NODE_INT = {1: "unique_id", 8: "text_selection_start", 9: "text_selection_end", 11: "window_id", 27: "depth",
             28: "labeled_by_id", 29: "label_for_id", 30: "drawing_order"}
_NODE_BOOL = {12: "is_checkable", 13: "is_checked", 14: "is_clickable", 15: "is_editable", 16: "is_enabled",
              17: "is_focusable", 18: "is_focused", 19: "is_long_clickable", 20: "is_password",
              21: "is_scrollable", 22: "is_selected", 23: "is_visible_to_user"}
_WINDOW_INT = {2: "display_id", 3: "id", 4: "layer", 6: "window_type"}
_WINDOW_BOOL = {7: "is_accessibility_focused", 8: "is_active", 9: "is_focused", 10: "is_in_picture_in_picture_mode"}


def rect(buf):
    """ProtoRect{left=1, top=2, right=3, bottom=4} -> (l, t, r, b)."""
    r = [0, 0, 0, 0]
    for num, wt, v in fields(buf):
        if 1 <= num <= 4 and wt == VARINT:
            v = signed(v)
            if v >= 1 << 31:          # an int32 written without sign extension
                v -= 1 << 32
            r[num - 1] = v
    return tuple(r)


def node(buf):
    """One AndroidAccessibilityNodeInfo as a dict. Missing fields get proto3 defaults; `actions` (24) and
    `clickable_spans` (26) are counted, not decoded."""
    d = {"unique_id": 0, "bounds": (0, 0, 0, 0), "class_name": "", "content_description": "", "hint_text": "",
         "package_name": "", "text": "", "view_id_resource_name": "", "tooltip_text": "", "child_ids": [],
         "n_actions": 0, "n_spans": 0, "depth": 0, "drawing_order": 0, "window_id": 0}
    for name in _NODE_BOOL.values():
        d[name] = False
    for num, wt, v in fields(buf):
        if num in _NODE_BOOL:
            if wt == VARINT:
                d[_NODE_BOOL[num]] = bool(v)
        elif num in _NODE_STR:
            if wt == BYTES:
                d[_NODE_STR[num]] = _text(v)
        elif num == 2:
            if wt == BYTES:
                d["bounds"] = rect(v)
        elif num == 25:
            _ints(wt, v, d["child_ids"])
        elif num in _NODE_INT:
            if wt == VARINT:
                d[_NODE_INT[num]] = signed(v)
        elif num == 24:
            d["n_actions"] += 1
        elif num == 26:
            d["n_spans"] += 1
    return d


def window(buf):
    """One AndroidAccessibilityWindowInfo as a dict with its nodes in recorded order."""
    d = {"bounds": (0, 0, 0, 0), "display_id": 0, "id": 0, "layer": 0, "title": "", "window_type": 0, "nodes": []}
    for name in _WINDOW_BOOL.values():
        d[name] = False
    for num, wt, v in fields(buf):
        if num == 11 and wt == BYTES:        # AndroidAccessibilityTree{nodes=1}
            for n2, w2, nb in fields(v):
                if n2 == 1 and w2 == BYTES:
                    d["nodes"].append(node(nb))
        elif num == 1 and wt == BYTES:
            d["bounds"] = rect(v)
        elif num == 5 and wt == BYTES:
            d["title"] = _text(v)
        elif num in _WINDOW_INT and wt == VARINT:
            d[_WINDOW_INT[num]] = signed(v)
        elif num in _WINDOW_BOOL and wt == VARINT:
            d[_WINDOW_BOOL[num]] = bool(v)
    return d


def forest(buf):
    """AndroidAccessibilityForest{windows=1} -> list of window dicts, in recorded order."""
    return [window(v) for num, wt, v in fields(buf) if num == 1 and wt == BYTES]


# ---------------------------------------------------------------- TFRecord framing

class Truncated(Exception):
    """The file ended inside a record (a download still running, or a cut copy)."""


def open_maybe_gzip(path):
    f = open(path, "rb")
    magic = f.read(2)
    f.seek(0)
    if magic == b"\x1f\x8b":
        return gzip.GzipFile(fileobj=f, mode="rb"), f
    return f, f


def _read_exact(f, n):
    """Up to n bytes; fewer only at the end of the data (also when the gzip stream itself is cut)."""
    chunks = []
    got = 0
    while got < n:
        try:
            b = f.read(n - got)
        except (EOFError, gzip.BadGzipFile, zlib.error):   # the compressed stream itself is cut or damaged
            break
        if not b:
            break
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def records(path, strict=False, on_truncated=None):
    """Yields each record's payload (bytes). A final record that is cut short is not yielded; with
    strict=True it raises Truncated, otherwise on_truncated(message) is called when given."""
    f, raw = open_maybe_gzip(path)
    try:
        while True:
            head = _read_exact(f, 12)
            if not head:
                return
            problem = None
            if len(head) < 12:
                problem = "the file ends inside a record header"
            else:
                (n,) = struct.unpack("<Q", head[:8])
                payload = _read_exact(f, n)
                if len(payload) < n:
                    problem = "the file ends inside a record (%d of %d bytes)" % (len(payload), n)
                elif len(_read_exact(f, 4)) < 4:
                    problem = "the file ends before a record's closing checksum"
            if problem:
                if strict:
                    raise Truncated(problem)
                if on_truncated is not None:
                    on_truncated(problem)
                return
            yield payload
    finally:
        if f is not raw:
            f.close()
        raw.close()


# ---------------------------------------------------------------- episodes

class Episode:
    """One AndroidControl episode. trees[i] is the screen before actions[i]; trees[-1] is the last screen."""

    __slots__ = ("episode_id", "goal", "actions", "instructions", "trees", "widths", "heights")

    def __init__(self, episode_id, goal, actions, instructions, trees, widths, heights):
        self.episode_id, self.goal, self.actions, self.instructions = episode_id, goal, actions, instructions
        self.trees, self.widths, self.heights = trees, widths, heights

    def forest(self, i):
        return forest(self.trees[i])

    def size(self, i):
        """(width, height) of screen i, from the screenshot sizes."""
        return self.widths[i], self.heights[i]


def episode(payload):
    ex = example(payload)
    actions = []
    for a in ex.get("actions", ()):
        try:
            actions.append(json.loads(a.decode("utf-8", "replace")))
        except ValueError:
            actions.append({"action_type": "unparsed"})
    return Episode(
        episode_id=(ex.get("episode_id") or [-1])[0],
        goal=(ex.get("goal") or [b""])[0].decode("utf-8", "replace"),
        actions=actions,
        instructions=[s.decode("utf-8", "replace") for s in ex.get("step_instructions", ())],
        trees=ex.get("accessibility_trees", []),
        widths=ex.get("screenshot_widths", []),
        heights=ex.get("screenshot_heights", []))


def episodes(path, strict=False, on_truncated=None):
    for payload in records(path, strict=strict, on_truncated=on_truncated):
        yield episode(payload)
