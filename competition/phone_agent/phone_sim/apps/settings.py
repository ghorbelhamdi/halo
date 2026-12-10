"""Settings: a main page with sections, pages of switches, choices and sliders. The section names, their
order and the labels are drawn per world, so no layout can be memorised."""
from ..core import Node
from ..ui import B, T, dialog, root, row, rows, toolbar
from .base import App

# id -> (page, kind, label variants, options for a choice). Kinds: switch, choice, slider.
CATALOG = {
    "wifi": ("network", "switch", ["Wi-Fi", "Wi-Fi", "WLAN"], None),
    "bluetooth": ("network", "switch", ["Bluetooth"], None),
    "airplane": ("network", "switch", ["Airplane mode", "Flight mode"], None),
    "hotspot": ("network", "switch", ["Wi-Fi hotspot", "Mobile hotspot", "Portable hotspot"], None),
    "data_saver": ("network", "switch", ["Data saver", "Data saving mode"], None),
    "dark": ("display", "switch", ["Dark theme", "Dark mode"], None),
    "rotate": ("display", "switch", ["Auto-rotate screen", "Auto-rotate"], None),
    "adaptive": ("display", "switch", ["Adaptive brightness", "Automatic brightness"], None),
    "night": ("display", "switch", ["Night Light", "Eye comfort shield", "Blue light filter"], None),
    "timeout": ("display", "choice", ["Screen timeout", "Sleep"], ["15 seconds", "30 seconds", "1 minute",
                                                                   "2 minutes", "5 minutes", "10 minutes"]),
    "font": ("display", "choice", ["Font size", "Text size"], ["Small", "Default", "Large", "Largest"]),
    "brightness": ("display", "slider", ["Brightness", "Brightness level"], None),
    "vibrate": ("sound", "switch", ["Vibrate for calls", "Vibrate while ringing"], None),
    "touch": ("sound", "switch", ["Touch sounds", "Tap sounds"], None),
    "dnd": ("sound", "switch", ["Do Not Disturb"], None),
    "ringtone": ("sound", "choice", ["Phone ringtone", "Ringtone"], ["Aurora", "Pebble", "Canopy", "Marimba Sky",
                                                                    "Tidal", "Old Bell"]),
    "media": ("sound", "slider", ["Media volume"], None),
    "saver": ("battery", "switch", ["Battery Saver", "Power saving mode"], None),
    "percent": ("battery", "switch", ["Show battery percentage", "Battery percentage"], None),
    "auto_time": ("system", "switch", ["Set time automatically", "Automatic date and time"], None),
    "h24": ("system", "switch", ["Use 24-hour format", "24-hour clock"], None),
    "language": ("system", "choice", ["System language", "Language"], ["English", "Deutsch", "Français",
                                                                      "Español", "Italiano", "Nederlands"]),
    "location": ("privacy", "switch", ["Use location", "Location"], None),
    # look-alikes of the settings above, in every split (v1.1): a similar name, another job
    "wifi_scan": ("network", "switch", ["Wi-Fi scanning", "Allow Wi-Fi scanning"], None),
    "wifi_auto": ("network", "switch", ["Turn on Wi-Fi automatically", "Auto-reconnect Wi-Fi"], None),
    "bt_scan": ("network", "switch", ["Bluetooth scanning", "Allow Bluetooth scanning"], None),
    "mobile_data": ("network", "switch", ["Mobile data", "Cellular data"], None),
    "roaming": ("network", "switch", ["Data roaming", "Roaming data"], None),
    "dark_schedule": ("display", "switch", ["Dark theme schedule", "Scheduled dark mode"], None),
    "night_schedule": ("display", "switch", ["Night Light schedule", "Scheduled eye comfort"], None),
    "vibrate_notif": ("sound", "switch", ["Vibrate for notifications", "Vibrate for alerts"], None),
    "touch_vibe": ("sound", "switch", ["Touch vibration", "Tap vibration"], None),
    "dnd_calls": ("sound", "switch", ["Calls during Do Not Disturb", "Allow calls in Do Not Disturb"], None),
    "saver_auto": ("battery", "switch", ["Turn on Battery Saver automatically", "Automatic power saving"], None),
    "auto_tz": ("system", "switch", ["Set time zone automatically", "Automatic time zone"], None),
    "location_acc": ("privacy", "switch", ["Location accuracy", "Improve location accuracy"], None),
    "location_history": ("privacy", "switch", ["Location history", "Save location history"], None),
    # settings that exist only in dev/eval worlds (held-out target entities)
    "nfc": ("network", "switch", ["NFC", "NFC and contactless"], None),
    "wifi_calling": ("network", "switch", ["Wi-Fi calling", "Calls over Wi-Fi"], None),
    "always_on": ("display", "switch", ["Always-on display", "Always show time and info"], None),
    "refresh": ("display", "choice", ["Refresh rate", "Motion smoothness"], ["60 Hz", "90 Hz", "120 Hz"]),
    "lock_sound": ("sound", "switch", ["Screen locking sound", "Lock screen sound"], None),
    "adaptive_battery": ("battery", "switch", ["Adaptive Battery", "Adaptive power"], None),
    "backup": ("system", "switch", ["Back up my data", "Automatic backup"], None),
    "clipboard": ("privacy", "switch", ["Show clipboard access", "Clipboard alerts"], None),
    "nfc_unlock": ("network", "switch", ["Require unlock for NFC", "NFC only when unlocked"], None),
    "smart_switch": ("network", "switch", ["Switch to mobile data automatically", "Smart network switch"], None),
    "lift_wake": ("display", "switch", ["Lift to wake", "Raise to wake"], None),
    "tap_wake": ("display", "switch", ["Double tap to wake", "Tap to wake screen"], None),
    "extra_dim": ("display", "switch", ["Extra dim", "Extra dim screen"], None),
    "dial_tones": ("sound", "switch", ["Dial pad tones", "Keypad tones"], None),
    "charge_sound": ("sound", "switch", ["Charging sounds", "Charging sound and vibration"], None),
    "mono_audio": ("sound", "switch", ["Mono audio", "Combine stereo channels"], None),
    "fast_charge": ("battery", "switch", ["Fast charging", "Quick charge"], None),
    "battery_protect": ("battery", "switch", ["Protect battery", "Battery protection"], None),
    "auto_update": ("system", "switch", ["Auto-update apps", "Update apps automatically"], None),
    "one_handed": ("system", "switch", ["One-handed mode", "Reach mode"], None),
    "mic_access": ("privacy", "switch", ["Microphone access", "Mic access"], None),
    "camera_access": ("privacy", "switch", ["Camera access"], None),
    "ad_personal": ("privacy", "switch", ["Personalised ads", "Ad personalisation"], None),
    "usage_diag": ("privacy", "switch", ["Usage and diagnostics", "Send diagnostic data"], None),
}
EVAL_ONLY = ("nfc", "wifi_calling", "always_on", "refresh", "lock_sound", "adaptive_battery", "backup", "clipboard",
             "nfc_unlock", "smart_switch", "lift_wake", "tap_wake", "extra_dim", "dial_tones", "charge_sound",
             "mono_audio", "fast_charge", "battery_protect", "auto_update", "one_handed", "mic_access", "camera_access",
             "ad_personal", "usage_diag")
LOOKALIKES = ("wifi_scan", "wifi_auto", "bt_scan", "mobile_data", "roaming", "dark_schedule", "night_schedule",
              "vibrate_notif", "touch_vibe", "dnd_calls", "saver_auto", "auto_tz", "location_acc", "location_history")
# settings whose names are easy to mix up: when one of them is the target, the others of its group that the
# split has are on the phone too
GROUPS = [("wifi", "wifi_scan", "wifi_auto", "wifi_calling", "hotspot"), ("bluetooth", "bt_scan"),
          ("data_saver", "mobile_data", "roaming", "smart_switch"), ("dark", "dark_schedule"),
          ("night", "night_schedule", "extra_dim"), ("vibrate", "vibrate_notif"),
          ("touch", "touch_vibe", "lock_sound", "charge_sound", "dial_tones"), ("dnd", "dnd_calls"),
          ("saver", "saver_auto", "adaptive_battery", "battery_protect", "fast_charge"), ("auto_time", "auto_tz"),
          ("location", "location_acc", "location_history"), ("nfc", "nfc_unlock"), ("mic_access", "camera_access"),
          ("lift_wake", "tap_wake", "always_on"), ("adaptive", "adaptive_battery"), ("backup", "auto_update"),
          ("ad_personal", "usage_diag", "clipboard"), ("rotate", "one_handed"), ("airplane", "mobile_data"),
          ("percent", "saver"), ("h24", "auto_time"), ("media", "mono_audio")]
P_LOOKALIKE, P_EVAL_ONLY = 0.35, 0.34   # each optional setting is on a phone with this chance


def confusable(sid):
    """Names of other settings that contain one of sid's names ("Wi-Fi" in "Wi-Fi scanning"): a confirm that
    names one of those does not name sid."""
    import re
    norm = lambda x: re.sub(r"\s+", " ", x).strip().casefold()
    mine = [norm(n) for n in CATALOG[sid][2]]
    return sorted(set(n for o, v in CATALOG.items() if o != sid for n in v[2]
                      if any(m in norm(n) and m != norm(n) for m in mine)))


def group_of(sid):
    """The settings that are easy to mix up with sid (not sid itself)."""
    out = []
    for g in GROUPS:
        if sid in g:
            out += [x for x in g if x != sid and x not in out]
    return out


PAGES = {
    "network": ["Network & internet", "Connections", "Wi-Fi & network"],
    "display": ["Display", "Screen", "Display & brightness"],
    "sound": ["Sound & vibration", "Sounds", "Audio & haptics"],
    "battery": ["Battery", "Power", "Battery & device care"],
    "system": ["System", "General", "General management"],
    "privacy": ["Privacy", "Privacy & permissions", "Privacy dashboard"],
}
QUICK = ("wifi", "bluetooth", "airplane", "dnd", "dark")


class Settings(App):
    name = "Settings"
    pkg = "org.simphone.settings"

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"values": {}}            # id -> bool | option index | percent
        self.ui.update(screen="main", page=None, dlg=None)
        self.labels = {}                      # id -> the label this world shows
        self.page_labels = {}
        self.page_order = []
        self.order = {}                       # page -> ids in order
        self.top = []                         # ids shown on the main page
        self.eval_world = False

    def available(self, sid, eval_world):
        return sid in CATALOG and (eval_world or sid not in EVAL_ONLY)

    def layout(self, rng, eval_world):
        """Draws this world's layout and values. The settings of v1 are always there; each look-alike and
        (in dev/eval worlds) each eval-only setting only on some phones."""
        ids = [i for i in CATALOG if i not in LOOKALIKES and i not in EVAL_ONLY
               or i in LOOKALIKES and rng.random() < P_LOOKALIKE
               or i in EVAL_ONLY and eval_world and rng.random() < P_EVAL_ONLY]
        self.eval_world = eval_world
        self.page_order = list(PAGES)
        rng.shuffle(self.page_order)
        for p, names in PAGES.items():
            self.page_labels[p] = names[rng.randrange(len(names))]
            self.order[p] = [i for i in ids if CATALOG[i][0] == p]
            rng.shuffle(self.order[p])
        for i in ids:
            _, kind, names, opts = CATALOG[i]
            self.labels[i] = names[rng.randrange(len(names))]
            self.data["values"][i] = (rng.random() < 0.5) if kind == "switch" else rng.randrange(len(opts)) \
                if kind == "choice" else rng.randrange(1, 10) * 10
        sw = [i for i in ids if CATALOG[i][1] == "switch"]
        rng.shuffle(sw)
        self.top = sw[:rng.randrange(2, 5)]

    def add(self, rng, sid):
        """Puts a setting that this phone lacks at a random place on its page, with a drawn label and value."""
        if sid in self.labels:
            return
        p, kind, names, opts = CATALOG[sid]
        self.order[p].insert(rng.randrange(len(self.order[p]) + 1), sid)
        self.labels[sid] = names[rng.randrange(len(names))]
        self.data["values"][sid] = (rng.random() < 0.5) if kind == "switch" else rng.randrange(len(opts)) \
            if kind == "choice" else rng.randrange(1, 10) * 10

    def add_group(self, rng, sid):
        """Makes sure the look-alikes of sid that this split has are on the phone."""
        for x in group_of(sid):
            if self.available(x, self.eval_world):
                self.add(rng, x)

    def value_text(self, sid, v=None):
        v = self.data["values"][sid] if v is None else v
        kind, opts = CATALOG[sid][1], CATALOG[sid][3]
        return opts[v] if kind == "choice" else ("%d percent" % v if kind == "slider" else ("On" if v else "Off"))

    def status_view(self, vpn=False):
        """What phone_device_status and the status bar say that is the switches' own business: the network
        and the battery saver follow them (v1.3; before, the two were drawn apart and could disagree)."""
        v = self.data["values"]
        if v.get("airplane"):
            net = "offline"
        elif v.get("wifi"):
            net = "Wi-Fi (VPN)" if vpn else "Wi-Fi"
        elif v.get("mobile_data", True):
            net = "mobile data"
        else:
            net = "offline"
        return {"network": net, "saver": bool(v.get("saver"))}

    def match_status(self, status):
        """Sets the switches to the status a world drew (for items that ask about the status)."""
        v = self.data["values"]
        net = status["network"]
        v["airplane"] = net == "offline"
        v["wifi"] = net.startswith("Wi-Fi")
        if "mobile_data" in v and net == "mobile data":
            v["mobile_data"] = True
        v["saver"] = bool(status["saver"])

    def quick_tiles(self):
        return [(i, self.labels[i], bool(self.data["values"][i])) for i in QUICK if i in self.labels]

    def page_of(self, sid):
        return CATALOG[sid][0]

    def _row(self, fr, sid, y):
        kind = CATALOG[sid][1]
        v = self.data["values"][sid]
        k = [T(fr, self.labels[sid], 48, y + 30, h=60, maxw=700)] if kind != "slider" else []
        if kind == "switch":
            k.append(Node("Switch", None, fr.rect(900, y + 36, 130, 80), click=True, checkable=True, checked=bool(v),
                          key="sw:" + sid))
        elif kind == "choice":
            k.append(T(fr, self.value_text(sid), 48, y + 92, h=44, maxw=700))
        else:
            k.append(Node("SeekBar", None, fr.rect(48, y + 96, 984, 48), state="%d percent" % v, key="slider:" + sid,
                          desc=self.labels[sid],
                          meta={"value": v}))
            return Node("LinearLayout", None, fr.rect(0, y, 1080, 160), kids=k)
        return row(fr, "set:" + sid, y, 160, k, longclick=False)

    def windows(self, fr):
        ui = self.ui
        kids = []
        if ui["screen"] == "main":
            kids += toolbar(fr, "Settings")
            items = [("set", i) for i in self.top] + [("page", p) for p in self.page_order]

            def mk(i, y):
                kind, x = items[i]
                if kind == "set":
                    return self._row(fr, x, y)
                names = [self.labels[s] for s in self.order[x][:3]]
                return row(fr, "page:" + x, y, 160, [T(fr, self.page_labels[x], 48, y + 26, h=60),
                                                     T(fr, ", ".join(names), 48, y + 90, h=44, maxw=980)],
                           longclick=False)
            kids.append(rows(fr, "list:main", fr.ctop, fr.cbot, len(items), self.off("list:main"), 160, mk))
        else:
            p = ui["page"]
            kids += toolbar(fr, self.page_labels[p], up=True)
            ids = self.order[p]
            kids.append(rows(fr, "list:page", fr.ctop, fr.cbot, len(ids), self.off("list:page"), 160,
                             lambda i, y: self._row(fr, ids[i], y)))
        main = self.main(fr, root(fr, ui["screen"] + ":" + str(ui["page"]), kids))
        dlg = None
        if ui["dlg"]:
            sid = ui["dlg"]
            opts = CATALOG[sid][3]
            cur = self.data["values"][sid]

            def body(y):
                out = []
                for i, o in enumerate(opts):
                    out.append(Node("RadioButton", o, fr.rect(150, y + i * 110, 780, 100), click=True, checkable=True,
                                    checked=(i == cur), key="opt:%s:%d" % (sid, i)))
                return out
            dlg = dialog(fr, self.pkg, self.labels[sid], [], [("Cancel", "dlg:cancel")], extra=(body, 110 * len(opts)))
        return self.stack(main, dlg)

    def toggle(self, sid):
        v = self.data["values"]
        old = v[sid]
        v[sid] = not old
        self.dev.emit("setting", id=sid, label=self.labels[sid], labels=CATALOG[sid][2], old=old, new=v[sid],
                      value=None, avoid=confusable(sid))

    def tap(self, key):
        ui = self.ui
        if key.startswith("page:"):
            self.go("page", page=key[5:])
            ui["off"].pop("list:page", None)
        elif key == "nav:up":
            self.back()
        elif key.startswith("sw:"):
            self.toggle(key[3:])
        elif key.startswith("set:"):
            sid = key[4:]
            if CATALOG[sid][1] == "switch":
                self.toggle(sid)
            else:
                ui["dlg"] = sid
        elif key.startswith("opt:"):
            _, sid, i = key.split(":")
            old = self.data["values"][sid]
            self.data["values"][sid] = int(i)
            ui["dlg"] = None
            if old != int(i):
                self.dev.emit("setting", id=sid, label=self.labels[sid], labels=CATALOG[sid][2], old=old, new=int(i),
                              value=CATALOG[sid][3][int(i)], avoid=confusable(sid))
        elif key == "dlg:cancel":
            ui["dlg"] = None

    def slide(self, key, fraction):
        sid = key[7:]
        old = self.data["values"][sid]
        new = int(round(fraction * 10)) * 10
        if new != old:
            self.data["values"][sid] = new
            self.dev.emit("setting", id=sid, label=self.labels[sid], labels=CATALOG[sid][2], old=old, new=new,
                          value="%d percent" % new, avoid=confusable(sid))

    def back(self):
        if self.ui["dlg"]:
            self.ui["dlg"] = None
            return True
        if self.ui["screen"] == "main":
            return False
        self.go("main", page=None)
        return True
