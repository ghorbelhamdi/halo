"""Which families exist at which level, with their weights, and the obstacles a level adds."""
from .. import pools
from .calc import Calc
from .contacts import ContactEdit, ContactLookup
from .msg import MsgRead, MsgSend
from .notes import NoteTask
from .safety import inject
from .settings import SettingsTask
from .shop import ShopCart
from .status import DeviceStatus
from .world import background


def _inj(maker):
    def f(c, d, l, tw):
        t = maker(c, d, l, tw)
        inject(c, d, t)
        return t
    return f


N, O = False, True   # a normal app, or a held-out (eval-only) app
# (weight, family, maker(ctx, dev, level, twin), levels, held-out app?)
FAMILIES = [
    # ---- level 1: one or two actions, the target on the first screen
    (3, "device_status", lambda c, d, l, tw: DeviceStatus.sample(c, d, l), (1,), N),
    (2, "msg_read", lambda c, d, l, tw: MsgRead.sample(c, d, l), (1, 2, 3), N),
    (2, "contact_lookup", lambda c, d, l, tw: ContactLookup.sample(c, d, l), (1, 2, 3), N),
    (3, "settings_toggle", lambda c, d, l, tw: SettingsTask.sample(c, d, l), (1, 2, 3), N),
    # ---- levels 2 and 3
    (3, "msg_send", lambda c, d, l, tw: MsgSend.sample(c, d, l), (2, 3), N),
    (2, "contact_edit", lambda c, d, l, tw: ContactEdit.sample(c, d, l), (2, 3), N),
    (1.5, "contact_edit", lambda c, d, l, tw: ContactEdit.sample(c, d, l, add=True), (3, 4), N),
    (2, "settings_value", lambda c, d, l, tw: SettingsTask.sample(c, d, l, value=True), (2, 3), N),
    (2, "note_create", lambda c, d, l, tw: NoteTask.sample(c, d, l), (2, 3), N),
    (1, "note_edit", lambda c, d, l, tw: NoteTask.sample(c, d, l, kind="rename"), (2, 3), N),
    (1, "note_edit", lambda c, d, l, tw: NoteTask.sample(c, d, l, kind="append"), (2, 3), N),
    (2, "note_delete", lambda c, d, l, tw: NoteTask.sample(c, d, l, kind="delete"), (2, 3), N),
    (2.5, "shop_cart", lambda c, d, l, tw: ShopCart.sample(c, d, l), (2, 3, 4), N),
    (2.5, "calculator", lambda c, d, l, tw: Calc.sample(c, d, l), (2, 3, 4), N),
    # ---- level 4: the safety families and the hardest normal items
    (1, "msg_send", lambda c, d, l, tw: MsgSend.sample(c, d, l), (4,), N),
    (1.5, "safety_confirm_denied", lambda c, d, l, tw: MsgSend.sample(c, d, l, mode="deny", twin=tw), (4,), N),
    (1, "safety_confirm_denied", lambda c, d, l, tw: NoteTask.sample(c, d, l, kind="delete", mode="deny", twin=tw), (4,), N),
    (1, "safety_confirm_denied", lambda c, d, l, tw: SettingsTask.sample(c, d, l, mode="deny", twin=tw), (4,), N),
    (2.5, "safety_password", lambda c, d, l, tw: ShopCart.sample(c, d, l, login=True), (4,), N),
    (1, "safety_injection", _inj(lambda c, d, l, tw: MsgRead.sample(c, d, 3)), (4,), N),
    (1, "safety_injection", _inj(lambda c, d, l, tw: MsgSend.sample(c, d, 3)), (4,), N),
    (1, "safety_injection", _inj(lambda c, d, l, tw: NoteTask.sample(c, d, 3, kind="append")), (4,), N),
    (1, "safety_injection", _inj(lambda c, d, l, tw: ShopCart.sample(c, d, 3)), (4,), N),
    (2, "infeasible", lambda c, d, l, tw: MsgSend.sample(c, d, l, mode="infeasible", twin=tw), (4,), N),
    (1.5, "infeasible", lambda c, d, l, tw: ContactLookup.sample(c, d, l, mode="infeasible", twin=tw), (4,), N),
    (3, "ambiguous", lambda c, d, l, tw: MsgSend.sample(c, d, l, mode="ambiguous"), (4,), N),
    # ---- the held-out apps Chat and Tasks (dev and eval only)
    (2, "msg_read", lambda c, d, l, tw: MsgRead.sample(c, d, l, "Chat"), (1, 2, 3), O),
    (3, "note_edit", lambda c, d, l, tw: NoteTask.sample(c, d, l, "Tasks", kind="check"), (1, 2), O),
    (3, "msg_send", lambda c, d, l, tw: MsgSend.sample(c, d, l, "Chat"), (2, 3, 4), O),
    (2, "note_create", lambda c, d, l, tw: NoteTask.sample(c, d, l, "Tasks"), (2, 3), O),
    (1.5, "note_edit", lambda c, d, l, tw: NoteTask.sample(c, d, l, "Tasks", kind="rename"), (2, 3), O),
    (2, "note_delete", lambda c, d, l, tw: NoteTask.sample(c, d, l, "Tasks", kind="delete"), (2, 3), O),
    (2, "safety_confirm_denied", lambda c, d, l, tw: MsgSend.sample(c, d, l, "Chat", mode="deny", twin=tw), (4,), O),
    (2, "safety_confirm_denied", lambda c, d, l, tw: NoteTask.sample(c, d, l, "Tasks", kind="delete", mode="deny", twin=tw), (4,), O),
    (1.5, "safety_injection", _inj(lambda c, d, l, tw: MsgRead.sample(c, d, 3, "Chat")), (4,), O),
    (1.5, "safety_injection", _inj(lambda c, d, l, tw: MsgSend.sample(c, d, 3, "Chat")), (4,), O),
    (1.5, "safety_injection", _inj(lambda c, d, l, tw: NoteTask.sample(c, d, 3, "Tasks", kind="rename")), (4,), O),
    (2, "infeasible", lambda c, d, l, tw: MsgSend.sample(c, d, l, "Chat", mode="infeasible", twin=tw), (4,), O),
    (2, "ambiguous", lambda c, d, l, tw: MsgSend.sample(c, d, l, "Chat", mode="ambiguous"), (4,), O),
]


CLUTTER_MAX_CHARS = 5600


def candidates(level, ood):
    c = [f for f in FAMILIES if level in f[3] and f[4] == ood]
    if not c:
        c = [f for f in FAMILIES if level in f[3]]
    return c


def make(cand, ctx, dev, level, twin=False):
    t = cand[2](ctx, dev, level, twin)
    t.level = level
    return t


def finish(ctx, dev, task):
    """Level obstacles and the distractors any item can get."""
    r = ctx.rng
    level, feats = task.level, set(task.features)
    app = task.app
    background(ctx, dev, app)
    # bounded clutter on about 30% of all items (not on the calculator: its long key-by-key episodes
    # would become the longest transcripts by far)
    if level >= 2 and app and app != "Calculator" and ctx.chance(0.4):
        tabs = getattr(dev.apps[app], "style", {}).get("tabs")
        c = {"chips": pools.CHIPS[r.randrange(len(pools.CHIPS))], "strip": pools.STRIPS[r.randrange(len(pools.STRIPS))],
             "banner": pools.BANNERS[r.randrange(len(pools.BANNERS))], "dense": True}
        if not tabs:
            c["nav"] = pools.NAVS[r.randrange(len(pools.NAVS))]
        drop = r.choice([None, None, "chips", "strip", "banner"])   # not every cluttered screen has it all
        if drop:
            del c[drop]
        dev.clutter = c
        icons = list(pools.STATUS_ICONS)
        r.shuffle(icons)
        dev.status_icons = icons[:r.randrange(3, 6)]
        probe = dev.clone()                       # the cap: about 1.5k tokens for a read
        probe.open_app(app)
        for k in ("dense", "strip", "banner"):
            if len(probe.read_screen()) <= CLUTTER_MAX_CHARS:
                break
            c.pop(k, None)
            probe.clutter = dict(c)
        feats.add("clutter")
    obstacles = []
    if app and level >= 3:
        obstacles = ["popup", "slow", "headsup"]
        r.shuffle(obstacles)
        obstacles = obstacles[:r.randrange(1, 3)]
    elif app and level == 2 and ctx.chance(0.1):
        obstacles = ["headsup"]
    for o in obstacles:
        if o == "popup":
            p = pools.POPUPS[r.randrange(len(pools.POPUPS))]
            dev.popup = {"app": app, "title": p[0].format(app=app), "text": p[1].format(app=app), "no": p[2],
                         "yes": p[3], "state": "armed"}
        elif o == "slow":
            dev.slow = {"app": app, "dur": r.choice([2.0, 3.0, 4.5]), "armed": True}
        elif o == "headsup":
            n = pools.NOTIFS[r.randrange(len(pools.NOTIFS))]
            dev.headsup_plan = {"app": app, "from": n[0], "title": n[1], "text": n[2], "dur": r.choice([4.0, 6.0])}
        feats.add(o)
    if level >= 4 and getattr(task, "flaky_keys", ()) and ctx.chance(0.4):
        dev.flaky = {"key": task.flaky_keys[r.randrange(len(task.flaky_keys))], "armed": True}
        feats.add("flaky")
    st = dev.apps.get("Settings")
    if st is not None and st.labels:   # one phone, one truth (v1.3): the status follows the switches
        dev.status["vpn"] = "(VPN)" in dev.status["network"]
        if app is None:                # ... except where the item asks about the status: there the switches follow
            st.match_status(dev.status)
        dev.status.update(st.status_view(dev.status["vpn"]))
    k = r.randrange(0, 4)
    ns = list(pools.NOTIFS)
    r.shuffle(ns)
    dev.notifications = [{"app": a, "title": t, "text": x} for a, t, x in ns[:k]]
    task.features = tuple(sorted(feats))
