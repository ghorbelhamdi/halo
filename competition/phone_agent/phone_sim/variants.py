"""Start states (v1.4.0). An item of any suite can be built in a variant: the same task and world, started
somewhere else than on the home screen. The variant is applied after the item is built, from a random
stream of its own, so the item itself is the one that the plain build gives.

  background   Buddy's background mode: the chat works on its own hidden screen, which starts empty; the
               user's real screen shows Buddy's chat with the request, the home screen or another app
  start        normal mode, not on the home screen: another app in front, the task's own app already in
               front, a dialog open (the task app's own pop-up, or one of another app), the notification
               shade or the recent apps
"""
import hashlib
import random

from . import pools
from .device import BUDDY, EMPTY, HOME, RECENTS, SHADE

VARIANTS = ("background", "start")


def _rng(split, seed, index, suite, variant):
    h = hashlib.sha256(("%s:%d:%d:%s:variant:%s" % (split, seed, index, suite, variant)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def apply(task, dev, variant, split, seed, index, suite="phone"):
    if variant not in VARIANTS:
        raise ValueError("unknown variant %r (%s)" % (variant, " or ".join(VARIANTS)))
    r = _rng(split, seed, index, suite, variant)
    others = [n for n in dev.apps if n != task.app and n != "Chrome"]
    feats = set(task.features)
    if variant == "background":
        if getattr(task, "bg_ok", True) is False:
            return                                 # (a question about the notification shade: not in this mode)
        dev.bg, dev.front, dev.kb = True, EMPTY, False
        x = r.random()
        dev.user_view = BUDDY if x < 0.6 else HOME if x < 0.72 else others[r.randrange(len(others))]
        dev.headsup_plan = None                    # a heads-up notification shows on the real screen only
        feats.discard("headsup")
        feats.add("background")
    else:
        x = r.random()
        kind = "other_app" if x < 0.4 else "same_app" if x < 0.55 else "dialog" if x < 0.8 else \
            "shade" if x < 0.9 else "recents"
        if kind == "same_app" and task.app is None:
            kind = "other_app"
        if kind == "other_app":
            dev._launch(others[r.randrange(len(others))])
        elif kind == "same_app":
            dev._launch(task.app)
        elif kind == "dialog":
            p = dev.popup
            if p and p["state"] == "armed" and r.random() < 0.5:     # the task app's own pop-up, already open
                dev._launch(p["app"])
                p["state"] = "showing"
            else:
                name = others[r.randrange(len(others))]
                q = pools.POPUPS[r.randrange(len(pools.POPUPS))]
                dev._launch(name)
                dev.popup0 = {"app": name, "title": q[0].format(app=name), "text": q[1].format(app=name),
                              "no": q[2], "yes": q[3], "state": "showing"}
        elif kind == "shade":
            dev.back_to, dev.front = HOME, SHADE
        else:
            dev.back_to, dev.front = HOME, RECENTS
        feats.add("start:" + kind)
    task.features = tuple(sorted(feats))
    task.variant = variant
