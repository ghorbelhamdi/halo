"""World building shared by the families: the phone, its people and each app's background content."""
from .. import content15 as C15
from .. import pools
from ..apps.messages import Chat, Messages
from ..device import Device
from ..phrasings import P

SIZES = [(720, 1600), (1080, 2340), (1080, 2400), (1440, 3120)]
EVAL_SIZE = (1220, 2712)   # an eval-only screen size
NORMAL_APPS = ["Messages", "Contacts", "Settings", "Notes", "Calculator", "Shop"]
EVAL_APPS = ["Tasks", "Chat"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class Ctx:
    """What a sampler draws from: the split's part of every pool, through one seeded RNG."""

    def __init__(self, split, rng):
        self.split, self.rng = split, rng
        self.part = pools.part(split)
        self._c = {}
        self.used_names = set()
        self.people = []

    def pool(self, items, key):
        if key not in self._c:
            self._c[key] = pools.pick(items, self.split)
        return self._c[key]

    def one(self, items, key):
        p = self.pool(items, key)
        return p[self.rng.randrange(len(p))]

    def some(self, items, key, n):
        p = list(self.pool(items, key))
        self.rng.shuffle(p)
        return p[:n]

    def phrase(self, key):
        l = P[key][self.part] if isinstance(P[key], dict) else P[key]
        return l[self.rng.randrange(len(l))]

    def pool_phr(self, key):
        return P[key][self.part] if isinstance(P[key], dict) else P[key]

    def say(self, key, **kw):
        return self.phrase(key).format(**kw)

    def chance(self, p):
        return self.rng.random() < p

    def phone(self):
        r = self.rng
        # made-up numbers under the prefix 000, which no network gives out; the last digit is even in train
        # worlds and odd in dev/eval worlds, so no number is ever on both sides
        last = r.randrange(5) * 2 + (0 if self.part == "train" else 1)
        return "000 %03d %03d %02d%d" % (r.randrange(1000), r.randrange(1000), r.randrange(100), last)

    def person(self, first=None, last=None):
        r = self.rng
        fp, lp = self.pool(pools.FIRST, "first"), self.pool(pools.LAST, "last")
        for _ in range(400):
            f = first or fp[r.randrange(len(fp))]
            l = last or lp[r.randrange(len(lp))]
            if f + " " + l not in self.used_names and (first or not any(p["first"] == f for p in self.people)):
                break
        name = f + " " + l
        self.used_names.add(name)
        p = {"id": len(self.people) + 1, "first": f, "last": l, "name": name, "mobile": self.phone(),
             "work": self.phone() if r.random() < 0.6 else "", "home": self.phone() if r.random() < 0.3 else "",
             "email": "%s.%s@%s" % (f.lower(), l.lower(), r.choice(["mailbox.example", "post.example", "inbox.example"]))
             if r.random() < 0.7 else ""}
        self.people.append(p)
        return p


def new_device(ctx):
    r = ctx.rng
    sizes = SIZES + ([EVAL_SIZE] * 2 if ctx.part == "eval" else [])
    W, H = sizes[r.randrange(len(sizes))]
    dev = Device(W, H)
    h, m = r.randrange(6, 23), r.randrange(60)
    h24 = r.random() < 0.6
    dev.clock = "%d:%02d" % (h if h24 or h <= 12 else h - 12, m)
    free = round(r.uniform(3, 90), 1)
    dev.status = {"battery": r.randrange(8, 100), "charging": r.random() < 0.25, "saver": r.random() < 0.15,
                  "network": r.choice(["Wi-Fi", "Wi-Fi", "mobile data", "offline", "Wi-Fi (VPN)"]),
                  "time": "%s 2031-%02d-%02d %02d:%02d" % (ctx.one(pools.WEEKDAYS, "weekday"), r.randrange(1, 13),
                                                         r.randrange(1, 29), h, m),
                  "tz": ctx.one(pools.CITIES, "city"), "free": free,
                  "total": r.choice([x for x in (64.0, 128.0, 256.0, 512.0) if x > free + 5]),
                  "ringer": r.choice(["normal", "normal", "vibrate", "silent"])}
    icons = list(pools.STATUS_ICONS)
    r.shuffle(icons)
    dev.status_icons = icons[:r.randrange(0, 3)]
    dev.status["device"] = device_info(ctx.split, dev.status)
    return dev


# v1.7.0: the phone itself, as Buddy 2.7.x's device_status prints it (PhoneTools.deviceStatus: "Device: <name>
# (<model>), Android <release> (build <Build.DISPLAY>)", or "<maker> <model>" when the phone has no name).
# (maker, Build.MODEL, a Build.DISPLAY pattern; {a} = the Android release). Several builds carry other version
# numbers (the maker's own system version), which are not the Android version: v6 answered with one.
PHONES = [("Google", "Pixel 8", "AP2A.240805.005"), ("Google", "Pixel 9 Pro", "BP1A.250305.019"),
          ("Google", "Pixel 7a", "AP4A.250105.002"), ("samsung", "SM-S928B", "AP3A.240905.015.S928BXXU4BXK3"),
          ("samsung", "SM-A556E", "UP1A.231005.007.A556EXXU2AXH1"), ("samsung", "SM-G991B", "TP1A.220624.014.G991BXXSBEXA1"),
          ("OnePlus", "CPH2415", "CPH2415_{a}.0.0.{n}(EX01)"), ("OnePlus", "CPH2449", "CPH2449_{a}.0.1.{n}(EX01)"),
          ("Xiaomi", "23127PN0CG", "OS{m}.0.{n}.0.VNCMIXM"), ("Xiaomi", "2311DRK48G", "OS{m}.0.{n}.0.UNLEUXM"),
          ("motorola", "moto g84 5G", "U1TCS34.40-74-{n}"), ("Nothing", "A065", "Pong-U2.6-{n}"),
          ("OPPO", "CPH2609", "CPH2609_{a}.0.0.{n}(EX01)"), ("realme", "RMX3851", "RMX3851_{a}.0.0.{n}(EX01)")]


def device_info(split, status):
    """The phone's name, model and Android version, chosen from a hash of its status (no draws from the item's
    random stream, so the items of every other family stay as they were)."""
    import hashlib
    h = int(hashlib.sha256(repr(sorted(status.items())).encode()).hexdigest()[:12], 16)
    maker, model, disp = PHONES[h % len(PHONES)]
    a = (12, 13, 14, 15, 15, 16, 16)[(h >> 8) % 7]
    names = C15.pool("DEVICE_NAME", split)
    name = names[(h >> 12) % len(names)] if (h >> 20) % 3 else ""
    build = disp.format(a=a + (1 if (h >> 24) % 4 == 0 else 0), m=1 + (h >> 26) % 2, n=100 + (h >> 28) % 800)
    return {"name": name, "maker": maker, "model": model, "android": str(a), "build": build}


def stamp(r, i):
    """A list row's time label: recent rows show a time, older ones a day or a date."""
    if i < 3:
        return "%d:%02d" % (r.randrange(7, 23), r.randrange(60))
    if i < 5:
        return "Yesterday"
    if i < 9:
        return DAYS[r.randrange(7)]
    return "%d %s" % (r.randrange(1, 29), r.choice(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Sep", "Oct", "Nov"]))


def filler_msgs(ctx, n):
    r = ctx.rng
    fin, fout = ctx.pool(pools.FILLER_IN, "fin"), ctx.pool(pools.FILLER_OUT, "fout")
    out = []
    for _ in range(n):
        o = r.random() < 0.4
        out.append({"out": o, "text": r.choice(fout if o else fin),
                    "time": "%d:%02d" % (r.randrange(7, 23), r.randrange(60))})
    return out


def fill_threads(ctx, app, people, empty=()):
    """One conversation per person, most recent first; people in `empty` have none yet."""
    r = ctx.rng
    today = sorted(((r.randrange(7, 23), r.randrange(60)) for _ in range(3)), reverse=True)
    for i, p in enumerate(people):
        msgs = [] if p["name"] in empty else filler_msgs(ctx, r.randrange(1, 6))
        if msgs:
            msgs[-1]["time"] = "%d:%02d" % today[i] if i < 3 else stamp(r, i)
            if r.random() < 0.7:
                msgs[-1]["out"] = False
                msgs[-1]["text"] = r.choice(ctx.pool(pools.FILLER_IN, "fin"))
        app.data["threads"].append({"id": p["id"], "name": p["name"], "msgs": msgs})


def install(ctx, dev):
    """Installs the apps (the eval-only ones only outside the train split), in a seeded launcher order."""
    from ..apps import REGISTRY
    names = NORMAL_APPS + (EVAL_APPS if ctx.part == "eval" else [])
    names = [n for n in names if n in REGISTRY]
    ctx.rng.shuffle(names)
    for n in names:
        dev.apps[n] = REGISTRY[n](dev)
    return dev


def fill_contacts(ctx, app, people):
    for p in people:
        app.data["contacts"].append({"id": p["id"], "first": p["first"], "last": p["last"], "mobile": p["mobile"],
                                     "work": p["work"], "home": p["home"], "email": p["email"],
                                     "fav": ctx.rng.random() < 0.15})


def fill_notes(ctx, app, n):
    """n notes (or to-dos, for Tasks), newest first. Returns them."""
    r = ctx.rng
    if app.name == "Tasks":
        for i, t in enumerate(r.sample(pools.TODOS, n)):   # the whole app is held out, so is all of its content
            app.data["notes"].append({"id": i + 1, "title": t, "body": "", "flag": r.random() < 0.2})
    else:
        for i, (t, b) in enumerate(ctx.some(pools.NOTES, "note", n)):
            app.data["notes"].append({"id": i + 1, "title": t, "body": b, "flag": r.random() < 0.12})
    return app.data["notes"]


DESCS = pools.DESCS   # one-line product descriptions (generated, see pools.py)


def fill_shop(ctx, app):
    r = ctx.rng
    mine = set(x[0] for x in pools.pick(pools.SHOP_FLAT, ctx.split))
    cats = [(c, [it for it in items if it[0] in mine]) for c, items in pools.SHOP.items()]
    if ctx.part == "eval":
        cats += list(pools.SHOP_EVAL.items())
    pid = 1
    for cat, items in cats:
        for name, brands, sizes in items:
            base = r.randrange(120, 900)
            for bi, brand in enumerate(brands):
                for si, size in enumerate(sizes):
                    cents = int(base * (1.0 + 0.9 * si) * r.uniform(0.8, 1.35))
                    app.products.append({"pid": pid, "name": name, "brand": brand, "size": size, "cat": cat,
                                         "price": cents - cents % 10 + 9, "desc": DESCS[r.randrange(len(DESCS))]})
                    pid += 1
    ids = [p["pid"] for p in app.products]
    r.shuffle(ids)
    app.featured = ids[:r.randrange(5, 9)]


def background(ctx, dev, skip):
    """Gives every app the task did not fill some everyday content, so no app is empty."""
    r = ctx.rng
    for name, app in dev.apps.items():
        if name == skip:
            continue
        if name in ("Messages", "Chat") and not app.data["threads"]:
            while len(ctx.people) < 5:
                ctx.person()
            fill_threads(ctx, app, r.sample(ctx.people, min(len(ctx.people), r.randrange(3, 7))))
        elif name == "Contacts" and not app.data["contacts"]:
            while len(ctx.people) < 5:
                ctx.person()
            fill_contacts(ctx, app, ctx.people)
        elif name in ("Notes", "Tasks") and not app.data["notes"]:
            fill_notes(ctx, app, r.randrange(3, 7))
        elif name == "Shop" and not app.products:
            fill_shop(ctx, app)
    st = dev.apps.get("Settings")
    if st is not None and not st.labels:
        st.layout(r, ctx.part == "eval")
