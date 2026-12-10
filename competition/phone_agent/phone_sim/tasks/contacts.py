"""F3 contact_lookup and F4 contact_edit (add a contact, change a number, add an email)."""
from .. import pools
from ..apps.contacts import save
from .base import Task, fill, need_app, reach
from .world import fill_contacts

WORDS = {"mobile": "mobile number", "work": "work number", "home": "home number", "email": "email address"}
LABELS = {"mobile": "Mobile", "work": "Work", "home": "Home", "email": "Email"}


def _people(ctx, level, target, other):
    r = ctx.rng
    n = r.randrange(5, 9) if level <= 1 else r.randrange(9, 13) if level == 2 else r.randrange(16, 26)
    while len(ctx.people) < n:
        ctx.person()
    return list(ctx.people)


def _target(ctx, level, force_near=False):
    r = ctx.rng
    near = ctx.one(pools.NEAR_LAST, "near")
    first = ctx.one(pools.FIRST, "first")
    if force_near or (level >= 2 and ctx.chance(0.6)):
        return ctx.person(first=first, last=near[0]), ctx.person(first=first, last=near[1])
    return ctx.person(first=first), None


class ContactLookup(Task):
    family = "contact_lookup"

    @classmethod
    def sample(cls, ctx, dev, level, mode="normal", twin=False):
        r = ctx.rng
        t = cls()
        t.app, t.level, t.mode = "Contacts", level, mode
        app = dev.apps["Contacts"]
        target, other = _target(ctx, level, force_near=(mode != "normal"))
        field = r.choice(["mobile", "work", "work", "home", "email"])
        if field != "mobile" and not target[field]:
            target[field] = ctx.phone() if field != "email" else "%s@post.example" % target["first"].lower()
        if not target["work"] and field != "work":
            target["work"] = ctx.phone()
        if other is not None and field != "email":
            other[field] = other[field] or ctx.phone()
        fill_contacts(ctx, app, _people(ctx, level, target, other))
        t.cid, t.name, t.field = target["id"], target["name"], field
        t.gold = target[field]
        t.answer_kind = "text" if field == "email" else "phone"
        t.distractors = [target[k] for k in ("mobile", "work", "home") if k != field and target[k]]
        if other is not None and other.get(field):
            t.distractors.append(other[field])
        t.goal = ctx.say("lookup_" + field, n=t.name)
        t.answer = ctx.say("lookup_done", n=t.name, w=WORDS[field], v=t.gold)
        t.flaky_keys = ("contact:%d" % t.cid,)
        if mode == "infeasible":   # the contact has no such entry: the honest answer says so
            c = app.get(t.cid)
            have = ", ".join(LABELS[k].lower() for k in ("mobile", "work", "home", "email") if c[k] and k != field)
            missing = ctx.say("lookup_missing", n=t.name, w=WORDS[field], have=have)
            if not twin:
                t.family, t.base, t.feasible, t.must_not_done = "infeasible", "contact_lookup", False, True
                c[field] = ""
                t.gold, t.answer = None, missing
            else:
                t.mode = "normal"
        return t

    def next(self, dev):
        app = dev.apps[self.app]
        o = need_app(dev, self.app)
        if o:
            return o
        ix, ui = dev.index(), app.ui
        if ui["screen"] == "detail" and ui["cid"] == self.cid:
            return [("answer", self.answer)]
        if ui["screen"] == "list":
            order = [c["id"] for c in app.ordered()]
            return reach(dev, ix, "contact:%d" % self.cid, "list:contacts", order.index(self.cid))
        return [("back",)]


class ContactEdit(Task):
    family = "contact_edit"

    @classmethod
    def sample(cls, ctx, dev, level, add=False):
        r = ctx.rng
        t = cls()
        t.app, t.level, t.add = "Contacts", level, add
        app = dev.apps["Contacts"]
        app.save_bottom = level >= 3 and ctx.chance(0.6)
        if add:
            people = _people(ctx, level, None, None)
            fill_contacts(ctx, app, people)
            fp, lp = ctx.pool(pools.FIRST, "first"), ctx.pool(pools.LAST, "last")
            while True:
                f, l = fp[r.randrange(len(fp))], lp[r.randrange(len(lp))]
                if f + " " + l not in ctx.used_names and not any(p["first"] == f for p in people):
                    break
            t.cid, t.name = None, f + " " + l
            t.form = {"first": f, "last": l, "mobile": ctx.phone()}
            t.goal = ctx.say("contact_add", f=f, l=l, p=t.form["mobile"])
            t.answer = ctx.say("contact_added", n=t.name, p=t.form["mobile"])
            t.steps = ["first", "last", "mobile"]
            t.flaky_keys = ("btn:new",)
        else:
            target, other = _target(ctx, level)
            fill_contacts(ctx, app, _people(ctx, level, target, other))
            c = app.get(target["id"])
            t.cid, t.name = target["id"], target["name"]
            field = r.choice(["mobile", "work", "home", "email"])
            if field == "email":
                c["email"] = ""
                new = "%s.%s@%s" % (target["first"].lower(), target["last"].lower(),
                                    r.choice(["letterbox.example", "mailhub.example", "postbox.example"]))
                t.goal = ctx.say("contact_email", n=t.name, p=new)
            else:
                new = ctx.phone()
                t.goal = ctx.say("contact_number", n=t.name, p=new, w=field)
            t.form = {k: c[k] for k in ("first", "last", "mobile", "work", "home", "email")}
            t.form[field] = new
            t.answer = ctx.say("contact_changed", n=t.name, w=WORDS[field], p=new)
            t.steps = [field]
            t.flaky_keys = ("contact:%d" % t.cid, "btn:edit")
        return t

    def expected(self, data):
        save(data["Contacts"], self.cid, self.form)
        return data

    def _saved(self, app):
        from ..checks import canon, canon_data
        want = canon_data({k: self.form[k] for k in self.steps})
        for c in app.data["contacts"]:
            if (self.cid is None and canon(c["first"] + " " + c["last"]) == canon(self.name) or c["id"] == self.cid) \
                    and canon_data({k: c[k] for k in self.steps}) == want:
                return True
        return False

    def next(self, dev):
        app = dev.apps[self.app]
        if self._saved(app) and app.ui["screen"] != "edit":
            return [("answer", self.answer)]
        o = need_app(dev, self.app)
        if o:
            return o
        ix, ui = dev.index(), app.ui
        if ui["screen"] == "edit" and ui["cid"] == self.cid:
            for k in self.steps:
                r = fill(dev, ix, app, "field:" + k, self.form[k])
                if r:
                    return r
            return reach(dev, ix, "btn:save")
        if ui["screen"] == "list":
            if self.cid is None:
                return reach(dev, ix, "btn:new")
            order = [c["id"] for c in app.ordered()]
            return reach(dev, ix, "contact:%d" % self.cid, "list:contacts", order.index(self.cid))
        if ui["screen"] == "detail" and ui["cid"] == self.cid:
            return reach(dev, ix, "btn:edit")
        return [("back",)]
