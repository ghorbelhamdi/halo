"""Privacy gate of the v8 build (DESIGN.md section 8). Prints counts only: never a term, a key or a match.

  python3 tools/v8_privacy.py FILE.jsonl [FILE ...] [--secrets ENV_FILE] [--terms TERMS.json] [--device]

Looks in every line of the files for:
  - keys: well-known key and token shapes (hf_, sk-, ghp_/gho_/github_pat_, AKIA, xox?-, JWTs, "Bearer <long>");
  - secrets: with --secrets, every value of 12+ characters of that env file (read here, never printed or stored);
  - device: with --device, the phone's own model, market and device names (getprop, on the phone only);
  - terms: with --terms, a local JSON list of private strings (the owner's names and accounts, the personal
    lines of a captured phone request); matched as whole words, case-insensitive. The file stays out of git.
  - contact shapes: e-mail addresses and phone-number-like strings, counted (pages of real web sites hold some).
Exit 1 when a key, a secret, a device name or a term is found.
"""
import argparse
import json
import re
import subprocess
import sys

KEY_SHAPES = {
    "hf_token": r"\bhf_[A-Za-z0-9]{30,}",
    "openai_like": r"\bsk-(?:proj-|or-v1-)?[A-Za-z0-9_\-]{30,}",
    "github": r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}",
    "aws": r"\bAKIA[0-9A-Z]{16}\b",
    "slack": r"\bxox[abprs]-[A-Za-z0-9-]{20,}",
    "jwt": r"\beyJ[A-Za-z0-9_\-]{20,}\.eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}",
    "bearer": r"Bearer [A-Za-z0-9_\-\.]{30,}",
    "env_name_with_value": r"(?:LINKUP|NEBIUS|HF|OPENAI|OPENROUTER|MISTRAL|META|BASETEN|FIRECRAWL|WHITECIRCLE)_"
                           r"(?:API_|TRAINING_)?(?:KEY|TOKEN)\s*[=:]\s*\S{12,}",
}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<![\w.])\+?\d[\d \-]{8,}\d(?![\w.])")


def device_terms():
    out = []
    for prop in ("ro.product.model", "ro.product.marketname", "ro.product.odm.marketname",
                 "ro.product.vendor.marketname", "ro.vendor.oplus.market.name", "ro.product.device",
                 "ro.product.name"):
        try:
            v = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            v = ""
        if len(v) >= 4:
            out.append(v)
    return sorted(set(out))


def env_secrets(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*(?:export\s+)?[A-Za-z0-9_]+\s*=\s*(.*)$", line.strip())
            if m:
                v = m.group(1).strip().strip('"').strip("'")
                if len(v) >= 12:
                    out.append(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--secrets", default=None)
    ap.add_argument("--terms", default=None)
    ap.add_argument("--device", action="store_true")
    a = ap.parse_args(argv)
    shapes = {k: re.compile(v) for k, v in KEY_SHAPES.items()}
    secrets = env_secrets(a.secrets) if a.secrets else []
    dev = device_terms() if a.device else []
    terms = []
    if a.terms:
        with open(a.terms, encoding="utf-8") as f:
            terms = [t for t in json.load(f) if len(t) >= 3]
    word = [re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(t), re.I) for t in terms]
    dev_low = [d.lower() for d in dev]
    rep = {"files": {}, "checked": {"key_shapes": len(shapes), "secrets": len(secrets), "device_terms": len(dev),
                                    "terms": len(terms)}}
    bad = 0
    for path in a.files:
        c = {"lines": 0, "keys": {}, "secret_lines": 0, "device_lines": 0, "term_lines": 0,
             "term_hits_by_index": {}, "email_lines": 0, "phone_like_lines": 0, "first_bad_lines": []}
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                c["lines"] += 1
                try:
                    text = line + "\n" + json.dumps(json.loads(line), ensure_ascii=False)
                except ValueError:
                    text = line
                hit = False
                for k, p in shapes.items():
                    if p.search(text):
                        c["keys"][k] = c["keys"].get(k, 0) + 1
                        hit = True
                if secrets and any(s in text for s in secrets):
                    c["secret_lines"] += 1
                    hit = True
                low = text.lower()
                if dev_low and any(d in low for d in dev_low):
                    c["device_lines"] += 1
                    hit = True
                th = [i for i, p in enumerate(word) if p.search(text)]
                if th:
                    c["term_lines"] += 1
                    for i in th:
                        c["term_hits_by_index"][i] = c["term_hits_by_index"].get(i, 0) + 1
                    hit = True
                c["email_lines"] += bool(EMAIL.search(text))
                c["phone_like_lines"] += bool(PHONE.search(text))
                if hit:
                    bad += 1
                    if len(c["first_bad_lines"]) < 10:
                        c["first_bad_lines"].append(n)
        rep["files"][path] = c
    rep["lines_with_a_private_hit"] = bad
    print(json.dumps(rep, indent=1, sort_keys=True))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
