#!/usr/bin/env python3
"""Checks of a GGUF served by llama.cpp's llama-server (see train/README.md, "A GGUF for the phone").

  python3 tools/gguf_check.py render --base_url http://127.0.0.1:8090 --template CKPT/chat_template.jinja
  python3 tools/gguf_check.py first  --base_url http://127.0.0.1:8090 --model gemma-4-e2b --items 0 1 2

render: the server's own rendering of a request (POST /apply-template) against the checkpoint's chat template
rendered with Jinja2 the way transformers does it, for the first request of an item and for the request after
`--steps` expert steps (assistant turns with tool calls, tool results). The server's text has no <bos>: it
adds that token itself. With --tokenizer CKPT/tokenizer.json the server's tokens of that text (POST /tokenize)
are also compared with the checkpoint tokenizer's. Needs the jinja2 package (and tokenizers). Exit code 1 when
a rendering or its tokens differ.
first: sends the first request of each item exactly as eval.py does and prints the server's raw answer.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_sim import agents  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402


def episode(split, seed, index, steps):
    ep = Episode(split, seed, index)
    oracle = agents.make_agent("oracle")
    for _ in range(steps):
        if ep.done:
            break
        step = oracle.act(ep)
        if step[0] == "text":
            break
        ep.call(step[1], step[2])
    return ep


def reference(template, messages, tools, bos="<bos>"):
    """The template as transformers renders it (apply_chat_template, add_generation_prompt=True), with each
    tool call's arguments as a mapping, as vLLM hands them to the template."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    msgs = json.loads(json.dumps(messages))
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return env.from_string(template).render(messages=msgs, tools=tools, add_generation_prompt=True, bos_token=bos)


def first_difference(a, b, around=120):
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    return "at character %d\n  reference: %r\n  server:    %r" % (i, a[max(0, i - around):i + around],
                                                                b[max(0, i - around):i + around])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("render", "first"))
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"), help="the llama-server, without /v1")
    ap.add_argument("--model", default=os.environ.get("MODEL", ""))
    ap.add_argument("--template", help="render: the checkpoint's chat_template.jinja")
    ap.add_argument("--tokenizer", help="render: the checkpoint's tokenizer.json, to compare the tokens too")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=500000)
    ap.add_argument("--items", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=5, help="render: expert steps before the second request")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--show", action="store_true", help="render: print the server's rendering of the last request")
    a = ap.parse_args(argv)
    if not a.base_url:
        sys.exit("give --base_url or set VLLM_SERVER_URL")
    root = agents.api_root(a.base_url)
    bad = 0
    if a.what == "render":
        with open(a.template, encoding="utf-8") as f:
            template = f.read()
        tok = None
        if a.tokenizer:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(a.tokenizer)
        for i in a.items:
            for steps in (0, a.steps):
                ep = episode(a.split, a.seed, i, steps)
                ref = reference(template, ep.messages, ep.tools())
                got = agents.http_transport(root[:-3] + "/apply-template", {}, {"messages": ep.messages, "tools": ep.tools()},
                                            timeout=a.timeout)["prompt"]
                same = ref == "<bos>" + got
                line = "item %d, %d messages, %d characters: %s" % (i, len(ep.messages), len(got),
                                                                   "identical" if same else "DIFFERENT")
                if tok is not None:
                    want = tok.encode(ref, add_special_tokens=False).ids
                    have = agents.http_transport(root[:-3] + "/tokenize", {}, {"content": got, "add_special": True,
                                                                               "parse_special": True}, timeout=a.timeout)["tokens"]
                    k = next((j for j in range(min(len(want), len(have))) if want[j] != have[j]), None)
                    same_tokens = want == have
                    line += "; %d tokens: %s" % (len(have), "identical" if same_tokens else "DIFFERENT at token %s (%s / %s)" % (
                        k, want[k - 2:k + 6] if k is not None else len(want), have[k - 2:k + 6] if k is not None else len(have)))
                    same = same and same_tokens
                bad += 0 if same else 1
                print(line)
                if ref != "<bos>" + got:
                    print(first_difference(ref, "<bos>" + got))
        if a.show:
            print(got)
        return 1 if bad else 0
    agent = agents.make_agent("openai", a.model, root, max_tokens=a.max_tokens, timeout=a.timeout)
    for i in a.items:
        ep = Episode(a.split, a.seed, i)
        resp = agents.http_transport(agent.url, {}, agent.payload(ep), timeout=a.timeout)
        print("item %d goal: %s" % (i, ep.task.goal))
        print(json.dumps({k: resp.get(k) for k in ("choices", "usage", "timings")}, ensure_ascii=False))
        step = agent.act(ep)   # the same request again, read as eval.py reads it
        print("as eval.py reads it: %s" % json.dumps(step, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
