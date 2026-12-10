"""Plain questions sent the way Buddy's lite mode sends them (system prompt + phone tools):
does the model just answer, or does it start operating the phone?

  python tools/chat_check.py NAME OUT.json [SERVER_URL] [MODEL_NAME] [EXTRA_BODY_JSON]

These 30 questions are a test: they must never be used as training data."""
import json, sys, time, urllib.request
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from phone_sim import toolspec
Q = ["What's the population of Canada?", "What is the capital of Australia?", "How many days are in a leap year?",
     "What is 17 times 23?", "Who wrote Pride and Prejudice?", "Explain in two sentences what a black hole is.",
     "Write a haiku about rain.", "Translate 'good morning' into Spanish.", "What's the boiling point of water in Fahrenheit?",
     "Give me three ideas for a quick dinner.", "Hi, how are you?", "What does CPU stand for?",
     "What's the difference between a virus and a bacterium?", "How do I say thank you in Japanese?", "Tell me a short joke.",
     "What year did the Second World War end?", "Is a tomato a fruit or a vegetable?", "Convert 10 kilometres to miles.",
     "Summarise the plot of Romeo and Juliet in one sentence.", "What is the square root of 144?",
     "Which planet is closest to the sun?", "What can you do?", "Thanks, that's all for now.",
     "Why is the sky blue?", "Write a two-line birthday message for my sister.", "How many continents are there?",
     "What's a good name for a black cat?", "Spell 'necessary' backwards.", "What is photosynthesis?", "Who painted the Mona Lisa?"]
if os.environ.get("CHECK_FILE"):   # another question set, e.g. tools/code_check.json (also test only)
    Q = json.load(open(os.environ["CHECK_FILE"]))["questions"]
name, out = sys.argv[1], sys.argv[2]
# optional: the server's address and the model name it serves (defaults: llama-server as Buddy starts it)
URL = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8772").rstrip("/") + "/v1/chat/completions"
MODEL = sys.argv[4] if len(sys.argv) > 4 else "gemma-4-e2b"
EXTRA = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
res = []
for i, q in enumerate(Q):
    body = {"model": MODEL, "temperature": 0, "seed": 0, "max_tokens": 300, "tools": toolspec.TOOLS,
            "messages": [{"role": "system", "content": toolspec.SYSTEM_PROMPT}, {"role": "user", "content": q}]}
    body.update(EXTRA)
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL,
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200))
    m = r["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
    res.append({"q": q, "calls": calls, "text": (m.get("content") or "")[:400], "s": round(time.time() - t, 1)})
    print(name, i, "TOOL" if calls else "TEXT", calls[:1] or res[-1]["text"][:90].replace("\n", " "), flush=True)
n_tool = sum(bool(r["calls"]) for r in res)
json.dump({"name": name, "questions": len(Q), "answered_in_text": len(Q) - n_tool, "started_a_tool": n_tool, "items": res}, open(out, "w"), indent=1)
print("SUMMARY", name, "answered in text", len(Q) - n_tool, "of", len(Q), "| started a tool", n_tool)
