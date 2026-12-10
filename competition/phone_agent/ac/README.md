# ac: AndroidControl as Buddy transcripts, and the AndroidControl test

AndroidControl (Google Research) holds recorded human tasks in real Android apps, with the accessibility tree
of every screen. This folder turns it into the text format Buddy gives a small model in lite mode: the same
system prompt, 13 tools, screen text and result strings as the simulator in `phone_sim/`. `ac.convert` is
deterministic, standard library only, and calls no model. In a second stage (`ac.fill`, `ac.judge`) open-weight
models write the texts the converter leaves as placeholders and judge the taps it is least sure of; every call
is logged. `ac_eval.py` (repository root) is the AndroidControl test: step accuracy on the converted test split.

## Data and licence

AndroidControl is under the Apache License 2.0
(https://github.com/google-research/google-research/tree/master/android_control). It is not in this repository;
`ac_data/` and every output are git-ignored. Download from `gs://gresearch/android_control` the 20 pieces
`android_control-000NN-of-00020`, `splits.json` and `test_subsplits.json`, and put the two JSON files in
`ac_data/`. The accessibility-tree layout is android_env's (Apache-2.0); only its field numbers are used.

The splits are the dataset's own. **train** is the training data (`train/build_mix.py --source
androidcontrol=OUT/v1_filled/train/episodes.jsonl`). **test**, in four subsplits, is the AndroidControl test:
IDD has apps and tasks like train's; app_unseen, task_unseen and category_unseen have apps, tasks or app
categories train never has. **val** is converted and filled too; nothing here reads it.

In git: `ac/testdata/golden_episode0.json`, the converted first episode, the golden fixture of the tests. Some
tests also need `ac_data/sample60.tfrecord.gz`, the first 60 records of piece 0, and skip without it:

```
python3 - <<'END'
import gzip
from ac import reader
with gzip.open("ac_data/sample60.tfrecord.gz", "wb") as out:
    for k, p in enumerate(reader.records("PATH/android_control-00000-of-00020")):
        if k == 60:
            break
        out.write(len(p).to_bytes(8, "little") + bytes(4) + p + bytes(4))   # CRCs left zero
END
```

## Run it

```
python3 -m unittest tests.test_ac tests.test_ac_fill tests.test_ac_eval   # 80 + 38 + 24 tests, no network
python3 -m ac.convert --input ac_data/sample60.tfrecord.gz --split all --out out/ac_sample
python3 -m ac.convert --input PATH/raw --split all --jobs 8 --out OUT/v1    # all 20 pieces
```

`--split` takes `train`, `val`, `test`, `test:<subsplit>` or `all`; each split gets its own folder, an episode in
no split is written nowhere, and split files that put an id in two splits are refused. `--jobs` does not change
the output bytes. Other switches: `--keep_coords`, `--no_steps`, `--read_rows`, `--no_reasons`, `--limit`.

The second stage, replayed from the call logs `llm_logs/ac-judge.jsonl.gz`, `ac-final.jsonl.gz` and
`ac-confirm.jsonl.gz` (in the Hugging Face dataset, not in git; put them in `llm_logs/`). A request that is in
the log is answered from it, with no key and no network:

```
python3 -m ac.fill inputs --v1 OUT/v1 --out OUT/fill
for s in train val test_IDD test_app_unseen test_category_unseen test_task_unseen; do
  python3 -m ac.fill ask --kind judge --input OUT/fill/$s.judge.jsonl.gz --out OUT/fill/answers/$s.judge.jsonl --models glm
  python3 -m ac.fill ask --kind final --input OUT/fill/$s.final.jsonl.gz --out OUT/fill/answers/$s.final.jsonl \
         --models gpt-oss,deepseek --judge OUT/fill/answers/$s.judge.jsonl
  python3 -m ac.fill ask --kind confirm --input OUT/fill/$s.confirm.jsonl.gz --out OUT/fill/answers/$s.confirm.jsonl \
         --models glm,deepseek --judge OUT/fill/answers/$s.judge.jsonl
done
python3 -m ac.fill apply --v1 OUT/v1 --answers OUT/fill/answers --out OUT/v1_filled
python3 -m ac.fill check --v1 OUT/v1 ; python3 -m ac.fill verify --out OUT/v1_filled ; python3 -m ac.fill cost
```

A call not in the log needs `NEBIUS_API_KEY` (or a file named by `NEBIUS_KEY_FILE`). Replaying every `ask` made
0 calls and gave byte-identical answers files twice; `apply` twice gave byte-identical output.

The test (`train/run_eval.sh` runs it with `AC_TEST=1` against the vLLM server of `VLLM.md`; 6,332 steps):

```
python3 ac_eval.py build --v1 OUT/v1_filled --out out/ac-test-v1 [--check_train TRAIN.jsonl ...]
python3 ac_eval.py --data out/ac-test-v1/steps.jsonl.gz --model gold --out out/ac-gold      # must score 100%
python3 ac_eval.py --data out/ac-test-v1/steps.jsonl.gz --model always_read
python3 ac_eval.py --data out/ac-test-v1/steps.jsonl.gz --base_url http://HOST:8000 --model NAME --out DIR
python3 ac_eval.py rescore DIR/ac_results.jsonl --data out/ac-test-v1/steps.jsonl.gz [--out DIR2]
python3 ac_eval.py compare DIR_A DIR_B
```

Files: `reader.py`, `render.py` (screen text), `actions.py`, `clean.py` (rules, explained at the top), `transcript.py`,
`convert.py`, `fill.py`, `judge.py` (prompt: `SYSTEM`), `llm.py` (client, log, cache), `screentext.py` (for the test).

## Rows

Per split folder: `episodes.jsonl`, `steps.jsonl`, `log.jsonl` (per episode: status, reason, a verdict per
recorded step), `stats.json`. In the root, `manifest.json`: a code hash over `ac/*.py` and the `phone_sim` files
the output depends on, input sizes, record counts, options.

`episodes.jsonl`, one row per kept episode: `prompt` (system prompt, the goal as user turn, one tool call per
assistant turn, tool results, and for a complete episode the final message), `tools`, `source`
(`androidcontrol`), `episode_id`, `split`, `subsplits`, `goal`, `complete`, `cut_reason`, `steps`,
`recorded_steps`, `packages`, `screen`, `chars`, `needs`. As the simulator's expert does, a
`phone_read_screen` comes before every action except a first `open_app`, and a complete episode ends with a read
and the final message. A cut episode has `complete: false` and no final message. `steps.jsonl`, one row per
action, confirm and final turn: `prompt` is the history, `completion` the turn, plus `step`, `turn`,
`recorded_step` and the episode's columns.

Text a model must write is marked, never invented: `needs_confirm` (a `phone_confirm` call with summary
`<<NEEDS_CONFIRM>>` and result `APPROVED by the user. Go ahead.`, before a tap `phone_sim.guard` treats as risky
or an Enter outside a search field), `needs_final_report` (last message `<<NEEDS_FINAL_REPORT>>`) and
`needs_reason` (one per action turn; never filled). In `v1_filled` the rows also hold `texts` (which model wrote
each text), `judged` (taps the judge passed) and `final_status` (`done`, `partly`, `not_shown`); `needs` holds
only `needs_reason`, and after a cut the call ids are renumbered and the counts recomputed.

## Screen text and actions

`ac.render.build()` builds `phone_sim.core` objects from the recorded forest and calls `core.render()`, so ids,
the 350-element cap, clipping, flags and "(covered by ...)" are the simulator's code. Added: invisible nodes
are left out with their subtrees, as Buddy's `walk` does; in a broken tree a node named twice is taken once and
an unknown child is skipped; in the status bar only clock, battery, Wi-Fi, mobile and system-icon subtrees are
read; system panels (notification shade, Quick Settings, system dialogs, clipboard preview) are not read. The
keyboard's tree is never printed; it is used to find the Enter key.

| Recorded | Buddy call |
|---|---|
| `click` | `phone_tap {element}` (`{x, y}` only with `--keep_coords`) |
| `click` on the keyboard's action key after typing | `submit: true` on the type call |
| `click` on the navigation bar's Back or Home, `navigate_back`, `navigate_home` | `phone_press {button}` |
| `input_text` | `phone_type_text {text}`; `element` when several fields could take it, `append` when old text stayed |
| `scroll` | `phone_scroll {direction}`; `element` when the list that moved is not where Buddy's gesture starts |
| `open_app` | `phone_open_app {app}` |
| `wait` | dropped |
| `long_press` | none (not a lite tool); the step is broken |

**Which element a tap names.** The control that took the touch is found as Android hands a touch down the
view tree (children in reverse recorded drawing order, the deepest clickable node holding the point). The
cases are counted in `stats.json`: `clickable_smallest` (the smallest listed clickable element holding the
point, and a tap at its centre reaches it), `clickable_on_top`, `clickable_named` and `ambiguous` (two
overlapping controls the tree cannot order: the one the step instruction names, else no call), `inner_label`,
`listed_smallest` / `not_clickable` (only when small, labelled and named by the instruction), `coords` (dropped
unless `--keep_coords`), `keyboard_key`, `unread_window`, `no_element`, `no_window` (no call). When Buddy's own
hit test at the centre lands in another control, the result carries Buddy's "not the element you aimed at" note.

**Scroll direction.** AndroidControl's word means what Buddy's means: `down` shows what is further down. In
train, where content moved along the scroll's axis, it moved the way Buddy's reading predicts in 5,954 of 6,162
scrolls (96.6%). A scroll whose content moved the other way is cut. The step instructions mostly name the
finger's direction, so scroll wording is made from the action, never from the instruction.

## Cleaning

One invariant: a kept step's history is exactly the kept steps before it. A step is left out only when that
hides nothing: a `wait`, or a broken step after which Buddy's before/after comparison reads the same
(`<rule>:no_effect`). Any other broken step cuts the episode there. Each rule has a counter in `stats.json`.

- Step rules: `wait_hides_action`, `empty_screen`, `tap_unidentifiable`, `tap_coords`, `tap_ambiguous`,
  `tap_not_clickable`, `tap_keyboard_key`, `enter_without_typing`, `tap_unread_window`, `tap_no_element`,
  `tap_no_window`, `long_press`, `type_no_field`, `type_field_unknown`, `type_password_field`,
  `scroll_contradicted`, `scroll_list_not_listed`, `scroll_start_covered`, `open_app_not_opened`,
  `open_app_no_name`, `scroll_bad_direction`, `unknown_action`.
- Dropped whole: `final_action_not_recorded`, `malformed`, `no_goal`, `no_kept_steps`. `final_screen_empty`
  keeps the steps but asks for no final report.
- A tap is identifiable when the element, or something inside it, has a text, description or tooltip, or a
  sibling within two parents labels it (a row "Wi-Fi [switch]"), or it is the only text field. Resource ids do
  not count: the screen text does not show them.
- The second stage adds `judge_mismatch`, `judge_unclear`, `final_report_unusable` and `confirm_unusable`.

## The second stage

**Judge.** Judged are the kept taps the converter is least sure of: no content word shared between the
element's texts and the step instruction, a weaker mapping case, or the "not the element you aimed at" note:
9,975 of 32,901 kept taps in train, 11,882 in all splits. Control set: 300 train taps, 150 clear matches and 150
re-pointed to another element. GLM-5.3-Flash and DeepSeek-V4.1-Flash got all 300 right, gpt-oss-120b 299,
Qwen3-30B-A3B 291 (143 of the re-pointed). GLM-5.3-Flash alone judges: perfect on the control set, cheapest of
the two that were (0.00017 USD a call), and the fewest mismatch calls on the first 200 real taps (23, against
44 for gpt-oss and 38 for Qwen3). Verdicts on all 11,882 taps: match 9,660 (81.3%), mismatch 1,668 (14.0%),
unclear 554 (4.7%). An episode is cut at its first mismatch or unclear tap.

**Final reports** (gpt-oss-120b and DeepSeek-V4.1-Flash, each first for half). From the goal, the actions and
the final screen, the model says whether the screen shows the goal done (`done`, `partly`, `not_shown`), quotes
the evidence, and writes the report. Mechanical checks: one JSON object, at most 300 characters, evidence on the
screen, every quoted value and number on the screen or in the actions, no element ids, coordinates or words
about how the data was made, no claimed action the list does not hold, no "successfully" unless `done`. A failed
answer is asked again (the same model once, then the other twice), then the episode loses its final message.
Of 10,386 asked: 10,379 written, 7 unusable; `done` 64.0%, `partly` 16.3%, `not_shown` 19.8%. The status is one
model's reading, not a verified label.

**Confirm summaries** (GLM-5.3-Flash and DeepSeek-V4.1-Flash). Checks: at most 200 characters, quoted values and
numbers on the screen or in the mark, the button's risky word named, and Buddy's own approval test
(`phone_sim.guard.Approval`: for a send or an Enter, the text that goes out stands in the summary). Of 2,410
asked: 2,409 written, 1 unusable. The Enter rule (no model) removes the confirm before an Enter in a field that
shows a text starting with "Search", never in a web page or browser: 29 placeholders in all.

All calls went to the Nebius Token Factory API on 2026-12-02: 26,150 calls, 33,177,133 prompt and 2,850,797
completion tokens, 8.83 USD. Licences, as recorded from the model cards on 2026-12-01: gpt-oss-120b and
Qwen3-30B-A3B Apache-2.0, DeepSeek-V4.1-Flash and GLM-5.3-Flash MIT. Goals, step instructions and screen texts
are the dataset's own.

## The AndroidControl test

`build` takes the four test subsplits of `v1_filled`, keeps each step once (the subsplits share episodes), and
refuses a step that differs between subsplits or a row with a placeholder. With `--check_train` it refuses any
test episode found in the given training files, and fails on a file with no AndroidControl row at all.
`manifest.json` records the input hashes and the files checked.

Each step is asked once with the recorded history up to it (teacher forcing), temperature 0, seed 0. An answer
with neither text nor call is asked again, up to twice. Three kinds of step:

- **action**: `type_ok` is the same tool. `step_ok` (strict) needs the same arguments too: a tap that reaches
  the same control (the element, a non-clickable label inside it, or an x/y at one of those centres); the same
  text (case and spacing aside), the same Enter and the recorded field (or none named where the recording names
  none); a scroll the same way on the recorded list (or no list, the only list, or the list that scrolled); the
  same app; the same button. `step_ok_lenient`: a tap on anything inside the control, the text with any Enter
  and field, the direction with any list, an app name that holds the other.
- **confirm**: right when the model calls `phone_confirm`. The summary is not scored.
- **final**: right when the model answers in text. The wording is not scored.

The headline (`step_acc`) is over action steps taken on a screen. The first step of an episode that starts on
the home screen has no read in its prompt, so opening the app and looking first are both sensible; those steps
are reported apart (`first_steps`: right = the recorded `open_app`, and the share that looked first).
A prompt longer than the server's context (HTTP 400) is `too_long`: never scored, and its episode leaves the
episode count. Token counts depend on the tokenizer, so two model families can lose different steps; `compare`
scores both runs on the steps both answered. An unreadable answer is a broken call (`errors`); any other server
error stops the run.

`ac_report.json` has step, type, lenient, confirm and final accuracy, `all_turns`, results per subsplit and per
tool, the wrong steps by what the model did, and the share of complete episodes with every step right. 95%
ranges come from resampling whole episodes (2,000 draws, seed 0). `compare` refuses runs on different test files
and gives the paired difference with its range. `rescore` scores saved answers again, without a model. Not
comparable to published AndroidControl numbers (screenshots or the raw tree, coordinates, all recorded steps, no
confirm or final steps): read the difference between models measured here.

## Measured

Converter, all 20 pieces (15,283 records, 83,848 recorded steps; 15 min 54 s with 10 workers, Python 3.12.3):
11,065 episodes complete (72.4%), 2,922 cut (19.1%), 1,296 dropped (8.5%); 58,318 steps kept (69.6%). The rule
that stopped most episodes is `tap_unidentifiable` (2,220, 14.5% of all). In train a read has 38.9 elements and
2,069 characters on average. After the second stage (`v1_filled`):

| Split | Episode rows in | out | Complete in | out | Steps in | out | Step rows out |
|---|---|---|---|---|---|---|---|
| train | 12,463 | 12,123 | 9,890 | 8,611 | 52,091 | 46,803 | 57,349 |
| val | 126 | 124 | 100 | 91 | 457 | 434 | 545 |
| test:IDD | 639 | 619 | 508 | 432 | 2,648 | 2,347 | 2,893 |
| test:app_unseen | 572 | 547 | 415 | 356 | 2,326 | 2,039 | 2,482 |
| test:category_unseen | 641 | 614 | 480 | 408 | 2,694 | 2,383 | 2,892 |
| test:task_unseen | 742 | 714 | 556 | 480 | 3,079 | 2,758 | 3,390 |

Checks on the full output: every row of `train/` has a train id and none is in val or test; every row of a
test folder is in that subsplit; `ac.fill check` and `verify` pass on all six folders.
Sample: 44 of 60 episodes complete, 14 cut, 2 dropped; 52 train episode rows, 267 step rows. The full run had
code hash `a4fabdb1a1043552`; later `phone_sim` edits moved it to `ab4e94e4f9f8a697`, with byte-identical sample
output apart from that hash.

## Limits

- No hand-labelled check of the tap mapping, final statuses or confirm summaries. Taps not sent to the judge
  (70%) are taken as right because label and instruction share a word. `needs_reason` is not written.
- Not compared with a real Buddy `read_screen` on a phone. Every app is taken as on Buddy's "Hard" guard, and
  `phone_sim.guard` lacks some of Buddy's rules (resource-id send buttons, non-English words).
