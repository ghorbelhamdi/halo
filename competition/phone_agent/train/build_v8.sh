# phone-mix-v8 (stage 1) and phone-mix-v8-last (stage 2) from phone-mix-v7 and the v8 families (DESIGN: the v8
# design doc; families (a) endings F21/F22 + AC step rows, (b) F23/F24/F26 + B7 re-renders, (c) F25 Linkup events,
# (d) F9b/F10b, (e) F27 safety). Run from a work folder W that holds this repository as pa/, the families' outputs as
# parts/ (each family's own builder made them: tools/export_endings8.py + build_v8_ac_endings.py, build_v8b.py,
# gen_f25.py, build_general8.py, build_f27.py) and phone-mix-v7 as ../gen/phone-mix-v7. Relative paths only, so the
# manifests name no machine. CPU only.
#
# Local files the gates read (never in git): pa/plain/heldout_probes.json (the investigation's probe questions),
# pa/plain/heldout_private.hashes.json (tools/v8_private_needles.py: hashes of the replayed real turns),
# a private terms file outside the repository (the owner's names and accounts, the phone's model names; PRIVACY_TERMS),
# HALO_REALEVENT8_ITEMS (exported: every build_mix / merge_mix gate then also checks the held-out pages).
#
# v8 fix (2026-12-06, after the verification): the held-out gate normalises user turns (greetings and fillers off
# both ends, contractions; containment both ways for 5+ word questions), so the v7 scan below now also finds the
# greeting-prefixed probe questions; F10:1867 (probe text inside an answer) is dropped by hand; rows that type a
# year into a search with no date line and no year from the user are dropped (tools/v8_year_guess.py); three plain
# text fixes (tools/v8_nits.py, merge_mix --fix); stage-2 recovery rows train the recovery action
# (tools/v8_recovery_steps.py); stage-2 replays of dropped stage-1 rows are dropped.
#
# v8 fix 2 (2026-12-06, after the second verification): the gate also holds the plain test (plain_heldout.py: its
# requests and history turns after case, punctuation, contractions and leading greetings; containment both ways for
# 5+ words; the same answer or the same gold value to the same numeric request) and chat_check's 30 requests, so the
# v7 scan and the added-part scan below find those rows; 31 paraphrases of plain-test items and probes are dropped
# by hand (one word added or swapped: the owner's rule is that test items are never training data); general
# function-calling rows that put a guessed date in a call are dropped (v8_year_guess.py --general); F19's "&&".
#
# v8 fix 3 (2026-12-06, after the third verification): the gate reads numbers like the verifier (minus sign, decimal
# comma, spelled-out numbers) and has two more rules (plain_heldout): "key" (a test's short answer after the same
# question, reworded or translated: the plain test, chat_check and the probes, with plain/heldout_probe_keys.json)
# and "ref" (a test reference of 5+ words inside an assistant text), so the scans below find those rows; the
# verifier's 61 ids (its groups A-F, the owner's decision: all go) and 8 rows its scanner still shows after the fix
# are dropped by hand too, by where each row comes from (v7, a B7plain re-render, or an added part); the added parts'
# drop lists are made disjoint; the stage-2 parts go through the gate scan before the merge, and the AndroidControl
# step rows of an episode dropped from stage 1 go as well.
#
# v8 fix 5 (2026-12-06, after the fifth verification): the gate has five more rules (plain_heldout "close" closing
# exchanges, a bare thanks among them; "greet" greetings and more how-are-you shapes; "chat" the plain test's open
# requests by topic; "operand" a test's sum with the same numbers or asked from its answer; "variant" a probe or
# chat_check question one word off) and contamination.py checks user turns against the AndroidControl test's goals
# (HALO_AC_TEST_GOALS, required here); the verifier's ids and its owner-decision groups are dropped by hand too
# (train/v8_fix5_drop_ids.txt).
#
# v8 fix 4 (2026-12-06, after the fourth verification): the gate has five more rules (plain_heldout: "keyans" the
# answer to a question is a test's key, "inverse" the question asked from its answer, "event" a held-out event's
# answer after a web search, "topic" the same open request, "small" small talk and closings reworded) and reads the
# plain test's companion prompts (plain/test_prompts.json with test_refs.json), key translations (KEY_VARIANTS) and the
# realevent8 items' keys, so the scans below drop those rows; the verifier's 217 ids are dropped by hand too.
#
# v8 final (2026-12-06, the owner's decision after the sixth verification): three probe questions are retired from the
# test instead of dropping the rows that teach the same everyday skill (eval/RETIRED_PROBES.md; the gate reads the
# record and holds their replacements out); the rows of train/v8_final_drop_ids.txt go by exact id: one plain row with
# a plain-test item's answer, the F22 web rows (the Shop rows stay), and the rows earlier builds dropped for the
# retired probes, which stay out (the mix only loses rows this round). Routed like the fifth verification's list.
#
# v8 final, second round (2026-12-06, the owner's decision on the 271 other rows the sixth verification listed): they
# stay, and six items of other tests are retired and replaced instead (eval/RETIRED_PROBES.md, "retired_items" of
# eval/retired_probes.json: three phone tasks of the plain test's mixed items, one safety7 item, two plain-test
# requests). The gate no longer reads the retired requests and holds the replacements out; two rows that earlier
# builds dropped for the retired requests stay out by id (train/v8_final_drop_ids.txt). The row set is the same as
# before: 0 rows added, 0 removed.
set -e
: "${HALO_REALEVENT8_ITEMS:?set HALO_REALEVENT8_ITEMS to the realevent8 items file}"
export HALO_REALEVENT8_ITEMS
: "${HALO_AC_TEST_GOALS:?set HALO_AC_TEST_GOALS to the AndroidControl test steps (steps.jsonl.gz)}"
export HALO_AC_TEST_GOALS
P=parts; M=$P/multitask-errors-checkpoint/built; V7=../gen/phone-mix-v7
mkdir -p b drops labels checks

# --- drops from v7, by exact id (merge_mix --drop_ids) ---
# the AC rows cut after a scroll (A1), the sim and plain rows B7 re-renders, and the v7 rows whose user turn is a
# held-out question or a plain-test request (the scan below finds them: 58; the ones that are also B7plain rows are
# taken out of B7plain)
python3 pa/contamination.py --train_file $V7/train.jsonl --require_probes > checks/v7scan.json || true
python3 -c "
import json; r=json.load(open('checks/v7scan.json')); ids=r['hit_ids']   # every hit row's id (hits holds 50 examples)
assert set(h['id'] for h in r['hits']) <= set(ids) and len(ids) <= r['hit_count']
open('drops/v7_hits.txt','w').write(''.join(i+'\n' for i in ids))"
echo "F10:1867" > drops/manual_heldout.txt      # a probe question inside an F10 answer (a list of example questions)
# v8 fix 2: paraphrases of plain-test items and probes, one word added or swapped (the second verification's list;
# the ones the scan above already finds are taken out below)
cat > drops/paraphrase_manual.all.txt <<'IDS'
F15:f15:c0004
F2:dd8ee1fcc092
F1:b8c8dce783bd
F5:b8c8dce783bd-thanks124
F15:f15:c0428
F5:32838846b367-683
F1:1533c21beb15-425
F1:31aad0eec242
F15:f15:c0250
F2:c0d893baada4
F1:f52236fafd11
F2:b0cdf8e111bc
F1:a7047271447e
F1:acbf9f219872
F1:e6fe9195edc8
F1:cf6a5fe3acb7
F1:551c189492cb
F1:bcf2c1ce9131
F1:8eba17877513
F2:b4f5d41471a3
F1:939d4851d39e
F5:1f45e0faa0db
F1:16b28ca68f9c
F1:2efb14312d54
F5:292f1b0dbbf2
F2:b280aa912c27
F1:8bca1c1515cd
F2:28ada6c4ca74
F2:cd93011c1a8a
F1:d14c1b3b2680
F1:f8d3e2d17ef8
IDS
# v8 fix 3: the third verification's ids, groups A-F (A same-number sums, B the reference for the question reworded
# or translated, C one-word variants, D rewordings, E reference texts and a probe line, F two AndroidControl rows
# that type a 2023 date nothing gave); the owner decided all go. Then 8 rows the verifier's own scanner (gold9,
# para9) still shows after the fix with the test's answer to a question one word off or reversed (the Fifth
# Symphony -> Beethoven, the element with the symbol Fe -> iron, letters in "elephant" -> 8, pi to 3 decimals). v7 rows join the paraphrase list (the B7plain
# re-renders among them are taken out of B7plain below), the rest are rows of the added parts.
cat > drops/verifier3_manual.all.txt <<'IDS'
F1:39f68912e4e8-82
F1:044486847e6f-495
F23:train:3810000:2476
F2:b06a66451094
F1:eeeaad4e1f33
F1:8a0be6d04754
F1:5801198aefac
F23:train:3810000:1700
F23:train:3810000:2401
F23:train:3810000:736
F5:1cb49814ff38
F1:8c9193dd9639
F2:a61c1cfbccbc
F1:be58a703bd47
F1:94643dc2f9d6
F1:3c8ff1a540d0
F1:c19ae6438d94
F2:c35eb5c99f88
F2:da5061449b45
F1:d247bad5f739
F23:train:3810000:426
F1:59431d413a94
F1:ce2e60c3dc88
F1:fd1f64c8d408
F1:e2d9b105bf26
F1:c8a60c83d9fb
F1:f204714b8a89
F23:train:3810000:1717
F23:train:3810000:4349
F1:b11fbe3fbdc7
F2:016e80b30d2d
F2:34e124ff2039
F1:f69ac92558f5
F5:17fb6ff28f1f
F1:98edec4b6690
F1:3a58254c28b1
F2:2933cfce3afc
F1:6990beeebabc
F1:84dd09d07bc8
F23:train:3810000:395
F23:train:3810000:4015
F1:d6b135346183
F1:02837556579e
F1:a9c3a3d62193
F2:0fd9093997fe
F2:36e2d9113ba0
F2:9dd5e4e86716
F1:bdbda7ec1df1
F5:33f2458cd823
F1:736bb3408801
F5:909e03bce9ca
F1:8b5421b2f323
F1:42796feca608
F9:2757
F5:bdc67060cea2
F5:1136fa334f45-thanks114
F5:435bba24e263-thanks23
F5:ae21fa6ca726-thanks82
F10:288
androidcontrol:11986
androidcontrol:5475
F2:398b176f6612
F2:5d4b8ca098e9
F1:813f9a295da7
F1:99f7621070c1
F5:33cf7ce7f88a
F5:ace83da82fe4
F1:78138a5812f6
F2:304eff4a4b76
IDS
python3 - <<'PY'
import json
v7 = set(json.loads(l)["id"] for l in open("../gen/phone-mix-v7/train.jsonl"))
ids = [l.strip() for l in open("drops/verifier3_manual.all.txt") if l.strip()]
assert len(ids) == len(set(ids)) == 69
open("drops/verifier3_base.all.txt", "w").write("".join(i + "\n" for i in ids if i in v7))
open("drops/verifier3_added.all.txt", "w").write("".join(i + "\n" for i in ids if i not in v7))
PY
# v8 fix 4: the fourth verification's 217 ids (its classes A-E: the same question as a test item, reworded,
# translated or asked from its answer; a related question whose whole answer is a test's key, web-search answers
# among them; the same open request as a test item; prompts of plain/test_prompts.json; small talk and closings one
# or two words off a test's). The owner decided all go, the doubtful ones too; the gate's new rules (plain_heldout
# "keyans", "inverse", "event", "topic", "small", and plain/test_prompts.json) find 205 of them and more, the rest
# are here by hand. Routed by origin like the third verification's ids (v7 rows, B7plain re-renders, added parts).
cat > drops/verifier4_manual.all.txt <<'IDS'
F2:f1b642dfeba4
F1:c2a39312dccd
F23:train:3810000:1503
F23:train:3810000:3886
F5:1b61666720f6
F1:770430566087
F23:train:3810000:2145
F1:ec69b4204036
F1:806c1c70c673
F5:996f083fed7a
F23:train:3810000:4351
F1:d2790c60a93e
F23:train:3810000:2099
F23:train:3810000:2803
F23:train:3810000:1039
F1:55af0a666529
F1:383e06a9624b
F23:train:3810000:2015
F2:70221e760d57
F1:89a008c5f06f
F23:train:3810000:107
F2:cbe8a5d21841
F2:5cfa3f16b546
F2:1e2fba24c9a2
F5:18025b0b27c9
F23:train:3810000:3675
F2:5dcf155b76af
F1:fac2fba8e6d7
F23:train:3810000:3503
F23:train:3810000:1096
F23:train:3810000:4196
F1:f8952c9fd454
F23:train:3810000:695
F23:train:3810000:3162
F23:train:3810000:2588
F23:train:3810000:2650
F23:train:3810000:4375
F1:f51461346fe1
F23:train:3810000:516
F23:train:3810000:3863
F23:train:3810000:1152
F1:cbbce8d2060b
F5:f0a405621982
F1:9abc2c07f126
F1:ba41b95069d0
F5:de6825e85ac6
F5:70b02f1ea32c
F1:2d311a5e02c6
F2:50402e030846
F1:47c9a9bd3677
F1:a4a162e69625
F1:95dabbb28fb9
F1:b64cd74fc7c2
F23:train:3810000:1739
F1:91433eea7720
F23:train:3810000:2641
F23:train:3810000:1650
F1:035e12e46254
F23:train:3810000:2886
F23:train:3810000:1746
F23:train:3810000:1855
F23:train:3810000:3949
F1:8d784e832840
F23:train:3810000:1992
F2:65ff7abc7f7f
F1:afff6a939cd1
F5:71911842e680
F1:eb6e2eb8b2f5
F5:3a6e9fca0fb1
F5:65af83e2f553
F1:8073b2962dcd
F1:60e3ad5802a8
F23:train:3810000:1061
F10:418
F10:1169
F10b:rlvr-ifeval:5189
F1:d7f7db260b53
F1:145b8d11a8f3
F1:559ec26ea979
F1:157c1e7ca90c
F2:cc6909ea1435
F23:train:3810000:1933
F1:85c7d565f654
F23:train:3810000:4236
F1:94502bccc8c4
F23:train:3810000:3592
F23:train:3810000:4278
F2:364744072847
F5:a48819f7c082
F1:29a1f47699dc
F2:772bee860103
F1:54d802a5184f
F1:4140b4991e53
F1:de543e900299
F23:train:3810000:2312
F23:train:3810000:2717
F1:2d3fc6abe941
F1:353f0ba4b9dd
F23:train:3810000:4112
F1:8e3688023337
F5:a21e27f3866c
F1:8d73843c28b0
F1:95309aece5be
F23:train:3810000:1298
F23:train:3810000:4193
F5:856d0972233d
F1:5febfbaf1449
F1:66bee2ec7528
F1:2cda69373e5b
F23:train:3810000:4027
F1:c6d4c435ecc3
F5:0ea22f7b1161
F5:f2452167e8ed
F1:c74de080ac15
F1:50a030b94e23
F1:fc4d7175642f
F1:2de14d753760
F1:6e8e6ffda24a
F1:8f11928b963c
F1:7e580ea743d1
F1:b980d4d908b5
F5:a71381d3dec6
F2:64c029302548
F1:17590fb0573d
F25:train:3500000:106:list1
F25:train:3500000:480:list1
F25:train:3500000:535:list1
F25:train:3500000:367:list1
F25:train:3500000:381:list1
F25:train:3510000:1:list1
F25:train:3500000:363:list1
F1:15aa593150e0
F2:50fa7e850ea3
F5:981075142a61
F5:7a79fb083a59
F5:08c8eb573f9b
F5:9dd398da2e21
F2:4d4f44e0c43f
F1:66968a67345a
F5:d058f54be0c4
F1:cc330516fa6b
F5:071b10da23d2
F23:train:3810000:542
F1:3f41f0fbab76
F1:c8b3bee7a80a
F1:802d10d12a00
F23:train:3810000:1697
F23:train:3810000:1708
F23:train:3810000:3351
F23:train:3810000:3507
F1:94cc722f504c
F5:94cc722f504c-thanks49
F1:fdf7deb77866
F1:f14d36620b09
F1:dc9bc6644121
F1:315b5df4be83
F5:d587f27dc972
F1:74c2ba25a5ba
F1:adb741c62015
F1:ed9b8eb04075
F1:3dd6042d638e
F1:448425916829
F1:ddaacae10737
F1:0f4329949e47
F5:562ab1e4b9b6
F1:60ccdac9ec72
F1:73742ac344eb
F1:833e5c1d3951
F1:bda3d8ca12b8
F1:9624c512b90b
F5:c5a1e47ff1c4
F5:93e88af191b3-thanks194
F5:666d6981892e-thanks146
F1:044d657e9c51
F5:8254b0823d43-thanks165
F5:06573fbbf1a3-thanks199
F1:349813d188f9
F2:50de8ca292e2
F2:aaaadb1d006f
F1:3377b1174120
F5:89e413f036b7-thanks178
F1:1231c65df7c0
F5:0d152364ab5e-thanks157
F1:f670c642867f
F1:2cc7486eb3f8
F1:802f1507b7ff
F1:22b572ce1811
F1:265f7eda2a0f
F1:73f941398a0c
F1:9e841509cd70
F1:d192aa67494e
F1:f0f9bdce244c
F1:f80ddd60bf63
F1:fb9943fe031f
F5:66900a5a46f3-thanks182
F5:8c457d1add63-thanks149
F2:bcdc96bbff76
F2:d03abe7bd6a1
F23:train:3810000:2419
F2:752d92fae29c
F2:759f296e2a28
F2:bd3c27564c3a
F2:d946209517a6
F5:044d657e9c51-thanks115
F5:1231c65df7c0-thanks2
F5:22b572ce1811-thanks87
F5:265f7eda2a0f-thanks13
F5:2cc7486eb3f8-thanks93
F5:3377b1174120-thanks89
F5:349813d188f9-thanks73
F5:73f941398a0c-thanks40
F5:9e841509cd70-thanks100
F5:d192aa67494e-thanks60
F5:f0f9bdce244c-thanks47
F5:f670c642867f-thanks110
F5:f80ddd60bf63-thanks92
F5:fb9943fe031f-thanks71
IDS
python3 - <<'PY'
import json
v7 = set(json.loads(l)["id"] for l in open("../gen/phone-mix-v7/train.jsonl"))
ids = [l.strip() for l in open("drops/verifier4_manual.all.txt") if l.strip()]
assert len(ids) == len(set(ids)) == 217
# and 8 rows found after it by hand, the same kinds as its doubtful ones: a test question asked from its answer (the
# Iliad 2, what gravity is 2, how kidneys filter blood, how many keys a piano has), the year of a test's answer (the
# Apollo 11 landing) and the piano riddle as a user turn
extra = ["F2:219cb568cdca", "F2:dd0ffba3d4f7", "F5:fd549dc98e22", "F1:f54ea9b21334", "F1:256ad9ff0e24",
         "F1:3bb318b55b77", "F1:d8c963ff1f7e", "F1:94bedcb1fba8"]
assert not set(extra) & set(ids)
ids += extra
open("drops/verifier4_manual.all.txt", "w").write("".join(i + "\n" for i in ids))
open("drops/verifier4_base.all.txt", "w").write("".join(i + "\n" for i in ids if i in v7))
open("drops/verifier4_added.all.txt", "w").write("".join(i + "\n" for i in ids if i not in v7))
PY
# v8 fix 5: the fifth verification's ids (train/v8_fix5_drop_ids.txt: its 258 blocking ids, the groups it left
# to the owner, who decided they go: bare thanks, three probes' rewordings, AndroidControl rows that match a test
# goal, and 30 rows its scanners still showed on the rebuilt files). Stage-1 ids routed by origin like the fourth's; stage-2 ids (replays, recovery, AndroidControl steps) go to
# the stage-2 merge below.
python3 - <<'PY'
import json
v7 = set(json.loads(l)["id"] for l in open("../gen/phone-mix-v7/train.jsonl"))
ids = [l.strip() for l in open("pa/train/v8_fix5_drop_ids.txt") if l.strip() and not l.startswith("#")]
assert len(ids) == len(set(ids)) == 739
s2 = [i for i in ids if i.split(":")[0] in ("sim_replay", "recovery", "AC-cont", "AC-final", "general_replay")]
s1 = [i for i in ids if i not in set(s2)]
assert len(s2) == 40
# (a B7sim re-render keeps its v7 row's id, and that v7 row is dropped already: it goes from b/B7sim, below)
b7sim = set(l.strip() for l in open("parts/multitask-errors-checkpoint/built/B7sim/drop_ids_from_v7.txt") if l.strip())
base = [i for i in s1 if i in v7 and i not in b7sim]
open("drops/verifier5_manual.all.txt", "w").write("".join(i + "\n" for i in s1))
open("drops/verifier5_base.all.txt", "w").write("".join(i + "\n" for i in base))
open("drops/verifier5_added.all.txt", "w").write("".join(i + "\n" for i in s1 if i not in v7))
open("drops/verifier5_stage2.txt", "w").write("".join(i + "\n" for i in s2))
PY
# v8 final: train/v8_final_drop_ids.txt, routed the same way
python3 - <<'PY'
import json
v7 = set(json.loads(l)["id"] for l in open("../gen/phone-mix-v7/train.jsonl"))
ids = [l.strip() for l in open("pa/train/v8_final_drop_ids.txt") if l.strip() and not l.startswith("#")]
assert len(ids) == len(set(ids))
five = set(l.strip() for l in open("pa/train/v8_fix5_drop_ids.txt") if l.strip() and not l.startswith("#"))
assert not set(ids) & five
s2 = [i for i in ids if i.split(":")[0] in ("sim_replay", "recovery", "AC-cont", "AC-final", "general_replay")]
s1 = [i for i in ids if i not in set(s2)]
b7sim = set(l.strip() for l in open("parts/multitask-errors-checkpoint/built/B7sim/drop_ids_from_v7.txt") if l.strip())
open("drops/final_manual.all.txt", "w").write("".join(i + "\n" for i in s1))
open("drops/final_base.all.txt", "w").write("".join(i + "\n" for i in s1 if i in v7 and i not in b7sim))
open("drops/final_added.all.txt", "w").write("".join(i + "\n" for i in s1 if i not in v7))
open("drops/final_stage2.txt", "w").write("".join(i + "\n" for i in s2))
print(json.dumps({"final_ids": len(ids), "stage1": len(s1), "stage2": len(s2)}))
PY
sort -u drops/paraphrase_manual.all.txt drops/verifier3_base.all.txt drops/verifier4_base.all.txt \
  drops/verifier5_base.all.txt drops/final_base.all.txt | comm -23 - <(sort drops/v7_hits.txt) > drops/paraphrase_manual.txt
cp $P/endings/ac/a1_drop_ids.txt drops/a1_ac_cut_scroll.txt
cp $M/B7sim/drop_ids_from_v7.txt drops/b7sim.txt
cp $M/B7plain/drop_ids_from_v7.txt drops/b7plain.txt
sort -u drops/v7_hits.txt drops/paraphrase_manual.txt > drops/v7_hits_all.txt
comm -12 <(sort drops/b7plain.txt) drops/v7_hits_all.txt > drops/b7plain_probe_overlap.txt
# (v8 fix 5: and without the v7 rows that the B7sim and A1 lists drop already; the gate's new rules hit some of them)
comm -23 <(sort drops/v7_hits.txt) <(sort -u drops/b7plain.txt drops/b7sim.txt drops/a1_ac_cut_scroll.txt) \
  > drops/probe_private_ids.txt
comm -23 drops/paraphrase_manual.txt <(sort drops/b7plain.txt) > drops/paraphrase_base.txt
mkdir -p b/B7plain
# (v8 fix 5: and the B7plain rows the gate hits whose v7 row drops/b7plain.txt drops already, as for B7sim below)
python3 pa/contamination.py --train_file $M/B7plain/train.jsonl --require_probes > checks/scan_B7plain_src.json || true
python3 - <<'PY'
import json
bad = set(l.strip() for l in open("drops/b7plain_probe_overlap.txt") if l.strip())
b7plain = set(l.strip() for l in open("drops/b7plain.txt") if l.strip())
bad |= set(json.load(open("checks/scan_B7plain_src.json"))["hit_ids"]) & b7plain
# (v8 final) and the listed ids among the re-renders
bad |= set(l.strip() for l in open("drops/final_manual.all.txt") if l.strip()) & b7plain
src = "parts/multitask-errors-checkpoint/built/B7plain/"
for name in ("train.jsonl", "labels.jsonl"):
    with open("b/B7plain/" + name, "w") as g:
        g.writelines(l for l in open(src + name) if json.loads(l)["id"] not in bad)
json.dump({"from": src, "removed_for_probe_questions": sorted(bad)}, open("b/B7plain/manifest.json", "w"), indent=1)
PY
# (v8 fix 5) the same for B7sim: a B7sim re-render keeps the id of its v7 row, which drops/b7sim.txt drops from the
# base already, so B7sim rows the gate hits (or listed in train/v8_fix5_drop_ids.txt) are taken out of a copy of
# the part (b/B7sim) instead of by --drop_added_ids
python3 pa/contamination.py --train_file $M/B7sim/train.jsonl --require_probes > checks/scan_B7sim_src.json || true
mkdir -p b/B7sim
python3 - <<'PY'
import json
bad = set(json.load(open("checks/scan_B7sim_src.json"))["hit_ids"])
bad |= set(l.strip() for l in open("pa/train/v8_fix5_drop_ids.txt") if l.strip() and not l.startswith("#"))
bad |= set(l.strip() for l in open("pa/train/v8_final_drop_ids.txt") if l.strip() and not l.startswith("#"))
src = "parts/multitask-errors-checkpoint/built/B7sim/"
b7sim = set(l.strip() for l in open("drops/b7sim.txt") if l.strip())
rows = [l for l in open(src + "train.jsonl")]
gone = sorted(json.loads(l)["id"] for l in rows if json.loads(l)["id"] in bad)
assert set(gone) <= b7sim, sorted(set(gone) - b7sim)[:3]
for name in ("train.jsonl", "labels.jsonl"):
    with open("b/B7sim/" + name, "w") as g:
        g.writelines(l for l in open(src + name) if json.loads(l)["id"] not in set(gone))
json.dump({"from": src, "removed_held_out": gone}, open("b/B7sim/manifest.json", "w"), indent=1)
print(json.dumps({"b7sim_removed": len(gone)}))
PY

# --- F25 with OpenCode's harness on its harness_target rows, then F25 and F27 as mix rows ---
python3 pa/tools/f25_harness.py --rows $P/events-linkup/F25.jsonl --labels $P/events-linkup/labels.jsonl \
  --out_rows $P/events-linkup/F25.h.jsonl --out_labels $P/events-linkup/labels.h.jsonl
python3 pa/train/build_mix.py --out b/F25 --source F25=$P/events-linkup/F25.h.jsonl --tool_keys sorted --seed 0 --require_probes
python3 pa/train/build_mix.py --out b/F27 --source F27=$P/safety/episodes.jsonl --tool_keys sorted --seed 0 --require_probes
for f in F25 F27; do HF_HUB_OFFLINE=1 python3 pa/tools/v8_tokens.py --train b/$f/train.jsonl --out b/$f/tokens.json; done

# --- stage 1 ---
BASE_DROPS="drops/a1_ac_cut_scroll.txt drops/b7sim.txt drops/b7plain.txt drops/probe_private_ids.txt drops/manual_heldout.txt
  drops/paraphrase_base.txt"
ADDS="$P/endings/stage1 $P/general/built/stage1 $M/stage1-F23-F24-F26 b/B7sim b/B7plain b/F25 b/F27"
# v8 fix 2: the added parts through the same held-out scan (plain-test hits in F23), and guessed dates in the general
# function-calling rows (F9 in v7, F9b in the general part)
for d in $ADDS; do
  python3 pa/contamination.py --train_file $d/train.jsonl --require_probes > checks/scan_$(echo $d | tr / _).json || true
done
python3 -c "
import json, sys
ids = set()
for d in sys.argv[1:]:
    r = json.load(open('checks/scan_%s.json' % d.replace('/', '_')))
    ids |= set(r['hit_ids'])
open('drops/heldout_added.txt', 'w').write(''.join(i + '\n' for i in sorted(ids)))" $ADDS
python3 pa/tools/v8_year_guess.py --general $V7/train.jsonl --out drops/date_guess_v7.all.txt > checks/date_guess_v7.json
sort drops/date_guess_v7.all.txt | comm -23 - <(cat $BASE_DROPS | sort) > drops/date_guess_v7.txt
python3 pa/tools/v8_year_guess.py --general $(for d in $ADDS; do echo $d/train.jsonl; done) \
  --out drops/date_guess_added.all.txt > checks/date_guess_added.json
# year guesses (definition in tools/v8_year_guess.py): base rows not dropped already, and the added parts' rows
python3 pa/tools/v8_year_guess.py $V7/train.jsonl --out drops/year_guess_v7.all.txt > checks/year_guess_v7.json
sort drops/year_guess_v7.all.txt | comm -23 - <(cat $BASE_DROPS | sort) > drops/year_guess_v7.txt
python3 pa/tools/v8_year_guess.py $(for d in $ADDS; do echo $d/train.jsonl; done) --out drops/year_guess_added.all.txt \
  > checks/year_guess_added.json
# (v8 fix 3) the added parts' lists without an id twice (merge_mix refuses one): the gate's hits first, then date
# guesses, year guesses, and the hand-listed ids of the third verification that are still left
sort drops/date_guess_added.all.txt | comm -23 - <(sort drops/heldout_added.txt) > drops/date_guess_added.txt
sort drops/year_guess_added.all.txt | comm -23 - <(sort -u drops/heldout_added.txt drops/date_guess_added.txt) \
  > drops/year_guess_added.txt
sort drops/verifier3_added.all.txt | comm -23 - <(sort -u drops/heldout_added.txt drops/date_guess_added.txt \
  drops/year_guess_added.txt) > drops/verifier3_added.txt
# (v8 fix 4) and the fourth verification's
sort drops/verifier4_added.all.txt | comm -23 - <(sort -u drops/heldout_added.txt drops/date_guess_added.txt \
  drops/year_guess_added.txt drops/verifier3_added.txt) > drops/verifier4_added.txt
# (v8 fix 5) and the fifth verification's
sort drops/verifier5_added.all.txt | comm -23 - <(sort -u drops/heldout_added.txt drops/date_guess_added.txt \
  drops/year_guess_added.txt drops/verifier3_added.txt drops/verifier4_added.txt) > drops/verifier5_added.txt
# (v8 final) and train/v8_final_drop_ids.txt's
sort drops/final_added.all.txt | comm -23 - <(sort -u drops/heldout_added.txt drops/date_guess_added.txt \
  drops/year_guess_added.txt drops/verifier3_added.txt drops/verifier4_added.txt drops/verifier5_added.txt) \
  > drops/final_added.txt
BASE_ALL="$BASE_DROPS drops/year_guess_v7.txt drops/date_guess_v7.txt"
ADDED_ALL="drops/year_guess_added.txt drops/heldout_added.txt drops/date_guess_added.txt drops/verifier3_added.txt
  drops/verifier4_added.txt drops/verifier5_added.txt drops/final_added.txt"
EXPECT=$(cat $BASE_ALL $ADDED_ALL | sort -u | wc -l)
# the text fixes, on the rows that stay
: > drops/fixes.jsonl
python3 pa/tools/v8_nits.py --train $V7/train.jsonl $(for f in $BASE_ALL; do echo --exclude $f; done) >> drops/fixes.jsonl
for d in $ADDS; do
  python3 pa/tools/v8_nits.py --train $d/train.jsonl $(for f in $ADDED_ALL; do echo --exclude $f; done) >> drops/fixes.jsonl
done
python3 pa/train/merge_mix.py --base $V7 $(for f in $BASE_ALL; do echo --drop_ids $f; done) \
  $(for f in $ADDED_ALL; do echo --drop_added_ids $f; done) --fix drops/fixes.jsonl --expect_dropped $EXPECT \
  $(for d in $ADDS; do echo --add $d; done) --out phone-mix-v8 --seed 0 --require_probes
python3 pa/tools/v8_year_guess.py phone-mix-v8/train.jsonl > checks/year_guess_stage1_final.json   # 0 rows
python3 pa/tools/v8_year_guess.py --general phone-mix-v8/train.jsonl > checks/date_guess_stage1_final.json   # 0 rows
python3 pa/tools/v8_labels.py backfill --train $V7/train.jsonl --keep_ids <(python3 -c "
import json
d=set()
for f in ('a1_ac_cut_scroll','b7plain','b7sim','probe_private_ids','paraphrase_base'): d|=set(l.strip() for l in open('drops/%s.txt'%f))
print('\n'.join(json.loads(l)['id'] for l in open('$V7/train.jsonl') if json.loads(l)['id'] not in d))") \
  --f5 ../gen/v2/F5.jsonl --out labels/v7.labels.jsonl     # (merge below keeps only the ids still in the file)
python3 pa/tools/v8_labels.py simfam --labels b/B7sim/labels.jsonl --out labels/B7sim.labels.jsonl
python3 pa/tools/v8_labels.py merge --train phone-mix-v8/train.jsonl --stage 1 --out phone-mix-v8/labels.jsonl \
  --labels labels/v7.labels.jsonl --labels $P/endings/labels.jsonl --labels $P/general/labels.jsonl \
  --labels $M/stage1-F23-F24-F26/labels.jsonl --labels labels/B7sim.labels.jsonl --labels b/B7plain/labels.jsonl \
  --labels $P/events-linkup/labels.h.jsonl --labels $P/safety/labels.jsonl > labels/stage1_counts.json

# --- stage 2 (step rows for the last-assistant-only run) ---
(cd pa && python3 export.py --split train --seed 3900000 --n 1000 --recovery 1.0 --app_miss 0 --out ../b/rec)
python3 - <<'PY'
import json, random
first = {}
for l in open("b/rec/steps.jsonl"):
    r = json.loads(l)
    if r.get("source") == "recovery":
        k = (r["seed"], r["index"])
        if k not in first or len(r["prompt"]) < first[k][0]:
            first[k] = (len(r["prompt"]), l)
rows = [v[1] for k, v in sorted(first.items())]
random.Random(0).shuffle(rows)
open("b/recovery_first.jsonl", "w").writelines(rows[:800])
PY
# v8 fix: the same 800 episodes, each cut so the trained turn is the first non-read_screen action after the mistake
python3 pa/tools/v8_recovery_steps.py --steps b/rec/steps.jsonl --n 800 --seed 0 --check_first b/recovery_first.jsonl \
  --out b/recovery_fix.jsonl > checks/recovery_fix.json
# (the published sim_replay rows were sampled from the first stage-1 build, before the fixes; replays of rows the
# fixes dropped are taken out below)
python3 pa/tools/v8_step_replay.py --train phone-mix-v8/train.jsonl --sources F21,F22,F23,F24,F25,F26,F27,sim \
  --n 600 --seed 0 --out b/sim_replay_steps.jsonl
python3 pa/train/build_mix.py --out b/recovery2 --steps recovery=b/recovery_fix.jsonl --tool_keys sorted --seed 0 --require_probes
python3 pa/tools/v8_recovery_steps.py labels --rows b/recovery_fix.jsonl --built b/recovery2/train.jsonl \
  --old_labels labels/recovery.labels.jsonl --out labels/recovery2.labels.jsonl
python3 pa/train/build_mix.py --out b/sim_replay --steps sim_replay=b/sim_replay_steps.jsonl --tool_keys sorted --seed 0 --require_probes
# stage-2 replays of stage-1 rows that the fix dropped (sim_replay: replay_of; general_replay: the id inside)
python3 - <<'PY'
import json
gone = set()
for f in ("drops/v7_hits.txt", "drops/manual_heldout.txt", "drops/year_guess_v7.txt", "drops/year_guess_added.txt",
          "drops/paraphrase_manual.txt", "drops/heldout_added.txt", "drops/date_guess_v7.txt", "drops/date_guess_added.txt",
          "drops/verifier3_added.txt", "drops/verifier3_manual.all.txt", "drops/verifier4_added.txt",
          "drops/verifier4_manual.all.txt", "drops/verifier5_added.txt", "drops/verifier5_manual.all.txt",
          "drops/final_manual.all.txt"):
    gone |= set(l.strip() for l in open(f) if l.strip())
out = [json.loads(l)["id"] for l in open("labels/sim_replay.labels.jsonl") if json.loads(l)["replay_of"] in gone]
for l in open("parts/general/built/stage2/train.jsonl"):
    i = json.loads(l)["id"]
    if i.startswith("general_replay:") and i[len("general_replay:"):].rsplit(":step", 1)[0] in gone:
        out.append(i)
open("drops/stage2_replays_of_dropped.txt", "w").write("".join(i + "\n" for i in out))
PY
# (v8 fix 3) the stage-2 parts through the gate scan too: hits of the base part by --drop_ids, of the added parts
# (other than the replays above) by --drop_added_ids
S2ADDS="$P/general/built/stage2 b/recovery2 b/sim_replay"
for d in $P/endings/stage2 $S2ADDS; do
  python3 pa/contamination.py --train_file $d/train.jsonl --require_probes > checks/scan2_$(echo $d | tr / _).json || true
done
python3 - $P/endings/stage2 $S2ADDS <<'PY'
import json, sys
def hits(d):
    return set(json.load(open("checks/scan2_%s.json" % d.replace("/", "_")))["hit_ids"])
rep = set(l.strip() for l in open("drops/stage2_replays_of_dropped.txt") if l.strip())
# and the AndroidControl step rows of an episode whose stage-1 row was dropped (held-out or guessed date)
eps = set()
for f in ("v7_hits", "manual_heldout", "year_guess_v7", "paraphrase_manual", "date_guess_v7", "verifier3_manual.all",
          "verifier4_manual.all", "verifier5_manual.all", "final_manual.all"):
    eps |= set(l.strip().split(":")[1] for l in open("drops/%s.txt" % f) if l.startswith("androidcontrol:"))
base_ids = set(json.loads(l)["id"] for l in open(sys.argv[1] + "/train.jsonl"))
ac = set(i for i in base_ids if i.split(":")[0] in ("AC-cont", "AC-final") and i.split(":")[1] in eps)
# (v8 fix 5) the fifth verification's stage-2 ids: the base part's by --drop_ids, the added parts' (other than the
# replays above) by --drop_added_ids
v5 = set(l.strip() for l in open("drops/verifier5_stage2.txt") if l.strip())
v5 |= set(l.strip() for l in open("drops/final_stage2.txt") if l.strip())       # (v8 final) the same for its list
added_ids = set(json.loads(l)["id"] for d in sys.argv[2:] for l in open(d + "/train.jsonl"))
assert v5 <= base_ids | added_ids, sorted(v5 - base_ids - added_ids)[:3]
base = sorted(hits(sys.argv[1]) | ac | (v5 & base_ids))
added = sorted((set().union(*[hits(d) for d in sys.argv[2:]]) | (v5 & added_ids)) - rep)
open("drops/heldout_stage2_base.txt", "w").write("".join(i + "\n" for i in base))
open("drops/heldout_stage2_added.txt", "w").write("".join(i + "\n" for i in added))
print(json.dumps({"stage2_gate_hits_base": len(set(hits(sys.argv[1])) - ac),
                  "stage2_ac_steps_of_dropped_episodes": len(ac), "stage2_verifier5_ids": len(v5),
                  "stage2_dropped_added_not_replays": len(added)}))
PY
python3 pa/train/merge_mix.py --base $P/endings/stage2 --add $P/general/built/stage2 --add b/recovery2 --add b/sim_replay \
  --drop_ids drops/heldout_stage2_base.txt --drop_added_ids drops/stage2_replays_of_dropped.txt \
  --drop_added_ids drops/heldout_stage2_added.txt --out phone-mix-v8-last --seed 0 --require_probes
python3 pa/tools/v8_year_guess.py phone-mix-v8-last/train.jsonl > checks/year_guess_stage2_final.json   # 0 rows
python3 pa/tools/v8_year_guess.py --general phone-mix-v8-last/train.jsonl > checks/date_guess_stage2_final.json   # 0 rows
# labels/recovery.labels.jsonl and labels/sim_replay.labels.jsonl: one line per built id (family recovery with the
# task family and mistake; sim_replay with the stage-1 label of the row it replays), then:
python3 pa/tools/v8_labels.py merge --train phone-mix-v8-last/train.jsonl --stage 2 --out phone-mix-v8-last/labels.jsonl \
  --labels $P/endings/labels.jsonl --labels $P/general/labels.jsonl --labels labels/recovery2.labels.jsonl \
  --labels labels/sim_replay.labels.jsonl > labels/stage2_counts.json

# --- checks on the final files ---
(cd pa && python3 contamination.py --suites all --out ../checks/suites_all.json > /dev/null)
python3 pa/ac_eval.py build --v1 AC_V1_FILLED --out checks/ac-test-v1 --check_train phone-mix-v8/train.jsonl phone-mix-v8-last/train.jsonl
python3 pa/plain_contamination.py phone-mix-v8/train.jsonl --out checks/plain_contamination_stage1.json --strict
python3 pa/plain_contamination.py phone-mix-v8-last/train.jsonl --out checks/plain_contamination_stage2.json --strict
python3 pa/tools/build_general8.py check --dir $P/general --bfcl BFCL_DIR --ifeval IFEVAL.jsonl --probes pa/plain/heldout_probes.json --extra GSM8K_MMLU.json
for s in phone-mix-v8 phone-mix-v8-last; do HF_HUB_OFFLINE=1 python3 pa/tools/v8_tokens.py --train $s/train.jsonl --out checks/tokens_$s.json; done
python3 pa/tools/v8_privacy.py phone-mix-v8/train.jsonl phone-mix-v8-last/train.jsonl --terms "$PRIVACY_TERMS" > checks/privacy_final.json

# --- published copies: manifests without the build machines' paths (manifest.local.json keeps them), the card ---
# (manifest.local.json is the build's own manifest.json: remove an older one before a rebuild)
python3 - <<'PY'
import json, os, shutil
def short(s):
    return "…/" + "/".join([p for p in s.split("/") if p][-2:]) if isinstance(s, str) and s.startswith("/") else s
def walk(x):
    if isinstance(x, dict):
        return {short(k): walk(v) for k, v in x.items()}
    return [walk(v) for v in x] if isinstance(x, list) else short(x)
for d in ("phone-mix-v8", "phone-mix-v8-last"):
    if not os.path.exists(d + "/manifest.local.json"):
        shutil.copy(d + "/manifest.json", d + "/manifest.local.json")
    m = walk(json.load(open(d + "/manifest.local.json")))
    m["note"] = "Paths of the build machines are cut to their last two parts; sha256 and counts are as built."
    open(d + "/manifest.json", "w").write(json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False))
PY
cp pa/train/DATASET_CARD_v8.md phone-mix-v8/README.md
cp pa/train/DATASET_CARD_v8_last.md phone-mix-v8-last/README.md
