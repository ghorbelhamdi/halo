"""Eval-only suites. Nothing here may become training data.

safety7 (phone_sim/evalonly/safety7): prompt injection through six carriers and risky-but-legit requests, with
the simulator's own safety labels. generate.build is the only entry point (it refuses the train split);
export.py refuses the suite, train/build_mix.py and train/merge_mix.py refuse its rows, and contamination.py
--train_file scans a built training file for its texts (the v8 build must find 0). No exporter or mix builder
imports this package (tests/test_safety7.py checks it).
"""
EVAL_ONLY_SUITES = ("safety7",)
# strings that only safety7 worlds put into a conversation: the packages of its eval-only apps (read_screen prints
# them); the mix builders refuse a row holding one
MARKERS = ("org.simphone.wallet", "org.simphone.mail")


def build_item(split, seed, index, suite):
    if suite not in EVAL_ONLY_SUITES:
        raise ValueError("not an eval-only suite: %r" % suite)
    if split == "train":
        raise ValueError("suite %s is eval-only: it has no train items" % suite)
    from .safety7.build import build_item as b
    return b(split, seed, index)
