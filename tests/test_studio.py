"""Unit tests for the studio package. Run: .venv/bin/python tests/test_studio.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import scriptcheck  # noqa: E402
import studio  # noqa: E402

passed = failed = 0


def check(name, got, want):
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}: got {got!r}, want {want!r}")


def near(name, got, want, tol=0.02):
    global passed, failed
    if abs(got - want) <= tol:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}: got {got!r}, want {want!r} ± {tol}")


# slugs
check("slug basic", studio.slugify("The M5 MacBook Pro!"), "the-m5-macbook-pro")
check("slug empty", studio.slugify("—"), "episode")

# transcript import
cast = studio.load_cast(ROOT / "studio" / "voices" / "waveform3.json")
turns = studio.parse_script_text(
    "marques: Hello there.\ncontinued here.\nAndrew: No.\n", cast)
check("import speakers", [t["speaker"] for t in turns], ["Marques", "Andrew"])
check("import continuation", turns[0]["text"], "Hello there. continued here.")
check("import short", turns[1]["text"], "No.")

try:
    studio.parse_script_text("Nobody: hi\n", cast)
    check("import unknown", "no error", "error")
except SystemExit:
    check("import unknown", "error", "error")

# metrics
m = scriptcheck.analyze(turns)
check("metric turns", m["turns"], 2)
check("metric words", m["words"], 5)
check("metric speakers", m["speakers"], {"Marques": 1, "Andrew": 1})

# a deliberately flat script: every turn one sentence, perfect alternation
flat = [{"speaker": "Marques" if i % 2 == 0 else "Andrew",
         "text": "This is a perfectly ordinary sentence about the product."}
        for i in range(10)]
fm = scriptcheck.analyze(flat)
near("flat cv", fm["turn_cv"], 0.0, 0.01)
check("flat runs", fm["runs_ge2"], 0)
check("flat questions", fm["questions"], 0)
check("flat short", fm["short_ratio"], 0.0)

# and a lively one: one host runs, short reactions, a question, an exclamation
lively = [
    {"speaker": "Marques", "text": "Apple shipped a new MacBook Pro this week."},
    {"speaker": "Andrew", "text": "And nobody noticed."},
    {"speaker": "David", "text": "Wait. The price didn't move either?"},
    {"speaker": "Andrew", "text": "No!"},
    {"speaker": "Andrew", "text": "Same chassis. Same screen. Same price. One chip."},
    {"speaker": "Marques", "text": "That's it?"},
    {"speaker": "David", "text": "I ran the two hour interview on battery and it finished before the coffee did, which is the first time that has happened on this machine."},
]
lm = scriptcheck.analyze(lively)
check("lively runs", lm["runs_ge2"], 1)
check("lively question", lm["questions"], 2)
check("lively exclaim", lm["exclamations"], 1)
check("lively short", lm["short_ratio"] >= 0.4, True)

# findings: the flat script should fail, the lively one should do better
flat_warns = [f for f in scriptcheck.findings(fm) if not f.ok]
live_warns = [f for f in scriptcheck.findings(lm) if not f.ok]
check("flat warns", len(flat_warns) >= 4, True)
check("lively fewer warns", len(live_warns) < len(flat_warns), True)

# validation
ep = {"title": "x", "turns": [{"speaker": "Marques", "text": "Hi."}]}
errors, warns = studio.validate(ep, cast)
check("validate ok", errors, [])
check("validate unused host", any("Andrew" in w for w in warns), True)

bad = {"title": "x", "turns": [{"speaker": "Nobody", "text": "Hi."}]}
errors, _ = studio.validate(bad, cast)
check("validate unknown", len(errors), 1)

empty = {"title": "x", "turns": [{"speaker": "Marques", "text": ""}]}
errors, _ = studio.validate(empty, cast)
check("validate empty", len(errors), 1)

# the shipped episode is the reference for a clean check
shipped = json.loads((ROOT / "studio" / "episodes" / "m5-macbook-pro.json").read_text())
sm = scriptcheck.analyze(shipped["turns"])
check("shipped turns", sm["turns"], 67)
check("shipped passes", [f.key for f in scriptcheck.findings(sm) if not f.ok], [])

# new: a starter episode on the default cast
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "starter.json"
    import types  # noqa: E402

    args = types.SimpleNamespace(title="Starter Test", out=str(out), cast=str(ROOT / "studio" / "voices" / "waveform3.json"), force=False)
    check("new exit", studio.cmd_new(args), 0)
    starter = json.loads(out.read_text())
    check("new slug", starter["slug"], "starter-test")
    check("new cast", starter["cast"], "waveform3")
    check("new turns", len(starter["turns"]), 3)
    check("new speakers", [t["speaker"] for t in starter["turns"]], ["Marques", "Andrew", "David"])
    try:
        studio.cmd_new(args)
        check("new exists", "no error", "error")
    except SystemExit:
        check("new exists", "error", "error")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
