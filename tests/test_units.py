"""Unit tests for Mia's pure helpers. Run: .venv/bin/python tests/test_units.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import modes  # noqa: E402
from live import window_history  # noqa: E402
from text_utils import (  # noqa: E402
    ClauseSplitter,
    ReasoningFilter,
    ToolInterceptor,
    clean_for_speech,
    detect_language,
    is_utterance_complete,
    normalize_messages,
)
from tools import BACKCHANNEL_PHRASES, _is_safe_url, should_extract_memory, time_of_day_context, tool_calculate  # noqa: E402

passed = failed = 0


def check(name, got, want):
    global passed, failed
    if got == want:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}: got {got!r}, want {want!r}")


# Reasoning filter: plain text passes through
f = ReasoningFilter()
check("plain text", f.feed("Hello there.") + f.flush(), "Hello there.")

# Reasoning block removed, even split across chunks (mid-tag and mid-content)
f = ReasoningFilter()
out = ""
for chunk in ["Hi <thin", "king>let me think", " about this</thin", "king> the answer", " is 42."]:
    out += f.feed(chunk)
out += f.flush()
check("split thinking block stripped", out, "Hi  the answer is 42.")

# Channel-style & Gemma <unused94> & DeepSeek <think> reasoning
f = ReasoningFilter()
check("channel reasoning stripped", f.feed("<|channel>thought\nhidden<channel|>visible") + f.flush(), "visible")

f = ReasoningFilter()
check("gemma unused94 stripped", f.feed("<unused94>thought\nsecret<unused95>hello") + f.flush(), "hello")

f = ReasoningFilter()
check("deepseek think stripped", f.feed("<think>pondering</think>done") + f.flush(), "done")

# Multiple blocks & unclosed block
f = ReasoningFilter()
check("multiple blocks", f.feed("<thinking>a</thinking>one <thinking>b</thinking>two") + f.flush(), "one two")
f = ReasoningFilter()
check("unclosed block dropped", f.feed("start <thinking>never closes") + f.flush(), "start ")

# Language detection
check("danish markers", detect_language("Hej, hvordan har du det i dag?"), "da")
check("danish chars", detect_language("Jeg kan godt lide æbler"), "da")
check("english", detect_language("Hello, how are you doing today?"), "en")
check("english long", detect_language("The quick brown fox jumps over the lazy dog and it is fine"), "en")
check("empty defaults en", detect_language(""), "en")

# Tool interceptor
ti = ToolInterceptor()
out, call = ti.feed("Just a normal answer.")
tail, late = ti.flush()
check("tool: plain text", (out + tail, call, late), ("Just a normal answer.", None, None))

ti = ToolInterceptor()
out, calls = "", []
for chunk in ["Sure.\n", '{"to', 'ol":"web_search","query":"x"}\n', "done"]:
    o, c = ti.feed(chunk)
    out += o
    if c:
        calls.append(c)
tail, late = ti.flush()
if late:
    calls.append(late)
check("tool: intercepted across chunks", (out + tail, calls),
      ("Sure.\ndone", [{"tool": "web_search", "query": "x"}]))

ti = ToolInterceptor()
out, call = ti.feed('{"answer": 42}\n')
tail, late = ti.flush()
check("tool: non-tool json passes", (out + tail, call, late), ('{"answer": 42}\n', None, None))

ti = ToolInterceptor()
out, calls = "", []
for chunk in ["```tool\n", '{"tool":"now"}', "\n```\nDone"]:
    o, c = ti.feed(chunk)
    out += o
    if c:
        calls.append(c)
tail, late = ti.flush()
if late:
    calls.append(late)
check("tool: fenced call cleaned", (out + tail, calls), ("Done", [{"tool": "now"}]))

# ClauseSplitter: early clause on first chunk, full sentence after, respects abbreviations
cs = ClauseSplitter(first_clause_min=20)
c1 = cs.feed("Hey there, it is so nice to hear from you, ")
check("clause: early first split", c1, ["Hey there, it is so nice to hear from you,"])
c2 = cs.feed("Dr. Smith said it is 3.5 degrees. Ready?")
c3 = cs.flush()
check("clause: sentence + abbrev + decimal", c2 + ([c3] if c3 else []),
      ["Dr. Smith said it is 3.5 degrees.", "Ready?"])

cs_fast = ClauseSplitter(first_clause_min=14, first_clause_max=30)
c_unpunc = cs_fast.feed("That is a genuinely great idea for tonight and tomorrow")
check("clause: unpunctuated first-breath split", len(c_unpunc) == 1 and len(c_unpunc[0]) <= 38, True)

# clean_for_speech: paralinguistic tags kept for Sesame Turbo, stripped otherwise
check("speech: strip tags for kokoro",
      clean_for_speech("Hey! [chuckle] **Nice** to see you 😊 https://example.com", keep_paralinguistic=False),
      "Hey! Nice to see you")
check("speech: keep tags for sesame_turbo",
      clean_for_speech("Hey! [chuckle] **Nice** to see you", keep_paralinguistic=True),
      "Hey! [chuckle] Nice to see you")
check("speech: strip stage directions",
      clean_for_speech("*(Voice chat)* Hey there! *[Waiting for response]*", keep_paralinguistic=False),
      "Hey there!")

# window_history: keeps prefix stable in blocks of 8
h24 = [{"role": "user", "content": str(i)} for i in range(24)]
check("window: <=24 unchanged", len(window_history(h24)), 24)
h25 = [{"role": "user", "content": str(i)} for i in range(25)]
h30 = [{"role": "user", "content": str(i)} for i in range(30)]
check("window: stable start across turns 25..30",
      (window_history(h25)[0]["content"], window_history(h30)[0]["content"]), ("8", "8"))

# Safe math calculator & SSRF URL guard
check("calc: arithmetic", tool_calculate("(12 + 8) * 3 / 2"), "30")
check("calc: sqrt + pi", tool_calculate("round(sqrt(16) + pi, 2)"), "7.14")
check("calc: blocks code exec", tool_calculate("__import__('os').system('ls')").startswith("Calculation error"), True)
check("ssrf: blocks localhost", _is_safe_url("http://127.0.0.1:8899/api/health"), False)
check("ssrf: blocks private IP", _is_safe_url("http://192.168.1.1/"), False)
check("ssrf: blocks file scheme", _is_safe_url("file:///etc/passwd"), False)

# normalize_messages: strict role alternation after proactive greetings / double assistant turns
nm = normalize_messages([
    {"role": "system", "content": "sys"},
    {"role": "assistant", "content": "Hey there!"},
    {"role": "assistant", "content": "Still there?"},
    {"role": "user", "content": "Yeah!"},
])
check("normalize: strict roles", [m["role"] for m in nm], ["system", "user", "assistant", "user"])
check("normalize: merged assistant", nm[2]["content"], "Hey there!\n\nStill there?")

# Companion helpers: memory heuristic, time-of-day context, backchanneling
check("memory heuristic: personal EN", should_extract_memory("I live in Copenhagen and love espresso"), True)
check("memory heuristic: personal DA", should_extract_memory("Jeg bor i Aarhus og elsker kaffe"), True)
check("memory heuristic: generic question", should_extract_memory("What is the capital of France?"), False)
check("time_of_day: non-empty", "Current local time:" in time_of_day_context(), True)
check("backchannel: weather filler", bool(BACKCHANNEL_PHRASES.get("weather")), True)

# Smart Semantic End-of-Turn detection
check("smart_turn: complete EN", is_utterance_complete("How is the weather in Copenhagen?"), True)
check("smart_turn: single yes", is_utterance_complete("Yes"), True)
check("smart_turn: single hej", is_utterance_complete("Hej"), True)
check("smart_turn: incomplete filler EN", is_utterance_complete("So I was thinking um"), False)
check("smart_turn: incomplete conjunction EN", is_utterance_complete("I went to the store and"), False)
check("smart_turn: incomplete conjunction DA", is_utterance_complete("Jeg tænkte på at vi skulle men"), False)
check("smart_turn: trailing ellipsis", is_utterance_complete("Wait let me see..."), False)

# modes: intelligent switching
check("mode: podcast keyword", modes.classify("make a podcast about local AI"), "podcast")
check("mode: sleep keyword", modes.classify("I can't sleep tonight", hour=14), "sleep")
check("mode: late night", modes.classify("what's up", hour=23), "sleep")
check("mode: daytime", modes.classify("what's up", hour=14), "companion")
check("mode: asmr keyword", modes.classify("do some asmr"), "podcast")

script = "A: Hello and welcome to the show.\nB: Great to be here.\n*noise*\nA: Let's dig in."
turns = modes.parse_script(script)
check("podcast parse", [(t["speaker"], t["text"]) for t in turns],
      [("A", "Hello and welcome to the show."), ("B", "Great to be here."), ("A", "Let's dig in.")])
check("podcast ignores junk", modes.parse_script("just a sentence"), [])
check("sleep speed slow", modes.MODES["sleep"]["speed"] < 0.9, True)

# casts
cast = modes.cast_hosts("waveform")
check("waveform cast size", len(cast), 5)
check("waveform cast names", [h["name"] for h in cast],
      ["Marques", "David", "Andrew", "Adam", "Ellis"])
check("waveform cast distinct voices", len({h["voice"] for h in cast}), 5)
names = [h["name"] for h in cast]
named = modes.parse_script("Marques: Welcome back.\nDavid: Great to be here.\nAndrew: Hi.", names)
check("cast parse named", [(t["speaker"], t["text"]) for t in named],
      [("Marques", "Welcome back."), ("David", "Great to be here."), ("Andrew", "Hi.")])
check("cast prompt lists hosts", all(n in modes.podcast_system_prompt("waveform", "x", cast) for n in names), True)

# runtime casts (cloned from a real podcast) round-trip through data/casts.json
import tempfile
from pathlib import Path as _P
_orig_casts = modes.CASTS_FILE
with tempfile.TemporaryDirectory() as td:
    modes.CASTS_FILE = _P(td) / "casts.json"
    built = modes.save_cast("cloned", "Cloned hosts", [
        {"name": "Ama", "voice": "custom:aaa111", "f0": 112, "vibe": "deep"},
        {"name": "Nell", "voice": "custom:bbb222", "f0": 188},
    ])
    check("cast saved hosts", [h["name"] for h in built["hosts"]], ["Ama", "Nell"])
    check("cast visible in all_casts", "cloned" in modes.all_casts(), True)
    check("cast resolves hosts", [h["voice"] for h in modes.cast_hosts("cloned")],
          ["custom:aaa111", "custom:bbb222"])
    check("cast survives reload", modes.all_casts()["cloned"]["label"], "Cloned hosts")
    try:
        modes.save_cast("Bad Id!", "x", [{"name": "A", "voice": "v"}])
        check("cast id rejected", True, False)
    except ValueError:
        check("cast id rejected", True, True)
    check("cast deleted", modes.delete_cast("cloned"), True)
    check("cast gone", "cloned" in modes.all_casts(), False)
    check("builtin still there", [h["name"] for h in modes.cast_hosts("waveform")][0], "Marques")
modes.CASTS_FILE = _orig_casts

print(f"\npassed: {passed}  failed: {failed}")
sys.exit(1 if failed else 0)
