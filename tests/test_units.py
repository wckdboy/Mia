"""Unit tests for Mia's pure helpers. Run: .venv/bin/python tests/test_units.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from server import ReasoningFilter, detect_language  # noqa: E402
from server import ToolInterceptor  # noqa: E402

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

# Channel-style reasoning
f = ReasoningFilter()
out = f.feed("<|channel>thought\nhidden reasoning<channel|>visible") + f.flush()
check("channel reasoning stripped", out, "visible")

# Nested-ish / multiple blocks
f = ReasoningFilter()
out = f.feed("<thinking>a</thinking>one <thinking>b</thinking>two") + f.flush()
check("multiple blocks", out, "one two")

# Unclosed block at end is dropped
f = ReasoningFilter()
out = f.feed("start <thinking>never closes") + f.flush()
check("unclosed block dropped", out, "start ")

# language detection
check("danish markers", detect_language("Hej, hvordan har du det i dag?"), "da")
check("danish chars", detect_language("Jeg kan godt lide æbler"), "da")
check("english", detect_language("Hello, how are you doing today?"), "en")
check("english long", detect_language("The quick brown fox jumps over the lazy dog and it is fine"), "en")
check("empty defaults en", detect_language(""), "en")

# tool interceptor: plain text passes through
ti = ToolInterceptor()
out, call = ti.feed("Just a normal answer.")
tail, late = ti.flush()
check("tool: plain text", (out + tail, call, late), ("Just a normal answer.", None, None))

# tool call held back even when split across chunks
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

# a JSON line that is not a tool stays visible
ti = ToolInterceptor()
out, call = ti.feed('{"answer": 42}\n')
tail, late = ti.flush()
check("tool: non-tool json passes", (out + tail, call, late), ('{"answer": 42}\n', None, None))

# fenced tool calls do not leak fence text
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

print(f"\npassed: {passed}  failed: {failed}")
sys.exit(1 if failed else 0)
