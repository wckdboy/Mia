"""Pure text helpers for Mia: reasoning stripping, tool interception, speech chunking, language detection."""

import json
import re
from typing import Optional

THINK_TAGS = [
    ("<thinking>", "</thinking>"),
    ("<think>", "</think>"),
    ("<|channel>thought", "<channel|>"),
    ("<unused94>thought", "<unused95>"),
    ("<unused94>", "<unused95>"),
    ("<start_of_thought>", "<end_of_thought>"),
    ("<|thought|>", "<|/thought|>"),
]

ABBREV_RE = re.compile(
    r"(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|fx|bl|ca|kl|nr|stk|min|sek)\.$",
    re.IGNORECASE,
)

SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-ZÆØÅ0-9\"'(\[]|\s*$)")
CLAUSE_END_RE = re.compile(r"[,;:—–](?=\s+)")


class ReasoningFilter:
    """Streaming stripper for chain-of-thought blocks in model output."""

    def __init__(self):
        self.buf = ""
        self.closing: Optional[str] = None

    @staticmethod
    def _partial(buf: str, tag: str) -> int:
        for k in range(min(len(buf), len(tag) - 1), 0, -1):
            if buf.endswith(tag[:k]):
                return k
        return 0

    def feed(self, text: str) -> str:
        self.buf += text
        out: list[str] = []
        while True:
            if self.closing:
                idx = self.buf.find(self.closing)
                if idx < 0:
                    keep = self._partial(self.buf, self.closing)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                self.buf = self.buf[idx + len(self.closing) :]
                self.closing = None
            else:
                best = None
                for opening, closing in THINK_TAGS:
                    i = self.buf.find(opening)
                    if i >= 0 and (best is None or i < best[0]):
                        best = (i, opening, closing)
                if best is None:
                    keep = max((self._partial(self.buf, o) for o, _ in THINK_TAGS), default=0)
                    out.append(self.buf[:-keep] if keep else self.buf)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                i, opening, closing = best
                out.append(self.buf[:i])
                self.buf = self.buf[i + len(opening) :]
                self.closing = closing
        return "".join(out)

    def flush(self) -> str:
        rest = self.buf
        self.buf = ""
        return "" if self.closing else rest


def detect_language(text: str) -> str:
    """Cheap language guess for routing TTS: Danish markers vs English words."""
    t = (text or "").lower()
    if any(ch in t for ch in "æøå"):
        return "da"
    tokens = re.findall(r"[a-z]+", t)
    da_words = {
        "jeg", "ikke", "hvad", "hvordan", "det", "og", "er", "at", "du", "kan",
        "har", "med", "til", "for", "man", "der", "den", "en", "et", "mit",
        "min", "hedder", "taler", "dansk", "hej", "tak", "godt", "lidt", "bare",
    }
    en_words = {
        "the", "and", "is", "you", "what", "how", "i", "to", "of", "it", "that",
        "we", "are", "with", "for", "my", "this", "do", "can", "have", "be",
        "hi", "hey", "hello", "thanks", "good", "just",
    }
    da = sum(w in da_words for w in tokens)
    en = sum(w in en_words for w in tokens)
    return "da" if da > en else "en"


TOOL_PREFIX = '{"tool"'


class ToolInterceptor:
    """Holds back a JSON tool-call line from the model stream, passes text through."""

    def __init__(self):
        self.buf = ""
        self.fence: Optional[str] = None
        self.swallow_fence = False

    @staticmethod
    def _maybe_call(line: str) -> Optional[dict]:
        s = line.strip()
        if not s.startswith("{") or not s.endswith("}"):
            return None
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict) and (obj.get("tool") or obj.get("name")):
            return obj
        return None

    def feed(self, text: str) -> tuple[str, Optional[dict]]:
        self.buf += text
        out: list[str] = []
        call = None
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            stripped = line.strip()
            if stripped.startswith("```") and len(stripped) <= 12:
                if self.swallow_fence:
                    self.swallow_fence = False
                elif call is None:
                    self.fence = line + "\n"
                continue
            c = self._maybe_call(line) if call is None else None
            if c:
                call = c
                self.fence = None
                self.swallow_fence = True
                continue
            if self.fence:
                out.append(self.fence)
                self.fence = None
            out.append(line + "\n")
        if call is not None:
            if self.buf and self.fence is None:
                out.append(self.buf)
                self.buf = ""
            return "".join(out), call
        pending = self.buf.lstrip()
        if pending and (
            TOOL_PREFIX.startswith(pending[: len(TOOL_PREFIX)])
            or pending.startswith('{"tool"')
            or pending.startswith('{"name"')
        ):
            return "".join(out), None
        if self.fence is None:
            out.append(self.buf)
            self.buf = ""
        return "".join(out), None

    def flush(self) -> tuple[str, Optional[dict]]:
        rest, self.buf = self.buf, ""
        if self.fence:
            rest = self.fence + rest
            self.fence = None
        call = self._maybe_call(rest)
        return ("", call) if call else (rest, None)


_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F]+")
_PARALING_RE = re.compile(r"\[(chuckle|laugh|sigh|gasp|cough|clear throat|snort|groan|shush)\]", re.I)
_STAGE_DIR_RE = re.compile(r"\*\s*[\(\[][^\)\]]{1,60}[\)\]]\s*\*|\((?:voice chat|pause|pauses|laughs?|smiles?|sighs?|waiting[^)]*)\)", re.I)


def clean_for_speech(text: str, keep_paralinguistic: bool = False) -> str:
    """Convert markdown/chat text into clean spoken text."""
    t = re.sub(r"```[\s\S]*?```", " ", text)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = _STAGE_DIR_RE.sub(" ", t)
    if not keep_paralinguistic:
        t = _PARALING_RE.sub(" ", t)
    t = re.sub(r"[*_`#>~|]+", "", t)
    t = _EMOJI_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class ClauseSplitter:
    """Streaming sentence/clause splitter optimized for ultra-low time-to-first-audio.

    For the very first chunk of a turn, splits early at a natural clause boundary
    (, ; : —) once at least `first_clause_min` characters are buffered, so TTS can
    begin immediately. Subsequent chunks split on full sentence endings for smooth prosody.
    """

    def __init__(self, first_clause_min: int = 14, first_clause_max: int = 38, max_chunk: int = 180):
        self.buf = ""
        self.first_clause_min = first_clause_min
        self.first_clause_max = first_clause_max
        self.max_chunk = max_chunk
        self.emitted = 0

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        chunks: list[str] = []
        while True:
            piece = self._pop_one()
            if not piece:
                break
            cleaned = piece.strip()
            if len(cleaned) >= 2:
                chunks.append(cleaned)
                self.emitted += 1
        return chunks

    def _pop_one(self) -> Optional[str]:
        # 1. Full sentence ending
        for m in SENTENCE_END_RE.finditer(self.buf):
            upto = self.buf[: m.end()]
            if ABBREV_RE.search(upto):
                continue
            if m.start() > 0 and self.buf[m.start()] == "." and self.buf[m.start() - 1].isdigit():
                if m.end() < len(self.buf) and self.buf[m.end()].isdigit():
                    continue
            self.buf = self.buf[m.end() :]
            return upto

        # 2. Early clause split on first chunk for sub-200ms time-to-first-audio
        if self.emitted == 0 and len(self.buf) >= self.first_clause_min:
            for m in CLAUSE_END_RE.finditer(self.buf):
                if m.end() >= self.first_clause_min:
                    upto = self.buf[: m.end()]
                    self.buf = self.buf[m.end() :]
                    return upto
            # Even without punctuation, never stall chunk #0 past ~5-6 words
            if len(self.buf) >= self.first_clause_max:
                cut = self.buf.rfind(" ", self.first_clause_min, self.first_clause_max + 8)
                if cut > 0:
                    upto = self.buf[:cut]
                    self.buf = self.buf[cut:]
                    return upto

        # 3. Hard ceiling so long unpunctuated streams don't stall
        if len(self.buf) >= self.max_chunk:
            cut = self.buf.rfind(" ", 60, self.max_chunk)
            if cut > 0:
                upto = self.buf[:cut]
                self.buf = self.buf[cut:]
                return upto

        return None

    def flush(self) -> Optional[str]:
        rest = self.buf.strip()
        self.buf = ""
        if len(rest) >= 2:
            self.emitted += 1
            return rest
        return None


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Ensure strict system -> user -> assistant -> user alternation for Gemma/chat templates."""
    sys_parts: list[str] = []
    turns: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1] = {"role": role, "content": turns[-1]["content"] + "\n\n" + content}
        else:
            turns.append({"role": role, "content": content})
    if turns and turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": "Hey Mia!"})
    out: list[dict] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(turns)
    return out


_INCOMPLETE_ENDINGS = {
    # English hesitations, conjunctions, prepositions, open clauses
    "and", "or", "but", "so", "because", "if", "when", "while", "though", "although",
    "that", "which", "who", "with", "for", "to", "of", "in", "on", "at", "by", "from",
    "about", "into", "like", "um", "uh", "uhh", "umm", "hmm", "well", "actually",
    "just", "really", "very", "the", "a", "an", "my", "your", "our", "their", "this",
    "these", "those", "could", "would", "should", "maybe", "probably",
    # Danish hesitations, conjunctions, prepositions
    "og", "eller", "men", "så", "fordi", "hvis", "når", "mens", "at", "som", "der",
    "med", "for", "til", "af", "i", "på", "om", "fra", "øh", "øhm", "altså", "bare",
    "den", "det", "en", "et", "min", "mit", "din", "dit", "vores",
}

_COMPLETE_SINGLES = {
    "yes", "yeah", "yep", "no", "nope", "hey", "hi", "hello", "okay", "ok", "sure",
    "thanks", "thank", "stop", "wait", "bye", "goodbye", "cool", "nice", "great",
    "awesome", "exactly", "right", "totally", "please", "sorry", "what", "why", "how",
    "hej", "hallo", "ja", "nej", "tak", "okay", "fint", "godt", "fedt", "præcis",
    "farvel", "vent", "stop", "hvad", "hvorfor", "hvordan",
}


def is_utterance_complete(text: str) -> bool:
    """Smart Semantic End-of-Turn check for low-latency natural turn-taking.

    Returns True if the user's utterance sounds finished (trigger immediate turn at ~320ms pause),
    or False if the user appears mid-thought (hold patiently up to ~1150ms).
    """
    t = (text or "").strip()
    if not t:
        return False
    # Explicit trailing ellipsis or comma indicates unfinished thought
    if t.endswith(("...", "…", ",", "—", "-", ":")):
        return False
    words = re.findall(r"[a-zA-ZæøåÆØÅ0-9']+", t.lower())
    if not words:
        return False
    last = words[-1]
    if last in _INCOMPLETE_ENDINGS:
        return False
    if len(words) == 1:
        return last in _COMPLETE_SINGLES or t.endswith(("?", "!"))
    # Ends cleanly with terminal punctuation or >= 2 words not ending on a dangling connector
    return True


