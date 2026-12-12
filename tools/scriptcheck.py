"""Read a podcast script the way a listener will hear it.

The voice is solved. The scripts still come out even: every turn a tidy
sentence, every host taking one turn at a time, no interruptions, no reactions.
This tool turns that into numbers so the next draft can be fixed before a
seven-minute render.

    tools/scriptcheck.py studio/episodes/m5-macbook-pro.json
    tools/scriptcheck.py --json studio/episodes/m5-macbook-pro.json

It is a diagnostic, not a gate. The targets are drawn from the hosts' own
corpus and from what makes a three-way conversation feel alive:

* rhythm: turn-length variation, short reactions, a few long stories
* turn-taking: runs of two or three turns, not perfect A-B-A-B
* stakes: questions and exclamations, not just statements
* language: openers and sentence shapes that do not repeat

`studio.py check` uses the same functions; `render` prints the warnings before
it spends the GPU time.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
from dataclasses import dataclass, asdict

ROOT = pathlib.Path(__file__).resolve().parent.parent

REACTION = re.compile(
    r"^(wait|what|no|yeah|yes|huh|right|okay|oh|wow|oof|ha|hey|stop|really|"
    r"sure|fine|god|jesus|damn|please|come on|seriously|exactly|fair)\b",
    re.IGNORECASE,
)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("—", " ").replace("-", " "))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if words(p)]


def _cv(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    return statistics.pstdev(values) / mean if mean else 0.0


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=10)[min(8, max(0, int(q * 10) - 1))])


def analyze(turns: list[dict]) -> dict:
    """Pure metrics for a list of {"speaker", "text"} turns."""
    texts = [str(t.get("text", "")).strip() for t in turns]
    speakers = [str(t.get("speaker", "")).strip() for t in turns]
    lengths = [len(words(t)) for t in texts]
    sent_lengths = [len(words(s)) for t in texts for s in sentences(t)]
    total_words = sum(lengths)

    runs: list[int] = []
    run = 1
    for a, b in zip(speakers, speakers[1:]):
        if a and a == b:
            run += 1
        else:
            runs.append(run)
            run = 1
    if speakers:
        runs.append(run)

    openers = collections.Counter(
        words(t)[0] for t in texts if words(t)
    )
    # A repeated opening phrase is more telling than a repeated single word.
    prefixes = collections.Counter(
        " ".join(words(t)[:3]) for t in texts if len(words(t)) >= 3
    )

    q = sum("?" in t for t in texts)
    ex = sum("!" in t for t in texts)
    reactions = sum(bool(REACTION.match(t)) for t in texts)
    short = sum(n <= 5 for n in lengths)
    long = sum(n >= 30 for n in lengths)
    switches = sum(1 for a, b in zip(speakers, speakers[1:]) if a != b)

    per_speaker = collections.Counter(s for s in speakers if s)
    marker_words = ("like", "actually", "literally", "just", "well", "right",
                    "okay", "so", "and", "but", "yeah", "no")
    marker_rate = {
        m: round(sum(len(re.findall(r"\b" + re.escape(m) + r"\b", t.lower()))
                    for t in texts) / max(1, total_words) * 1000, 1)
        for m in marker_words
    }

    return {
        "turns": len(turns),
        "words": total_words,
        "speakers": dict(per_speaker),
        "turn_mean": round(statistics.mean(lengths), 1) if lengths else 0.0,
        "turn_cv": round(_cv(lengths), 2),
        "turn_p10": round(_pct(lengths, 0.1), 1),
        "turn_p50": round(_pct(lengths, 0.5), 1),
        "turn_p90": round(_pct(lengths, 0.9), 1),
        "short_ratio": round(short / max(1, len(turns)), 2),
        "long_ratio": round(long / max(1, len(turns)), 2),
        "questions": q,
        "question_ratio": round(q / max(1, len(turns)), 2),
        "exclamations": ex,
        "exclamation_ratio": round(ex / max(1, len(turns)), 2),
        "reactions": reactions,
        "reaction_ratio": round(reactions / max(1, len(turns)), 2),
        "sentence_mean": round(statistics.mean(sent_lengths), 1) if sent_lengths else 0.0,
        "sentence_cv": round(_cv(sent_lengths), 2),
        "sentence_short": sum(n <= 3 for n in sent_lengths),
        "sentence_long": sum(n >= 25 for n in sent_lengths),
        "switches": switches,
        "runs": runs,
        "runs_ge2": sum(r >= 2 for r in runs),
        "max_run": max(runs) if runs else 0,
        "openers": dict(openers),
        "top_opener": openers.most_common(1)[0] if openers else ("", 0),
        "repeated_prefix": prefixes.most_common(1)[0] if prefixes else ("", 0),
        "markers_per_1k": marker_rate,
    }


@dataclass
class Finding:
    key: str
    label: str
    value: str
    target: str
    ok: bool


def findings(m: dict) -> list[Finding]:
    """Turn the metrics into pass/warn lines with a concrete target."""
    out: list[Finding] = []
    out.append(Finding(
        "turn_cv", "turn-length variation", f"{m['turn_cv']:.2f}",
        ">= 0.55", m["turn_cv"] >= 0.55))
    out.append(Finding(
        "short", "short reactions", f"{m['short_ratio']:.0%} of turns",
        ">= 10%", m["short_ratio"] >= 0.10))
    out.append(Finding(
        "long", "long turns", f"{m['long_ratio']:.0%} of turns",
        "8-25%", 0.08 <= m["long_ratio"] <= 0.25))
    out.append(Finding(
        "questions", "questions", f"{m['questions']} ({m['question_ratio']:.0%})",
        ">= 8%", m["question_ratio"] >= 0.08))
    out.append(Finding(
        "exclaim", "exclamations", f"{m['exclamations']}",
        ">= 2", m["exclamations"] >= 2))
    out.append(Finding(
        "runs", "speaker runs", f"{m['runs_ge2']} (max {m['max_run']})",
        ">= 4 runs, max 3", m["runs_ge2"] >= 4 and m["max_run"] <= 3))
    out.append(Finding(
        "opener", "repeated opener", f"'{m['top_opener'][0]}' x{m['top_opener'][1]}",
        "<= 4", m["top_opener"][1] <= 4))
    out.append(Finding(
        "sentence", "sentence variation", f"{m['sentence_cv']:.2f}",
        ">= 0.55", m["sentence_cv"] >= 0.55))
    out.append(Finding(
        "length", "episode length", f"{m['words']} words",
        "600-1,200", 600 <= m["words"] <= 1200))
    out.append(Finding(
        "turn_max", "longest turn", f"{m['turn_p90']:.0f} words (p90)",
        "p90 <= 40", m["turn_p90"] <= 40))
    return out


def label(f: Finding) -> str:
    return "ok  " if f.ok else "warn"


def print_report(path: str, m: dict) -> int:
    fs = findings(m)
    warns = [f for f in fs if not f.ok]
    print(f"{path}")
    print(f"  {m['words']} words, {m['turns']} turns, "
          f"{len(m['speakers'])} hosts, {m['turn_mean']:.1f} words/turn")
    for f in fs:
        print(f"  {label(f)} {f.label:22} {f.value:22} want {f.target}")
    print(f"  {len(fs) - len(warns)}/{len(fs)} checks pass"
          + (f" — {len(warns)} to fix" if warns else ""))
    if warns:
        print("  Fix the warnings in the script, not in the mix. "
              "See studio/SCRIPTING.md.")
    return len(warns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    ep = json.loads(pathlib.Path(args.episode).read_text())
    turns = ep.get("turns", [])
    m = analyze(turns)
    if args.json:
        print(json.dumps({"metrics": m, "findings": [asdict(f) for f in findings(m)]}, indent=2))
    else:
        print_report(args.episode, m)
    return 1 if args.strict and any(not f.ok for f in findings(m)) else 0


if __name__ == "__main__":
    sys.exit(main())
