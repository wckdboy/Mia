"""Make a finished podcast episode from a script, with the cloned hosts.

One command, one reproducible output folder:

    .venv/bin/python tools/studio.py render studio/episodes/m5-macbook-pro.json

It renders the whole conversation in one VibeVoice pass, aligns the result to
the script, optionally adds `seam.py` gaps, retimes it, masters to -16 LUFS,
and writes an m4a, a transcript and a manifest next to each other. The voice
pack lives in `studio/voices/`; the script format is in `studio/README.md`.

Commands:
    new "Title"       start an episode JSON from a template
    render EPISODE     full pipeline
    check EPISODE      script diagnostics only
    import SCRIPT.txt  turn a "Name: line" transcript into episode JSON
    cast               list the voices in the default pack

The defaults are the shipped sound: VibeVoice-7B, the Waveform three voice
pack, no cuts, 0.90x, -16 LUFS. `--seam` switches the gap pass on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
STUDIO = ROOT / "studio"
DEFAULT_PACK = "waveform3"
DEFAULT_MODEL = "vibevoice/VibeVoice-7B"
PY = ROOT / ".venv" / "bin" / "python"
PY = PY if PY.exists() else pathlib.Path(sys.executable)

sys.path.insert(0, str(ROOT / "tools"))
import scriptcheck  # noqa: E402


# ---------------------------------------------------------------- helpers

def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "episode"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cast(path: pathlib.Path) -> dict:
    data = json.loads(path.read_text())
    base = path.parent
    for h in data.get("hosts", []):
        ref = base / h["ref"]
        if not ref.exists():
            raise SystemExit(f"voice pack {path}: missing reference {ref}")
        h["ref_path"] = str(ref)
    names = [h["name"] for h in data.get("hosts", [])]
    if not names:
        raise SystemExit(f"voice pack {path}: no hosts")
    data["_path"] = str(path)
    data["_names"] = names
    return data


def resolve_cast(ep: dict, episode_path: pathlib.Path, cast_arg: str | None) -> dict:
    ref = cast_arg or ep.get("cast") or DEFAULT_PACK
    p = pathlib.Path(ref)
    if not p.suffix:
        p = STUDIO / "voices" / f"{ref}.json"
    else:
        candidates = [p] if p.is_absolute() else [
            (episode_path.parent / p).resolve(), (ROOT / p).resolve(),
            (STUDIO / "voices" / p.name).resolve(),
        ]
        p = next((c for c in candidates if c.exists()), candidates[0])
    if not p.exists():
        raise SystemExit(f"no voice pack at {p}")
    return load_cast(p)


def load_episode(path: pathlib.Path) -> dict:
    try:
        ep = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read {path}: {e}") from e
    if not isinstance(ep.get("turns"), list):
        raise SystemExit(f"{path}: no 'turns' list")
    return ep


def validate(ep: dict, cast: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors stop a render; warnings do not."""
    errors: list[str] = []
    warns: list[str] = []
    names = cast["_names"]
    turns = ep.get("turns", [])
    if not ep.get("title"):
        warns.append("no title; the output will use the file name")
    if not turns:
        errors.append("the episode has no turns")
    used: set[str] = set()
    for i, t in enumerate(turns):
        sp = str(t.get("speaker", "")).strip()
        tx = str(t.get("text", "")).strip()
        if sp not in names:
            errors.append(f"turn {i}: speaker {sp!r} is not in the voice pack "
                          f"({', '.join(names)})")
        else:
            used.add(sp)
        if not tx:
            errors.append(f"turn {i}: empty text")
        if len(tx.split()) > 60:
            warns.append(f"turn {i}: {len(tx.split())} words; long turns flatten the flow")
        if re.search(r"https?://|\bwww\.", tx):
            warns.append(f"turn {i}: URL; the model will read it out")
        if "[" in tx or "(" in tx:
            warns.append(f"turn {i}: brackets; VibeVoice reads stage directions aloud")
    for n in names:
        if n not in used:
            warns.append(f"{n} is in the voice pack but has no turns")
    return errors, warns


# ---------------------------------------------------------------- script import

def parse_script_text(text: str, cast: dict) -> list[dict]:
    """Parse `Name: line` (multi-line continuations allowed) into turns."""
    names = {h["name"].lower(): h["name"] for h in cast.get("hosts", [])}
    turns: list[dict] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([^:]{1,32}):\s*(.*)$", line)
        if m and m.group(1).strip().lower() in names:
            speaker = names[m.group(1).strip().lower()]
            body = m.group(2).strip()
            if not body:
                raise SystemExit(f"line {lineno}: {speaker} has an empty line")
            turns.append({"speaker": speaker, "text": body})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line).strip()
        else:
            raise SystemExit(f"line {lineno}: expected 'Name: text' with a cast name")
    if not turns:
        raise SystemExit("no turns found")
    return turns


# ---------------------------------------------------------------- pipeline

def run(cmd: list[str], dry: bool) -> None:
    print("+ " + shlex.join(cmd), flush=True)
    if dry:
        return
    subprocess.run(cmd, check=True)


def probe_duration(path: pathlib.Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    try:
        return round(float(out), 2)
    except ValueError:
        return 0.0


def render(args) -> int:
    ep_path = pathlib.Path(args.episode).resolve()
    ep = load_episode(ep_path)
    cast = resolve_cast(ep, ep_path, args.cast)
    errors, warns = validate(ep, cast)
    if errors:
        for e in errors:
            print(f"  error  {e}", file=sys.stderr)
        return 2

    m = scriptcheck.analyze(ep["turns"])
    checks = [c for c in scriptcheck.findings(m) if not c.ok]
    print(f"{ep.get('title') or ep_path.stem} — {m['words']} words, "
          f"{m['turns']} turns, {len(m['speakers'])} hosts")
    for c in checks:
        print(f"  warn  {c.label}: {c.value} (want {c.target})")
    for w in warns:
        print(f"  warn  {w}")
    if checks and args.strict:
        print("  strict: fix the script warnings or drop --strict", file=sys.stderr)
        return 1

    slug = args.name or ep.get("slug") or slugify(ep.get("title") or ep_path.stem)
    slug = slug[:64].strip("-") or "episode"
    work = pathlib.Path(args.work) if args.work else ROOT / "build" / slug
    out = pathlib.Path(args.out) if args.out else STUDIO / "out" / f"{slug}.m4a"
    out = out.resolve()
    if out.exists() and not (args.force or args.resume):
        print(f"  {out} exists; use --force or --resume", file=sys.stderr)
        return 1
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    script_copy = work / f"episode-{sha256(ep_path)[:8]}.json"
    if not args.dry_run and not script_copy.exists():
        shutil.copyfile(ep_path, script_copy)

    direct = work / "direct.wav"
    plan = work / "plan.json"
    source = work / "seam.wav"
    if not (args.resume and direct.exists()):
        refs = []
        for h in cast["hosts"]:
            refs += ["--ref", f"{h['name']}={h['ref_path']}"]
        run([str(PY), str(ROOT / "tools" / "vibecast.py"),
             "--episode", str(ep_path), "--out", str(direct),
             "--model", args.model, "--cfg", str(args.cfg),
             "--seed", str(args.seed), *refs], args.dry_run)
    if args.dry_run:
        run([str(PY), str(ROOT / "tools" / "alignplan.py"),
             "--audio", str(direct), "--episode", str(ep_path),
             "--out", str(plan)], True)
        if args.seam:
            run([str(PY), str(ROOT / "tools" / "seam.py"),
                 "--audio", str(direct), "--plan", str(plan),
                 "--out", str(source)], True)
        filters = []
        if abs(args.speed - 1.0) > 1e-9:
            filters.append(f"atempo={args.speed}")
        filters.append(f"loudnorm=I={args.lufs}:TP={args.tp}:LRA={args.lra}")
        run(["ffmpeg", "-y", "-v", "error", "-i", str(source if args.seam else direct),
             "-af", ",".join(filters), "-ar", "48000",
             "-c:a", "aac", "-b:a", "256k", str(out)], True)
        print(f"  -> {out}")
        return 0

    if not plan.exists() or direct.stat().st_mtime > plan.stat().st_mtime:
        run([str(PY), str(ROOT / "tools" / "alignplan.py"),
             "--audio", str(direct), "--episode", str(ep_path),
             "--out", str(plan)], False)
    if args.seam:
        run([str(PY), str(ROOT / "tools" / "seam.py"),
             "--audio", str(direct), "--plan", str(plan),
             "--out", str(source)], False)
    else:
        source = direct

    filters = []
    if abs(args.speed - 1.0) > 1e-9:
        filters.append(f"atempo={args.speed}")
    filters.append(f"loudnorm=I={args.lufs}:TP={args.tp}:LRA={args.lra}")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(source),
         "-af", ",".join(filters), "-ar", "48000",
         "-c:a", "aac", "-b:a", "256k", str(out)], False)

    duration = probe_duration(out)
    transcript = out.with_suffix(".txt")
    transcript.write_text("".join(
        f"{t['speaker']}: {t['text']}\n\n" for t in ep["turns"]
    ))
    manifest = {
        "title": ep.get("title", slug),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "episode": str(ep_path),
        "episode_sha256": sha256(ep_path),
        "episode_copy": str(script_copy),
        "voice_pack": cast["_path"],
        "cast": cast.get("id", slug),
        "hosts": [h["name"] for h in cast["hosts"] if h["name"] in m["speakers"]],
        "refs": {h["name"]: h["ref_path"] for h in cast["hosts"]},
        "model": args.model,
        "cfg": args.cfg,
        "seed": args.seed,
        "speed": args.speed,
        "seam": bool(args.seam),
        "loudness": args.lufs,
        "turns": len(ep["turns"]),
        "words": m["words"],
        "duration_s": duration,
        "output": str(out),
        "output_sha256": sha256(out),
        "script_warnings": [f"{c.label}: {c.value} (want {c.target})" for c in checks]
                           + warns,
        "work": str(work),
        "transcript": str(transcript),
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n  {out}")
    print(f"  {duration:.1f}s, {len(ep['turns'])} turns, {m['words']} words")
    print(f"  {transcript.name}, {out.with_suffix('.json').name}, work in {work}")
    return 0


# ---------------------------------------------------------------- commands

def cmd_check(args) -> int:
    ep_path = pathlib.Path(args.episode).resolve()
    ep = load_episode(ep_path)
    cast = resolve_cast(ep, ep_path, args.cast)
    errors, warns = validate(ep, cast)
    m = scriptcheck.analyze(ep["turns"])
    scriptcheck.print_report(str(ep_path), m)
    for e in errors:
        print(f"  error  {e}")
    for w in warns:
        print(f"  warn   {w}")
    if errors or (args.strict and any(not f.ok for f in scriptcheck.findings(m))):
        return 1
    return 0


def cmd_import(args) -> int:
    src = pathlib.Path(args.script)
    cast_path = pathlib.Path(args.cast)
    if not cast_path.suffix:
        cast_path = STUDIO / "voices" / f"{args.cast}.json"
    cast = load_cast(cast_path)
    turns = parse_script_text(src.read_text(), cast)
    ep = {
        "title": args.title or src.stem.replace("-", " ").title(),
        "cast": cast.get("id", cast_path.stem),
        "hosts": [{"name": h["name"], "vibe": h.get("vibe", "")} for h in cast["hosts"]],
        "turns": turns,
    }
    out = pathlib.Path(args.out) if args.out else STUDIO / "episodes" / f"{slugify(ep['title'])}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ep, indent=2) + "\n")
    m = scriptcheck.analyze(turns)
    print(f"{out} — {m['words']} words, {m['turns']} turns")
    return 0


def cmd_new(args) -> int:
    cast_path = pathlib.Path(args.cast)
    if not cast_path.suffix:
        cast_path = STUDIO / "voices" / f"{args.cast}.json"
    cast = load_cast(cast_path)
    names = cast["_names"]
    starters = [
        "Open with the one thing that changed, not the product name.",
        "Answer it before the audience settles. Short.",
        "Then bring the detail nobody else has: a test, a number, a machine.",
    ]
    turns = [
        {"speaker": names[i % len(names)], "text": t}
        for i, t in enumerate(starters)
    ]
    ep = {
        "title": args.title,
        "slug": slugify(args.title),
        "cast": cast.get("id", cast_path.stem),
        "turns": turns,
    }
    out = pathlib.Path(args.out) if args.out else STUDIO / "episodes" / f"{ep['slug']}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ep, indent=2) + "\n")
    print(f"{out} — {len(turns)} starter turns, cast {ep['cast']}")
    print("Edit the turns, then: .venv/bin/python tools/studio.py check " + str(out))
    return 0


def cmd_cast(args) -> int:
    p = pathlib.Path(args.cast)
    if not p.suffix:
        p = STUDIO / "voices" / f"{args.cast}.json"
    cast = load_cast(p)
    print(f"{cast.get('label', cast.get('id', p.stem))} ({p})")
    for h in cast["hosts"]:
        print(f"  {h['name']:10} {h.get('vibe', ''):28} {h['ref']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render an episode")
    r.add_argument("episode")
    r.add_argument("--out")
    r.add_argument("--work")
    r.add_argument("--name", help="slug for the output and work dir")
    r.add_argument("--cast", help="voice pack id or path")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--cfg", type=float, default=1.5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--speed", type=float, default=0.90)
    r.add_argument("--lufs", type=float, default=-16.0)
    r.add_argument("--tp", type=float, default=-1.0)
    r.add_argument("--lra", type=float, default=11.0)
    r.add_argument("--seam", action="store_true", help="add seam.py gaps (default off)")
    r.add_argument("--resume", action="store_true", help="reuse direct.wav and plan.json")
    r.add_argument("--force", action="store_true")
    r.add_argument("--strict", action="store_true", help="stop on script warnings")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=render)

    n = sub.add_parser("new", help="start a new episode from a template")
    n.add_argument("title")
    n.add_argument("--out")
    n.add_argument("--cast", default=str(STUDIO / "voices" / f"{DEFAULT_PACK}.json"))
    n.add_argument("--force", action="store_true")
    n.set_defaults(func=cmd_new)

    c = sub.add_parser("check", help="script diagnostics")
    c.add_argument("episode")
    c.add_argument("--cast")
    c.add_argument("--strict", action="store_true")
    c.set_defaults(func=cmd_check)

    i = sub.add_parser("import", help="import a plain-text transcript")
    i.add_argument("script")
    i.add_argument("--title")
    i.add_argument("--out")
    i.add_argument("--cast", default=str(STUDIO / "voices" / f"{DEFAULT_PACK}.json"))
    i.set_defaults(func=cmd_import)

    s = sub.add_parser("cast", help="list the voice pack")
    s.add_argument("--cast", default=str(STUDIO / "voices" / f"{DEFAULT_PACK}.json"))
    s.set_defaults(func=cmd_cast)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
