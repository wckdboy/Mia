#!/usr/bin/env python3
"""Pre-tool guard for the Invincible hard rules (.agents/STANDARD.md), for any agent harness.

Reads one hook payload on stdin and decides:
  deny  git add -A/--all/./-u, --no-verify on commit/push/merge, writes to .agents/evidence/
  ask   git stash, reset --hard, clean -f, checkout/restore ., force push, edits to engineering.json
Anything else: no output, exit 0 (the harness's normal permission flow).

  --harness claude   JSON hookSpecificOutput, supports ask          [Claude Code PreToolUse]
  --harness codex | gemini | goose | cursor | generic
                     exit 2 with the reason on stderr; "ask" becomes deny unless
                     INVINCIBLE_GUARD_ASK=allow                       [PreToolUse / BeforeTool hooks]

Payload shapes differ by harness, so the command and paths are read from any of the common field
names, and apply_patch text is parsed for file paths. Heredoc bodies are data, not commands, and are
not checked. Malformed input fails open (exit 0) unless INVINCIBLE_GUARD_FAIL=closed.
tests/test_claude_guard.py and tests/test_guard.py pin this behavior.
"""
import json
import os
import re
import shlex
import sys

# .eng-evidence is where eng writes when .agents/ is read-only (Codex's workspace sandbox).
EVIDENCE = re.compile(r"(^|/)(\.agents/evidence|\.eng-evidence)(/|$)")
GATE_CONFIG = re.compile(r"(^|/)\.agents/engineering\.json$")
SEPARATORS = re.compile(r"\|\||&&|;|\||\n")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
READ_ONLY_COMMANDS = ("cat", "ls", "head", "tail", "less", "grep", "rg", "find", "wc", "eng",
                      "./.agents/bin/eng", ".agents/bin/eng")


def strip_heredocs(command):
    """Drop heredoc bodies; keep the line that opens each heredoc (it holds any redirect)."""
    out, lines, i = [], command.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        delimiters = [m.group(2) for m in HEREDOC.finditer(line)]
        i += 1
        for delimiter in delimiters:
            while i < len(lines) and lines[i].strip() != delimiter:
                i += 1
            i += 1
    return "\n".join(out)


def segments(command):
    for part in SEPARATORS.split(command):
        try:
            words = shlex.split(part, posix=True)
        except ValueError:
            words = part.split()
        # Drop leading env assignments (FOO=1 git ...) and wrappers.
        while words and ("=" in words[0] and not words[0].startswith("-")):
            words = words[1:]
        while words and words[0] in ("sudo", "command", "exec", "nohup", "time"):
            words = words[1:]
        if words:
            yield words


def git_args(words):
    """Return (subcommand, args) for a git invocation, skipping global options."""
    if not words or words[0].rsplit("/", 1)[-1] != "git":
        return None, []
    rest = words[1:]
    while rest and rest[0].startswith("-"):
        opt = rest.pop(0)
        if opt in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") and rest:
            rest.pop(0)
    if not rest:
        return None, []
    return rest[0], rest[1:]


def check_bash(command):
    command = strip_heredocs(command)
    for words in segments(command):
        sub, args = git_args(words)
        if sub == "add" and any(a in ("-A", "--all", ".", ":/", "-u", "--update") for a in args):
            return "deny", "Stage explicit paths. `git add -A`, `--all`, `-u` and `.` can sweep in another agent's work (STANDARD.md: Concurrent agents)."
        if sub in ("commit", "push", "merge", "am", "rebase") and "--no-verify" in args:
            return "deny", "--no-verify skips the repository's gates. Fix what the hook reports instead (STANDARD.md: Non-negotiable rules)."
        if sub == "commit" and any(re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*", a) for a in args):
            return "deny", "`git commit -n` is --no-verify. Fix what the hook reports instead."
        if sub == "stash" and (not args or args[0] in ("push", "save", "drop", "clear", "-u", "--include-untracked", "-k", "--keep-index", "-p", "-m")):
            return "ask", "git stash hides changes that may belong to another agent. Confirm before stashing."
        if sub == "reset" and "--hard" in args:
            return "ask", "git reset --hard discards uncommitted work, possibly someone else's."
        if sub == "clean" and any(re.fullmatch(r"-[a-zA-Z]*f[a-zA-Z]*", a) or a == "--force" for a in args):
            return "ask", "git clean -f deletes untracked files, possibly someone else's."
        if sub in ("checkout", "restore") and ("." in args or ":/" in args):
            return "ask", f"git {sub} . discards every unstaged change in the tree."
        if sub == "push" and any(a in ("-f", "--force", "--force-with-lease", "--mirror") or a.startswith("--force-with-lease=") or (a.startswith("+") and len(a) > 1) for a in args):
            return "ask", "Force push rewrites shared history. Confirm the branch and that nobody else relies on it."
        if any(EVIDENCE.search(w) for w in words) and words[0] not in READ_ONLY_COMMANDS:
            return "deny", "Evidence in .agents/evidence is hash-chained and only `eng` writes it. Don't modify it (STANDARD.md: Non-negotiable rules)."
    if re.search(r">>?\s*\S*(\.agents/evidence|\.eng-evidence)/", command):
        return "deny", "Evidence in .agents/evidence is hash-chained and only `eng` writes it. Don't modify it."
    return None, None


def check_write(path):
    if EVIDENCE.search(path):
        return "deny", "Evidence in .agents/evidence is hash-chained and only `eng` writes it. Don't edit it (STANDARD.md: Non-negotiable rules)."
    if GATE_CONFIG.search(path):
        return "ask", ".agents/engineering.json defines the verify gate. Changing it needs the owner's review."
    return None, None


COMMAND_KEYS = ("command", "cmd", "commandLine", "script")
PATH_KEYS = ("file_path", "filePath", "path", "absolute_path", "notebook_path", "target_file")
ARG_KEYS = ("tool_input", "toolInput", "input", "args", "arguments", "params", "parameters")
READ_ONLY_TOOL = re.compile(r"read|view|cat|glob|grep|search|list|ls$|find|fetch", re.I)
PATCH_PATH = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", re.M)


def tool_args(payload):
    for key in ARG_KEYS:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return {}


def extract(payload):
    """(tool name, shell command or None, [paths written]) from any supported payload shape."""
    tool = str(payload.get("tool_name") or payload.get("toolName") or payload.get("tool") or "")
    data = tool_args(payload)
    command = None
    for key in COMMAND_KEYS:
        value = data.get(key, payload.get(key) if key == "command" else None)
        if isinstance(value, list):
            value = " ".join(shlex.quote(str(v)) for v in value)
        if isinstance(value, str) and value.strip():
            command = value
            break
    paths = [str(data[k]) for k in PATH_KEYS if isinstance(data.get(k), str)]
    for key in ("patch", "input"):
        if isinstance(data.get(key), str):
            paths += PATCH_PATH.findall(data[key])
    if command and "apply_patch" in command:
        paths += PATCH_PATH.findall(command)
    return tool, command, paths


def decide(payload, harness):
    tool, command, paths = extract(payload)
    if harness == "claude":
        # Claude Code names its tools exactly; reads (Read, Grep, ...) are never write-checked.
        if tool == "Bash":
            return check_bash(command or "")
        if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
            return check_write(paths[0] if paths else "")
        return None, None
    if command and "apply_patch" not in command:
        decision, reason = check_bash(command)
        if decision:
            return decision, reason
    if paths and not READ_ONLY_TOOL.search(tool):
        for path in paths:
            decision, reason = check_write(path)
            if decision:
                return decision, reason
    return None, None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    harness = "claude"
    if "--harness" in argv:
        i = argv.index("--harness")
        harness = argv[i + 1] if i + 1 < len(argv) else "generic"
    fail_closed = os.environ.get("INVINCIBLE_GUARD_FAIL") == "closed"
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("payload is not an object")
    except Exception:
        if fail_closed:
            print("Invincible guard could not read the hook payload and is set to fail closed.", file=sys.stderr)
            return 2
        return 0
    decision, reason = decide(payload, harness)
    if not decision:
        return 0
    if harness == "claude":
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }}))
        return 0
    if decision == "ask":
        if os.environ.get("INVINCIBLE_GUARD_ASK") == "allow":
            return 0
        reason += " This harness cannot ask for confirmation: stop and ask the user, who can run it themselves."
    print(f"Invincible guard: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
