# Harness contract

What an agent harness does to support Invincible fully. Every item is a plain file or a process
call, so a new harness (including invincible-agent) can implement it in an afternoon, and an
existing one can be wired by `eng init --agents <name>`.

## 1. Instructions

- Load `AGENTS.md` from the repository root, and the nearest `AGENTS.md` above each file being
  edited; the nearest one wins where they differ. It links `.agents/STANDARD.md`; follow that link.
- Harnesses with their own file read `AGENTS.md` through it: Claude Code via `@AGENTS.md` in
  `CLAUDE.md`, Gemini CLI via `context.fileName` in `.gemini/settings.json` (both written by
  `eng init --agents claude,gemini`).

## 2. Skills

- Discover `.agents/skills/<name>/SKILL.md`. The frontmatter `name` and `description` say when to
  load a skill; load the body only when the description matches the task.
- Read natively by Codex, Gemini CLI, Antigravity (`agy`) and OpenHands. Claude Code and OpenCode
  read `.claude/skills` and `.opencode/skills`, which `eng init` links to `.agents/skills`.

## 3. Pre-tool guard

Before running a shell command or writing a file, pipe the tool call as JSON to
`python3 .agents/agent-hooks/guard.py --harness generic` (run from anywhere inside the repository):

- input: an object with the tool name (`tool_name`) and its arguments (`tool_input`); the guard also
  accepts `toolName`/`toolInput`/`arguments`/`args`, a `command` string or argv list, and
  `file_path`/`path` fields, and parses `apply_patch` text for paths;
- exit 0 with no output: allowed; exit 2: denied, the reason is on stderr; show it to the model and
  do not run the tool;
- `INVINCIBLE_GUARD_FAIL=closed` makes unreadable input a deny; `INVINCIBLE_GUARD_ASK=allow` lets
  "needs confirmation" actions through when the harness asks the user itself.

## 3b. Post-edit check

After a tool writes files, pipe the same payload to `python3 .agents/agent-hooks/check-edit.py`:
exit 0 means the written files pass `eng check-file`; exit 2 means they do not, and stderr holds the
errors to show the model before it continues.

## 4. Stop gate

Before ending a turn in which files changed, run `./.agents/bin/eng evidence fresh --hook`:

- exit 0: a verification record (pass or fail) covers the exact current working tree, or the tree
  is clean; the agent may finish and must report that record's result;
- exit 2: no evidence covers the current changes; feed stderr back to the model as the next
  instruction (it says which `eng verify` to run). Running verify always makes the state fresh, so
  this cannot loop unless `eng` itself fails.

## 5. Evidence in the final report

Quote the evidence id and verdict from `eng verify`, list unverified items it printed, and never
describe a skipped, blocked or failed check as passing.

## Support today

| Harness | Instructions | Skills | Guard | Edit check | Stop gate |
| --- | --- | --- | --- | --- | --- |
| Claude Code | `CLAUDE.md` imports `AGENTS.md` | `.claude/skills` link | `PreToolUse` | `PostToolUse` | `Stop` |
| Codex CLI | native | native | `PreToolUse` (`.codex/hooks.json`) | — | `Stop` |
| Gemini CLI | `context.fileName` | native | `BeforeTool` | `AfterTool` | `AfterAgent` |
| Goose | native `AGENTS.md` support not verified | — | `PreToolUse` (plugin hooks) | — | `Stop` |
| Antigravity (`agy`) | native | native | no hook API found | — | — |
| OpenCode | native | `.opencode/skills` link | not yet (plugin API unverified) | — | — |
| invincible-agent | implement §1–5 | implement §2 | implement §3 | implement §3b | implement §4 |

Claude Code, Codex and Gemini CLI configurations follow each tool's hook documentation, and Gemini's
was checked against the docs bundled with Gemini CLI 0.46. The commands the kit writes are executed
in the kit's tests exactly as written; firing them inside each live harness has not been automated.
Codex runs project hooks only after the user trusts them (`/hooks`). Its default workspace sandbox
makes `.agents/` and `.git` read-only; `eng` detects that, writes evidence to `.eng-evidence/`
(gitignored, read by every evidence command) and runs git without optional locks, so `eng verify`
and the stop gate work inside it (checked with `codex sandbox -P :workspace`, Codex CLI 0.169).
