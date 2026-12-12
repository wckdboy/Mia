# Writing for the three hosts

The voice is not the problem any more. A script that sounds robotic usually
has four habits:

1. Every turn is a complete, tidy paragraph.
2. The speakers alternate perfectly: A, B, A, B.
3. Nobody asks a question or reacts; everyone delivers information.
4. Each turn explains its own point, so the episode never builds.

The M5 rewrite is the worked example. The first version measured 0.47 turn
variation, 6 % short turns, 3 questions, 0 exclamations, 2 speaker runs. The
shipped version measures 0.80, 31 %, 8 questions, 3 exclamations, 5 runs — and
it is shorter (866 words against 940) because the reactions replaced
explanation.

Run the checker after every draft:

```sh
.venv/bin/python tools/studio.py check <episode.json>
```

## The targets

| what | target | why |
|---|---|---|
| turn-length variation (CV) | ≥ 0.55 | a 2-word reaction next to a 35-word story is what conversation looks like |
| short turns (≤ 5 words) | ≥ 10 % | "No." "Wait." "Go on." carry more than another sentence |
| long turns (≥ 30 words) | 8–25 % | someone has to actually tell a story or run a test |
| questions | ≥ 8 % of turns | a question hands the turn over and gives the answer somewhere to land |
| exclamations | ≥ 2 | surprise and annoyance are information |
| speaker runs | ≥ 4 runs, max 3 | real hosts take two or three turns in a row |
| repeated opener | no first word more than 4× | eight turns starting "Which" is a tell |
| sentence variation | ≥ 0.55 | mix three-word sentences with a long one |
| p90 turn length | ≤ 40 words | past that it becomes a monologue |

These are diagnostics, not a formula. A script can pass and still be dull; it
cannot be lively with every metric at the floor.

## Turn-taking

Perfect alternation is the strongest robotic cue. Let a host hold the floor for
two or three turns:

> **David:** I'm one of them.
> **David:** It's a very small club.
> **David:** Ran Whisper large on a two hour interview last week. On battery.

The same move works as a setup and a punchline:

> **Marques:** The fan is the whole difference, though.
> **Marques:** I exported a forty minute timeline on the M5, on battery, in a
> hotel room. The fan never came on. Not once.

Do not let one host run four times; that is a monologue with a laugh track.

## Reactions

A reaction is a turn, not a sentence inside a turn. Compare:

> **Andrew:** It tells you all of it. Same chassis, same screen, same ports,
> same thirteen ninety nine. One new chip, one size. You can go home.

with:

> **Marques:** Apple shipped a new MacBook Pro this week and didn't hold an event.
> **Andrew:** And nobody noticed.
> **David:** Wait. The price didn't move either?

The second version gives the listener time to be surprised, and gives the
model something to perform.

Useful reactions: *Wait. What? No. Huh. Go on. Don't. I did. Still? Which is?*
Use them once each. Six "Wait"s is a new tic.

## Questions and stakes

Every host should want something:

- Marques wants the story to make sense and asks what the listener would ask.
- Andrew wants to reduce the claim to a number, and hates being wrong.
- David wants to bring a machine, a test or a story, and will defend it.

A question is a handoff:

> **Marques:** You're on an M1 Pro. Do you buy this?
> **Andrew:** No.
> **Marques:** That's it? Just no?
> **Andrew:** Wait for the M5 Pro. The thing that's slow on your M1 isn't the
> neural engine. It's everything else.

The one-word "No." only works because the next turn pushes on it.

## Callbacks and a button

Set up a detail early, pay it off late. The Zoom call starts as David's
evidence that the M1 is tired, becomes Andrew's recommendation, then lands as
his brother's laptop:

> **Andrew:** My brother bought one too. On my recommendation. He's on a Zoom
> call right now.

A button is short, specific and slightly unfair:

> **David:** And the M5 is the most boring laptop Apple makes.
> **Marques:** That's the point. If you can't tell it's new from across the
> room, buy the cheaper one, or wait a year.
> **Andrew:** Or the more expensive Air!
> **Marques:** Thanks for listening.

Do not end with a summary of the episode. End on the last joke or the last
concrete detail.

## Spoken language

- Contractions. "It's", "didn't", "you're".
- Fragments. "No event. No keynote." They are easier to perform than a
  semicolon.
- Numbers the way a person says them: "fifteen ninety nine", "a hundred
  fifty three gigabytes a second". Keep model names ("M5", "M1 Max") as
  written; the model reads them fine.
- One idea per turn. If a turn has two "but"s, it is two turns.
- Read it aloud. If you run out of breath, split it. If you would not say it
  to a friend, cut it.
- No brackets, parentheses, URLs or emoji. VibeVoice reads them out.

## Structure for a four-minute episode

| time | beat |
|---|---|
| 0:00 | cold open: the one thing that changed, in two or three lines |
| 0:20 | the question the episode answers |
| 0:40 | the detail nobody else has: a test, a number, a machine |
| 1:30 | the strongest objection; let a host win it |
| 2:20 | the consequence for the listener |
| 3:10 | the callback and the button |
| 3:40 | out |

Do not put the specs in the first minute. The listener stays for the argument,
not the table.

## Final pass

1. `studio.py check` until it is clean.
2. Read the first three turns and the last three out loud.
3. Count the questions and the runs. If every turn starts with a capital
   letter and ends with a period, it is still a column.
4. Render. Listen to the first 30 seconds and the last 30 seconds before the
   whole thing.
