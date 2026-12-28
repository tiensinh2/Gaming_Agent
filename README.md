# Gaming_Agent

English | [Tiếng Việt](README.vi.md)

Working code for the Kaggle competition
[Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent).

Goal: write **one agent** that plays many games it has never seen, using only
screenshots as input and keyboard or mouse as output. A single decision may take
at most 90 s, and the game keeps running while the agent thinks, so a faster agent
gets more actions in.

## Status

Early stage. `submission/agent.py` is still the organisers' sample agent (it opens
the start screen, then holds the right arrow key). The project's own agent has not
been written yet.

## Layout

| Path | Contents |
|---|---|
| `submission/agent.py` | Where the agent goes. The harness only calls `Agent.step(obs, tools) -> Action`. The docstring at the top of the file documents the full contract: observation, actions and time limits. |
| `gga/` | Local harness supplied by the competition: browser, game loop, protocol, scoring (`runner.py`, `game.py`, `protocol.py`, `scoring.py`, ...). |
| `kaggle_evaluation/` | Kaggle's evaluation gateway, which runs the agent inside the submission container. |
| `games.json` | The 4 public games (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`) with descriptions and reference scores. |
| `assets.sha256` | Hashes used to verify the game builds in `assets/`. |
| `dataset_provenance.json` | Source and harness version of the public dataset. |

`gga/`, `kaggle_evaluation/`, `games.json`, `assets.sha256` and `dataset_provenance.json`
come from the competition data, not from this project, and are subject to the
competition rules.

## Not in this repo

These directories are large and belong to the competition, so `.gitignore` excludes
them. Download them from the competition page on Kaggle and place them next to
`games.json`:

- `assets/`: web builds of the games. Check with `python -m gga.assets verify`.
- `kit/`: Chromium and pre-built packages for offline runs.

Third-party reference notebooks are not included either.

## Running locally

For development without a local GPU, use the
[Kaggle-first workflow](docs/kaggle-workflow.md). Build an uploadable notebook with:

```powershell
.\.venv\Scripts\python.exe scripts/build_kaggle_notebook.py
```

Kaggle runs the model and evaluates the submission. The instructions below are
for optional local browser runs.

Needs `fastapi`, `uvicorn` and `pillow`. Outside Kaggle you also need `playwright`
with its Chromium.

```
# one game, 1 minute
python -m gga.runner --game off_line --agent submission/agent.py --minutes 1

# every public game
python -m gga.runner --games all --agent submission/agent.py

# per-game scores of one run
python -m gga.scoring --run runs/<timestamp>_<agent>
```

Built-in agents for testing the loop include `random` and `idle` (see the `--agent`
help in `gga/runner.py`). Each run writes to `runs/`, including `steps.jsonl` with
`timings_s.agent`, `latency_frames` and `wall_latency_s` for every step. Local runs
are unscored: the local game builds lack the evaluation's fixes and fixed engine
seeds.

## Agent contract (summary)

- `Agent()` is created once, before the first game. Load the model in `__init__`.
- The same `Agent` plays every game in turn. When `obs.elapsed_s` drops back near 0 a
  new game has started, so clear all per-game state.
- The game runs at 20 frames per second, with a decision point every 4 frames
  (200 ms). A reply takes effect at the next decision point.
- Actions: `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`,
  `key_up`, `wait`, `sequence` (a timed program) and `skip`.
- A decision longer than 90 s ends the game. An exception in `step` plays `skip`.

## Planned design

1. A shared `Agent` class: detect a new game, reset state, call the parts below.
2. `ActorAgent`: look at the screen, return one action, built for speed.
3. `CoachAgent`: runs in the background, slower, writes notes for the Actor.
4. Controller (code written by the Coach, run every 0.2 s): add only if measurements
   show it is needed.

Measure `steps.jsonl` and latency first, then decide which layers are worth building.

## License

Code written for this project is under the MIT License (see `LICENSE`). The
competition harness and data follow the competition's rules and terms on Kaggle.
