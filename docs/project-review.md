# Project and benchmark review

Reviewed 2026-12-27. This is an initial architecture and environment review,
not a measured agent benchmark or a line-by-line audit of bundled third-party code.

## Current implementation

`submission/agent.py` is the organizer starter: Space, Enter, a center click,
then hold ArrowRight. It has game-boundary and browser-restart handling but no
visual policy, model backend, actor, coach, or learned controller.

The README's actor/coach/controller architecture is a proposal. The ignored local
reference notebook `gga-agent-0-429.ipynb` contains a separate implementation;
it is not imported by the submission. `.bob_nb_dump.txt` contains a text export.
Neither reference score claims nor model performance were independently verified.

## Execution paths

Local runs:

```text
gga.runner -> AgentSession / AgentWorker -> submission.Agent.step
           -> GatewayClient -> HTTP gateway -> Game -> GameBrowser -> Chromium
```

Kaggle evaluation:

```text
GGAGateway -> Hearth gRPC relay -> GGAInferenceServer -> Agent.step
           -> Game -> GameBrowser -> Chromium
           -> trusted score readers -> normalization -> submission rows
```

The local HTTP layer is a development adapter. Kaggle owns the browser, hidden
games, and score readers in a separate container. The inference server eagerly
loads one Agent before play. Its ordinary notebook run writes a placeholder
`submission.parquet`; that file does not demonstrate successful game play.

### Main modules

| Module | Responsibility |
|---|---|
| `gga/protocol.py` | API 1.3 observations, actions, schemas, validation |
| `gga/agent_worker.py` | Agent loading, process isolation, call deadlines |
| `gga/runner.py` | Multi-game local runs, logging, recordings, lifecycle |
| `gga/game.py` | Autonomous game driver, observation publication, action scheduling |
| `gga/browser.py` | Chromium, assets, screenshots, recovery |
| `gga/lockstep.py` | Virtual game clock and browser scheduling |
| `gga/inputs.py` | Input programs, replacement, held state, watchdog |
| `gga/spec.py`, `games.json` | Registry, viewport, brief, controls, references |
| `gga/state.py`, `gga/readers/` | Trusted score instrumentation; readers withheld here |
| `gga/scoring.py` | Normalization, summaries, paired comparisons |
| `kaggle_evaluation/core/` | Vendored relay, serialization, gateway base, telemetry |

## Contract details that affect design

- The game computes 20 frames per game second, with decision grid points every
  four frames (200 ms). It continues while inference runs.
- Responses apply at a later grid point. Slow rendering does not provide free
  thinking time: scheduling also accounts for elapsed wall time.
- Images describe the frame before inputs applied at that grid point; held state
  and action receipts describe the state after those inputs. Feedback attribution
  must respect this ordering.
- The observation includes the latest frame, four recent frames, up to eight
  intervening history frames, the brief, controls, held inputs, program, and receipt.
- Hidden games do not expose `game_id`, title, or genre. General policies must
  operate from pixels and the supplied description and controls.
- Every non-skip action replaces the remaining input program. `skip` preserves it;
  it does not release controls or renew the watchdog.
- A sequence permits up to 200 steps, with at most eight keys held. The ten-second
  duration bound applies per step; the final held state is released ten seconds
  after the program ends unless replaced.
- One Agent persists across games. Clear transient state on clock reset, including
  the equal-clock/empty-receipt boundary case; preserve useful general memory.
- Browser reloads and relaunches restart gameplay without resetting episode time.
- A decision exceeding 90 seconds ends that game in evaluation. Local runner
  behavior differs: it plays skips and discards the late result.

## Benchmark and local evaluation

Official competition: one offline agent plays 32 games, four public practice games
and 28 hidden games. The benchmark measures real-time adaptation and memory across
games. Each game normally receives ten minutes; scores are normalized to [0, 1]
and averaged. Consult Kaggle for the current leaderboard split and rules.

The local scoring implementation uses, for maximize metrics:

```text
clip((raw_best - floor) / (reference - floor), 0, 1)
```

The floor includes the configured idle baseline where present. Minimize metrics
use clipped reference/value. The supplied public registry is:

| Game | Genre | Metric | Reference | Viewport |
|---|---|---|---:|---|
| asteroid_capitalist | Action | dollars | 5760 | 1600 x 1000 |
| blarglike | Adventure | score | 902 (floor 1) | 1600 x 1000 |
| cavebots | Strategy | survival_seconds | 600 | 1600 x 900 |
| off_line | Racing | score | 781 | 640 x 640 |

`gga/readers/__init__.py` defines an empty READERS dictionary. Public local runs
therefore have no trusted scores, and original builds may differ from evaluation
fixes and engine seeds. A summary that substitutes zero for missing scores must
not be interpreted as measured zero agent performance.

For local development, measure valid-action rate, startup success, inference
latency percentiles, action latency in frames, render speed, recoveries, and
visible gameplay. Any screenshot-derived progress metric needs a separate label
as a proxy. Official performance needs scored Kaggle reruns.

## Reference notebook lessons

The reference combines a quantized model server, a fast one-image actor, a
background coach, menu probes, crop-coordinate mapping, optional generated
controllers, and scripted solvers for the four public games. Useful ideas include:

- Tag asynchronous results with a game epoch and reject stale replies.
- Let timed programs complete through `skip`, with a bounded commitment window.
- Attribute observed motion to the program that actually ran.
- Keep actor, planner, and controller timing and ownership explicit.
- Fall back when model serving or controller execution fails.

Notebook prose and implementation differ in places: for example, its introduction
mentions a 12-second coach age limit, while cell 13 sets COACH_STALE_S to 75.
Read executable settings before copying claims. Its public score includes sample
solvers and is not evidence of the general policy's hidden-game performance.

## Environment findings and checks

- Asset verification passed: `python -m gga.assets verify` matches assets.sha256.
- The existing virtual environment runs CPython 3.11 on Windows.
- fastapi, uvicorn, Pillow, playwright, torch, and transformers were absent from
  that environment when checked.
- The supplied kit includes Linux browser builds, Debian packages, and Linux
  wheels; it is not a ready-to-use Windows runtime.
- The runner uses Xvfb, POSIX process groups, and pass_fds. A Linux environment
  such as WSL2 or a container is the natural development target.
- The vendored serialization module uses Python 3.12 generic-function syntax at
  line 495; it cannot parse under this Python 3.11 environment.
- README examples mention `idle` and `random`, but their `agents/` package is not
  shipped. Use the submission file path until baselines are added.
- Starter actions loaded and passed protocol validation across four synthetic
  observations. This checks the interface only, not rendering or gameplay.
- No full browser episode or GPU benchmark was run, and dependencies were not installed.

## Suggested implementation order

1. Establish a reproducible Linux/Python 3.12+ development environment, matching
   the intended inference stack, and run a short starter episode with artifacts.
2. Record a baseline across all four public games for behavior and latency.
3. Implement the shared lifecycle, bounded memory, action validation, and backend
   interface, then add a general visual actor.
4. Add an asynchronous coach with epoch and age checks; measure actor contention.
5. Add fast controllers only where experiments demonstrate a benefit.
6. Compare one change at a time over repeated runs; validate generalization through
   scored submissions and permitted additional games, keeping public solvers'
   contribution separate from the general policy.

## Sources

- Local source and reference notebook in this workspace.
- https://www.kaggle.com/competitions/generalist-gaming-agent
- https://generalistgaming.org/competition/
- https://generalistgaming.org/benchmark/
- https://generalistgaming.org/faq/

Kaggle's main page returned no readable body during this review; indexed Kaggle
content and the organizer's public pages supplied the external overview. The
organizer pages use broader descriptions of the reference score; the local
normalization code and registry above are the precise source for this snapshot.
