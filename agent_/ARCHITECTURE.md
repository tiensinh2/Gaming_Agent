# Generalist gaming agent architecture

`agent_/` is the source of truth for our agent. The actor makes individual
decisions, the coach creates and revises controllers during play, and the
controller reacts to fresh frames while either model is thinking. We will build
and verify the layers locally, then package them into a Kaggle notebook for GPU
runs and scored evaluation.

The [detailed input and memory design](INPUT_AND_MEMORY.md) defines the game
record, model request and reply formats, memory layers, and implementation
checks. Use it when building the interfaces described below.
The [shared CPU perception design](PERCEPTION.md) defines the opt-in E0–E6
experiments, role-specific representations, view coordinate transforms and
coach-controlled configuration. Actor and coach reuse one frame-local cache.
The [memory layout](MEMORY.md) orders state by access frequency and defines
which data lives in CPU RAM or on the GPU.
The [offline model setup](MODEL_SETUP.md) defines selectable model profiles and
a read-only check of the Kaggle inputs for each experiment.

## `Agent.step(obs, tools)` in game order

```text
1. Enter the game
   obs.elapsed_s + obs.last_action -> episode / attempt -> working memory
   obs.info.description + obs.image -> premise, game type, goal, progress cues
   obs.info.controls + visible help -> bindings [{input, style, effect}]
   obs.image + obs.info.controls -> scene, Start button or start key
   game type + scene motion + bindings -> pace, actor mode, controller candidate
   setup actor reply -> profile + first_move -> game memory

2. Start the game
   Start candidate + latest image + tools -> validate -> Action
   next obs.last_action + later image -> menu transition -> playing

3. Play and learn
   current image + first_move + goal + relevant bindings -> actor -> Action
   proposed action + next receipt + post-effect frames -> observed response
   supported finding -> evidence cache -> relevant facts for later prompts

4. Write the controller during play
   accepted gameplay action + useful before/after frames -> controller readiness
   current mechanic -> starter prompt
   prompt + objective + controls + observed response -> coach -> controller rules
   valid rules + current scene -> active controller -> working memory

5. Continue or reset
   latest frame + fresh actor proposal / controller / fallback -> one Action
   reset or new scene -> invalidate stale proposals and controller state
   same game retry -> keep applicable facts; new game -> fresh game profile
```

For example, `info.controls: Press Space to start` becomes the model-facing
line `BIND Space|tap|start`. When the opening screen matches, the setup actor
returns `NEXT TAP Space`. A visible Play button can produce `NEXT CLICK 500 650`.
The compiler maps model image coordinates to viewport coordinates before
returning `Action`. The live actor uses the same commands, without `NEXT`.
`info.description` and the image supply evidence for game type and goal.
Observed gameplay can change the classification or confirm how a binding works.

## Runtime design

```mermaid
flowchart LR
    Harness[Game harness] -->|Observation and tools| Agent[Agent.step]
    Agent --> State[Episode state and action feedback]
    State --> Perception[Screen and frame history]
    Perception -.->|Snapshots| Actor[Visual actor]
    Perception -.->|Snapshots| Scheduler[Inference scheduler]
    Scheduler -.->|Write or revise| Coach[Background coach]
    Perception --> Controller[Real-time controller]
    Coach -.->|Timed advice| Actor
    Coach -.->|Proposed controller| Controller
    Actor -.->|First priority when fresh| Choose[Action selection]
    Controller -->|When actor has no usable action| Choose
    Choose --> Actions[Action compiler and validator]
    Actions -->|One Action| Harness
```

Only `Agent.step(obs, tools)` returns an action to the harness. Each call
updates state and checks completed model work. A fresh, valid actor decision
gets first priority. Otherwise, `step` runs the active controller on the latest
frame and uses its proposal if valid. It returns without waiting for either
model. The same policy runs when the game ID, title, and genre are absent.

| Planned file | Responsibility |
| --- | --- |
| `agent_/core.py` | Detect new episodes and reloads. Own the startup phase, game profile, evidence cache, and action receipts. |
| `agent_/actions.py` | Turn model proposals into harness actions. Map coordinates, validate against `gga.protocol`, and manage timed input programs. |
| `agent_/perception.py` | Existing image transport, JPEG passthrough, and viewport coordinate transform. |
| `agent_/shared_perception.py` | Decode once per frame; cache adaptive resolution, color, ROI and symbolic representations for both actor and coach. |
| `agent_/actor.py` | Propose an immediate action, such as starting a game, making a turn, or recovering from a screen change. |
| `agent_/backend.py` | Define the inference interface. Support a fake backend for local checks and an offline model backend for Kaggle. |
| `agent_/coach.py` | Analyze snapshots and feedback in the background. Create, revise, or retire controllers and send advice to the actor. |
| `agent_/controller.py` | Validate and run a controller specification against fresh visual features within a fixed per-step budget. |
| `agent_/agent.py` | Implement `Agent.step`, schedule model work, manage controller activation, and give the actor first priority. |

## Game entry and startup

1. **Initialize on the first observation.** Open a new gameplay generation,
   initialize the game profile and action history, and record the description,
   controls, viewport, and current screen. Read any visible help or instruction
   text. Identify whether the screen shows a menu, loading, or play already in
   progress. Use the brief and screenshots supplied by the harness as sources.
2. **Build a startup plan before sending Start.** The first actor request gets
   the game's background, objective, documented controls, and opening frames.
   In one structured reply it proposes a game profile, identifies the visible
   Start target or documented start key, and writes the first gameplay
   instruction for the actor. If visible help would materially change the
   plan, open it and read it before starting while the menu is stable. Store
   the profile and first instruction before dispatching the start action.
3. **Start once and check the transition.** Validate the click or key against
   the current screen and controls. Use the next observations to check both
   the action receipt and whether the game actually entered play. Retry from
   the current screen if the start attempt failed. If the game already started
   or starts on its own during setup, switch to live play with the profile
   available so far. Keep menu preparation bounded because the episode timer
   can continue while the menu is open.
4. **Let the actor take the first gameplay action.** Use the opening gameplay
   frames and startup plan to choose an action that advances play and helps
   reveal how a control works. Collect its receipt and subsequent frames. If
   the response is ambiguous, continue playing and use another useful action
   to gather evidence. The menu Start click does not count as gameplay.
5. **Give the coach a controller brief once there is enough evidence.** Send
   the objective, relevant controls, before and after frames, accepted action
   receipts, and a starter prompt matched to the observed mechanic. The actor
   keeps playing while the coach writes the first controller.

### Evidence and memory

Save facts from the supplied brief and directly observed screen evidence when
they are available. Keep inferred game type, pace, and input effects as
hypotheses until gameplay supports them. Store each verified finding with its
source and scope so later decisions can reuse it without rereading the opening
screens. For example, save that the Play button led to gameplay after an
accepted click and a matching screen transition. A moving scene alone does not
establish that a steering key worked. Verify input effects against the visible
response, using repeated evidence when motion could have another cause.

An in-memory cache keeps compact facts such as the objective, observed control
effects, menu transitions, and useful visual cues. Actor and coach receive
relevant facts and unresolved questions. Keep current positions, held inputs,
pixel targets, and pending model results in attempt state. On a reload, retain
applicable game facts and recheck screen-specific details. On a new game,
initialize a fresh profile. Revise or invalidate cached facts when new evidence
contradicts them or their scene no longer applies.

## Game state and action feedback

One `Agent` instance plays a series of games. Start a new episode when the
elapsed clock goes backwards, or when it repeats with an empty action receipt.
A `reload` or `relaunch` receipt starts a fresh gameplay attempt within the same
episode. Reset short-lived memory and advance a generation counter in both
cases so outstanding inference cannot affect a different game or attempt. Keep
the backend alive across games. Start with bounded per-game memory and add
cross-game learning only as a separately measured change.

On each step, distinguish the action the actor proposed, the action the gateway
accepted, and the inputs that were held during the interval shown on screen.
The screenshot at a decision point is drawn before its new inputs apply.
Use observation frames, action receipts, and held state to attribute feedback.
A refusal, dropped input, or harness fallback should never be recorded as a
successful execution. Keep a short recent history rather than retaining whole
observations.

## Actor and actions

Start with one screenshot, the brief and controls, and a short summary of what
just happened. Ask the actor for a compact action proposal using a fixed schema.
The first action set covers keyboard taps and holds, pointer clicks and moves,
release, and `skip`. Add short sequences for games that need multiple timed
inputs. Use a shared coordinate convention relative to the exact image shown to
the model. If we crop or resize an image, carry its transform through to the
action compiler so targets map back to the viewport.

Reuse the harness validator for keys, coordinates, and timing. The gateway can
still reject a valid proposal based on the state when it takes effect, so read
the receipt on the next step. A new action can replace a running program. While
waiting for an intentional sequence to finish, use `skip`; to stop holding
inputs, explicitly release them. Emit short holds with a release at the end
when the policy intends a bounded action.

## Controller creation and handoff

The coach writes the controller during the current game from its brief, recent
frames, and input feedback. Each new game starts without an installed
controller. The first version uses a declarative specification. The coach chooses
visual signals, combines them into rules, and binds those rules to actions. The
runtime provides bounded operations for regions, colors, blob centers, and
simple comparisons. A specification also defines when to run, when to yield,
and when to expire. This lets the coach create new behavior during an episode
using a small set of operations we can validate and time on CPU.

### Starter prompts for live controller writing

Choose the prompt by the mechanic we observe, since one game can shift between
different kinds of play. The game profile can suggest a prompt before Start.
Send the writing request only after an actor action has been accepted during
live play and subsequent frames show enough evidence for a useful feedback loop.
At minimum, we need a trackable visual signal, a relevant input with a plausible
observed effect, and a condition for handing control back. One action may be
enough. If the camera moves or objects change on their own, gather more evidence
before attributing the change to the input.

Each prompt starts with the current objective, known controls, what just
happened, and any unresolved assumptions. It asks the coach to write a bounded
controller with a visual signal, decision rule, input and duration, and yield
condition. If the evidence is insufficient, the coach returns the missing
observation or a suggested next probe for the actor.

| Observed mechanic | Starter instruction for the coach |
| --- | --- |
| Racing or continuous steering | Use recent frames to locate the vehicle and a stable path ahead. Explain how the observed steering input changes their relative positions. Write a short correction rule that yields when the path is lost. |
| Platforming or obstacle timing | Locate the player, landing surfaces, and approaching obstacles. Use the observed move or jump response to define when a short input is useful. Yield if the landing area or trajectory is unclear. |
| Pointer aiming or tracking | Identify a visually distinguishable target and verify how pointer movement or clicking affects play. Write a rule that updates the target from each fresh frame and yields when tracking becomes ambiguous. |
| Turn-based or grid interaction | Identify when the board is ready for the next input. Keep decisions with the actor unless the frames support a reliable repetitive task. If they do, write only that routine and yield after a meaningful board change. |
| Unknown or mixed mechanics | Describe the most useful missing evidence and suggest a small gameplay action for the actor. Reassess the prompt after seeing its result. |

Prompts describe what to look for. The controller's actual targets, rules,
and bindings come from the current game's frames and controls.

For example, in a racing game the coach might select a region ahead of the
vehicle, identify candidate track pixels, and define how to steer using their
offset from the vehicle. The controller recomputes that offset on every fresh
observation and applies a short steering input. A missing or ambiguous track
signal causes it to yield. The coach can revise the region or steering rule
while the current controller keeps driving. This is one example of a policy the
coach can assemble from the supplied frames and controls.

- **Install.** Check the specification against the allowed operations, its
  gameplay generation and source frame, and a short sample of recent frames.
  Swap it in at a decision boundary after validation. Keep the current
  controller running while a replacement is being prepared and it remains
  valid for the current scene.
- **Run.** A fresh, valid actor action takes precedence even when the controller
  is steering. Apply each actor result once. Reject it if its target, scene, or
  source frame is out of date. The controller takes the next available step
  using the latest frame and confirmed held inputs. If the actor explicitly
  commits a short sequence, preserve it until its commitment expires or the
  actor supersedes it. An actor response that yields control leaves the
  controller free to act immediately.
- **Recover.** Retire controllers on resets, expiry, relevant scene changes,
  or persistent tracking or action failures. When neither source has a usable
  action, finish a still-valid short program or release expired inputs. During
  startup, use a fresh actor proposal or a simple fallback until the coach has
  created the first controller.

## When to write or revise a controller

The agent schedules controller writing and revision alongside actor requests.
The coach runs in the background, using the time during gameplay when it can
make a useful change. Use these triggers to decide when to request work:

| Situation | Scheduler behavior |
| --- | --- |
| Menu or opening screen | Give the first inference slot to the actor's setup request. Record the profile and first instruction before issuing the validated start action. |
| First gameplay action is confirmed and evidence is sufficient | Send the matching starter prompt and evidence to the coach. If evidence is still weak, keep the actor playing and collect another observation before requesting a controller. |
| The installed controller is working | Keep it running and collect feedback. Give actor requests priority and leave coach capacity available for meaningful revisions. |
| Tracking confidence drops or progress stalls | Request a revision with the active controller version and recent failures. Keep it active while it is still applicable. If the scene invalidates it, yield to the actor and request a controller for the new scene. |
| A coach request is already running | Avoid creating a backlog. Keep the newest relevant evidence and recheck whether a follow-up is still needed when the request finishes. |

Use a cooldown and sustained evidence for routine revisions so one noisy
frame does not cause a rewrite. Resets and clear scene changes can invalidate
the controller immediately. Tie each revision to its gameplay generation and
the controller version it was based on, so a late revision cannot replace a
newer controller. Validate candidates off the decision path where practical
and install a replacement at a decision point.

## Latency and inference scheduling

The harness offers action points 200 ms apart. Transport and frame delivery
consume part of that interval. The 90-second decision limit is a failure
threshold. Aim for controller decisions to consistently reach the next grid
point. Measure controller processing time, action latency in frames, time to
the first usable controller, and how much of the episode it can control.

Use at most one outstanding request per model role. The actor and coach work
from bounded, immutable snapshots, and their results carry a gameplay
generation, source frame, and expiry. Drop results that have aged out or whose
scene no longer matches. Start with one shared inference backend and serialize
actor and coach requests. An actor queued behind an active coach job still waits
for that job to finish on a backend without preemption. An application timeout
does not free that slot unless the backend confirms cancellation or completion.
The controller runs on CPU and keeps reacting to frames during that wait.

- **Ordinary play.** Give the actor the next free inference slot whenever it
  has a pending request. While the controller handles repetitive play, request
  actor decisions less often. Use the resulting gaps for coach work with a
  specific goal.
- **No usable controller.** Keep the actor at its normal cadence when urgent
  inputs are needed. Once the coach has enough evidence to write a controller,
  reserve one short coach slot between actor calls at a suitable moment. A
  stable scene or a short input program that can safely finish is a good
  opportunity. This gives the coach a chance to install the first controller
  even when frequent actor calls would otherwise fill the queue. A reserved
  slot schedules inference only. A usable actor action still wins at dispatch.
- **Keep jobs small.** Give the coach a few relevant frames, a narrow task,
  and a short output budget. Ask for a targeted revision when the existing
  controller mostly works. If the backend can cancel in-flight requests, use
  that when an urgent actor request arrives or the scene changes. Otherwise
  finish the bounded job and give the actor the next slot. Coalesce repeated
  revision requests and apply a cooldown before allocating another coach slot.

Compare runs with the coach disabled and enabled. Track actor queue wait and
end-to-end action latency at the median and 95th percentile, the share of late
actor replies, and the time to the first working controller. Also track how much
play the controller covers and how often revisions restore control. If the coach
makes actor replies stale without improving controller coverage or recovery,
reduce its context, output budget, or request frequency. If actor latency is
healthy and controller creation is slow, grant earlier or more frequent coach
slots. Tune on Kaggle before considering concurrent inference on the same GPU.

## Build order and verification

| Layer | Verify before moving on |
| --- | --- |
| 1. Core and lifecycle | Synthetic observations cover first step, clock reset, equal-clock transition, reload, and rejected action. Check that startup stores the game profile before Start, that already active games can enter live play, and that verified facts and hypotheses remain distinct. |
| 2. Action compiler | Valid actions pass the real harness validator across viewport sizes. Invalid proposals degrade cleanly. A tap, a timed hold, and a release produce distinct input programs. |
| 3. Perception | Local fixtures verify that model coordinates still hit the intended target after resize or crop. Visual history stays bounded. |
| 4. Controller runtime | Run a hand-authored racing example on a series of frames. Verify steering changes as the track moves, loss of tracking triggers a handoff, and invalid rules fail validation. |
| 5. Actor, coach, and backend | Verify that a Start click alone never triggers controller writing, and that a confirmed gameplay action with sufficient evidence selects the matching coach prompt. With delayed fake replies, verify that the controller steers while models are busy, a fresh actor action overrides it, and stale results and superseded revisions are discarded. |
| 6. Notebook integration | Bundle `agent_/` alongside a thin `submission/agent.py` entry point. Check that the artifact matches the source. Use Kaggle to measure startup, controller latency and coverage, and score with and without coach-generated control. |

Keep the organizer starter as the pipeline baseline. On the local machine,
check lifecycle, validation, coordinate mapping, and failure handling with
synthetic observations or public frames. On Kaggle, record the artifact ID,
notebook version, submission ID,
runtime, and public score. Compare with the same model and settings where
possible. Public game behavior helps diagnose regressions. The
scored Kaggle rerun is the source for competition scores.
