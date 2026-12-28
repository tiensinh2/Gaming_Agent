# Detailed design for game inputs, prompts, and memory

Follow one game from the first observation to the end of the episode. Each
step describes what the agent receives, what it writes to memory, and what it
sends to the actor or coach.

Model prompts use short labeled lines. Model replies use a fixed command
grammar. Attach screenshots as vision inputs and keep request IDs, coordinate
transforms, tool schemas, and other runtime metadata in Python. The action
compiler converts parsed commands into the harness's `Action` objects.
See [MEMORY.md](MEMORY.md) for the access order, CPU and GPU ownership, and
what each layer keeps across resets.

## 1. Receive the first observation

```text
Agent.step(obs, tools)
  obs.elapsed_s + obs.last_action            -> episode, attempt
  obs.info.description + obs.info.controls   -> game_profile.brief
  obs.image + obs.frames + obs.history       -> frame_memory
  obs.frame + obs.info.remaining_s           -> working_memory.clock
  obs.held + obs.program + obs.program_left_s -> working_memory.inputs
  obs.info.width/height + tools              -> viewport and action limits
```

When `Agent.step(obs, tools)` sees the first observation, it opens a new episode
and attempt. It reads `info.description` and `info.controls` as the original
brief. The screenshot supplies the first view of the game. Title, genre, and
game ID are optional hints on public games. The same intake works when those
fields are absent.

The harness browser captures full-viewport JPEGs at quality 85 and device
scale factor 1. `obs.image` is already JPEG bytes, and `obs.info["width"]` and
`obs.info["height"]` describe the same viewport used by the action tools.
`obs.frames` has up to four recent `(elapsed_s, jpeg)` pairs and normally repeats
`obs.image` as its final entry. `obs.history` can add up to eight earlier frames
after the last observation. A late capture can reuse an earlier picture, so
different timestamps alone do not show that the screen changed.

Initialize three records:

- **Game profile.** Store the original brief, then leave fields for objective,
  progress cues, controls, game type, and startup plan. This profile belongs to
  the game and can survive a retry.
- **Frame memory.** Store the current image, its source frame, and its
  coordinate transform. Keep selected recent frames from `frames` and
  `history` as needed. Deduplicate `image` when it is also in `frames`.
  Start with a cap of 12 selected JPEGs and 4 MiB in the history cache. Keep the
  current image available for processing, and favor before-and-after evidence
  over near duplicates.
- **Working memory.** Record the scene, viewport, allowed tools, elapsed and
  remaining time, frame cadence, held inputs, running program, and last action
  receipt. This state belongs to the current attempt. Track meaningful scene
  changes with a revision counter so old suggestions can expire even within
  one attempt.

Store model requests alongside the episode, attempt, scene revision, source
frame, and expiry. The runtime checks those fields when a reply returns. They
do not need to be printed in the prompt or echoed by the model.

## 2. Classify the game before pressing Start

```text
game_profile.brief.description + opening image
  -> profile.premise, profile.game_type, profile.goal, profile.progress
game_profile.brief.controls + visible help
  -> profile.bindings[] = {input, style, effect}
opening image + profile.bindings
  -> SCENE + NEXT command
profile.game_type + scene motion + profile.bindings
  -> profile.mechanics, profile.pace, profile.actor, profile.controller
profile.goal + likely mechanic + controls
  -> profile.first_move
setup reply -> parse profile records -> store profile -> validate NEXT
```

The first actor request is a **setup request**. Send the opening image, game
brief, controls, and visible help. The actor first identifies whether the
screen is loading, showing a menu or help, already playing, ended, or unknown.
If a visible help panel would clarify a consequential control, inspect it
while the menu is stable and within the setup time budget.

Write the profile in this order:

1. **Premise and goal.** Summarize the setting and player role. Record what
   advances the objective and any visible progress, win, or loss cues.
2. **Controls.** Record exact bindings, their stated effects, and any tap, hold,
   click, or hover requirements. Preserve constraints that change a decision.
3. **Mechanic and pace.** Choose up to two likely mechanics, such as steering,
   aiming, platforming, grid movement, or building. Classify play as continuous,
   discrete, mixed, or unknown. Treat this as provisional until gameplay.
4. **Actor mode and controller candidate.** Start in fast mode for frequent
   decisions with short freshness windows, or normal mode when there is time
   for deliberate moves. Flag a controller candidate and what it would need
   to track. The coach does its first controller writing later, from live play.
5. **Start and first move.** Identify the current Start target or documented
   start key and the expected transition. Write one short instruction for
   entering live play and gathering useful evidence.

For example, Asteroid Capitalist starts with a brief about earning money from
enemy kills, using movement keys, mouse aim, and optional held fire. Look for
Play and tentatively choose a fast actor. In Blarglike, record that one arrow
tap moves one tile, animation can swallow the next press, and wall bumps cost
battery. Its documented start accepts any key, and the first probe should be a
tap toward an open tile. In Cavebots, locate PLAY and record the separate
digging, movement, building, and camera controls. Start with deliberate actor
decisions and observe a valid dig before considering a repetitive routine. In
Off Line, record Space to start and arrow keys to steer, classify it as likely
continuous, and prepare to observe a short steering correction relative to the
green track. These are readings of the public briefs and initial hypotheses
about policy. The same fields can be filled from an unfamiliar game's brief.

Send `BRIEF <description>` and `CONTROLS <controls>` with one opening image
and an optional help crop. An illustrative setup reply for Off Line:

```text
SCENE menu
GAME racing
MECH steering
PACE continuous
GOAL Stay on the green line
PROGRESS Time on line
BIND Space|tap|start or restart
BIND Arrow keys|unknown|steer
MODE fast
CTRL candidate
FIRST Locate the player and track, then test a short steering input
NEXT TAP Space
```

Each line starts with a known label and a space. Free text stays on one line.
`BIND` is repeatable and uses two `|` separators for input, style, and effect.
`NEXT` uses the action grammar below and is optional when the scene needs a
clearer view or more help. Keep the premise from the brief and add a `PREMISE`
line only when the screen clarifies the player's role. Omit unknown optional
fields. Keep valid profile entries if `NEXT` fails validation. Start with a
**256-token setup reply cap** and adjust it if a complex control list gets cut.

## 3. Press Start and confirm the transition

```text
profile stored + next_action + fresh menu + tools
  -> validated Action -> pending menu action
next obs.last_action + screen after the action
  -> expected menu-to-play transition observed -> scene = playing
```

For a visible button, the model can propose `NEXT CLICK 500 650`. These example
coordinates are in the 0–999 grid of the input image. The compiler converts
them to viewport pixels. For a documented start key, the model can propose
`NEXT TAP Space`.

Save the profile and first gameplay instruction before issuing the Start
action. Check that the actor's target still matches the current menu and that
the action fits the harness schema and viewport. Send the action once. Use the
next receipt to see whether it was accepted, then use the screen to confirm
that play actually began. An accepted click by itself only means the harness
applied the click.

If the screen remains in the menu, choose a new attempt based on the current
screen or documented start key. If the game begins on its own or arrives
already playing, proceed with the information gathered so far. Keep setup
bounded because the episode clock can continue while the menu is open. The
Start action is recorded as a menu transition rather than a gameplay probe.

## 4. Take the first gameplay action

```text
current frame + profile.goal + relevant bindings + profile.first_move
  -> compact actor prompt -> one command or YIELD
fresh actor action + tools -> validated Action -> pending gameplay action
```

Once live play is visible, the actor rechecks the scene and applies or adjusts
the first instruction. Choose a useful gameplay action that also tests a
control when possible. For racing, that could be a short correction while the
vehicle and track are both visible. The goal is to advance play and leave a
clear before-and-after observation for the next decision.

Put stable role instructions and the command grammar first so a backend can
reuse an identical prefix if it supports caching. Build the changing part of
the prompt from a few lines and the current image. For example:

```text
GOAL Stay on green line
KEYS ArrowLeft/ArrowRight steer
LAST Right tap increased track offset
```

Add `HELD`, `TIME`, or coach advice only when it matters. Use
`perception.prepare_observation(obs)` for one current image on the fast path.
It reads the viewport from the harness and reuses a JPEG within the 640-pixel budget or resizes
larger frames on the CPU. Use a higher `long_edge` for setup or small HUD text,
or pass a confirmed gameplay `crop`. The view's `content_item()` is ready for
the request and `to_viewport(x, y)` maps a model target back to the original
screen. Keep the original frame available for controller and evidence work.
Add an earlier frame for the normal actor only when it changes the decision.
Start with a **32-token reply cap** for a single command in either actor mode.
Measure that cap against the chosen tokenizer before introducing longer action
programs.

A live actor replies with one line, such as `TAP ArrowLeft 100`. The initial
command grammar is:

```text
TAP <key> [ms]
HOLD <ms> <key> [key ...]
CLICK <x> <y> [left|right|middle]
MOVE <x> <y>
RELEASE
KEEP
YIELD
```

Brackets denote optional arguments. `TAP` uses the harness default if no
duration is supplied. `HOLD` is a bounded key hold. `RELEASE` releases inputs,
`KEEP` preserves the current harness program, and `YIELD` lets the controller
act. Pointer coordinates are integers from 0 to 999 relative to the image the
model saw. Parse exact command names and argument shapes, apply the saved
coordinate transform, and validate the resulting action with the harness.
A stale or malformed reply yields to the controller or fallback.

## 5. Observe the result and update the evidence cache

```text
pending gameplay action + obs.last_action.ok + obs.last_action.frame
  -> action receipt {input, accepted, effect_frame}
accepted receipt + later frames + confirmed held inputs
  -> observed response -> evidence_cache[] = {topic, claim, status, source, scope}
relevant evidence_cache entries + current scene -> later actor or coach input
```

The next screenshot can describe the instant before new inputs took effect,
even when the receipt already says what was applied. Use the receipt's effect
frame, confirmed held state, and subsequent images to identify which action
could explain the change. A refusal, dropped input, or fallback never proves
a control worked. Keep up to 16 recent action summaries in working memory,
with the intended action, actual receipt, and outcome when known.

As we learn, add small records to the **game profile and evidence cache**.
Each record carries a topic, claim, source, scope, status, and supporting frame
or action reference. Use three statuses:

1. **Declared** for information supplied in the brief.
2. **Hypothesis** for conclusions that still need evidence, such as how long a
   direction key needs to be held.
3. **Observed** for direct screen evidence or a control effect backed by the
   receipt and visible response. Gather a second observation when camera
   motion or another event could explain the same result.

The model can suggest a finding. The runtime checks its evidence references
and scope before updating memory. Merge repeated claims and revise or retire
contradicted ones. Keep up to 32 active learned facts and hypotheses alongside
the original brief and profile. Save concise evidence summaries so evicting a
JPEG leaves its provenance intact. Live prompts retrieve the relevant facts,
latest failure, and one useful open question when available.

## 6. Give the coach enough information to write a controller

```text
accepted gameplay receipt + before/after frames + trackable signal
  -> controller readiness
profile.mechanics -> starter prompt
starter prompt + goal + relevant bindings + observed response
  -> coach request -> WRITE / REVISE records, NEED, KEEP, or RETIRE
valid controller + current attempt and scene -> working_memory.controller
```

After an actor action has been accepted in live play, check whether the frames
show a trackable signal, a relevant input with a plausible observed effect,
and a condition for handing control back. One action can supply enough
evidence. If it does not, the actor keeps playing and gathers another useful
observation. A menu click never meets this requirement.

Choose a starter prompt by the observed mechanic. In racing, ask the coach
to find the track signal and relate steering to vehicle-to-track offset. In
platforming, ask it to account for timing and visible landing areas. In
aiming, ask it to identify and track a distinct target. In turn-based play,
keep choices with the actor and ask the coach for a controller only if a
repeatable operation is visible. For mixed or unknown play, collect the
missing evidence before choosing a narrower prompt.

Send compact lines for the objective, relevant keys, and action outcome.
Attach two evidence frames, plus the current image if it shows a different
state. For a revision, add the active controller summary and observed failure.
Start with a **384-token coach reply cap** for a small specification or patch.
An example reply when the evidence is weak:

```text
NEED Compare track offset before and after one short steering input
```

A written controller starts with `WRITE` or `REVISE`, followed by `SIGNAL`
lines for visual measurements, `RULE` lines for conditions and allowed
commands, and a `YIELD_IF` line for lost tracking or a changed scene. The
controller runtime defines the exact operations it accepts. `KEEP` and `RETIRE`
are standalone coach directives. Attach the generation, source evidence, base
version, and expiry in Python. Validate the specification and try it on recent
frames before activating it. Keep a still-valid controller running if a
replacement fails validation.

## 7. Continue playing, monitor the controller, and revise when needed

```text
fresh valid actor proposal -> Action
otherwise current frame + active controller + held inputs -> controller Action
otherwise valid program / expired inputs -> preserve or release -> Action
controller tracking loss + recent receipts -> coach revision request
```

At each decision point, update the latest frame and receipts, then check for
completed model work. A fresh, valid actor action wins. If the actor yields
or is still thinking, the active controller may act on the newest frame. If
neither has a usable action, preserve a still-valid short program or release
expired inputs. The actor and coach use a shared budget. Schedule short coach
work when the controller is keeping up, or reserve a short slot when evidence
supports writing the first controller. Keep the actor's next eligible inference
slot available for urgent decisions.

Use **strategy memory** for one active plan, the reason behind the current
controller, and up to six tactic summaries describing what helped or stalled.
The plan is scoped to the scene where it applies. Request a controller revision
for sustained tracking loss, stalled progress, or a changed mechanic. Pass a
compact description of the issue and the evidence, then check that the reply
still applies to the active attempt and controller version.

Measure input and output tokens with the chosen tokenizer after applying the
chat template. Track visual tokens, parse failures, output truncation, queue
wait, and action age separately. Compare full requests with equivalent
content to see how much the compact format saves. Remove redundant history
and low-priority notes first when a prompt grows. Preserve the goal and any
control constraints that change the action.

## 8. Handle a restart or move to the next game

```text
reload / restart within game -> clear attempt state -> retain applicable game facts
next game                    -> new episode and game profile -> first observation
```

When gameplay restarts, invalidate pending requests from the old attempt, drop
the active controller, and rebuild working and frame memory. Keep the original
brief and applicable observed game facts. Recheck specific targets and scene
conditions before reusing a tactic. When the next game arrives, open a fresh
game profile and run the startup sequence again.

**Session memory** is a future experiment for compact lessons that transfer
between games, such as a reliable way to test whether a direction key moves
one tile per tap. Keep it disabled for the first baseline. When we test it,
admit only supported, general lessons and leave game-specific locations and
bindings in their original game record.

## 9. Build and verify in the same order

1. **Intake and setup.** Build `core.py` to accept observations, initialize the
   profile, and manage game and attempt boundaries. Use the four public briefs
   and an anonymous fixture to check that a profile is stored before Start and
   that an already active game enters live play.
2. **Startup action and live actor.** Build compact request and reply formats
   and validate actions through the harness. Check crop coordinate mapping,
   malformed replies, and useful profiles whose proposed Start action is
   invalid.
3. **Evidence and memory.** Verify that receipts and later frames are attributed
   correctly, refused inputs never become observed effects, and reloads retain
   durable facts while clearing stale actions.
4. **Coach handoff and controller.** Confirm that a Start click alone never
   starts writing. A live action with enough evidence selects the appropriate
   prompt. A delayed or invalid revision leaves the current valid controller
   active, and a fresh actor action takes precedence.
5. **Kaggle evaluation.** Package the verified layers and measure tokens by
   role, actor queue time, action latency, controller activation time, and
   score. Compare startup-only memory with verified game memory using the
   same model and settings.
