# Agent memory from most to least frequently used

Keep game memory in CPU RAM. The actor and coach get small snapshots of that
memory when they need to think. GPU memory holds the model and the data it
needs to process those snapshots. The CPU controller can steer from the latest
frame and its local state while the GPU is busy.

## CPU RAM. What the agent remembers

### 1. Current step and active state

**Read every `Agent.step`.** Keep the current image and its transform, frame
number, scene, held inputs, running input program, latest receipt, and active
controller. Keep the active instruction or a short reference to it here as well.
The controller reads only the latest visual features, relevant state, and its
rules. The action selector checks for a fresh actor proposal before it uses the
controller.

```text
obs.image + obs.frame     -> current frame and features
obs.held + obs.program    -> current input state
obs.last_action           -> latest receipt and effect frame
valid actor proposal      -> first choice for this step
otherwise active rules    -> controller proposal from current frame
```

Replace the current frame and input state on each observation. Clear pending
proposals, scene-specific targets, and the active controller on an attempt reset
or when a scene change makes them inapplicable. Store small request descriptors
here. The inference workers receive bounded snapshots with their own frame
references, so they never read mutable live state.

### 2. Recent frames and action history

**Update on each observation. Read when movement or feedback matters.** Keep a
short ring of selected JPEGs and action records. Each action record ties a
proposed input to its receipt, effect frame, and any later observed result.
Select before-and-after frames when the coach needs to understand what an input
did. The actor usually needs only the current frame and the latest relevant
outcome.

```text
pending action + receipt -> what the harness applied and when
effect frame + later image -> candidate visual outcome
candidate outcome + supporting evidence -> observed game fact
```

Start with up to 12 selected JPEGs within 4 MiB of history and up to 16 action
summaries. Share frame bytes by reference between the current view and history.
Bound separately the amount held by active actor and coach snapshots, since
an in-flight request can keep a frame alive after history evicts it. Evict
duplicates and older images first. Retain the compact evidence summary when
its image leaves the ring. Clear attempt history on a restart.

### 3. Game profile and evidence cache

**Read at setup and when building model prompts. Update when we learn something.**
Keep the brief, objective, known bindings, game type and pace, confirmed menu
transitions, observed control effects, and stable visual cues. Label each claim
`declared`, `hypothesis`, or `observed`, with its source and scope. The prompt
builder selects the facts relevant to this action or controller. It can copy
an often-used fact into the active instruction without creating a second fact
record.

```text
brief controls                      -> declared: arrows steer
first accepted Left + visible turn  -> observed: a short Left tap changes heading
observed steering fact + current view -> actor KEYS line or coach evidence
```

Start with the original brief and compact profile plus up to 32 learned facts
and hypotheses. On a retry, keep applicable facts and recheck anything scoped
to a prior level or screen. On a different game, create a fresh profile.

### 4. Strategy and controller history

**Read when planning, recovering, or revising a controller.** Store one active
plan and up to six short summaries of tactics, controller changes, and why they
helped or failed. Project only the next instruction into the hot state and
reuse it until the scene or plan changes. Keep version, source generation, and
applicable scene with each controller summary. The active controller itself is
in layer 1 because it can run on every step.

```text
controller loses track + recent frames + relevant facts
  -> retrieve current plan and last controller summary
  -> coach revises rule -> validate -> replace active controller
```

Carry forward summaries that remain relevant after a same-game retry. Validate
any controller generated for the new attempt with current evidence before it
can take input again.

### 5. Session lessons across games

**Read occasionally at setup or when an earlier lesson matches the current
mechanic.** Keep this disabled for the first baseline. A later experiment can
store a small collection of general lessons supported by gameplay, such as how
to test whether grid movement requires one tap per tile. Game-specific keys,
coordinates, controller rules, and current scores stay scoped to their game.
Start by keeping session lessons in CPU RAM for the lifetime of the run.

## GPU VRAM. What inference holds

1. **Model weights.** Load them once for the run. Keep the same backend available
   across games. When the actor and coach use one model, schedule their requests
   through that shared backend.
2. **Active request data.** Transfer the selected images and prompt to the
   backend. Allocate image tensors, intermediate model data, and the request's
   attention key/value cache on the GPU as the backend needs them. Reclaim
   request capacity when the backend finishes or confirms cancellation. Timing
   out in Python can leave an in-flight GPU request running.
3. **Optional reusable prefix cache.** If the backend supports it, allow a bounded
   cache for identical prompt prefixes, such as the role instructions and
   action grammar. Measure hit rate, saved time, and VRAM use before expanding
   it. The runtime still sends the current prompt with relevant game facts and
   frames. An inference cache eviction should only affect compute time.

```text
CPU profile + latest frame + selected history -> small inference snapshot
snapshot -> GPU model -> actor command or coach proposal
reply -> CPU scope and evidence checks -> action, controller update, or fact
```

Keep the frame archive and game records in CPU RAM. Stage only images selected
for the active request on the GPU. Reusing image embeddings is a later option
if the selected backend supports correct reuse and profiling shows enough
benefit to justify the VRAM. CPU memory remains the source for deciding what
was observed, what still applies, and which action goes to the harness.

## Implementation and checks

1. Build CPU layers 1–3 first. Use synthetic observations to verify receipt
   attribution, memory caps, and the boundary between attempt and game state.
2. Add prompt projection and layer 4 when wiring the models and controller.
   Verify that a delayed coach sees a stable snapshot, that new scene state
   supersedes old advice, and that control continues without a GPU response.
3. On Kaggle, measure CPU history and snapshots, peak VRAM, actor queue delay,
   and time per controller step. Enable prefix caching or session lessons as
   separate experiments so their effect on latency and score can be measured.
