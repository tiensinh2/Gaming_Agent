# Shared CPU perception — actor and coach

Goal: reduce actual image tokens and GPU prefill latency without training,
fine-tuning or a second perception model. The agent should reuse one decoded
frame for both roles, not run two separate image pipelines. The CPU can work
while a prior GPU request is in flight; preprocessing required by the next
request is still on its critical path. The harness grid is 200 ms, but the
next-grid arrival deadline is tighter once transport is included.

## API

`shared_perception.py` extends the existing `perception.py` interface without
changing `prepare_observation`, JPEG passthrough or the organizer starter.
It requires only Pillow and NumPy (both imported successfully in an offline
Kaggle CPU notebook). OpenCV is available there and remains a candidate for
faster/custom region operations; this implementation does not require it.

```python
from agent_.shared_perception import (
    SharedFrame, ACTOR_POLICY, COACH_POLICY, PerceptionPolicy,
)

frame = SharedFrame(obs.image, (obs.info["width"], obs.info["height"]))
actor = frame.represent(ACTOR_POLICY, timings=actor_record)
# Ask for the coach representation only when a coach request is scheduled.
coach = frame.represent(COACH_POLICY, timings=coach_record)
actor_content = actor.content_items()
coach_content = coach.content_items()
# A crop-relative action must identify its source view.
x, y = actor.to_viewport(view_id=0, x=500, y=500)
```

The candidate actor overview is 320 px long edge, the coach 640 px. These are
experimental starting points, not validated defaults for gameplay. A policy may
select adaptive edges, grayscale/palette16/binary, bounded static or automatic
ROIs, or up to eight visual grid cells as symbolic text. All operations are CPU.
A full RGB frame already within the image budget preserves the original JPEG.
The shared frame lazily decodes at most once and caches identical encoded
views and representations; different image sizes still require separate
resizing/encoding. Locks protect the frame cache, so prepare urgent actor views
before optional coach work. Keep a single latest-frame slot; do not accumulate
frames or schedule coach work on every observation.

## Experiments

| Variant | Representation |
| --- | --- |
| E0 | Original JPEG (up to the 4096 px safety cap) |
| E1 | 640 px overview |
| E2 | 320 px overview |
| E3 | 160 px overview |
| E4 | 320 px overview + up to two automatic ROIs |
| E5 | Symbolic-only visual grid; ablation, not a safe default |
| E6 | 320 px overview + up to two ROIs + symbolic grid |

Use `experiment_policy("E2")` to select variants. Test color and adaptive
resolution independently with e.g.
`PerceptionPolicy(long_edge=640, adaptive_edges=(160,320,640), color="gray")`.
The edge-density adaptive heuristic and ROI tile scores are intentionally
simple. ROI proposals combine edge intensity and optional inter-frame
grayscale difference; they do not recognize the player, HUD, obstacles or
enemies. A static ROI can be chosen explicitly by the coach. The symbolic grid
contains ranked visual cells (location, intensity and motion), not a verified
occupancy grid or scene graph. In new or ambiguous scenes keep a global RGB
overview, and return to a fuller view if reduced evidence is inadequate.
Grayscale/palette simplification alone does not reduce visual token count at
the same model input dimensions. Additional crops may increase visual tokens.

## Scheduling and policy update contract

- Snapshot the current frame and immutable policy when scheduling each model.
- Prefer the actor on the latency-sensitive path. Coach revisions may suggest
  long-edge bounds, color, ROI or symbolic use; validate via PerceptionPolicy
  and viewport bounds, then install at a decision boundary only if they match
  the current episode/attempt generation and scene.
- Retain exact ImageView transforms for the action compiler. When presenting
  multiple views, the action schema must identify the view; symbolic-only
  representations cannot support view-relative pointer actions.
- If motion features are requested, pass the previous frame's bounded
  `grayscale_grid()` to the next SharedFrame; discard it on resets/reloads or
  scene changes. Do not decode every historical frame.
- If a request fails or has stale policy/coordinates, fall back to a current
  global image or the existing controller. No extra model or training.

## Measurements before enabling

Record CPU perception and decode time, total encoded bytes, image count/pixels
and symbolic cell count using the existing Profiler timing dict. Record actual
visual tokens using the chosen processor/backend, total prompt tokens and
GPU prefill/actor end-to-end latency, action-grid misses and gameplay quality.
Pixels and byte counts are proxies, not tokens. Compare E0–E6 at fixed model,
prompt, output budget, and gameplay evidence; report P50/P95. The CPU notebook
`kiethe/gga-offline-library-check` measured 1280x720 JPEG decode/encode at
10.847/8.097 ms P50 and resize/grayscale at 0.553/0.472 ms, on a synthetic
image using OpenCV. Those results are not measurements of this Pillow module
or the GPU competition runtime.

Run local checks: `python -m unittest discover -s tests -v`.
Actor/coach runtime and packaging into the real submission remain pending
as described in ARCHITECTURE.md; the organizer starter stays unchanged.
