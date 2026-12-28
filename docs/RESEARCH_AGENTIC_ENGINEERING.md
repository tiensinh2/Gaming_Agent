# GGA — Training-Free Agentic Engineering

Status: research proposal, 2026-12-29. Not an implemented architecture or measured result.

## Objective and hard constraints

Build a single generalist gaming agent for unseen Kaggle GGA games. Minimize end-to-end decision latency while preserving game score and generalization. Game time advances during inference.

- Inference only: no training, fine-tuning, LoRA, distillation, RL, learned tokenizers or trained action heads.
- Keep pretrained weights and tokenizer intact.
- Use only competition-permitted observations and actions; no hidden game state or game internals.
- Frame similarity detection is not a primary solution: frame accumulation already exists and processing time is the bottleneck according to the project owner. Reconcile with local code.
- Avoid overfitting or hardcoding the four sample games.
- Include preprocessing, synchronization, perception, prefill, decoding, scheduling and execution in latency.

## Architecture integration

Remote README describes Agent (lifecycle/reset), ActorAgent (fast observation-to-action), CoachAgent (background reasoning) and optional Controller (Coach-generated logic). Reuse these boundaries rather than create competing frameworks. README still describes submission/agent.py as the starter agent; Codex must reconcile with current local implementation. Model/backend and measured bottlenecks remain unknown to ChatGPT.

    Allowed observations -> Observation compiler -> Actor -> Action executor
                                   |                 ^
                                   v                 |
                              Runtime state <---- Coach / policy compiler

Actor owns the critical path. Coach may understand rules, plan or compile bounded policies, but must not block Actor or monopolize compute. Controller is optional and justified by profiling. Reset game-specific state between games.

README states 20 FPS, decision grid every four frames (200 ms), 90-second timeout, and Agent.step(obs, tools) -> Action. Verify exact harness semantics and current competition rules before implementation. Do not assume background threads can send independent actions.

## A. Observation engineering

Redesign what the model sees, not merely how many frames it sees.

1. Inspect actual frame transport and representation. Distinguish image byte decoding (JPEG/PNG if applicable) from visual tokenization. Profile decoding, resize, color conversion, copying, CPU/GPU transfer and vision encoding separately. Avoid redundant decode/re-encode, PIL conversions and transfers where supported.
2. Establish RGB baseline at supported resolutions; measure actual processor token counts.
3. Compare low-resolution global view + selected high-resolution ROI/HUD crops against a visual atlas packing global thumbnail and informative regions into one image. Preserve coordinate transforms and global layout. Actual token savings depend on the processor.
4. Explore cheap classical CV primitives (template matching, connected components, geometry, motion estimation, tracking) and object-centric state: IDs, positions, velocity, relative distances, obstacles and UI events with confidence.
5. Explore semantic overlays and spatial quantization if these improve frozen-model grounding.
6. Explore training-free visual token pruning/merging only when compatible with the exact model, positional encoding and backend. Include selection overhead.

Maintain RGB fallback for unknown or ambiguous scenes. Do not assume universal reliable pixel-to-state extraction. Edge maps or segmentation masks do not automatically reduce visual tokens at identical resolution. Do not serialize raw pixels as text. Preserve temporal information required for action. Any observation compiler must pay for itself in end-to-end latency and score.

## B. Language engineering: tokenizer-aware gaming DSL

Create a compact domain-specific interface using existing pretrained vocabulary, without replacing tokenizer or updating embeddings.

Illustrative state:

    SELF 12 8
    THREAT 18 8 -2 0
    GOAL 40 8

Illustrative output: JUMP R

- Measure actual tokens with the real chat template, whitespace and delimiters; short character strings are not necessarily short token sequences.
- Prefer semantically familiar existing single-token instructions when reliable. Compare zero-shot and minimal in-context examples.
- Use compact action labels or IDs, mapped to legal API actions including parameterized mouse coordinates, key durations and combinations.
- Compare grammar-constrained decoding, whitelist and direct finite-action logits selection. Avoid verbose reasoning in the fast Actor loop.
- If backend permits, investigate restricted LM head projection using selected existing vocabulary rows. Masking full logits after projection does not save projection compute. Projection-only savings are not overall speedup.
- Preserve fallback for unseen or parameterized actions. Validate parser, legal actions, token boundaries and termination.

Benchmark output tokens, validity, TTFT, latency and game score. DSL is useful only if the frozen model understands it accurately with low context overhead.

## C. Execution engineering: cache decision logic

Investigate Coach-generated declarative policies, finite-state machines or behavior trees rather than repeated low-level VLM decisions.

Illustrative pseudocode:

    IF danger_near JUMP
    ELIF target_visible MOVE target
    ELSE EXPLORE

Each predicate must correspond to a reliable available observation. Each action must map to the permitted API. Runtime holds goals, counters, entity identities and termination conditions outside context.

Provide validated perception and execution primitives, bounded interpreter, timeouts, interruption, stale-plan detection, failure recovery and Actor/RGB fallback. Do not execute arbitrary generated Python. Replan when policy fails or state meaningfully changes. Avoid uninterruptible long macros. Verify sequence/hold/skip semantics and key release/reset.

Cache decision logic, not only KV. Evaluate Coach synthesis overhead and GPU contention against reductions in Actor calls. Controller must not be a prerequisite for baseline.

## D. Context engineering

- Stable game rules, controls and output contract as a prefix; use actual prefix KV caching when supported.
- Bounded dynamic state: recent relevant observations, last actions and uncertainty; avoid accumulating full conversation/reasoning history.
- Externalize game knowledge, memory and executable strategy into runtime.
- Coach provides concise structured updates; Actor receives only relevant context.
- Distinguish prefix KV caching, vision embedding caching and executable policy reuse. Cache hits do not eliminate all attention or vision costs. Exact embedding reuse must respect actual inputs.

## Provisional experiment roadmap

P0: Profile current Actor/model/backend, inspect frame path, establish end-to-end baseline and score. Compare minimal-copy decode/preprocessing with current pipeline.

P0: Compare current output with tokenizer-aware compact action labels, constrained actions and direct logits selection where feasible.

P1: Compare RGB resolution sweep, global+ROI/atlas, and cheap state augmentation. Include processing overhead and spatial/temporal failure cases.

P1: Prototype bounded Coach-generated policy; compare Actor-only versus Actor+Controller, including contention, recovery and effective action rate.

P2: Model-specific training-free visual pruning, restricted projection, KV/cache/kernel optimization only after profiling identifies bottlenecks.

Record text/visual/cached/uncached tokens, output tokens, image decoding/resize/copy/vision/prefill/autoregressive decoding timings, TTFT, end-to-end P50/P95/P99, latency_frames, wall_latency_s, timings_s.agent, effective actions/minute, peak VRAM, parser errors, stale plans, game score and per-game variance. Existing steps.jsonl provides some timing metrics. Use appropriate GPU timing without excessive synchronization in production. Separate cold and warm runs; use matched seeds and repeated runs when possible. Distinguish local scores from official leaderboard results. No claimed speedups before measurement.

## Codex integration instructions

1. Inspect current workspace, uncommitted work, AGENTS.md if present, model/backend, experiment history, submission/agent.py, gga/runner.py, gga/protocol.py and scoring code.
2. Compare proposal against current implementation; classify each idea as implemented, partial, incompatible or genuinely new.
3. Verify actual API, competition rules, resource/runtime limits and permitted observation/action semantics.
4. Identify actual latency bottlenecks. Rank experiments by expected latency/score tradeoff, generalization risk and implementation effort.
5. Challenge hypotheses; preserve working code and past results. This proposal does not authorize production code changes or training.
6. Report current architecture versus proposed architecture, overlap, feasibility concerns, top three experiments, affected files, missing evidence and concise handoff for ChatGPT.
7. Update roadmap only where justified; separate verified results from assumptions and research hypotheses.

Repository is the shared source of truth between Codex implementation and ChatGPT research. Do not implement every idea merely because it appears here.
