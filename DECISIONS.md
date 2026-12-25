# Architecture Decision Record (DECISIONS)

All 17 architectural decisions (`ADR-01` through `ADR-17`) settled through four rounds of structured design review (`/grill-me`) on **2026-12-23**. No implementation work should violate these locked invariants unless a documented **Revisit Trigger** fires.

## Decision Summary Matrix

| ID | Topic | Locked Choice |
| :--- | :--- | :--- |
| **ADR-01** | Project Positioning | Plugin-first engineering quality + pluggable compact benchmark (`3–5` orthogonal arms) |
| **ADR-02** | Memory Content Scope | Quantified action telemetry mainline (absorbing minimal state versioning, not full 4D scene graphs) |
| **ADR-03** | Read Path & KV-Cache Contract | Hybrid two-stage read: bounded startup summary (`H_0`) + read-only sandbox helpers |
| **ADR-04** | Entity Identity Architecture | Dual-mode `EntityResolver` (`oracle` upper-bound mode + `perception` / noisy mode) |
| **ADR-05** | Write Authority & Visual Evidence | Low-level hardware receipts write structured tables automatically + lazy keyframe handles |
| **ADR-06** | Coordinate Frame & Granularity | Object-local `measured_yaw`-rotated 3D residuals `(dx, dy, dz, dyaw)` + grasp flags (`pitch, roll, grip_width, gentle, contact`) |
| **ADR-07** | Anti-Stale & Invalidation Policy | Versioned soft-invalidation (`active`/`superseded`, `fail_streak >= 2`, state-flip immediate flip, retain `avoid_offsets`) |
| **ADR-08** | Zero-Shot Trigger Guarantee | Host event-driven fallback on `Blocked`/`Dropped`/`OPERATOR_ABORT` + optional sandbox `memory.*` functions |
| **ADR-09** | Unprivileged Perception Matching | Split by arm: `B3: Pure ActionSQL` uses zero-neural matching (`3D size` + normalized phrase + `HSV`); `B4: Hybrid` upgrades to two-stage multimodal gated matcher (`3D size` hard filter + 256d MRL `SAM3 crop + phrase` vector: `>= 0.85` L1 align, mid-range L2 sibling fallback) + `IDSwitchNoiseInjector` |
| **ADR-10** | Baseline Matrix & First Target | `5` orthogonal backends (`B0: No-Memory`, `B1: Dense-RAG`, `B2: LEXP`, `B3: Pure ActionSQL [No-Embedder]`, `B4: Hybrid [ActionSQL + Multimodal]`) + `3` ablations (`A1: NoAntiStale/IOM`, `A2: NoNegConstraints`, `A3: Embedder Sensitivity`); local sim first |
| **ADR-11** | Upstream `Fast-RUA` Integration | Zero-invasion runtime proxy wrapper intercepting `Robot._call()` + `episode` / `kernel` boundary |
| **ADR-12** | Unified Multimodal Embedder (Dual 5090) | `UnifiedEmbedder` protocol (256d MRL) shared strictly by `B1: Dense-RAG` & `B4: Hybrid` (`WeMM-Embedding-Omni-0.9B` loopback or `EmbeddingGemma 2` 440M text+image on dual RTX 5090); `B3: Pure ActionSQL` & offline CI stay zero-neural (`Hash + HSV`) |
| **ADR-13** | Storage Topology & Hard Budgets | Single-file `WAL` SQLite with `keyframes` BLOBs (`<= 200 MB` ring buffer protecting `active` refs); `<= 150 / 120` tok & `<= 2` auto-frames/ep |
| **ADR-14** | Local Simulation Rigor | Staged plan: M0.5 fixes `true_offset` leakage + adds ID-switch sweep → M1 connects real LIBERO / `Fast-RUA` |
| **ADR-15** | Real-Robot Safety & Human Stop | Physical residual clamp (`<= 5 cm`) + `table_guard` + `dry_run=True` preflight; `OPERATOR_ABORT` immediately supersedes used prior |
| **ADR-16** | Calibration Drift Isolation | Native `(robot_profile, calib_hash)` scoping on telemetry & priors (auto-epoch on `fr3.local.json` hash change) |
| **ADR-17** | Real-Robot Dual-Camera Capture | 4 event-triggered snapshots (`measure`, `pre_grasp`, `post_grasp`, `fault_abort`), wrist-priority 480p JPEG, async single-writer `WAL` thread |

---

## Detailed Records

### Group 1: Scope & Positioning

#### ADR-01 (Q1): Plugin-First Architecture with Compact Pluggable Evaluation
- **Decision**: Build a production-grade SQLite memory plugin tailored to `Fast-RUA` first, and evaluate it against a compact set of genuinely orthogonal baselines rather than distorting incompatible papers to hit a large baseline count.
- **Rejected**: (A) Forcing 6 baselines into one rigid signature where `LEXP`/`IOM` become distorted caricatures; (B) Pure engineering plugin with zero controlled baselines.
- **Rationale**: Keeps the implementation clean enough for real Franka FR3 deployment while preserving crisp, publishable scientific ablations.
- **Revisit Trigger**: Target venue explicitly requests an additional external context-space memory baseline that fits `retrieve() / record()` without distortion.

#### ADR-02 (Q2): Quantified Action Telemetry Mainline
- **Decision**: Focus the database on quantified manipulation telemetry (how to grasp/act on an object reliably) plus lightweight per-object state versioning (`object_state`, `prior_versions`), rather than building a full 4D relational scene-graph DB (`in`/`on`/`held_by` intervals).
- **Rejected**: (B) Full relational world-state DB (`PROPOSAL_v0`); (C) Coupling both full world-state graphs and action telemetry in v1.
- **Rationale**: Aligns directly with `Fast-RUA`'s manipulation benchmarks (LIBERO, RoboLab, FR3), avoids credit-assignment entanglement, and sidesteps the *"Nav-RUA + GraphGit mashup"* critique.
- **Revisit Trigger**: Scope expands to multi-room mobile rearrangement or opaque-container counting benchmarks (`RoboMME` / `RoboCasa-Mem`).

---

### Group 2: Read/Write Contract & Upstream Integration

#### ADR-03 (Q3): Hybrid Two-Stage Read Path Preserving KV-Cache
- **Decision**: Inject a short, strictly token-budgeted summary once at episode start (`H_0`), and expose 2–3 parameterized read-only helpers inside `Fast-RUA`'s persistent Python session for mid-episode lookups.
- **Rejected**: (A) Startup-only passive injection (requires oracle knowledge of all episode objects upfront and cannot recover mid-episode); (B) Pure active tool pulling (risks near-zero call rate on frozen non-thinking `Fast-RUA-27B`).
- **Rationale**: Mirrors Skydive's bounded startup `state_snapshot` + on-demand paging while keeping `Fast-RUA`'s chronological turn append and prefix KV-cache intact.
- **Revisit Trigger**: Future post-training (SFT/RL) explicitly trains `Fast-RUA` to invoke `memory.*` natively.

#### ADR-05 (Q5): Hardware-Receipt-Gated Writes + Lazy Keyframe Handles
- **Decision**: Only low-level robot execution receipts (`Move`, `Grip`, `Blocked`, `Dropped`, `NotExecuted`, `OPERATOR_ABORT`) write structured rows into SQLite; pre/post camera frames are attached lazily as keyframe handles and never pushed into prompts by default.
- **Rejected**: (A) Telemetry-only with no visual handles (loses visual conflict verification); (C) Model-authored free-form Markdown VFS notes (`notes.md`) as primary memory (vulnerable to VLM hallucination and loss of numeric precision).
- **Rationale**: Eliminates write-side token overhead and prevents hallucinated success from poisoning subsequent episodes, while retaining Skydive-style on-demand visual evidence.
- **Revisit Trigger**: User-preference or multi-task natural-language rules become an explicit requirement on real hardware (add as a separate opt-in table, never mixed into receipt-gated priors).

#### ADR-08 (Q8): Host Event-Driven Fallback + Optional Sandbox Helpers
- **Decision**: In addition to startup summary injection, when the host intercepts `Blocked`, `Dropped`, or consecutive grasp failures (`>= 2`), it automatically appends the targeted prior, negative constraints (`avoid_offsets`), and at most `1` historical success keyframe to the current turn's tool feedback; `memory.prior()`, `memory.failures()`, and `memory.inspect_frame()` remain available in the Python sandbox for proactive inspection.
- **Rejected**: (A) Relying solely on system-prompted active tool calls; (C) Mutating `robot.measure()` return schemas inside upstream `proxy.py`.
- **Rationale**: Frozen `Fast-RUA-27B` runs in 100–300 token non-thinking mode and was never trained on `memory.*`. Host event fallback guarantees memory actually activates under faults with zero fine-tuning and zero prefix mutation.
- **Revisit Trigger**: Empirical M1 telemetry shows proactive `memory.*` invocation rate exceeds `80%` without host fallback.

#### ADR-11 (Q11): Zero-Invasion Runtime Wrapper on `Robot._call()`
- **Decision**: Keep `roboterax/Fast-RUA` untouched upstream; implement a runtime proxy wrapper around `Robot._call(name, args, kwargs)` plus a thin episode/kernel launcher wrapper that injects the read-only `memory` object and appends event-driven feedback.
- **Rejected**: (B) Maintaining a forked `Fast-RUA` branch with direct source patches across `episode.py`, `proxy.py`, and `conversation.py`.
- **Rationale**: Upstream `harness/src/rua_harness/robot/proxy.py` already funnels every `find`, `measure`, `goto`, `gripper`, and `look` call through `self._call(...)`, providing a single clean interception seam immune to upstream churn.
- **Revisit Trigger**: Upstream `Fast-RUA` removes or bypasses `Robot._call()` in a breaking refactor.

---

### Group 3: Representation & Anti-Stale Lifecycle

#### ADR-06 (Q6): Object-Local Rotated 3D Geometry Residuals + Grasp Flags
- **Decision**: Store and recommend grasp priors in the **object-local `measured_yaw`-rotated frame** relative to `robot.measure()`'s output: `(dx, dy, dz, dyaw)` plus `(pitch, roll, grip_width, gentle, contact)`. On write, transform world-frame displacement into the object frame via inverse planar rotation `delta_xy = R(-measured_yaw) @ (p_exec_xy - p_meas_xy)`; on read, reconstruct via `p_target_xy = p_meas_xy + R(+measured_yaw) @ delta_xy`. Normalize `dyaw` to `[-180°, 180°)` and document `180°` yaw-symmetry ambiguity bounds for symmetric objects. Record absolute `ee_pose` solely as an audit/displacement column, never as a direct movement recommendation.
- **Rejected**: (B) World-pose replay for static fixtures; (C) Full multi-step trajectory macro templates in v1; (D) World-axis-aligned `(dx, dy)` addition without `measured_yaw` rotation (breaks whenever an object rotates in-plane across episodes).
- **Rationale**: Tabletop layouts randomize both translation and planar orientation across episodes in LIBERO, RoboLab, and real-world rearrangement; rotating `(dx, dy)` into the object-local yaw frame ensures genuine translation and rotation invariance for off-center grasp targets (e.g., mug handles).
- **Revisit Trigger**: Articulated fixed-base fixtures (e.g., bolted cabinets) or 6-DoF tilted objects require full `SO(3)` local rotation rather than planar `measured_yaw`.

#### ADR-07 (Q7): Versioned Soft-Invalidation with Negative Constraints
- **Decision**: Maintain explicit `prior_versions` rows with `(version, status ∈ {'active','superseded'}, success_count, fail_streak, confidence)`. Object-state flips (`closed` ↔ `open`) or `OPERATOR_ABORT` immediately supersede the active prior; a single transient slip (`Dropped`) decays confidence and logs an `avoid_offset` without wiping calibrated priors; `fail_streak >= 2` or large miss error marks the version `superseded`.
- **Rejected**: (A) Single-failure hard deletion (oversensitive to `4–5%` random gripper slip); (C) Dumping raw receipts and asking non-thinking 27B to adjudicate staleness.
- **Rationale**: Balances robustness against stochastic gripper slip with fast adaptation under true physical drift, directly echoing Skydive's optimistic revision hygiene.
- **Revisit Trigger**: Real-robot slip rate exceeds `15%` or perturbation tests show `fail_streak >= 2` reacts too slowly (tune threshold via M0.5 ablation).

---

### Group 4: Entity Identity & Embedder Fairness

#### ADR-04 (Q4): Dual-Mode `EntityResolver`
- **Decision**: Index SQLite by `canonical_entity_id` behind a pluggable `EntityResolver` interface supporting both `oracle` mode (simulator body/task IDs for clean upper-bound ablations) and `perception` mode (unprivileged cross-episode resolution for realistic sim and real FR3).
- **Rejected**: (A) Oracle-only keys (fails sim-to-real and invites immediate reviewer rejection); (B) Perception-only with no oracle upper bound (cannot separate perception errors from memory-backend errors).
- **Rationale**: Deconfounds memory retrieval failures from entity-tracking errors and yields a clean sensitivity curve.
- **Revisit Trigger**: None — core structural invariant.

#### ADR-09 (Q9): Unprivileged Perception Matching (`B3` Zero-Neural vs. `B4` Multimodal) + `IDSwitchNoiseInjector`
- **Decision**: Decouple zero-neural symbolic matching from neural multimodal matching cleanly across `B3` and `B4`:
  - **`B3: Pure ActionSQL (No-Embedder)`**: Uses a zero-VRAM deterministic perception matcher (`3D size` `±25%` / `±2.5 cm` hard filter + normalized phrase / soft aliases + 24-bin SAM3 mask `HSV` histogram & optional 3D proximity). Zero neural embedding model is loaded, establishing the true pure-SQLite latency and accuracy baseline.
  - **`B4: Hybrid (ActionSQL + Multimodal)`**: Upgrades the perception matcher to a two-stage gated matcher backed by `UnifiedEmbedder` (`ADR-12`): (1) **3D `size` geometric hard filter** (`±25%` or `±2.5 cm`) to prevent cross-scale false merges; (2) **MRL 256-dim multimodal cosine similarity** over `(SAM3 mask crop + normalized robot.find phrase)` (plus optional 3D proximity when unreset). High similarity (`>= 0.85`) resolves L1 exact `canonical_entity_id` lookup in `ActionSQL`; mid-range similarity (`τ_mid <= sim < 0.85`) on miss registers a fresh `canonical_entity_id` for isolated writes while performing read-only L2 sibling fallback into `active` verified residuals in the same vector space.
  - Keep the seeded `IDSwitchNoiseInjector` (`0%`, `10%`, `20%`) across arms for controlled robustness sweeps.
- **Rejected**: (A) Putting `EmbeddingGemma 2` / `WeMM` inside the "pure SQLite (`B3`)" arm while keeping a separate `Hybrid` arm with the same embedder (confounds pure-SQL vs. neural-vector attribution and creates two near-duplicate arms); (B) Splitting entity resolution (`HSV`) and sibling fallback (text-only RAG) into disconnected feature spaces inside `Hybrid`.
- **Rationale**: Separating `B3` (zero-neural) from `B4` (`SQLite + Multimodal Embedder`) yields two exact single-variable comparisons: **`B4` vs. `B3`** isolates the net gain of multimodal vector Re-ID + sibling transfer (`< 1–3 GB` VRAM, `< 50 ms` p95), while **`B4` vs. `B1 (Dense-RAG)`** holds the exact same multimodal embedder constant to isolate the net gain of relational state hygiene.
- **Revisit Trigger**: False Merge Rate exceeds `3%` on real FR3 textured scenes (raise high threshold or tighten 3D size tolerance).

#### ADR-12 (Q12): Unified Multimodal `UnifiedEmbedder` Protocol (Dual RTX 5090 Baseline)
- **Decision**: Provide a unified `UnifiedEmbedder` protocol emitting **MRL 256-dim L2-normalized vectors** (tagged by `embed_model` and `embed_dim` in SQLite to prevent cross-model vector-space mixing), shared **strictly** by `B1: Dense-RAG` and `B4: Hybrid (ActionSQL + Multimodal)` so both neural-retrieval arms operate on an identical encoder while `B3: Pure ActionSQL (No-Embedder)` remains zero-neural:
  - **Offline Unit Tests / CI & `B3` Zero-Neural Perception**: Deterministic `Hash + HSV` matcher (`< 1 s`, zero model download, zero extra VRAM).
  - **Formal Benchmarks (M0.5 / M1) & Real FR3 (M2) on Dual RTX 5090 (64 GB VRAM)**: Primary **`WeMM-Embedding-Omni-0.9B`** (FP8 `~1 GB` VRAM; upgradeable to `3B` when `Fast-RUA-27B` runs FP8 with ample headroom), served via an isolated local `vLLM`/`SGLang` container or dedicated venv on `127.0.0.1:8000` to isolate its strict `transformers==5.11.0` pin; or lightweight in-process **`EmbeddingGemma 2` (440M text+image selective load, 300M audio encoder disabled)** when `Fast-RUA-27B` runs unquantized BF16 (`~54 GB` weights) with tight remaining VRAM.
- **Rejected**: (A) Legacy `all-MiniLM-L6-v2` as formal `Dense-RAG` baseline (`0.4292` MTEB English v2 retrieval, 256-token truncation — invites strawman-baseline rejection in 2026); (B) Cloud `Gemini Embedding 2` API (`~0.8 s` RTT violates local `< 1 s` control loop); (C) `WeMM-Embedding-Omni-9B / 35B-A3B` (unnecessarily crowds `Fast-RUA-27B` KV-cache).
- **Rationale**: Unifies entity re-ID and sibling RAG transfer inside `B4: Hybrid` into one shared multimodal space (`SAM3 crop + text`), keeps `B3: Pure ActionSQL` strictly zero-embedder, and guarantees fair apples-to-apples comparison between `B1: Dense-RAG` and `B4: Hybrid`.
- **Revisit Trigger**: Main-loop + loopback multimodal encode p95 latency exceeds `50 ms` (switch to in-process `EmbeddingGemma 2` 440M or batch-async cache).

---

### Group 5: Storage Topology & Hard Budgets

#### ADR-13 (Q13): Single-File `WAL` SQLite with Ring-Evicted Keyframe BLOBs & Token Caps
- **Decision**: Store telemetry, priors, entity aliases, and compressed JPEG `keyframes` BLOBs inside a single self-contained SQLite database (`PRAGMA journal_mode=WAL`, `busy_timeout=3000`). Cap `keyframes` at `<= 200 MB` (or `500` frames) via ring eviction that **protects any frame referenced by an `active` prior**. Enforce hard context budgets: startup summary `<= 150 tokens`; fault fallback `<= 120 tokens` + `<= 1` keyframe, capped at `2` auto-attached frames per episode.
- **Rejected**: (S2) Loose JPEG files scattered across external directories (breaks single-artifact archival/reproducibility).
- **Rationale**: Adopts Skydive's single-database durability (`history_blobs` + `WAL`) while guaranteeing memory injection never blows up `Fast-RUA`'s `conversation.py` image window (`90` images / `10 MB`) or `< 1 s` latency.
- **Revisit Trigger**: Multi-day continuous robot logging exceeds `200 MB` of *active* protected frames (increase cap or add cold-archive export).

---

### Group 6: Baselines, Simulation Rigor & Real-Robot Safety

#### ADR-10 (Q10): 5-Backend Orthogonal Matrix + 3 Ablations (`IOM`, `NoNeg`, `Embedder Sensitivity`)
- **Decision**: Lock the controlled comparison to `5` strictly orthogonal backends:
  - **`B0: No-Memory`** (stateless vanilla `Fast-RUA`),
  - **`B1: Dense-RAG (Multimodal)`** (top-$k$ raw-log retrieval using `UnifiedEmbedder`),
  - **`B2: LEXP-style`** (compiled verbal physical lessons),
  - **`B3: Pure ActionSQL (No-Embedder)`** (receipt-gated `WAL` SQLite state machine + zero-neural matching, no Gemma/WeMM),
  - **`B4: Hybrid (ActionSQL + Multimodal)`** (`B3`'s receipt-gated `WAL` SQLite state machine + `UnifiedEmbedder` for L1 multimodal entity alignment and L2 verified-sibling fallback),
  plus `3` ablations: `A1: NoAntiStale` (`IOM`-equivalent), `A2: NoNegConstraints`, and **`A3: Embedder Sensitivity`** (swapping `bge-small-en-v1.5 (33M)` vs. `EmbeddingGemma 2 (440M, 256d)` vs. `WeMM-Embedding-Omni-0.9B (256d)` across `B1` and `B4`).
- **Rejected**: (B-Set1) Dropping `LEXP-style`; (B-Set2) Evaluating only a single weak text embedder for `Dense-RAG`; (B-Set3) Attaching `EmbeddingGemma 2` to `B3: ActionSQL` while keeping a redundant second `Hybrid` arm (blurs pure SQL vs. hybrid attribution and wastes evaluation compute).
- **Rationale**: Every pair isolates one clean variable: **`B4` vs. `B3`** measures the net contribution of multimodal vector alignment/transfer over pure zero-neural SQLite, while **`B4` vs. `B1`** holds the identical multimodal embedder constant to prove that stale-memory resistance comes from relational state hygiene rather than encoder strength.
- **Revisit Trigger**: M1 reveals `LEXP-style` requires an auxiliary LLM summarizer call that breaks local budget (keep offline rule/template compilation or measure its exact latency cost).

#### ADR-14 (Q14): Staged M0.5 Leak-Free Local Sim → M1 Multi-Episode LIBERO
- **Decision**: First build **M0.5** by eliminating the `true_offset` convergence leakage identified in the legacy M0 prototype (where `B0: No-Memory` hit `93.68%` SR because retry steps interpolated `0.52 * (true_offset - est)`), replacing it with realistic blind/coarse-directional trial-and-error, irreversible collision faults, and `0%/10%/20%` ID-switch sweeps. Then advance to **M1** with the `_call` wrapper on headless/GPU multi-episode perturbed LIBERO.
- **Rejected**: (A) Staying permanently in synthetic CPU simulation; (B) Jumping straight to GPU LIBERO without fixing core simulator/unit-test validity first.
- **Rationale**: Secures seconds-level iteration with honest, uninflated M0.5 metrics while sharing 100% of the plugin code with M1 and real FR3.
- **Revisit Trigger**: GPU LIBERO node becomes immediately available in parallel (M0.5 and M1 wrapper integration can overlap once core schema & `EntityResolver` unit tests pass).

#### ADR-15 (Q15): Real-Robot Physical Safety Clamps & Immediate `OPERATOR_ABORT` Invalidation
- **Decision**: Before returning any prior residual, enforce hard physical bounds (`|dx|, |dy|, |dz| <= 0.05 m`, `|dyaw| <= 30°`, `table_guard` z-clearance) and gate first-time real-robot reuse behind `goto(..., dry_run=True)` reachability preflight; reject out-of-bounds priors back to raw `robot.measure()`. Record human emergency stops (`operator_stop.py`: `'q'` / `Ctrl+C`) as `outcome='OPERATOR_ABORT'` and **immediately supersede** the active prior that guided the aborted attempt (plus log it as a negative constraint).
- **Rejected**: (B) Silently dropping aborted episodes (risks repeating the exact dangerous trajectory on the next run).
- **Rationale**: Physical safety on Franka FR3 overrides recall aggressiveness; mirrors Skydive's `EventTap` human preemption + `nack` semantics.
- **Revisit Trigger**: Specific large-object manipulation tasks legitimately require `> 5 cm` handle-to-center offsets (make clamp configurable per `robot_profile` with explicit opt-in ceiling).

#### ADR-16 (Q16): Calibration-Epoch Isolation via `(robot_profile, calib_hash)`
- **Decision**: Tag every `action_telemetry` and `prior_versions` row with `(robot_profile, calib_hash)` computed at startup from the active hardware/calibration config (e.g., SHA-256 prefix of `fr3.local.json`; fixed strings like `"sim_libero"` / `"sim_m05"` in simulation). Any recalibration or camera-rig swap automatically starts a fresh epoch so stale exact residuals never fire as `active` priors.
- **Rejected**: (B) Relying on `fail_streak >= 2` to wash out stale calibration data (forces two physical misses per object after every recalibration).
- **Rationale**: Directly neutralizes `Fast-RUA §5`'s calibration-drift risk at near-zero complexity.
- **Revisit Trigger**: Minor recalibration shifts are explicitly modeled by a learned extrinsic transform (optional future migration script across epochs).

#### ADR-17 (Q17): Event-Triggered Dual-Camera Capture with Async Single-Writer `WAL`
- **Decision**: Capture compressed `480p` JPEG (`quality=80`, `~30–50 KB`/frame) keyframes only at `4` high-signal events (`measure`, `pre_grasp`, `post_grasp`, `fault_abort`), prioritizing the **wrist RGB-D camera** alongside the external view. Offload JPEG encoding and SQLite BLOB writes to a dedicated background single-writer thread (`queue.Queue` + `WAL`), bounding main control-loop enqueue overhead to `< 2 ms`.
- **Rejected**: (B) Synchronous full-resolution external-camera saves on every `goto` step (bloats the `200 MB` cap, stalls `< 1 s` control turns, and misses millimeter-scale fingertip offset detail).
- **Rationale**: Wrist-camera `pre_grasp` frames carry the decisive visual evidence for diagnosing grasp misses on FR3, while async `WAL` writing decouples disk I/O from real-time execution.
- **Revisit Trigger**: Queue backpressure occurs under high-frequency burst logging (drop non-fault `measure` frames first while always preserving `fault_abort` and `post_grasp` frames).
