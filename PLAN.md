# System Architecture & Staged Execution Plan

> **Repository**: `naivezip/fast-rua-memory`
> **Locked Baseline**: `roboterax/Fast-RUA` (`Qwen3.8-27B` non-thinking + 3D Python harness, zero weight retraining)
> **Hardware Baseline**: Minimum **dual RTX 5090** (`2 × 32 GB = 64 GB VRAM`)
> **Scope**: `M0.5` (Leak-Free Local Sim) → `M1` (Multi-Episode Perturbed LIBERO) → `M2` (Real Franka FR3 + Robotiq 2F-85)
> **Decisions Traceability**: Every component below implements `ADR-01` through `ADR-17` in [DECISIONS.md](./DECISIONS.md).

---

## 1. End-to-End Architecture

```mermaid
flowchart TB
    subgraph FastRUA["Upstream Fast-RUA Runtime (Unmodified)"]
        VLM["Qwen3.8-27B (vLLM + DFlash2, <1s)"]
        Conv["Conversation (Chronological KV-Cache Append)"]
        Kernel["Persistent Python Sandbox"]
        Ctrl["Sim / Franka FR3 + SAM3 Host"]
    end

    subgraph Plugin["fast-rua-memory Plugin Layer (Zero-Invasion Wrapper)"]
        Hook["FastRUAMemoryHook (H0 Summary <=150 tok + Fault Fallback <=120 tok, <=1 Frame)"]
        Proxy["RobotProxyWrapper (Intercepts Robot._call)"]
        SandboxAPI["Read-Only Sandbox API (memory.prior / failures / inspect_frame)"]
        Resolver["EntityResolver (oracle | B3 zero-neural 3D+HSV | B4 multimodal 256d + IDSwitchNoise)"]
        Guard["Real-Robot SafetyGuard (<=5cm Clamp + table_guard + dry_run + calib_hash)"]
        Embed["UnifiedEmbedder (Hash+HSV CI | Dual-5090 WeMM-Omni-0.9B Loopback or EmbeddingGemma-2 440M, 256d MRL)"]
        Writer["Async Single-Writer Queue (<2ms Enqueue, 4-Event 480p Wrist+Ext Capture)"]
        DB[("Single-File SQLite (WAL)\nentities | entity_aliases | action_telemetry | prior_versions | keyframes BLOB <=200MB")]
    end

    Conv --> VLM
    VLM -->|"Python Code"| Kernel
    Kernel -->|"robot.*"| Proxy
    Kernel -.->|"optional read"| SandboxAPI
    Proxy -->|"forward _call"| Ctrl
    Ctrl -->|"Move / Grip / Blocked / Dropped / OPERATOR_ABORT"| Proxy
    Proxy -->|"normalize + resolve"| Resolver
    Proxy -->|"enqueue receipt + 480p frames"| Writer
    Writer --> DB
    Hook -->|"startup summary & fault fallback"| Conv
    Hook <--> Guard
    SandboxAPI <--> Guard
    Guard <--> DB
    Guard <--> Embed
    Resolver <--> DB
```

---

## 2. Zero-Invasion `Fast-RUA` Integration Protocol (`ADR-03`, `ADR-08`, `ADR-11`)

Upstream `harness/src/rua_harness/robot/proxy.py` routes every robot command through `Robot._call(name, args, kwargs)`. We wrap three seams without modifying upstream source files:

### 2.1 `RobotProxyWrapper` Interception Table

| Intercepted `_call` | Captured Metadata | Memory & Keyframe Side Effects |
| :--- | :--- | :--- |
| `find(cam, text, ...)` | Raw query phrase, SAM3 `Mask` bbox/polygon, RGB image | Extract normalized phrase + SAM3 mask crop (plus HSV fallback for CI); encode 256d multimodal vector via `UnifiedEmbedder` and cache pending visual signature in episode scratchpad |
| `measure(target, ...)` | 3D `Thing(.center, .top, .size, .grip_yaw, .on_z)` | Run `EntityResolver.resolve(...)` to obtain `canonical_entity_id`; enqueue `measure` keyframe (wrist/external 480p); record baseline `measured_center` / `measured_yaw` |
| `goto(arm, xyz, ...)` | Target `xyz`, `pitch/yaw/roll`, `gentle`, `contact`, `dry_run`, returned `Move` | Compute object-local `measured_yaw`-rotated residual `(dx, dy, dz, dyaw)` (`R(-measured_yaw) @ (p_exec_xy - p_meas_xy)`) against latest `measure()` baseline; on approach before grasp, capture `pre_grasp` wrist+external frame; on `Blocked` / `Dropped` / `NotExecuted`, immediately log fault receipt + `fault_abort` frame and arm host event fallback |
| `gripper(arm, opening)` | `Grip(.opening, .width_m, .holding)` | On grasp close + subsequent lift verification, commit receipt with `gripper_holding` truth; capture `post_grasp` frame; update `prior_versions` state machine |
| `operator_stop` (`'q'` / `Ctrl+C`) | Active prior ID, current step, abort timestamp | Log `outcome='OPERATOR_ABORT'` + `fault_abort` frame; **immediately mark used prior `superseded`** and add offset to `avoid_offsets` (`ADR-15`) |

### 2.2 Read Path & KV-Cache Preservation Contract

1. **Episode Start (`before_episode`, once at `H_0`)**:
   - Query `prior_versions` (`status='active'`, matching `robot_profile` and `calib_hash`) for the task/scene.
   - Format a compact block strictly capped at `<= 150 tokens` (`recommended_offset`, `object_state`, `grip_width`/`gentle`/`contact`, top `avoid_offsets`).
   - Append to the initial `user` message before turn 1; never rewrite prior messages so `vLLM`/`LMCache` prefix KV-cache remains intact.
2. **Host Event-Driven Fault Fallback (Mid-Episode, Append-Only)**:
   - Triggered automatically when a cell raises `Blocked`, `Dropped`, or records `2` consecutive failed grasps on the same resolved entity.
   - Appends `<= 120 tokens` of structured prior/negative-constraint guidance to the current turn's `tool` result, plus at most `1` historical success keyframe (`pre_grasp` wrist view, loaded from `keyframes` BLOB) appended to the next `user` picture slot.
   - Hard cap: **at most `2` auto-attached memory frames per episode** to respect `conversation.py`'s `90`-image / `10 MB` window (`ADR-13`).
3. **Optional Read-Only Python Sandbox Helpers**:
   - Injected into the persistent Python session namespace as `memory`:
     - `memory.prior(object_hint: str, task_name: str | None = None) -> dict | None`
     - `memory.failures(object_hint: str, k: int = 3) -> list[dict]`
     - `memory.inspect_frame(frame_id: int) -> str` (queues the requested JPEG BLOB into the next `user` view turn, mirroring `robot.look()`)
   - Parameterized Python only — frozen `Fast-RUA-27B` never emits raw SQL.

---

## 3. Single-File SQLite Schema (`WAL` Mode, `ADR-05`, `ADR-06`, `ADR-07`, `ADR-13`, `ADR-16`)

All persistence lives in one `.db` file configured with:
```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 3000;
PRAGMA foreign_keys = ON;
```

### 3.1 Core Tables DDL

```sql
-- 1. Canonical Entities (supports both oracle and zero-VRAM perception resolution)
CREATE TABLE IF NOT EXISTS entities (
    canonical_entity_id TEXT PRIMARY KEY,
    robot_profile       TEXT NOT NULL,          -- e.g. 'sim_m05', 'sim_libero', 'franka_fr3_lab1'
    category            TEXT NOT NULL,
    canonical_phrase    TEXT NOT NULL,
    size_x              REAL,
    size_y              REAL,
    size_z              REAL,
    hsv_hist_json       TEXT,                   -- optional CI/fallback 24-bin HSV histogram over SAM3 mask
    embed_model         TEXT,                   -- e.g. 'wemm-omni-0.9b', 'embeddinggemma-2-440m', 'hash_ci'
    embed_dim           INTEGER DEFAULT 256,    -- MRL dimension (default 256)
    entity_vec_blob     BLOB,                   -- L2-normalized float32 vector isolated by embed_model
    last_world_x        REAL,
    last_world_y        REAL,
    last_world_z        REAL,
    updated_utc         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entities_profile_cat
    ON entities (robot_profile, category);

-- 2. Soft Entity Aliases (absorbs perception phrase variations & merges)
CREATE TABLE IF NOT EXISTS entity_aliases (
    alias_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    robot_profile       TEXT NOT NULL,
    raw_label           TEXT NOT NULL,
    canonical_entity_id TEXT NOT NULL REFERENCES entities(canonical_entity_id),
    confidence          REAL NOT NULL DEFAULT 1.0,
    updated_utc         TEXT NOT NULL,
    UNIQUE (robot_profile, raw_label)
);

-- 3. Compressed Keyframe BLOBs (Skydive-style single-file lazy visual archive)
CREATE TABLE IF NOT EXISTS keyframes (
    frame_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    robot_profile       TEXT NOT NULL,
    episode_id          TEXT NOT NULL,
    step_idx            INTEGER NOT NULL,
    event_type          TEXT NOT NULL CHECK(event_type IN ('measure','pre_grasp','post_grasp','fault_abort')),
    camera_role         TEXT NOT NULL CHECK(camera_role IN ('wrist','external','composite')),
    width               INTEGER NOT NULL,
    height              INTEGER NOT NULL,
    jpeg_blob           BLOB NOT NULL,          -- 480p JPEG quality=80 (~30-50 KB)
    byte_size           INTEGER NOT NULL,
    sha256              TEXT NOT NULL,
    created_utc         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_keyframes_lru
    ON keyframes (created_utc ASC, frame_id ASC);

-- 4. Versioned Calibrated Priors (object-relative residuals + soft-invalidation state)
CREATE TABLE IF NOT EXISTS prior_versions (
    prior_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    robot_profile       TEXT NOT NULL,
    calib_hash          TEXT NOT NULL,          -- short SHA-256 of fr3.local.json (or sim tag)
    canonical_entity_id TEXT NOT NULL REFERENCES entities(canonical_entity_id),
    task_name           TEXT NOT NULL,
    object_state        TEXT NOT NULL,          -- e.g. 'closed', 'open', 'upright', 'unknown'
    dx                  REAL NOT NULL,          -- object-local rotated residual R(-measured_yaw)*(p_exec-p_meas) (meters)
    dy                  REAL NOT NULL,
    dz                  REAL NOT NULL,
    dyaw                REAL NOT NULL DEFAULT 0.0, -- normalized residual vs grip_yaw in [-180, 180) (degrees)
    pitch               REAL,
    roll                REAL,
    grip_width          REAL,
    gentle              INTEGER NOT NULL DEFAULT 0,
    contact             INTEGER NOT NULL DEFAULT 0,
    version             INTEGER NOT NULL,
    status              TEXT NOT NULL CHECK(status IN ('active','superseded')),
    success_count       INTEGER NOT NULL DEFAULT 1,
    fail_streak         INTEGER NOT NULL DEFAULT 0,
    confidence          REAL NOT NULL DEFAULT 1.0,
    ref_frame_id        INTEGER REFERENCES keyframes(frame_id),
    superseded_reason   TEXT,                   -- 'state_flip' | 'fail_streak' | 'operator_abort' | 'new_calib' | 'replaced'
    updated_utc         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prior_active
    ON prior_versions (robot_profile, calib_hash, canonical_entity_id, task_name, status, prior_id DESC);

-- 5. Append-Only Hardware Action Receipts (immutable audit trail & negative constraints)
CREATE TABLE IF NOT EXISTS action_telemetry (
    receipt_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    robot_profile       TEXT NOT NULL,
    calib_hash          TEXT NOT NULL,
    episode_id          TEXT NOT NULL,
    step_idx            INTEGER NOT NULL,
    task_name           TEXT NOT NULL,
    canonical_entity_id TEXT NOT NULL REFERENCES entities(canonical_entity_id),
    action_name         TEXT NOT NULL,
    dx                  REAL NOT NULL,          -- object-relative residual executed
    dy                  REAL NOT NULL,
    dz                  REAL NOT NULL,
    dyaw                REAL NOT NULL DEFAULT 0.0,
    pitch               REAL,
    roll                REAL,
    grip_width          REAL,
    gentle              INTEGER NOT NULL DEFAULT 0,
    contact             INTEGER NOT NULL DEFAULT 0,
    ee_x                REAL,                   -- audit-only world pose (never directly recommended)
    ee_y                REAL,
    ee_z                REAL,
    object_state        TEXT NOT NULL,
    gripper_closed      INTEGER NOT NULL,
    gripper_holding     INTEGER NOT NULL,
    outcome             TEXT NOT NULL CHECK(outcome IN ('OK','SLIP','BLOCKED','DROPPED','NOT_EXECUTED','MISS','OPERATOR_ABORT')),
    error_code          TEXT,
    used_prior_id       INTEGER REFERENCES prior_versions(prior_id),
    pre_frame_id        INTEGER REFERENCES keyframes(frame_id),
    post_frame_id       INTEGER REFERENCES keyframes(frame_id),
    latency_ms          REAL NOT NULL,
    timestamp_utc       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_neg
    ON action_telemetry (robot_profile, calib_hash, canonical_entity_id, task_name, outcome, receipt_id DESC);
```

### 3.2 Ring-Buffer Keyframe Eviction Policy (`ADR-13`)

Whenever `SUM(byte_size) > 200 MiB` or `COUNT(*) > 500` in `keyframes`:
- Select oldest frames (`ORDER BY created_utc ASC, frame_id ASC`) **excluding** any `frame_id` currently referenced by `prior_versions WHERE status = 'active'`.
- Delete in batches down to `70%` watermark (`140 MiB` / `350` frames) inside the background writer thread so eviction runs infrequently and never stalls the control loop.

---

## 4. Core State Machines & Safety Invariants

### 4.1 Soft-Invalidation State Machine (`ADR-07`, `ADR-15`, `ADR-16`)

| Incoming Hardware Event | Effect on `prior_versions` | Effect on `avoid_offsets` |
| :--- | :--- | :--- |
| **`outcome == 'OK'` & `gripper_holding == 1`** | If matching `active` prior exists within `<= 8 mm` and same `object_state`: EMA-refine residual, `success_count += 1`, `fail_streak = 0`, `confidence = min(1.0, conf + 0.15)`, refresh `ref_frame_id`. Otherwise mark old `active` as `superseded ('replaced')` and insert `version + 1` as `active`. | Clear stale negative offsets superseded by the new verified state |
| **`object_state` Flip Detected** (`closed` ↔ `open`) | Immediately mark prior(s) of old state `superseded ('state_flip')`. | Retain failed attempt if step failed |
| **Single Transient Failure** (`SLIP` / `DROPPED` / `MISS` with `fail_streak == 0`) | Keep `active` prior alive, set `fail_streak = 1`, `confidence *= 0.65` (absorbs `4–5%` random gripper slip without thrashing). | Append executed `(dx, dy, dz)` to active `avoid_offsets` window |
| **Repeated Failure** (`fail_streak >= 2` or `BLOCKED` or miss error `> 25 mm`) | Mark `active` prior `superseded ('fail_streak')`. | Retain top-3 recent failed offsets as explicit negative constraints |
| **`OPERATOR_ABORT`** (`'q'` / `Ctrl+C` on FR3) | **Immediately** mark `used_prior_id` as `superseded ('operator_abort')` (`fail_streak = 2`, `confidence = 0.0`). | Append executed residual as high-priority negative guard |
| **Calibration Hash Change** (`calib_hash` mismatch) | Old epoch priors automatically excluded from exact `active` queries (`WHERE calib_hash = ?`); optionally exposed only as low-confidence sibling hints if enabled. | Isolated per `calib_hash` |

### 4.2 Dual-Mode `EntityResolver` (`ADR-04`, `ADR-09`, `ADR-12`)

- **`oracle` mode**: Direct deterministic mapping from simulator entity ID (`sim_obj_id`) → `canonical_entity_id`. Used to establish the clean retrieval upper bound across `B3` / `B4`.
- **`perception-light` mode (`B3: Pure ActionSQL (No-Embedder)` & offline CI)**: Zero-VRAM deterministic matcher requiring no neural encoder:
  1. **3D Geometric Hard Filter**: Filter candidate entities in `robot_profile` whose 3D `size` (`Thing.size`) falls within `±25%` (or `±2.5 cm`).
  2. **Deterministic Key & HSV Scoring**: Match normalized `robot.find` phrase / soft aliases + 24-bin SAM3 mask `HSV` histogram (plus optional 3D proximity when unreset). Resolves exact `canonical_entity_id` or registers a new ID without any multimodal vector fallback.
- **`perception-multimodal` mode (`B4: Hybrid (ActionSQL + Multimodal)`)** (Two-Stage Multimodal Gated Matcher on Dual RTX 5090):
  1. **Stage 1 — 3D Geometric Hard Filter**: Filter candidate entities in `(robot_profile, embed_model)` whose 3D `size` (`Thing.size`) falls within `±25%` (or `±2.5 cm`) to prevent cross-scale false merges. Never compare vectors across mismatched `embed_model` values.
  2. **Stage 2 — Unified Multimodal Vector Scoring**: Encode `(SAM3 mask crop + normalized robot.find phrase)` into an MRL **256-dim L2-normalized vector** via `UnifiedEmbedder` (`< 50 ms` p95 on 5090) and score candidates by multimodal cosine similarity (optionally adding bounded 3D proximity tie-breaking when the scene is unreset).
  3. **Dual-Threshold Routing**:
     - **L1 (`sim >= 0.85`, high threshold)**: Resolve to existing `canonical_entity_id` for exact `ActionSQL` lookup (recording a soft alias if the phrase differs).
     - **L2 (`τ_mid <= sim < 0.85`, mid-range fallback)**: Register a new `canonical_entity_id` so subsequent writes stay isolated to the new instance, while querying the same 256d vector space for read-only transfer of `active` verified sibling residuals.
     - **Below `τ_mid`**: Register a new `canonical_entity_id` and fall back to cold-start `robot.measure()`.
- **`IDSwitchNoiseInjector` (Benchmark Stress Axis)**: Wraps `EntityResolver` with configurable probability `p_switch ∈ {0.0, 0.10, 0.20}` (either splitting one true object into a phantom ID or colliding two sibling objects onto one ID) to plot exact degradation curves.

### 4.3 Real-Robot Physical Safety Guard & Dual-5090 Isolation (`ADR-12`, `ADR-15`, `ADR-16`, `ADR-17`)

1. **Object-Local Rotated Residual Clamping**: Reconstruct target XY via `p_target_xy = p_meas_xy + R(+measured_yaw) @ delta_xy` and reject any retrieved `(dx, dy, dz, dyaw)` exceeding `|dx|, |dy|, |dz| <= 0.05 m` or `|dyaw| <= 30°` (configurable per `robot_profile`), falling back silently to raw `robot.measure()`.
2. **Table Clearance & Reachability Preflight**: Before executing a first-time reused prior on real FR3, verify `z_target >= table_z + clearance` (`table_guard`) and require/emit `goto(..., dry_run=True)` reachability check.
3. **Async Single-Writer Queue**: Main control thread copies resized `480p` RGB numpy frames into an in-memory bounded `queue.Queue(maxsize=32)` (`< 2 ms` enqueue). Dedicated daemon writer thread handles JPEG encoding (`q=80`), SQLite `WAL` inserts, and ring-buffer eviction; under queue pressure, drop `measure` frames first while always preserving `fault_abort` and `post_grasp`.
4. **Dual RTX 5090 VRAM & Dependency Isolation**: Reserve `1–4 GB` out of `64 GB` VRAM for `UnifiedEmbedder`. When running `WeMM-Embedding-Omni-0.9B` (or `3B` under FP8 `Fast-RUA-27B`), deploy it in an isolated `vLLM`/`SGLang` Docker container or dedicated venv on `127.0.0.1:8000` so its strict `transformers==5.11.0` pin never conflicts with `roboterax/Fast-RUA`. When running unquantized BF16 `Fast-RUA-27B` (`~54 GB` weights) with tight KV-cache headroom, default to `EmbeddingGemma 2` (440M text+image, audio disabled, `< 1 GB` VRAM).

---

## 5. Controlled Comparison Matrix & Embedder Fairness (`ADR-10`, `ADR-12`)

### 5.1 Five Orthogonal Backends + Three Ablations

| ID | Variant | Retrieval & Storage Mechanism | Scientific Hypothesis / Controlled Variable |
| :--- | :--- | :--- | :--- |
| **B0** | `No-Memory` | Stateless vanilla `Fast-RUA` | Zero-memory lower bound (re-pays trial-and-error every episode) |
| **B1** | `Dense-RAG (Multimodal)` | Top-$k$ cosine similarity over raw multimodal/text action logs (`UnifiedEmbedder`, 256d MRL) | **Matches `B4`'s embedder**: tests 2026-grade fuzzy recall vs. stale-history pollution & repeat-interaction drift (`2504.21716`, `PACMI`) |
| **B2** | `LEXP-style` | Category-scoped compiled verbal physical lessons (coarse rounded hints + failure notes) | Tests *"quantified numeric telemetry vs. prose-only lessons"* (`Self-Shot` / `LEXP`) |
| **B3** | `Pure ActionSQL (No-Embedder)` | Receipt-gated `WAL` SQLite (`prior_versions` + soft invalidation + `avoid_offsets` + `calib_hash`) with **zero-neural matching** (`oracle` or `3D size + phrase + HSV`; no Gemma/WeMM) | **True pure SQLite**: zero extra VRAM (`< 5 ms` lookup); isolates pure relational state-machine gains without multimodal neural assistance |
| **B4** | `Hybrid (ActionSQL + Multimodal)` | Same receipt-gated `WAL` SQLite state machine (`B3`) **+** `UnifiedEmbedder` (256d MRL) for L1 multimodal entity alignment (`>= 0.85`) and L2 read-only sibling fallback (`τ_mid <= sim < 0.85` into `active` verified residuals) | **True Hybrid**: **`B4` vs. `B3`** isolates the net gain of multimodal vector Re-ID & sibling transfer; **`B4` vs. `B1`** isolates the net gain of relational state hygiene under the identical embedder |
| **A1** | `NoAntiStale (IOM-equiv.)` | `B3`/`B4` with soft-invalidation & state-flip versioning disabled | Isolates value of versioned anti-stale hygiene on Regime B & D |
| **A2** | `NoNegConstraints` | `B3`/`B4` with `avoid_offsets` suppressed | Isolates value of explicit negative failure guards |
| **A3** | `Embedder Sensitivity` | Swap `bge-small-en-v1.5 (33M)` vs. `EmbeddingGemma 2 (440M, 256d)` vs. `WeMM-Embedding-Omni-0.9B (256d)` across `B1` & `B4` | Proves `B4 > B1` stems from relational state hygiene (not weak RAG embedder) and measures multimodal gains over `B3 (No-Embedder)` on Regime C & textured ID-switch |

### 5.2 `UnifiedEmbedder` Protocol (`ADR-12`)

- **Unit Tests / Offline CI & `B3: Pure ActionSQL (No-Embedder)`**: Deterministic zero-neural `Hash + HSV` + 3D-size matcher, zero network/model download, zero extra VRAM, `< 1 s` full test suite.
- **Formal Benchmarks (`B1: Dense-RAG` & `B4: Hybrid` in M0.5 / M1 / Real FR3 on Dual RTX 5090)**: Identical multimodal 256-dim MRL encoder taking `(SAM3 crop + object phrase)`:
  - **Primary**: `WeMM-Embedding-Omni-0.9B` (FP8 `~1 GB`, isolated local `vLLM`/`SGLang` loopback at `127.0.0.1:8000`; `3B` if FP8 `Fast-RUA-27B` leaves headroom).
  - **Tight-VRAM Alternative**: `EmbeddingGemma 2` (440M text+image selective load, audio encoder disabled, `< 1 GB` VRAM, in-process compatible).
  - **Text-Only Ablation Anchor (`A3`)**: `BAAI/bge-small-en-v1.5` (33M ONNX).

---

## 6. Staged Execution Roadmap

### Stage 1 — M0.5: Leak-Free Local CPU Simulation & Core Plugin Verification
**Goal**: Build the production `fast_rua_memory` Python package and prove honest separation across all `5` orthogonal backends + `3` ablations locally on CPU before spending GPU hours.

- **Key Deliverables**:
  1. **Core Package (`src/fast_rua_memory/`)**: `schema.py`, `sqlite_store.py` (`WAL` + 5-table DDL with `embed_model`/`entity_vec_blob` + async single-writer queue + `200 MB` ring eviction), `resolver.py` (`oracle` + `B3` zero-neural `3D+HSV` + `B4` multimodal 256d + `IDSwitchNoiseInjector`), `safety.py` (object-local `measured_yaw` rotation + clamp + `dry_run` gate + `calib_hash`), `embedder.py` (`HashHsvEmbedder` + `WeMMLoopbackEmbedder` + `EmbeddingGemma2Embedder` + `OnnxBgeEmbedder`), `backends.py` (`B0`–`B4` + `A1`–`A3`), `hook.py` (`FastRUAMemoryHook` + `RobotProxyWrapper`).
  2. **Leak-Free Local Simulator Fix (`ADR-14`)**: Remove the legacy `0.52 * (true_offset - est)` oracle leakage that inflated `B0: No-Memory` to `93.68%` SR. Replace with realistic noisy local exploration:
     - Blind/noisy visual estimate on step 1 (`±3.5 cm` initial perception bias on hard-to-grasp geometries);
     - Coarse contact-direction feedback only when within touch radius (zero access to exact `true_offset`);
     - Tight `max_steps=4` budget + irreversible collision/knock-over termination (`Blocked` fault probability when colliding outside grasp envelope);
     - Stochastic `5%` gripper slip (`DROPPED`) to stress-test `fail_streak >= 2` soft invalidation vs. single-fail deletion.
  3. **Diagnostic Benchmark Matrix (`4` Regimes × `3` ID-Switch Noise Levels × `5` Seeds)**:
     - **Regime A (Repeated Calibration)**: Same objects across `6` episodes with non-trivial local grasp offsets.
     - **Regime B (Dynamic State & Offset Perturbation)**: Mid-session `object_state` flips, `2.5 cm` offset shifts, and simulated `OPERATOR_ABORT` / `calib_hash` resets.
     - **Regime C (Novel Paraphrased Sibling Transfer)**: Unseen object instances with paraphrased descriptions (e.g., `porcelain_cup` ← `ceramic_mug`) testing multimodal/semantic transfer (`B4: Hybrid` vs. `B3: Pure ActionSQL`).
     - **Regime D (Long-Horizon Distractor Scaling)**: `50 / 200 / 500` historical distractor receipts measuring SR, stale error, p95 retrieval latency (`ms`), and injected token count.
     - **Stress Axis**: Repeat Regimes A–D at `p_switch ∈ {0%, 10%, 20%}` via `IDSwitchNoiseInjector`.
  4. **Unit & Contract Tests (`pytest`)**: Verify `WAL` concurrency, `< 2 ms` async enqueue, `active`-protected ring eviction, object-local `measured_yaw` rotation round-trip (including `90°` / `180°` yaw turns), `embed_model` vector-space isolation, `5 cm` safety clamp, `OPERATOR_ABORT` immediate superseding, `calib_hash` epoch isolation, and `<= 150 / 120` token caps.

### Stage 2 — M1: Zero-Invasion `Fast-RUA` Wrapper & Multi-Episode Perturbed LIBERO
**Goal**: Validate the identical plugin package inside real `roboterax/Fast-RUA` + MuJoCo LIBERO under frozen `Qwen3.8-27B-RL` weights.

- **Key Deliverables**:
  1. **Zero-Invasion Launcher**: Mount `RobotProxyWrapper` around `Fast-RUA`'s `Robot._call`, wire `FastRUAMemoryHook` into episode start and fault-capture path, and expose read-only `memory` inside the Python kernel.
  2. **Multi-Episode Perturbed LIBERO Suite**: Extend vanilla per-episode-reset LIBERO with (a) repeated object tasks with fixed grasp-geometry quirks (Regime A), (b) mid-stream object-state / pose perturbation without full memory reset (Regime B), (c) held-out sibling objects (Regime C), and (d) pre-seeded historical SQLite noise (Regime D).
  3. **System Telemetry Audit**: Measure actual per-turn latency (`< 1 s` target), KV-cache prefix hit ratio before/after memory injection, host event-fallback trigger rate vs. proactive `memory.*` call rate, and end-to-end SR / steps-to-success across `B0`–`B4`.

### Stage 3 — M2: Real Franka FR3 + Robotiq 2F-85 Validation
**Goal**: Verify zero-shot real-world deployment safety, calibration hygiene, and repeat-trial efficiency on physical hardware.

- **Key Deliverables**:
  1. **Hardware Safety Drill (`ALLOW_MOTION=0` → `1`)**: Verify `5 cm` residual clamping, `table_guard` rejection of low z-targets, and `dry_run=True` reachability preflight prior to first reused grasp.
  2. **Calibration-Epoch Isolation Test**: Run calibrated repeat grasps under `fr3.local.json` hash A → modify camera extrinsic calibration (hash B) → confirm zero stale-offset execution on episode 1 of epoch B.
  3. **Live `OPERATOR_ABORT` Test**: Trigger `'q'` / `Ctrl+C` during an intentionally perturbed trajectory → confirm `outcome='OPERATOR_ABORT'` immediately marks prior `superseded` and prevents repeat approach on the next trial.
  4. **Wrist-Camera Lazy Inspection & Tabletop Benchmark**: Confirm 4-event `480p` wrist+external capture adds `< 2 ms` to control loop under `WAL` async writer, and run `3–5` real-world repeat/perturbed manipulation tasks comparing `No-Memory`, `Pure ActionSQL (No-Embedder)`, and `Hybrid (ActionSQL + Multimodal)`.

---

## 7. Pass / Kill Criteria & Risk Mitigations

### Pass / Kill Gates
- **M0.5 Pass**: On the leak-free simulator (`0%` ID-switch), `B0: No-Memory` SR sits in a realistic `40%–65%` band (not saturated at `93%+`); `B3: Pure ActionSQL` and `B4: Hybrid` reduce stale-action error by `>= 80%` vs. `B1: Dense-RAG` on Regimes B & D; `B4: Hybrid` beats `B3: Pure ActionSQL (No-Embedder)` by `>= 15 pp` on paraphrased/textured Regime C via multimodal sibling transfer; p95 SQLite retrieval stays `< 5 ms`.
- **M1 Pass**: On multi-episode perturbed LIBERO with frozen `Fast-RUA-27B` on dual RTX 5090, `B4: Hybrid (ActionSQL + Multimodal)` improves repeat/perturbed SR or cuts average steps by `>= 20%` over `B0: No-Memory`, outperforms `B1: Dense-RAG` under the identical embedder on dynamic perturbations, keeps `EntityResolver` **False Merge Rate `< 3%`**, multimodal encode **p95 latency `< 50 ms`**, median turn latency `< 1 s`, and KV-cache prefix breaks at `0` (excluding natural `conversation.py` image-window trims).
- **Kill / Pivot Trigger**: If `WeMM-Embedding-Omni-0.9B` loopback encode exceeds `50 ms` p95 or `EntityResolver` False Merge Rate exceeds `3%` under textured scenes, switch default to in-process `EmbeddingGemma 2` (440M text+image, 256d) or tighten the 3D `size` gate and high similarity threshold.

### Key Failure Modes & Mitigations

| Risk | Concrete Mitigation Built into Plan |
| :--- | :--- |
| Frozen non-thinking `Fast-RUA-27B` ignores new `memory.*` sandbox API | Host event-driven fallback (`ADR-08`) automatically injects priors/avoidances + `<= 1` frame on `Blocked`/`Dropped`/`2`-fail streaks |
| Occasional `5%` physical gripper slip wipes out a good calibrated prior | Soft invalidation (`ADR-07`) decays confidence on first slip and only supersedes on `fail_streak >= 2`, state flip, or `OPERATOR_ABORT` |
| Stale prior causes physical collision after camera bump on FR3 | `(robot_profile, calib_hash)` epoch isolation (`ADR-16`) + `5 cm` physical clamp + `table_guard` + `dry_run=True` preflight (`ADR-15`) |
| Keyframe JPEG encoding stalls `< 1 s` control loop or fills disk | Event-only 4-point capture (`480p`, q=80) + async single-writer `WAL` thread (`< 2 ms` enqueue) + `200 MB` ring buffer protecting `active` frames (`ADR-13`, `ADR-17`) |
| Reviewers challenge `Dense-RAG` fairness or `EntityResolver` ID-switch fragility | `UnifiedEmbedder` runs 2026-grade multimodal 256d embeddings (`WeMM-Embedding-Omni-0.9B` or `EmbeddingGemma 2` 440M) on dual RTX 5090 + `A3: Embedder Sensitivity` ablation (`ADR-09`, `ADR-10`, `ADR-12`) |
