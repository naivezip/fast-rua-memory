# System Architecture & Staged Execution Plan

> **Repository**: `naivezip/fast-rua-memory`
> **Locked Baseline**: `roboterax/Fast-RUA` (`Qwen3.8-27B` non-thinking + 3D Python harness, zero weight retraining)
> **Scope**: `M0.5` (Leak-Free Local CPU Sim) → `M1` (Multi-Episode Perturbed LIBERO) → `M2` (Real Franka FR3 + Robotiq 2F-85)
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
        Resolver["EntityResolver (oracle | perception: Text + 3D Size + HSV + IDSwitchNoise)"]
        Guard["Real-Robot SafetyGuard (<=5cm Clamp + table_guard + dry_run + calib_hash)"]
        Embed["TextEmbedder (Hash for Unit Tests | CPU ONNX MiniLM/BGE for Formal Runs)"]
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
| `find(cam, text, ...)` | Raw query phrase, SAM3 `Mask` bbox/polygon, RGB image | Extract normalized phrase + lightweight HSV mask histogram; cache pending visual signature in episode scratchpad |
| `measure(target, ...)` | 3D `Thing(.center, .top, .size, .grip_yaw, .on_z)` | Run `EntityResolver.resolve(...)` to obtain `canonical_entity_id`; enqueue `measure` keyframe (wrist/external 480p); record baseline `measured_center` / `measured_yaw` |
| `goto(arm, xyz, ...)` | Target `xyz`, `pitch/yaw/roll`, `gentle`, `contact`, `dry_run`, returned `Move` | Compute object-relative residual `(dx, dy, dz, dyaw)` against latest `measure()` baseline; on approach before grasp, capture `pre_grasp` wrist+external frame; on `Blocked` / `Dropped` / `NotExecuted`, immediately log fault receipt + `fault_abort` frame and arm host event fallback |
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
    hsv_hist_json       TEXT,                   -- lightweight 24-bin HSV histogram over SAM3 mask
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
    dx                  REAL NOT NULL,          -- residual vs robot.measure().center (meters)
    dy                  REAL NOT NULL,
    dz                  REAL NOT NULL,
    dyaw                REAL NOT NULL DEFAULT 0.0, -- residual vs grip_yaw (degrees)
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

### 4.2 Dual-Mode `EntityResolver` (`ADR-04`, `ADR-09`)

- **`oracle` mode**: Direct deterministic mapping from simulator entity ID (`sim_obj_id`) → `canonical_entity_id`. Used to establish the clean retrieval upper bound.
- **`perception` mode** (zero-VRAM, `< 1 ms` CPU):
  1. Normalize `robot.find` noun phrase (`lowercase`, strip articles/adjectives to stem bucket).
  2. Filter candidate entities within `(robot_profile, category/phrase)` whose 3D `size` (`Thing.size`) is within `±25%` (or `±2.5 cm`).
  3. Score candidates by weighted combination of 24-bin SAM3-mask **HSV histogram cosine similarity** (`w=0.55`), normalized **3D size similarity** (`w=0.30`), and **3D world proximity** (`w=0.15`, disabled when episode resets layout).
  4. If top score `>= 0.78`: resolve to existing `canonical_entity_id` (recording soft alias if phrase differs). Else: register new `canonical_entity_id` and allow `Hybrid(SQL+RAG)` to pull sibling priors.
- **`IDSwitchNoiseInjector` (Benchmark Stress Axis)**: Wraps `EntityResolver` with configurable probability `p_switch ∈ {0.0, 0.10, 0.20}` (either splitting one true object into a phantom ID or colliding two sibling objects onto one ID) to plot exact degradation curves.

### 4.3 Real-Robot Physical Safety Guard (`ADR-15`, `ADR-16`, `ADR-17`)

1. **Residual Clamping**: Reject any retrieved `(dx, dy, dz, dyaw)` exceeding `|dx|, |dy|, |dz| <= 0.05 m` or `|dyaw| <= 30°` (configurable per `robot_profile`), falling back silently to raw `robot.measure()`.
2. **Table Clearance & Reachability Preflight**: Before executing a first-time reused prior on real FR3, verify `z_target >= table_z + clearance` (`table_guard`) and require/emit `goto(..., dry_run=True)` reachability check.
3. **Async Single-Writer Queue**: Main control thread copies resized `480p` RGB numpy frames into an in-memory bounded `queue.Queue(maxsize=32)` (`< 2 ms` enqueue). Dedicated daemon writer thread handles JPEG encoding (`q=80`), SQLite `WAL` inserts, and ring-buffer eviction; under queue pressure, drop `measure` frames first while always preserving `fault_abort` and `post_grasp`.

---

## 5. Controlled Comparison Matrix & Embedder Fairness (`ADR-10`, `ADR-12`)

### 5.1 Five Core Backends + Two `ActionSQL` Ablations

| ID | Variant | Retrieval & Storage Mechanism | Scientific Hypothesis Tested |
| :--- | :--- | :--- | :--- |
| **B0** | `No-Memory` | Stateless vanilla `Fast-RUA` | Zero-memory baseline (re-pays trial-and-error every episode) |
| **B1** | `Dense-RAG` | Top-$k$ cosine similarity over textified action logs (`TextEmbedder`) | Semantic fuzzy recall vs. stale-history pollution & repeat-interaction drift (`2504.21716`) |
| **B2** | `LEXP-style` | Category-scoped compiled verbal physical lessons (coarse rounded hints + failure notes) | Tests *"quantified numeric telemetry vs. prose-only lessons"* (`Self-Shot` / `LEXP`) |
| **B3** | `ActionSQL` | Receipt-gated `WAL` SQLite (`prior_versions` + soft invalidation + `avoid_offsets` + `calib_hash`) | Core structured exact-instance telemetry store (`< 5 ms` lookup, minimal stale error) |
| **B4** | `Hybrid (SQL+RAG)` | Exact `ActionSQL` first → `TextEmbedder` sibling fallback into `ActionSQL` verified residuals on miss | Balances exact repeated-object precision with novel-object semantic transfer |
| **A1** | `ActionSQL-NoAntiStale` | `B3` with soft-invalidation & state-flip versioning disabled (functionally `IOM`-equivalent) | Isolates value of versioned anti-stale hygiene on Regime B & D |
| **A2** | `ActionSQL-NoNegConstraints` | `B3` with `avoid_offsets` suppressed | Isolates value of explicit negative failure guards |

### 5.2 `TextEmbedder` Protocol (`ADR-12`)

- **Unit Tests / Offline CI**: Deterministic 128-dim character/word hash (`blake2b`), zero network/model download, `< 1 s` full test suite.
- **Formal Benchmarks (M0.5 Final Tables, M1 LIBERO, Real FR3)**: Local CPU ONNX semantic encoder (`sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`, `< 200 MB` RAM, `< 10 ms`/query), guaranteeing fair paraphrase/synonym generalization for `Dense-RAG` and `Hybrid`.

---

## 6. Staged Execution Roadmap

### Stage 1 — M0.5: Leak-Free Local CPU Simulation & Core Plugin Verification
**Goal**: Build the production `fast_rua_memory` Python package and prove honest separation across all `5` backends + `2` ablations locally on CPU before spending GPU hours.

- **Key Deliverables**:
  1. **Core Package (`src/fast_rua_memory/`)**: `schema.py`, `sqlite_store.py` (`WAL` + 5-table DDL + async single-writer queue + `200 MB` ring eviction), `resolver.py` (`oracle` + zero-VRAM `perception` + `IDSwitchNoiseInjector`), `safety.py` (clamp + `dry_run` gate + `calib_hash`), `embedder.py` (`HashEmbedder` + `OnnxEmbedder`), `backends.py` (`B0`–`B4` + `A1`–`A2`), `hook.py` (`FastRUAMemoryHook` + `RobotProxyWrapper`).
  2. **Leak-Free Local Simulator Fix (`ADR-14`)**: Remove the legacy `0.52 * (true_offset - est)` oracle leakage that inflated `B0: No-Memory` to `93.68%` SR. Replace with realistic noisy local exploration:
     - Blind/noisy visual estimate on step 1 (`±3.5 cm` initial perception bias on hard-to-grasp geometries);
     - Coarse contact-direction feedback only when within touch radius (zero access to exact `true_offset`);
     - Tight `max_steps=4` budget + irreversible collision/knock-over termination (`Blocked` fault probability when colliding outside grasp envelope);
     - Stochastic `5%` gripper slip (`DROPPED`) to stress-test `fail_streak >= 2` soft invalidation vs. single-fail deletion.
  3. **Diagnostic Benchmark Matrix (`4` Regimes × `3` ID-Switch Noise Levels × `5` Seeds)**:
     - **Regime A (Repeated Calibration)**: Same objects across `6` episodes with non-trivial local grasp offsets.
     - **Regime B (Dynamic State & Offset Perturbation)**: Mid-session `object_state` flips, `2.5 cm` offset shifts, and simulated `OPERATOR_ABORT` / `calib_hash` resets.
     - **Regime C (Novel Paraphrased Sibling Transfer)**: Unseen object instances with paraphrased descriptions (e.g., `porcelain_cup` ← `ceramic_mug`) testing real ONNX semantic transfer.
     - **Regime D (Long-Horizon Distractor Scaling)**: `50 / 200 / 500` historical distractor receipts measuring SR, stale error, p95 retrieval latency (`ms`), and injected token count.
     - **Stress Axis**: Repeat Regimes A–D at `p_switch ∈ {0%, 10%, 20%}` via `IDSwitchNoiseInjector`.
  4. **Unit & Contract Tests (`pytest`)**: Verify `WAL` concurrency, `< 2 ms` async enqueue, `active`-protected ring eviction, `5 cm` safety clamp, `OPERATOR_ABORT` immediate superseding, `calib_hash` epoch isolation, and `<= 150 / 120` token caps.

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
  4. **Wrist-Camera Lazy Inspection & Tabletop Benchmark**: Confirm 4-event `480p` wrist+external capture adds `< 2 ms` to control loop under `WAL` async writer, and run `3–5` real-world repeat/perturbed manipulation tasks comparing `No-Memory` vs. `Hybrid(SQL+RAG)`.

---

## 7. Pass / Kill Criteria & Risk Mitigations

### Pass / Kill Gates
- **M0.5 Pass**: On the leak-free simulator (`0%` ID-switch), `B0: No-Memory` SR sits in a realistic `40%–65%` band (not saturated at `93%+`); `ActionSQL` and `Hybrid` reduce stale-action error by `>= 80%` vs. `Dense-RAG` on Regimes B & D; `Hybrid` beats pure `ActionSQL` by `>= 15 pp` on paraphrased Regime C via ONNX transfer; p95 SQLite retrieval stays `< 5 ms`.
- **M1 Pass**: On multi-episode perturbed LIBERO with frozen `Fast-RUA-27B`, `Hybrid(SQL+RAG)` improves repeat/perturbed SR or cuts average steps by `>= 20%` over `No-Memory` while keeping median turn latency `< 1 s` and KV-cache prefix breaks at `0` (excluding natural `conversation.py` image-window trims).
- **Kill / Pivot Trigger**: If `perception` mode `EntityResolver` loses `> 50%` of `ActionSQL`'s gain under realistic `15%–20%` ID-switch noise despite HSV + 3D size matching, activate the fallback plan of adding a lightweight cropped visual embedding (`MobileCLIP` / quantized `SigLIP` on CPU) to `EntityResolver`.

### Key Failure Modes & Mitigations

| Risk | Concrete Mitigation Built into Plan |
| :--- | :--- |
| Frozen non-thinking `Fast-RUA-27B` ignores new `memory.*` sandbox API | Host event-driven fallback (`ADR-08`) automatically injects priors/avoidances + `<= 1` frame on `Blocked`/`Dropped`/`2`-fail streaks |
| Occasional `5%` physical gripper slip wipes out a good calibrated prior | Soft invalidation (`ADR-07`) decays confidence on first slip and only supersedes on `fail_streak >= 2`, state flip, or `OPERATOR_ABORT` |
| Stale prior causes physical collision after camera bump on FR3 | `(robot_profile, calib_hash)` epoch isolation (`ADR-16`) + `5 cm` physical clamp + `table_guard` + `dry_run=True` preflight (`ADR-15`) |
| Keyframe JPEG encoding stalls `< 1 s` control loop or fills disk | Event-only 4-point capture (`480p`, q=80) + async single-writer `WAL` thread (`< 2 ms` enqueue) + `200 MB` ring buffer protecting `active` frames (`ADR-13`, `ADR-17`) |
| Reviewers challenge `Dense-RAG` fairness | `TextEmbedder` protocol runs real CPU ONNX semantic embeddings (`all-MiniLM-L6-v2` / `bge-small-en-v1.5`) on all formal benchmarks (`ADR-12`) |
