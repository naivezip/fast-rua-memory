# Proposal v0: ActionSQL-RUA — Versioned Relational SQLite Memory for Manipulation Robot-Use Agents

`[ARIS effort: balanced | assurance: draft | Stage: /research-refine Phase 1 (PROPOSAL_v0)]`

## 1. Metadata & Target Venue
- **Working Title**: *ActionSQL-RUA: Receipt-Gated Relational SQLite Memory for Long-Horizon Manipulation Robot-Use Agents*
- **Target Venue**: Tier-1 Workshop (NeurIPS/ICLR/CoRL/ICRA Agent Memory or Embodied AI Workshop, 4–8 pages) → Expandable to **IEEE RA-L / ICRA / IROS**
- **Cross-Track Link**: Embodied counterpart to `evomembench-agent` (*Relational State Hygiene vs. Dense RAG*).

---

## 2. Problem Anchor (Frozen)
Manipulation Robot-Use Agents (RUAs) operate in **physical environments mutated by their own actions and external disturbances** (e.g., relocating objects across sequential tasks, placing $k$ blocks into an opaque bin, tracking objects after container swaps, or distinguishing robot-moved vs. human-moved items).

Existing RUA memory designs leave a concrete gap:
1. **Static SQLite Atlases (`Nav-RUA`, `2612.20497`)**: Prove SQLite + MCP is lightweight and reloadable for RUAs, but assume static scenes—no state invalidation when objects move.
2. **Dense Visual Keyframe Memory (`Continual RUA`, `2612.31068`)**: Handles relocation via PE-Core embeddings + geometric overlap, but lacks relational invariants (cannot reliably count inside occluded containers, enforce exclusivity `in`/`on`, or query `author='robot'` vs. `'env'`).
3. **Versioned Scene-Graph World Models (`GraphGit`, `2612.13192`)**: Enforce `[t_s, t_e)` intervals and authorship, but require a custom-trained diffusion world model + VLA executor and degrade under real RGB-D perception due to entity ID switches (51.7% → 46.9%).

---

## 3. Method Thesis (One Falsifiable Sentence)
Equipping a code/MCP-based manipulation RUA with a **receipt-gated, versioned relational SQLite memory** (enforcing `[t_start, t_end)` validity intervals, physical exclusivity invariants, and `robot`/`env` authorship, backed by conflict-triggered visual keyframe verification) outperforms both flat/unhygienic SQL logs and dense visual keyframe RAG on history-dependent manipulation tasks, while remaining robust to moderate perception ID-switch noise—with zero model retraining.

---

## 4. Core Mechanism & Minimal Schema (~500 LOC Python `sqlite3`)

### 4.1 Four-Table SQLite Schema (with `FTS5` + `R*Tree` + WAL)
```sql
-- 1. Entities (with soft alias/confidence support for noisy perception)
CREATE TABLE entities (
    entity_id   TEXT PRIMARY KEY,
    canonical   TEXT NOT NULL,          -- e.g. 'green_cube_1', 'cola_can'
    category    TEXT NOT NULL,
    aliases_json TEXT DEFAULT '[]',     -- merged perception IDs
    last_x REAL, last_y REAL, last_z REAL,
    confidence  REAL DEFAULT 1.0,
    track_state TEXT CHECK(track_state IN ('active','occluded','missing','removed')),
    updated_step INTEGER NOT NULL
);

-- 2. Versioned Relations (append-only intervals, never silently overwritten)
CREATE TABLE relations (
    rel_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    subj_id     TEXT NOT NULL REFERENCES entities(entity_id),
    predicate   TEXT NOT NULL CHECK(predicate IN ('on','in','held_by','near','inside_opaque')),
    obj_id      TEXT NOT NULL REFERENCES entities(entity_id),
    t_start     INTEGER NOT NULL,
    t_end       INTEGER,                -- NULL = currently active
    author      TEXT NOT NULL CHECK(author IN ('robot','env')),
    receipt_id  INTEGER REFERENCES receipts(receipt_id),
    keyframe_id INTEGER REFERENCES keyframes(keyframe_id)
);

-- 3. Guarded Execution Receipts (deterministic robot-side state commits)
CREATE TABLE receipts (
    receipt_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    step        INTEGER NOT NULL,
    task_id     TEXT NOT NULL,
    action_type TEXT NOT NULL,          -- 'pick', 'place', 'open', 'move'
    target_id   TEXT REFERENCES entities(entity_id),
    dest_id     TEXT REFERENCES entities(entity_id),
    status      TEXT CHECK(status IN ('ok','slip','empty_grasp','stall','collision')),
    pre_kf_id   INTEGER REFERENCES keyframes(keyframe_id),
    post_kf_id  INTEGER REFERENCES keyframes(keyframe_id)
);

-- 4. Keyframes (visual evidence handles for lazy conflict verification)
CREATE TABLE keyframes (
    keyframe_id INTEGER PRIMARY KEY AUTOINCREMENT,
    step        INTEGER NOT NULL,
    cam_pose_json TEXT NOT NULL,
    rgb_path    TEXT NOT NULL,
    depth_path  TEXT,
    summary_txt TEXT                    -- indexed by FTS5 for lexical recall
);
```

### 4.2 Two Key Hygiene Mechanisms
1. **Receipt-Gated Deterministic Writes (Robot Authorship)**:
   - When the RUA executes a guarded motion (`pick`/`place`) and receives a `status='ok'` proprioceptive/contact receipt (as in `Native-RUA`), a SQL transaction atomically closes the prior active `on`/`in`/`held_by` row (`SET t_end = step`) and inserts the new active row with `author='robot'` and `receipt_id`.
   - Avoids relying on noisy visual re-detection for the robot's own actions; handles opaque containers naturally (`SELECT COUNT(*) FROM relations WHERE predicate='in' AND obj_id='opaque_bin' AND t_end IS NULL`).
2. **Conflict-Triggered Lazy Visual Verification (Handling Perception ID Switches & Human Edits)**:
   - Every active relation row links to its `keyframe_id`.
   - When a new observation contradicts an active SQL invariant (e.g., an object expected `on(table)` is missing, or the same canonical object appears at two locations), the DB raises a structured `INVARIANT_CONFLICT` payload containing the old `keyframe_id` and new frame.
   - The RUA runs **one targeted visual check**: either merges a perception ID split into `aliases_json` OR closes the stale row (`SET t_end = step`) and logs a new `author='env'` transition.

### 4.3 Minimal RUA Tool Surface (4 MCP / Python Calls)
- `mem_query(sql: str)` — Read-only SQL query (`SELECT` over `entities`, `relations`, `receipts`, `FTS5`, `R*Tree`).
- `mem_commit_receipt(action, target, dest, status, pre_kf, post_kf)` — Atomic receipt-gated state transition.
- `mem_log_observation(detections, keyframe_id)` — Ingests visual detections and returns any `INVARIANT_CONFLICT` alerts.
- `mem_inspect_keyframe(keyframe_id)` — On-demand RGB/depth inspection for conflict resolution or target verification.

---

## 5. Complexity Budget & Scope Limits
- **Codebase**: ~500 LOC pure Python (`sqlite3` stdlib + thin MCP/sandbox wrapper). Zero external vector DB server; zero VLM fine-tuning.
- **Deliberate Non-Goals (for Workshop / RA-L v1)**:
  - No full bi-temporal `valid_time` vs. `transaction_time` split (single world-step interval `[t_start, t_end)` + `author` only).
  - No physical robot hardware required for v1 Pilot (simulation + controlled perception-noise injection first).

---

## 6. Minimal Killer Pilot (4-Arm Controlled Ablation)
- **Benchmarks**:
  - **Track A (Relational Invariants)**: `RoboMME` 7 non-video tasks (counting in opaque bin, occluded cup swap permanence, robot-vs-human authorship).
  - **Track B (Sequential Relocation)**: Lightweight 8-task sequential rearrangement episodes (adapted from `Continual RUA` / `RoboCasa-Mem` protocol, no physical reset between tasks).
- **4 Experimental Arms (Same Frozen VLM Backbone & Executor)**:
  1. `No-Memory` (Vanilla episodic RUA)
  2. `SQL-Flat (Hygiene-Off)` (Append-only observation & action log in SQLite, no `[t_start, t_end)` closing, no exclusivity check, no authorship)
  3. `ActionSQL-RUA (Hygiene-On)` (Full receipt-gated `[t_start, t_end)` + exclusivity + `robot`/`env` authorship + conflict-triggered keyframe verification)
  4. `Dense-Visual-RAG` (CLIP/PE-Core top-$k$ keyframe retrieval baseline)
- **Stress Axis (Honest Boundary Analysis)**: Run Arms 2–4 under **both** (a) Clean/Oracle entity tracking and (b) Injected perception noise (10%–20% ID-switch & missed-detection rate) to plot the exact crossover boundary between relational SQL and dense visual RAG.
- **Pass / Kill Criterion**:
  - **Pass**: `ActionSQL-RUA` beats `SQL-Flat` and `Dense-Visual-RAG` by $\ge 15$pp on Track A (counting/permanence/authorship) and matches or beats `Dense-Visual-RAG` on Track B while cutting token usage by $\ge 25\%$, and retains $\ge 80\%$ of its gain under 15% injected ID-switch noise via conflict-triggered verification.
  - **Kill / Pivot**: If conflict-triggered verification fails to prevent cascading errors under 15% ID-switch noise (dropping below `Dense-Visual-RAG`), pivot from rigid relational tables to a hybrid keyframe-first index with SQL sidecar counters.

---

## 7. Expected Failure Modes
1. **SQL Generation Errors by Open-Weight VLMs**: Smaller VLMs may emit invalid SQL syntax or wrong `WHERE t_end IS NULL` filters. *Mitigation*: expose 3–4 parameterized helper views (`active_relations`, `bin_counts`, `robot_moves`) alongside raw `mem_query`.
2. **False-Positive Conflict Storms**: Noisy detectors constantly triggering `INVARIANT_CONFLICT` could blow up token/turn budgets. *Mitigation*: require 2-frame spatial persistence or confidence threshold before raising a conflict alert.
3. **Continuous Geometry Not Captured by Symbolic Predicates**: Fine contact geometry (e.g., exact peg-in-hole orientation) does not live in `on`/`in` relations. *Mitigation*: explicitly scope `ActionSQL-RUA` to **task-level episodic/relational memory**, delegating sub-centimeter motion to the RUA's calibrated 3D primitive / `keyframes`.
