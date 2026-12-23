# Fast-RUA Quantified Action Memory: Integration Blueprint & 3-Arm Experiment Plan (No-Memory vs. SQLite vs. RAG)

`[ARIS effort: balanced | assurance: draft | Stage: /experiment-plan + Fast-RUA Architecture Audit]`

## 1. Anchor Baseline: `roboterax/Fast-RUA` (`arXiv:2612.06021`)

Inspected directly from `roboterax/Fast-RUA/harness/src/rua_harness/`:
- **Execution Model**: CodeAct-style persistent Python session (`kernel/sandbox.py`, `kernel/worker.py`) per episode; VLM (`Qwen3.8-27B` RL or `Qwen3.5-9B/4B` SFT) runs in **non-thinking mode** (100–300 tokens/turn, `<1s` decision latency) and appends each turn chronologically in `runtime/conversation.py` to preserve **KV cache reuse**.
- **Tool Interface (`robot/proxy.py` → `robot/host.py` → `robot/results.py`)**:
  - Perception: `look`, `robot.find` (SAM3 mask), `robot.measure` (3D center + dimensions via depth or RGB geometry).
  - Control: `goto`, reachability check, gripper close/open with hold confirmation.
- **Episode & Logging Layer**: `runtime/episode.py`, `runtime/session.py`, `runtime/records.py`, `runtime/timing.py`.
- **Key Constraint for Memory Injection**:
  1. **Zero-Token Automatic Capture**: Do *not* ask the non-thinking SFT/RL model to manually write memory logs (hurts latency and deviates from SFT distribution). Capture quantifiable action telemetry automatically inside `robot/host.py` and `runtime/episode.py`.
  2. **KV-Cache Preservation**: Inject cross-episode priors at Turn 0 (`H_0`) in `runtime/conversation.py` so turns $k=1 \dots K$ keep 100% prefix KV-cache reuse; expose optional read-only Python helpers (`mem.*`) inside `kernel/sandbox.py` only when mid-episode lookup is needed.

---

## 2. Step-by-Step Integration Plan into `Fast-RUA`

### Step 1: Define the Quantifiable Action Telemetry Record (`rua_harness/memory/schema.py`)
Instead of storing vague natural-language summaries (which `Self-Shot` Table 6 showed recover only ~1/4 of action-grounded gains), capture **exact numeric kinematic & geometric fields** on every primitive call:

```python
@dataclass
class QuantifiedActionRecord:
    episode_id: str
    turn_idx: int
    step_idx: int
    task_name: str
    task_instruction: str
    action_type: str              # 'find' | 'measure' | 'goto' | 'grasp' | 'release' | 'lift'
    obj_label: str                # canonical or queried label, e.g. 'ceramic_bowl'
    # Object geometry (from robot.measure)
    obj_x: float | None
    obj_y: float | None
    obj_z: float | None
    obj_w: float | None           # bbox extent x
    obj_d: float | None           # bbox extent y
    obj_h: float | None           # bbox extent z
    # Commanded & executed kinematics (base frame)
    pre_eef_xyz: tuple[float, float, float]
    cmd_eef_xyz: tuple[float, float, float]
    post_eef_xyz: tuple[float, float, float]
    # Object-relative quantified offsets (transferable across layouts!)
    rel_dx: float | None          # cmd_x - obj_x
    rel_dy: float | None          # cmd_y - obj_y
    rel_dz: float | None          # cmd_z - obj_z
    pos_err_m: float              # ||post_eef_xyz - cmd_eef_xyz||_2
    # Gripper & contact outcomes
    pre_gripper_w: float
    post_gripper_w: float
    holding: int                  # 0 or 1 (from gripper hold feedback)
    reachable: int                # 0 or 1
    status: str                   # 'ok' | 'empty_grasp' | 'slip' | 'unreachable' | 'collision' | 'error'
    exec_ms: float
    episode_success: int | None   # backfilled at episode end (or self-judged in label-free mode)
```

### Step 2: Hook Automatic Action Capture in `robot/host.py` & `runtime/episode.py`
- **Action Hook (`robot/host.py`)**: Wrap `find`, `measure`, `goto`, and gripper calls with a lightweight decorator/interceptor that caches the latest `measure` anchor `(obj_label, obj_xyz, obj_dims)` and emits a `QuantifiedActionRecord` after each `robot/results.py` return (`<0.2 ms` overhead).
- **Episode Boundary Hook (`runtime/episode.py`)**: At episode termination, flush/commit the episode's records to the active `MemoryBackend` (`None` | `SQLiteBackend` | `RAGBackend`), recording `episode_success` (in train/streaming-feedback mode) or leaving `episode_success = NULL` and relying strictly on `holding`/`status` proprioceptive receipts (in zero-reward deployment mode).

### Step 3: Implement a Unified Pluggable `MemoryBackend` Interface (`rua_harness/memory/backends.py`)
All three experimental arms share the exact same interface and strict prompt token budget (`B_mem <= 300 tokens`):
```python
class MemoryBackend(Protocol):
    def write_episode(self, records: list[QuantifiedActionRecord]) -> None: ...
    def retrieve_turn0_prior(self, task_instruction: str, init_objects: list[dict], max_tokens: int = 300) -> str: ...
    def query_mid_episode(self, query_spec: dict) -> dict: ...
```

- **Arm 1 — `NoMemoryBackend` (Vanilla `Fast-RUA`)**: Returns `""` at Turn 0; no cross-episode persistence.
- **Arm 2 — `SQLiteMemoryBackend` (`ActionSQL`)**:
  - Single embedded `sqlite3` DB (WAL mode) with 3 tables: `action_events` (all numeric columns above), `object_states` (latest `[t_start, t_end)` relation/position for sequential tasks), and `action_fts` (`FTS5` virtual table on `task_instruction`, `obj_label`).
  - **Key SQL Advantage**: Deterministic filtering (`WHERE status='ok' AND holding=1 AND reachable=1`), numeric dimensional tolerance (`WHERE abs(obj_w - ?) < 0.04`), and exact statistical aggregation:
    ```sql
    SELECT obj_label,
           ROUND(AVG(rel_dx), 3) AS avg_dx,
           ROUND(AVG(rel_dy), 3) AS avg_dy,
           ROUND(AVG(rel_dz), 3) AS avg_dz,
           ROUND(AVG(post_gripper_w), 3) AS avg_grip_w,
           COUNT(*) AS n_ok,
           SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS n_fail
    FROM action_events
    WHERE action_type = 'grasp' AND status = 'ok' AND holding = 1
      AND abs(obj_w - :w) <= 0.04 AND abs(obj_h - :h) <= 0.04
    GROUP BY obj_label
    ORDER BY n_ok DESC LIMIT 5;
    ```
  - Also exposes a 1-line deterministic failure-avoidance summary (`top failure modes & unreachable z/offset bounds`) and exact intra-session counts (`SELECT COUNT(*) FROM object_states WHERE predicate='in' AND obj_id=? AND t_end IS NULL`).
- **Arm 3 — `RAGMemoryBackend` (`ActionRAG`)**:
  - Serializes the exact same `QuantifiedActionRecord`s into structured text chunks and indexes them in a local dense vector store (`FAISS` + `bge-small` / `all-MiniLM-L6-v2` embeddings).
  - Retrieves top-$k$ chunks by cosine similarity to `task_instruction + init_objects`, truncated to the exact same `max_tokens = 300` budget.

### Step 4: Wire Memory Retrieval into `runtime/conversation.py` & `kernel/sandbox.py`
- **Turn-0 Prior Injection (`runtime/conversation.py`)**: Right after initial `H_0` assembly, append the retrieved `<= 300`-token block under `[QUANTIFIED_ACTION_MEMORY]`. Because this sits inside `H_0`, KV cache reuse for turns $1 \dots K$ is untouched.
- **Optional Mid-Episode Helper (`kernel/sandbox.py`)**: Expose `mem.get_grasp_prior(obj_label, dims)` (backed by SQLite or RAG depending on the active arm) inside the persistent Python session namespace alongside `robot`, so `Fast-RUA`'s Python code can directly consume numeric offsets (`dx, dy, dz`) without parsing prose.

---

## 3. Theoretical & Empirical Contrast: No-Memory vs. SQLite vs. RAG

| Dimension | Arm 1: No-Memory (`Fast-RUA`) | Arm 2: SQLite (`ActionSQL`) | Arm 3: Dense RAG (`ActionRAG`) |
| :--- | :--- | :--- | :--- |
| **Quantified Offset Transfer** (`rel_dx, dy, dz`, `grip_w`) | None (re-guesses from scratch every episode) | **Exact numeric `AVG`/`MEDIAN` over `status='ok'` rows** | Raw text top-$k$ chunks; LLM must mentally parse & average floats in non-thinking mode |
| **Failure-Mode Filtering** (`empty_grasp`, `unreachable`) | None | **Deterministic `WHERE status='ok' AND holding=1`** (zero near-miss poisoning) | **High near-miss poisoning risk**: `"status=empty_grasp"` has nearly identical embedding to `"status=ok"` |
| **Numeric / Dimensional Range Queries** (`abs(w - w0) < 0.04`) | None | **Native SQL range predicates & `R*Tree`** | **Structurally blind** to numeric inequalities in dense vector space |
| **Exact Counting & Active State** (opaque bin / multi-step) | Context-window only (drifts over long horizon) | **Exact `COUNT(*)` / `WHERE t_end IS NULL`** | Approximate / frequently double-counts or retrieves stale placements |
| **Open-Vocabulary / Synonym Recall** (`"red mug"` vs `"crimson cup"`) | N/A | **Weaker** (relies on exact label / `FTS5` lexical overlap unless alias table added) | **Stronger** (semantic cosine similarity bridges paraphrases naturally) |
| **Retrieval Latency & Compute** | 0 ms | **`< 1 ms` CPU** (preserves `<1s` real-time RUA budget) | `20–80 ms` embedding + ANN search (adds GPU/CPU contention with vLLM + SAM3) |
| **KV-Cache Impact** | Baseline | Same `H_0` prefix (`<= 300` tokens), zero mid-episode cache break | Same `H_0` prefix (`<= 300` tokens), but lower information density per token |

---

## 4. Claim-Driven Experiment Plan (`M0 -> M3`)

### Frozen Claims
- **C1 (Action-Memory Value)**: Storing quantifiable action telemetry (`rel_xyz`, `grip_w`, `holding`, `status`) improves `Fast-RUA` success rate and reduces per-episode turns/retries on streaming manipulation tasks over `No-Memory`.
- **C2 (SQLite > RAG on Quantified Kinematics & State)**: Under matched token budget (`<= 300` tokens), `ActionSQL` outperforms `ActionRAG` on precision grasp-offset reuse, failure-avoidance (zero near-miss poisoning), and exact counting/relocation, while adding `<1 ms` retrieval latency.
- **C3 (Honest Boundary — Synonym Regime)**: On paraphrased/unseen object names without exact lexical overlap, vanilla `ActionSQL` loses recall to `ActionRAG`, motivating a minimal `FTS5 + Alias` or hybrid fallback.

### Run Order
1. **M0 Sanity (CPU-only, Sandbox Runnable)**:
   - Implement `QuantifiedActionRecord`, `SQLiteMemoryBackend`, and `RAGMemoryBackend` (~450 LOC).
   - Replay synthetic/logged `Fast-RUA` trajectories with injected `empty_grasp` near-misses and dimensional shifts to verify: (a) SQLite latency `<1 ms`, (b) 0% failed-grasp leakage in SQLite vs. measured near-miss leakage rate in RAG, (c) exact `COUNT(*)` accuracy.
2. **M1 Baseline Reproduction (`No-Memory`)**:
   - Run `Fast-RUA-9B-SFT` (or `Fast-RUA-27B-RL`) via `examples/eval/eval_libero.sh` on `LIBERO-PRO` / `LIBERO-Spatial` (streaming 20–50 layouts per task, 3 seeds) and `RoboLab` subset; verify baseline SR, turns/episode, and per-turn latency (`<1s`).
3. **M2 Main 3-Arm Comparison (`No-Memory` vs. `ActionSQL` vs. `ActionRAG`)**:
   - Same frozen checkpoint, same streaming task order, same `max_tokens = 300` memory budget.
   - **Task Suites**:
     - Suite 1 (Precision & Grasp-Offset Reuse): `LIBERO-PRO` / `RoboLab` repeated object categories across randomized layouts.
     - Suite 2 (Sequential / Counting / Relocation): Multi-task no-reset sequence (e.g., pack $N$ items, relocate object A then place B beside A).
     - Suite 3 (Synonym Stress Test): Paraphrased object names to honestly measure the SQLite vs. RAG crossover point.
   - **Metrics**: Task Success Rate (SR), Avg Turns / Episode, Retry / Empty-Grasp Rate, End-to-End Decision Latency (ms), Memory Retrieval Latency (ms), Token Consumption.
4. **M3 Ablations**:
   - `ActionSQL` without `WHERE status='ok'` filter (isolates failure-filtering gain).
   - `ActionSQL` storing absolute world coords vs. object-relative offsets `rel_dx, dy, dz` (isolates geometric transferability).
   - `ActionSQL` with vs. without `episode_success` (proves proprioceptive `holding`/`status` receipts alone suffice in zero-reward deployment).

### Pass / Kill Criteria
- **Pass**: `ActionSQL` improves SR by $\ge 5$pp over `No-Memory` on streaming tasks and beats `ActionRAG` by $\ge 5$pp on precision/counting suites (with lower empty-grasp retry rate and `<1 ms` retrieval overhead).
- **Kill / Pivot**: If `Fast-RUA`'s non-thinking SFT policy ignores Turn-0 numeric priors in `H_0` (zero delta between all 3 arms), shift injection from prose in `H_0` to **direct Python variable pre-population** (`GRASP_PRIORS = {...}`) inside `kernel/sandbox.py` so the code-generating model uses it natively.
