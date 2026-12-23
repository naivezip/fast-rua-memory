# Fast-RUA Quantified Action Memory Plan (6-Backend Controlled Study)

> **Project**: `rua-memory-agent` (`naivezip/auto-research`, branch `aris/rua-agent-memory` -> `main`)
> **Updated**: 2026-12-23
> **Locked Baseline**: `roboterax/Fast-RUA` (zero weight retraining; external context-space memory plugin)
> **Venue Strategy**: Two-stage execution — ship a clean Workshop / RA-L / ICRA / arXiv empirical benchmark first; if strong failure boundaries and a data-driven hybrid gain emerge, expand to a CoRL / RSS / NeurIPS D&B submission.

## 1. Research Question

When a code-driven manipulation Robot-Use Agent (`Fast-RUA`) persists **quantified robot action telemetry** (end-effector poses, object-relative offsets, gripper hold states, and execution receipts) across episodes:

1. How do orthogonal external memory paradigms (**No-Memory**, **Dense-RAG**, **LEXP-style**, **IOM-style**, **ActionSQL**, and **Hybrid**) compare on task success rate, retry count, and decision latency?

2. Under which exact task regimes (repeated object calibration, novel object generalization, long-horizon state overwrites) does each paradigm win or fail?

3. Can the observed failure boundaries yield a minimal, data-driven **Hybrid (SQLite + RAG)** policy that dominates single-backend alternatives?

## 2. Unified `MemoryBackend` Interface & `Fast-RUA` Hook Points

All 6 memory variants plug into `roboterax/Fast-RUA` through a single interface without touching model weights or low-level controllers:

* **Target `Fast-RUA` Files**:

  * `harness/src/rua_harness/robot/results.py` — capture structured execution receipts (success/error code, final EE pose, gripper width/hold flag, elapsed time).

  * `harness/src/rua_harness/runtime/records.py` — serialize step-level quantified action telemetry alongside task/object metadata.

  * `harness/src/rua_harness/runtime/episode.py` & `conversation.py` — call `retrieve()` at episode start (or post-failure retry) and `record()` after each tool/action execution, preserving `Fast-RUA`'s chronological turn append for KV-cache efficiency.

```
from dataclasses import dataclass
from typing import Any, Protocol

@dataclass
class ActionReceipt:
    episode_id: str
    step_idx: int
    task_name: str
    object_id: str
    action_name: str
    ee_pose_before: tuple[float, ...]   # (x, y, z, rx, ry, rz)
    ee_pose_after: tuple[float, ...]
    obj_rel_offset: tuple[float, float, float] | None
    gripper_closed: bool
    gripper_holding: bool
    success: bool
    error_code: str | None
    latency_ms: float
    timestamp_utc: str
    note: str = ""

class MemoryBackend(Protocol):
    name: str
    def retrieve(self, task_name: str, object_ids: list[str], query_text: str, k: int = 5) -> str:
        """Return a concise, token-budgeted context block for Fast-RUA."""
        ...
    def record(self, receipt: ActionReceipt) -> None:
        """Persist a verified execution receipt after action completion."""
        ...
    def reset_episode(self, episode_id: str) -> None:
        """Hook called on episode boundary (keeps cross-episode store intact)."""
        ...

```

## 3. Six Orthogonal Baselines (Controlled Comparison Matrix)

*Design rule*: Only include external context-space memory paradigms that map cleanly onto `Fast-RUA`'s unified `retrieve() / record()` interface. Low-level VLA sampling/weight methods (`TraceFlow`, `Retrieve-then-Steer`, `MemoryVLA`) are discussed in Related Work rather than distorted into an incompatible code-agent harness.

| ID | Backend | Closest Literature | Storage Structure | Retrieval Mechanism | Expected Strength / Weakness | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **B0** | `No-Memory` | Vanilla `Fast-RUA` (`2612.06021`) | None | None | Clean baseline; repeats trial-and-error on every episode. | 
| **B1** | `Dense-RAG` | Household RAG (`2504.21716`) | Embedded text logs of action receipts (Chroma / FAISS + BGE-M3 or lightweight local embedder) | Top-$k$ cosine similarity on task + scene text | Good fuzzy semantic recall; prone to stale-history pollution and repeated-object confusion. | 
| **B2** | `LEXP-style` | `LEXP` (`2610.41320`) | Structured $(o_t, a_t, r_t, o_{t+1})$ interaction tuples compiled into concise verbal physical lessons | Task/object-scoped lesson injection | Strong cross-object physical generalization; loses exact numeric offset precision. | 
| **B3** | `IOM-style` | `IOM` (`2607.23702`) | Instance-Object Procedure table keyed strictly by `object_id` | Exact instance-key lookup returning last verified procedure | Cuts redundant exploration steps on repeated instances; weak when unseen object IDs appear. | 
| **B4** | `ActionSQL` | **Core Structured Proposal** | SQLite relational schema storing quantified kinematic telemetry & receipt status + temporal ordering | Deterministic SQL (`WHERE object_id = ? AND success = 1 ORDER BY timestamp_utc DESC` + `AVG/LAST` offset aggregation) | Zero stale-state drift, exact numerical calibration, `<5ms` query latency; limited fuzzy generalization. | 
| **B5** | `Hybrid (SQLite + RAG)` | Data-Driven Synthesis | SQLite quantified telemetry + Dense vector index over task descriptions | Vector search finds semantically nearest task/object class -> SQLite pulls latest verified numeric offsets & failure guards | Candidate optimal policy balancing novel-object transfer with exact kinematic precision. | 

## 4. SQLite Schema for Quantified Action Telemetry (`ActionSQL`)

```
CREATE TABLE IF NOT EXISTS action_telemetry (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id      TEXT NOT NULL,
    step_idx        INTEGER NOT NULL,
    task_name       TEXT NOT NULL,
    object_id       TEXT NOT NULL,
    action_name     TEXT NOT NULL,
    dx              REAL,
    dy              REAL,
    dz              REAL,
    ee_x            REAL,
    ee_y            REAL,
    ee_z            REAL,
    gripper_closed  INTEGER NOT NULL,
    gripper_holding INTEGER NOT NULL,
    success         INTEGER NOT NULL,
    error_code      TEXT,
    latency_ms      REAL,
    timestamp_utc   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_obj_task_time
    ON action_telemetry (object_id, task_name, success, timestamp_utc DESC);

```

* **Receipt-Gated Write Rule**: Every action is logged with its true `success` and `gripper_holding` receipt (preventing hallucinated success from entering the "verified" slice), while failed attempts remain queryable as explicit negative constraints (`WHERE success = 0`) to avoid repeating bad offsets.

## 5. Evaluation Protocol & Task Regimes

To produce an actionable decision boundary rather than a single average score, evaluate all 6 backends across **4 diagnostic regimes** (first in a fast CPU mock harness, then on LIBERO multi-episode suites):

1. **Regime A — Repeated Object & Offset Calibration**: Same object encountered across 5–10 episodes with non-trivial grasp offsets; tests whether `ActionSQL` and `IOM-style` converge faster than `Dense-RAG`.

2. **Regime B — Dynamic State Overwrite / Anti-Stale**: Object pose, container state (open/closed), or target slot changes mid-session; tests resistance to outdated retrieval (`2504.21716` failure mode).

3. **Regime C — Novel Object / Semantic Transfer**: New object instance sharing functional category with prior episodes; tests whether `LEXP-style`, `Dense-RAG`, and `Hybrid` outperform strict key lookup (`IOM-style` / pure `ActionSQL`).

4. **Regime D — Long-Horizon Noise Scaling**: Inject 50–500 historical action records into the store; measure retrieval latency (ms), prompt token overhead, and accuracy degradation.

### Core Metrics

* **Success Rate (SR %)** per regime and overall

* **Steps-to-Success / Retry Reduction (%)** on repeat encounters (comparable to `IOM`)

* **Stale-Action Error Rate (%)** (actions conditioned on superseded object state)

* **Retrieval Latency (ms)** and **Injected Prompt Tokens** (preserving `Fast-RUA`'s `<1s` latency budget)

## 6. Execution Milestones

* **M0 (CPU Prototype, 1–2 days)**: Implement `MemoryBackend` + all 6 backends (`B0`–`B5`) in pure Python (`sqlite3`, lightweight local embeddings / BM25+dense mock) and run unit + synthetic 4-regime stress tests (100% reproducible without GPU).

* **M1 (`Fast-RUA` Harness Integration & LIBERO Runs)**: Wire `MemoryBackend` into `roboterax/Fast-RUA` (`episode.py`, `results.py`) and run multi-episode LIBERO evaluations under fixed token budgets.

* **M2 (Failure Taxonomy & Optimal Policy Analysis)**: Produce the 4-regime decision matrix, inspect where each backend breaks, refine `B5 (Hybrid)` based on empirical failure modes, and decide between Workshop/RA-L/arXiv submission vs. CoRL/NeurIPS D&B expansion.
