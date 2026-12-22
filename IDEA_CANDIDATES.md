# Research Idea Candidates: Database-Backed Memory for Robot-Use Agents (RUA)

## Landscape Summary
As of December 2026, RUA + Agent Memory has split into four disconnected islands: `Nav-RUA` (SQLite for static navigation), `Continual RUA` (dense PE-Core visual embeddings + manipulation log for mobile manipulation), `Native-RUA` (episode-scoped state-versioned Python sandbox + guarded receipts), and `Self-Shot` (single-slot procedural demo with probation). Meanwhile, `GraphGit` and `TWS` show that append-only versioned relational diffs, validity intervals, and causal authorship are decisive for physical counting, occlusion permanence, and stall verification—yet neither is integrated into an RUA with a queryable database. This opens a clear, high-leverage research wedge extending our **Relational State Hygiene** thesis from coding agents to embodied RUAs.

## Ranked Candidates

| Rank | Idea Title | Core Mechanism | Novelty | Feasibility | Expected Gain | Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **RelRUA-SQL: Bi-Temporal Relational Hygiene vs. Dense Visual RAG for Continual RUAs** | Replace dense visual memory (`PE-Core`/`3D-Mem`/`DovSG`) with a bi-temporal SQLite (`R*Tree` + `FTS5` + `[t_s, t_e)` + `author` + guarded receipts) queried natively by RUA Python/MCP | **High** | **High** | High (completion + huge token/travel drop on dynamic/counting tasks) | Perception-to-SQL entity ID switches (same bottleneck as `GraphGit`) |
| **2** | **TriMem-SQLite: Unified World-Receipt-Skill Database for Self-Improving RUAs** | Single foreign-keyed SQLite DB coupling (1) bi-temporal world state, (2) guarded execution receipts, and (3) multi-task probationary `Self-Shot` / `OpenSauce` skills | **High** | Medium | High on multi-task continual streams | Harder to isolate credit across 3 coupled subsystems |
| **3** | **WAL-SpecRUA: Snapshot-Isolated SQLite WAL Memory for Asynchronous & Speculative RUAs** | Use SQLite WAL MVCC snapshots + optimistic version stamps (`rev_id`) to let speculative drafters (`SpecRUA`) and async perception workers (`Continual RUA`) run concurrently with zero stale-anchor race conditions | Medium-High | Medium | Medium-High (latency + safety under physical drift) | Narrower systems contribution unless paired with strong physical drift benchmark |
| **4** | **Checkable SQL-Diff Subgoals for Open-Weight RUAs** | Fuse `Native-RUA`'s Python subgoals with `GraphGit`'s checkable diffs expressed as SQL post-condition assertions (`ASSERT EXISTS(...)`) over the world-state DB | **High** | Medium | High (zero-verifier stall localization & recovery) | Requires clean perception-to-relation grounding |

---

## Detailed Cards

### Idea 1 (Top Recommendation): RelRUA-SQL — Do Continual Robot-Use Agents Need Dense Visual Memory? Deconfounding Bi-Temporal Relational Hygiene from Retrieval Backends
- **Thesis**: In long-horizon dynamic manipulation and mobile rearrangement, the primary driver of RUA memory performance is **bi-temporal relational state hygiene** (explicit `[t_start, t_end)` validity intervals, foreign-key exclusivity invariants, causal `robot`/`env` authorship, and receipt-triggered staleness invalidation in SQLite) rather than dense multimodal visual embeddings (`PE-Core`, `3D-Mem`, `DovSG`).
- **Why This Fits `naivezip/auto-research` Perfectly**: Direct embodied counterpart to our locked `evomembench-agent` Idea 4 (`LexiSQL vs. DenseRAG`), allowing a unified research narrative across digital coding agents and physical robot-use agents.
- **Closest Prior Work & Exact Delta**:
  - `Nav-RUA` (`2612.20497`): Uses SQLite for *static* navigation scenes only; no manipulation mutations, no bi-temporal `[t_s, t_e)` invalidation, no causal authorship.
  - `Continual RUA` (`2612.31068`): Handles manipulation staleness via *dense PE-Core 15-crop embeddings + geometric overlap*; does not test a clean relational SQLite hygiene baseline or relational-invariant tasks (counting, occluded permanence, human swaps).
  - `GraphGit` (`2612.13192`): Uses versioned 4D scene-graph diffs + authorship, but inside a *custom trained LLaDA-8B + VLA* stack rather than a general-purpose code/MCP RUA, and lacks an SQL/R\*Tree/FTS5 queryable DB.
- **Minimal Killer Pilot**:
  - Build a lightweight Python `sqlite3` (+ `R*Tree` + `FTS5`) RUA memory harness (~500 LOC) exposing 4 clean MCP/Python tools (`query_sql`, `commit_receipt`, `inspect_keyframes`, `spatial_radius_query`).
  - Run a 4-arm controlled ablation on `RoboMME` (non-video 7 tasks: counting, permanence, swap authorship) + a synthetic sequential mobile-manipulation rearrangement trace benchmark:
    1. `No-Memory` (Vanilla episodic RUA)
    2. `SQLite Hygiene-Off` (flat append-only observations, no `[t_s, t_e)` invalidation or authorship)
    3. `SQLite Hygiene-On` (bi-temporal validity intervals + exclusivity triggers + `robot`/`env` authorship + receipt links)
    4. `Dense-Keyframe RAG` (CLIP/PE-Core top-k retrieval baseline)
  - *Kill Criterion*: If `SQLite Hygiene-On` fails to outperform `Dense-Keyframe RAG` and `SQLite Hygiene-Off` by $\ge 10$ percentage points on dynamic relocation/counting/authorship tasks under noisy perception (not just privileged simulator state), pivot or narrow scope.
- **Failure Mode**: Perception identity switches (as observed in `GraphGit`, where learned RGB-D segmentation dropped success from 51.7% to 46.9% due to 32 ID switches). Mitigation: soft probabilistic entity-resolution table (`entity_aliases` / confidence decay) + fallback visual keyframe inspection (`Nav-RUA`/`Continual RUA` hybrid verification).

### Idea 2: TriMem-SQLite — Unified Spatial, Receipt, and Probationary Skill Memory in One Embedded DB
- **Thesis**: Unifying world state (`world_entities`, `world_relations`), execution receipts (`receipts`, `keyframes`), and cross-episode procedural demonstrations (`procedural_skills` with SQL-tracked `success_rate` and `miss_streak` probation) in one foreign-keyed SQLite database enables RUAs to retrieve *both* "where is object X now?" and "which verified subgoal code worked on similar layouts?" in a single join, outperforming siloed spatial-only (`Continual RUA`) or skill-only (`Self-Shot`) memories.
- **Closest Prior Work & Exact Delta**: Bridges `Continual RUA` (world memory only) + `Self-Shot` (`2612.20074`, single-slot procedural demo only) + `Native-RUA` (`2612.28879`, episode-scoped receipts only).
- **Minimal Killer Pilot**: Sequential multi-task stream on `RoboDojo` Memory + Long-Horizon tasks comparing Spatial-Only DB vs. Skill-Only DB vs. Unified TriMem-SQLite.
- **Failure Mode**: Prompt bloat from retrieving both world facts and skill snippets simultaneously; must enforce strict token budgets via SQL `LIMIT`/aggregation.

### Idea 3: WAL-SpecRUA — MVCC Snapshot-Isolated Database Memory for Asynchronous & Speculative RUAs
- **Thesis**: Coupling SQLite WAL (Write-Ahead Logging) with monotonic `world_rev` optimistic concurrency control lets `SpecRUA`-style speculative drafters and `Continual RUA`-style background perception workers read/write memory concurrently without blocking or executing actions on stale 3D anchors.
- **Closest Prior Work & Exact Delta**: Extends `SpecRUA` (`2612.14929`) and `Continual RUA` (`2612.31068`) with database-grade MVCC snapshot isolation and stale-read abort checks (`WHERE world_rev = ?`).
- **Minimal Killer Pilot**: Simulate asynchronous perception latency + mid-execution environment perturbations (human moving an object during LLM thinking) and measure stale-action failure rate and end-to-end latency with vs. without `world_rev` optimistic locking.
- **Failure Mode**: Only shows large gains in dynamic human-in-the-loop or high-latency cloud-VLM settings; static single-agent benchmarks won't trigger race conditions.

### Idea 4: SQL-Asserted Subgoals — Checkable Relational Post-Conditions for Code-Generating RUAs
- **Thesis**: Having a code-generating RUA (`Native-RUA` / `Fast-RUA`) emit a declarative SQL post-condition assertion alongside every Python motion cell provides a zero-verifier, deterministic progress & stall checker over the world-state DB, generalizing `GraphGit`'s fixed lexicon diff-check to open-ended Python RUA tasks.
- **Closest Prior Work & Exact Delta**: Generalizes `GraphGit` (`2612.13192`, fixed masked-diffusion diff vocabulary) to arbitrary open-vocabulary RUA Python subgoals via SQL post-conditions.
- **Minimal Killer Pilot**: Measure stall-detection F1 and recovery rate on injected grasp-slip / object-drop faults in LIBERO / RoboDojo compared to VLM-as-judge (`Glancer` / `Self-Shot Judge`).
- **Failure Mode**: VLM writes syntactically valid but semantically loose SQL assertions that pass spuriously.
