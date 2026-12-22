# Research Brief: RUA + Agent Memory & Database-Backed Embodied Memory

## Problem & Motivation
- **Core Question**:
  1. In the rapidly emerging **Robot-Use Agent (RUA)** paradigm (late 2026), do concrete **RUA + Agent Memory** formulations exist, and what are their active bottlenecks?
  2. Specifically, where are the high-leverage **synergies (配合点)** for using **databases (SQLite / relational / temporal SQL / FTS5 / R\*Tree)** to store and query RUA memory—and how does this extend our `evomembench-agent` thesis (*Relational State Hygiene vs. Dense RAG*) from digital coding/tool agents to physical embodied agents?
- **Why Existing Approaches Fall Short**:
  - **Fragmented Memory Silos**: Current RUA memory works split into incompatible silos: static navigation atlases (`Nav-RUA`), dense visual keyframe embeddings for mobile manipulation (`Continual RUA`), episode-scoped sandbox variables (`Native-RUA`), or single-slot prompt demonstrations (`Self-Shot`).
  - **Missing Relational & Temporal Hygiene**: Dense visual memory (`Continual RUA`, `3D-Mem`, `DovSG`) cannot natively enforce physical world invariants (e.g., an object cannot be simultaneously `in(bin_A)` and `on(table)`, exact counting in opaque bins, or robot-vs-human causal authorship) without ad-hoc geometric heuristics.
  - **Unexploited RUA-Native SQL Interface**: Modern RUAs (`Fast-RUA`, `Native-RUA`, `Nav-RUA`, `ORA`) already execute inside a persistent Python sandbox or MCP tool server—meaning a relational SQLite backend with `R*Tree` + `FTS5` + bi-temporal validity intervals `[t_start, t_end)` + WAL concurrency can be queried natively via code/SQL with zero model retraining.

## Target Venue & Scope
- **Target Venues**: CoRL 2027 / RSS 2027 / NeurIPS 2027 / ICLR 2028 (Embodied Agents & Memory Systems).
- **Primary Benchmarks**:
  - **Manipulation & Episodic/Relational Memory**: `RoboMME` (ICML 2026 — counting, object permanence, authorship), `RoboDojo` (Memory & Long-Horizon splits), `LIBERO-PRO` / `LIBERO-Plus`.
  - **Sequential Mobile Manipulation & Cross-Session Memory**: `RoboCasa-Mem` (environment vs. process memory), `Continual RUA` sequential rearrangement suite (Isaac Sim / GRUtopia), `HabitatGS` lifelong navigation.
- **Compute / Execution Constraints**:
  - Cloud/CPU-first harness prototyping (Python `sqlite3` + FTS5 + R\*Tree + WAL + MCP tool server) + API/open-weight VLM RUA backbones (`DeepSeek-V4.1-Flash`, `Qwen`, `Native-RUA-9B`) before GPU simulation runs.

## Starting Assets
- **Cross-Track Synergy in Repo**: `evomembench-agent/` (`LexiSQL vs. DenseRAG` + Minimal Relational Hygiene Control).
- **Anchor Papers (Verified Dec 2026)**:
  - `Nav-RUA` (`arXiv:2612.20497`) — SQLite Persistent Scene Atlas over MCP (navigation-only).
  - `Continual RUA` (`arXiv:2612.31068`) — Persistent agent-robot runtime & evidence-backed memory for sequential mobile manipulation.
  - `Native-RUA` (`arXiv:2612.28879`) — State-versioned memory + guarded execution receipts + persistent Python sandbox.
  - `Self-Shot` (`arXiv:2612.20074`) — Online procedural demonstration memory with Slice/Judge/Compose/Revise probation.
  - `Etak` (`arXiv:2612.30218`) — Evolving Associative Memory (EAM) for navigation.
  - `GraphGit` (`arXiv:2612.13192`) — Append-only versioned 4D scene-graph commits with causal authorship (VLA/world-model pipeline).
  - `Traceable World State (TWS)` (`arXiv:2610.12033`) — Provenance-aware versioned state with referential integrity invariants.
