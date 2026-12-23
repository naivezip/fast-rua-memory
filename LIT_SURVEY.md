# Literature Survey: Action Memory & External Storage for Manipulation RUAs

> **Project**: `rua-memory-agent` (`naivezip/auto-research`, branch `aris/rua-agent-memory` -> `main`)
> **Updated**: 2026-12-23
> **Research Focus**: Adding quantified robot action telemetry memory on top of a fixed code-driven manipulation RUA (`Fast-RUA`) and systematically comparing external memory paradigms (`No-Memory`, `Dense-RAG`, `LEXP-style`, `IOM-style`, `ActionSQL`, `Hybrid`).

---

## 1. Anchor RUA & Embodied Manipulation Foundations

| Paper | Venue / Date | Core Mechanism | Key Verified Metrics / Takeaways |
| :--- | :--- | :--- | :--- |
| **Fast-RUA** ([arXiv:2612.06021v1](https://arxiv.org/html/2612.06021v1)) | Dec 2026 (RobotEra RUA Team) | Non-thinking SFT + LIBERO GRPO RL (`Qwen3.8-27B`, `9B-SFT`, `4B-SFT`); chronological turn append for KV-cache reuse | **88.76%** LIBERO, **50.8%** zero-shot RoboLab-120, **70%** real Franka FR3, `<1s` decision latency. Locked baseline codebase (`roboterax/Fast-RUA`). |
| **Native-RUA** ([arXiv:2612.28879](https://arxiv.org/html/2612.28879)) | Dec 2026 | 9B VLM with guarded execution receipts and state-versioned episode sandbox | Highlights execution receipts as reliable ground truth for closed-loop manipulation. |
| **Continual RUA** ([arXiv:2612.31068](https://arxiv.org/html/2612.31068)) | Dec 2026 | PE-Core embeddings + manipulation log for cross-session continual learning | Completion **91.7% -> 99.2%**; **95.0%** fresh-session vs. 85.0% `3D-Mem` / 87.5% `DovSG`. |
| **Nav-RUA** ([arXiv:2612.20497](https://huggingface.co/papers/2612.20497)) | Dec 2026 | SQLite Persistent Scene Atlas + MCP | Demonstrates SQLite persistence for **static navigation** RUA, not dynamic manipulation kinematics. |
| **Self-Shot** ([arXiv:2612.20074](https://arxiv.org/html/2612.20074)) | Dec 2026 | Slice / Judge / Compose / Revise action-row demonstrations | Verbal lessons alone score **53.8** vs. **65.6** full Self-Shot on 9-task ablation—proving concrete action records outperform prose-only lessons. |
| **GraphGit** ([arXiv:2612.13192v1](https://arxiv.org/html/2612.13192v1)) | Dec 2026 | Versioned graph memory for structured state evolution | Relevant to state-overwriting / temporal validity in long-horizon tasks. |
| **MessyMem** ([arXiv:2609.15976v1](https://arxiv.org/html/2609.15976v1)) / **TWS** ([arXiv:2610.12033v1](https://arxiv.org/html/2610.12033v1)) | CoRL 2026 / Oct 2026 | Noisy/messy embodied memory management & temporal world state | Motivates explicit stale-record handling in dynamic scenes. |

---

## 2. Quantified Action, Trajectory & Procedure Memory

- **Try Once, Then Optimal (IOM)** ([arXiv:2607.23702v1](https://arxiv.org/html/2607.23702v1), Jul 2026): *De-Redundified Procedure Memory* (Instance-Object Memory). Keys abstracted manipulation procedures on **object instances** rather than raw visual state (directly contrasted with `RT-Cache` and `Retrieve-then-Steer`). Cuts manipulation operations by **16–30%** across 4 tasks (**20–33%** on repeat encounters); training-free VLM instantiation recovers **69–88%** of oracle savings. Explicitly formulates **"Recall in place of fine perception"** (e.g., recalling whether a bottle cap is unscrewed via instance key instead of brittle fine-grained vision).
- **TraceFlow** ([arXiv:2609.20646](https://arxiv.org/html/2609.20646), Sep 2026, J. Zhang et al.): *Guiding Frozen Flow-Matching Robot Policies with Success and Failure Traces*. Reuses both success and failure execution traces to guide frozen flow-matching manipulation policies at test time without weight updates.
- **Retrieve-then-Steer** (`arXiv:2605.10094`, May 2026, J. Zhao et al., cited in `TraceFlow` and `IOM`): *Online Success Memory for Test-Time Adaptation of Generative VLAs*. Aggregates successful action segments into an online action prior keyed on current state to steer generative VLA sampling.
- **ReuseMem** ([arXiv:2611.21115v1](https://arxiv.org/html/2611.21115v1), Nov 2026): *One Memory, Multiple Goals in Robot Manipulation*. Action-guided memory learning that records experience before later goals are known and reuses the same visual/temporal memory across changing manipulation goals (**+24.5 percentage points** joint goal completion over uniform memory).
- **Deployment-Time Intelligence Survey** ([arXiv:2612.03897v1](https://arxiv.org/html/2612.03897v1), Dec 2026): Explicitly separates **Experience Memory** (reusable patterns from success/failure and recovery histories) from **Action Memory** (retrieving prior action chunks / motion segments as priors) and warns that *"mismatched retrieval may directly propagate outdated or inappropriate behavior."*

---

## 3. Physical Execution Experience & Context-Space Adaptation

- **LEXP** ([arXiv:2610.41320v1](https://arxiv.org/html/2610.41320v1), Oct 2026, Yihan Zeng et al.): *Learning from Physical Experience: Context-Space Adaptation for Robotic Manipulation*. Fixes model weights, stores structured physical interaction evidence $e_t = (o_t, a_t, r_t, o_{t+1})$ (proposed action, execution result, physical consequence), and compiles reusable guidance into context. Across 12 manipulation tasks: **23/36** successful trials vs. **19/36** with raw memory alone and **2/36** for vanilla GPT-6 Astra.
- **RoboHarn-Evo** ([arXiv:2609.37583v1](https://arxiv.org/html/2609.37583v1), Sep 2026, S. Bao et al.): *Evolving Hierarchical Physical Knowledge for Self-Improving Robotic Manipulation*. Evolves hierarchical physical knowledge (HPK) across manipulation rollouts on RMBench; benchmarks against **Harness VLA** (`arXiv:2607.08448`, Jul 2026, Y. Zhang et al.: *Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents*).
- **Supplementary Pointers (Citation Mentions, Pending Full Read)**:
  - `SEEK` (`arXiv:2611.33915`, Nov 2026): self-evolution through execution knowledge.
  - `MemER` (ICLR 2026): experience retrieval for robot control.
  - `MemoryVLA` (`arXiv:2508.19236`): VLA internal memory architecture.

---

## 4. Embodied RAG vs. Structured / SQLite Memory Empirical Evidence

- **RAG-based Household Robot Manipulation** ([arXiv:2504.21716](https://arxiv.org/pdf/2504.21716), Apr 2025): Uses local **ChromaDB + BGE-M3** RAG over action and environment records for long-horizon household manipulation (Qwen2.5-32B reaches **91.3%** KB validity over 21 QA pairs / ~4000 tokens). **Key empirical motivation for our study**: explicitly concludes that RAG improves factual consistency in knowledge retrieval **but struggles with repeated object interactions and long histories**, making full-history queries impractical and failing on implicit queries.
- **Retrieval-Augmented Robots (RAR)** ([arXiv:2603.02688v1](https://arxiv.org/html/2603.02688v1), Mar 2026): *Retrieval-Augmented Robots via Retrieve-Reason-Act*. Applies RAG over visual/procedural assembly manuals for manipulation (zero-shot F1 **0.446** -> similar-example RAG **0.513** (+15.0%) -> exact full manual **0.537** (+20.4%) using 3x fewer pages than RAG Images), showing that structural precision beats retrieved volume.
- **Learning Personalized Agents from Human Feedback** ([arXiv:2602.16173v1](https://arxiv.org/html/2602.16173v1), Feb 2026): Directly benchmarks **SQLite Memory vs. FAISS Memory** on indoor mobile-manipulation **human preference** tasks (not quantified robot kinematics or execution receipts).

---

## 5. Research Positioning & Gap Synthesis

| Dimension | Closest Prior Work | Remaining Controlled-Study Gap (Our Target) |
| :--- | :--- | :--- |
| **Action Representation** | `LEXP` stores prose summaries of $(o_t, a_t, r_t, o_{t+1})$; `TraceFlow` / `Retrieve-then-Steer` store low-level VLA action chunks | Storing **quantified kinematic telemetry** (EE pose, object-relative offsets, gripper hold/force receipts) directly inside a code-driven manipulation RUA (`Fast-RUA`) |
| **Memory Paradigm Comparison** | `2504.21716` exposes ChromaDB RAG failure on repeated object interactions; `2602.16173` compares SQLite vs. FAISS on preference QA | No controlled, single-baseline study compares **No-Memory vs. Dense-RAG vs. LEXP-style vs. IOM-style vs. ActionSQL vs. Hybrid** on the same manipulation RUA harness |
| **Decision Boundary & Optimal Design** | Each paper evaluates its own memory backend in isolation | Mapping **task-regime win conditions** (repeated calibration vs. novel generalization vs. stale-state overwrite) to derive a data-driven optimal / hybrid memory policy |
