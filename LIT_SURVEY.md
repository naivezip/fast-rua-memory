# Literature Survey: Robot-Use Agents (RUA) × Agent Memory × Database Storage

*Survey Date: 2026-12-22 | Scope: Late-2026 RUA & Embodied Memory Literature (Oct–Dec 2026)*

## 1. Taxonomy by Memory Mechanism

### A. Database-Backed Spatial RUA Memory (Static World)
- **Nav-RUA** (`arXiv:2612.20497`, Dec 2026, Lei Zhang): Training-free RUA over a frozen VLM (`DeepSeek-V4.1-Flash`), shared MCP tool server, and a **reloadable canonical-frame SQLite Persistent Scene Atlas**. Stores two parallel layers inside SQLite: (1) metric-topological layer (log-odds occupancy grid + GVD frontiers) and (2) semantic keyframe layer (4D spatially hashed RGB-D keyframes annotated asynchronously by a non-blocking FIFO VLM worker).
  - *Key Result*: 63.0% SR / 40.2 SPL on R2R-CE OpenNav-100; 58.0% SR / 24.8 SPL on 100 MP3D ObjectNav. In sequential ObjectNav, queried retained atlas in 89/89 episodes with pre-existing maps and inspected stored RGB keyframes in 81/89.
  - *Gap*: Navigation-only; assumes static scenes (no manipulation-induced state mutations, no causal invalidation, no procedural skill memory).

### B. Evidence-Backed & Continual RUA Memory (Dynamic Mobile Manipulation)
- **Continual RUA** (*From Episodic to Continual Robot-Use Agents for Long-Horizon Mobile Manipulation*, `arXiv:2612.31068`, Dec 2026, Chenxin Ma et al.): Decouples intermittent VLM reasoning from continuous execution/perception via persistent world state $\mathcal{W}_t = (\mathcal{M}_{\text{scene}}, \mathcal{O}_{1:t}, \mathcal{A}_{1:t})$, combining shared BEV spatial access, proactive event coordination, and evidence-backed memory (PE-Core embeddings on full frame + 15 crops, geometric overlap checks linking historical observations to manipulation records without deleting past views).
  - *Key Result*: Raises sequential mobile manipulation completion from 91.7% → 99.2% (responses -62.3%, tokens -77.9%, travel -27.5%). Under fresh-session resets: 95.0% completion vs. 85.0% (`3D-Mem`) and 87.5% (`DovSG`), cutting travel by 25.3%–25.8% and tokens by 27.2%–36.1%. Transfers to HabitatGS lifelong navigation (SR 34.0% → 47.3% with GPT-5.6 Terra; 83.3% with GPT-6.1 Sol).
  - *Gap*: Relies on dense PE-Core visual embeddings + ad-hoc geometric overlap rather than relational/SQL state hygiene; evaluates magic pick-and-place only; lacks relational invariants (counting, occlusion permanence, robot-vs-human authorship) and procedural memory.

### C. Episode-Scoped State-Versioned Sandbox Memory (Manipulation RUA)
- **Native-RUA** (`arXiv:2612.28879`, Dec 2026, Zidong Wang et al.): Open-weight 9B VLM post-trained (CPT + SFT + online RL) to write 3D-anchored Python subgoals from pure RGB. Uses guarded execution receipts, persistent Python sandbox, **state-versioned memory** (carries forward usable 3D anchors and marks older observations for refresh after scene changes), and 32k bounded context projection.
  - *Key Result*: 51.3% on RoboDojo, 55.6% randomized RoboTwin 2.0, 84.4% mean across LIBERO/LIBERO-PRO/LIBERO-Plus; 0.75s quantized call latency on RTX 5090.
  - *Gap*: Episode-scoped in-memory Python state only; no persistent cross-session database, no SQL/relational queries over receipts or multi-task experience.

### D. Procedural / Experience-Reuse RUA Memory (Cross-Episode)
- **Self-Shot ICL for RUA** (`arXiv:2612.20074`, Dec 2026, Qihao Zhao et al.): Builds and revises its own in-context demonstration online without expert demos, rewards, or weight updates via Slice → Judge → Compose → Revise (probation & retirement after $R=3$ consecutive misses).
  - *Key Result*: With GPT-6.2 Astra (medium) on 42 RoboDojo tasks, raises zero-shot RoboICL from 40.91 → 53.82, with the largest gain on Memory tasks (44.42 → 71.79). Verbal lessons alone recover only a quarter of the gain (53.8 vs. 65.6 full Self-Shot on 9-task ablation).
  - *Gap*: Holds only a single active demonstration slot per task stream in prompt context; no indexed multi-task/multi-object procedural database or world-state coupling.
- **OpenSauce** (`arXiv:2612.17072`, Dec 2026): Distills local RUA development experience into platform-agnostic transferable task skills separated from platform-bound environment MCPs.
- **Etak** (`arXiv:2612.30218`, Dec 2026, Yuxuan Yan et al.): **Evolving Associative Memory (EAM)** retains raw trajectories, frames, and outcomes, associating fragments across tasks by semantic region to infer untraversed shortcuts (+25.0% SR on HM3D-OVON, +24.2% LLM-Match on A-EQA, +29.4%–39.1% SR on MMI-Nav).

### E. Versioned Relational / Provenance State Stores (Adjacent Embodied Systems)
- **GraphGit** (`arXiv:2612.13192`, Dec 2026, Xin Long et al.): Append-only versioned 4D scene-graph commit log with typed diffs (`on`, `in`, `near`, `held_by`), validity intervals $[t_s, t_e)$, causal authorship (`robot` vs. `env`), and exact set-comparison progress checking.
  - *Key Result*: 66.5% on 7 non-video RoboMME tasks vs. 23.0% memoryless $\pi_{0.5}$ and 51.3% `MemER`; full history roughly doubles success over snapshot (64.7% vs. 33.0%).
  - *Gap*: Not an RUA (coupled to a fine-tuned LLaDA-8B diffusion world model + $\pi_{0.5}$ executor); relies on privileged simulator updates (camera-only learned segmenter drops to 46.9% due to identity switches).
- **Traceable World State (TWS)** (`arXiv:2610.12033`, Oct 2026, Zoe Li): Versioned entity/relation/observation/confidence state with referential integrity invariants and SHA-256 hash-chained JSONL logs (exact replay on 103 Unitree G1 trajectories, 412/412 corruption detection, 1.72% overhead).
  - *Gap*: Explicitly non-goal for planning, RUA tool querying, or multi-writer concurrency.

### F. RUA Foundations & Systems Context
- **ORA** (OpenReview `Z3d0gg7uU0`, Nov 2026): Zero-shot RUA harness; DeepSeek-V4.1-Flash achieves 69.2% success.
- **PEAR** (`arXiv:2611.18562`, Nov 2026): RURL (GRPO) on Qwen3.8-27B reaching 74.4% LIBERO, 60% real YAM robot.
- **Fast-RUA** (`arXiv:2612.06021`, Dec 2026): Persistent Python session + 3D geometry tools; 88.76% LIBERO, <1s decision latency.
- **SpecRUA** (`arXiv:2612.14929`, Dec 2026): Read-only & action speculation on ORA harness; up to -19.0% latency, -20.3% target output tokens.

## 2. Comparative Matrix

| System | arXiv / Date | Paradigm | Memory Store | Handles Manipulation Mutations? | Procedural / Skill Reuse? | Cross-Session DB? | Key Weakness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Nav-RUA** | `2612.20497` (Dec 26) | Navigation RUA | **SQLite** (Scene Atlas + MCP) | No (static scene) | No | **Yes** | Static assumption; no relational state diffs |
| **Continual RUA** | `2612.31068` (Dec 26) | Mobile Manip RUA | PE-Core embeddings + manip log | Partial (pick/place overlap) | No | **Yes** | Dense RAG + ad-hoc geometry; no relational invariants |
| **Native-RUA** | `2612.28879` (Dec 26) | Manip RUA (9B) | State-versioned Python sandbox | Within-episode only | No | No | Episode-scoped; no persistent DB |
| **Self-Shot** | `2612.20074` (Dec 26) | Manip RUA (ICL) | Single prompt demo slot | No world state | **Yes** (probation) | Within-stream | Single-slot; no queryable multi-task DB |
| **Etak** | `2612.30218` (Dec 26) | Navigation RUA | Associative trajectory graph | No | Route shortcuts | **Yes** | Navigation-only; no transactional state |
| **GraphGit** | `2612.13192` (Dec 26) | World Model + VLA | Append-only 4D scene-graph log | **Yes** (typed diffs + author) | No | Episode-scoped | Not an RUA; brittle to perception ID switches |
| **TWS** | `2610.12033` (Oct 26) | State Contract | Hash-chained JSONL snapshots | **Yes** (invariants) | No | Replay log | No agent query/retrieval layer |

## 3. Core Synthesis: The 4 Synergy Points (RUA × Agent Memory × Database)
1. **Bi-Temporal Relational State Hygiene (`SQLite` + `[t_start, t_end)` + Causal Authorship)**: Directly extends our `LexiSQL` relational-hygiene thesis into physical environments where invariants (`in`/`on`/`held_by`), opaque counting, and `robot` vs. `env` authorship cannot be solved reliably by dense visual RAG.
2. **Code-as-Query Native to RUA Sandboxes**: RUAs already write Python (`Fast-RUA`, `Native-RUA`) or invoke MCP (`Nav-RUA`); embedding `sqlite3` + `R*Tree` (3D spatial bbox) + `FTS5` (semantic) turns memory retrieval into exact, composable Python/SQL queries with zero retraining.
3. **Unified Tri-Memory Relational Schema**: Foreign-key coupling across (i) bi-temporal world state, (ii) append-only guarded execution receipts + keyframes, and (iii) probationary procedural/self-shot skills bridges the silo split among `Nav-RUA`, `Continual RUA`, `Native-RUA`, and `Self-Shot`.
4. **SQLite WAL Mode for Asynchronous / Speculative RUAs**: Enables lock-free snapshot reads during VLM reasoning (and `SpecRUA` drafting) concurrent with continuous background perception/keyframe writers (`Continual RUA`, `Nav-RUA`).
