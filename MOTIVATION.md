# Motivation: External Quantified Action Memory for Fast-RUA

> **Baseline Anchor**: `Fast-RUA` (*Post-Training a Real-Time Robot-Use Agent*, RobotEra RUA Team, [arXiv:2612.06021](https://arxiv.org/abs/2612.06021), [`roboterax/Fast-RUA`](https://github.com/roboterax/Fast-RUA))
> **Cross-System Reference**: Codex Desktop Computer-Use Engine (`Skydive`, static client reverse-engineering by [gaocegege, Dec 2026](https://gaocegege.com/Blog/genai/codex-skydive))

---

## 1. Problem Anchor: Why Fast-RUA Needs Cross-Episode Action Memory

`Fast-RUA` solves two deployment walls of Robot-Use Agents (RUAs) — closed frontier API dependency and multi-minute chain-of-thought latency — by combining:
1. A persistent Python 3D perception and control harness (`robot.find` via SAM3, `robot.measure`, `robot.to_world`, `robot.goto`, `robot.gripper`, `robot.look`), which alone lifts untrained `Qwen3.8-27B` from `5.4%` to `20.0%` on RoboLab-120;
2. Non-thinking concise SFT (`~100–300` tokens/turn, 50:50 co-trained with thinking-enabled VQA using source-normalized loss) followed by LIBERO GRPO RL (`88.76%` LIBERO in `30` updates / `~650` GPU hours; `50.8%` zero-shot RoboLab-120; `70%` zero-shot real Franka FR3);
3. Strictly chronological turn-append context management (`vLLM` + `LMCache` KV-cache prefix reuse + `DFlash2` speculative decoding) keeping per-turn decision latency under `1 s`.

However, `Fast-RUA` has a structural blind spot across episodes and physical drifts:

1. **Episode-Boundary Amnesia (`Fast-RUA §3.1`)**: The runtime spawns a **fresh Python session** for every episode. Every calibrated 3D grasp offset, successful approach flag (`gentle`/`contact`), gripper hold receipt, and failed attempt disappears as soon as the episode terminates. Repeating an object forces the agent to re-pay the full trial-and-error cost.
2. **3D Perception & Calibration Fragility (`Fast-RUA §5`)**: The authors explicitly identify dependence on 3D perception (RGB-D noise, reflective surfaces, severe occlusion, and camera calibration drift) and weak failure recovery under fixed non-thinking mode as open limitations. When `robot.measure()` consistently returns a biased center or grasp angle on a specific mug handle, cap, or drawer pull, a stateless non-thinking policy repeats the same systematic error every episode.
3. **Zero-Retraining Deployment Constraint**: Updating VLM weights on every new tabletop object, gripper finger-pad wear, or camera bump is impractical. Any memory solution must operate **purely outside model weights**, preserve `Fast-RUA`'s chronological KV-cache prefix reuse, and stay well inside the `< 1 s` turn latency budget.

---

## 2. Engineering Inspiration from Codex Skydive (CUA → RUA Mapping)

Desktop Computer-Use Agents (CUAs) and embodied Robot-Use Agents (RUAs) decouple foundation-model reasoning from environment sensing and actuation. Analyzing OpenAI's native macOS CUA engine (`Skydive`) alongside `Fast-RUA` surfaces four transferable system principles and one critical domain divergence *(note: Skydive details reflect client-binary static analysis; the cross-system mapping below is our architectural synthesis)*:

| Engineering Axis | Codex Skydive (Desktop CUA) | Vanilla Fast-RUA (Embodied RUA) | Adopted Design in `fast-rua-memory` |
| :--- | :--- | :--- | :--- |
| **Loop Concurrency** | Full-duplex WebRTC (continuous H.264/Opus uplink + streaming `delta` commands) | Half-duplex synchronous Python turn loop (`look -> code -> execute -> feedback`) | Respect synchronous turn-append KV-cache discipline; never rewrite history prefixes mid-episode |
| **Perception Offloading** | Multi-display composition + Swift `ComputerUseCore` 9-pass AX-tree diffs | `robot.find` (SAM3) + `robot.measure` / `to_world` 3D geometry | Cache **object-relative 3D residuals** `(dx, dy, dz, dyaw)` against `robot.measure()`, never raw pixel guesses |
| **Conflict / Human Abort** | `EventTap` human preemption → release modifiers + `computer.input.nack`; `DisplayFrameFence` | Synchronous `Blocked` / `Dropped` mid-cell abort; `operator_stop.py` (`'q'`/`Ctrl+C`) | Treat `Blocked` / `Dropped` / `OPERATOR_ABORT` as first-class invalidation and negative-constraint triggers |
| **Local Storage & Lazy Media** | Local `WAL` SQLite (`user_version=4`): `state` with optimistic `state_revision`, encrypted VFS `files`, lazy `history_blobs` (`<= 8 MiB`) paged on demand | No cross-episode persistence; `conversation.py` dual-watermark image eviction (`90 -> 60` images) | Single-file `WAL` SQLite storing typed receipts, versioned priors (`active`/`superseded`), and wrist-priority 480p JPEG `keyframes` BLOBs (`<= 200 MB` ring buffer) pulled lazily only on faults |

**Key Domain Divergence**: Skydive's VFS stores mostly free-form Markdown notes (`memory.md`, `notes.md`) for desktop workflows. In physical manipulation, free-form prose loses millimeter-level kinematic precision (`Self-Shot`: `53.8` prose-only vs. `65.6` concrete action rows) and allows VLM hallucination to poison memory. Therefore, `fast-rua-memory` replaces model-authored prose notes with **hardware-receipt-gated, typed numeric telemetry** while keeping Skydive's single-file SQLite + optimistic versioning + lazy visual-blob pattern.

---

## 3. Literature Positioning & Research Gap

### 3.1 Anchor Literature Summary

| Paper | Date / Venue | Core Mechanism | Empirical Takeaway Relevant to Our Design |
| :--- | :--- | :--- | :--- |
| **Fast-RUA** ([2612.06021](https://arxiv.org/abs/2612.06021)) | Dec 2026 | 3D Python harness + non-thinking SFT + LIBERO GRPO RL (`Qwen3.8-27B`) | `88.76%` LIBERO, `50.8%` RoboLab-120, `70%` real FR3, `<1s` decision latency; fresh Python session per episode (no cross-episode memory) |
| **Native-RUA** ([2612.28879](https://arxiv.org/abs/2612.28879)) | Dec 2026 | Guarded execution receipts + episode-scoped state-versioned Python sandbox | Establishes hardware/proprioceptive execution receipts as trustworthy closed-loop ground truth |
| **Continual RUA** ([2612.31068](https://arxiv.org/abs/2612.31068)) | Dec 2026 | Dense PE-Core 15-crop embeddings + manipulation-aware staleness log | Strong cross-session mobile manipulation (`91.7% -> 99.2%`), explicitly avoids brittle object-graph DBs due to label-mismatch cascades |
| **Nav-RUA** ([2612.20497](https://huggingface.co/papers/2612.20497)) | Dec 2026 | SQLite Persistent Scene Atlas + MCP | Proves SQLite persistence fits RUAs cleanly, but scoped to **static navigation** without manipulation kinematic mutations |
| **Self-Shot** ([2612.20074](https://arxiv.org/html/2612.20074)) | Dec 2026 | Slice / Judge / Compose / Revise action-row demonstrations with probation | Verbal lessons alone score `53.8` vs. `65.6` concrete action records — directly motivating numeric action telemetry over prose-only lessons |
| **IOM** ([2607.23702](https://arxiv.org/abs/2607.23702)) | Jul 2026 | Instance-Object Memory keyed by object instance (*Try Once, Then Optimal*) | Cuts manipulation steps by `16–30%` (`20–33%` on repeats); formulates *"recall in place of fine perception"*, but assumes known instance keys and lacks soft anti-stale invalidation |
| **LEXP** ([2610.41320](https://arxiv.org/abs/2610.41320)) | Oct 2026 | Compiles $(o_t, a_t, r_t, o_{t+1})$ physical experience into verbal context lessons | `23/36` trials vs. `19/36` raw memory vs. `2/36` vanilla; strong category transfer, weak sub-centimeter numeric precision |
| **Household RAG** ([2504.21716](https://arxiv.org/pdf/2504.21716)) | Apr 2025 | ChromaDB + BGE-M3 dense RAG over robot action/environment logs | Explicitly exposes dense RAG degradation on **repeated object interactions** and **stale long histories** |
| **SQLite vs. FAISS** ([2602.16173](https://arxiv.org/abs/2602.16173)) | Feb 2026 | Direct SQLite vs. FAISS benchmark for mobile manipulation | Evaluates human **preference QA**, not quantified manipulation kinematics or execution receipts |
| **GraphGit** ([2612.13192](https://arxiv.org/abs/2612.13192)) | Dec 2026 | Append-only versioned 4D scene-graph commits with `[t_s, t_e)` + authorship | Demonstrates severe perception ID-switch vulnerability (`51.7% -> 46.9%` from 32 RGB-D ID switches), motivating our `EntityResolver` + noise-sweep design |
| **TraceFlow** (`2609.20646`) & **Retrieve-then-Steer** (`2605.10094`) | 2026 | Online success/failure action priors steering frozen generative VLAs | Low-level VLA sampling priors rather than code-driven Python RUA external memory |

### 3.2 Concrete Gaps Addressed by This Project

1. **Quantified Kinematic Telemetry vs. Prose & Dense Logs on One Locked RUA**: Prior work evaluates isolated memory backends across incompatible robots and policies. No controlled study compares `No-Memory`, `Dense-RAG (Multimodal)`, `LEXP-style` (verbal lessons), `Pure ActionSQL (No-Embedder)` (zero-neural receipt-gated SQLite), and `Hybrid (ActionSQL + Multimodal)` on the same zero-retrain `Fast-RUA` interface—cleanly isolating relational state hygiene (`Hybrid` vs. `Dense-RAG` under an identical embedder) from multimodal entity alignment/transfer (`Hybrid` vs. `Pure ActionSQL`).
2. **Honest Entity-Identity Boundary Under Perception Noise**: Strict key-lookup methods (`IOM`, naive SQL) assume oracle `object_id`s, while dense visual memories (`Continual RUA`) reject structured tables over label-switch cascades. Contrasting zero-neural `Pure ActionSQL` against multimodal-resolved `Hybrid` across `oracle` vs. `perception` modes and a controllable `IDSwitchNoiseInjector` measures the exact crossover boundary instead of hiding it.
3. **Real-Robot Safety & Calibration-Drift Hygiene**: Simulation memory papers ignore physical safety clamping, `dry_run` reachability preflight, human emergency-stop (`operator_stop`) contamination, camera calibration epoch shifts, and wrist-camera frame latency. Designing these invariants from day one ensures sim-to-real parity on Franka FR3.

---

## 4. Why We Converged from 4D World-State Graphs to Quantified Action Memory

Earlier exploratory notes in this line (`PROPOSAL_v0` / `RelRUA-SQL`, preserved in git history) considered building a full 4-table bi-temporal relational world-state graph (`entities`, `relations [t_start, t_end)`, `receipts`, `keyframes`) targeting opaque-bin counting and causal authorship. Self-audit (`NOVELTY_CHECK`) revealed two major risks if coupled directly to `Fast-RUA`:
- Combining `Nav-RUA` + `GraphGit` + `Continual RUA` into a heavy symbolic scene-graph DB invites an *"engineering mashup"* critique while fighting `Fast-RUA`'s natural strength (tabletop manipulation, repeat grasp calibration, and multi-step tool control).
- Rigid relational `COUNT(*)` / `in`/`on` invariants suffer cascading corruption under imperfect RGB-D segmentation without custom trackers.

We therefore deliberately converged on a **focused, high-leverage scope**:
- **Primary Store**: Quantified, object-relative manipulation telemetry and execution receipts (`ActionSQL`) plugged zero-invasively into `Fast-RUA`.
- **Retained Hygiene Primitives**: Minimal state versioning (`active` / `superseded`, `fail_streak`, `object_state` invalidation, `calib_hash` epochs) and Skydive-inspired lazy visual keyframes (`keyframes` BLOBs), without the overhead or fragility of a full 4D symbolic scene graph.
