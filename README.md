# fast-rua-memory

Quantified action memory plugin and controlled evaluation suite for **Fast-RUA** (`roboterax/Fast-RUA`, arXiv:2612.06021), designed to cover local simulation (`M0.5`), multi-episode LIBERO (`M1`), and real-world **Franka FR3 + Robotiq 2F-85** deployment (`M2`) with zero model weight retraining and sub-second KV-cache preservation.

## Repository Structure

This repository contains the core architecture & execution plan documents (`MOTIVATION.md`, `DECISIONS.md`, `PLAN.md`) alongside the latest **supplemental experiment report** and **cross-pose grasp residual validation design** under `experiments/memory/` and `harness/` (earlier exploratory drafts and the initial leaky M0 prototype remain preserved in git history up to commit `0797040`).

| Document / Path | Role | What It Covers |
| :--- | :--- | :--- |
| [MOTIVATION.md](./MOTIVATION.md) | 动机与文献定位 | `Fast-RUA` 单回合记忆盲区、与 Codex Skydive 架构对照、文献差距与收敛脉络 |
| [DECISIONS.md](./DECISIONS.md) | 架构决策记录 (ADR) | 全部 17 项已锁定决策（Q1–Q17）：选定方案、否决备选、理由与回看触发条件 |
| [PLAN.md](./PLAN.md) | 完整设计与实施计划 | 零侵入 `Robot._call` 包装协议、单文件 `WAL` SQLite Schema、软失效状态机、安全护栏、5 组对照与 M0.5 → M1 → 真机路线图 |
| [RESIDUAL_VALIDATION.md](./experiments/memory/supplement/RESIDUAL_VALIDATION.md) | 抓取残差跨位姿验证方案 | 最新待验证问题与 4 项拟议实验设计（优先实验二与实验四）、B4 前 300 局朝向覆盖盘点与判定标准（四项拟议实验尚未执行） |
| [FALLBACK_PLAN.md](./experiments/memory/supplement/FALLBACK_PLAN.md) | 残差验证失败的退路设计 | 按实验一～四失败模式（F1–F5）分流的五条递进退路、各退路 Kill Gate 与实验二/四前置观测埋点 |
| [REPORT.md](./experiments/memory/supplement/REPORT.md) | 已完成的补充实验报告 | BGE / EmbeddingGemma 2 / WeMM 身份匹配与编码时延、M0.5 配对消融、物体旋转几何复核与新增 27B 闭环对照 |
| [supplement/README.md](./experiments/memory/supplement/README.md) | 数据索引及复核说明 | 补充实验原始数据索引（`experiments/memory/supplement/results/`）、模型 SHA-256 清单与复核脚本（`verify.py`） |
| [policy.py](./experiments/memory/gemma_pro/policy.py) / [manifest.json](./experiments/memory/gemma_pro/manifest.json) | 本轮残差实现与任务清单 | EmbeddingGemma 2（0.95 阈值）残差实现及 B4 前 30 个完整任务清单 |
| [results.py](./harness/src/rua_harness/robot/results.py) | 测量结果定义 | Fast-RUA 测量结果结构体与 `grip_yaw` 定义 |

## Core Architecture At a Glance

- **Zero-Invasion Integration**: Intercepts `Fast-RUA`'s unified `Robot._call()` proxy boundary without modifying upstream `roboterax/Fast-RUA` source files.
- **Quantified Object-Relative Memory**: Stores hardware-receipt-gated 3D grasp residuals `(dx, dy, dz, dyaw)` in the object-local `measured_yaw` rotated frame and grasp flags (`pitch, roll, grip_width, gentle, contact`) relative to `robot.measure()`, scoped by `(robot_profile, calib_hash)`.
- **Hybrid Two-Stage Read Path**: Injects a strictly bounded `<= 150 token` summary at episode start (`H_0`) to preserve chronological KV-cache prefix reuse, paired with host event-driven fallback on `Blocked` / `Dropped` / `OPERATOR_ABORT` (`<= 120 tokens` + `<= 1` lazy keyframe, max `2`/episode) and read-only sandbox helpers (`memory.prior()`, `memory.inspect_frame()`).
- **Single-File `WAL` SQLite + Lazy Keyframes**: Persists telemetry, versioned soft-invalidated priors (`active` / `superseded` + `avoid_offsets`), and wrist-priority 480p JPEG blobs (`<= 200 MB` ring buffer protecting `active` references) via a background single-writer queue (`< 2 ms` main-loop enqueue).
- **Real-Robot Safety First**: Physical residual clamping (`<= 5 cm`), `table_guard` clearance, `dry_run=True` preflight before first reuse, immediate `OPERATOR_ABORT` invalidation on `'q'` / `Ctrl+C`, and automatic calibration-epoch isolation on `fr3.local.json` hash changes.

## Roadmap

1. **M0.5 (Local Simulation & Core Verification)**: Replace the legacy leaky simulator with an honest local exploration physics benchmark (`5` orthogonal backends: `No-Memory`, `Dense-RAG [Multimodal]`, `LEXP-style`, `Pure ActionSQL [No-Embedder]`, `Hybrid [ActionSQL + Multimodal]` + `3` ablations including `A3: Embedder Sensitivity` × `4` regimes × `3` ID-switch noise levels `0%/10%/20%`), keeping `B3: Pure ActionSQL` zero-neural (`3D size + phrase + HSV`) while `B1: Dense-RAG` and `B4: Hybrid` share the identical 256-dim MRL multimodal encoder (`WeMM-Embedding-Omni-0.9B` or `EmbeddingGemma 2` 440M text+image on dual RTX 5090; `Hash + HSV` for offline CI).
2. **M1 (`Fast-RUA` + Multi-Episode Perturbed LIBERO)**: Mount the `_call` wrapper onto `roboterax/Fast-RUA` on a multi-episode non-resetting / perturbed LIBERO benchmark; verify zero-shot trigger rate, KV-cache hits, and `< 1 s` per-turn latency.
3. **M2 (Real Franka FR3 + Robotiq 2F-85)**: Validate calibration epoch switching, safety clamps + `dry_run`, live `OPERATOR_ABORT` soft-invalidation, wrist-camera lazy frame inspection, and repeat/perturbed tabletop manipulation.
