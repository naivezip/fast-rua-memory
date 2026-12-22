# Novelty Check & Critical Assessment: RelRUA-SQL (Dynamic Manipulation RUA + Bi-Temporal SQLite Memory)

`[ARIS effort: balanced | assurance: draft | review_independence: self-audit (provisional)]`

## 1. Overall Verdict

**Verdict: `NEEDS_REPOSITIONING`** (Borderline `INCREMENTAL` under the naive framing *"Bi-Temporal SQLite Memory for Dynamic Manipulation RUAs"*; upgrades to **`HIGH`** if repositioned around the **controlled deconfounding of relational hygiene vs. dense visual memory under imperfect perception** and **load-bearing bi-temporality for async/retroactive physical discovery**.)

---

## 2. Atomic Claims Extracted & Overlap Audit

| Claim ID | Atomic Claim | Overlap Risk | Closest Prior Work |
| :--- | :--- | :--- | :--- |
| **C1** | Using SQLite / SQL as a persistent memory store for robot/manipulation agents | **High (Crowded)** | `Nav-RUA` (`2612.20497`, SQLite Scene Atlas + MCP for nav RUA); `Embodied VideoAgent` (`2501.00358`, SQL object memory); `arXiv:2602.16173` (SQLite vs. FAISS on mobile manipulation preferences) |
| **C2** | Using validity intervals `[t_s, t_e)` / bi-temporal semantics (`valid_time` vs. `transaction_time`) and causal authorship | **Medium-High** | `GraphGit` (`2612.13192`, `[t_s, t_e)` + `robot`/`env` authorship on RoboMME); `Predictive 4D Belief` (`2609.39166v5`, validity intervals + evidence handles for evolving nav); `Dual-Path Memory` (`2608.21755v2`, bi-temporal DB for long-horizon agents, QA-only) |
| **C3** | Tracking manipulation-induced state mutations and interaction-derived properties across sequential tasks | **High (Crowded)** | `Continual RUA` (`2612.31068`, manipulation-linked staleness for continual mobile manipulation RUA); `MessyMem` (`2609.15976`, CoRL 2026, interaction-derived `locked`/`empty`/`heavy` + keyframes) |
| **C4** | **Unclaimed Delta**: Controlled deconfounding of bi-temporal relational hygiene vs. label-free dense visual memory (`Continual RUA`) inside code/MCP RUAs, explicitly solving the perception ID-switch failure mode via receipt-gated transitions + conflict-triggered visual verification | **Low (Strong Wedge)** | No existing work directly deconfounds relational SQL hygiene against dense visual keyframe memory in dynamic RUAs under both visual-relocation and relational-invariant/retroactive-discovery regimes |

---

## 3. Closest Prior Work Comparison Table

| Paper | Year / Venue | Overlap with `RelRUA-SQL` | Exact Technical Delta |
| :--- | :--- | :--- | :--- |
| **Nav-RUA** (`2612.20497`) | Dec 2026, arXiv | SQLite + MCP Persistent Scene Atlas for frozen-VLM RUA; async FIFO VLM worker | Static navigation only; no manipulation-induced invalidation, no bi-temporal revision, no relational exclusivity invariants |
| **Continual RUA** (`2612.31068`) | Dec 2026, arXiv | Continual mobile manipulation RUA across tasks/sessions with manipulation-aware staleness | Uses label-free dense PE-Core 15-crop embeddings + geometric overlap; explicitly avoids structured object-graph DBs due to label-mismatch cascades; does not test counting/occlusion/authorship invariants |
| **GraphGit** (`2612.13192`) | Dec 2026, arXiv | Append-only versioned 4D scene-graph commits with `[t_s, t_e)` and `robot`/`env` authorship | Coupled to a fine-tuned LLaDA-8B diffusion world model + $\pi_{0.5}$ VLA executor (not a code/MCP RUA); brittle under real RGB-D perception (51.7% → 46.9% from 32 ID switches) |
| **MessyMem** (`2609.15976`) | CoRL 2026 | Persistent scene-graph memory + keyframes + interaction-derived properties (`locked`, `empty`, `heavy`) | Scene-graph + VLM planner rather than bi-temporal SQLite RUA; no explicit `valid_time`/`transaction_time` split or SQL invariant conflict resolution |
| **Predictive 4D Belief** (`2609.39166v5`) | Dec 2026, arXiv | Validity intervals, candidate states, confidence, visual features, and evidence handles in evolving worlds | Navigation-focused belief state, not manipulation RUA with execution receipts or SQL relational hygiene |
| **Dual-Path Memory** (`2608.21755v2`) | Oct 2026, arXiv | Bi-temporal (`valid_time` vs. `transaction_time`) fast/slow-path auditable agent memory | Evaluated on conversational QA (`Mem0`), not embodied physics, 3D spatial grounding, or RUA manipulation |
| **Embodied VideoAgent** (`2501.00358`) & `2602.16173` | 2025–2026, arXiv | SQL / SQLite object & preference memory (incl. SQLite vs. FAISS comparison) | Static object/preference lookup; lacks bi-temporal state mutation, guarded receipts, and continual manipulation staleness |

---

## 4. Three Lethal Reviewer Attacks (Pre-Mortem)

1. **Attack 1 — "Engineering Mashup" (`Nav-RUA + GraphGit + Continual RUA`)**:
   - *Critique*: Combining `Nav-RUA`'s SQLite+MCP, `GraphGit`'s `[t_s, t_e)` + authorship schema, and `Continual RUA`'s mobile-manipulation setup looks like incremental system assembly unless it proves a sharp, non-obvious scientific claim.
2. **Attack 2 — "Garbage-In, Garbage-Out under Perception ID Switches"**:
   - *Critique*: `GraphGit` showed learned RGB-D segmentation drops success via 32 identity switches, and `Continual RUA` specifically rejected structured object-graph memory (`DovSG`, `MessyMem`) because label mismatches cascade across tasks. Rigid SQL foreign keys and `COUNT(*)` queries will silently corrupt if perception splits or mislabels one object.
3. **Attack 3 — "Bi-Temporal is a Buzzword unless `transaction_time ≠ valid_time` Matters"**:
   - *Critique*: Standard manipulation logs only need valid-time `[t_s, t_e)` (already in `GraphGit`). Calling it "bi-temporal" without scenarios where **observation/ingestion time diverges from physical event time** invites immediate pushback.

---

## 5. Positioning & Differentiation Strategy (How to Make It High-Novelty)

1. **Frame as a Controlled Deconfounding Study (Mirroring `evomembench-agent`)**:
   - Research question: *When does bi-temporal relational state hygiene outperform label-free dense visual memory in continual RUAs, and what minimal hybrid mechanism prevents perception-induced schema corruption?*
   - Benchmark across **two orthogonal regimes**: (a) visual relocation & incidental observation (`Continual RUA` regime) and (b) relational invariants where dense visual embeddings structurally fail (opaque counting, occluded swaps, `robot` vs. `env` authorship, and delayed discovery).
2. **Make True Bi-Temporality (`valid_time` vs. `transaction_time`) Load-Bearing**:
   - Target the two real physical RUA regimes where `t_valid ≠ t_tx`:
     - **Async Perception Lag**: Continuous robot motion + delayed background VLM/3D worker writes (`t_tx > t_valid`).
     - **Retroactive Perturbation Discovery**: Human moves/swaps an object out of view; robot discovers the contradiction later at `t_tx`, retroactively closing the prior belief interval while preserving audit lineage and logging `author='env'`.
3. **Solve the Perception-ID-Switch Trap via "Receipt-Gated + Conflict-Verified SQL"**:
   - **Receipt-Gated Deterministic Writes**: Use `Native-RUA`-style proprioceptive/contact execution receipts to deterministically commit `robot`-authored transitions (`held_by`, `in`, `on`) without relying on brittle visual re-ID.
   - **Soft Entity Aliases + Invariant-Triggered Visual Verification**: Keep `keyframe_id` handles on every SQL row; whenever a relational invariant fails (e.g., object observed in two places or absent at its active SQL location), trigger a targeted 1-turn visual inspection on the linked keyframe rather than blindly overwriting or failing.
