"""Four-regime synthetic manipulation physics simulator for M0 CPU benchmarking.

Models a Fast-RUA closed-loop manipulation agent operating under a fixed step
budget (`max_steps=5`), non-trivial object grasp offsets, brittle fine-grained
state perception, execution jitter, and receipt-verified feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .schema import ActionReceipt, MemoryBackend


@dataclass
class SimObject:
    object_id: str
    category: str
    task_name: str
    true_offset: np.ndarray
    true_state: str


@dataclass
class EpisodeMetrics:
    regime: str
    backend: str
    episode_id: str
    success: bool
    steps: int
    stale_error: bool
    retrieval_latency_ms: float
    prompt_tokens: int


@dataclass
class RegimeSummary:
    regime: str
    backend: str
    episodes: int
    success_rate: float
    avg_steps: float
    stale_error_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_tokens: float


CATEGORY_BASE_OFFSETS: dict[str, tuple[float, float, float]] = {
    "ceramic_mug": (0.032, -0.018, 0.024),
    "plastic_bottle": (-0.012, 0.028, 0.042),
    "metal_drawer": (0.045, 0.005, -0.015),
    "wooden_block": (-0.026, -0.022, 0.018),
}

CATEGORY_TASKS: dict[str, str] = {
    "ceramic_mug": "grasp_and_place_mug",
    "plastic_bottle": "unscrew_and_lift_bottle",
    "metal_drawer": "pull_and_retrieve_drawer",
    "wooden_block": "pick_and_stack_block",
}


class ManipulationSimulator:
    """Deterministic seeded manipulation physics loop for Fast-RUA memory evaluation."""

    def __init__(
        self,
        max_steps: int = 5,
        grasp_tol_m: float = 0.014,
        exec_jitter_m: float = 0.0025,
        vis_state_acc: float = 0.65,
        slip_prob: float = 0.04,
    ) -> None:
        self.max_steps = max_steps
        self.grasp_tol_m = grasp_tol_m
        self.exec_jitter_m = exec_jitter_m
        self.vis_state_acc = vis_state_acc
        self.slip_prob = slip_prob
        self._clock = datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)

    def _next_ts(self) -> str:
        self._clock += timedelta(seconds=2)
        return self._clock.isoformat()

    def run_episode(
        self,
        backend: MemoryBackend,
        obj: SimObject,
        episode_id: str,
        regime: str,
        rng: np.random.Generator,
    ) -> EpisodeMetrics:
        backend.reset_episode(episode_id)
        query_text = f"manipulate {obj.category} {obj.object_id} for {obj.task_name}"
        mem = backend.retrieve(
            task_name=obj.task_name,
            object_id=obj.object_id,
            object_category=obj.category,
            query_text=query_text,
            k=5,
        )

        if mem.recommended_offset is not None:
            curr_est = np.array(mem.recommended_offset, dtype=np.float64)
            used_mem_offset = True
        else:
            curr_est = rng.normal(0.0, 0.010, size=3)
            used_mem_offset = False

        for bad in mem.avoid_offsets:
            bad_arr = np.array(bad, dtype=np.float64)
            if float(np.linalg.norm(curr_est - bad_arr)) < 0.006:
                curr_est = rng.normal(0.0, 0.012, size=3)
                used_mem_offset = False
                break

        if mem.recommended_state is not None:
            assumed_state = mem.recommended_state
            used_mem_state = True
        else:
            if rng.random() < self.vis_state_acc:
                assumed_state = obj.true_state
            else:
                assumed_state = "open" if obj.true_state == "closed" else "closed"
            used_mem_state = False

        stale_error = False
        succeeded = False
        steps_taken = 0

        for step in range(1, self.max_steps + 1):
            steps_taken = step
            attempt = curr_est + rng.normal(0.0, self.exec_jitter_m, size=3)
            dist = float(np.linalg.norm(attempt - obj.true_offset))

            if assumed_state != obj.true_state:
                success = False
                holding = False
                err = "WRONG_OBJECT_STATE"
                if step == 1 and used_mem_state:
                    stale_error = True
                observed_state = obj.true_state
                assumed_state = obj.true_state
            elif dist <= self.grasp_tol_m and rng.random() >= self.slip_prob:
                success = True
                holding = True
                err = None
                observed_state = obj.true_state
            else:
                success = False
                holding = False
                err = "GRIPPER_SLIP" if dist <= self.grasp_tol_m else "GRASP_OFFSET_MISS"
                if step == 1 and used_mem_offset and dist > self.grasp_tol_m * 1.4:
                    stale_error = True
                observed_state = obj.true_state
                curr_est = curr_est + 0.52 * (obj.true_offset - curr_est) + rng.normal(
                    0.0, 0.004, size=3
                )

            receipt = ActionReceipt(
                episode_id=episode_id,
                step_idx=step,
                task_name=obj.task_name,
                object_id=obj.object_id,
                object_category=obj.category,
                action_name="grasp_with_offset",
                ee_pose_before=(0.30, 0.00, 0.25, 0.0, 3.14, 0.0),
                ee_pose_after=(
                    float(0.30 + attempt[0]),
                    float(0.00 + attempt[1]),
                    float(0.15 + attempt[2]),
                    0.0,
                    3.14,
                    0.0,
                ),
                obj_rel_offset=(float(attempt[0]), float(attempt[1]), float(attempt[2])),
                object_state=observed_state,
                gripper_closed=True,
                gripper_holding=holding,
                success=success,
                error_code=err,
                latency_ms=float(rng.uniform(180.0, 320.0)),
                timestamp_utc=self._next_ts(),
            )
            backend.record(receipt)

            if success:
                succeeded = True
                break

        return EpisodeMetrics(
            regime=regime,
            backend=backend.name,
            episode_id=episode_id,
            success=succeeded,
            steps=steps_taken,
            stale_error=stale_error,
            retrieval_latency_ms=mem.latency_ms,
            prompt_tokens=mem.token_estimate,
        )

    def _make_objects(self, n_per_cat: int, rng: np.random.Generator, prefix: str) -> list[SimObject]:
        objs: list[SimObject] = []
        for cat, base in CATEGORY_BASE_OFFSETS.items():
            for i in range(n_per_cat):
                off = np.array(base, dtype=np.float64) + rng.normal(0.0, 0.007, size=3)
                state = "closed" if (i % 2 == 0) else "open"
                objs.append(
                    SimObject(
                        object_id=f"{prefix}_{cat}_{i:02d}",
                        category=cat,
                        task_name=CATEGORY_TASKS[cat],
                        true_offset=off,
                        true_state=state,
                    )
                )
        return objs

    def run_regime_a(self, backend: MemoryBackend, seed: int) -> list[EpisodeMetrics]:
        rng = np.random.default_rng(seed)
        backend.clear()
        objs = self._make_objects(3, rng, prefix="regA")
        metrics: list[EpisodeMetrics] = []
        for ep in range(6):
            for obj in objs:
                m = self.run_episode(backend, obj, f"A_s{seed}_e{ep}_{obj.object_id}", "A:RepeatCalib", rng)
                if ep >= 1:
                    metrics.append(m)
        return metrics

    def run_regime_b(self, backend: MemoryBackend, seed: int) -> list[EpisodeMetrics]:
        rng = np.random.default_rng(seed + 100)
        backend.clear()
        objs = self._make_objects(3, rng, prefix="regB")
        metrics: list[EpisodeMetrics] = []
        for ep in range(8):
            if ep in (3, 6):
                for obj in objs:
                    obj.true_state = "open" if obj.true_state == "closed" else "closed"
                    obj.true_offset = obj.true_offset + rng.uniform(-0.025, 0.025, size=3)
            for obj in objs:
                m = self.run_episode(backend, obj, f"B_s{seed}_e{ep}_{obj.object_id}", "B:StateOverwrite", rng)
                if ep in (4, 5, 7):
                    metrics.append(m)
        return metrics

    def run_regime_c(self, backend: MemoryBackend, seed: int) -> list[EpisodeMetrics]:
        rng = np.random.default_rng(seed + 200)
        backend.clear()
        train_objs = self._make_objects(3, rng, prefix="trainC")
        for ep in range(3):
            for obj in train_objs:
                self.run_episode(backend, obj, f"C_tr_s{seed}_e{ep}_{obj.object_id}", "C:NovelTransfer", rng)

        test_objs = self._make_objects(3, rng, prefix="novelC")
        metrics: list[EpisodeMetrics] = []
        for obj in test_objs:
            m = self.run_episode(backend, obj, f"C_te_s{seed}_{obj.object_id}", "C:NovelTransfer", rng)
            metrics.append(m)
        return metrics

    def run_regime_d(
        self, backend: MemoryBackend, seed: int, n_distractors: int = 300
    ) -> list[EpisodeMetrics]:
        rng = np.random.default_rng(seed + 300)
        backend.clear()
        target_objs = self._make_objects(3, rng, prefix="regD")

        for ep in range(2):
            for obj in target_objs:
                self.run_episode(backend, obj, f"D_init_s{seed}_e{ep}_{obj.object_id}", "D:LongHorizon", rng)

        bg_objs = self._make_objects(6, rng, prefix="bgD")
        for i in range(n_distractors):
            o = bg_objs[i % len(bg_objs)] if (i % 5 != 0) else target_objs[i % len(target_objs)]
            is_target = i % 5 == 0
            noisy_off = o.true_offset + rng.uniform(-0.035, 0.035, size=3)
            receipt = ActionReceipt(
                episode_id=f"D_hist_{i}",
                step_idx=1,
                task_name=o.task_name,
                object_id=o.object_id,
                object_category=o.category,
                action_name="grasp_with_offset",
                ee_pose_before=(0.3, 0.0, 0.25, 0.0, 3.14, 0.0),
                ee_pose_after=(0.3, 0.0, 0.15, 0.0, 3.14, 0.0),
                obj_rel_offset=(float(noisy_off[0]), float(noisy_off[1]), float(noisy_off[2])),
                object_state="open" if (is_target and o.true_state == "closed") else o.true_state,
                gripper_closed=True,
                gripper_holding=not is_target,
                success=not is_target,
                error_code="GRASP_OFFSET_MISS" if is_target else None,
                latency_ms=220.0,
                timestamp_utc=self._next_ts(),
            )
            backend.record(receipt)

        for obj in target_objs:
            obj.true_state = "open" if obj.true_state == "closed" else "closed"
            obj.true_offset = obj.true_offset + rng.uniform(-0.02, 0.02, size=3)
            self.run_episode(backend, obj, f"D_recal_s{seed}_{obj.object_id}", "D:LongHorizon", rng)

        metrics: list[EpisodeMetrics] = []
        for ep in range(2):
            for obj in target_objs:
                m = self.run_episode(backend, obj, f"D_eval_s{seed}_e{ep}_{obj.object_id}", "D:LongHorizon", rng)
                metrics.append(m)
        return metrics


def summarize(metrics: list[EpisodeMetrics]) -> RegimeSummary:
    assert metrics, "Empty metrics list"
    n = len(metrics)
    lats = [m.retrieval_latency_ms for m in metrics]
    return RegimeSummary(
        regime=metrics[0].regime,
        backend=metrics[0].backend,
        episodes=n,
        success_rate=100.0 * sum(1 for m in metrics if m.success) / n,
        avg_steps=float(np.mean([m.steps for m in metrics])),
        stale_error_rate=100.0 * sum(1 for m in metrics if m.stale_error) / n,
        avg_latency_ms=float(np.mean(lats)),
        p95_latency_ms=float(np.percentile(lats, 95)),
        avg_tokens=float(np.mean([m.prompt_tokens for m in metrics])),
    )
