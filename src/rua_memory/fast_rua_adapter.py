"""Drop-in integration adapter for roboterax/Fast-RUA (M1 LIBERO / GPU runs).

Hooks into Fast-RUA's runtime loop without modifying model weights or breaking
chronological turn-append KV-cache reuse:
  - harness/src/rua_harness/runtime/episode.py      -> before_episode(), after_step()
  - harness/src/rua_harness/robot/results.py        -> extract ActionReceipt
  - harness/src/rua_harness/runtime/conversation.py -> append memory block once per episode
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .schema import ActionReceipt, MemoryBackend, MemoryContext


class FastRUAMemoryHook:
    """Thin adapter connecting any MemoryBackend to roboterax/Fast-RUA's episode loop."""

    def __init__(self, backend: MemoryBackend, top_k: int = 5) -> None:
        self.backend = backend
        self.top_k = top_k
        self._current_episode_id: str = ""
        self._step_idx: int = 0

    def before_episode(
        self,
        episode_id: str,
        task_name: str,
        object_id: str,
        object_category: str,
        instruction: str,
    ) -> MemoryContext:
        """Call once at episode start; inject returned `prompt_text` into initial user turn."""
        self._current_episode_id = episode_id
        self._step_idx = 0
        self.backend.reset_episode(episode_id)
        return self.backend.retrieve(
            task_name=task_name,
            object_id=object_id,
            object_category=object_category,
            query_text=instruction,
            k=self.top_k,
        )

    def after_step(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        action_name: str,
        robot_result: dict[str, Any],
        object_state: str = "unknown",
    ) -> ActionReceipt:
        """Convert a Fast-RUA robot execution result dict into an ActionReceipt and persist it."""
        self._step_idx += 1
        ee_before = tuple(float(x) for x in robot_result.get("ee_pose_before", (0.0,) * 6)[:6])
        ee_after = tuple(float(x) for x in robot_result.get("ee_pose_after", (0.0,) * 6)[:6])
        raw_off = robot_result.get("obj_rel_offset", (0.0, 0.0, 0.0))
        obj_rel_offset = (float(raw_off[0]), float(raw_off[1]), float(raw_off[2]))

        receipt = ActionReceipt(
            episode_id=self._current_episode_id,
            step_idx=self._step_idx,
            task_name=task_name,
            object_id=object_id,
            object_category=object_category,
            action_name=action_name,
            ee_pose_before=ee_before,  # type: ignore[arg-type]
            ee_pose_after=ee_after,  # type: ignore[arg-type]
            obj_rel_offset=obj_rel_offset,
            object_state=object_state,
            gripper_closed=bool(robot_result.get("gripper_closed", False)),
            gripper_holding=bool(robot_result.get("gripper_holding", False)),
            success=bool(robot_result.get("success", False)),
            error_code=robot_result.get("error_code"),
            latency_ms=float(robot_result.get("latency_ms", 0.0)),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            note=str(robot_result.get("note", "")),
        )
        self.backend.record(receipt)
        return receipt
