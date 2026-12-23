"""Core data structures and unified MemoryBackend protocol for Fast-RUA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ActionReceipt:
    """Verified execution receipt captured after a robot manipulation step."""

    episode_id: str
    step_idx: int
    task_name: str
    object_id: str
    object_category: str
    action_name: str
    ee_pose_before: tuple[float, float, float, float, float, float]
    ee_pose_after: tuple[float, float, float, float, float, float]
    obj_rel_offset: tuple[float, float, float]
    object_state: str  # e.g., "closed", "open", "upright", "tilted"
    gripper_closed: bool
    gripper_holding: bool
    success: bool
    error_code: str | None
    latency_ms: float
    timestamp_utc: str
    note: str = ""


@dataclass
class MemoryContext:
    """Token-budgeted retrieval output for Fast-RUA prompt injection & structured control."""

    prompt_text: str
    token_estimate: int
    latency_ms: float
    recommended_offset: tuple[float, float, float] | None = None
    recommended_state: str | None = None
    avoid_offsets: list[tuple[float, float, float]] = field(default_factory=list)
    retrieved_count: int = 0
    retrieval_mode: str = "none"


class MemoryBackend(Protocol):
    """Unified external memory interface for Fast-RUA controlled comparisons."""

    name: str

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        """Return a concise, token-budgeted context block and parsed priors."""
        ...

    def record(self, receipt: ActionReceipt) -> None:
        """Persist a verified execution receipt after action completion."""
        ...

    def reset_episode(self, episode_id: str) -> None:
        """Hook called on episode boundary (keeps cross-episode store intact)."""
        ...

    def clear(self) -> None:
        """Clear all stored cross-episode memory (between benchmark runs)."""
        ...
