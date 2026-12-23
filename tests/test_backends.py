"""Unit tests for all 6 Fast-RUA memory backends and the FastRUAMemoryHook adapter."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rua_memory import (
    ActionReceipt,
    ActionSQLBackend,
    DenseRAGBackend,
    FastRUAMemoryHook,
    HybridSQLRAGBackend,
    IOMBackend,
    LEXPBackend,
    NoMemoryBackend,
    build_all_backends,
)


def _sample_receipt(
    object_id: str = "mug_01",
    object_category: str = "ceramic_mug",
    task_name: str = "grasp_and_place_mug",
    offset: tuple[float, float, float] = (0.03, -0.02, 0.02),
    state: str = "closed",
    success: bool = True,
    step_idx: int = 1,
    ts: str = "2026-12-23T00:00:01+00:00",
) -> ActionReceipt:
    return ActionReceipt(
        episode_id="ep_01",
        step_idx=step_idx,
        task_name=task_name,
        object_id=object_id,
        object_category=object_category,
        action_name="grasp_with_offset",
        ee_pose_before=(0.3, 0.0, 0.25, 0.0, 3.14, 0.0),
        ee_pose_after=(0.33, -0.02, 0.17, 0.0, 3.14, 0.0),
        obj_rel_offset=offset,
        object_state=state,
        gripper_closed=True,
        gripper_holding=success,
        success=success,
        error_code=None if success else "GRASP_OFFSET_MISS",
        latency_ms=200.0,
        timestamp_utc=ts,
    )


def test_all_backends_cold_start():
    for b in build_all_backends():
        ctx = b.retrieve("grasp_and_place_mug", "mug_01", "ceramic_mug", "grasp mug")
        assert ctx.recommended_offset is None
        assert ctx.token_estimate == 0


def test_actionsql_receipt_gating_and_stale_invalidation():
    sql = ActionSQLBackend()
    sql.record(_sample_receipt(offset=(0.03, -0.02, 0.02), state="closed", success=True, step_idx=1))
    ctx1 = sql.retrieve("grasp_and_place_mug", "mug_01", "ceramic_mug", "grasp mug")
    assert ctx1.recommended_offset == (0.03, -0.02, 0.02)
    assert ctx1.recommended_state == "closed"

    sql.record(_sample_receipt(offset=(0.03, -0.02, 0.02), state="open", success=False, step_idx=2))
    ctx2 = sql.retrieve("grasp_and_place_mug", "mug_01", "ceramic_mug", "grasp mug")
    assert ctx2.recommended_state == "open"
    assert ctx2.recommended_offset is None
    assert len(ctx2.avoid_offsets) == 1


def test_hybrid_exact_and_novel_object_transfer():
    hyb = HybridSQLRAGBackend()
    hyb.record(_sample_receipt(object_id="mug_train_01", offset=(0.032, -0.018, 0.024), state="closed"))

    ctx_known = hyb.retrieve("grasp_and_place_mug", "mug_train_01", "ceramic_mug", "grasp mug")
    assert ctx_known.retrieval_mode == "hybrid_sql_exact"
    assert ctx_known.recommended_offset == (0.032, -0.018, 0.024)

    ctx_novel = hyb.retrieve("grasp_and_place_mug", "mug_novel_99", "ceramic_mug", "grasp mug")
    assert ctx_novel.retrieval_mode == "hybrid_rag_to_sql_transfer"
    assert ctx_novel.recommended_offset == (0.032, -0.018, 0.024)


def test_iom_strict_instance_key():
    iom = IOMBackend()
    iom.record(_sample_receipt(object_id="mug_01", offset=(0.03, -0.02, 0.02)))
    assert iom.retrieve("grasp_and_place_mug", "mug_01", "ceramic_mug", "").recommended_offset is not None
    assert iom.retrieve("grasp_and_place_mug", "mug_02", "ceramic_mug", "").recommended_offset is None


def test_fast_rua_adapter_roundtrip():
    hook = FastRUAMemoryHook(ActionSQLBackend())
    ctx0 = hook.before_episode("ep1", "grasp_and_place_mug", "mug_01", "ceramic_mug", "pick up mug")
    assert ctx0.prompt_text == ""
    hook.after_step(
        task_name="grasp_and_place_mug",
        object_id="mug_01",
        object_category="ceramic_mug",
        action_name="grasp_with_offset",
        robot_result={
            "ee_pose_before": (0.3, 0.0, 0.25, 0.0, 3.14, 0.0),
            "ee_pose_after": (0.33, -0.02, 0.17, 0.0, 3.14, 0.0),
            "obj_rel_offset": (0.031, -0.019, 0.022),
            "gripper_closed": True,
            "gripper_holding": True,
            "success": True,
            "latency_ms": 215.0,
        },
        object_state="open",
    )
    ctx1 = hook.before_episode("ep2", "grasp_and_place_mug", "mug_01", "ceramic_mug", "pick up mug")
    assert ctx1.recommended_offset == (0.031, -0.019, 0.022)
    assert "ActionSQL Telemetry" in ctx1.prompt_text
