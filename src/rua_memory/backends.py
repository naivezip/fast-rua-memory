"""Six orthogonal external memory backends for Fast-RUA controlled benchmarking.

B0: NoMemoryBackend     - Vanilla Fast-RUA baseline (no cross-episode memory)
B1: DenseRAGBackend     - Embedding-based top-k semantic log retrieval (2504.21716 style)
B2: LEXPBackend         - Verbalized physical lesson compilation per category (2610.41320 style)
B3: IOMBackend          - Instance-Object procedure table keyed by object_id (2607.23702 style)
B4: ActionSQLBackend    - Receipt-gated SQLite quantified telemetry store (Core proposal)
B5: HybridSQLRAGBackend - Exact ActionSQL + Dense-RAG semantic sibling fallback into SQLite
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .schema import ActionReceipt, MemoryContext


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def _embed_text(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic lightweight semantic hash embedding (word + char-3gram).

    Preserves strong cosine similarity for shared object categories, tasks, and
    token stems while remaining 100% reproducible on CPU without external weights.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))
    for feat, weight in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


class NoMemoryBackend:
    """B0: Vanilla Fast-RUA baseline with zero cross-episode memory."""

    name = "B0:No-Memory"

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        return MemoryContext(
            prompt_text="",
            token_estimate=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            retrieval_mode="none",
        )

    def record(self, receipt: ActionReceipt) -> None:
        return None

    def reset_episode(self, episode_id: str) -> None:
        return None

    def clear(self) -> None:
        return None


@dataclass
class _RAGDoc:
    text: str
    vec: np.ndarray
    receipt: ActionReceipt


class DenseRAGBackend:
    """B1: Top-k dense vector retrieval over textified action logs (2504.21716 style)."""

    name = "B1:Dense-RAG"

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim
        self._docs: list[_RAGDoc] = []

    def record(self, receipt: ActionReceipt) -> None:
        status = "SUCCESS" if receipt.success else f"FAIL({receipt.error_code})"
        dx, dy, dz = receipt.obj_rel_offset
        text = (
            f"task {receipt.task_name} object {receipt.object_id} "
            f"category {receipt.object_category} action {receipt.action_name} "
            f"state {receipt.object_state} offset ({dx:+.4f}, {dy:+.4f}, {dz:+.4f}) "
            f"holding={receipt.gripper_holding} status={status}"
        )
        self._docs.append(_RAGDoc(text=text, vec=_embed_text(text, self._dim), receipt=receipt))

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        if not self._docs:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="rag_empty",
            )

        q_vec = _embed_text(
            f"task {task_name} object {object_id} category {object_category} {query_text}",
            self._dim,
        )
        mat = np.stack([d.vec for d in self._docs], axis=0)
        scores = mat @ q_vec
        top_idx = np.argsort(-scores)[:k]
        hits = [self._docs[int(i)] for i in top_idx if scores[int(i)] > 0.15]

        if not hits:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="rag_miss",
            )

        lines = ["[Dense-RAG Retrieved Action Logs]"]
        rec_offset: tuple[float, float, float] | None = None
        rec_state: str | None = None
        avoid: list[tuple[float, float, float]] = []

        for h in hits:
            lines.append(f"- {h.text}")
            if h.receipt.success and rec_offset is None:
                rec_offset = h.receipt.obj_rel_offset
                rec_state = h.receipt.object_state
            elif not h.receipt.success:
                avoid.append(h.receipt.obj_rel_offset)

        if rec_state is None:
            rec_state = hits[0].receipt.object_state

        prompt = "\n".join(lines)
        return MemoryContext(
            prompt_text=prompt,
            token_estimate=_estimate_tokens(prompt),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            recommended_offset=rec_offset,
            recommended_state=rec_state,
            avoid_offsets=avoid[:3],
            retrieved_count=len(hits),
            retrieval_mode="rag_topk",
        )

    def reset_episode(self, episode_id: str) -> None:
        return None

    def clear(self) -> None:
        self._docs.clear()


class LEXPBackend:
    """B2: Physical experience compiler into coarse category-level verbal lessons (2610.41320 style)."""

    name = "B2:LEXP-style"

    def __init__(self) -> None:
        self._cat_successes: dict[tuple[str, str], list[tuple[tuple[float, float, float], str]]] = (
            defaultdict(list)
        )
        self._cat_failures: dict[tuple[str, str], list[str]] = defaultdict(list)

    def record(self, receipt: ActionReceipt) -> None:
        key = (receipt.task_name, receipt.object_category)
        if receipt.success:
            self._cat_successes[key].append((receipt.obj_rel_offset, receipt.object_state))
        elif receipt.error_code:
            self._cat_failures[key].append(receipt.error_code)

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        key = (task_name, object_category)
        succ = self._cat_successes.get(key, [])
        if not succ:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="lexp_miss",
            )

        offsets = np.array([s[0] for s in succ[-k:]], dtype=np.float64)
        mean_off = np.mean(offsets, axis=0)
        coarse_off = tuple(float(np.round(v, 2)) for v in mean_off)
        states = [s[1] for s in succ[-k:]]
        rec_state = max(set(states), key=states.count)

        fail_notes = self._cat_failures.get(key, [])[-2:]
        lesson = (
            f"[LEXP Physical Lesson | {object_category} / {task_name}]\n"
            f"- For {object_category}, bias grasp near coarse offset "
            f"({coarse_off[0]:+.2f}m, {coarse_off[1]:+.2f}m, {coarse_off[2]:+.2f}m).\n"
            f"- Typical physical state observed: {rec_state}."
        )
        if fail_notes:
            lesson += f"\n- Recent failure modes to watch: {', '.join(fail_notes)}."

        return MemoryContext(
            prompt_text=lesson,
            token_estimate=_estimate_tokens(lesson),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            recommended_offset=(coarse_off[0], coarse_off[1], coarse_off[2]),
            recommended_state=rec_state,
            retrieved_count=len(succ[-k:]),
            retrieval_mode="lexp_category_lesson",
        )

    def reset_episode(self, episode_id: str) -> None:
        return None

    def clear(self) -> None:
        self._cat_successes.clear()
        self._cat_failures.clear()


class IOMBackend:
    """B3: Instance-Object Procedure Memory keyed strictly by object_id (2607.23702 style)."""

    name = "B3:IOM-style"

    def __init__(self) -> None:
        self._instance_proc: dict[str, ActionReceipt] = {}
        self._latest_state: dict[str, str] = {}

    def record(self, receipt: ActionReceipt) -> None:
        self._latest_state[receipt.object_id] = receipt.object_state
        if receipt.success:
            self._instance_proc[receipt.object_id] = receipt

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        proc = self._instance_proc.get(object_id)
        if proc is None:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="iom_miss",
            )

        state = self._latest_state.get(object_id, proc.object_state)
        dx, dy, dz = proc.obj_rel_offset
        prompt = (
            f"[IOM Instance Procedure | object_id={object_id}]\n"
            f"- Reuse verified action `{proc.action_name}` at offset "
            f"({dx:+.4f}, {dy:+.4f}, {dz:+.4f}), recalled state={state}."
        )
        return MemoryContext(
            prompt_text=prompt,
            token_estimate=_estimate_tokens(prompt),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            recommended_offset=proc.obj_rel_offset,
            recommended_state=state,
            retrieved_count=1,
            retrieval_mode="iom_instance_hit",
        )

    def reset_episode(self, episode_id: str) -> None:
        return None

    def clear(self) -> None:
        self._instance_proc.clear()
        self._latest_state.clear()


class ActionSQLBackend:
    """B4: Receipt-gated SQLite relational store for quantified action telemetry."""

    name = "B4:ActionSQL"

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS action_telemetry (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id      TEXT NOT NULL,
                step_idx        INTEGER NOT NULL,
                task_name       TEXT NOT NULL,
                object_id       TEXT NOT NULL,
                object_category TEXT NOT NULL,
                action_name     TEXT NOT NULL,
                dx              REAL NOT NULL,
                dy              REAL NOT NULL,
                dz              REAL NOT NULL,
                ee_x            REAL NOT NULL,
                ee_y            REAL NOT NULL,
                ee_z            REAL NOT NULL,
                object_state    TEXT NOT NULL,
                gripper_closed  INTEGER NOT NULL,
                gripper_holding INTEGER NOT NULL,
                success         INTEGER NOT NULL,
                error_code      TEXT,
                latency_ms      REAL NOT NULL,
                timestamp_utc   TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_obj_task_time
            ON action_telemetry (object_id, task_name, success, id DESC)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_obj_latest
            ON action_telemetry (object_id, id DESC)
            """
        )
        self._conn.commit()

    def record(self, receipt: ActionReceipt) -> None:
        dx, dy, dz = receipt.obj_rel_offset
        ee_x, ee_y, ee_z = receipt.ee_pose_after[:3]
        self._conn.execute(
            """
            INSERT INTO action_telemetry (
                episode_id, step_idx, task_name, object_id, object_category,
                action_name, dx, dy, dz, ee_x, ee_y, ee_z, object_state,
                gripper_closed, gripper_holding, success, error_code,
                latency_ms, timestamp_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.episode_id,
                receipt.step_idx,
                receipt.task_name,
                receipt.object_id,
                receipt.object_category,
                receipt.action_name,
                dx,
                dy,
                dz,
                ee_x,
                ee_y,
                ee_z,
                receipt.object_state,
                int(receipt.gripper_closed),
                int(receipt.gripper_holding),
                int(receipt.success),
                receipt.error_code,
                receipt.latency_ms,
                receipt.timestamp_utc,
            ),
        )
        self._conn.commit()

    def query_object_exact(
        self, task_name: str, object_id: str, k: int = 3
    ) -> tuple[
        tuple[float, float, float] | None,
        str | None,
        list[tuple[float, float, float]],
        int,
    ]:
        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT object_state FROM action_telemetry
            WHERE object_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (object_id,),
        )
        state_row = cur.fetchone()
        latest_state = state_row[0] if state_row else None

        cur.execute(
            """
            SELECT dx, dy, dz, id FROM action_telemetry
            WHERE object_id = ? AND task_name = ? AND success = 1 AND gripper_holding = 1
            ORDER BY id DESC LIMIT 1
            """,
            (object_id, task_name),
        )
        succ_row = cur.fetchone()
        rec_offset: tuple[float, float, float] | None = None
        last_succ_id = 0
        if succ_row is not None:
            rec_offset = (float(succ_row[0]), float(succ_row[1]), float(succ_row[2]))
            last_succ_id = int(succ_row[3])

        cur.execute(
            """
            SELECT dx, dy, dz FROM action_telemetry
            WHERE object_id = ? AND task_name = ? AND success = 0 AND id > ?
            ORDER BY id DESC LIMIT ?
            """,
            (object_id, task_name, last_succ_id, k),
        )
        fail_rows = cur.fetchall()
        avoid = [(float(r[0]), float(r[1]), float(r[2])) for r in fail_rows]

        if rec_offset is not None and avoid:
            for f_off in avoid:
                if float(np.linalg.norm(np.array(rec_offset) - np.array(f_off))) < 0.006:
                    rec_offset = None
                    break

        count = (1 if rec_offset is not None else 0) + len(avoid)
        return rec_offset, latest_state, avoid, count

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        rec_offset, latest_state, avoid, count = self.query_object_exact(task_name, object_id, k=3)
        if rec_offset is None and latest_state is None and not avoid:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="sql_miss",
            )

        lines = [f"[ActionSQL Telemetry | object_id={object_id}, task={task_name}]"]
        if latest_state is not None:
            lines.append(f"- Latest verified state: {latest_state}")
        if rec_offset is not None:
            lines.append(
                f"- Latest receipt-verified offset: "
                f"({rec_offset[0]:+.4f}, {rec_offset[1]:+.4f}, {rec_offset[2]:+.4f})"
            )
        if avoid:
            avoid_str = "; ".join(f"({a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f})" for a in avoid)
            lines.append(f"- Avoid recent failed offsets: {avoid_str}")

        prompt = "\n".join(lines)
        return MemoryContext(
            prompt_text=prompt,
            token_estimate=_estimate_tokens(prompt),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            recommended_offset=rec_offset,
            recommended_state=latest_state,
            avoid_offsets=avoid,
            retrieved_count=count,
            retrieval_mode="sql_exact",
        )

    def reset_episode(self, episode_id: str) -> None:
        return None

    def clear(self) -> None:
        self._conn.execute("DELETE FROM action_telemetry")
        self._conn.commit()


class HybridSQLRAGBackend:
    """B5: Data-driven synthesis — Exact ActionSQL first, Dense-RAG sibling fallback into SQLite."""

    name = "B5:Hybrid(SQL+RAG)"

    def __init__(self, dim: int = 128) -> None:
        self._sql = ActionSQLBackend(":memory:")
        self._dim = dim
        self._proto_vecs: dict[tuple[str, str], np.ndarray] = {}

    def record(self, receipt: ActionReceipt) -> None:
        self._sql.record(receipt)
        if receipt.success:
            key = (receipt.object_id, receipt.task_name)
            desc = (
                f"task {receipt.task_name} object {receipt.object_id} "
                f"category {receipt.object_category} action {receipt.action_name}"
            )
            self._proto_vecs[key] = _embed_text(desc, self._dim)

    def retrieve(
        self,
        task_name: str,
        object_id: str,
        object_category: str,
        query_text: str,
        k: int = 5,
    ) -> MemoryContext:
        t0 = time.perf_counter()
        exact = self._sql.retrieve(task_name, object_id, object_category, query_text, k=k)
        if exact.recommended_offset is not None or exact.avoid_offsets:
            exact.latency_ms = (time.perf_counter() - t0) * 1000.0
            exact.retrieval_mode = "hybrid_sql_exact"
            return exact

        if not self._proto_vecs:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="hybrid_miss",
            )

        q_vec = _embed_text(
            f"task {task_name} object {object_id} category {object_category} {query_text}",
            self._dim,
        )
        keys = list(self._proto_vecs.keys())
        mat = np.stack([self._proto_vecs[k_] for k_ in keys], axis=0)
        scores = mat @ q_vec
        best_i = int(np.argmax(scores))
        if float(scores[best_i]) < 0.25:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="hybrid_miss",
            )

        sibling_obj, sibling_task = keys[best_i]
        sib_off, sib_state, _, sib_cnt = self._sql.query_object_exact(sibling_task, sibling_obj, k=2)
        if sib_off is None:
            return MemoryContext(
                prompt_text="",
                token_estimate=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_mode="hybrid_miss",
            )

        prompt = (
            f"[Hybrid SQL+RAG Transfer | novel={object_id} <- sibling={sibling_obj} (sim={scores[best_i]:.2f})]\n"
            f"- Transfer verified offset prior: ({sib_off[0]:+.4f}, {sib_off[1]:+.4f}, {sib_off[2]:+.4f}), "
            f"typical state={sib_state}."
        )
        return MemoryContext(
            prompt_text=prompt,
            token_estimate=_estimate_tokens(prompt),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            recommended_offset=sib_off,
            recommended_state=sib_state,
            retrieved_count=sib_cnt,
            retrieval_mode="hybrid_rag_to_sql_transfer",
        )

    def reset_episode(self, episode_id: str) -> None:
        self._sql.reset_episode(episode_id)

    def clear(self) -> None:
        self._sql.clear()
        self._proto_vecs.clear()


def build_all_backends() -> list[MemoryBackend]:
    return [
        NoMemoryBackend(),
        DenseRAGBackend(),
        LEXPBackend(),
        IOMBackend(),
        ActionSQLBackend(),
        HybridSQLRAGBackend(),
    ]
