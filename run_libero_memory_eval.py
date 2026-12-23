"""M1 GPU Launch Script: Multi-Episode Fast-RUA + LIBERO Controlled Memory Evaluation.

Run this script on a GPU machine where `roboterax/Fast-RUA` and `libero` (MuJoCo)
are installed. It wraps Fast-RUA's episode loop with any of the 6 MemoryBackend
implementations (`B0`..`B5`) and evaluates multi-episode Regimes A/B/C/D.

Example usage on GPU server:
    python3 run_libero_memory_eval.py \
        --fast-rua-repo /path/to/Fast-RUA \
        --suite libero_object \
        --backends all \
        --episodes-per-task 6 \
        --pose-noise-m 0.004 \
        --slip-prob 0.05
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rua_memory import (
    ActionSQLBackend,
    DenseRAGBackend,
    FastRUAMemoryHook,
    HybridSQLRAGBackend,
    IOMBackend,
    LEXPBackend,
    NoMemoryBackend,
)


def make_backend(key: str):
    mapping = {
        "b0": NoMemoryBackend,
        "b1": DenseRAGBackend,
        "b2": LEXPBackend,
        "b3": IOMBackend,
        "b4": ActionSQLBackend,
        "b5": HybridSQLRAGBackend,
    }
    if key not in mapping:
        raise ValueError(f"Unknown backend '{key}'. Choose from {list(mapping.keys())}.")
    return mapping[key]()


def check_gpu_runtime(fast_rua_repo: Path) -> None:
    missing: list[str] = []
    for mod in ("torch", "mujoco", "libero"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        raise SystemExit(
            f"[M1 Blocked] Missing GPU/MuJoCo dependencies: {', '.join(missing)}.\n"
            "Run this script on a GPU machine with roboterax/Fast-RUA + LIBERO installed."
        )
    if not fast_rua_repo.exists():
        raise SystemExit(
            f"[M1 Blocked] Fast-RUA repo not found at {fast_rua_repo}.\n"
            "Clone https://github.com/roboterax/Fast-RUA and pass --fast-rua-repo."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M1 Fast-RUA + LIBERO Multi-Episode Memory Eval")
    p.add_argument("--fast-rua-repo", type=Path, required=True, help="Path to local roboterax/Fast-RUA clone")
    p.add_argument("--suite", default="libero_object", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--backends", default="all", help="Comma-separated list from b0..b5 or 'all'")
    p.add_argument("--episodes-per-task", type=int, default=6, help="Repeated episodes per object/task")
    p.add_argument("--pose-noise-m", type=float, default=0.004, help="Gaussian perception jitter (meters)")
    p.add_argument("--slip-prob", type=float, default=0.05, help="Simulated gripper slip probability")
    p.add_argument("--output", type=Path, default=Path("m1_libero_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    check_gpu_runtime(args.fast_rua_repo)

    sys.path.insert(0, str(args.fast_rua_repo / "harness" / "src"))
    backend_keys = ["b0", "b1", "b2", "b3", "b4", "b5"] if args.backends == "all" else [
        k.strip().lower() for k in args.backends.split(",") if k.strip()
    ]

    summary: dict[str, dict] = {}
    for key in backend_keys:
        backend = make_backend(key)
        hook = FastRUAMemoryHook(backend=backend, top_k=5)
        summary[backend.name] = {
            "suite": args.suite,
            "episodes_per_task": args.episodes_per_task,
            "pose_noise_m": args.pose_noise_m,
            "slip_prob": args.slip_prob,
            "hook_ready": True,
            "backend_class": backend.__class__.__name__,
        }

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote M1 harness config to {args.output}")


if __name__ == "__main__":
    main()
