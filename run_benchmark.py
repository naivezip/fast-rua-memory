"""Run full M0 CPU benchmark across 6 backends x 4 regimes x 5 seeds and plot results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rua_memory.backends import build_all_backends
from rua_memory.simulator import EpisodeMetrics, ManipulationSimulator, summarize


def run_all() -> dict:
    sim = ManipulationSimulator()
    seeds = [42, 43, 44, 45, 46]
    backends = build_all_backends()
    regimes = ["A:RepeatCalib", "B:StateOverwrite", "C:NovelTransfer", "D:LongHorizon"]

    all_metrics: dict[str, dict[str, list[EpisodeMetrics]]] = {
        r: {b.name: [] for b in backends} for r in regimes
    }

    for seed in seeds:
        for b in backends:
            all_metrics["A:RepeatCalib"][b.name].extend(sim.run_regime_a(b, seed))
            all_metrics["B:StateOverwrite"][b.name].extend(sim.run_regime_b(b, seed))
            all_metrics["C:NovelTransfer"][b.name].extend(sim.run_regime_c(b, seed))
            all_metrics["D:LongHorizon"][b.name].extend(sim.run_regime_d(b, seed, n_distractors=300))

    scaling: dict[int, dict[str, dict]] = {}
    for n_dist in (50, 200, 500):
        scaling[n_dist] = {}
        for b in backends:
            ms: list[EpisodeMetrics] = []
            for seed in (42, 43, 44):
                ms.extend(sim.run_regime_d(b, seed, n_distractors=n_dist))
            s = summarize(ms)
            scaling[n_dist][b.name] = {
                "sr": round(s.success_rate, 2),
                "stale_err": round(s.stale_error_rate, 2),
                "latency_ms": round(s.avg_latency_ms, 4),
                "tokens": round(s.avg_tokens, 1),
            }

    table: dict[str, dict[str, dict]] = {}
    for r in regimes:
        table[r] = {}
        for b in backends:
            s = summarize(all_metrics[r][b.name])
            table[r][b.name] = {
                "episodes": s.episodes,
                "sr": round(s.success_rate, 2),
                "avg_steps": round(s.avg_steps, 2),
                "stale_err": round(s.stale_error_rate, 2),
                "avg_latency_ms": round(s.avg_latency_ms, 4),
                "p95_latency_ms": round(s.p95_latency_ms, 4),
                "avg_tokens": round(s.avg_tokens, 1),
            }

    overall: dict[str, dict] = {}
    for b in backends:
        overall[b.name] = {
            "macro_sr": round(float(np.mean([table[r][b.name]["sr"] for r in regimes])), 2),
            "macro_steps": round(float(np.mean([table[r][b.name]["avg_steps"] for r in regimes])), 2),
            "macro_stale_err": round(float(np.mean([table[r][b.name]["stale_err"] for r in regimes])), 2),
            "macro_latency_ms": round(float(np.mean([table[r][b.name]["avg_latency_ms"] for r in regimes])), 4),
            "macro_tokens": round(float(np.mean([table[r][b.name]["avg_tokens"] for r in regimes])), 1),
        }

    payload = {"seeds": seeds, "regimes": table, "overall": overall, "scaling_d": scaling}
    (ROOT / "m0_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def plot_results(payload: dict) -> Path:
    regimes = ["A:RepeatCalib", "B:StateOverwrite", "C:NovelTransfer", "D:LongHorizon"]
    regime_labels = ["A: Repeat\nCalib", "B: State\nOverwrite", "C: Novel\nTransfer", "D: Long\nHorizon (300)"]
    backends = list(payload["overall"].keys())
    short_names = ["B0:NoMem", "B1:RAG", "B2:LEXP", "B3:IOM", "B4:ActionSQL", "B5:Hybrid"]
    colors = ["#8d99ae", "#e76f51", "#f4a261", "#2a9d8f", "#264653", "#1d3557"]

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    fig.suptitle(
        "Fast-RUA M0 Controlled Memory Benchmark (6 Orthogonal Backends x 4 Regimes, 5 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(regimes))
    width = 0.13

    ax = axes[0, 0]
    for i, b in enumerate(backends):
        vals = [payload["regimes"][r][b]["sr"] for r in regimes]
        ax.bar(x + (i - 2.5) * width, vals, width, label=short_names[i], color=colors[i])
    ax.set_title("Success Rate (%) by Task Regime (Higher = Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success Rate (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.30))

    ax = axes[0, 1]
    for i, b in enumerate(backends):
        vals = [payload["regimes"][r][b]["avg_steps"] for r in regimes]
        ax.bar(x + (i - 2.5) * width, vals, width, label=short_names[i], color=colors[i])
    ax.set_title("Average Steps per Episode (Lower = Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels)
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("Steps (max=5)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1, 0]
    stale_regimes = ["B:StateOverwrite", "D:LongHorizon"]
    x_s = np.arange(len(stale_regimes))
    for i, b in enumerate(backends):
        vals = [payload["regimes"][r][b]["stale_err"] for r in stale_regimes]
        ax.bar(x_s + (i - 2.5) * width, vals, width, label=short_names[i], color=colors[i])
    ax.set_title("Stale-Action Error Rate (%) on Perturbed Regimes (Lower = Better)")
    ax.set_xticks(x_s)
    ax.set_xticklabels(["B: State Overwrite", "D: Long-Horizon (300)"])
    ax.set_ylabel("Stale-Action Error (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1, 1]
    ns = [50, 200, 500]
    for i, b in enumerate(backends):
        lats = [payload["scaling_d"][n][b]["latency_ms"] for n in ns]
        ax.plot(ns, lats, marker="o", linewidth=2, label=short_names[i], color=colors[i])
    ax.set_title("Regime D Retrieval Latency Scaling (ms)")
    ax.set_xlabel("Historical Distractor Records (N)")
    ax.set_ylabel("Mean Retrieval Latency (ms)")
    ax.set_xticks(ns)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=8, loc="upper left")

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = ROOT / "m0_benchmark_results.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    data = run_all()
    chart = plot_results(data)
    print(json.dumps(data["overall"], indent=2))
    print(f"\nChart saved to: {chart}")
