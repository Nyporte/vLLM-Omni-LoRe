"""Benchmark C: figures, an aggregate ``summary.json`` and Markdown tables from the raw result JSON.

    python benchmarks/plot_results.py [--results benchmarks/results]

Reads only measured files written by ``bench_endurance.py`` / ``bench_streamingbench.py``;
nothing is interpolated or extrapolated except where a label says so (the stock context
wall at a 0.90 GPU share lies beyond the 60-minute stream and is computed from vLLM's
reported KV pool size and the measured tokens per minute).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
GIB, MIB = 2**30, 2**20

# Validated categorical slots (dataviz reference palette, light mode): colour follows the system everywhere.
SYSTEM_COLORS = {
    "lore": "#257de0",
    "exact_archive": "#f47230",
    "window_only": "#00b894",
    "stock": "#f2a600",
    "stock_recent": "#f2a600",
}
SYSTEM_LABELS = {
    "lore": "LoRe (K8/V16)",
    "exact_archive": "exact_archive",
    "window_only": "window_only",
    "stock": "stock vLLM-Omni",
    "stock_recent": "stock_recent (24 frames)",
}
# Second, independent categorical set for parts of a whole (latency phases, devices, streams).
PART_COLORS = ("#6a4ce2", "#ee7fac", "#008a17", "#b9b9b9")
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SHORT_LABELS = {
    "stock_recent": "stock\nrecent",
    "window_only": "window\nonly",
    "exact_archive": "exact\narchive",
    "lore": "LoRe\nK8/V16",
}
SB_CONDITIONS = ("stock_recent", "window_only", "exact_archive", "lore")
LORE_SYSTEMS = ("window_only", "exact_archive", "lore")


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": TEXT,
            "ytick.labelcolor": TEXT,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.dpi": 100,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------------------------- aggregation


def ingest_vs_solver(data: dict[str, Any]) -> dict[str, Any] | None:
    """Per ledger-sample window: median client ingest latency vs. cuSOLVER -> CPU LAPACK fallbacks."""
    ms, timeline = data["ingest"]["client_ms"], data["timeline"]
    windows = []
    for a, b in zip(timeline, timeline[1:], strict=False):
        if b["units"] <= a["units"] or "solver_cpu_fallbacks" not in b["memory"]:
            continue
        fallbacks = b["memory"]["solver_cpu_fallbacks"] - a["memory"]["solver_cpu_fallbacks"]
        windows.append((fallbacks, float(np.median(ms[a["units"] : b["units"]]))))
    if len(windows) < 3:
        return None
    fallbacks, latency = np.array(windows).T
    low, high = latency[fallbacks <= 5], latency[fallbacks >= 8]
    return {
        "windows": len(windows),
        "pearson_r": float(np.corrcoef(fallbacks, latency)[0, 1]),
        "median_ingest_ms_le5_fallbacks": float(np.median(low)) if len(low) else None,
        "windows_le5": int(len(low)),
        "median_ingest_ms_ge8_fallbacks": float(np.median(high)) if len(high) else None,
        "windows_ge8": int(len(high)),
        "ingest_ms_per_5min": [float(np.median(ms[i : i + 75])) for i in range(0, len(ms), 75)],
    }


def endurance_summary(results: Path, source: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"source": source, "systems": {}}
    for system in LORE_SYSTEMS:
        data = load(results / f"endurance_{source}_{system}.json")
        if data is None:
            continue
        final = data["final"]["ledger"]
        summary["stream"] = data["stream"]
        summary["systems"][system] = {
            "units": data["ingest"]["units"],
            "gpu_bytes": final["gpu_bytes"],
            "cpu_bytes": final["cpu_bytes"],
            "total_bytes": final["total_bytes"],
            "archive_bytes": final["archive_bytes"],
            "equivalent_raw_bytes": final["equivalent_raw_bytes"],
            "compression_ratio": final["compression_ratio"],
            "archived_pages": final["archived_pages"],
            "qr_state_bytes": final["qr_state_bytes"],
            "reserved_bytes": final["reserved_bytes"],
            "ingest_client_ms": data["ingest"]["client"],
            "ingest_worker_mean_ms": data["ingest"]["worker_mean_ms"],
            "effective_fps": data["ingest"]["effective_fps"],
            "realtime_budget_ms": data["ingest"]["realtime_budget_ms"],
            "wall_s": data["wall_s"],
            "segments": data["segments"],
            "segmentation": data["final"]["segmentation"],
            "memory": data["final"]["memory"],
            "queries": [
                {
                    "minute": q["minute"],
                    "first_token_s": q["first_token_s"],
                    "latency_s": q["latency_s"],
                    "output_tokens": q["output_tokens"],
                    **{
                        k: q["receipt"][k]
                        for k in (
                            "retrieval_ms",
                            "reconstruction_ms",
                            "attention_ms",
                            "prefill_ms",
                            "candidate_pages",
                            "mean_context_tokens_per_layer",
                        )
                    },
                }
                for q in data["queries"]
            ],
            "ingest_vs_solver": ingest_vs_solver(data) if system == "lore" else None,
            "host_mem_available_min": min(
                (t["host_mem_available"] for t in data["timeline"] if t.get("host_mem_available")),
                default=None,
            ),
        }
    for share in (45, 90):
        data = load(results / f"endurance_{source}_stock_{share}.json")
        if data is None:
            continue
        probes = data["probes"]
        ok = [p for p in probes if p["status"] == "ok"]
        failed = [p for p in probes if p["status"] != "ok"]
        summary["systems"][f"stock_{share}"] = {
            "gpu_memory_utilization": data["gpu_memory_utilization"],
            "kv_pool_tokens": data["kv_pool_tokens"],
            "max_model_len": data["max_model_len_resolved"],
            "tokens_per_minute": data["tokens_per_minute_fit"],
            "context_wall_minutes": data["context_wall_minutes"],
            "kv_bytes_per_token": data["kv_bytes_per_token"],
            "largest_ok_minute": max((p["minute"] for p in ok), default=None),
            "first_failed_minute": min((p["minute"] for p in failed), default=None),
            "first_error": failed[0]["error"] if failed else None,
            "probes": [
                {
                    k: p.get(k)
                    for k in (
                        "minute",
                        "units",
                        "status",
                        "prompt_tokens",
                        "kv_bytes",
                        "first_token_s",
                        "latency_s",
                    )
                }
                for p in probes
            ],
        }
    systems = summary["systems"]
    if "lore" in systems and "exact_archive" in systems:
        summary["lore_vs_exact_archive"] = (
            systems["exact_archive"]["archive_bytes"] / systems["lore"]["archive_bytes"]
        )
        summary["lore_vs_exact_total"] = (
            systems["exact_archive"]["total_bytes"] / systems["lore"]["total_bytes"]
        )
    return summary


def mcnemar(records_a: list[dict[str, Any]], records_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired comparison on identical questions: discordant counts and the exact two-sided McNemar p."""
    b_by_id = {r["question_id"]: r for r in records_b}
    pairs = [(r, b_by_id[r["question_id"]]) for r in records_a if r["question_id"] in b_by_id]
    only_a = sum(a["correct"] and not b["correct"] for a, b in pairs)
    only_b = sum(b["correct"] and not a["correct"] for a, b in pairs)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return {
        "questions": len(pairs),
        "same_prediction": sum(a["predicted"] == b["predicted"] for a, b in pairs),
        "only_first_correct": only_a,
        "only_second_correct": only_b,
        "exact_mcnemar_p": p,
    }


def streamingbench_summary(results: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"conditions": {}}
    selection = load(results / "streamingbench_selection.json")
    if selection:
        summary["selection"] = {
            k: selection[k] for k in ("rule", "total_questions", "prior_questions", "streamed_seconds")
        }
        summary["selection"]["samples"] = [v["sample"] for v in selection["videos"]]
    exact_archive_by_sample: dict[int, int] = {}
    data_by = {c: load(results / f"streamingbench_{c}.json") for c in SB_CONDITIONS}
    if data_by.get("exact_archive"):
        exact_archive_by_sample = {
            v["sample"]: v["ledger"]["archive_bytes"] for v in data_by["exact_archive"]["videos"]
        }
    for condition, data in data_by.items():
        if data is None:
            continue
        records = data["records"]
        entry: dict[str, Any] = {
            "accuracy": data["accuracy"],
            "questions": len(records),
            "unparsed": sum(r["predicted"] is None for r in records),
            "mean_first_token_s": mean([r["first_token_s"] for r in records]),
            "mean_latency_s": mean([r["latency_s"] for r in records]),
            "wall_s": data["wall_s"],
            "by_task": {},
        }
        for r in records:
            task = entry["by_task"].setdefault(r["task_type"], [0, 0])
            task[0] += r["correct"]
            task[1] += 1
        receipts = [r["receipt"] for r in records if r.get("receipt")]
        if receipts:
            for key in ("retrieval_ms", "reconstruction_ms", "attention_ms", "prefill_ms"):
                entry[f"mean_{key}"] = mean([x[key] for x in receipts])
            entry["mean_candidate_pages"] = mean([x["candidate_pages"] for x in receipts])
            entry["mean_archived_hits_per_layer"] = mean(
                [x["mean_archived_hits_per_layer"] for x in receipts]
            )
        videos = data["videos"]
        if videos and "ledger" in videos[0]:
            archive = [v["ledger"]["archive_bytes"] for v in videos]
            entry.update(
                mean_archive_mib=mean([a / MIB for a in archive]),
                total_archive_mib=sum(archive) / MIB,
                total_kv_mib=sum(v["ledger"]["total_bytes"] for v in videos) / MIB,
                mean_gpu_mib=mean([v["ledger"]["gpu_bytes"] / MIB for v in videos]),
                total_equivalent_raw_mib=sum(v["ledger"]["equivalent_raw_bytes"] for v in videos) / MIB,
                mean_segments=mean([len(v["segment_lengths_units"]) for v in videos]),
                total_units=sum(v["units"] for v in videos),
                mean_ingest_ms_per_unit=sum(v["ingest_wall_s"] for v in videos)
                * 1e3
                / sum(v["units"] for v in videos),
                mean_worker_ingest_ms_per_unit=mean([v["ingest_ms_per_unit_worker"] for v in videos]),
                effective_fps=sum(v["frames"] for v in videos) / sum(v["ingest_wall_s"] for v in videos),
            )
            if any(a for a in archive):
                entry["compression_vs_raw"] = sum(v["ledger"]["equivalent_raw_bytes"] for v in videos) / sum(
                    archive
                )
            if exact_archive_by_sample and condition == "lore":
                ratios = [exact_archive_by_sample[v["sample"]] / v["ledger"]["archive_bytes"] for v in videos]
                entry["compression_vs_exact_archive"] = sum(exact_archive_by_sample.values()) / sum(archive)
                entry["compression_vs_exact_archive_per_video"] = {
                    "min": min(ratios),
                    "median": statistics.median(ratios),
                    "max": max(ratios),
                }
            entry["per_video"] = [
                {
                    "sample": v["sample"],
                    "correct": v["correct"],
                    "questions": v["questions"],
                    "units": v["units"],
                    "archive_mib": v["ledger"]["archive_bytes"] / MIB,
                    "compression_ratio": v["ledger"]["compression_ratio"],
                    "segments": len(v["segment_lengths_units"]),
                    "ingest_ms_per_unit": v["ingest_ms_per_unit_client"],
                }
                for v in videos
            ]
        else:
            entry["per_video"] = [
                {"sample": v["sample"], "correct": v["correct"], "questions": v["questions"]} for v in videos
            ]
        summary["conditions"][condition] = entry
    present = [c for c in SB_CONDITIONS if data_by.get(c)]
    summary["paired"] = {
        f"{a}_vs_{b}": mcnemar(data_by[a]["records"], data_by[b]["records"])
        for i, a in enumerate(present)
        for b in present[i + 1 :]
    }
    lore = data_by.get("lore")
    if lore:
        archived = {r["question_id"] for r in lore["records"] if r["archived_units"] > 0}
        summary["questions_with_evicted_history"] = {
            "count": len(archived),
            "prior": sum(
                r["temporal_clue_type"] == "Prior" for r in lore["records"] if r["question_id"] in archived
            ),
            "correct": {
                c: sum(r["correct"] for r in data_by[c]["records"] if r["question_id"] in archived)
                for c in present
            },
        }
    return summary


# ---------------------------------------------------------------------------------- figures


def end_label(ax, x: float, y: float, text: str, color: str, dy: float = 0.0) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        color=TEXT,
    )
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.2, zorder=4)


def figure_memory(results: Path, ego: dict[str, Any], out: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    systems = ego["systems"]
    # (a) total persistent KV memory over the stream
    for system in ("exact_archive", "lore", "window_only"):
        data = load(results / f"endurance_ego_{system}.json")
        if data is None:
            continue
        xs = [t["stream_s"] / 60 for t in data["timeline"]]
        ys = [t["ledger"]["total_bytes"] / GIB for t in data["timeline"]]
        ax.plot(
            xs, ys, color=SYSTEM_COLORS[system], lw=2, solid_capstyle="round", label=SYSTEM_LABELS[system]
        )
        end_label(
            ax,
            xs[-1],
            ys[-1],
            f"{ys[-1]:.2f} GiB",
            SYSTEM_COLORS[system],
            dy=7 if system == "exact_archive" else 0,
        )
    stock90, stock45 = systems.get("stock_90"), systems.get("stock_45")
    if stock90:
        ok = [p for p in stock90["probes"] if p["status"] == "ok"]
        xs, ys = [p["minute"] for p in ok], [p["kv_bytes"] / GIB for p in ok]
        ax.plot(
            xs,
            ys,
            color=SYSTEM_COLORS["stock"],
            lw=2,
            marker="o",
            ms=4.5,
            mec="white",
            mew=1,
            label="stock vLLM-Omni (GPU KV)",
        )
        end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.2f} GiB", SYSTEM_COLORS["stock"], dy=-9)
    if stock45 and stock45["context_wall_minutes"]:
        wall = stock45["context_wall_minutes"]
        wall_gib = stock45["max_model_len"] * stock45["kv_bytes_per_token"] / GIB
        ax.axvline(wall, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot([wall], [wall_gib], marker="X", ms=10, color=TEXT, mec="white", zorder=5)
        failed = stock45["first_failed_minute"]
        ax.annotate(
            f"stock context wall @ 0.45 GPU share\n{stock45['max_model_len']:,} tokens = {wall:.1f} min"
            + (f"\n(probe at {failed:g} min rejected)" if failed else ""),
            (wall, wall_gib),
            xytext=(0.3, 0.93),
            textcoords="axes fraction",
            va="top",
            fontsize=8,
            color=TEXT,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
        )
    if stock90 and stock90["context_wall_minutes"]:
        ax.text(
            0.0,
            -0.2,
            f"stock @ 0.90 GPU share: KV pool {stock90['kv_pool_tokens']:,} tokens -> context wall at "
            f"{stock90['context_wall_minutes']:.1f} min\n(derived from vLLM's reported pool size; beyond this 60-min stream)",
            transform=ax.transAxes,
            fontsize=8,
            color=MUTED,
            va="top",
        )
    ax.set_xlim(0, 60)
    ax.set_xticks(range(0, 61, 10))
    ax.set_ylim(0, None)
    ax.set_xlabel("stream time (min), RVS-Ego 9198b9a4 at 0.5 FPS")
    ax.set_ylabel("persistent KV memory, GPU + host (GiB)")
    ax.set_title("(a) KV memory vs. stream duration")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36))
    ax.margins(x=0)
    ax.set_xlim(0, 60)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(wspace=0.62)

    # (b) where the bytes live at 60 minutes
    order = [s for s in ("stock_90", "exact_archive", "lore", "window_only") if s in systems]
    labels, gpu, host = [], [], []
    for s in order:
        entry = systems[s]
        if s == "stock_90":
            last = [p for p in entry["probes"] if p["status"] == "ok"][-1]
            labels.append(f"stock vLLM-Omni\n({last['minute']:g} min context)")
            gpu.append(last["kv_bytes"] / GIB)
            host.append(0.0)
        else:
            labels.append(SYSTEM_LABELS[s])
            gpu.append(entry["gpu_bytes"] / GIB)
            host.append(entry["cpu_bytes"] / GIB)
    y = np.arange(len(order))[::-1]
    bx.barh(y, gpu, height=0.56, color=PART_COLORS[0], label="GPU VRAM", edgecolor="white", linewidth=2)
    bx.barh(
        y, host, left=gpu, height=0.56, color=PART_COLORS[2], label="host RAM", edgecolor="white", linewidth=2
    )
    for yi, g, h in zip(y, gpu, host, strict=True):
        text = f"{g:.2f} GiB GPU" + (f" + {h:.2f} host = {g + h:.2f} GiB" if h else "")
        bx.text(g + h + 0.15, yi, text, va="center", fontsize=8.3, color=TEXT)
    bx.set_yticks(y, labels)
    bx.set_xlabel("GiB at end of stream")
    bx.set_xlim(0, max(g + h for g, h in zip(gpu, host, strict=True)) * 1.75)
    bx.grid(axis="y", visible=False)
    bx.set_title("(b) GPU vs. host memory at 60 min")
    bx.legend(loc="lower right")
    if "lore_vs_exact_archive" in ego:
        lore = systems["lore"]
        bx.text(
            0.0,
            -0.2,
            f"LoRe archive {lore['archive_bytes'] / MIB:,.0f} MiB vs exact_archive "
            f"{systems['exact_archive']['archive_bytes'] / GIB:.2f} GiB\n= {ego['lore_vs_exact_archive']:.2f}x smaller; "
            f"{lore['compression_ratio']:.2f}x vs raw bf16 KV",
            transform=bx.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.4", "fc": "#f5f5f5", "ec": GRID},
        )
    fig.suptitle(
        "Benchmark A - 1-hour stream, Qwen3-VL-4B on vLLM-Omni, RTX 4080 32 GB (measured)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out)
    plt.close(fig)


PHASES = (
    ("retrieval_ms", "retrieval"),
    ("reconstruction_ms", "reconstruction"),
    ("attention_ms", "attention"),
)


def stacked_phases(ax, xs, rows: list[dict[str, float]], width: float, show_other: bool = True) -> None:
    bottom = np.zeros(len(xs))
    for (key, label), color in zip(PHASES, PART_COLORS, strict=False):
        values = np.array([r[key] for r in rows])
        ax.bar(xs, values, width, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=1.5)
        bottom += values
    if show_other:
        other = np.array([max(0.0, r["prefill_ms"] - sum(r[k] for k, _ in PHASES)) for r in rows])
        ax.bar(
            xs,
            other,
            width,
            bottom=bottom,
            color=PART_COLORS[3],
            label="other prefill (vLLM forward)",
            edgecolor="white",
            linewidth=1.5,
        )
        bottom += other
    return bottom


def figure_endurance(results: Path, ego: dict[str, Any], movie: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    systems = ego["systems"]
    top = 0.0
    for ax, system in zip(axes[:2], ("lore", "exact_archive"), strict=True):
        if system not in systems:
            continue
        rows = systems[system]["queries"]
        xs = np.arange(len(rows))
        bottom = stacked_phases(ax, xs, rows, 0.62)
        ttft = [r["first_token_s"] * 1e3 for r in rows]
        ax.plot(
            xs, ttft, "D", color=TEXT, ms=5, mec="white", mew=1, label="client time to first token", zorder=4
        )
        for x, b, t in zip(xs, bottom, ttft, strict=True):
            ax.text(x, max(b, t) + 12, f"{t:.0f}", ha="center", fontsize=7.6, color=TEXT)
        top = max(top, max(max(bottom), max(ttft)))
        ax.set_xticks(xs, [f"{r['minute']:g}" for r in rows])
        ax.set_xlabel("question asked at minute")
        ax.set_title(f"({'a' if system == 'lore' else 'b'}) {SYSTEM_LABELS[system]}: query prefill (ms)")
        ax.grid(axis="x", visible=False)
    for ax in axes[:2]:
        ax.set_ylim(0, top * 1.22)
    axes[0].set_ylabel("milliseconds (worker CUDA events)")
    axes[0].legend(loc="upper left", fontsize=7.8)

    # (c) segment-length distribution
    cx = axes[2]
    series = []
    for name, summary in (("RVS-Ego 60 min", ego), ("RVS-Movie tt0499549, 45 min", movie)):
        lore = summary.get("systems", {}).get("lore")
        if lore:
            series.append((name, lore["segments"]["lengths_units"]))
    if series:
        longest = max(max(lengths) for _, lengths in series)
        bins = np.arange(1, longest + 1)
        width = 0.8 / len(series)
        for i, ((name, lengths), color) in enumerate(
            zip(series, (PART_COLORS[0], PART_COLORS[2]), strict=False)
        ):
            counts = np.array([lengths.count(b) for b in bins]) / len(lengths) * 100
            cx.bar(
                bins + (i - (len(series) - 1) / 2) * width,
                counts,
                width,
                color=color,
                edgecolor="white",
                linewidth=1,
                label=f"{name}: {len(lengths)} segments, median {statistics.median(lengths):g} units",
            )
        cx.set_xticks(bins)
        cx.set_xlabel("segment length (2-frame units = 4 s each); cap = window_pages 16")
        cx.set_ylabel("share of segments (%)")
        cx.grid(axis="x", visible=False)
        cx.legend(loc="upper left", fontsize=7.8)
        cx.set_ylim(0, cx.get_ylim()[1] * 1.3)
    cx.set_title("(c) LoRe online shot-shared segments")
    fig.suptitle(
        "Benchmark A - query latency over the 1-hour stream and LoRe segmentation (measured)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(out)
    plt.close(fig)


def figure_streamingbench(sb: dict[str, Any], out: Path) -> None:
    conditions = [c for c in SB_CONDITIONS if c in sb["conditions"]]
    data = sb["conditions"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.5, 1, 1.05, 1.05]})
    # (a) accuracy by clue type
    ax = axes[0]
    groups = ("overall", "Prior", "Concurrent")
    width = 0.8 / len(conditions)
    for i, condition in enumerate(conditions):
        acc = data[condition]["accuracy"]
        xs = np.arange(len(groups)) + (i - (len(conditions) - 1) / 2) * width
        values = [acc[g]["accuracy"] * 100 if g in acc else 0 for g in groups]
        ax.bar(
            xs,
            values,
            width,
            color=SYSTEM_COLORS[condition],
            label=SYSTEM_LABELS[condition],
            edgecolor="white",
            linewidth=1.5,
        )
        for x, v in zip(xs, values, strict=True):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=7.4, color=TEXT)
    n = {g: data[conditions[0]]["accuracy"].get(g, {}).get("total", 0) for g in groups}
    ax.set_xticks(np.arange(len(groups)), [f"{g}\n(n={n[g]})" for g in groups])
    ax.set_ylim(0, 100)
    ax.set_ylabel("multiple-choice accuracy (%)")
    ax.set_title("(a) accuracy by temporal clue")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=7.6, ncol=2)

    # (b) archive memory per video
    bx = axes[1]
    mem = [c for c in conditions if data[c].get("mean_archive_mib") is not None]
    values = [data[c]["mean_archive_mib"] for c in mem]
    bars = bx.bar(
        range(len(mem)), values, 0.6, color=[SYSTEM_COLORS[c] for c in mem], edgecolor="white", linewidth=1.5
    )
    for b, v in zip(bars, values, strict=True):
        bx.text(
            b.get_x() + b.get_width() / 2,
            v + max(values) * 0.02,
            f"{v:.0f}",
            ha="center",
            fontsize=8,
            color=TEXT,
        )
    bx.set_xticks(range(len(mem)), [SHORT_LABELS[c] for c in mem])
    bx.set_ylim(0, max(values) * 1.4)
    bx.set_ylabel("mean archive per video (MiB, host RAM)")
    bx.set_title("(b) archive memory")
    bx.grid(axis="x", visible=False)
    if "lore" in data and data["lore"].get("compression_vs_exact_archive"):
        bx.text(
            0.98,
            0.97,
            f"LoRe: {data['lore']['compression_vs_exact_archive']:.2f}x smaller than exact\n"
            f"{data['lore']['compression_vs_raw']:.2f}x vs raw bf16 KV",
            transform=bx.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#f5f5f5", "ec": GRID},
        )

    # (c) worker latency breakdown
    cx = axes[2]
    lat = [c for c in conditions if data[c].get("mean_prefill_ms") is not None]
    rows = [
        {k: data[c][f"mean_{k}"] for k in ("retrieval_ms", "reconstruction_ms", "attention_ms", "prefill_ms")}
        for c in lat
    ]
    bottom = stacked_phases(cx, np.arange(len(lat)), rows, 0.6)
    for x, b in enumerate(bottom):
        cx.text(x, b + max(bottom) * 0.02, f"{b:.0f}", ha="center", fontsize=8, color=TEXT)
    cx.set_xticks(range(len(lat)), [SHORT_LABELS[c] for c in lat])
    cx.set_ylabel("mean query prefill (ms)")
    cx.set_title("(c) worker latency breakdown")
    cx.grid(axis="x", visible=False)
    cx.legend(loc="upper left", fontsize=7.4)
    cx.set_ylim(0, max(bottom) * 1.45)

    # (d) client time to first token
    dx = axes[3]
    values = [data[c]["mean_first_token_s"] * 1e3 for c in conditions]
    bars = dx.bar(
        range(len(conditions)),
        values,
        0.6,
        color=[SYSTEM_COLORS[c] for c in conditions],
        edgecolor="white",
        linewidth=1.5,
    )
    for b, v in zip(bars, values, strict=True):
        dx.text(
            b.get_x() + b.get_width() / 2,
            v + max(values) * 0.02,
            f"{v:.0f}",
            ha="center",
            fontsize=8,
            color=TEXT,
        )
    dx.set_xticks(range(len(conditions)), [SHORT_LABELS[c] for c in conditions])
    dx.set_ylabel("mean time to first token (ms)")
    dx.set_title("(d) client TTFT")
    dx.grid(axis="x", visible=False)
    sel = sb.get("selection", {})
    fig.suptitle(
        f"Benchmark B - StreamingBench real-time, {len(sel.get('samples', []))} videos / {sel.get('total_questions', '?')} questions, "
        "window 12 units (48 s), top-k 32, Qwen3-VL-4B, RTX 4080 (measured)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.subplots_adjust(wspace=0.36)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------------- tables


def fmt(value: Any, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def tables(ego: dict[str, Any], movie: dict[str, Any], sb: dict[str, Any]) -> str:
    lines: list[str] = []
    for title, summary in (("RVS-Ego 60 min", ego), ("RVS-Movie tt0499549", movie)):
        systems = summary.get("systems", {})
        lines += [
            f"### Endurance: {title}",
            "",
            "| system | units | GPU (MiB) | host (MiB) | archive (MiB) | ratio vs raw | ingest p50 / p95 / max (ms) | worker ingest mean (ms) | effective FPS | segments |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s in LORE_SYSTEMS:
            if s not in systems:
                continue
            e = systems[s]
            c = e["ingest_client_ms"]
            lines.append(
                f"| {s} | {e['units']} | {e['gpu_bytes'] / MIB:,.0f} | {e['cpu_bytes'] / MIB:,.0f} | {e['archive_bytes'] / MIB:,.0f} | "
                f"{fmt(e['compression_ratio'])} | {c['p50']:.0f} / {c['p95']:.0f} / {c['max']:.0f} | {fmt(e['ingest_worker_mean_ms'], '.0f')} | "
                f"{fmt(e['effective_fps'], '.1f')} | {e['segments']['count'] if s == 'lore' else '-'} |"
            )
        lines.append("")
        solver = systems.get("lore", {}).get("ingest_vs_solver")
        if solver:
            lines += [
                f"LoRe ingest vs. FP64 solver fallbacks ({solver['windows']} windows of 15 units): Pearson r = "
                f"{solver['pearson_r']:.2f}; median ingest {fmt(solver['median_ingest_ms_le5_fallbacks'], '.0f')} ms in "
                f"{solver['windows_le5']} windows with <= 5 CPU fallbacks vs {fmt(solver['median_ingest_ms_ge8_fallbacks'], '.0f')} ms "
                f"in {solver['windows_ge8']} windows with >= 8; p50 per 5 min: "
                + ", ".join(f"{v:.0f}" for v in solver["ingest_ms_per_5min"]),
                "",
            ]
        for s in ("stock_45", "stock_90"):
            if s not in systems:
                continue
            e = systems[s]
            lines += [
                f"Stock vLLM-Omni @ gpu_memory_utilization {e['gpu_memory_utilization']}: KV pool {fmt(e['kv_pool_tokens'], ',')} tokens, "
                f"max_model_len {fmt(e['max_model_len'], ',')}, {fmt(e['tokens_per_minute'], '.0f')} tokens/min, "
                f"context wall {fmt(e['context_wall_minutes'], '.1f')} min; first failed probe: {e['first_failed_minute']}",
                "",
                "| minute | units | status | prompt tokens | KV (GiB) | TTFT (s) | latency (s) |",
                "|---|---|---|---|---|---|---|",
            ]
            for p in e["probes"]:
                lines.append(
                    f"| {p['minute']:g} | {p['units']} | {p['status']} | {fmt(p['prompt_tokens'], ',')} | "
                    f"{fmt(p['kv_bytes'] / GIB if p['kv_bytes'] else None)} | {fmt(p['first_token_s'])} | {fmt(p['latency_s'])} |"
                )
            lines.append("")
        for s in ("lore", "exact_archive", "window_only"):
            if s not in systems:
                continue
            lines += [
                f"Queries, {s}:",
                "",
                "| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for q in systems[s]["queries"]:
                lines.append(
                    f"| {q['minute']:g} | {q['candidate_pages']} | {q['retrieval_ms']:.1f} | {q['reconstruction_ms']:.1f} | "
                    f"{q['attention_ms']:.1f} | {q['prefill_ms']:.1f} | {q['first_token_s']:.3f} | {q['latency_s']:.3f} |"
                )
            lines.append("")
    conditions = sb.get("conditions", {})
    if conditions:
        lines += [
            "### StreamingBench",
            "",
            "| condition | overall | Prior | Concurrent | unparsed | mean archive (MiB) | total KV (MiB) | ratio vs raw | ratio vs exact | segments/video | ingest ms/unit | eff. FPS | TTFT (ms) | retrieval / recon / attn / prefill (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in SB_CONDITIONS:
            if c not in conditions:
                continue
            e = conditions[c]
            acc = e["accuracy"]

            def a(group: str, acc=acc) -> str:
                g = acc.get(group)
                return "n/a" if g is None else f"{g['accuracy'] * 100:.1f}% ({g['correct']}/{g['total']})"

            breakdown = (
                " / ".join(
                    fmt(e.get(f"mean_{k}"), ".1f")
                    for k in ("retrieval_ms", "reconstruction_ms", "attention_ms", "prefill_ms")
                )
                if e.get("mean_prefill_ms") is not None
                else "n/a"
            )
            lines.append(
                f"| {c} | {a('overall')} | {a('Prior')} | {a('Concurrent')} | {e['unparsed']} | {fmt(e.get('mean_archive_mib'), '.1f')} | "
                f"{fmt(e.get('total_kv_mib'), ',.0f')} | {fmt(e.get('compression_vs_raw'))} | {fmt(e.get('compression_vs_exact_archive'))} | "
                f"{fmt(e.get('mean_segments'), '.1f')} | {fmt(e.get('mean_ingest_ms_per_unit'), '.0f')} | {fmt(e.get('effective_fps'), '.1f')} | "
                f"{e['mean_first_token_s'] * 1e3:.0f} | {breakdown} |"
            )
        lines.append("")
        paired = sb.get("paired", {})
        if paired:
            lines += [
                "Paired comparisons (same 90 questions; exact two-sided McNemar test):",
                "",
                "| pair | same prediction | only first correct | only second correct | p |",
                "|---|---|---|---|---|",
            ]
            for name, e in paired.items():
                lines.append(
                    f"| {name.replace('_vs_', ' vs ')} | {e['same_prediction']}/{e['questions']} | "
                    f"{e['only_first_correct']} | {e['only_second_correct']} | {e['exact_mcnemar_p']:.2f} |"
                )
            lines.append("")
        evicted = sb.get("questions_with_evicted_history")
        if evicted:
            lines += [
                f"Questions asked after some history had left the 12-unit window: {evicted['count']} "
                f"({evicted['prior']} Prior); correct: "
                + ", ".join(f"{c} {n}/{evicted['count']}" for c, n in evicted["correct"].items()),
                "",
            ]
        lines += [
            "Per video (correct / 5):",
            "",
            "| sample | "
            + " | ".join(c for c in SB_CONDITIONS if c in conditions)
            + " | LoRe archive (MiB) | exact archive (MiB) | LoRe segments |",
            "|---" * (len(conditions) + 4) + "|",
        ]
        by = {c: {v["sample"]: v for v in conditions[c]["per_video"]} for c in conditions}
        for sample in sb["selection"]["samples"]:
            cells = [str(by[c][sample]["correct"]) for c in SB_CONDITIONS if c in conditions]
            lore = by.get("lore", {}).get(sample, {})
            exact = by.get("exact_archive", {}).get(sample, {})
            lines.append(
                f"| {sample} | "
                + " | ".join(cells)
                + f" | {fmt(lore.get('archive_mib'), '.1f')} | {fmt(exact.get('archive_mib'), '.1f')} | {lore.get('segments', 'n/a')} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    results = args.results
    style()
    ego = endurance_summary(results, "ego")
    movie = endurance_summary(results, "movie")
    sb = streamingbench_summary(results)
    (results / "summary.json").write_text(
        json.dumps({"endurance_ego": ego, "endurance_movie": movie, "streamingbench": sb}, indent=1) + "\n"
    )
    (results / "tables.md").write_text(tables(ego, movie, sb))
    if ego["systems"]:
        figure_memory(results, ego, results / "memory_scaling_1h.png")
        figure_endurance(results, ego, movie, results / "endurance_latency_and_shots.png")
    if sb["conditions"]:
        figure_streamingbench(sb, results / "streamingbench_comparison.png")
    print(f"wrote figures, summary.json and tables.md to {results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
