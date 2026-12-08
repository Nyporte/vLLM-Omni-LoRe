"""Benchmark A: 1-hour streaming endurance and memory scaling on Qwen3-VL-4B (RTX 4080).

One system per invocation (fresh engine, fresh process)::

    python benchmarks/bench_endurance.py --system lore            # LoReOmniEngine, policy="lore"
    python benchmarks/bench_endurance.py --system exact_archive   # uncompressed CPU offload + ReKV retrieval
    python benchmarks/bench_endurance.py --system window_only     # bounded window, history dropped
    python benchmarks/bench_endurance.py --system stock           # stock AsyncOmni, raw growing context
    python benchmarks/bench_endurance.py --system stock --gpu-share 0.9

Streams (``--source``):

* ``ego`` (default) — RVS-Ego ``9198b9a4`` (Ego4D), a continuous 3600.0 s 1080p recording,
  sampled at 0.5 FPS (1800 frames, 900 two-frame units);
* ``movie`` — RVS-Movie ``tt0499549``, the longest RVS movie (2724 s at 1 FPS), sampled at 0.5 FPS.

Frames are fitted to 96-token pages (224x384 for 16:9: 84 vision tokens per unit). LoRe systems
stream the whole video through one session, sample the worker's exact ``MemoryLedger`` every
``--sample-every`` units and ask a real RVS question at every checkpoint. The stock system sends,
for every probe duration, one request holding the whole clip so far (the same units, the same
prompt tokens LoRe commits) and records its prompt tokens, KV footprint and latency, up to the
context wall of its KV pool.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from common import (
    MODEL,
    RESULTS,
    RVS_EGO_QA,
    RVS_EGO_VIDEO,
    RVS_MOVIE_QA,
    RVS_MOVIE_VIDEO,
    SAMPLE_FPS,
    UNIT_SLOTS,
    Frames,
    LogTee,
    environment,
    generate,
    gpu_used_bytes,
    kv_bytes_per_token,
    log,
    meminfo,
    percentiles,
    receipt_summary,
    sample_mp4,
    sample_npy,
    settled,
    start_stock_engine,
    write_json,
)

SYSTEMS = ("stock", "window_only", "exact_archive", "lore")
CHECKPOINTS_MIN = (5, 10, 20, 30, 40, 50, 60)
STOCK_PROBES_MIN = (1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60)
FALLBACK_QUESTION = "Summarize what has happened in the video so far."
MAX_ANSWER_TOKENS = 32


def load_source(name: str, minutes: float) -> tuple[Frames, list[dict[str, Any]], str]:
    until = minutes * 60.0
    if name == "ego":
        frames = sample_mp4(RVS_EGO_VIDEO, until=until)
        qa_path, video_id = RVS_EGO_QA, RVS_EGO_VIDEO.stem
    else:
        frames = sample_npy(RVS_MOVIE_VIDEO)
        frames = Frames(
            frames.rgb[: frames.until(until)],
            frames.pts[: frames.until(until)],
            frames.source,
            frames.source_size,
        )
        qa_path, video_id = RVS_MOVIE_QA, RVS_MOVIE_VIDEO.stem
    entry = next(v for v in json.loads(qa_path.read_text()) if v["video_id"] == video_id)
    return frames, entry["conversations"], video_id


def checkpoint_question(conversations: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    """The RVS question whose answer window ends last at or before ``seconds`` (first in file order on ties)."""
    eligible = [c for c in conversations if c["end_time"] <= seconds]
    if not eligible:
        return {
            "question": FALLBACK_QUESTION,
            "answer": None,
            "start_time": None,
            "end_time": None,
            "generic": True,
        }
    latest = max(c["end_time"] for c in eligible)
    chosen = next(c for c in eligible if c["end_time"] == latest)
    return {**chosen, "generic": False}


def stream_meta(frames: Frames, source: str, video_id: str) -> dict[str, Any]:
    return {
        "source": source,
        "video_id": video_id,
        "path": frames.source,
        "frames": len(frames),
        "units": len(frames) // 2,
        "duration_s": float(frames.pts[-1]) if len(frames) else 0.0,
        "sample_fps": SAMPLE_FPS,
        "source_size_hw": list(frames.source_size),
        "frame_size_hw": list(frames.size),
    }


# ---------------------------------------------------------------------------------- LoRe engine systems


async def run_lore_system(args: argparse.Namespace, frames: Frames, conversations, meta) -> dict[str, Any]:
    from lore_omni.serving.engine import LoReOmniEngine
    from lore_omni.serving.protocol import SessionSpec

    spec_args = {
        "policy": args.system,
        "window_pages": args.window_pages,
        "max_page_tokens": UNIT_SLOTS,
        "top_k": args.top_k,
        "key_rank": 8,
        "value_rank": 16,
        "excess_threshold": 0.08,
        "drift_threshold": 0.10,
    }
    engine = await LoReOmniEngine.create(str(MODEL), gpu_memory_utilization=args.gpu_share)
    try:
        # Warm-up: one throwaway session exercises ingest and the query path before anything is timed.
        warm = await engine.open_session(SessionSpec(**{**spec_args, "window_pages": 2}))
        for i in range(8):
            await warm.push_frame(frames.rgb[i], float(frames.pts[i]))
        await warm.ask("What is happening?", max_tokens=4)
        await warm.close()
        await settled(engine)

        session = await engine.open_session(
            SessionSpec(**spec_args, extras={"benchmark": "endurance", **meta})
        )
        gpu_after_open = gpu_used_bytes()
        checkpoints = [m for m in CHECKPOINTS_MIN if m * 60 <= meta["duration_s"] + 2.0]
        if not checkpoints or checkpoints[-1] * 60 < meta["duration_s"] - 60:
            checkpoints.append(math.ceil(meta["duration_s"] / 60))
        pending = collections.deque(checkpoints)
        timeline: list[dict[str, Any]] = []
        queries: list[dict[str, Any]] = []
        ingest_ms: list[float] = []
        started = time.perf_counter()

        async def sample(stream_s: float) -> None:
            stats = await session.stats()
            ledger = stats["ledger"]
            memory = stats["memory"]
            timeline.append(
                {
                    "stream_s": stream_s,
                    "units": stats["num_pages"],
                    "wall_s": time.perf_counter() - started,
                    "ledger": ledger,
                    "memory": {k: v for k, v in memory.items() if not isinstance(v, list | dict)},
                    "segmentation": stats["segmentation"],
                    "host_mem_available": meminfo().get("MemAvailable"),
                    "gpu_used_bytes_device": gpu_used_bytes(),
                }
            )

        async def ask(minute: float) -> None:
            qa = checkpoint_question(conversations, minute * 60)
            answer = await session.ask(qa["question"], max_tokens=MAX_ANSWER_TOKENS)
            summary = receipt_summary(answer.receipt)
            queries.append(
                {
                    "minute": minute,
                    "units_seen": (await session.summary())["num_pages"],
                    "question": qa["question"],
                    "reference_answer": qa["answer"],
                    "question_window_s": [qa["start_time"], qa["end_time"]],
                    "generic_question": qa["generic"],
                    "answer": answer.text,
                    "first_token_s": answer.first_token_s,
                    "latency_s": answer.latency_s,
                    "output_tokens": len(answer.token_ids),
                    "receipt": summary,
                }
            )
            log(
                f"{args.system} @ {minute:g} min: ttft {answer.first_token_s:.3f}s total {answer.latency_s:.3f}s "
                f"retrieval {summary['retrieval_ms']:.1f} recon {summary['reconstruction_ms']:.1f} "
                f"attn {summary['attention_ms']:.1f} ms | {answer.text!r}"
            )

        await sample(0.0)
        for index in range(len(frames)):
            pts = float(frames.pts[index])
            while pending and pts >= pending[0] * 60:
                await ask(pending.popleft())
            tick = time.perf_counter()
            committed = await session.push_frame(frames.rgb[index], pts)
            if committed:
                ingest_ms.append((time.perf_counter() - tick) * 1e3)
                units = len(ingest_ms)
                if units % args.sample_every == 0:
                    await sample(pts + 1.0 / SAMPLE_FPS)
                if units % 75 == 0:
                    last = timeline[-1]["ledger"]
                    log(
                        f"{args.system}: {units} units ({pts / 60:.1f} min), ingest p50 "
                        f"{np.median(ingest_ms[-75:]):.0f} ms, gpu {last['gpu_bytes'] / 2**20:.0f} MiB, "
                        f"cpu {last['cpu_bytes'] / 2**30:.2f} GiB, ratio {last['compression_ratio']}"
                    )
        stream_end = float(frames.pts[-1]) + 1.0 / SAMPLE_FPS
        if timeline[-1]["units"] != len(ingest_ms):
            await sample(stream_end)
        while pending:
            await ask(pending.popleft())
        wall = time.perf_counter() - started
        final = await session.stats()
        runtime = await settled(engine)
        closed = await session.close()
    finally:
        engine.shutdown()

    segments = final["segments"]
    lengths = [len(s["page_ids"]) for s in segments]
    writes = final["writes"].get("ingest", {})
    return {
        "system": args.system,
        "engine": "LoReOmniEngine",
        "session_spec": final["spec"],
        "gpu_memory_utilization": args.gpu_share,
        "gpu_used_bytes_device_after_open": gpu_after_open,
        "timeline": timeline,
        "queries": queries,
        "ingest": {
            "client_ms": ingest_ms,
            "client": percentiles(ingest_ms),
            "worker_total_ms": writes.get("total_ms"),
            "worker_max_ms": writes.get("max_ms"),
            "worker_mean_ms": writes["total_ms"] / writes["count"] if writes.get("count") else None,
            "units": len(ingest_ms),
            "unit_tokens_total": writes.get("tokens"),
            "realtime_budget_ms": 2.0 / SAMPLE_FPS * 1e3,
            "effective_fps": 2 * len(ingest_ms) / (sum(ingest_ms) / 1e3) if ingest_ms else None,
        },
        "wall_s": wall,
        "final": {
            "ledger": final["ledger"],
            "memory": final["memory"],
            "segmentation": final["segmentation"],
            "num_pages": final["num_pages"],
            "position_end": final["position_end"],
        },
        "segments": {
            "count": len(segments),
            "lengths_units": lengths,
            "states": dict(collections.Counter(s["state"] for s in segments)),
            "layouts": dict(collections.Counter(str(s["layout"]) for s in segments)),
            "median_units": float(np.median(lengths)) if lengths else None,
            "mean_units": float(np.mean(lengths)) if lengths else None,
            "max_units": max(lengths, default=None),
        },
        "runtime_after_finish": runtime,
        "closed": closed,
    }


# ---------------------------------------------------------------------------------- stock AsyncOmni


async def engine_healthy(omni: Any) -> bool:
    try:
        await asyncio.wait_for(omni.check_health(), timeout=60)
    except Exception:  # noqa: BLE001
        return False
    return not omni.errored


async def run_stock(args: argparse.Namespace, frames: Frames, conversations, meta) -> dict[str, Any]:
    """Raw growing context: one request per probe holding every unit seen so far, no LoRe."""
    from lore_omni.serving.video import VideoFrame

    per_token = kv_bytes_per_token()
    probes = [m for m in args.stock_probes if m * 60 <= meta["duration_s"] + 2.0]
    tee = LogTee()
    with tee:
        omni, prompts = await start_stock_engine(
            gpu_memory_utilization=args.gpu_share,
            max_model_len=-1,  # vLLM auto-fits the longest context its KV pool can hold
            enable_chunked_prefill=True,  # stock default: prefill long prompts in chunks
            max_num_batched_tokens=8192,
            limit_mm_per_prompt={
                "video": {"count": len(frames) // 2 + 1, "num_frames": 2, "width": 384, "height": 224}
            },
        )
    records: list[dict[str, Any]] = []
    max_model_len = None
    block_tokens = 16
    try:
        config = await omni.get_vllm_config()
        max_model_len = getattr(getattr(config, "model_config", None), "max_model_len", None)
        block_tokens = int(getattr(getattr(config, "cache_config", None), "block_size", None) or 16)
        warm = prompts.full_prompt(
            "What is happening?", tuple(VideoFrame(frames.rgb[i], float(frames.pts[i])) for i in range(4))
        )
        await generate(omni, warm, 4, "stock-warmup")
        for index, minute in enumerate(probes):
            count = frames.until(minute * 60.0)
            count -= count % 2
            units = [
                (
                    VideoFrame(frames.rgb[i], float(frames.pts[i])),
                    VideoFrame(frames.rgb[i + 1], float(frames.pts[i + 1])),
                )
                for i in range(0, count, 2)
            ]
            qa = checkpoint_question(conversations, minute * 60)
            prompt = {
                "prompt": prompts.prefix
                + prompts.unit_placeholder * len(units)
                + prompts.suffix(qa["question"]),
                "multi_modal_data": {"video": [prompts.video_item(unit) for unit in units]},
            }
            record: dict[str, Any] = {"minute": minute, "units": len(units), "question": qa["question"]}
            host_before = meminfo().get("MemAvailable")
            try:
                result = await asyncio.wait_for(
                    generate(omni, prompt, MAX_ANSWER_TOKENS, f"stock-probe-{index}"),
                    timeout=args.stock_timeout,
                )
            except Exception as error:  # noqa: BLE001 - the failure mode *is* the measurement
                record.update(status="failed", error=f"{type(error).__name__}: {error}"[:2000])
                log(f"stock @ {minute} min ({len(units)} units): FAILED {record['error'][:300]}")
                records.append(record)
                if not await engine_healthy(omni):
                    log("stock engine is dead; remaining probes are not attempted")
                    break
                continue
            blocks = math.ceil(result.prompt_tokens / block_tokens)
            record.update(
                status="ok",
                prompt_tokens=result.prompt_tokens,
                kv_bytes=result.prompt_tokens * per_token,
                kv_bytes_paged=blocks * block_tokens * per_token,
                first_token_s=result.first_token_s,
                latency_s=result.latency_s,
                output_tokens=result.output_tokens,
                answer=result.text,
                host_mem_available_before=host_before,
                gpu_used_bytes_device=gpu_used_bytes(),
            )
            records.append(record)
            log(
                f"stock @ {minute} min: {result.prompt_tokens} tokens, KV {record['kv_bytes'] / 2**30:.2f} GiB, "
                f"ttft {result.first_token_s:.2f}s | {result.text!r}"
            )
    finally:
        omni.shutdown()

    capacity = tee.search(r"KV cache size: ([\d,]+) tokens")
    fitted = tee.search(r"max_model_len from (\d+) to (\d+)")
    full_fit = tee.search(r"full model context length (\d+) fits")
    available = tee.search(r"\(([\d.]+) GiB GPU (?:available for|left for) the KV cache")
    resolved = (
        int(fitted[-1].group(2)) if fitted else int(full_fit[-1].group(1)) if full_fit else max_model_len
    )
    tokens_per_minute = None
    ok = [r for r in records if r["status"] == "ok" and r["units"]]
    if ok:
        tokens_per_minute = float(
            np.polyfit([r["minute"] for r in ok], [r["prompt_tokens"] for r in ok], 1)[0]
        )
    return {
        "system": "stock",
        "engine": "AsyncOmni (stock vLLM-Omni AR worker)",
        "gpu_memory_utilization": args.gpu_share,
        "engine_args": {
            "max_model_len": -1,
            "enable_chunked_prefill": True,
            "max_num_batched_tokens": 8192,
            "enable_prefix_caching": False,
            "enforce_eager": True,
        },
        "kv_bytes_per_token": per_token,
        "kv_block_tokens": block_tokens,
        "kv_pool_tokens": int(capacity[-1].group(1).replace(",", "")) if capacity else None,
        "kv_pool_gib_logged": float(available[-1].group(1)) if available else None,
        "max_model_len_resolved": resolved,
        "max_model_len_client_config": max_model_len,
        "tokens_per_minute_fit": tokens_per_minute,
        "context_wall_minutes": resolved / tokens_per_minute if resolved and tokens_per_minute else None,
        "probes": records,
        "engine_log_matches": [m.group(0) for m in capacity + fitted + full_fit + available],
        "websocket_buffer_note": (
            "vllm_omni.entrypoints.openai.video_stream_base.StreamingVideoSessionConfig: max_frames default 50 "
            "(le=256), num_frames default 4 (le=128); oldest frames are dropped FIFO"
        ),
    }


# ---------------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--source", choices=("ego", "movie"), default="ego")
    parser.add_argument("--minutes", type=float, default=60.0, help="stream length (capped by the video)")
    parser.add_argument("--window-pages", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument(
        "--gpu-share", type=float, default=None, help="gpu_memory_utilization (0.45 LoRe, 0.9 stock)"
    )
    parser.add_argument("--sample-every", type=int, default=15, help="ledger sample period, in units")
    parser.add_argument(
        "--stock-probes", type=lambda s: [float(x) for x in s.split(",")], default=list(STOCK_PROBES_MIN)
    )
    parser.add_argument("--stock-timeout", type=float, default=900.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.gpu_share is None:
        args.gpu_share = 0.9 if args.system == "stock" else 0.45
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    suffix = f"_{round(args.gpu_share * 100)}" if args.system == "stock" else ""
    out = args.out or RESULTS / f"endurance_{args.source}_{args.system}{suffix}.json"
    frames, conversations, video_id = load_source(args.source, args.minutes)
    meta = stream_meta(frames, args.source, video_id)
    log(
        f"{args.system} on {video_id}: {meta['frames']} frames {meta['frame_size_hw']} over {meta['duration_s']:.0f}s"
    )
    runner = run_stock if args.system == "stock" else run_lore_system
    result = asyncio.run(runner(args, frames, conversations, meta))
    write_json(out, {"benchmark": "endurance", "stream": meta, "environment": environment(), **result})
    return 0


if __name__ == "__main__":
    sys.exit(main())
