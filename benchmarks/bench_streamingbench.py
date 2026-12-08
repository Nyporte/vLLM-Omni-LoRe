"""Benchmark B: StreamingBench (real-time visual) multi-video accuracy, compression and latency.

Deterministic subset, written once by ``--select`` to ``results/streamingbench_selection.json``:
videos with at least ``--min-prior`` ``Prior`` (historical-clue) questions whose last question is
at least ``--min-last`` seconds into the video, ranked by (Prior questions desc, last question time
desc, sample id), the top ``--videos``, plus ``sample_203`` (continuity with Stage 2).

Every condition sees identical frames (decoded at 0.5 FPS with their actual PTS, fitted to
96-token pages) and identical multiple-choice prompts; a question at ``time_stamp`` sees every
frame with ``pts < time_stamp``; greedy decoding of 16 tokens; the answer is the first option letter::

    python benchmarks/bench_streamingbench.py --select
    python benchmarks/bench_streamingbench.py --condition stock_recent   # stock AsyncOmni, latest 24 frames
    python benchmarks/bench_streamingbench.py --condition window_only    # LoRe engine, window 12, no archive
    python benchmarks/bench_streamingbench.py --condition exact_archive  # + uncompressed archive, ReKV top-32
    python benchmarks/bench_streamingbench.py --condition lore           # + LoRe K8/V16 archive, calibrated top-32
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

from common import (
    MODEL,
    RESULTS,
    SB_VIDEOS,
    UNIT_SLOTS,
    MCQuestion,
    environment,
    generate,
    load_streamingbench,
    log,
    parse_choice,
    receipt_summary,
    sample_mp4,
    settled,
    start_stock_engine,
    write_json,
)

CONDITIONS = ("stock_recent", "window_only", "exact_archive", "lore")
SELECTION = RESULTS / "streamingbench_selection.json"
CONTINUITY_SAMPLE = 203
MAX_ANSWER_TOKENS = 16


def video_path(sample: int) -> Path:
    return SB_VIDEOS / f"sample_{sample}" / "video.mp4"


def select(args: argparse.Namespace) -> dict[str, Any]:
    questions = load_streamingbench()
    candidates = []
    for sample, qs in questions.items():
        prior = sum(q.clue == "Prior" for q in qs)
        last = max(q.cutoff for q in qs)
        if video_path(sample).exists() and prior >= args.min_prior and last >= args.min_last:
            candidates.append((-prior, -last, sample))
    chosen = [sample for _, _, sample in sorted(candidates)[: args.videos]]
    if CONTINUITY_SAMPLE not in chosen:
        chosen.append(CONTINUITY_SAMPLE)
    videos = []
    for sample in chosen:
        qs = questions[sample]
        videos.append(
            {
                "sample": sample,
                "path": str(video_path(sample)),
                "questions": len(qs),
                "prior_questions": sum(q.clue == "Prior" for q in qs),
                "last_cutoff_s": max(q.cutoff for q in qs),
                "question_ids": [q.question_id for q in qs],
            }
        )
    return {
        "rule": (
            f"videos with >= {args.min_prior} Prior questions and last question >= {args.min_last:g} s, "
            f"sorted by (Prior desc, last question time desc, sample id), top {args.videos}, "
            f"plus sample_{CONTINUITY_SAMPLE}"
        ),
        "csv": "Real_Time_Visual_Understanding.csv",
        "eligible_videos": len(candidates),
        "videos": videos,
        "total_questions": sum(v["questions"] for v in videos),
        "prior_questions": sum(v["prior_questions"] for v in videos),
        "streamed_seconds": sum(v["last_cutoff_s"] for v in videos),
    }


def question_record(q: MCQuestion, text: str) -> dict[str, Any]:
    predicted = parse_choice(text)
    return {
        "question_id": q.question_id,
        "sample": q.sample,
        "task_type": q.task_type,
        "temporal_clue_type": q.clue,
        "time_stamp_s": q.cutoff,
        "ground_truth": q.answer,
        "predicted": predicted,
        "correct": predicted == q.answer,
        "raw_output": text,
    }


# ---------------------------------------------------------------------------------- LoRe engine conditions


async def run_lore_engine(args: argparse.Namespace, videos: list[dict[str, Any]]) -> dict[str, Any]:
    from lore_omni.serving.engine import LoReOmniEngine
    from lore_omni.serving.protocol import SessionSpec

    questions = load_streamingbench()
    spec_args = {
        "policy": args.condition,
        "window_pages": args.window_pages,
        "max_page_tokens": UNIT_SLOTS,
        "top_k": args.top_k,
        "key_rank": 8,
        "value_rank": 16,
        "excess_threshold": 0.08,
        "drift_threshold": 0.10,
    }
    records: list[dict[str, Any]] = []
    per_video: list[dict[str, Any]] = []
    engine = await LoReOmniEngine.create(str(MODEL), gpu_memory_utilization=args.gpu_share)
    try:
        first = sample_mp4(video_path(videos[0]["sample"]), until=videos[0]["last_cutoff_s"])
        warm = await engine.open_session(SessionSpec(**{**spec_args, "window_pages": 2}))
        for i in range(8):
            await warm.push_frame(first.rgb[i], float(first.pts[i]))
        await warm.ask("What is happening?", max_tokens=4)
        await warm.close()
        await settled(engine)

        for video in videos:
            sample = video["sample"]
            frames = sample_mp4(video_path(sample), until=video["last_cutoff_s"])
            session = await engine.open_session(SessionSpec(**spec_args, extras={"sample": sample}))
            cursor, ingest_s, units, correct = 0, 0.0, 0, 0
            for q in questions[sample]:
                tick = time.perf_counter()
                while cursor < len(frames) and frames.pts[cursor] < q.cutoff:
                    units += await session.push_frame(frames.rgb[cursor], float(frames.pts[cursor]))
                    cursor += 1
                ingest_s += time.perf_counter() - tick
                summary = await session.summary()
                answer = await session.ask(q.prompt, max_tokens=MAX_ANSWER_TOKENS)
                record = question_record(q, answer.text)
                record.update(
                    condition=args.condition,
                    frames_seen=cursor,
                    units_committed=summary["num_pages"],
                    archived_units=summary["archived_pages"],
                    provisional_pts=answer.provisional_pts,
                    first_token_s=answer.first_token_s,
                    latency_s=answer.latency_s,
                    receipt=receipt_summary(answer.receipt),
                )
                records.append(record)
                correct += record["correct"]
            stats = await session.stats()
            await session.close()
            ledger = stats["ledger"]
            writes = stats["writes"].get("ingest", {})
            segments = stats["segments"]
            per_video.append(
                {
                    "sample": sample,
                    "frames": cursor,
                    "units": units,
                    "frame_size_hw": list(frames.size),
                    "source_size_hw": list(frames.source_size),
                    "questions": len(questions[sample]),
                    "correct": correct,
                    "ledger": ledger,
                    "memory": stats["memory"],
                    "segmentation": stats["segmentation"],
                    "segment_lengths_units": [len(s["page_ids"]) for s in segments],
                    "ingest_wall_s": ingest_s,
                    "ingest_ms_per_unit_client": ingest_s * 1e3 / units if units else None,
                    "ingest_ms_per_unit_worker": writes["total_ms"] / writes["count"]
                    if writes.get("count")
                    else None,
                    "effective_fps": cursor / ingest_s if ingest_s else None,
                }
            )
            log(
                f"{args.condition} sample_{sample}: {correct}/{len(questions[sample])} | {units} units, archive "
                f"{ledger['archive_bytes'] / 2**20:.1f} MiB, ratio {ledger['compression_ratio']}, "
                f"{per_video[-1]['ingest_ms_per_unit_client']:.0f} ms/unit"
            )
        runtime = await settled(engine)
    finally:
        engine.shutdown()
    return {
        "engine": "LoReOmniEngine",
        "session_spec": SessionSpec(**spec_args).to_dict(),
        "records": records,
        "videos": per_video,
        "runtime_after_finish": runtime,
    }


# ---------------------------------------------------------------------------------- stock recent-frame window


async def run_stock_recent(args: argparse.Namespace, videos: list[dict[str, Any]]) -> dict[str, Any]:
    """vLLM-Omni's streaming baseline: a bounded buffer of the latest frames, one stock request per question."""
    from lore_omni.serving.video import VideoFrame

    questions = load_streamingbench()
    omni, prompts = await start_stock_engine(gpu_memory_utilization=args.gpu_share)
    records: list[dict[str, Any]] = []
    per_video: list[dict[str, Any]] = []
    try:
        first = sample_mp4(video_path(videos[0]["sample"]), until=videos[0]["last_cutoff_s"])
        clip = tuple(VideoFrame(first.rgb[i], float(first.pts[i])) for i in range(4))
        await generate(omni, prompts.full_prompt("What is happening?", clip), 4, "stock-warmup")
        for video in videos:
            sample = video["sample"]
            frames = sample_mp4(video_path(sample), until=video["last_cutoff_s"])
            correct = 0
            for index, q in enumerate(questions[sample]):
                seen = frames.until(q.cutoff)
                start = max(0, seen - args.recent_frames)
                if (seen - start) % 2 and seen - start > 1:
                    start += 1  # whole temporal patches, like the committed units
                clip = tuple(VideoFrame(frames.rgb[i], float(frames.pts[i])) for i in range(start, seen))
                result = await generate(
                    omni, prompts.full_prompt(q.prompt, clip), MAX_ANSWER_TOKENS, f"sb-{sample}-{index}"
                )
                record = question_record(q, result.text)
                record.update(
                    condition=args.condition,
                    frames_seen=seen,
                    frames_in_prompt=len(clip),
                    prompt_tokens=result.prompt_tokens,
                    first_token_s=result.first_token_s,
                    latency_s=result.latency_s,
                    receipt=None,
                )
                records.append(record)
                correct += record["correct"]
            per_video.append(
                {
                    "sample": sample,
                    "frames": len(frames),
                    "frame_size_hw": list(frames.size),
                    "source_size_hw": list(frames.source_size),
                    "questions": len(questions[sample]),
                    "correct": correct,
                }
            )
            log(f"stock_recent sample_{sample}: {correct}/{len(questions[sample])}")
    finally:
        omni.shutdown()
    return {
        "engine": "AsyncOmni (stock vLLM-Omni AR worker)",
        "recent_frames": args.recent_frames,
        "records": records,
        "videos": per_video,
    }


# ---------------------------------------------------------------------------------- main


def accuracy(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[bool]] = collections.defaultdict(list)
    for r in records:
        groups["overall"].append(r["correct"])
        groups[r["temporal_clue_type"]].append(r["correct"])
    return {k: {"correct": sum(v), "total": len(v), "accuracy": sum(v) / len(v)} for k, v in groups.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select", action="store_true", help="write the deterministic video selection")
    mode.add_argument("--prepare", action="store_true", help="decode and cache the selected videos' frames")
    mode.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--videos", type=int, default=17)
    parser.add_argument("--min-prior", type=int, default=3)
    parser.add_argument("--min-last", type=float, default=180.0)
    parser.add_argument("--window-pages", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument(
        "--recent-frames", type=int, default=24, help="stock_recent: latest frames per question"
    )
    parser.add_argument("--gpu-share", type=float, default=0.45)
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N selected videos (smoke runs)"
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.select:
        selection = select(args)
        write_json(SELECTION, selection)
        log(f"{len(selection['videos'])} videos, {selection['total_questions']} questions")
        return 0
    videos = json.loads(SELECTION.read_text())["videos"][: args.limit]
    if args.prepare:
        for video in videos:
            frames = sample_mp4(video_path(video["sample"]), until=video["last_cutoff_s"])
            log(f"sample_{video['sample']}: {len(frames)} frames {frames.size}")
        return 0
    runner = run_stock_recent if args.condition == "stock_recent" else run_lore_engine
    started = time.perf_counter()
    result = asyncio.run(runner(args, videos))
    payload = {
        "benchmark": "streamingbench",
        "condition": args.condition,
        "window_pages": args.window_pages,
        "top_k": args.top_k,
        "max_answer_tokens": MAX_ANSWER_TOKENS,
        "selection": [v["sample"] for v in videos],
        "accuracy": accuracy(result["records"]),
        "wall_s": time.perf_counter() - started,
        "environment": environment(),
        **result,
    }
    suffix = "" if args.limit is None else f"_limit{args.limit}"
    write_json(args.out or RESULTS / f"streamingbench_{args.condition}{suffix}.json", payload)
    overall = payload["accuracy"]["overall"]
    log(f"{args.condition}: {overall['correct']}/{overall['total']} = {overall['accuracy']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
