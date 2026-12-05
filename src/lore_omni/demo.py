"""``lore-omni demo``: stream a local video file to ``lore-omni serve`` and ask about it.

Frames are sampled at ``fps`` (the first decoded frame at or after every ``k / fps``
second, sent with its decoded PTS). A question ``"text@t"`` is asked once the
stream reaches ``t`` seconds, i.e. over every frame with ``pts < t``; a question
without ``@t`` is asked at the end of the clip.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .client import LoReWebSocketClient

__all__ = ["DemoQuestion", "parse_question", "run_demo", "sample_frames"]

MiB = 2**20
_AT = re.compile(r"^(?P<text>.*\S)\s*@\s*(?P<at>\d+(?:\.\d*)?)\s*s?\s*$", re.DOTALL)


@dataclass(frozen=True)
class DemoQuestion:
    text: str
    at: float | None = None
    """Stream time (seconds) at which to ask; ``None``: at the end of the clip."""


def parse_question(spec: str) -> DemoQuestion:
    """``"What is on the table?@12.5"`` -> asked at 12.5 s; without ``@t`` -> at the end."""
    match = _AT.match(spec)
    if match is None:
        text = spec.strip()
        if not text:
            raise ValueError("empty question")
        return DemoQuestion(text)
    return DemoQuestion(match["text"].strip(), float(match["at"]))


def sample_frames(
    path: str | Path, *, fps: float, max_edge: int | None = None, until: float | None = None
) -> Iterator[tuple[np.ndarray, float]]:
    """``(rgb, pts_seconds)``: the first decoded frame at or after every ``k / fps`` second."""
    import av

    if fps <= 0:
        raise ValueError("fps must be positive")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        count, next_time = 0, 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts = float(frame.pts * stream.time_base)
            if until is not None and pts >= until:
                return
            if pts + 1e-6 < next_time:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            if max_edge and max(rgb.shape[:2]) > max_edge:
                import cv2

                scale = max_edge / max(rgb.shape[:2])
                size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            yield np.ascontiguousarray(rgb), pts
            count += 1
            next_time = count / fps


@dataclass
class _Report:
    out: TextIO
    quiet: bool = False
    answers: list[dict[str, Any]] = field(default_factory=list)

    def line(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def progress(self, ack: dict[str, Any], pts: float) -> None:
        if self.quiet or not ack["committed_unit"]:
            return
        ratio = ack["compression_ratio"]
        self.line(
            f"[{pts:8.1f}s] unit {ack['num_pages']:>4} | window {ack['window_pages']:>3}  "
            f"archived {ack['archived_pages']:>4} | segments {ack['segments']:>3} | "
            f"ratio {f'{ratio:5.2f}x' if ratio else '   -  '} | GPU {ack['gpu_bytes'] / MiB:7.1f} MiB  "
            f"CPU {ack['cpu_bytes'] / MiB:7.1f} MiB | {ack['ingest_ms']:6.0f} ms"
        )


def _receipt_summary(receipt: dict[str, Any] | None) -> str:
    if not receipt:
        return "no receipt"
    hits = receipt.get("archived_hits") or []
    mean_hits = sum(hits) / len(hits) if hits else 0.0
    candidates = len(receipt.get("candidate_page_ids") or [])
    return (
        f"retrieved {mean_hits:.1f}/{candidates} archived units per layer, "
        f"retrieval {receipt.get('retrieval_ms', 0.0):.1f} ms"
    )


async def _ask(
    client: LoReWebSocketClient,
    report: _Report,
    index: int,
    question: DemoQuestion,
    at: float,
    params: dict[str, Any],
) -> None:
    report.line(f"\nQ{index} @ {at:.1f}s: {question.text}")
    report.out.write(f"A{index}: ")
    report.out.flush()
    stream = client.query(question.text, **params)
    async for delta in stream:
        report.out.write(delta)
        report.out.flush()
    done = await stream
    report.line()
    first = done.get("first_token_s")
    report.line(
        f"    ({done.get('num_tokens', 0)} tokens, first token {first if first is None else f'{first:.2f}'} s, "
        f"total {done.get('latency_s', 0.0):.2f} s; {_receipt_summary(done.get('receipt'))})"
    )
    report.answers.append(
        {
            "question": question.text,
            "at_s": at,
            "answer": done.get("text", ""),
            "status": done.get("status"),
            "latency_s": done.get("latency_s"),
            "first_token_s": first,
            "receipt": done.get("receipt"),
        }
    )


async def run_demo(
    url: str,
    video: str | Path,
    *,
    questions: list[DemoQuestion],
    fps: float = 0.5,
    send_max_edge: int | None = 1024,
    duration: float | None = None,
    realtime: bool = False,
    max_tokens: int = 64,
    session: dict[str, Any] | None = None,
    out: TextIO | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Stream ``video`` to the server at ``url`` and answer ``questions``; returns the run summary."""
    report = _Report(out or sys.stdout, quiet)
    pending = sorted((q for q in questions if q.at is not None), key=lambda q: q.at or 0.0)
    final = [q for q in questions if q.at is None]
    params = {"max_tokens": max_tokens}
    config = dict(session or {})
    if send_max_edge and config.get("resize_max_edge"):
        send_max_edge = min(send_max_edge, int(config["resize_max_edge"]))
    started = time.perf_counter()
    async with await LoReWebSocketClient.connect(url, **config) as client:
        spec = client.spec
        report.line(
            f"lore-omni demo: {Path(video).name} -> {url} | session {client.session_id} | policy {spec.get('policy')}, "
            f"window {spec.get('window_pages')} units, {spec.get('max_page_tokens')} tokens/unit, {fps:g} FPS"
        )
        frames, stream_time, asked = 0, 0.0, 0
        clock = time.perf_counter()
        for rgb, pts in sample_frames(video, fps=fps, max_edge=send_max_edge, until=duration):
            while pending and (pending[0].at or 0.0) <= pts:
                asked += 1
                question = pending.pop(0)
                await _ask(client, report, asked, question, question.at or 0.0, params)
            if realtime:
                await asyncio.sleep(max(0.0, pts - (time.perf_counter() - clock)))
            ack = await client.send_frame(rgb, pts_ms=pts * 1e3)
            frames += 1
            stream_time = pts
            report.progress(ack, pts)
        for question in [*pending, *final]:
            asked += 1
            await _ask(client, report, asked, question, stream_time, params)
        stats = await client.close()
    elapsed = time.perf_counter() - started
    summary = _summarize(stats, frames, stream_time, elapsed, report.answers)
    _print_summary(report, summary)
    return summary


def _summarize(
    stats: dict[str, Any], frames: int, stream_time: float, elapsed: float, answers: list[dict[str, Any]]
) -> dict[str, Any]:
    ledger = stats.get("ledger", {})
    ingest = stats.get("writes", {}).get("ingest", {})
    latencies = [a["latency_s"] for a in answers if a.get("latency_s") is not None]
    return {
        "session_id": stats.get("session_id"),
        "frames": frames,
        "stream_seconds": stream_time,
        "wall_seconds": elapsed,
        "units": stats.get("num_pages", 0),
        "segments": len(stats.get("segments", [])),
        "segmentation": stats.get("segmentation", {}),
        "ledger": ledger,
        "unit_write_ms_mean": ingest["total_ms"] / ingest["count"] if ingest.get("count") else None,
        "unit_write_ms_max": ingest.get("max_ms"),
        "mean_frame_ingest_ms": stats.get("server", {}).get("mean_frame_ingest_ms"),
        "answer_latency_s_mean": sum(latencies) / len(latencies) if latencies else None,
        "answers": answers,
        "closed": stats.get("closed"),
    }


def _print_summary(report: _Report, summary: dict[str, Any]) -> None:
    ledger = summary["ledger"]
    ratio = ledger.get("compression_ratio")
    write = summary["unit_write_ms_mean"]
    latency = summary["answer_latency_s_mean"]
    report.line("\n--- summary " + "-" * 60)
    report.line(
        f"stream     {summary['frames']} frames / {summary['units']} units over {summary['stream_seconds']:.1f} s "
        f"of video in {summary['wall_seconds']:.1f} s"
    )
    report.line(
        f"memory     window {ledger.get('window_pages', 0)} units, archived {ledger.get('archived_pages', 0)} units "
        f"in {summary['segments']} segments ({summary['segmentation'].get('cuts', 0)} cuts)"
    )
    report.line(
        f"bytes      GPU {ledger.get('gpu_bytes', 0) / MiB:.1f} MiB, CPU {ledger.get('cpu_bytes', 0) / MiB:.1f} MiB, "
        f"archive {ledger.get('archive_bytes', 0) / MiB:.1f} MiB"
        + (f" ({ratio:.2f}x smaller than raw KV)" if ratio else "")
    )
    report.line(
        "latency    unit write "
        + (f"{write:.0f} ms mean / {summary['unit_write_ms_max']:.0f} ms max" if write is not None else "-")
        + (f", answers {latency:.2f} s mean" if latency is not None else "")
    )


def write_json(path: str | Path, summary: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(summary, indent=2, default=str))
