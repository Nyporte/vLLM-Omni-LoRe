"""Shared plumbing of the Stage-4 benchmarks: paths, frame sources, engines, prompts and JSON I/O.

Every benchmark script runs on the GPU host (``Nyporte-PC-Ubuntu``) with the
project venv and writes its raw measurements to ``benchmarks/results/``.
Frames are sampled once per source and cached as ``.npz`` under
``$LORE_BENCH_CACHE`` (default ``~/Data/Cache/lore_bench``) so every system
sees byte-identical frames.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(os.environ.get("LORE_DATA", Path.home() / "Data"))
MODEL = Path(os.environ.get("LORE_QWEN3_VL", DATA / "Models/Qwen/Qwen3-VL-4B-Instruct"))
CACHE = Path(os.environ.get("LORE_BENCH_CACHE", DATA / "Cache/lore_bench"))
RESULTS = Path(__file__).resolve().parent / "results"

RVS_EGO_VIDEO = DATA / "Datasets/RVS/ego/videos/9198b9a4-8d8f-4ba6-9924-4c86982d890a.mp4"
RVS_EGO_QA = DATA / "Datasets/RVS/ego/ego4d_oe.json"
RVS_MOVIE_VIDEO = DATA / "Datasets/RVS/movie/videos/tt0499549.npy"
RVS_MOVIE_QA = DATA / "Datasets/RVS/movie/movienet_oe.json"
SB_VIDEOS = DATA / "Datasets/StreamingBench/real_time_visual"
SB_CSV = DATA / "Datasets/StreamingBench/StreamingBench/Real_Time_Visual_Understanding.csv"

SAMPLE_FPS = 0.5
"""Frames per second fed to the model (one 2-frame unit every 4 s)."""
UNIT_SLOTS = 96
"""``SessionSpec.max_page_tokens``: 84 vision tokens + 2 markers + a <=10-token Qwen3-VL timestamp."""
VISION_ALIGNMENT = 32
"""Qwen3-VL ``patch_size * spatial_merge_size``."""
INSTRUCTION = "Answer with only the letter A, B, C, or D."
_CHOICE = re.compile(r"^\s*(?:\(?|[Aa]nswer\s*:\s*)?([ABCD])(?:[\s.)]|$)")


# ---------------------------------------------------------------------------------- frames


@dataclass(frozen=True)
class Frames:
    """Model-ready frames of one stream: ``rgb`` uint8 ``(N, H, W, 3)`` and decoded ``pts`` seconds ``(N,)``."""

    rgb: np.ndarray
    pts: np.ndarray
    source: str
    source_size: tuple[int, int]
    """``(height, width)`` of the original frames."""

    def __len__(self) -> int:
        return len(self.pts)

    def until(self, seconds: float) -> int:
        """Number of frames with ``pts < seconds``."""
        return int(np.searchsorted(self.pts, seconds, side="left"))

    @property
    def size(self) -> tuple[int, int]:
        return int(self.rgb.shape[1]), int(self.rgb.shape[2])


def fitted_size(height: int, width: int) -> tuple[int, int]:
    """The serving layer's page-budget fit (:class:`lore_omni.serving.frames.FrameFitter`) for 96-token units."""
    from lore_omni.serving.frames import FrameFitter

    return FrameFitter.for_page(alignment=VISION_ALIGNMENT, max_page_tokens=UNIT_SLOTS, max_edge=None).size(
        height, width
    )


def _resize(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bicubic resize with PIL's reducing gap, exactly as ``FrameFitter.__call__``."""
    from PIL import Image

    height, width = size
    if rgb.shape[:2] == (height, width):
        return np.ascontiguousarray(rgb)
    image = Image.fromarray(np.ascontiguousarray(rgb)).resize(
        (width, height), Image.Resampling.BICUBIC, reducing_gap=2.0
    )
    return np.asarray(image, dtype=np.uint8)


def _cache_path(source: Path, fps: float, until: float | None) -> Path:
    key = f"{source.resolve()}|{source.stat().st_size}|{fps}|{until}|{UNIT_SLOTS}|v1"
    digest = hashlib.sha1(key.encode()).hexdigest()[:12]
    return CACHE / f"{source.stem}_{fps:g}fps_{digest}.npz"


def _cached(source: Path, fps: float, until: float | None, build) -> Frames:
    path = _cache_path(source, fps, until)
    if path.exists():
        with np.load(path) as data:
            return Frames(data["rgb"], data["pts"], str(source), tuple(int(v) for v in data["source_size"]))
    started = time.perf_counter()
    frames = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rgb=frames.rgb, pts=frames.pts, source_size=np.asarray(frames.source_size))
    tmp.rename(path)
    log(f"sampled {len(frames)} frames of {source.name} in {time.perf_counter() - started:.0f}s -> {path}")
    return frames


def sample_mp4(path: Path, *, fps: float = SAMPLE_FPS, until: float | None = None) -> Frames:
    """The first decoded frame at or after every ``k / fps`` seconds (with its actual PTS), page-fitted."""

    def build() -> Frames:
        import av

        rgbs: list[np.ndarray] = []
        stamps: list[float] = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            source_size = (stream.codec_context.height, stream.codec_context.width)
            size = fitted_size(*source_size)
            next_time = 0.0
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts = float(frame.pts * stream.time_base)
                if until is not None and pts >= until:
                    break
                if pts + 1e-6 < next_time:
                    continue
                rgbs.append(_resize(frame.to_ndarray(format="rgb24"), size))
                stamps.append(pts)
                next_time = len(stamps) / fps
        return Frames(np.stack(rgbs), np.asarray(stamps, dtype=np.float64), str(path), source_size)

    return _cached(path, fps, until, build)


def sample_npy(path: Path, *, source_fps: float = 1.0, fps: float = SAMPLE_FPS) -> Frames:
    """Every ``source_fps / fps``-th frame of a ``(T, H, W, 3)`` uint8 array recorded at ``source_fps``."""

    def build() -> Frames:
        array = np.load(path, mmap_mode="r")
        step = round(source_fps / fps)
        indices = np.arange(0, len(array), step)
        source_size = (int(array.shape[1]), int(array.shape[2]))
        size = fitted_size(*source_size)
        rgb = np.stack([_resize(np.asarray(array[i]), size) for i in indices])
        return Frames(rgb, indices.astype(np.float64) / source_fps, str(path), source_size)

    return _cached(path, fps, None, build)


# ---------------------------------------------------------------------------------- StreamingBench


@dataclass(frozen=True)
class MCQuestion:
    question_id: str
    sample: int
    task_type: str
    clue: str
    """``temporal_clue_type``: ``Prior`` or ``Concurrent``."""
    question: str
    options: tuple[str, ...]
    answer: str
    cutoff: float
    """``time_stamp`` in seconds: the model sees every frame with ``pts < cutoff``."""

    @property
    def prompt(self) -> str:
        return "\n".join([self.question, *self.options, INSTRUCTION])


def _seconds(stamp: str) -> float:
    value = 0
    for part in stamp.split(":"):
        value = value * 60 + int(part)
    return float(value)


def load_streamingbench() -> dict[int, list[MCQuestion]]:
    """Real-time visual understanding questions grouped by sample id, in time order."""
    questions: dict[int, list[MCQuestion]] = {}
    with SB_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            sample = int(row["question_id"].split("_sample_")[1].rsplit("_", 1)[0])
            questions.setdefault(sample, []).append(
                MCQuestion(
                    question_id=row["question_id"],
                    sample=sample,
                    task_type=row["task_type"],
                    clue=row["temporal_clue_type"],
                    question=row["question"],
                    options=tuple(ast.literal_eval(row["options"])),
                    answer=row["answer"].strip(),
                    cutoff=_seconds(row["time_stamp"]),
                )
            )
    for qs in questions.values():
        qs.sort(key=lambda q: (q.cutoff, q.question_id))
    return questions


def parse_choice(text: str) -> str | None:
    match = _CHOICE.match(text)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------------- engines


def kv_bytes_per_token(model: Path = MODEL) -> int:
    """BF16 K+V bytes of one token across all decoder layers."""
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    head_dim = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
    return text["num_hidden_layers"] * text["num_key_value_heads"] * head_dim * 2 * 2


def stock_engine_args(**overrides: Any) -> dict[str, Any]:
    """Engine arguments of a *stock* Stage-0 engine (default vLLM-Omni AR worker, no LoRe)."""
    from lore_omni.serving.engine import lore_engine_args

    args = lore_engine_args(**overrides)
    del args["worker_cls"]
    return args


async def start_stock_engine(**overrides: Any) -> tuple[Any, Any]:
    """A stock ``AsyncOmni`` for Qwen3-VL and the LoRe prompt cutter (only used to build stock prompts)."""
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    from lore_omni.serving.pipelines import register_pipelines
    from lore_omni.serving.video import ModelFamily, QwenVLPrompts

    register_pipelines()
    omni = AsyncOmni(model=str(MODEL), **stock_engine_args(**overrides))
    try:
        prompts = QwenVLPrompts(await omni.get_tokenizer(), ModelFamily.QWEN3_VL)
    except BaseException:
        omni.shutdown()
        raise
    return omni, prompts


def greedy(max_tokens: int) -> Any:
    from vllm import SamplingParams

    return SamplingParams(max_tokens=max_tokens, temperature=0.0)


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    first_token_s: float | None
    latency_s: float


async def generate(omni: Any, prompt: dict[str, Any], max_tokens: int, request_id: str) -> Generation:
    """One untagged request on a stock engine, timed from submission."""
    from lore_omni.serving.engine import request_output

    started = time.perf_counter()
    first: float | None = None
    final = None
    async for item in omni.generate(prompt, request_id=request_id, sampling_params_list=[greedy(max_tokens)]):
        final = request_output(item)
        if first is None and final.outputs and final.outputs[0].token_ids:
            first = time.perf_counter() - started
    latency = time.perf_counter() - started
    assert final is not None
    completion = final.outputs[0]
    return Generation(
        completion.text, len(final.prompt_token_ids or ()), len(completion.token_ids), first, latency
    )


def wait_for_free_gpu(fraction: float = 0.85, timeout: float = 180.0) -> None:
    """Engine processes release the GPU asynchronously after shutdown."""
    import torch

    deadline = time.monotonic() + timeout
    while True:
        free, total = torch.cuda.mem_get_info()
        if free / total > fraction or time.monotonic() > deadline:
            return
        gc.collect()
        time.sleep(1.0)


async def settled(engine: Any, timeout: float = 10.0) -> dict[str, Any]:
    """LoRe runtime stats once vLLM has flushed finished requests to the worker."""
    import asyncio

    deadline = time.monotonic() + timeout
    while True:
        stats = await engine.runtime_stats()
        if (stats["active_requests"] == 0 and stats["answer_kv_bytes"] == 0) or time.monotonic() > deadline:
            return stats
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------------- engine logs


class LogTee:
    """Tee file descriptors 1 and 2 (inherited by vLLM's engine processes) and keep the lines.

    vLLM reports the resolved KV pool and the auto-fitted ``max_model_len`` only
    in its logs, from the engine-core process.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._saved: tuple[int, int] | None = None

    def __enter__(self) -> LogTee:
        sys.stdout.flush()
        sys.stderr.flush()
        read, write = os.pipe()
        self._saved = (os.dup(1), os.dup(2))
        os.dup2(write, 1)
        os.dup2(write, 2)
        os.close(write)
        self._thread = threading.Thread(target=self._pump, args=(read, self._saved[0]), daemon=True)
        self._thread.start()
        return self

    def _pump(self, read: int, out: int) -> None:
        pending = b""
        with os.fdopen(read, "rb", buffering=0) as pipe:
            while chunk := pipe.read(65536):
                os.write(out, chunk)
                pending += chunk
                *complete, pending = pending.split(b"\n")
                self.lines.extend(line.decode(errors="replace") for line in complete)

    def __exit__(self, *exc: object) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        assert self._saved is not None
        os.dup2(self._saved[0], 1)
        os.dup2(self._saved[1], 2)
        # Engine processes may still hold the pipe's write end; the daemon pump ends with them.

    def search(self, pattern: str) -> list[re.Match[str]]:
        regex = re.compile(pattern)
        return [m for line in list(self.lines) if (m := regex.search(line))]


# ---------------------------------------------------------------------------------- host / environment


def meminfo() -> dict[str, int]:
    """Host memory (bytes) from ``/proc/meminfo``."""
    values: dict[str, int] = {}
    with contextlib.suppress(OSError), open("/proc/meminfo") as handle:
        for line in handle:
            name, rest = line.split(":", 1)
            if name in ("MemTotal", "MemAvailable", "Cached", "SwapFree", "SwapTotal"):
                values[name] = int(rest.split()[0]) * 1024
    return values


def gpu_used_bytes() -> int:
    """Device-wide used memory (all processes), from the CUDA driver."""
    import torch

    free, total = torch.cuda.mem_get_info()
    return int(total - free)


def environment() -> dict[str, Any]:
    import importlib.metadata as md

    import torch

    def version(name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    props = torch.cuda.get_device_properties(0)
    return {
        "date_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "gpu": props.name,
        "gpu_memory_bytes": int(props.total_memory),
        "gpu_capability": f"{props.major}.{props.minor}",
        "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__,
        "vllm": version("vllm"),
        "vllm_omni": version("vllm-omni"),
        "transformers": version("transformers"),
        "vllm_omni_lore": version("vllm-omni-lore"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "host_memory_bytes": meminfo().get("MemTotal"),
        "model": MODEL.name,
    }


# ---------------------------------------------------------------------------------- output


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=1) + "\n")
    tmp.rename(path)
    log(f"wrote {path}")


def receipt_summary(receipt: dict[str, Any] | None) -> dict[str, Any] | None:
    """The scalar part of a worker retrieval receipt (per-layer page lists reduced to counts)."""
    if receipt is None:
        return None
    hits = receipt.get("archived_hits") or []
    context = receipt.get("context_tokens") or []
    selected = receipt.get("selected_page_ids") or []
    return {
        "retrieval_ms": receipt["retrieval_ms"],
        "reconstruction_ms": receipt["reconstruction_ms"],
        "attention_ms": receipt["attention_ms"],
        "prefill_ms": receipt["prefill_ms"],
        "decode_steps": receipt.get("decode_steps"),
        "prompt_tokens": receipt["prompt_tokens"],
        "provisional_tokens": receipt["provisional_tokens"],
        "candidate_pages": len(receipt.get("candidate_page_ids") or ()),
        "window_pages": len(receipt.get("window_page_ids") or ()),
        "mean_archived_hits_per_layer": float(np.mean(hits)) if hits else 0.0,
        "mean_selected_pages_per_layer": float(np.mean([len(s) for s in selected])) if selected else 0.0,
        "mean_context_tokens_per_layer": float(np.mean(context)) if context else 0.0,
        "archived_pages_retrieved_any_layer": len(
            set().union(*map(set, selected)) & set(receipt.get("candidate_page_ids") or ())
        )
        if selected
        else 0,
    }


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }
