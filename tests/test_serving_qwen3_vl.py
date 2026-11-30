"""End-to-end: Qwen3-VL-4B on stock vLLM-Omni ``AsyncOmni`` with the LoRe worker.

* untagged requests are bit-identical to a stock engine, alone and batched with LoRe requests;
* StreamingBench ``sample_203`` (5 questions, 0.5 FPS, decoded PTS) under ``lore``,
  ``exact_archive`` and ``window_only`` memories;
* fork isolation, aborts, and no request state left behind after finish and ``close_session``.
"""

from __future__ import annotations

import asyncio
import gc
import json
import time
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from benchmarks import report
from streamingbench import QWEN3_VL, SAMPLE_203, SAMPLE_203_QUESTIONS, decode_frames, parse_choice

from lore_omni.serving.engine import Answer, LoReOmniEngine, lore_engine_args
from lore_omni.serving.protocol import SessionSpec

pytestmark = pytest.mark.skipif(
    not (QWEN3_VL.exists() and SAMPLE_203.exists()),
    reason="Qwen3-VL-4B-Instruct or sample_203 is not available",
)

GPU_SHARE = 0.45
LAST_CUTOFF = max(q.cutoff for q in SAMPLE_203_QUESTIONS)
TEXT_PROMPT = (
    "<|im_start|>user\nWrite a short poem about plastic building bricks.<|im_end|>\n<|im_start|>assistant\n"
)
POLICIES = [("lore", 12), ("exact_archive", 12), ("window_only", 12), ("lore", 8)]
UNIT_SLOTS = 96
"""Page slot size: a 2-frame 216x384 unit is 84 patch tokens + 2 markers + a 6-8 token timestamp.

Archives store pages in fixed slots, so slots sized to the unit (not the 128 default) keep both
the exact and the LoRe archive free of padding."""


@pytest.fixture(scope="module")
def loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
def frames():
    return decode_frames(SAMPLE_203, until=LAST_CUTOFF)


def greedy(max_tokens: int):
    from vllm import SamplingParams

    return SamplingParams(max_tokens=max_tokens, temperature=0.0, logprobs=0)


def wait_for_free_gpu(fraction: float, timeout: float = 120.0) -> None:
    """Engine processes release the GPU asynchronously after shutdown."""
    deadline = time.monotonic() + timeout
    while True:
        free, total = torch.cuda.mem_get_info()
        if free / total > fraction + 0.05 or time.monotonic() > deadline:
            return
        gc.collect()
        time.sleep(1.0)


@dataclass(frozen=True)
class Completion:
    token_ids: list[int]
    logprobs: list[float]
    """Log-probability of each sampled token."""

    def max_logprob_gap(self, other: Completion) -> tuple[int, float]:
        """Length of the common token prefix and the largest log-probability gap along it."""
        common = 0
        while common < min(len(self.token_ids), len(other.token_ids)) and (
            self.token_ids[common] == other.token_ids[common]
        ):
            common += 1
        gaps = [abs(a - b) for a, b in zip(self.logprobs[:common], other.logprobs[:common], strict=True)]
        return common, max(gaps, default=0.0)


async def collect(outputs) -> Completion:
    final = None
    async for output in outputs:
        final = output
    completion = (getattr(final, "request_output", None) or final).outputs[0]
    token_ids = list(completion.token_ids)
    logprobs = [step[token].logprob for step, token in zip(completion.logprobs, token_ids, strict=True)]
    return Completion(token_ids, logprobs)


def untagged_prompts(prompts, frames) -> list[tuple[dict[str, Any], int]]:
    clip = tuple(frames_until(frames, 15.0))
    return [({"prompt": TEXT_PROMPT}, 48), (prompts.full_prompt(SAMPLE_203_QUESTIONS[0].prompt, clip), 16)]


def frames_until(frames, cutoff):
    from lore_omni.serving.video import VideoFrame

    return [VideoFrame(rgb, pts) for rgb, pts in frames if pts < cutoff]


@pytest.fixture(scope="module")
def stock_outputs(loop, frames):
    """Greedy completions of the untagged prompts on a *stock* engine (default worker), same engine arguments."""
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    from lore_omni.serving.pipelines import register_pipelines
    from lore_omni.serving.video import ModelFamily, QwenVLPrompts

    register_pipelines()
    args = lore_engine_args(gpu_memory_utilization=GPU_SHARE)
    del args["worker_cls"]

    async def run():
        omni = AsyncOmni(model=str(QWEN3_VL), **args)
        try:
            prompts = QwenVLPrompts(await omni.get_tokenizer(), ModelFamily.QWEN3_VL)
            outputs = []
            for i, (prompt, max_tokens) in enumerate(untagged_prompts(prompts, frames)):
                params = greedy(max_tokens)
                outputs.append(
                    await collect(
                        omni.generate(prompt, request_id=f"stock-{i}", sampling_params_list=[params])
                    )
                )
            return outputs
        finally:
            omni.shutdown()

    outputs = loop.run_until_complete(run())
    wait_for_free_gpu(GPU_SHARE)
    return outputs


@pytest.fixture(scope="module")
def engine(loop, stock_outputs):
    engine = loop.run_until_complete(LoReOmniEngine.create(str(QWEN3_VL), gpu_memory_utilization=GPU_SHARE))
    yield engine
    engine.shutdown()


async def settled(engine: LoReOmniEngine, timeout: float = 10.0) -> dict[str, Any]:
    """Runtime stats once vLLM has flushed finished requests to the worker."""
    deadline = time.monotonic() + timeout
    while True:
        stats = await engine.runtime_stats()
        if (stats["active_requests"] == 0 and stats["answer_kv_bytes"] == 0) or time.monotonic() > deadline:
            return stats
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------------- non-interference


def test_lore_engine_reports_its_seam(loop, engine):
    stats = loop.run_until_complete(engine.runtime_stats())
    assert stats["enabled"] and stats["num_layers"] == 36 and stats["sessions"] == []


def test_untagged_requests_match_the_stock_engine(loop, engine, frames, stock_outputs):
    async def run():
        outputs = []
        for prompt, max_tokens in untagged_prompts(engine.prompts, frames):
            outputs.append(await collect(engine.generate(prompt, greedy(max_tokens))))
        return outputs

    forwards = loop.run_until_complete(engine.runtime_stats())["forwards"]
    assert loop.run_until_complete(run()) == stock_outputs
    assert loop.run_until_complete(engine.runtime_stats())["forwards"] == forwards, (
        "stock traffic entered LoRe"
    )


def test_mixed_batches_serve_untagged_requests_like_stock(loop, engine, frames, stock_outputs):
    """Untagged requests co-batched with a live LoRe session.

    That the seam never writes a stock row is checked bit for bit in
    ``test_serving_runtime``. End to end, stock vLLM itself is not batch
    invariant (GEMM tiling depends on the batch's token count, and its
    ``VLLM_BATCH_INVARIANT`` mode replaces torch matmul for every dtype, which
    LoRe's FP64 codec cannot run under), so the co-batched outputs must agree
    with the stock engine up to batch-composition noise.
    """

    async def run():
        session = await engine.open_session(SessionSpec(window_pages=4))
        before = (await engine.runtime_stats())["mixed_forwards"]

        async def stream():
            for rgb, pts in frames[:12]:
                await session.push_frame(rgb, pts)
            return await session.ask(SAMPLE_203_QUESTIONS[0].prompt)

        untagged = [
            collect(engine.generate(p, greedy(n))) for p, n in untagged_prompts(engine.prompts, frames)
        ]
        *completions, answer = await asyncio.gather(*untagged, stream())
        mixed = (await engine.runtime_stats())["mixed_forwards"] - before
        await session.close()
        return completions, answer, mixed

    (poem, choice), answer, mixed = loop.run_until_complete(run())
    assert mixed > 0, "the LoRe and stock requests were never batched together"
    assert parse_choice(answer.text) is not None
    assert choice.token_ids == stock_outputs[1].token_ids
    common, gap = poem.max_logprob_gap(stock_outputs[0])
    report(
        "qwen3-vl mixed batches",
        f"{mixed} forwards; poem agrees for {common}/48 tokens, max |dlogp| {gap:.3f}",
    )
    assert common >= 4 and gap < 0.1


# ---------------------------------------------------------------------------------- StreamingBench sample_203


@dataclass
class StreamRun:
    answers: list[Answer]
    repeat: Answer
    stats: dict[str, Any]
    stats_after_repeat: dict[str, Any]
    runtime_after_finish: dict[str, Any]
    closed: dict[str, Any]
    runtime_after_close: dict[str, Any]
    ingest_seconds: float


async def stream_sample_203(engine: LoReOmniEngine, frames, policy: str, window: int) -> StreamRun:
    spec = SessionSpec(
        policy=policy, window_pages=window, max_page_tokens=UNIT_SLOTS, extras={"video": "sample_203"}
    )
    session = await engine.open_session(spec)
    answers, cursor, ingest = [], 0, 0.0
    for question in SAMPLE_203_QUESTIONS:
        started = time.perf_counter()
        while cursor < len(frames) and frames[cursor][1] < question.cutoff:
            await session.push_frame(*frames[cursor])
            cursor += 1
        ingest += time.perf_counter() - started
        answers.append(await session.ask(question.prompt))
    stats = await session.stats()
    repeat = await session.ask(SAMPLE_203_QUESTIONS[-1].prompt)
    stats_after_repeat = await session.stats()
    runtime_after_finish = await settled(engine)
    closed = await session.close()
    runtime_after_close = await engine.runtime_stats()
    return StreamRun(
        answers, repeat, stats, stats_after_repeat, runtime_after_finish, closed, runtime_after_close, ingest
    )


@pytest.fixture(scope="module")
def runs(loop, engine, frames) -> dict[tuple[str, int], StreamRun]:
    results = {}
    for policy, window in POLICIES:
        results[policy, window] = loop.run_until_complete(stream_sample_203(engine, frames, policy, window))
        run = results[policy, window]
        letters = "".join(parse_choice(a.text) or "?" for a in run.answers)
        ledger = run.stats["ledger"]
        report(
            f"sample_203 {policy:<13} W={window:<2}",
            f"answers {letters} (truth {''.join(q.answer for q in SAMPLE_203_QUESTIONS)}) | "
            f"archive {ledger['archive_bytes'] / 2**20:7.2f} MiB, ratio {ledger['compression_ratio'] or 0:5.2f} | "
            f"ingest {run.ingest_seconds:5.2f}s / {run.stats['writes']['ingest']['count']} units",
        )
    return results


@pytest.mark.parametrize(("policy", "window"), POLICIES, ids=[f"{p}-W{w}" for p, w in POLICIES])
def test_sample_203_answers_are_valid_choices(runs, policy, window):
    run = runs[policy, window]
    choices = [parse_choice(a.text) for a in run.answers]
    assert all(choices), f"unparseable answers: {[a.text for a in run.answers]}"
    # The stream: 8, 10, 38, 67 and 71 frames before the cutoffs; odd counts end with a provisional frame.
    provisional = [a.receipt["provisional_tokens"] > 0 for a in run.answers]
    assert provisional == [False, False, False, True, True]
    assert [a.provisional_pts for a in run.answers][3:] == [132.0, 140.0]
    assert run.stats["writes"]["ingest"]["count"] == 35 and run.stats["frames"]["pending"]


@pytest.mark.parametrize(("policy", "window"), POLICIES, ids=[f"{p}-W{w}" for p, w in POLICIES])
def test_sample_203_receipts_and_latency_breakdown(runs, policy, window):
    run = runs[policy, window]
    for answer in run.answers:
        receipt = answer.receipt
        assert receipt is not None and len(receipt["selected_page_ids"]) == 36
        for key in ("retrieval_ms", "reconstruction_ms", "attention_ms", "prefill_ms"):
            assert receipt[key] >= 0.0
        assert answer.first_token_s is not None and answer.latency_s >= answer.first_token_s
        assert set(receipt["window_page_ids"]) <= set(range(35))
    last = run.answers[-1].receipt
    archived = 35 - window
    if policy == "window_only":
        assert last["candidate_page_ids"] == [] and not any(last["archived_hits"])
    else:
        assert len(last["candidate_page_ids"]) == archived
        assert all(0 < hits <= archived for hits in last["archived_hits"]), last["archived_hits"]
        assert last["retrieval_ms"] > 0.0


def test_lore_archive_is_more_than_five_times_smaller_than_exact(runs):
    lore = runs["lore", 12].stats["ledger"]
    exact = runs["exact_archive", 12].stats["ledger"]
    assert runs["window_only", 12].stats["ledger"]["archive_bytes"] == 0
    assert lore["archived_pages"] == exact["archived_pages"] == 23
    parts = ("bases", "coordinates", "residuals", "retrieval_metadata", "page_metadata")
    report(
        "sample_203 archive (W=12, 23 units)",
        f"exact {exact['archive_bytes'] / 2**20:.1f} MiB / lore {lore['archive_bytes'] / 2**20:.1f} MiB = "
        f"{exact['archive_bytes'] / lore['archive_bytes']:.2f}x; lore vs raw bf16 KV {lore['compression_ratio']:.2f}x; "
        + ", ".join(f"{p} {lore[p + '_bytes'] / 2**20:.1f}" for p in parts),
    )
    assert exact["archive_bytes"] / lore["archive_bytes"] > 5.0
    assert lore["compression_ratio"] > 5.0, "versus the unpadded raw KV of the archived units"


def test_lore_segments_the_stream(runs):
    stats = runs["lore", 12].stats
    assert stats["segmentation"]["events"] > 0
    assert any(s["state"] == "archived" for s in stats["segments"]), stats["segments"]
    report("sample_203 lore segmentation", json.dumps(stats["segmentation"]))


@pytest.mark.parametrize(("policy", "window"), POLICIES, ids=[f"{p}-W{w}" for p, w in POLICIES])
def test_queries_are_forks(runs, policy, window):
    run = runs[policy, window]
    assert run.repeat.token_ids == run.answers[-1].token_ids
    for key in ("position_end", "num_pages", "window_page_ids", "archived_page_ids"):
        assert run.stats_after_repeat[key] == run.stats[key], key
    assert run.stats_after_repeat["memory"] == run.stats["memory"]


@pytest.mark.parametrize(("policy", "window"), POLICIES, ids=[f"{p}-W{w}" for p, w in POLICIES])
def test_no_request_state_outlives_its_request_or_session(runs, policy, window):
    run = runs[policy, window]
    assert run.runtime_after_finish["active_requests"] == 0
    assert run.runtime_after_finish["answer_kv_bytes"] == 0
    assert run.closed["released_requests"] == 0
    assert run.runtime_after_close["sessions"] == []


def test_aborted_question_frees_its_answer_cache(loop, engine, frames):
    async def run():
        session = await engine.open_session(SessionSpec(window_pages=4))
        for rgb, pts in frames[:9]:
            await session.push_frame(rgb, pts)
        stream = session.ask(
            "Describe everything that happens in this video in great detail.", max_tokens=512
        )
        async for _ in stream:
            break
        during = await engine.runtime_stats()
        await stream.aclose()
        after = await settled(engine)
        stats = await session.stats()
        await session.close()
        return during, after, stats

    during, after, stats = loop.run_until_complete(run())
    assert during["active_queries"] == 1 and during["answer_kv_bytes"] > 0
    assert after["active_requests"] == 0 and after["answer_kv_bytes"] == 0
    assert stats["position_end"] > 0 and stats["num_pages"] == 4
