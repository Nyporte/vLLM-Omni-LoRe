"""Smoke test: the same LoRe worker serves Qwen2.5-VL-7B (no timestamp text, 28-px patches)."""

from __future__ import annotations

import asyncio

import pytest
from benchmarks import report
from streamingbench import QWEN2_5_VL, SAMPLE_203, SAMPLE_203_QUESTIONS, decode_frames, parse_choice

from lore_omni.serving.engine import LoReOmniEngine
from lore_omni.serving.protocol import SessionSpec

pytestmark = pytest.mark.skipif(
    not (QWEN2_5_VL.exists() and SAMPLE_203.exists()),
    reason="Qwen2.5-VL-7B-Instruct or sample_203 is not available",
)

QUESTIONS = SAMPLE_203_QUESTIONS[:3]


def test_qwen2_5_vl_streams_sample_203_with_lore():
    frames = decode_frames(SAMPLE_203, until=QUESTIONS[-1].cutoff)

    async def run():
        engine = await LoReOmniEngine.create(str(QWEN2_5_VL), gpu_memory_utilization=0.75)
        try:
            session = await engine.open_session(SessionSpec(window_pages=8))
            answers, cursor = [], 0
            for question in QUESTIONS:
                while cursor < len(frames) and frames[cursor][1] < question.cutoff:
                    await session.push_frame(*frames[cursor])
                    cursor += 1
                answers.append(await session.ask(question.prompt))
            stats = await session.stats()
            repeat = await session.ask(QUESTIONS[-1].prompt)
            after = await session.stats()
            await session.close()
            runtime = await engine.runtime_stats()
            return answers, repeat, stats, after, runtime
        finally:
            engine.shutdown()

    loop = asyncio.new_event_loop()
    try:
        answers, repeat, stats, after, runtime = loop.run_until_complete(run())
    finally:
        loop.close()

    letters = [parse_choice(a.text) for a in answers]
    report(
        "qwen2.5-vl sample_203 Q1-Q3 (lore W=8)", f"answers {''.join(c or '?' for c in letters)} (truth ADC)"
    )
    assert all(letters), [a.text for a in answers]
    assert stats["num_pages"] == 19 and stats["writes"]["ingest"]["count"] == 19
    last = answers[-1].receipt
    assert len(last["selected_page_ids"]) == 28 and len(last["candidate_page_ids"]) == 19 - 8
    assert all(hits > 0 for hits in last["archived_hits"])
    assert repeat.token_ids == answers[-1].token_ids
    assert (after["position_end"], after["num_pages"]) == (stats["position_end"], stats["num_pages"])
    assert runtime["sessions"] == [] and runtime["active_requests"] == 0
