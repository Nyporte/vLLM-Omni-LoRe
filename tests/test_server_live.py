"""Live end to end: the ``lore-omni serve`` console script with Qwen3-VL-4B on the GPU.

One real server process on an ephemeral port serves, in order:

* ``GET /health`` and a stock ``POST /v1/chat/completions``;
* a ``LoReWebSocketClient`` session streaming StreamingBench ``sample_203`` at 0.5 FPS
  under a tight window (archiving and segmentation happen), with a chat completion
  served mid-stream, streamed questions with retrieval receipts, live
  ``/v1/lore/sessions/{id}/stats`` and a clean close (0 sessions, 0 answer bytes);
* an abandoned session (disconnect mid-answer) that the server releases;
* ``lore-omni demo`` against the same server;
* graceful shutdown on SIGINT.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
from benchmarks import report
from streamingbench import QWEN3_VL, SAMPLE_203, SAMPLE_203_QUESTIONS, decode_frames, parse_choice

from lore_omni.client import LoReWebSocketClient

pytestmark = pytest.mark.skipif(
    not (QWEN3_VL.exists() and SAMPLE_203.exists()),
    reason="Qwen3-VL-4B-Instruct or sample_203 is not available",
)

GPU_SHARE = 0.45
WINDOW = 4
UNIT_SLOTS = 96
STARTUP_TIMEOUT = 900.0
QUESTIONS = SAMPLE_203_QUESTIONS[:3]  # cutoffs 15 s, 19 s, 76 s


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def lore_omni_command() -> list[str]:
    script = Path(sys.executable).with_name("lore-omni")
    return [str(script)] if script.exists() else [shutil.which("lore-omni") or "lore-omni"]


def wait_for_free_gpu(fraction: float, timeout: float = 120.0) -> None:
    """Engines of earlier test modules release the GPU asynchronously."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        free, total = torch.cuda.mem_get_info()
        if free / total > fraction + 0.05:
            return
        time.sleep(1.0)


class LiveServer:
    def __init__(self, tmp: Path) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = tmp / "lore-omni-serve.log"
        self.log = self.log_path.open("w")
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        command = [
            *lore_omni_command(),
            "serve",
            str(QWEN3_VL),
            "--port",
            str(self.port),
            "--served-model-name",
            "qwen3-vl-4b",
            "--gpu-memory-utilization",
            str(GPU_SHARE),
            "--max-model-len",
            "8192",
            "--window-pages",
            "12",
            "--max-page-tokens",
            "128",
        ]
        self.process = subprocess.Popen(
            command, stdout=self.log, stderr=subprocess.STDOUT, env=os.environ.copy()
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"lore-omni serve exited with {self.process.returncode}:\n{self.tail()}")
            try:
                if httpx.get(f"{self.url}/health", timeout=5.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2.0)
        raise TimeoutError(f"lore-omni serve did not become healthy:\n{self.tail()}")

    def stop(self) -> int | None:
        if self.process is None or self.process.poll() is not None:
            return None if self.process is None else self.process.returncode
        self.process.send_signal(signal.SIGINT)
        try:
            return self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            return None
        finally:
            self.log.close()

    def tail(self, lines: int = 60) -> str:
        if not self.log.closed:
            self.log.flush()
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])

    def get(self, path: str) -> Any:
        response = httpx.get(self.url + path, timeout=60.0)
        response.raise_for_status()
        return response.json()

    def settled(self, timeout: float = 30.0) -> dict[str, Any]:
        """``/v1/lore/sessions`` once vLLM has flushed finished and aborted requests to the worker."""
        deadline = time.monotonic() + timeout
        while True:
            listing = self.get("/v1/lore/sessions")
            runtime = listing["runtime"]
            idle = runtime["active_requests"] == 0 and runtime["answer_kv_bytes"] == 0
            if (idle and not listing["sessions"] and not runtime["sessions"]) or time.monotonic() > deadline:
                return listing
            time.sleep(0.1)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    wait_for_free_gpu(GPU_SHARE)
    live = LiveServer(tmp_path_factory.mktemp("live"))
    try:
        live.start()
        yield live
    finally:
        code = live.stop()
        print(f"\n--- lore-omni serve log (exit {code}) ---\n{live.tail(25)}")
    assert code == 0, f"lore-omni serve did not shut down cleanly (exit {code})"
    assert "lore-omni engine shut down" in live.log_path.read_text()


@pytest.fixture(scope="module")
def frames():
    return decode_frames(SAMPLE_203, until=max(q.cutoff for q in QUESTIONS))


def chat(server: LiveServer, content: str, max_tokens: int = 24) -> dict[str, Any]:
    response = httpx.post(
        f"{server.url}/v1/chat/completions",
        json={
            "model": "qwen3-vl-4b",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        timeout=120.0,
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_health_and_stock_chat_completion(server):
    health = server.get("/health")
    assert health["status"] == "ok" and health["model"] == "qwen3-vl-4b"
    assert health["lore"]["enabled"] and health["lore"]["active_sessions"] == 0
    result = chat(server, "What is the capital of France? Answer in one word.")
    text = result["choices"][0]["message"]["content"]
    assert "paris" in text.lower(), text
    assert result["usage"]["prompt_tokens"] > 0 and result["usage"]["completion_tokens"] > 0
    assert server.get("/v1/lore/sessions")["runtime"]["forwards"] == 0, "stock traffic entered LoRe"


def test_websocket_session_streams_sample_203(server, frames):
    async def run() -> dict[str, Any]:
        client = await LoReWebSocketClient.connect(
            server.url, policy="lore", window_pages=WINDOW, max_page_tokens=UNIT_SLOTS, resize_max_edge=384
        )
        acks, answers, ingest_s, mid_chat = [], [], 0.0, None
        cursor = 0
        async with client:
            assert client.spec["window_pages"] == WINDOW and client.spec["max_page_tokens"] == UNIT_SLOTS
            for question in QUESTIONS:
                started = time.perf_counter()
                while cursor < len(frames) and frames[cursor][1] < question.cutoff:
                    rgb, pts = frames[cursor]
                    acks.append(await client.send_frame(rgb, pts_ms=pts * 1e3))
                    cursor += 1
                    if cursor == 20:  # stock serving alongside the live session
                        mid_chat = await asyncio.to_thread(
                            chat, server, "Name a primary color in one word.", 8
                        )
                ingest_s += time.perf_counter() - started
                stream = client.query(question.prompt, max_tokens=16)
                deltas = [delta async for delta in stream]
                done = await stream
                assert "".join(deltas) == done["text"]
                answers.append(done)
            live = await asyncio.to_thread(server.get, f"/v1/lore/sessions/{client.session_id}/stats")
            listing = await asyncio.to_thread(server.get, "/v1/lore/sessions")
            final = await client.close()
        return {
            "session_id": client.session_id,
            "acks": acks,
            "answers": answers,
            "live": live,
            "listing": listing,
            "final": final,
            "ingest_s": ingest_s,
            "mid_chat": mid_chat,
        }

    result = asyncio.run(run())
    acks, answers, live = result["acks"], result["answers"], result["live"]

    # Frame acknowledgements: telemetry of every frame, a unit committed on every second one.
    assert len(acks) == 38
    assert [a["committed_unit"] for a in acks] == [False, True] * 19
    assert [a["num_pages"] for a in acks[1::2]] == list(range(1, 20))
    assert all(a["frame_size"] == [224, 384] for a in acks)  # 216x384 rounded to Qwen3-VL's 32-px grid
    last = acks[-1]
    assert last["window_pages"] == WINDOW and last["archived_pages"] == 19 - WINDOW
    assert last["segments"] >= 1 and last["compression_ratio"] > 4.0 and last["cpu_bytes"] > 0
    assert last["gpu_bytes"] > 0
    first_archive = next(a for a in acks if a["archived_pages"])
    assert first_archive["compression_ratio"] is not None

    # Streamed answers with retrieval receipts over the archive.
    letters = [parse_choice(a["text"]) for a in answers]
    assert all(letters), [a["text"] for a in answers]
    for answer in answers:
        receipt = answer["receipt"]
        assert answer["status"] == "completed" and len(receipt["selected_page_ids"]) == 36
        assert answer["latency_s"] >= answer["first_token_s"] > 0
    q3 = answers[-1]["receipt"]
    assert len(q3["candidate_page_ids"]) == 19 - WINDOW
    assert all(0 < hits <= 19 - WINDOW for hits in q3["archived_hits"]) and q3["retrieval_ms"] > 0

    # Live telemetry over HTTP while the session was open.
    assert live["num_pages"] == 19 and live["ledger"]["archived_pages"] == 19 - WINDOW
    assert live["segmentation"]["events"] > 0 and live["writes"]["ingest"]["count"] == 19
    assert live["server"]["queries"] == 3 and live["server"]["frames_received"] == 38
    (listed,) = result["listing"]["sessions"]
    assert listed["session_id"] == result["session_id"] and result["listing"]["runtime"]["sessions"] == [
        result["session_id"]
    ]
    assert result["mid_chat"]["choices"][0]["message"]["content"].strip()

    # session.done statistics, then nothing left on the worker.
    final = result["final"]
    assert final["closed"]["session_id"] == result["session_id"] and final["num_pages"] == 19
    settled = server.settled()
    runtime = settled["runtime"]
    assert settled["sessions"] == [] and runtime["sessions"] == []
    assert runtime["answer_kv_bytes"] == 0 and runtime["active_requests"] == 0
    ledger = live["ledger"]
    report(
        "live server sample_203 lore W=4",
        f"answers {''.join(letters)} (truth {''.join(q.answer for q in QUESTIONS)}) | 38 frames in "
        f"{result['ingest_s']:.1f}s | archive {ledger['archive_bytes'] / 2**20:.1f} MiB, ratio "
        f"{ledger['compression_ratio']:.2f}x, {len(live['segments'])} segments | "
        f"first token {answers[-1]['first_token_s']:.2f}s",
    )


def test_abandoned_session_is_released(server, frames):
    async def run() -> str:
        client = await LoReWebSocketClient.connect(
            server.url, window_pages=WINDOW, max_page_tokens=UNIT_SLOTS
        )
        for rgb, pts in frames[:9]:
            await client.send_frame(rgb, pts_ms=pts * 1e3)
        stream = client.query(
            "Describe everything that happens in this video in great detail.", max_tokens=512
        )
        async for _ in stream:
            break
        health = await asyncio.to_thread(server.get, "/health")
        assert health["lore"]["active_queries"] == 1 and health["lore"]["answer_kv_bytes"] > 0
        await client.abort()  # vanish mid-answer, without video.done
        return client.session_id

    asyncio.run(run())
    settled = server.settled()
    assert settled["sessions"] == [] and settled["runtime"]["sessions"] == []
    assert settled["runtime"]["answer_kv_bytes"] == 0 and settled["runtime"]["active_requests"] == 0


def test_delete_force_closes_a_live_session(server, frames):
    async def run() -> tuple[str, dict[str, Any]]:
        client = await LoReWebSocketClient.connect(
            server.url, window_pages=WINDOW, max_page_tokens=UNIT_SLOTS
        )
        for rgb, pts in frames[:4]:
            await client.send_frame(rgb, pts_ms=pts * 1e3)
        response = await asyncio.to_thread(
            httpx.delete, f"{server.url}/v1/lore/sessions/{client.session_id}", timeout=60.0
        )
        assert response.status_code == 200, response.text
        await client.abort()
        return client.session_id, response.json()

    session_id, closed = asyncio.run(run())
    assert closed["closed"] and closed["session_id"] == session_id
    assert server.settled()["runtime"]["sessions"] == []


def test_demo_cli_against_the_live_server(server, tmp_path):
    summary_path = tmp_path / "demo.json"
    command = [
        *lore_omni_command(),
        "demo",
        str(SAMPLE_203),
        "--url",
        server.url,
        "--fps",
        "0.5",
        "--duration",
        "40",
        "--window-pages",
        str(WINDOW),
        "--max-page-tokens",
        str(UNIT_SLOTS),
        "--resize-max-edge",
        "384",
        "--max-tokens",
        "16",
        "-q",
        f"{QUESTIONS[0].prompt}@{QUESTIONS[0].cutoff}",
        "-q",
        "What is the hand building? Answer in one short sentence.",
        "--json",
        str(summary_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    out = completed.stdout
    assert "Q1 @ 15.0s" in out and "Q2 @" in out and "--- summary" in out and "ratio" in out
    summary = json.loads(summary_path.read_text())
    assert summary["frames"] == 20 and summary["units"] == 10
    assert summary["ledger"]["archived_pages"] == 10 - WINDOW and summary["ledger"]["compression_ratio"] > 4.0
    assert [a["status"] for a in summary["answers"]] == ["completed", "completed"]
    assert (
        parse_choice(summary["answers"][0]["answer"]) is not None and summary["answers"][1]["answer"].strip()
    )
    settled = server.settled()
    assert settled["runtime"]["sessions"] == [] and settled["runtime"]["answer_kv_bytes"] == 0
    report("live lore-omni demo (40 s, W=4)", out.strip().splitlines()[-3])
