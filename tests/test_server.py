"""``lore-omni serve`` with a fake Stage-0 engine: WebSocket protocol, HTTP routes, client SDK and CLI.

The real :class:`LoReOmniEngine` / :class:`LoReVideoSession` run over
:class:`fake_omni.FakeOmni`, so session close ordering and query aborts are the
production code paths; the fake records any tagged request that would reach a
closed session on a real worker.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import time
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from fake_omni import ANSWER, fake_engine
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from lore_omni import cli
from lore_omni.client import LoReStreamError, LoReWebSocketClient, stream_url
from lore_omni.demo import DemoQuestion, parse_question
from lore_omni.serving.app import ServerSettings, create_app
from lore_omni.serving.frames import UNIT_TEXT_TOKENS, FrameFitter, fit_frame_size
from lore_omni.serving.stream import StreamSettings

WS = "/v1/video/chat/stream"


def png(height: int = 360, width: int = 640, value: int = 90) -> str:
    rgb = np.full((height, width, 3), value, dtype=np.uint8)
    rgb[: height // 2, :, 0] = 255 - value
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def frame(i: int, **kwargs: Any) -> dict[str, Any]:
    return {
        "type": "video.frame",
        "data": png(value=10 * i),
        "frame_id": f"f{i}",
        "pts_ms": 2000.0 * i,
        **kwargs,
    }


class Server:
    """The app and its fake engine, served in-process by Starlette's TestClient."""

    def __init__(self, **settings: Any) -> None:
        self.engine = None
        token_delay = settings.pop("token_delay", 0.005)

        async def factory():
            self.engine = fake_engine(token_delay=token_delay)
            return self.engine

        stream = StreamSettings(**settings)
        self.app = create_app(factory, ServerSettings(stream=stream))

    @property
    def omni(self):
        return self.engine.omni

    def wait_released(self, http: TestClient, timeout: float = 10.0) -> dict[str, Any]:
        """``/v1/lore/sessions`` once every stream has been cleaned up."""
        deadline = time.monotonic() + timeout
        while True:
            listing = http.get("/v1/lore/sessions").json()
            if (
                not listing["sessions"] and not listing["runtime"]["sessions"]
            ) or time.monotonic() > deadline:
                return listing
            time.sleep(0.02)


@pytest.fixture
def server():
    return Server()


@contextmanager
def connected(http: TestClient, **config: Any):
    with http.websocket_connect(WS) as ws:
        ws.send_json({"type": "session.config", **config})
        ready = ws.receive_json()
        assert ready["type"] == "session.ready", ready
        yield ws, ready


def receive_until(ws, kind: str) -> list[dict[str, Any]]:
    messages = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] == kind:
            return messages


# ---------------------------------------------------------------------------------- frame fitting


def test_frames_are_fitted_to_the_page_budget():
    budget = 128 - UNIT_TEXT_TOKENS
    for height, width in [(1080, 1920), (1920, 1080), (720, 720), (480, 640), (2160, 3840)]:
        h, w = fit_frame_size(height, width, alignment=32, max_tokens=budget)
        assert h % 32 == 0 and w % 32 == 0 and (h // 32) * (w // 32) <= budget
        assert abs(w / h - width / height) < 0.25 * width / height
    assert fit_frame_size(216, 384, alignment=32, max_tokens=112) == (224, 384)  # rounding only
    assert fit_frame_size(1080, 1920, alignment=28, max_tokens=10_000, max_edge=448) == (252, 448)
    assert fit_frame_size(10, 10, alignment=28, max_tokens=4) == (28, 28)
    fitter = FrameFitter.for_page(alignment=28, max_page_tokens=96, max_edge=None)
    raw = base64.b64decode(png(1080, 1920))
    rgb = fitter(raw)
    assert rgb.dtype == np.uint8 and (rgb.shape[0] // 28) * (rgb.shape[1] // 28) <= 96 - UNIT_TEXT_TOKENS
    with pytest.raises(ValueError, match="must exceed"):
        FrameFitter.for_page(alignment=28, max_page_tokens=UNIT_TEXT_TOKENS, max_edge=None)
    with pytest.raises(Exception):  # noqa: B017 - PIL's own error type
        fitter(b"not an image")


# ---------------------------------------------------------------------------------- WebSocket protocol


def test_full_websocket_session_lifecycle(server):
    with TestClient(server.app) as http:
        with connected(http, policy="exact_archive", window_pages=2, max_page_tokens=96, num_frames=8) as (
            ws,
            ready,
        ):
            session_id = ready["session_id"]
            assert ready["spec"]["policy"] == "exact_archive" and ready["spec"]["window_pages"] == 2
            assert ready["ignored_fields"] == ["num_frames"] and ready["frame"]["alignment"] == 28
            acks = []
            for i in range(7):
                ws.send_json(frame(i))
                acks.append(ws.receive_json())
            assert [a["type"] for a in acks] == ["video.frame.ack"] * 7
            assert [a["frame_id"] for a in acks] == [f"f{i}" for i in range(7)]
            assert [a["committed_unit"] for a in acks] == [False, True] * 3 + [False]
            assert [a["num_pages"] for a in acks] == [0, 1, 1, 2, 2, 3, 3]
            assert acks[-1]["archived_pages"] == 1 and acks[-1]["compression_ratio"] == 5.5
            assert acks[0]["compression_ratio"] is None and acks[-1]["gpu_bytes"] > 0
            height, width = acks[0]["frame_size"]
            assert (
                height % 28 == 0
                and width % 28 == 0
                and (height // 28) * (width // 28) <= 96 - UNIT_TEXT_TOKENS
            )

            listing = http.get("/v1/lore/sessions").json()
            (live,) = listing["sessions"]
            assert (
                live["session_id"] == session_id
                and live["units_committed"] == 3
                and live["frames_received"] == 7
            )
            assert listing["runtime"]["sessions"] == [session_id]

            ws.send_json(
                {"type": "video.query", "text": "What is the hand doing?", "max_tokens": 32, "query_id": "q1"}
            )
            messages = receive_until(ws, "response.text.done")
            start, *deltas, done = messages
            assert start == {"type": "response.start", "op_id": start["op_id"], "query_id": "q1"}
            assert all(m["type"] == "response.text.delta" and m["op_id"] == start["op_id"] for m in deltas)
            assert "".join(m["delta"] for m in deltas) == done["text"] == ANSWER
            assert done["status"] == "completed" and done["num_tokens"] == len(ANSWER.split())
            assert (
                done["receipt"]["candidate_page_ids"] == [0]
                and done["latency_s"] >= done["first_token_s"] > 0
            )
            assert done["provisional_pts_ms"] == 12000.0  # the 7th frame is pending: shown provisionally

            stats = http.get(f"/v1/lore/sessions/{session_id}/stats").json()
            assert stats["num_pages"] == 3 and stats["ledger"]["archived_pages"] == 1
            assert stats["server"]["queries"] == 1 and stats["writes"]["ingest"]["count"] == 3

            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}
            ws.send_json({"type": "video.done"})
            done = ws.receive_json()
            assert done["type"] == "session.done"
            assert done["stats"]["num_pages"] == 3 and done["stats"]["closed"]["session_id"] == session_id
            assert done["stats"]["server"]["frames_received"] == 7
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
        listing = server.wait_released(http)
        assert listing["sessions"] == [] and listing["runtime"]["sessions"] == []
        assert listing["runtime"]["answer_kv_bytes"] == 0 and listing["runtime"]["active_requests"] == 0
    assert server.omni.violations == [] and server.omni.shut_down
    assert ("lore_close_session", (session_id,)) in server.omni.rpcs


@pytest.mark.parametrize(
    ("first", "error"),
    [
        ("not json", "Invalid JSON"),
        ({"type": "video.frame", "data": ""}, "Expected session.config"),
        ({"type": "session.config", "windowpages": 3}, "windowpages"),
        ({"type": "session.config", "policy": "magic"}, "policy"),
        ({"type": "session.config", "max_page_tokens": 8}, "max_page_tokens"),
        ({"type": "session.config", "modalities": ["text", "audio"]}, "modalities"),
    ],
)
def test_invalid_session_config_is_rejected(server, first, error):
    with TestClient(server.app) as http, http.websocket_connect(WS) as ws:
        if isinstance(first, str):
            ws.send_text(first)
        else:
            ws.send_json(first)
        message = ws.receive_json()
        assert message["type"] == "error" and error in message["message"], message
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert server.omni.sessions == {} and server.omni.requests == []


def test_invalid_frames_and_messages_are_reported_without_ending_the_session(server):
    with TestClient(server.app) as http, connected(http) as (ws, _):
        ws.send_json(frame(1))
        assert ws.receive_json()["type"] == "video.frame.ack"
        bad = [
            ({**frame(2), "data": "%%%"}, "base64"),
            ({**frame(2), "data": base64.b64encode(b"definitely not a jpeg").decode()}, "cannot decode"),
            ({**frame(2), "pts_ms": 2000.0}, "strictly increasing"),  # same PTS as f1
            ({**frame(2), "pts_ms": "soon"}, "pts_ms"),
            ({**frame(2), "pts_ms": 1e8}, "below"),
            ({**frame(2), "data": png(200, 200)}, "shape changed"),
        ]
        for message, error in bad:
            ws.send_json(message)
            reply = ws.receive_json()
            assert reply["type"] == "error" and error in reply["message"] and reply["frame_id"] == "f2", reply
        ws.send_text("{oops")
        assert "Invalid JSON" in ws.receive_json()["message"]
        ws.send_json(["not", "an", "object"])
        assert "JSON objects" in ws.receive_json()["message"]
        ws.send_json({"type": "audio.chunk", "data": ""})
        assert "Unknown type" in ws.receive_json()["message"]
        ws.send_json({"type": "session.config"})
        assert "already" in ws.receive_json()["message"]
        ws.send_json({"type": "video.query", "text": "", "query_id": "q0"})
        reply = ws.receive_json()
        assert reply["type"] == "error" and reply["query_id"] == "q0" and "text" in reply["message"]
        ws.send_json({"type": "video.query", "text": "hi", "audio_data": "x"})
        assert "audio_data" in ws.receive_json()["message"]

        ws.send_json(frame(3))  # the session is intact: f3 pairs with f1
        ack = ws.receive_json()
        assert ack["type"] == "video.frame.ack" and ack["committed_unit"] and ack["num_pages"] == 1
        ws.send_json({"type": "video.done"})
        assert ws.receive_json()["stats"]["server"]["frames_rejected"] == 6
    assert server.omni.violations == []


def test_disconnect_mid_query_aborts_it_and_closes_the_session():
    server = Server(token_delay=0.05)
    with TestClient(server.app) as http:
        with connected(http) as (ws, ready):
            for i in range(4):
                ws.send_json(frame(i))
                ws.receive_json()
            ws.send_json({"type": "video.query", "text": "Describe everything.", "max_tokens": 64})
            assert ws.receive_json()["type"] == "response.start"
            assert ws.receive_json()["type"] == "response.text.delta"
            assert http.get("/health").json()["lore"]["active_queries"] == 1
        # The client vanished without video.done.
        listing = server.wait_released(http)
        assert listing["sessions"] == [] and listing["runtime"]["sessions"] == []
        assert listing["runtime"]["active_queries"] == 0 and listing["runtime"]["answer_kv_bytes"] == 0
    omni = server.omni
    (query_id,) = [rid for rid, tag, _ in omni.requests if tag is not None and tag.op == "query"]
    assert query_id in omni.aborted and query_id not in omni.finished
    assert ("lore_close_session", (ready["session_id"],)) in omni.rpcs
    assert omni.violations == []


def test_a_new_query_interrupts_the_active_one():
    server = Server(token_delay=0.05)
    with TestClient(server.app) as http, connected(http) as (ws, _):
        for i in range(2):
            ws.send_json(frame(i))
            ws.receive_json()
        ws.send_json({"type": "video.query", "text": "First?", "query_id": "a"})
        assert ws.receive_json()["type"] == "response.start"
        ws.send_json({"type": "video.query", "text": "Second?", "query_id": "b", "max_tokens": 3})
        messages = receive_until(ws, "response.text.done")
        interrupted = messages[-1]
        assert interrupted["query_id"] == "a" and interrupted["status"] == "interrupted"
        messages = receive_until(ws, "response.text.done")
        assert messages[0] == {"type": "response.start", "op_id": messages[0]["op_id"], "query_id": "b"}
        assert messages[-1]["status"] == "completed" and messages[-1]["text"] == " ".join(ANSWER.split()[:3])
        ws.send_json({"type": "video.done"})
        assert ws.receive_json()["stats"]["server"]["queries"] == 2
    tags = [(rid, tag) for rid, tag, _ in server.omni.requests if tag is not None and tag.op == "query"]
    assert tags[0][0] in server.omni.aborted and tags[1][0] in server.omni.finished


def test_delete_force_closes_a_session_and_its_websocket(server):
    with TestClient(server.app) as http, connected(http) as (ws, ready):
        session_id = ready["session_id"]
        for i in range(3):
            ws.send_json(frame(i))
            ws.receive_json()
        assert http.delete("/v1/lore/sessions/nope").status_code == 404
        response = http.delete(f"/v1/lore/sessions/{session_id}")
        assert response.status_code == 200, response.text
        assert response.json() == {"session_id": session_id, "closed": True, "released_requests": 0}
        message = ws.receive_json()
        assert message["type"] == "error" and "closed by the server" in message["message"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
        assert http.get(f"/v1/lore/sessions/{session_id}/stats").status_code == 404
        assert http.delete(f"/v1/lore/sessions/{session_id}").status_code == 404
        assert server.wait_released(http)["runtime"]["sessions"] == []
    assert server.omni.violations == []


def test_delete_during_an_in_flight_write_aborts_it_before_closing(server):
    with TestClient(server.app) as http, connected(http) as (ws, ready):
        server.omni.ingest_gate = gate = asyncio.Event()
        ws.send_json(frame(0))
        ws.receive_json()
        ws.send_json(frame(1))  # completes a unit: the ingest write blocks on the gate
        deadline = time.monotonic() + 5
        while not any(tag is not None and tag.op == "ingest" for tag in server.omni.active.values()):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        http.portal.call(lambda: asyncio.get_running_loop().call_later(0.2, gate.set))
        response = http.delete(f"/v1/lore/sessions/{ready['session_id']}")
        assert response.status_code == 200
    # The write was aborted before the worker session was dropped: no orphan request reached it.
    (ingest,) = [rid for rid, tag, _ in server.omni.requests if tag is not None and tag.op == "ingest"]
    assert ingest in server.omni.aborted
    assert server.omni.violations == [] and server.omni.sessions == {}


def test_capacity_limit():
    server = Server(max_sessions=1)
    with TestClient(server.app) as http, connected(http) as (ws, _):
        with http.websocket_connect(WS) as second:
            second.send_json({"type": "session.config"})
            message = second.receive_json()
            assert message["type"] == "error" and "capacity" in message["message"]
        ws.send_json({"type": "video.done"})
        assert ws.receive_json()["type"] == "session.done"


def test_idle_timeout_releases_the_session():
    server = Server(idle_timeout=0.2)
    with TestClient(server.app) as http, connected(http) as (ws, _):
        message = ws.receive_json()
        assert message == {"type": "error", "message": "Idle timeout"}
        assert server.wait_released(http)["runtime"]["sessions"] == []


# ---------------------------------------------------------------------------------- HTTP


def test_health_models_and_session_routes(server):
    with TestClient(server.app) as http:
        health = http.get("/health").json()
        assert health["status"] == "ok" and health["model"] == "fake/Qwen2.5-VL"
        assert health["lore"]["enabled"] and health["lore"]["active_sessions"] == 0 and health["streams"] == 0
        assert http.get("/v1/models").json()["data"][0]["id"] == "fake/Qwen2.5-VL"
        assert http.get("/v1/lore/sessions/unknown/stats").status_code == 404
        with connected(http) as (ws, ready):
            health = http.get("/health").json()
            assert health["lore"]["active_sessions"] == 1 and health["streams"] == 1
            ws.send_json({"type": "video.done"})
            ws.receive_json()


def test_chat_completions_use_the_stock_path(server):
    with TestClient(server.app) as http:
        body = {
            "model": "fake/Qwen2.5-VL",
            "messages": [{"role": "user", "content": "Hello there"}],
            "max_tokens": 4,
        }
        response = http.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["object"] == "chat.completion" and result["choices"][0]["finish_reason"] == "length"
        assert result["choices"][0]["message"]["content"].startswith("stock reply")
        assert result["usage"]["completion_tokens"] == 4 and result["usage"]["total_tokens"] == 9
        request_id, tag, prompt = server.omni.requests[-1]
        assert tag is None and request_id.startswith("chatcmpl-")
        assert prompt["prompt"] == "<|im_start|>user\nHello there<|im_end|>\n<|im_start|>assistant\n"

        image = "data:image/png;base64," + png(64, 64)
        multimodal = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": "What?"},
                    ],
                }
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with http.stream("POST", "/v1/chat/completions", json=multimodal) as stream:
            events = [line[len("data: ") :] for line in stream.iter_lines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert text.startswith("stock reply") and chunks[-1]["usage"]["completion_tokens"] > 0
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        prompt = server.omni.requests[-1][2]
        assert "<|image_pad|>" in prompt["prompt"] and prompt["multi_modal_data"]["image"].size == (64, 64)

        assert http.post("/v1/chat/completions", json={**body, "model": "other"}).status_code == 404
        assert http.post("/v1/chat/completions", json={"messages": []}).status_code == 400
        assert http.post("/v1/chat/completions", content=b"{").status_code == 400
        remote = {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}
            ]
        }
        assert "data: URL" in http.post("/v1/chat/completions", json=remote).json()["error"]["message"]
    assert all(tag is None for _, tag, _ in server.omni.requests)


# ---------------------------------------------------------------------------------- client SDK and CLI over a real socket


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def uvicorn_server(server: Server):
    import uvicorn

    port = free_port()
    config = uvicorn.Config(
        server.app, host="127.0.0.1", port=port, log_level="warning", ws="websockets-sansio", lifespan="on"
    )
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not instance.started:
        assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        instance.should_exit = True
        thread.join(30)


def test_websocket_client_sdk_over_a_real_socket():
    server = Server()

    async def run(url: str) -> dict[str, Any]:
        async with await LoReWebSocketClient.connect(
            url, policy="lore", window_pages=2, max_page_tokens=96
        ) as client:
            assert client.spec["window_pages"] == 2
            acks = []
            for i in range(5):
                rgb = np.full((240, 320, 3), 20 * i, dtype=np.uint8)
                acks.append(await client.send_frame(rgb, pts_ms=1000.0 * i))
            assert [a["committed_unit"] for a in acks] == [False, True, False, True, False]
            with pytest.raises(LoReStreamError, match="strictly increasing") as rejected:
                await client.send_frame(np.zeros((240, 320, 3), np.uint8), pts_ms=10.0)
            assert rejected.value.context["frame_id"] == "f5"
            await client.ping()
            answer = client.query("What happens?", max_tokens=5)
            deltas = [delta async for delta in answer]
            done = await answer
            assert "".join(deltas) == done["text"] == answer.text == " ".join(ANSWER.split()[:5])
            assert answer.op_id == done["op_id"] and done["receipt"] is not None
            with pytest.raises(LoReStreamError, match="text"):
                await client.ask("")
            return await client.close()

    with uvicorn_server(server) as url:
        stats = asyncio.run(run(url))
        assert stats["num_pages"] == 2 and stats["server"]["frames_rejected"] == 1

        async def abandon(url: str) -> str:
            client = await LoReWebSocketClient.connect(url)
            await client.send_frame(np.zeros((64, 64, 3), np.uint8), pts_ms=0.0)
            client.query("Long?", max_tokens=64)
            await asyncio.sleep(0.02)
            await client.abort()
            return client.session_id

        asyncio.run(abandon(url))
        deadline = time.monotonic() + 10
        while server.omni.sessions and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.omni.sessions == {}
    assert server.omni.violations == [] and server.omni.shut_down


def test_server_shutdown_closes_open_sessions():
    server = Server()

    async def open_session(url: str) -> LoReWebSocketClient:
        client = await LoReWebSocketClient.connect(url)
        await client.send_frame(np.zeros((64, 64, 3), np.uint8), pts_ms=0.0)
        return client

    with uvicorn_server(server) as url:
        loop = asyncio.new_event_loop()
        client = loop.run_until_complete(open_session(url))
        assert len(server.omni.sessions) == 1
    # uvicorn has exited: the session was closed before the engine shut down.
    assert server.omni.sessions == {} and server.omni.shut_down and server.omni.violations == []
    loop.run_until_complete(client.abort())
    loop.close()


def write_video(path, seconds: float = 6.0, fps: int = 10) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(int(seconds * fps)):
        image = np.zeros((240, 320, 3), np.uint8)
        image[:, :, i % 3] = (i * 7) % 255
        cv2.putText(image, str(i), (100, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        writer.write(image)
    writer.release()


def test_demo_cli_streams_a_video(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    write_video(video)
    summary_path = tmp_path / "summary.json"
    server = Server()
    with uvicorn_server(server) as url:
        code = cli.main(
            [
                "demo",
                str(video),
                "--url",
                url,
                "--fps",
                "2",
                "--window-pages",
                "2",
                "--max-page-tokens",
                "96",
                "-q",
                "What is first?@2",
                "-q",
                "And at the end?",
                "--max-tokens",
                "6",
                "--json",
                str(summary_path),
            ]
        )
        out = capsys.readouterr().out
        assert code == 0, out
        unreachable = cli.main(["demo", str(video), "--url", f"http://127.0.0.1:{free_port()}"])
        assert unreachable == 1
    summary = json.loads(summary_path.read_text())
    assert summary["frames"] == 12 and summary["units"] == 6
    assert [a["at_s"] for a in summary["answers"]] == [2.0, summary["stream_seconds"]]
    assert all(a["status"] == "completed" and a["answer"] for a in summary["answers"])
    assert "Q1 @ 2.0s: What is first?" in out and "--- summary" in out and "ratio" in out
    assert server.omni.violations == [] and server.omni.sessions == {}


# ---------------------------------------------------------------------------------- CLI parsing


def test_serve_arguments():
    args = cli.build_parser().parse_args(
        [
            "serve",
            "/models/qwen",
            "--port",
            "9001",
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.5",
            "--default-policy",
            "exact_archive",
            "--window-pages",
            "6",
            "--resize-max-edge",
            "448",
            "--engine-arg",
            "max_num_batched_tokens=32768",
            "--engine-arg",
            "trust_remote_code=true",
        ]
    )
    assert (args.model, args.host, args.port) == ("/models/qwen", "127.0.0.1", 9001)
    assert cli.engine_args(args) == {
        "max_model_len": 16384,
        "gpu_memory_utilization": 0.5,
        "max_num_batched_tokens": 32768,
        "trust_remote_code": True,
    }
    defaults = cli.session_defaults(args)
    assert defaults["policy"] == "exact_archive" and defaults["window_pages"] == 6
    assert (
        defaults["resize_max_edge"] == 448 and defaults["max_tokens"] == 64 and "token_budget" not in defaults
    )
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["serve", "m", "--engine-arg", "novalue"])


def test_serve_builds_the_app_and_runs_uvicorn(monkeypatch):
    import uvicorn

    captured = {}

    class FakeServer:
        started = True

        def __init__(self, config):
            captured["config"] = config

        def run(self):
            captured["ran"] = True

    monkeypatch.setattr(uvicorn, "Server", FakeServer)
    assert (
        cli.main(
            ["serve", "/models/qwen", "--host", "0.0.0.0", "--window-pages", "4", "--log-level", "warning"]
        )
        == 0
    )
    config = captured["config"]
    assert captured["ran"] and (config.host, config.port, config.ws) == ("0.0.0.0", 8000, "websockets-sansio")
    paths = {route.path for route in config.app.routes}
    assert {
        WS,
        "/health",
        "/v1/chat/completions",
        "/v1/lore/sessions",
        "/v1/lore/sessions/{session_id}/stats",
    } <= paths


def test_demo_arguments_and_questions():
    args = cli.build_parser().parse_args(["demo", "v.mp4", "-q", "Why?@12.5", "--policy", "window_only"])
    assert args.fps == 0.5 and args.url == "http://127.0.0.1:8000"
    assert cli.session_defaults(args) == {"policy": "window_only"}
    assert parse_question("What color is it?@12.5") == DemoQuestion("What color is it?", 12.5)
    assert parse_question("What happens at the end? @ 30s") == DemoQuestion("What happens at the end?", 30.0)
    assert parse_question("Email me@home") == DemoQuestion("Email me@home")
    with pytest.raises(ValueError):
        parse_question("   ")
    assert stream_url("http://h:1") == "ws://h:1" + WS and stream_url("ws://h:1" + WS) == "ws://h:1" + WS
    assert cli.main([]) == 0
