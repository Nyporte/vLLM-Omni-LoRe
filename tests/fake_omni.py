"""A fake ``AsyncOmni`` under the real :class:`LoReOmniEngine` / :class:`LoReVideoSession`.

It speaks the Stage-0 contract the client relies on: tagged ``generate`` calls
(prefix / ingest writes, streaming queries), untagged stock requests and the
``lore_*`` ``collective_rpc`` methods. It records what a real worker would
reject — a tagged request for an unknown session would fail inside vLLM's
scheduler step and kill the engine — so tests can assert it never happens.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from lore_omni.serving.engine import LoReOmniEngine
from lore_omni.serving.protocol import LoReOp, LoReRequest
from lore_omni.serving.video import VIDEO_PLACEHOLDER, ModelFamily, QwenVLPrompts

ANSWER = "The hand places a green brick on the blue tower ."


class FakeTokenizer:
    """A Qwen-style chat template (no system prompt)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = ""
        for message in messages:
            content = message["content"]
            if not isinstance(content, str):
                parts = []
                for part in content:
                    if part["type"] == "video":
                        parts.append(VIDEO_PLACEHOLDER)
                    elif part["type"] == "image":
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    else:
                        parts.append(part["text"])
                content = "".join(parts)
            text += f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def _output(text: str, token_ids: list[int], finish: str | None, prompt_tokens: int = 5) -> Any:
    completion = SimpleNamespace(text=text, token_ids=token_ids, finish_reason=finish)
    return SimpleNamespace(
        outputs=[completion], prompt_token_ids=list(range(prompt_tokens)), finished=bool(finish)
    )


class FakeOmni:
    def __init__(self, *, token_delay: float = 0.005, answer: str = ANSWER) -> None:
        self.token_delay = token_delay
        self.answer = answer
        self.sessions: dict[str, dict[str, Any]] = {}
        self.active: dict[str, LoReRequest | None] = {}
        self.requests: list[tuple[str, LoReRequest | None, dict[str, Any]]] = []
        self.aborted: list[str] = []
        self.finished: list[str] = []
        self.rpcs: list[tuple[str, tuple[Any, ...]]] = []
        self.violations: list[str] = []
        self.ingest_gate: asyncio.Event | None = None
        """When set to an unset event, ingest writes wait for it (to hold a write in flight)."""
        self.shut_down = False

    # ------------------------------------------------------------------ data plane
    async def generate(self, prompt, request_id, sampling_params_list):
        params = sampling_params_list[0]
        tag = LoReRequest.from_extra_args(params.extra_args)
        self.requests.append((request_id, tag, prompt))
        if tag is not None and tag.session_id not in self.sessions:
            self.violations.append(f"{request_id}: session {tag.session_id} is not open on the worker")
        self.active[request_id] = tag
        try:
            if tag is not None and tag.op is not LoReOp.QUERY:
                if tag.op is LoReOp.INGEST:
                    if self.ingest_gate is not None:
                        await self.ingest_gate.wait()
                    if tag.session_id not in self.sessions:
                        self.violations.append(f"{request_id}: session closed while its write was in flight")
                    else:
                        self.sessions[tag.session_id]["pages"] += 1
                yield _output("", [0], "length")
                return
            words = (
                self.answer if tag is not None else f"stock reply to {len(prompt['prompt'])} chars ."
            ).split()
            words = words[: params.max_tokens]
            for count in range(1, len(words) + 1):
                await asyncio.sleep(self.token_delay)
                finish = None if count < len(words) else ("length" if count == params.max_tokens else "stop")
                yield _output(" ".join(words[:count]), list(range(count)), finish)
            if tag is not None and tag.session_id in self.sessions:
                session = self.sessions[tag.session_id]
                archived = max(0, session["pages"] - session["spec"]["window_pages"])
                session["receipts"][tag.op_id] = {
                    "op_id": tag.op_id,
                    "selected_page_ids": [list(range(min(archived, 2)))] * 2,
                    "candidate_page_ids": list(range(archived)),
                    "archived_hits": [min(archived, 2)] * 2,
                    "retrieval_ms": 0.5,
                    "reconstruction_ms": 0.1,
                    "attention_ms": 0.2,
                    "prefill_ms": 1.0,
                }
            self.finished.append(request_id)
        except (asyncio.CancelledError, GeneratorExit):
            self.aborted.append(request_id)
            raise
        finally:
            self.active.pop(request_id, None)

    async def get_tokenizer(self):
        return FakeTokenizer()

    def shutdown(self) -> None:
        self.shut_down = True

    # ------------------------------------------------------------------ control plane
    async def collective_rpc(self, method, timeout=None, args=(), stage_ids=None):
        self.rpcs.append((method, tuple(args)))
        return [getattr(self, method)(*args)]

    def lore_runtime_stats(self) -> dict[str, Any]:
        queries = [t for t in self.active.values() if t is not None and t.op is LoReOp.QUERY]
        return {
            "enabled": True,
            "disabled_reason": None,
            "sessions": sorted(self.sessions),
            "active_requests": sum(t is not None for t in self.active.values()),
            "active_queries": len(queries),
            "answer_kv_bytes": 4096 * len(queries),
            "forwards": 0,
            "mixed_forwards": 0,
            "num_layers": 2,
        }

    def lore_create_session(self, session_id: str, spec: dict[str, Any]) -> dict[str, Any]:
        self.sessions[session_id] = {"spec": spec, "pages": 0, "receipts": {}}
        return self.lore_session_stats(session_id)

    def lore_close_session(self, session_id: str) -> dict[str, Any]:
        self.sessions.pop(session_id)
        released = sum(t is not None and t.session_id == session_id for t in self.active.values())
        return {"session_id": session_id, "released_requests": released}

    def lore_session_summary(self, session_id: str) -> dict[str, Any]:
        session = self.sessions[session_id]
        pages, window = session["pages"], session["spec"]["window_pages"]
        archived = max(0, pages - window)
        return {
            "session_id": session_id,
            "position_end": pages * 10,
            "num_pages": pages,
            "window_pages": min(pages, window),
            "archived_pages": archived,
            "segments": 1 + archived // 3 if pages else 0,
            "compression_ratio": 5.5 if archived else None,
            "archive_bytes": archived * 1000,
            "gpu_bytes": min(pages, window) * 5000,
            "cpu_bytes": archived * 1000,
        }

    def lore_session_stats(self, session_id: str) -> dict[str, Any]:
        summary = self.lore_session_summary(session_id)
        return {
            "session_id": session_id,
            "spec": self.sessions[session_id]["spec"],
            "position_end": summary["position_end"],
            "num_pages": summary["num_pages"],
            "ledger": {
                k: summary[k]
                for k in (
                    "archived_pages",
                    "window_pages",
                    "compression_ratio",
                    "archive_bytes",
                    "gpu_bytes",
                    "cpu_bytes",
                )
            },
            "segmentation": {"events": summary["num_pages"], "cuts": summary["segments"], "reasons": {}},
            "segments": [{"segment_id": i} for i in range(summary["segments"])],
            "writes": {
                "ingest": {"count": summary["num_pages"], "tokens": 0, "total_ms": 2.0, "max_ms": 1.0}
            },
        }

    def lore_receipt(self, session_id: str, op_id: str) -> dict[str, Any] | None:
        return self.sessions[session_id]["receipts"].get(op_id)


def fake_engine(**kwargs: Any) -> LoReOmniEngine:
    omni = FakeOmni(**kwargs)
    prompts = QwenVLPrompts(FakeTokenizer(), ModelFamily.QWEN2_5_VL)
    return LoReOmniEngine(omni, prompts, model="fake/Qwen2.5-VL", vision_alignment=28)
