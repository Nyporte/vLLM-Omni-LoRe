# vLLM-Omni-LoRe

Native integration of **LoRe: Low-Rank KV Cache Compression and Retrieval in Shot-Shared Subspaces for Streaming Video Question-Answering** into **vLLM-Omni**.

## Status

* **Stage 1** — `lore_omni`: a framework-agnostic, GPU-accelerated streaming KV memory engine implementing all three LoRe pillars, with a GPU test suite.
* **Stage 2** — `lore_omni.serving`: LoRe video sessions served by stock `vllm==0.34.0` / `vllm-omni==0.34.0`
  through their public extension points (no fork, no monkey-patching), verified end to end with
  Qwen3-VL-4B (and Qwen2.5-VL-7B).
* **Stage 3** — `lore-omni serve` / `lore-omni demo` / `lore_omni.client`: a turnkey streaming video server
  speaking vLLM-Omni's `/v1/video/chat/stream` WebSocket protocol, OpenAI chat completions on the same
  engine, live LoRe telemetry over HTTP, and a WebSocket client SDK.

## Quick start

```bash
pip install -e ".[serve]"
lore-omni serve Qwen/Qwen3-VL-4B-Instruct --port 8000            # healthy once GET /health returns 200
lore-omni demo clip.mp4 --url http://127.0.0.1:8000 \
    -q "What is the hand holding?@15" -q "Summarize the video."   # QUESTION@SECONDS, or at the end
```

## The streaming KV memory

```python
from lore_omni import KVGeometry, MemoryConfig, PageKV, StreamingKVMemory

geometry = KVGeometry(num_layers=36, num_kv_heads=8, head_dim=128, max_page_tokens=94)  # Qwen3-VL-4B
memory = StreamingKVMemory(geometry, MemoryConfig(policy="lore", window_pages=16, archive_device="cpu"))

for keys, values, positions in stream:            # pre-RoPE (L, H_kv, P, d); positions (3, P) or (P,)
    memory.append(PageKV(keys, values, positions))

session = memory.retrieval()                      # one per question
for layer, queries in enumerate(question_queries):  # pre-RoPE (H_q, n, d)
    selected = session.retrieve(layer, queries).page_ids
    context = memory.attention_context(layer, selected)  # sink + retrieved + window, with position ids

print(memory.ledger().as_dict())                  # exact physical bytes per category / device
```

Policies behind one interface (for apples-to-apples ablations):

| policy          | GPU window | archive                                             | retrieval                      |
|-----------------|------------|-----------------------------------------------------|--------------------------------|
| `lore`          | exact      | shot-shared low-rank (`B_S`, `Z_t`, sparse `O_t`)   | calibrated patch-level (Eq. 8) |
| `exact_archive` | exact      | uncompressed offload                                | ReKV mean key                  |
| `window_only`   | exact      | none (evicted history dropped)                      | —                              |

## Package layout (`src/lore_omni/`)

| module            | responsibility                                                                         |
|-------------------|----------------------------------------------------------------------------------------|
| `config.py`       | `KVGeometry` and frozen configs (codec, segmentation, retrieval, memory)               |
| `pages.py`        | value types: `PageKV` (input), `KVBlock` (attention-ready output), `PageBatch`         |
| `linalg.py`       | FP64 QR / SVD with cuSOLVER `gesvda` and a CPU LAPACK fallback (never CUDA `gesvd`)    |
| `segmentation.py` | `SegmentSpectrum` (`R_S` sufficient statistic) and Ky Fan `s_ex` / `Δ_t` scoring       |
| `codec.py`        | basis fit, projection + key outlier residual, reconstruction, retrieval statistics     |
| `retrieval.py`    | vectorized calibrated / mean-key scoring, deep-layer EMA, budgeted top-k selection     |
| `window.py`       | sink and the fixed-slot GPU window pool (pages are borrowed slot views)                |
| `storage.py`      | append-only, block-allocated, layer-major archive arena                                |
| `archive.py`      | `LoReArchive`, `ExactArchive`, `NullArchive` and the deferred-encoding lifecycle       |
| `ledger.py`       | storage-deduplicated physical byte accounting                                          |
| `memory.py`       | `StreamingKVMemory`: orchestrates sink, window and archive                             |

Lifecycle under `lore`: a page joins the open segment while it sits in the window (zero archive
bytes, no second raw copy). A segment is sealed at a subspace jump or right before the window would
evict one of its pages; a sealed segment's FP64 `R_S` waits on the archive device, its shared bases
are fitted from `R_S` on its first eviction, after which `R_S` is released and each evicted page is
projected straight from its window slot into the archive.

## Serving with vLLM-Omni (`lore_omni.serving`)

```python
from lore_omni.serving.engine import LoReOmniEngine
from lore_omni.serving.protocol import SessionSpec

engine = await LoReOmniEngine.create("Qwen/Qwen3-VL-4B-Instruct", gpu_memory_utilization=0.45)
session = await engine.open_session(SessionSpec(policy="lore", window_pages=12))
for rgb, pts in decoded_frames:                 # uint8 (H, W, 3), decoded presentation time in seconds
    await session.push_frame(rgb, pts)          # every second frame commits one 2-frame unit
answer = session.ask("What is the hand reaching for?")
async for delta in answer:                      # streaming text
    print(delta, end="")
result = await answer                           # .text, .token_ids, .receipt (per-layer page ids, timings)
print(await session.stats(), await session.ledger())
await session.close()
```

`engine.generate(prompt, sampling_params)` serves ordinary requests exactly as a stock engine does.

### Extension seams

| seam (public vLLM / vLLM-Omni extension point) | LoRe component |
|---|---|
| `vllm.general_plugins` entry point | `lore_omni.plugin.register` adds the Qwen3-VL / Qwen2.5-VL single-stage `LLM_AR` pipelines to `OMNI_PIPELINES` (nothing is patched) |
| engine argument `worker_cls` | `serving.worker.LoReARWorker(GPUARWorker)`: sets `model_runner_cls`, exposes `lore_*` RPC methods |
| `GPUARWorker.model_runner_cls` | `serving.runner.LoReARModelRunner(OmniARModelRunner)` overrides `load_model`, `add_requests`, `finish_requests`, `_call_model` |
| decoder `self_attn.rotary_emb` / `self_attn.attn` | `serving.attention.LoReRotary` / `LoReAttention` wrappers (composition, as vLLM's LoRA layers) |
| `SamplingParams.extra_args["lore"]` | per-request tag `{session_id, op, op_id}` (`serving.protocol`) |
| `AsyncOmni.collective_rpc(..., stage_ids=[0])` | `lore_create_session`, `lore_close_session`, `lore_session_stats`, `lore_receipt`, `lore_runtime_stats` |

Each streaming operation is an ordinary vLLM request: vLLM tokenizes it, runs the vision encoder
(ViT + deepstack), computes request-local M-RoPE positions and schedules it. In the eager forward
the rotary wrapper records the pre-RoPE `q`/`k` of tagged rows (adding the session's global
`position_end`), stock paged attention runs for every row, and the attention wrapper overwrites the
tagged rows with LoRe attention (vLLM's own `rotary_emb.forward_native` re-embeds stored keys):

| op | prompt | attends | effect |
|---|---|---|---|
| `prefix` | chat prefix, `max_tokens=1` | causal self | `memory.set_sink` |
| `ingest` | one 2-frame unit (Qwen3-VL: `<t seconds>` text folded in), `max_tokens=1` | `[sink, window, unit]` | `memory.append`, `position_end` advances |
| `query` | optional provisional odd frame + question | `[sink, retrieved_l, window, (provisional), question]`, per-layer retrieval from layer `l`'s pre-RoPE queries | fork: bounded `answer_kv` for decoding, freed in `finish_requests`; receipt recorded; memory and clock untouched |

Untagged requests, dummy / profiling runs and forwards without LoRe rows pass straight through
(one attribute check per layer). LoRe needs `enforce_eager=True`, unchunked prefill and no prefix
caching (`serving.engine.lore_engine_args`); otherwise the runtime disables itself and the model is
left untouched.

| module | responsibility |
|---|---|
| `serving/protocol.py` | request tag, `LoReOp`, serializable `SessionSpec` |
| `serving/pipelines.py` | vLLM-Omni pipeline topologies for Qwen3-VL / Qwen2.5-VL |
| `serving/worker.py`, `serving/runner.py` | worker + model runner hooks |
| `serving/attention.py` | the two decoder-layer wrappers and their installation |
| `serving/runtime.py` | sessions, global M-RoPE clock, tagged requests, per-forward row map |
| `serving/ops.py` | `SinkWrite`, `PageWrite`, `QueryFork` (attention, staging, answer cache, receipts) |
| `serving/video.py`, `serving/engine.py` | frame pairing, PTS clock, chat-template cuts; async client API |
| `serving/frames.py` | wire-frame decoding and page-budget fitting |
| `serving/stream.py` | `WS /v1/video/chat/stream` handler, session registry |
| `serving/app.py` | FastAPI app: lifespan, HTTP routes, OpenAI chat completions |
| `client.py`, `demo.py`, `cli.py` | WebSocket client SDK, `lore-omni demo`, the `lore-omni` CLI |

### Verified results (RTX 4080 32 GB, `vllm==0.34.0`, `vllm-omni==0.34.0`, Qwen3-VL-4B-Instruct)

StreamingBench real-time `sample_203`, 5 questions, frames decoded at 0.5 FPS with their actual
PTS (longest edge 384), greedy, 16 tokens, page slots of 96 tokens:

| memory | answers (truth `ADCAA`) | archive (23 archived units) | ingest, 35 units |
|---|---|---|---|
| `lore` K8/V16, window 12 | `CACBA` | 52.3 MiB (5.74x vs raw bf16 KV, 6.09x vs `exact_archive`) | 10.6 s |
| `lore` K8/V16, window 8 | `CACBA` | 62.2 MiB (5.68x vs raw) | 10.3 s |
| `exact_archive`, window 12 | `CACBA` | 318.6 MiB | 2.1 s |
| `window_only`, window 12 | `CACBA` | 0 | 1.8 s |

`CACBA` is the answer row the paper reports for Qwen3-VL-4B (native and LoRe). The `lore` run segments
the stream into 4 shots (35 segmentation events) and every question's receipt names the archived
units retrieved at each of the 36 layers. Qwen2.5-VL-7B streams the same video through the same
worker (Q1–Q3, window 8, archived retrievals at every layer; answers `CCC`, truth `ADC` — a smoke
test of the integration, not an accuracy comparison: the paper's Qwen2.5 run used a 4096-token
native window and a different resize).

Untagged requests on the LoRe engine are bit-identical (tokens and logprobs) to a stock engine.
When co-batched with LoRe requests they agree with it up to vLLM's batch-composition noise; stock
vLLM is not batch invariant, and its `VLLM_BATCH_INVARIANT` mode overrides FP64 matmul, so LoRe
disables itself under that mode. The seam itself never writes a stock row (`test_serving_runtime`).

Archives store units in fixed slots of `SessionSpec.max_page_tokens`: size it to the model's unit
(96 for Qwen3-VL at 216x384; the 128 default pads ~92-token units, giving 4.49x vs raw bytes instead of 5.74x).

## Streaming video server (`lore-omni serve`)

One process owns one `LoReOmniEngine` (stock `AsyncOmni` + the LoRe worker) and serves:

| route | |
|---|---|
| `WS /v1/video/chat/stream` | vLLM-Omni's streaming video protocol, frames committed to a LoRe session |
| `POST /v1/chat/completions` | OpenAI chat completions (text, base64 `data:` images, SSE streaming) on the stock, untagged path, co-scheduled with the sessions |
| `GET /health`, `GET /v1/models` | liveness, model, LoRe runtime status (enabled, sessions, active requests / queries, answer-cache bytes) |
| `GET /v1/lore/sessions` | live sessions (frames, units, queries, memory summary) and the worker runtime summary |
| `GET /v1/lore/sessions/{id}/stats` | worker `MemoryLedger`, segmentation trace counts, segments, write latency, server counters |
| `DELETE /v1/lore/sessions/{id}` | force-close a session; its WebSocket gets an `error` and is closed |

The app is plain FastAPI over the engine's public client API, not a fork of vLLM-Omni's
`api_server` (whose state setup is private and pipeline-specific). `serve` flags set engine arguments
(`--max-model-len`, `--gpu-memory-utilization`, `--engine-arg KEY=VALUE`) and per-session defaults
(`--default-policy`, `--window-pages`, `--max-page-tokens`, ranks, thresholds, `--top-k`, `--resize-max-edge`).

### WebSocket protocol

```text
client -> {"type": "session.config", "policy": "lore", "window_pages": 12, "max_page_tokens": 96, "resize_max_edge": 384}
server <- {"type": "session.ready", "session_id": "...", "spec": {...}, "frame": {"alignment": 32, ...}, "ignored_fields": []}
client -> {"type": "video.frame", "data": "<base64 JPEG/PNG>", "frame_id": "f7", "pts_ms": 14000}
server <- {"type": "video.frame.ack", "frame_id": "f7", "committed_unit": true, "num_pages": 4, "segments": 1,
           "compression_ratio": 5.2, "gpu_bytes": ..., "cpu_bytes": ..., "frame_size": [224, 384], "ingest_ms": 210}
client -> {"type": "video.query", "text": "...", "max_tokens": 64, "query_id": "q1"}
server <- {"type": "response.start", "op_id": "query-9", "query_id": "q1"}
server <- {"type": "response.text.delta", "op_id": "query-9", "query_id": "q1", "delta": "..."}
server <- {"type": "response.text.done", "status": "completed", "text": "...", "receipt": {...}, "latency_s": ..., "first_token_s": ...}
client -> {"type": "video.done"}
server <- {"type": "session.done", "stats": {...}}
```

* `session.config` takes every `SessionSpec` field plus `resize_max_edge` and a default `max_tokens`;
  vLLM-Omni's frame-buffer fields (`num_frames`, `max_frames`, EVS, ...) are accepted, ignored and listed in
  `ignored_fields`; anything else is rejected.
* Frames are decoded off the event loop and fitted to the session's page: the largest aspect-preserving
  size on the model's vision grid (32 px for Qwen3-VL, 28 px for Qwen2.5-VL) whose unit fits
  `max_page_tokens` (12 tokens are reserved for the vision markers and the Qwen3-VL timestamp), so any
  camera resolution works and the worker never sees an oversized unit. `pts_ms` defaults to the
  server's arrival clock.
* Every frame is acknowledged; the memory figures come from a constant-size worker RPC issued only
  when a unit is committed. Bad frames, bad queries and unknown messages get an `error` (with
  `frame_id` / `query_id`) and the session goes on.
* Questions are forks (memory is untouched) and stream while frames keep arriving; a new
  `video.query` interrupts the active one (`status: "interrupted"`), as in vLLM-Omni.
* However a session ends (`video.done`, disconnect, idle timeout, `DELETE`, shutdown, error), the
  active question is aborted, an in-flight write is aborted or completed, and only then is the session
  closed on the worker — a tagged request can never reach a closed session.

### Python client

```python
from lore_omni.client import LoReWebSocketClient

async with await LoReWebSocketClient.connect("ws://127.0.0.1:8000", policy="lore", window_pages=12) as client:
    for rgb, pts in frames:                                 # uint8 RGB arrays, PIL images or JPEG/PNG bytes
        ack = await client.send_frame(rgb, pts_ms=pts * 1e3)
    answer = client.query("What is the hand reaching for?", max_tokens=32)
    async for delta in answer:
        print(delta, end="", flush=True)
    print((await answer)["receipt"]["retrieval_ms"])
    stats = await client.close()                            # session.done statistics
```

The client needs only `websockets` and Pillow (`pip install -e ".[client]"`).

### Verified live (RTX 4080, Qwen3-VL-4B-Instruct, `tests/test_server_live.py`)

`lore-omni serve` on an ephemeral port: `/health`, a stock chat completion (no LoRe forward),
`sample_203` streamed at 0.5 FPS over the WebSocket with `window_pages=4` (38 frames -> 19 units of
224x384, 15 archived in 5 segments, 37.6 MiB archive at 5.21x vs raw bf16 KV, 7.9 s to ingest) with a
chat completion served mid-stream, three streamed answers with 36-layer receipts (`CDC`, truth `ADC`,
first token 0.11 s), live `/stats`, a clean close to 0 sessions and 0 answer-cache bytes, a session
abandoned mid-answer and one force-closed by `DELETE` (both released), `lore-omni demo` end to end, and
a graceful Ctrl-C shutdown (exit 0).

## Tests

```bash
pytest -v   # requires a CUDA GPU; model-backed tests also need Qwen3-VL-4B / sample_203 (see tests/streamingbench.py)
```

`tests/test_server.py` drives the server, client SDK and CLI over a fake Stage-0 engine (seconds);
`tests/test_server_live.py` spawns the real `lore-omni serve`.

GPU micro-benchmarks (ingestion, scoring, reconstruction latency, compression) are printed in the
pytest terminal summary.
