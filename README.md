# vLLM-Omni-LoRe

**Hour-long streaming video question answering on one GPU, built on stock vLLM-Omni.**

`vllm-omni-lore` integrates **LoRe** (*Low-Rank KV Cache Compression and Retrieval in Shot-Shared
Subspaces for Streaming Video Question-Answering*) natively into **`vllm==0.34.0`** and
**`vllm-omni==0.34.0`**. The KV cache of a live video stream is split into three parts:

* an exact attention **sink**;
* a bounded, exact **GPU window**;
* a compressed **shot-shared low-rank archive** in host RAM, from which each decoder layer
  retrieves the units its own queries need.

It uses only public extension points (a plugin, a worker class, a model-runner subclass and two
composition wrappers), with no fork and no monkey-patching. Requests without a LoRe tag run exactly
as on a stock engine.

## Headline results

Measured on an RTX 4080 (32 GB) with Qwen3-VL-4B-Instruct (BF16), 0.5 FPS, 224×384 frames. Full
methodology and every table are in
**[`benchmarks/results/BENCHMARK_REPORT.md`](benchmarks/results/BENCHMARK_REPORT.md)**.

**After a 60-minute stream (RVS-Ego, 900 units)**

| | stock vLLM-Omni (growing context) | `exact_archive` | **LoRe** |
|---|---|---|---|
| GPU memory for the history | 11.71 GiB of KV, at 0.90 GPU share | 216 MiB | **288 MiB** |
| host RAM | 0 | 12,413 MiB | **1,988 MiB** |
| archive vs raw BF16 KV | (n/a) | 0.96× | **6.02×** |
| TTFT at 60 min | 22.96 s | 0.226 s | **0.488 s** |
| at the LoRe engine's 0.45 GPU share | **rejected after 17.4 min** (context wall) | runs the hour | runs the hour |

* **Bounded GPU, full history.** LoRe keeps all 900 units with flat GPU memory. Its archive is
  **6.26× smaller** than the uncompressed archive (1,955 MiB vs 12,247 MiB).
* **Interactive answers at the hour mark.** TTFT is **47× lower** than stock's re-prefill of the
  whole history (0.49 s vs 22.96 s).
* **Ingest stays inside real time.** LoRe takes p50 483 ms per 2-frame unit (max 628 ms), against
  a 4,000 ms real-time budget at 0.5 FPS.

![Memory scaling over the 1-hour stream](benchmarks/results/memory_scaling_1h.png)

**StreamingBench real-time visual understanding (18 videos, 90 questions)**

| condition | accuracy | Prior (59) | Concurrent (31) | mean archive per video | vs raw |
|---|---|---|---|---|---|
| `stock_recent` (latest 48 s, stock engine) | 76.7% | 74.6% | 80.6% | (none) | (n/a) |
| `window_only` (48 s window) | 73.3% | 72.9% | 74.2% | 0 | (n/a) |
| `exact_archive` | 76.7% | 74.6% | 80.6% | 1,887 MiB | 0.95× |
| **`lore`** | **75.6%** | 72.9% | 80.6% | **326 MiB** | **5.51×** |

`lore` gives the same answer as `exact_archive` on **85 of 90** questions, with a **5.79× smaller**
archive. All four conditions lie within 3 questions of each other. The exact McNemar p-values range
from 0.45 to 1.00, so the accuracy differences are not statistically meaningful at this sample
size, and the run does **not** show that archive retrieval beats a recent-frames window on this
track.

![StreamingBench comparison](benchmarks/results/streamingbench_comparison.png)

**The trade-offs are also measured.**

* LoRe ingests 5–8× slower than `exact_archive`. The cost correlates (r = 0.79) with FP64 cuSOLVER
  fallbacks to CPU.
* Calibrated retrieval grows with archive size: 45.5 ms at 59 candidates, 276.6 ms at 884.

See [*Where LoRe wins, and what it costs*](benchmarks/results/BENCHMARK_REPORT.md#where-lore-wins-and-what-it-costs).

## Quickstart

```bash
git clone <this repository> && cd vllm-omni-lore
pip install -e ".[serve]"           # vllm==0.34.0, vllm-omni==0.34.0, FastAPI, uvicorn, PyAV, ...
# pip install -e ".[client]"        # WebSocket client only (websockets, Pillow, NumPy)
# pip install -e ".[dev]"           # pytest, httpx, ruff, matplotlib
```

### 1. Serve

```bash
lore-omni serve Qwen/Qwen3-VL-4B-Instruct --port 8000 \
    --gpu-memory-utilization 0.6 --window-pages 12 --max-page-tokens 96 --resize-max-edge 384
curl -s localhost:8000/health        # 200 + LoRe runtime status once the engine is up
```

One process owns one engine and serves these routes:

| route | purpose |
|---|---|
| `WS /v1/video/chat/stream` | vLLM-Omni's streaming video protocol, backed by a LoRe session instead of a 50-frame buffer |
| `POST /v1/chat/completions` | OpenAI chat completions (text, base64 images, SSE), on the stock untagged path of the same engine |
| `GET /health`, `GET /v1/models` | liveness, model, LoRe runtime status |
| `GET /v1/lore/sessions`, `GET /v1/lore/sessions/{id}/stats` | live sessions; per-session ledger, segmentation and latency |
| `DELETE /v1/lore/sessions/{id}` | force-close a session |

Useful flags (`lore-omni serve --help` lists all of them):

* **Engine:** `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs`, `--dtype`,
  `--engine-arg KEY=VALUE`.
* **Session defaults:** `--default-policy {lore,exact_archive,window_only}`, `--window-pages`,
  `--max-page-tokens`, `--key-rank`, `--value-rank`, `--excess-threshold`, `--drift-threshold`,
  `--top-k`, `--token-budget`, `--archive-device`, `--resize-max-edge`, `--default-max-tokens`.

Size `--max-page-tokens` to the model's unit. The benchmarks use 96 for Qwen3-VL at 224×384 (about
94 tokens per unit). Larger slots pad every archived unit.

### 2. Stream a video file

```bash
lore-omni demo clip.mp4 --url http://127.0.0.1:8000 \
    -q "What is the hand holding?@15" -q "Summarize the video."   # QUESTION@SECONDS, or at the end
```

The demo prints live progress for each committed unit (window and archived units, segments,
compression ratio, GPU and CPU bytes). It then prints the streamed answers, each with its latency
and retrieval-receipt summary (archived units retrieved per layer, retrieval time), and a final
memory and latency summary (`--json PATH` saves it). `lore-omni info` prints the package and torch
versions and the CUDA device.

### 3. Python WebSocket SDK

```python
from lore_omni.client import LoReWebSocketClient

async with await LoReWebSocketClient.connect("ws://127.0.0.1:8000", policy="lore", window_pages=12) as client:
    for rgb, pts in frames:                       # uint8 RGB arrays, PIL images or JPEG/PNG bytes
        ack = await client.send_frame(rgb, pts_ms=pts * 1e3)   # num_pages, segments, compression_ratio, ...
    answer = client.query("What is the hand reaching for?", max_tokens=32)
    async for delta in answer:
        print(delta, end="", flush=True)
    print((await answer)["receipt"]["retrieval_ms"])
    stats = await client.close()                  # session.done statistics
```

### 4. Embedded engine (no server)

```python
from lore_omni.serving.engine import LoReOmniEngine
from lore_omni.serving.protocol import SessionSpec

engine = await LoReOmniEngine.create("Qwen/Qwen3-VL-4B-Instruct", gpu_memory_utilization=0.45)
session = await engine.open_session(SessionSpec(policy="lore", window_pages=12, max_page_tokens=96))
for rgb, pts in decoded_frames:                   # uint8 (H, W, 3), presentation time in seconds
    await session.push_frame(rgb, pts)            # every second frame commits one 2-frame unit
answer = session.ask("What is the hand reaching for?")
async for delta in answer:                        # streaming text
    print(delta, end="")
result = await answer                             # .text, .token_ids, .receipt (per-layer page ids, timings)
print(await session.stats(), await session.ledger())
await session.close()
```

`engine.generate(prompt, sampling_params)` serves ordinary requests exactly as a stock engine does.

The streaming KV memory also works without vLLM: `StreamingKVMemory`, with `append`, `retrieval`,
`attention_context` and `ledger`, is importable from `lore_omni` and needs only torch.

## How it works

Each streaming operation is an ordinary vLLM request tagged with
`SamplingParams.extra_args["lore"]`:

| op | prompt | what the worker does |
|---|---|---|
| `prefix` | the chat prefix | commits it as the exact sink |
| `ingest` | one 2-frame unit | attends `[sink, window, unit]` and commits the unit as one page; the archive segments the stream and encodes evicted units |
| `query` | the question | for **each layer `l`**, retrieves archived units using layer `l`'s own pre-RoPE queries, reconstructs them, re-embeds their native 3-D M-RoPE coordinates with vLLM's rotary module, attends `[sink, retrieved_l, window, question]` and decodes from a fork-local answer cache. Memory is never modified |

vLLM still schedules, tokenizes, runs the vision encoder, computes M-RoPE positions, samples and
detokenizes.

LoRe enters through six public seams:

| # | vLLM / vLLM-Omni extension point | LoRe component |
|---|---|---|
| 1 | `vllm.general_plugins` entry point | `lore_omni.plugin:register` adds the Qwen3-VL / Qwen2.5-VL `LLM_AR` pipelines |
| 2 | engine argument `worker_cls` | `serving.worker.LoReARWorker(GPUARWorker)` |
| 3 | `GPUARWorker.model_runner_cls` | `serving.runner.LoReARModelRunner(OmniARModelRunner)`: `load_model`, `add_requests`, `finish_requests`, `_call_model` |
| 4 | decoder `self_attn.rotary_emb` / `self_attn.attn` | `serving.attention.LoReRotary` / `LoReAttention` composition wrappers |
| 5 | `SamplingParams.extra_args["lore"]` | per-request tag `{session_id, op, op_id}` |
| 6 | `AsyncOmni.collective_rpc(..., stage_ids=[0])` | `lore_create_session`, `lore_close_session`, `lore_session_stats`, `lore_session_summary`, `lore_receipt`, `lore_runtime_stats` |

**→ [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** covers the rest:

* why a KV connector or prefix caching cannot implement LoRe;
* the end-to-end process diagram;
* a tensor-level trace of `prefix`, `ingest` and `query`;
* a paper-to-code traceability table;
* the engineering invariants: the fixed-slot window and deferred encoding, the layer-major arena,
  the `gesvda` policy, the global M-RoPE clock, and engine safety on close.

### Memory policies

Three policies sit behind one interface, for apples-to-apples ablations:

| policy | GPU window | archive | retrieval |
|---|---|---|---|
| `lore` | exact | shot-shared low-rank (`B_S`, `Z_t`, sparse key residual `O_t`) | calibrated patch-level (Eq. 8), deep-layer EMA |
| `exact_archive` | exact | uncompressed offload | ReKV mean key |
| `window_only` | exact | none (evicted history is dropped) | (none) |

### Requirements and scope

* Qwen3-VL or Qwen2.5-VL, on one GPU (TP = PP = 1).
* The LoRe engine runs with `enforce_eager=True`, unchunked prefill and no prefix caching
  (`serving.engine.lore_engine_args`). If these do not hold, or `VLLM_BATCH_INVARIANT` is set, the
  runtime disables itself, leaves the model untouched, and `LoReOmniEngine.create` refuses to start.

## Repository map

```text
src/lore_omni/                 the LoRe streaming KV memory (torch only; no vLLM import)
  config.py                    KVGeometry and frozen configs (codec, segmentation, retrieval, memory)
  pages.py                     PageKV (input), KVBlock (attention-ready), PageBatch
  linalg.py                    FP64 QR / SVD: cuSOLVER gesvda + CPU LAPACK fallback, never CUDA gesvd
  segmentation.py              SegmentSpectrum (R_S), Ky Fan excess distortion and marginal drift
  codec.py                     basis fit, projection + key residual, reconstruction, retrieval statistics
  retrieval.py                 vectorized calibrated / mean-key scoring, deep-layer EMA, budgeted top-k
  window.py                    attention sink and the fixed-slot GPU window pool
  storage.py                   append-only, block-allocated, layer-major PageArena
  archive.py                   LoReArchive / ExactArchive / NullArchive, deferred encoding
  ledger.py                    storage-deduplicated physical byte accounting
  memory.py                    StreamingKVMemory: sink + window + archive
  plugin.py                    vllm.general_plugins entry point
  serving/
    protocol.py                LoReOp, LoReRequest (the extra_args tag), SessionSpec
    pipelines.py               vLLM-Omni pipeline topologies for Qwen3-VL / Qwen2.5-VL
    worker.py, runner.py       LoReARWorker and LoReARModelRunner hooks
    attention.py               LoReRotary / LoReAttention and their installation
    runtime.py                 LoReRuntime: sessions, global M-RoPE clock, per-forward row map
    ops.py                     SinkWrite, PageWrite, QueryFork, AnswerKV
    engine.py, video.py        LoReOmniEngine / LoReVideoSession; frame pairing, PTS clock, prompts
    frames.py                  wire-frame decoding and page-budget fitting
    stream.py, app.py          WS /v1/video/chat/stream handler; FastAPI app and HTTP routes
  client.py, demo.py, cli.py   WebSocket SDK, lore-omni demo, the lore-omni CLI
benchmarks/                    Stage-4 comparative suite (run_all.sh, bench_endurance.py,
                               bench_streamingbench.py, common.py, plot_results.py)
  results/                     BENCHMARK_REPORT.md, raw JSON, tables.md, summary.json, figures
tests/                         GPU test suite (see below)
docs/ARCHITECTURE.md           how LoRe extends vLLM / vLLM-Omni, in depth
```

## Testing

Every test needs a CUDA GPU; without one, the suite is skipped.

```bash
pip install -e ".[serve,dev]"

# fast suite: memory engine, runtime seam, client, server over a fake Stage-0 engine (under a minute)
pytest tests --ignore=tests/test_serving_qwen3_vl.py --ignore=tests/test_serving_qwen2_5_vl.py \
             --ignore=tests/test_server_live.py

# full suite: also loads real Qwen3-VL-4B / Qwen2.5-VL-7B engines and a live `lore-omni serve`
pytest -v
```

The model-backed tests expect local checkpoints and a StreamingBench sample (see
`tests/streamingbench.py`). GPU micro-benchmarks (ingest, scoring, reconstruction, compression) are
printed in the pytest terminal summary.

To reproduce the benchmarks (about 60 min on the RTX 4080), run
`VENV=<venv> bash benchmarks/run_all.sh all`. The per-benchmark commands are in the
[report](benchmarks/results/BENCHMARK_REPORT.md#reproduction).

## Citation and license

If you use this code, please cite the LoRe paper and this repository:

```bibtex
@software{vllm_omni_lore,
  title   = {vLLM-Omni-LoRe: LoRe low-rank KV cache compression and retrieval, natively integrated into vLLM-Omni},
  version = {0.1.0},
  year    = {2026},
  note    = {Built on vllm==0.34.0 and vllm-omni==0.34.0}
}
```

Licensed under the [Apache License 2.0](LICENSE).
