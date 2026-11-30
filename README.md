# vLLM-Omni-LoRe

Native integration of **LoRe: Low-Rank KV Cache Compression and Retrieval in Shot-Shared Subspaces for Streaming Video Question-Answering** into **vLLM-Omni**.

## Status

* **Stage 1** — `lore_omni`: a framework-agnostic, GPU-accelerated streaming KV memory engine implementing all three LoRe pillars, with a GPU test suite.
* **Stage 2** — `lore_omni.serving`: LoRe video sessions served by stock `vllm==0.34.0` / `vllm-omni==0.34.0`
  through their public extension points (no fork, no monkey-patching), verified end to end with
  Qwen3-VL-4B (and Qwen2.5-VL-7B).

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

## Tests

```bash
pytest -v   # requires a CUDA GPU
```

GPU micro-benchmarks (ingestion, scoring, reconstruction latency, compression) are printed in the
pytest terminal summary.
