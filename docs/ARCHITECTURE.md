# How LoRe extends vLLM and vLLM-Omni

This document explains, from first principles, how `vllm-omni-lore` adds **LoRe** (low-rank KV cache
compression and retrieval in shot-shared subspaces) to stock **`vllm==0.34.0`** and **`vllm-omni==0.34.0`**.
It covers why the integration has the shape it has, every place it touches vLLM, and what happens
to the tensors from a camera frame to a streamed answer.

It does not patch, monkey-patch or fork vLLM or vLLM-Omni. Every hook is a public extension point,
and a request without a LoRe tag runs on stock code paths.

Measured numbers below come from [`benchmarks/results/BENCHMARK_REPORT.md`](../benchmarks/results/BENCHMARK_REPORT.md)
(RTX 4080 32 GB, Qwen3-VL-4B-Instruct, BF16), unless a line says they come from the GPU micro-benchmarks
in `tests/test_benchmark.py`. File paths are relative to `src/lore_omni/` unless they start with
`tests/` or `benchmarks/`.

**Contents**

1. [The problem, from first principles](#1-the-problem-from-first-principles)
2. [End-to-end architecture](#2-end-to-end-architecture)
3. [The six extension seams](#3-the-six-extension-seams)
4. [Tensor-level execution trace](#4-tensor-level-execution-trace)
5. [Paper-to-code traceability](#5-paper-to-code-traceability)
6. [Engineering invariants and pitfalls](#6-engineering-invariants-and-pitfalls)
7. [Scope boundaries and next optimizations](#7-scope-boundaries-and-next-optimizations)
8. [Where each invariant is tested](#8-where-each-invariant-is-tested)

---

## 1. The problem, from first principles

### 1.1 What stock vLLM-Omni does with a live video stream

A streaming video assistant has to answer questions about anything it has seen. Stock vLLM-Omni
offers two ways to do that, and each fails in its own way.

**The WebSocket endpoint uses a bounded frame buffer.** `vllm_omni.entrypoints.openai.video_stream_base`
configures each session with `StreamingVideoSessionConfig`:

* `max_frames=50` frames are kept (at most 256), and the oldest are dropped first.
* `num_frames=4` frames are sampled per query (at most 128).

At 0.5 FPS the default buffer holds 100 s of history, and 512 s at most. Anything older is gone.

**A growing context re-reads the whole stream.** The alternative is to send every unit seen so far
as one request. With Qwen3-VL-4B at 0.5 FPS and 224×384 frames, that request grows by **1,409 tokens
per minute** of video, which is **198 MiB of KV per minute** (36 layers × 8 KV heads × head dim 128 in
BF16 is 144 KiB per token). The Stage-4 measurements:

| GPU share | what vLLM sizes | outcome |
|---|---|---|
| 0.45 (the LoRe engine's share) | 24,575-token KV pool, `max_model_len` 24,512 | the 20-min probe (28,240 tokens) is rejected: **a context wall at 17.4 min** (derived: 24,512 ÷ 1,409) |
| 0.90 | 127,488-token pool, `max_model_len` 127,424 | the hour fits in **11.71 GiB of GPU KV** for one session, but **TTFT reaches 22.96 s at 60 min**, because every question re-prefills the whole history |

GPU memory and time to first token both grow linearly with stream length.

### 1.2 What LoRe needs instead

LoRe keeps a short, **exact** GPU window and a **compressed archive** of everything older:

1. **Shot-shared low-rank codec (Sec. 4.1).** Units of video that share a shot share one low-rank
   basis per (layer, KV head). Each unit stores only its coordinates in that basis, plus a sparse
   residual for the key rows with the largest error.
2. **Error-bounded causal segmentation (Sec. 4.2).** The stream is cut into shots online, by
   watching how much spectral energy a rank-r basis would lose if the new unit joined the current
   segment.
3. **Calibrated patch-level retrieval (Sec. 4.3).** For each question and **each layer**, the
   archived units with the highest calibrated attention mass are reconstructed and attended
   alongside the sink and the window.

### 1.3 Why a KV connector or prefix caching cannot implement it

vLLM already has two mechanisms for reusing KV from elsewhere. Neither fits LoRe.

**`KVConnectorBase_V1` (`vllm/distributed/kv_transfer/kv_connector/v1/base.py`) moves pages, but
it chooses them before the forward runs.**

* The scheduler side decides what to load (`get_num_new_matched_tokens`).
* `start_load_kv(forward_context)` starts copying that KV into vLLM's paged buffer before the
  forward.
* `wait_for_layer_load(layer_name)` blocks until a layer's copy is done, and
  `save_kv_layer(layer_name, kv_layer, attn_metadata)` copies a layer's KV out.

LoRe's retrieval for layer `l` is driven by **layer `l`'s pre-RoPE question queries `Q_l`**. Those
queries do not exist until layers `0 … l-1` of the *same* forward have run. The selection also
**differs between layers**: layer 3 may need units {2, 17, 40} and layer 4 units {5, 17, 88}. A
connector fills one block table that every full-attention layer of the request shares, so it can
express neither a per-layer choice nor a choice that depends on that layer's queries.

**The archive holds pre-RoPE keys at native 3-D M-RoPE coordinates.** A reconstructed key must be
rotated at the `(t, h, w)` position it had when it was ingested, in a stream-global clock. vLLM's
paged cache holds *post*-RoPE keys at *request-local* positions. Loading archived units into it
would mean re-rotating them for every request anyway.

**Prefix caching matches token-identical prefixes.** A LoRe question's "prefix" is the entire
stream so far, held in compressed, session-specific form. The meaning of a LoRe prompt depends on
its session, not only on its tokens, so prefix caching must be off (`serving/engine.py`,
`lore_engine_args`).

**So LoRe has to run inside each decoder layer's attention, during the forward.** The integration
does exactly that, and only for tagged rows. vLLM keeps everything else: scheduling, tokenization,
the vision encoder (ViT and deepstack), M-RoPE position computation, sampling and
detokenization.

---

## 2. End-to-end architecture

```text
 ┌──────────────────────────── Process 0: client / API server ───────────────────────────────┐
 │                                                                                            │
 │  lore-omni demo (demo.py)  LoReWebSocketClient (client.py)     any OpenAI client           │
 │            │  JSON frames / queries over WebSocket                  │ HTTP                  │
 │            ▼                                                        ▼                       │
 │  FastAPI app  serving/app.py: create_app()                                                  │
 │    WS  /v1/video/chat/stream ─► serving/stream.py: LoReVideoStreamHandler ─► StreamSession  │
 │    POST /v1/chat/completions (stock, untagged)          │ FrameFitter (serving/frames.py)    │
 │    GET /health, /v1/models, /v1/lore/sessions[/{id}/stats], DELETE /v1/lore/sessions/{id}   │
 │                                                         ▼                                    │
 │  serving/engine.py: LoReVideoSession ── FramePairer, QwenVLPrompts (serving/video.py)       │
 │      push_frame() / ask() / close()     2-frame units, ms PTS clock, chat-template cuts     │
 │                     │                                                                        │
 │  serving/engine.py: LoReOmniEngine  ──  owns a *stock* vllm_omni AsyncOmni                  │
 │      data plane:    AsyncOmni.generate(prompt, SamplingParams(extra_args={"lore": tag}))    │
 │      control plane: AsyncOmni.collective_rpc("lore_*", stage_ids=[0])                        │
 └─────────────────────┬────────────────────────────────────────────────────────────────────┘
                       │  ZMQ sockets, MessagePack-encoded (vLLM / vLLM-Omni's own transport)
 ┌─────────────────────▼──────────── Stage-0 engine core (LLM_AR stage) ─────────────────────┐
 │  stock vLLM scheduler ─► tokenized prompts, multimodal inputs, M-RoPE positions, batches   │
 │                                                                                            │
 │  serving/worker.py: LoReARWorker(GPUARWorker)      worker_cls; lore_* RPC methods          │
 │   └ serving/runner.py: LoReARModelRunner(OmniARModelRunner)        model_runner_cls        │
 │        load_model      → attach_runtime() → install_lore_seam()                            │
 │        add_requests    → LoReRuntime.admit(req_id, LoReRequest, …)                         │
 │        _call_model     → with LoReRuntime.forward(input_batch): stock forward              │
 │        finish_requests → LoReRuntime.release(finished ∪ preempted)                         │
 │                                                                                            │
 │  Qwen3-VL text decoder, 36 layers, each:                                                   │
 │     qkv_proj ─► self_attn.rotary_emb = LoReRotary ─► self_attn.attn = LoReAttention ─► o   │
 │                   │ capture pre-RoPE q/k + global      │ stock paged attention for all rows,│
 │                   │ positions of tagged rows           │ then overwrite the tagged rows     │
 │                   ▼                                    ▼                                    │
 │  serving/runtime.py: LoReRuntime ── sessions: LoReSession(memory, position_end, receipts)  │
 │                                  ── _ops: req_id → Operation    ── _step: rows of this batch│
 │  serving/ops.py:     Operation ─┬─ SinkWrite  (prefix)                                     │
 │                                 ├─ PageWrite  (ingest)                                     │
 │                                 └─ QueryFork  (query; AnswerKV per layer)                  │
 │                                   │ uses vLLM's rotary_emb.forward_native + SDPA           │
 │                                   ▼                                                        │
 │  memory.py: StreamingKVMemory                                                              │
 │     SinkStore + SlidingWindow (window.py, GPU, fixed slots)                               │
 │     Archive (archive.py): LoReArchive │ ExactArchive │ NullArchive                         │
 │        LoReArchive = SpectralSegmenter (segmentation.py, linalg.py)                       │
 │                    + _FactoredPageStore / _DensePageStore over PageArena (storage.py)     │
 │                    + codec.py (fit / encode / reconstruct)                                 │
 │     RetrievalSession (retrieval.py)          MemoryLedger (ledger.py)                     │
 └────────────────────────────────────────────────────────────────────────────────────────────┘
```

There are two planes. They use different vLLM-Omni mechanisms and never mix.

* **The data plane carries every streaming operation as an ordinary vLLM request.** Each operation
  is a prompt with optional video, plus a tag in `SamplingParams.extra_args["lore"]`. vLLM
  schedules it like any other request; the worker recognises the tag.
* **The control plane handles session lifecycle and telemetry.** It uses `collective_rpc` to call
  `LoReARWorker.lore_*` methods, with plain dictionaries as arguments and results.

Three request kinds exist (`serving/protocol.py`, `LoReOp`). Writes are `PREFIX` and `INGEST`
(`LoReOp.mutates_memory`); `QUERY` is a read-only fork.

| op | prompt (`QwenVLPrompts`) | `max_tokens` | worker operation | effect on the session |
|---|---|---|---|---|
| `PREFIX` | chat-template text before the video placeholder (`prefix_prompt`) | 1 | `SinkWrite` | `memory.set_sink(...)`, clock advances |
| `INGEST` | one 2-frame video item (`unit_prompt`) | 1 | `PageWrite` | `memory.append(PageKV(...))`, clock advances |
| `QUERY` | optional provisional unit + `"{question}<|im_end|>\n<|im_start|>assistant\n"` (`question_prompt`) | user's | `QueryFork` | none: a receipt is recorded |

---

## 3. The six extension seams

| # | public extension point (vLLM / vLLM-Omni) | LoRe component | file |
|---|---|---|---|
| 1 | `vllm.general_plugins` entry point | `register()` → `register_pipelines()` adds the Qwen3-VL / Qwen2.5-VL `LLM_AR` topologies to `OMNI_PIPELINES` | `plugin.py`, `serving/pipelines.py` |
| 2 | engine argument `worker_cls` | `LoReARWorker(GPUARWorker)` | `serving/worker.py`, `serving/engine.py` (`LORE_WORKER_CLS`, `lore_engine_args`) |
| 3 | `GPUARWorker.model_runner_cls` | `LoReARModelRunner(OmniARModelRunner)`: `load_model`, `add_requests`, `finish_requests`, `_call_model` | `serving/runner.py` |
| 4 | decoder submodules `self_attn.rotary_emb` / `self_attn.attn` | `LoReRotary` / `LoReAttention` composition wrappers | `serving/attention.py` |
| 5 | `SamplingParams.extra_args` | `extra_args["lore"] = {session_id, op, op_id}` (`LoReRequest`, `EXTRA_ARGS_KEY`) | `serving/protocol.py` |
| 6 | `AsyncOmni.collective_rpc(..., stage_ids=[0])` | `lore_create_session`, `lore_close_session`, `lore_session_stats`, `lore_session_summary`, `lore_receipt`, `lore_runtime_stats` | `serving/worker.py`, `serving/engine.py` (`LoReOmniEngine.rpc`) |

### Seam 1: `vllm.general_plugins` adds pipeline topologies

```toml
# pyproject.toml
[project.entry-points."vllm.general_plugins"]
lore_omni = "lore_omni.plugin:register"
```

vLLM-Omni resolves an engine's stage graph from `OMNI_PIPELINES[model_type]`
(`vllm_omni/config/pipeline_registry.py`).

* `serving/pipelines.py` defines `QWEN3_VL_PIPELINE` and `QWEN2_5_VL_PIPELINE`. Each is a
  single-stage `PipelineConfig` with one `StageExecutionType.LLM_AR` stage that owns the tokenizer,
  consumes multimodal data and emits text.
* `register_pipelines()` registers them through `register_pipeline`. It is idempotent and never
  replaces an upstream definition.

The topologies carry nothing LoRe-specific, so the same pipeline also serves a stock worker.

`plugin.register()` does nothing if vLLM-Omni is not installed, so the memory engine still works
standalone. vLLM loads general plugins only in engine processes, so `LoReOmniEngine.create` also
calls `register_pipelines()` in the client process before it constructs `AsyncOmni`.

### Seam 2: `worker_cls` selects the LoRe worker

`lore_engine_args(**overrides)` in `serving/engine.py` sets four engine arguments:

| argument | value | reason |
|---|---|---|
| `worker_cls` | `"lore_omni.serving.worker.LoReARWorker"` (`LORE_WORKER_CLS`) | selects the LoRe worker |
| `enforce_eager` | `True` | LoRe attention is dynamic Python, outside CUDA graphs and `torch.compile` |
| `enable_chunked_prefill` | `False` | every LoRe prompt is prefilled in one forward |
| `enable_prefix_caching` | `False` | a LoRe prompt's meaning depends on its session |

It also defaults `max_model_len` to 8192 and `max_num_batched_tokens` to `max_model_len`.
`LoReOmniEngine.create(model, **engine_args)` passes the result to a stock
`vllm_omni.entrypoints.async_omni.AsyncOmni`.

`LoReARWorker` subclasses vLLM-Omni's `GPUARWorker` and changes two things:

* it sets `model_runner_cls = LoReARModelRunner`;
* it adds the `lore_*` RPC methods (Seam 6).

### Seam 3: `model_runner_cls` adds four hooks

`GPUARWorker` instantiates `self.model_runner_cls(self.vllm_config, self.device)`.
`LoReARModelRunner(OmniARModelRunner)` overrides four methods. Each calls `super()` first or wraps
it, and adds one call into the `LoReRuntime`:

| hook | addition |
|---|---|
| `load_model` | `self.lore = attach_runtime(self.get_model(), self.vllm_config, self.device)` |
| `add_requests` | for each new request whose `extra_args` carry a tag (`LoReRequest.from_extra_args`), call `self.lore.admit(req_id, request, prompt_tokens=len(prefill_token_ids), unit_tokens=unit_tokens(mm_features), max_tokens=...)` |
| `finish_requests` | `self.lore.release(finished_req_ids \| preempted_req_ids)` |
| `_call_model` | `with self.lore.forward(input_batch): return super()._call_model(...)` |

`unit_tokens(mm_features)` is the end of the last multimodal placeholder, which is the number of
prompt rows that belong to the video unit.

**The runtime disables itself rather than misbehave.** `attach_runtime` first calls
`_unsupported(vllm_config)`, which returns a reason when any of these holds:

* `VLLM_BATCH_INVARIANT` is set (it replaces the FP64 matmul the codec relies on);
* the compilation mode or CUDA-graph mode is not `NONE`;
* `tensor_parallel_size * pipeline_parallel_size != 1`;
* M-RoPE does not use 3 position channels.

With a reason, `attach_runtime` returns `LoReRuntime.disabled(reason)` and leaves the model
untouched. `LoReOmniEngine.create` checks `lore_runtime_stats()["enabled"]` and refuses to return a
disabled engine.

### Seam 4: composition wrappers on `rotary_emb` and `attn`

vLLM's Qwen2 and Qwen3 attention modules, and therefore those of Qwen2.5-VL and Qwen3-VL, end in
the same two calls (`vllm/model_executor/models/qwen3.py`, `qwen2.py`):

```python
q, k = self.rotary_emb(positions, q, k)   # q, k are exactly pre-RoPE here
attn_output = self.attn(q, k, v)          # paged attention over vLLM's KV cache
```

`install_lore_seam(model, runtime_factory)` in `serving/attention.py` works in three steps:

1. `find_decoder_attention(model)` finds every module that has an `attn: Attention` of type
   `AttentionType.DECODER` and a `rotary_emb`, indexed by `extract_layer_index(attn.layer_name)`.
2. It builds one `LayerAttention` per layer (`serving/ops.py`). That object holds the layer's
   original rotary module and a `HeadGeometry(num_heads, num_kv_heads, head_dim, scale)`.
3. It replaces the two children with wrappers. This is the same composition pattern vLLM's LoRA
   layers use.

```python
class LoReRotary(nn.Module):           # stands in for self_attn.rotary_emb
    def forward(self, positions, query, key=None, *args, **kwargs):
        if self.runtime.capturing:
            self.runtime.capture(self.layer, positions, query, key)   # clone before in-place RoPE
        return self.base_layer(positions, query, key, *args, **kwargs)

class LoReAttention(nn.Module):        # stands in for self_attn.attn
    def forward(self, query, key, value, *args, **kwargs):
        output = self.base_layer(query, key, value, *args, **kwargs)  # stock paged attention, all rows
        if self.runtime.capturing:
            self.runtime.attend(self.layer, value, output)            # overwrite tagged rows only
        return output
```

When a forward has no tagged rows, `LoReRuntime.capturing` is `False`, and each wrapper costs one
attribute check. Stock rows of a mixed batch keep vLLM's output bit for bit, because the runtime
writes only `output[rows]` of tagged requests.

### Seam 5: `SamplingParams.extra_args["lore"]` tags a request

`LoReRequest(session_id, op, op_id)` serializes to
`{"lore": {"session_id": ..., "op": "prefix" | "ingest" | "query", "op_id": ...}}`.

* `LoReOmniEngine.submit` merges the tag into `sampling_params.extra_args` and submits the request
  with `request_id = f"lore-{session_id}-{op_id}"`.
* The client chooses `op_id` (vLLM rewrites request ids internally), and it names the request's
  retrieval receipt on the worker.
* `LoReOmniEngine.generate` submits untagged requests unchanged.

### Seam 6: `collective_rpc` is the control plane

`LoReOmniEngine.rpc(method, *args)` calls
`AsyncOmni.collective_rpc(method, timeout=..., args=args, stage_ids=[0])`. It unwraps the nested
per-replica and per-rank result lists. It raises on the `{"todo": ...}` / `{"error": ...}`
dictionaries that vLLM-Omni returns for unsupported stages.

The worker methods are thin forwards to `LoReRuntime`:

| RPC | runtime method | returns |
|---|---|---|
| `lore_create_session(session_id, spec)` | `create_session` | builds `KVGeometry` from layer 0's `HeadGeometry` and a `StreamingKVMemory(geometry, spec.memory_config(device))`; returns stats |
| `lore_close_session(session_id)` | `close_session` | releases the session's in-flight operations, drops the session |
| `lore_session_stats(session_id)` | `session_stats` | spec, page ids, ledger, segmentation counts, segments, write latency |
| `lore_session_summary(session_id)` | `session_summary` | constant-size: pages, segments, compression ratio, GPU / CPU bytes (sent with each frame ack) |
| `lore_receipt(session_id, op_id)` | `receipt` | the per-layer retrieval receipt of a query |
| `lore_runtime_stats()` | `stats` | enabled / disabled reason, sessions, active requests and queries, `answer_kv_bytes`, forwards |

---

## 4. Tensor-level execution trace

The shapes below use the Qwen3-VL-4B geometry:

* `L = 36` layers, `H_q = 32` query heads, `H_kv = 8` KV heads, head dim `d = 128`;
* interleaved 3-D M-RoPE (`mrope_section = [24, 20, 20]`);
* vision grid 32 px (patch 16 × spatial merge 2), temporal patch 2.

`T` is the number of rows a request has in the forward. vLLM's flattened per-layer layout is
`q: (T, H_q·d) = (T, 4096)`, `k, v: (T, H_kv·d) = (T, 1024)`, `positions: (3, T)`. LoRe memory uses
the heads-first layout `(H_kv, T, d)` (`LayerAttention.heads_first` / `flat` convert between them).

### 4.0 The plumbing every tagged request shares

**Admit (`LoReARModelRunner.add_requests` → `LoReRuntime.admit`).** The runtime validates the
request and creates its `Operation`:

* `PREFIX` must be text-only and the session's first write.
* `INGEST` must carry a video unit with `prompt_tokens <= spec.max_page_tokens`.
* The session must exist.

Any violation raises **inside vLLM's scheduler step** (see §6.5).

**Forward scope (`_call_model` → `LoReRuntime.forward(input_batch)`).**

1. The runtime walks `input_batch.req_ids` and `query_start_loc_np`. Each tagged request becomes a
   `_Rows(op, slice(start, stop))`.
2. It calls `op.begin(num_tokens, is_prefilling)`. `Operation.begin` enforces two things:
   * a prefill must cover all `prompt_tokens` in one forward (no chunking);
   * on prefill, it sets `op.offset = session.position_end`, the session's global clock.
3. The runtime refuses to run two writes of the same session in one batch.

**Per layer `l`, rotary wrapper (`LoReRuntime.capture`).** For each tagged span the runtime stores:

* `query[span].clone()` `(T, 4096)` and `key[span].clone()` `(T, 1024)`, both still pre-RoPE, since
  vLLM's rotary forward rotates in place;
* `positions[..., span] + op.offset` `(3, T)`. vLLM computes request-local positions starting at
  0; adding the clock makes them stream-global.

Then the original rotary module runs.

**Per layer `l`, attention wrapper (`LoReRuntime.attend`).**

1. Stock paged attention has already run for every row.
2. For each tagged span the runtime builds `LayerInputs(query, key, value[span], positions)` and
   calls `op.attend(layer, inputs)`.
3. It writes the `(T, 4096)` result into `output[span]`.

**After the forward,** `op.end()` runs for each tagged request: writes commit, queries record
receipts.

### 4.1 `PREFIX`, the attention sink (`SinkWrite`)

* **Prompt.** `QwenVLPrompts.prefix_prompt()` is the chat template cut at the single
  `<|vision_start|><|video_pad|><|vision_end|>` placeholder. For Qwen3-VL that is
  `"<|im_start|>user\n"`; for Qwen2.5-VL it includes the template's system prompt.
* **Sampling.** `SamplingParams(max_tokens=1, temperature=0.0, detokenize=False)`. The one sampled
  token is discarded.
* **`begin`.** `_MemoryWrite.begin` allocates staging buffers `_keys` and `_values` of shape
  `(L, H_kv, T, d) = (36, 8, T, 128)` in the model dtype on the GPU.
* **`attend`, layer `l`.**
  1. Copy `heads_first(x.key)` and `heads_first(x.value)` into `_keys[l]` and `_values[l]`.
     **Keys are stored pre-RoPE.**
  2. Rotate `q, k` at global positions with `layer.rotate`, which calls vLLM's
     `rotary_emb.forward_native`, the out-of-place reference path.
  3. `_context` is `None`, so the result is causal self-attention: `F.scaled_dot_product_attention`
     with `causal_mask(0, T)` and `enable_gqa=True`.
* **`end`.**
  * `memory.set_sink(_keys, _values, positions)`: `SinkStore` keeps a contiguous copy that is
    never evicted.
  * `session.position_end = max(positions) + 1`.
  * `session.record_write(...)`.

### 4.2 `INGEST`, one 2-frame unit becomes one page (`PageWrite`)

**Client side** (`serving/video.py`, `serving/frames.py`):

* `FramePairer.push` pairs consecutive frames. The odd frame waits as `pending`.
* `QwenVLPrompts.unit_prompt` sends one video item: a `(2, H, W, 3)` uint8 clip plus metadata
  `fps=1000.0`, `frames_indices=[round(pts·1000), …]`, `do_sample_frames=False`.
* Over the WebSocket, `FrameFitter` has already fitted the frame to the page budget. At 224×384 a
  unit has 7·12 = 84 vision tokens, plus vision markers and the Qwen3-VL timestamp text: about 94
  tokens on average in the Stage-4 runs.

**vLLM side (stock).** The processor expands the placeholder; the ViT and deepstack run; M-RoPE
positions are computed; the scheduler admits the request with `unit_tokens > 0`.

**`attend`, layer `l`:**

1. Stage the unit's pre-RoPE `k, v` into `_keys[l]` and `_values[l]`.
2. Rotate the unit's `q, k` `(T, ·)` at global positions.
3. `context = memory.attention_context(l)` returns the sink followed by every window page, as a
   `KVBlock` with keys and values `(H_kv, S, d)` and positions `(3, S)`, chronological, pre-RoPE.
4. Re-embed the context keys at their **native** coordinates:
   `layer.rotate_keys(context.positions, layer.flat(context.keys))` → `(S, 1024)`. Concatenate with
   the unit's keys, and the values likewise.
5. SDPA with `causal_mask(S, T)` `(T, S+T)`: every context column, causal among the new rows.

Each unit costs O(|sink| + |W|), whatever the stream length.

**`end` → `StreamingKVMemory.append(PageKV(_keys, _values, positions))`.** The order of operations
matters (see §6.1):

```text
page = page.validated(...)                               # (36, 8, T, 128) ×2, positions (3, T) int64
victim = window.oldest() if window.is_full else None
archive.admit(page_id, page, evicting=victim)            # segmentation sees the new page FIRST
if victim is not None:
    archive.evict(victim, window.view(victim))           # encode straight from the slot view
    window.release_oldest()                              # recycle the slot in place
window.insert(page_id, page)                             # copy into the freed slot
```

Then `position_end = max(positions) + 1`.

Under `lore`, `LoReArchive.admit` does four things:

1. **Measure the unit.** `SpectralSegmenter.measure` takes the FP64 QR factor `R_t` of keys and
   values per (K/V, layer, head): `(2, 36, 8, min(T, 128), 128)`. It also computes their Ky Fan
   energies `E_r` and `‖X_t‖²_F`.
2. **Score it against the open segment.** `SpectralSegmenter.admit` merges
   `R̃ = qr_R([R_S; R_t])` and computes the channel-averaged excess distortion `s_ex` and the
   marginal drift `Δ_t`.
3. **Decide whether to cut** (`_cut_reason`, in this order):
   * `STREAM_START` if there is no open segment;
   * `WINDOW_EVICTION_BOUNDARY` if the page about to be evicted belongs to the open segment;
   * `EXCESS_DISTORTION` if `s_ex > τ = 0.08` or `Δ_t > τ_Δ = 0.10`;
   * otherwise `ACCEPT`.
4. **Apply the decision.** On accept, the segment's `R_S` becomes `R̃`. On a cut, the old segment
   is sealed (`_seal`) and the unit opens a new segment.

**Eviction under `lore` (`LoReArchive._store`).**

1. The first eviction of a sealed segment fits its bases once from `R_S`: `_basis_for` →
   `fit_shared_basis` → `SpectralSolver.right_singular_vectors`. That yields `B^(K)`
   `(36, 8, 128, 8)` and `B^(V)` `(36, 8, 128, 16)`, and **releases `R_S`**.
2. Each evicted page is encoded by `encode_page`:
   * `Z^(K) = K B^(K)` → `(36, 8, T, 8)`
   * `Z^(V) = V B^(V)` → `(36, 8, T, 16)`
   * the key residual `O_t` keeps the `ceil(T/16)` highest-error rows: `int16` indices and
     `(…, R, 128)` values
   * retrieval statistics (`PageStatistics`)
3. All of it is appended to the layer-major `PageArena`, padded to `max_page_tokens`.

### 4.3 `QUERY`, retrieval-augmented answer on a fork (`QueryFork`)

**Prompt.** `QwenVLPrompts.question_prompt(question, pending)` returns
`"{question}<|im_end|>\n<|im_start|>assistant\n"`.

If a frame is pending, the prompt is preceded by one **provisional unit**: the lone frame repeated
to fill a temporal patch, the processor's own odd-length padding. Its `unit_tokens` rows come first.

**`begin` (prefill).**

* `self.retrieval = memory.retrieval()` opens a `RetrievalSession`. Its candidate set, the archived
  page ids, is frozen, and a version check rejects use after a memory mutation.
* It snapshots `window_page_ids`, allocates per-layer `answer` slots and starts a `_Timer` of CUDA
  events.

**`_prefill`, layer `l`.** Each step below is a timed span in the receipt.

1. **Retrieval (`retrieval` span).**
   * `question = x.query[unit:]` reshaped to `(H_q, n, d) = (32, n, 128)`. This is
     **layer `l`'s pre-RoPE question query `Q_l`**, available only now.
   * `RetrievalSession.retrieve(l, question)`:
     * If the candidates fit `top_k` (and the token budget), take all of them without scoring.
     * Otherwise `score(l, question)`:
       * `group_queries` → `(8, 4, n, 128)` (float32);
       * one `CandidateBank` per store, read layer-major from the arena (`PageArena.column(...,
         layer=l)`);
       * `calibrated_potentials` → `u_t` `(N, 8, 4, n)`;
       * softmax over frames, then mean over heads and tokens → `(N,)`;
       * deep-layer EMA for `l ≥ 8`, mixing with layer `l-1` at `α = 0.5`.
     * `select_pages` takes a greedy top-`k` under the token budget and returns ids in
       chronological order.
2. **Reconstruction (`reconstruction` span).**
   * `memory.attention_context(l, selected)` → `read_pages` → `LoReArchive.read`:
     * `reconstruct_keys`: `K̂ = Z^(K) B^(K)ᵀ + O`, with `O` scattered back in;
     * `reconstruct_values`: `V̂ = Z^(V) B^(V)ᵀ`.
   * The result is assembled as `[sink, retrieved_l, window]`, chronological, pre-RoPE: keys and
     values `(8, S_l, 128)`, positions `(3, S_l)`.
   * **`S_l` differs between layers**, because each layer retrieves its own units.
3. **Attention (`attention` span).**
   1. Rotate the prompt's `q, k` at global positions, and the context keys at their stored native
      positions (`rotate_keys`).
   2. `keys` = rotated context keys followed by the prompt's keys, `(S_l + T, 1024)`; values likewise.
   3. Build the mask `causal_mask(S_l, T)`. If a provisional unit exists and units were retrieved,
      its rows `[:unit]` are masked from the retrieved columns `[|sink|, |sink| + retrieved)`. It
      stands in for an ingested unit, which sees only `[sink, window]`.
   4. SDPA → `(T, 4096)`.
   5. `AnswerKV(keys, values, headroom=max_tokens)` **preallocates** `(S_l + T + max_tokens, 1024)`
      for keys and the same for values, then copies the post-RoPE prefill KV in.

**`end` (prefill).** `session.record_receipt(...)` stores:

* `selected_page_ids` per layer and `archived_hits` per layer;
* `context_tokens` per layer and `candidate_page_ids`;
* `retrieval_ms`, `reconstruction_ms`, `attention_ms`, `prefill_ms`.

**Decode steps** (one row each; `begin` checks `num_tokens == 1`):

```text
query, key = layer.rotate(x.positions, x.query, x.key)   # vLLM's decode position + op.offset
answer[l].append(key, x.value)                            # copy into headroom, no allocation
return layer.attend(query, answer[l].keys, answer[l].values)
```

After each decode forward, `end()` updates `receipt["decode_steps"]`.

**Cleanup.** When vLLM finishes, aborts or preempts the request:

1. `LoReARModelRunner.finish_requests` calls `LoReRuntime.release(...)`.
2. That calls `QueryFork.release()`, which drops every layer's `AnswerKV`.

A query never calls `set_sink` or `append` and never touches `position_end`
(`LoReOp.QUERY.mutates_memory is False`). Memory, its clock and later answers are unaffected, and
the next ingest reuses the same global positions the question occupied.

---

## 5. Paper-to-code traceability

| paper | what | code |
|---|---|---|
| Sec. 4.1, Eq. 1 | per-unit coordinates in shot-shared bases: `Z^(K) = K B_S^(K)`, `Z^(V) = V B_S^(V)` | `codec.py`: `encode_page`; `CodecConfig.key_rank=8` / `value_rank=16` (K8/V16) |
| Sec. 4.1 | bases that minimise `Σ_t ‖X_t − X_t B Bᵀ‖²_F`, fitted from `R_S` | `codec.py`: `fit_shared_basis`; `linalg.py`: `SpectralSolver.right_singular_vectors` |
| Sec. 4.1 | sparse key outlier residual `O_t` (`ceil(P/16)` rows) and reconstruction `K̂ = Z^(K)B^(K)ᵀ + O`, `V̂ = Z^(V)B^(V)ᵀ` | `codec.py`: `encode_page`, `reconstruct_keys`, `reconstruct_values`; `CodecConfig.residual_fraction`, `residual_tokens` |
| Sec. 4.1 | dense fallback when factors would not save bytes | `codec.py`: `choose_layout`, `SegmentLayout.DENSE`; `archive.py`: `_DensePageStore` |
| Eq. 2 | attention context `[sink, retrieved, window]` | `memory.py`: `StreamingKVMemory.attention_context` |
| Eq. 3 | streaming QR merge `R̃ = qr_R([R_S; R_t])`, so `R_Sᵀ R_S = X_Sᵀ X_S` in O(d²) per channel | `linalg.py`: `merge_qr_r`, `qr_r`; `segmentation.py`: `SegmentSpectrum` |
| Sec. 4.2, Eq. 4 | excess distortion `s_ex(S ∪ {t}) = (Σ_j E_r(X_j) − E_r(X_{S∪t})) / ‖X_{S∪t}‖²_F` (Ky Fan energies) | `segmentation.py`: `SpectralSegmenter.admit` (`excess`); `linalg.py`: `top_energy` |
| Sec. 4.2 | marginal drift `Δ_t = (E_r(R_S) + E_r(R_t) − E_r(R̃)) / ‖R_t‖²_F` | `segmentation.py`: `SpectralSegmenter.admit` (`drift`) |
| Sec. 4.2 | causal cut rule `s_ex > τ` or `Δ_t > τ_Δ`, averaged over all channels | `segmentation.py`: `SpectralSegmenter.exceeds`; `SegmentationConfig(excess_threshold=0.08, drift_threshold=0.10)` |
| Sec. 4.3, Eq. 5 | raw peak bonus (`log P` subtracted) | `retrieval.py`: `calibrated_potentials(..., rms_calibration=False)` |
| Sec. 4.3, Eq. 5–8 ingredients | ReKV mean logit `l̄_t`; centered patch logits `a_{t,p}` with `q_S = q B_S^(K)` projected once per segment; value weights `w_{t,p}`; isotropic RMS envelope `a⁰_{t,p}`; bonus `Ψ_t` | `retrieval.py`: `calibrated_potentials`; precomputed per page by `codec.py`: `page_statistics` (`mean_key`, `coord_mean`, `log_weight`, `centered_norm`) |
| Sec. 4.3, Eq. 8 | calibrated potential `u_t = l̄_t + [Ψ_t(a_t) − Ψ_t(a⁰_t)]₊`, softmax over frames, mean over heads and tokens | `retrieval.py`: `calibrated_potentials`, `RetrievalSession.score` |
| Sec. 4.3 | deep-layer EMA of frame scores | `retrieval.py`: `RetrievalSession.score`; `RetrievalConfig.smoothing_start_layer=8`, `smoothing_alpha=0.5` |
| Sec. 4.3 / Supp. C | budgeted per-layer top-k | `retrieval.py`: `select_pages`; `RetrievalConfig.top_k`, `token_budget` (`SessionSpec.top_k=32`) |
| baseline (ReKV) | mean-key retrieval over an exact archive | `retrieval.py`: `mean_key_scores`; `RetrievalConfig.rekv`; `archive.py`: `ExactArchive` |
| Algorithm 1 | window guard before the error rule; seal; deferred, lazy basis fit at first eviction; encode from the window slot | `archive.py`: `LoReArchive.admit`, `_cut_reason` ("Algorithm 1, line 2"), `_seal`, `_basis_for`, `_store`; `memory.py`: `StreamingKVMemory.append` (admit before evict) |
| per-layer retrieval from `Q_l` during the forward | the reason for the attention seam | `serving/ops.py`: `QueryFork._prefill`; `serving/attention.py`; `serving/runtime.py` |

---

## 6. Engineering invariants and pitfalls

### 6.1 Fixed-slot window and deferred eviction encoding

**The window is a slot pool allocated once.** `SlidingWindow` in `window.py` allocates
`keys` and `values` of shape `(L, W, H_kv, max_page_tokens, d)`, plus positions
`(W, 3, max_page_tokens)`, at construction. They are zero-initialised, so padded tails are finite.
After that:

* `insert` copies a page into a free slot; this is the window's only owned copy.
* `view(page_id)` returns **borrowed views** of the slot.
* `release_oldest` returns the slot to the free list. Nothing is reallocated.

Because the pool is never reallocated, no view can pin a retired GPU buffer, and window memory is
bounded by construction. With 16 slots of 96 tokens the window is 216 MiB, flat for an hour (Stage
4).

**A unit is never stored twice.** Under `lore`, a unit joins the open segment while it sits in the
window, costing zero archive bytes. The segment keeps only its FP64 `R_S`, which is O(d²) per
channel at any length. The lifecycle (`archive.py`, `SegmentState`):

```text
OPEN ──(cut, or window about to evict one of its units)──► SEALED ──(last unit encoded)──► ARCHIVED
 R_S on the compute device              R_S parked on archive_device         R_S released at the
                                        (bounded GPU QR state)               first eviction (B_S fitted)
```

**Sealing happens before eviction.** `StreamingKVMemory.append` calls `archive.admit(…,
evicting=victim)` *before* `archive.evict`, and `_cut_reason` checks the window guard first. So a
segment is always sealed before any of its units leaves the window. `_store` raises if a unit of
an open segment were ever evicted.

**Units are encoded where they already are.** An evicted unit is projected straight from its
window slot view into the archive, with no intermediate raw copy.

**The ledger counts each byte once.** `MemoryLedger.from_records` deduplicates storages by
`(device, data_ptr)`, so a borrowed view never counts twice. Arena rows reserved but not yet
written are reported as `RESERVED`.

**The cost: segment length is capped at `window_pages`.** In the 60-min RVS-Ego run, 28 of the 84
cuts were window-eviction boundaries.

### 6.2 Layer-major, block-allocated `PageArena` and vectorized retrieval

**The arena (`storage.py`) is append-only and never reallocates.**

* It stores one row per archived unit (or per segment, for bases) in fixed blocks of
  `arena_block_pages=32` rows. Basis arenas use `32 // 4 = 8` rows per block.
* Per-layer columns are laid out **layer-major**: `(L, block_rows, *shape)`. The slice one
  retrieval layer needs is therefore contiguous and moves to the GPU with one copy per block
  (`PageArena.column(name, layer=l)`).
* Growth appends a block, so it costs **no copies**, and slack is bounded by one block per column.
* Host blocks are pinned (`MemoryConfig.pin_memory`) for asynchronous host-to-device reads.

**Scoring is batched (`retrieval.py`).** A layer's candidates form a `CandidateBank`:

* `coords (N, H, P, r)`;
* per-segment `bases (S, H, d, r)` and a `segment_index (N,)`;
* precomputed statistics.

`calibrated_potentials` projects the query once per segment (`q_S = q B_S`), gathers it per unit
by `segment_index`, and scores every unit with a handful of batched kernels, chunked by
`max_chunk_elements`. **No Python loop runs over units.**

**Measured speedup** (GPU micro-benchmark, `tests/test_benchmark.py`, Stage-5 run on the RTX
4080):

| scoring 32 archived units at one layer (host archive) | time |
|---|---|
| vectorized calibrated scoring | 0.48 ms |
| literal per-unit reference loop (`tests/reference.py`) | 54.09 ms (**≈113× slower**) |

### 6.3 FP64 cuSOLVER `gesvda` with a CPU LAPACK fallback; CUDA `gesvd` is banned

All spectral work runs in FP64 on small triangular factors `R` (`linalg.py`). Their singular
values and right singular vectors equal those of the stacked unit matrix `X`.

`SpectralSolver` handles the solves:

* **Batched solves use `driver="gesvda"`.** It is the only CUDA driver that is fast on large
  batches of small FP64 matrices. Singular values alone use the `torch._linalg_svd(...,
  compute_uv=False, driver="gesvda")` aten op, about 20% faster than discarding `U`/`V`.
* **Failures fall back to CPU LAPACK.** `gesvda` can refuse to converge on rank-deficient or
  ill-conditioned inputs. When it does, or when a fitted basis fails the finiteness /
  orthogonality guard (`max |BᵀB − I| ≤ ORTHOGONALITY_TOLERANCE = 2e-5`), the batch is recomputed
  on the CPU.
* **The CUDA `gesvd` driver is never used.** It can raise `CUSOLVER_STATUS_INTERNAL_ERROR` and
  permanently poison the CUDA context. That would take down the whole vLLM engine, not one
  request.
* **Both paths are counted.** `SolverStats` counts `gpu_solves` and `cpu_fallbacks`; they are
  exposed as `solver_gpu_solves` / `solver_cpu_fallbacks` in the session stats.

### 6.4 One monotonic global M-RoPE clock, and a millisecond PTS clock

**Positions are global.** Every write is a *separate* vLLM request, and vLLM computes M-RoPE
positions request-locally, starting from 0.

* `LoReSession.position_end` is the stream's global clock.
* Each operation records `offset = position_end` at prefill.
* `LoReRuntime.capture` adds the offset to all three `(t, h, w)` channels.
* Each committed write advances the clock to `max(positions) + 1`.

So the committed stream (prefix, unit 0, unit 1, …) carries the same coordinates the tokens would
have in one concatenated prompt. `tests/test_serving_runtime.py::test_writes_and_query_equal_full_attention_without_eviction`
checks that writes followed by a query reproduce full attention over the concatenated stream.

**Keys are stored pre-RoPE, with their native coordinates**, and re-embedded by the layer's own
vLLM rotary module (`LayerAttention.rotate` / `rotate_keys` → `forward_native`, out of place).
Interleaved M-RoPE sections, scaling and any future rotary variant are therefore vLLM's code, not a
reimplementation.

**Qwen3-VL's timestamps are the frames' real presentation times.** Qwen3-VL writes a
`<t seconds>` timestamp into every unit, computed by vLLM's processor from
`frames_indices / fps`. `QwenVLPrompts.video_item` passes `fps=1000.0` (`PTS_CLOCK_HZ`) and
`frames_indices=[round(pts·1000), …]`, so the timestamp is the decoded PTS of the actual frame,
not a sampling-index fiction. Two consequences:

* Frames must be at least 1 ms apart.
* PTS must stay below `MAX_PTS_S = 100000` s. That keeps the timestamp at most 10 tokens, so
  `UNIT_TEXT_TOKENS = 12` (2 vision markers plus the timestamp) bounds every unit exactly
  (`serving/frames.py`).

### 6.5 Engine safety: a bad tagged request would kill vLLM

`LoReRuntime.admit` runs inside `LoReARModelRunner.add_requests`, that is, inside vLLM's scheduler
step. There is **no per-request error path** back to the client. An exception there (unknown
session, oversized unit, malformed prefix) fails the step and takes down the whole engine, with
every other session and every stock request on it. LoRe therefore enforces its invariants
**before** a tagged request can reach the worker.

**Writes are serialized, and never sent after close.** `LoReVideoSession._write` holds an
`asyncio.Lock` (`_writes`) for the whole request and re-checks `closed` *under the lock*. Writes
advance the clock, so they must go one at a time and in stream order. `LoReRuntime.forward`
independently refuses two writes of one session in a batch.

**`LoReVideoSession.close()` runs in a fixed order:**

```text
self.closed = True                       # 1. no new writes or questions
for answer in self._answers:
    await answer.aclose()                # 2. abort questions: vLLM aborts, finish_requests frees AnswerKV
async with self._writes:                 # 3. wait for an in-flight write to complete
    await rpc("lore_close_session", ...) # 4. only now drop the session on the worker
```

If the order were reversed, a write already queued in vLLM's scheduler would be admitted for a
session that no longer exists, and the engine would die. The server adds one more layer:
`StreamSession.close()` runs once, in its own task, behind `asyncio.shield`. Every way a session
ends (`video.done`, disconnect, idle timeout, `DELETE /v1/lore/sessions/{id}`, shutdown, error)
first cancels the active query and then awaits the same close.

**Units always fit their page.** `FrameFitter.for_page` gives the vision tokens a budget of
`max_page_tokens − UNIT_TEXT_TOKENS`. `fit_frame_size` picks the largest aspect-preserving size on
the model's vision grid (32 px for Qwen3-VL, 28 px for Qwen2.5-VL) that fits it. The worker's
`prompt_tokens > max_page_tokens` check can therefore never fire from the server, whatever the
camera resolution.

**Preemption is handled.** `finish_requests` releases preempted requests, and `admit` first
releases any prior state of a resumed `req_id` before re-registering it.

`tests/fake_omni.py` records any tagged request that a real worker would reject as a `violation`.
`tests/test_server.py` asserts there are none, including for a `DELETE` racing an in-flight write
(`test_delete_during_an_in_flight_write_aborts_it_before_closing`).

### 6.6 Stock rows are untouched

* The seam reads tagged rows and writes only `output[tagged rows]`.
* Untagged requests on a LoRe engine are greedy-identical (tokens and log-probabilities) to a stock
  engine (`tests/test_serving_qwen3_vl.py::test_untagged_requests_match_the_stock_engine`).
* `tests/test_serving_runtime.py::test_mixed_batch_leaves_stock_rows_untouched` checks the seam
  never writes a stock row.

When stock and LoRe requests are co-batched, stock outputs agree with a stock engine up to vLLM's
own batch-composition noise: vLLM is not batch-invariant, and its `VLLM_BATCH_INVARIANT` mode
disables LoRe (§3, Seam 3).

---

## 7. Scope boundaries and next optimizations

### Deliberate boundaries

| boundary | where it is enforced | why |
|---|---|---|
| `enforce_eager=True` | `lore_engine_args`; `_unsupported` | LoRe attention is dynamic Python with per-layer, data-dependent shapes (`S_l`); CUDA graphs and `torch.compile` capture static ones |
| unchunked prefill | `lore_engine_args`; `Operation.begin` | a write must see the whole unit in one forward to commit it; a query retrieves once per layer |
| no prefix caching | `lore_engine_args` | a LoRe prompt's meaning depends on its session, not only its tokens |
| TP = PP = 1 | `_unsupported` | session memory lives in one worker process |
| 3-channel M-RoPE or 1-D RoPE | `_unsupported`; `KVGeometry.position_dims ∈ {1, 3}` | the archive stores `(3, P)` or `(P,)` position ids |
| Qwen3-VL and Qwen2.5-VL | `serving/pipelines.py`; `ModelFamily` | the decoder attention shape `rotary_emb → attn` and the chat-template cut |
| stock paged attention still runs for tagged rows | `LoReAttention.forward` | its output is overwritten. This keeps vLLM's kernels and KV bookkeeping untouched at the cost of one redundant attention over the request's own prompt |
| no KV quantization stacked on the codec (e.g. KIVI-style 4-bit) and no other streaming-KV methods (e.g. InfiniPot-V) | not implemented in this repository | out of scope. `CodecConfig.storage_dtype` (coordinates, bases, residuals) is the natural hook |

### Next optimizations, backed by Stage-4 measurements

1. **The FP64 solver path.**
   * Over the hour, LoRe ingests at p50 483 ms per unit (p95 525, max 628), against a real-time
     budget of 4,000 ms per unit at 0.5 FPS. The cost is bimodal: about 230 ms or about 490 ms.
   * 503 of 1,882 `gesvda` solves fell back to CPU LAPACK. Median ingest per 15-unit window
     correlates with the window's fallback count at **Pearson r = 0.79**: ≤5 fallbacks run at
     229 ms per unit, ≥8 at 492 ms. The movie stream shows the same r = 0.79.
   * This is a correlation, not a profiled attribution. Candidate fixes: a regularized or
     rank-revealing GPU path for ill-conditioned factors, or overlapping the CPU fallback with the
     next unit.
2. **Coarse-to-fine retrieval for multi-hour archives.**
   * Calibrated scoring touches every archived unit's statistics. LoRe's retrieval time grows from
     45.5 ms (59 candidates) to 276.6 ms (884 candidates) per question. ReKV mean-key scoring over
     the exact archive stays at 9–30 ms after the first query.
   * A mean-key prefilter followed by patch-level rescoring of the shortlist is the natural next
     step. It has not been measured.
3. **Segments capped at the window.** A segment cannot outlive the window it was opened in. Letting
   long static shots extend an already-fitted basis would remove the 28 window-boundary cuts of the
   ego stream.
4. **Padding and metadata.**
   * Units average about 94 tokens in 96-token slots.
   * Within the LoRe archive, sparse key residuals take 19%, retrieval metadata 16% and bases 7%.
     That is why the measured ratio is 5.5–6.0× rather than K8/V16's nominal per-token reduction.

---

## 8. Where each invariant is tested

| invariant | test |
|---|---|
| codec round trip, residual selection, dense fallback | `tests/test_codec.py` |
| incremental QR preserves the Gram matrix; `gesvda` path; CPU fallback, never CUDA `gesvd`; orthogonality guard | `tests/test_linalg.py` |
| Ky Fan scores are non-negative and split the shared-basis error exactly; cuts land at shot transitions; the open segment is sealed before any of its units leaves the window | `tests/test_segmentation.py` |
| vectorized scoring equals the per-unit reference (`tests/reference.py`); ReKV mode; EMA; budgeted, chronological top-k | `tests/test_retrieval.py` |
| window-resident units add zero archive bytes; bounded GPU memory over 220 units; sealed `R_S` parked on the archive device; exact ledger that never double-counts views | `tests/test_memory.py` |
| seam exactness against full attention, provisional-unit mask, stock rows untouched, protocol violations rejected | `tests/test_serving_runtime.py` |
| request tags, `SessionSpec`, frame pairing, chat-template cuts, idempotent pipeline registration | `tests/test_serving_client.py` |
| server, client SDK, CLI and close ordering over a fake Stage-0 engine (`tests/fake_omni.py`) | `tests/test_server.py` |
| real Qwen3-VL-4B / Qwen2.5-VL-7B engines: untagged = stock, queries are forks, no state outlives a request | `tests/test_serving_qwen3_vl.py`, `tests/test_serving_qwen2_5_vl.py` |
| real `lore-omni serve` process end to end | `tests/test_server_live.py` |
| GPU micro-benchmarks (ingest, scoring, reconstruction, compression) | `tests/test_benchmark.py` (printed in the pytest summary) |
