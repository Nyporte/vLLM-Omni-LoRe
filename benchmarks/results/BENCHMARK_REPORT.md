# Stage 4 benchmark report: LoRe-vLLM-Omni vs. stock vLLM-Omni and memory-policy baselines

Every number in this report was measured on the GPU host listed below and comes from the JSON files
next to it. `plot_results.py` derives `summary.json` and `tables.md` from those files and draws the
three figures. The report quotes measurements except where a value is explicitly labelled
**derived**, i.e. computed from measured quantities. Nothing is synthetic.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4080, 32 GB (31.44 GiB visible), compute capability 8.9, driver 595.99.02 |
| host | AMD Ryzen 7 7800X3D (16 threads), 30.5 GiB RAM, Linux 7.0.0-42 (glibc 2.39), Python 3.12.3 |
| software | PyTorch 2.14.0+cu130 (CUDA 13.0), `vllm==0.34.0`, `vllm-omni==0.34.0`, transformers 5.22.2, `vllm-omni-lore` 0.1.0 (this repo) |
| model | Qwen3-VL-4B-Instruct, BF16; 36 layers, 8 KV heads, head dim 128, so 144 KiB of K+V per token |
| engine | `AsyncOmni` with `enforce_eager=True` and no prefix caching. The LoRe engine (`LoReOmniEngine`, `LoReARWorker`) runs unchunked prefill at `gpu_memory_utilization=0.45`. The stock engine runs the default vLLM-Omni AR worker with chunked prefill (8192-token chunks). |
| run date | 2026-12-07 (UTC), all runs sequential, one engine on the GPU at a time |

### Common protocol

* Frames are sampled at **0.5 FPS**: the first decoded frame at or after every 2 s, with its real PTS.
* Frames are fitted once with the serving layer's `FrameFitter` for `max_page_tokens=96`. All
  streams here come out at **224×384**: 84 vision tokens per 2-frame unit, plus vision markers and the
  Qwen3-VL timestamp, which averages about 94 tokens per unit.
* One unit (two frames) covers **4 s of video**, so the real-time ingest budget is **4,000 ms per
  unit**.
* Every system sees byte-identical frames, cached once as `.npz` files.
* LoRe settings: K8/V16, τ=0.08, τ_Δ=0.10, `top_k=32`, archive on CPU.
* `exact_archive` uses ReKV mean-key retrieval. `lore` uses calibrated patch-level retrieval.
* Decoding is greedy.

### Reproduction

```bash
# on the GPU host, from the repo root (venv: vllm 0.34.0 + vllm-omni 0.34.0 + this package, editable)
VENV=~/Data/Environments/vllm-omni-lore bash benchmarks/run_all.sh all   # ~60 min end to end
# or piecewise:
python benchmarks/bench_endurance.py --system {window_only,exact_archive,lore} --source {ego,movie}
python benchmarks/bench_endurance.py --system stock --source ego --gpu-share {0.45,0.9}
python benchmarks/bench_streamingbench.py --select        # writes streamingbench_selection.json
python benchmarks/bench_streamingbench.py --condition {stock_recent,window_only,exact_archive,lore}
python benchmarks/plot_results.py                          # figures + summary.json + tables.md
```

Engine logs go to `~/Data/Cache/lore_bench/logs/` and frame caches to `~/Data/Cache/lore_bench/`.

## Benchmark A: 1-hour streaming endurance and memory scaling

**Stream.** No RVS-Movie array is an hour long. The longest is `tt0499549` at 2,724 s, sampled at 1 FPS.
The 60-minute endurance stream is therefore the RVS-Ego (Ego4D) recording `9198b9a4-8d8f-4ba6-9924-4c86982d890a`:
one continuous 3,600.0 s capture at 1080p30, giving 1,800 frames and **900 units**. Questions are the
dataset's own open-ended RVS questions, asked at minutes 5, 10, 20, 30, 40, 50 and 60. For contrast
in shot structure, the three LoRe-engine policies were also run on the whole of `tt0499549`
(45.4 min, 1,362 frames, 681 units).

**Systems.**

* `window_only`, `exact_archive` and `lore` each stream the whole video through one `LoReOmniEngine`
  session with `window_pages=16` (64 s of exact GPU window).
* `stock` is a stock `AsyncOmni` serving the raw growing context. For each probe duration it sends
  one request holding every unit seen so far, as separate 2-frame video items. This is token for token
  the context LoRe commits.
* `max_model_len=-1` lets vLLM auto-fit the longest context its KV pool can hold.
* The stock probe ran at two GPU shares: 0.45, the same share as the LoRe engine, and 0.90.

![Figure A: memory scaling over the 1-hour stream](memory_scaling_1h.png)

### Memory and ingest at the end of the stream (exact `MemoryLedger`, physical bytes)

| system | GPU | host RAM | total | archive | vs raw bf16 KV of archived units | ingest p50 / p95 / max per unit | effective ingest rate |
|---|---|---|---|---|---|---|---|
| stock vLLM-Omni, 0.90 share, 60-min context | **11.71 GiB** KV (85,239 tokens) | 0 | 11.71 GiB | (none) | 1× (it *is* the raw KV) | re-prefills everything per question | (n/a) |
| `exact_archive` | 216 MiB | **12,413 MiB** | 12.33 GiB | 12,247 MiB | 0.96× | 63 / 87 / 649 ms | 26.3 frames/s |
| `lore` | 288 MiB | **1,988 MiB** | **2.22 GiB** | **1,955 MiB** | **6.02×** | 483 / 525 / 628 ms | 5.2 frames/s |
| `window_only` | 216 MiB | 0 | 0.21 GiB | 0 (884 units dropped) | (n/a) | 60 / 61 / 118 ms | 33.2 frames/s |

* **LoRe's archive is 6.26× smaller than `exact_archive`'s** (1,955 MiB vs 12,247 MiB) after a full
  hour, and its total footprint is 5.55× smaller.
* `exact_archive` grows the host footprint linearly, by 12.1 GiB per hour of 0.5-FPS video. During
  that run, host `MemAvailable` fell to 9.25 GiB of 30.5 GiB.
* LoRe's archive breaks down as: coordinates 1,119 MiB, sparse key residuals 376, retrieval
  metadata 319, shot-shared bases 140, page metadata 2. On top of the archive it holds 72 MiB of
  FP64 `R_S` state and 33 MiB of reserved arena rows.
* `exact_archive` comes out at 0.96× rather than 1×: it stores every unit in a 96-token slot
  (average unit ≈94 tokens) and keeps 311 MiB of retrieval statistics.
* GPU usage is flat for all three LoRe-engine policies: the 16-slot window is 216 MiB. LoRe adds the
  open segment's QR state, for 288 MiB in total.

### Stock vLLM-Omni's context wall

The stock request grows by 1,409 tokens per minute of video, which is 198 MiB of KV per minute.

* **At 0.45 GPU share** (the LoRe engine's share), vLLM sizes the KV pool at 24,575 tokens and
  auto-fits `max_model_len` to 24,512.
  * The 15-min probe succeeds: 21,139 tokens, 2.90 GiB, TTFT 2.43 s.
  * **The 20-min probe is rejected**: `VLLMValidationError: The decoder prompt (length 28240) is
    longer than the maximum model length of 24512`. So are every later probe, up to 85,239 tokens
    at 60 min.
  * Wall (derived): 24,512 ÷ 1,409 tokens/min = **17.4 min**.
* **At 0.90 GPU share**, vLLM reports 17.5 GiB left for the KV cache: a 127,488-token pool and
  `max_model_len` 127,424.
  * The whole hour fits, at **11.71 GiB of GPU KV** for a single session.
  * **Time to first token grows linearly** because every question re-prefills the whole history:

| minute | 1 | 5–6* | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|
| prompt tokens | 1,412 | 8,448 | 14,089 | 28,240 | 42,489 | 56,738 | 70,989 | 85,239 |
| stock TTFT (s) | 0.14 | 0.72 | 1.31 | 3.79 | 7.42 | 11.81 | 16.97 | **22.96** |
| LoRe TTFT (s) | (n/a) | 0.18 | 0.18 | 0.26 | 0.33 | 0.38 | 0.45 | **0.49** |

\*The stock probe is at 6 min, the LoRe checkpoint at 5 min.

* Derived from the same slope: the 0.90-share pool would be exhausted at **89.7 min**. That is beyond
  this stream, so it is not measured.
* vLLM-Omni's own WebSocket video endpoint is bounded much earlier. `StreamingVideoSessionConfig`
  keeps `max_frames=50` (at most 256) and samples `num_frames=4` (at most 128) per query, dropping
  the oldest frames first. At 0.5 FPS that is 100 s of default history and at most 512 s.

### Query latency over the hour

Worker phases are CUDA-event times; TTFT is measured at the client. The full tables, including
`window_only`, are in `tables.md`.

| minute | archived candidates | `lore` retrieval / reconstruction / attention (ms) | `lore` TTFT | `exact_archive` retrieval / reconstruction / attention (ms) | `exact_archive` TTFT |
|---|---|---|---|---|---|
| 5 | 59 | 45.5 / 60.0 / 28.7 | 0.180 s | 71.7 / 66.3 / 32.1 | 0.216 s |
| 10 | 134 | 32.5 / 77.6 / 28.6 | 0.184 s | 9.0 / 80.1 / 29.2 | 0.164 s |
| 20 | 284 | 86.3 / 98.4 / 28.7 | 0.259 s | 10.9 / 94.3 / 29.3 | 0.181 s |
| 30 | 434 | 140.6 / 109.7 / 28.8 | 0.325 s | 22.7 / 142.6 / 36.3 | 0.262 s |
| 40 | 584 | 181.1 / 120.6 / 28.7 | 0.376 s | 15.5 / 110.9 / 28.8 | 0.202 s |
| 50 | 734 | 242.7 / 131.8 / 28.9 | 0.450 s | 29.1 / 148.1 / 35.9 | 0.272 s |
| 60 | 884 | **276.6** / 136.6 / 28.9 | **0.488 s** | 21.3 / 129.0 / 28.9 | 0.226 s |

* `window_only` answers in a flat 0.08 s TTFT, but it has nothing older than 64 s to attend to.
* The bounded parts stay bounded. Attention is about 29 ms for every policy (32 retrieved units +
  16 window units per layer). Reconstruction of 32 units per layer is a similar 60–150 ms for LoRe
  and for the uncompressed archive.

![Figure C: query latency over the hour and LoRe segmentation](endurance_latency_and_shots.png)

### Online shot-shared segmentation

| stream | units | segments | median / mean segment (units) | cut reasons | compression vs raw | archive vs `exact_archive` |
|---|---|---|---|---|---|---|
| RVS-Ego 60 min (continuous egocentric) | 900 | 84 | 11 / 10.7 | 55 excess distortion, 28 window-eviction boundary | 6.02× | 6.26× smaller |
| RVS-Movie `tt0499549` 45.4 min (edited film) | 681 | 133 | 4 / 5.1 | 131 excess distortion, 1 window-eviction boundary | 5.59× | 5.83× smaller |

* The error-bounded segmenter responds to content. The edited movie's frequent cuts produce short
  segments, almost all closed by excess distortion. The continuous egocentric stream produces longer
  ones; 33% of them reach 16 units.
* **Segment length is capped at `window_pages`.** A segment is sealed before the window would evict
  one of its pages (`window_eviction_boundary`), so with a 16-unit window no segment exceeds 64 s of
  video.
* More segments mean more shared bases, which is why the movie compresses slightly less (5.59× vs
  6.02×).
* The movie run also keeps 341 MiB of sealed-segment FP64 `R_S` state awaiting first eviction. That
  memory is counted in host RAM (1,884 MiB) but not in the 1,581 MiB archive.

## Benchmark B: StreamingBench real-time visual understanding (18 videos, 90 questions)

**Selection.** The selection is deterministic and recorded in `streamingbench_selection.json`:

* Videos with at least 3 `Prior` questions whose last question is at least 180 s into the video,
  ranked by (Prior count desc, last-question time desc, sample id). 25 videos qualify.
* The top 17 are taken, plus `sample_203` for continuity with Stage 2: samples 42, 245, 472, 482,
  162, 199, 449, 190, 109, 107, 197, 437, 227, 322, 241, 248, 490, 203.
* That gives **90 multiple-choice questions (59 Prior, 31 Concurrent)** over 10,680 s of streamed video.

**Protocol.**

* A question at `time_stamp` t sees every frame with PTS < t, at 0.5 FPS, 224×384.
* Decoding is greedy with 16 tokens. The answer is the first option letter, and all 360 outputs parsed.
* The window is `window_pages=12` (48 s), so 74 of the 90 questions (46 of them Prior) were asked
  after some of the video had already left the exact window.
* `stock_recent` is a stock `AsyncOmni` request carrying the latest 24 frames (12 units, 48 s) as
  one video, the bounded frame-buffer baseline of vLLM-Omni's streaming endpoint.

![Figure B: StreamingBench comparison](streamingbench_comparison.png)

| condition | overall | Prior (59) | Concurrent (31) | mean archive / video | ratio vs raw | ratio vs `exact_archive` | segments / video | ingest per unit | ingest rate | mean TTFT | worker retrieval / reconstruction / attention / prefill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `stock_recent` | 76.7% (69) | 74.6% (44) | 80.6% (25) | (none) | (n/a) | (n/a) | (n/a) | (n/a) | (n/a) | 99 ms | (n/a) |
| `window_only` | 73.3% (66) | 72.9% (43) | 74.2% (23) | 0 | (n/a) | (n/a) | (n/a) | 61 ms | 33.0 frames/s | 86 ms | 0.1 / 8.4 / 24.1 / 51.0 ms |
| `exact_archive` | 76.7% (69) | 74.6% (44) | 80.6% (25) | 1,887 MiB | 0.95× | 1× | (n/a) | 63 ms | 32.0 frames/s | 142 ms | 4.3 / 54.4 / 29.7 / 107.0 ms |
| `lore` | 75.6% (68) | 72.9% (43) | 80.6% (25) | **326 MiB** | **5.51×** | **5.79×** (per video 5.44–6.21×, median 5.80×) | 29.6 | 334 ms | 6.0 frames/s | 219 ms | 79.7 / 56.2 / 29.7 / 184.1 ms |

* Summed over the 18 videos, the archives hold 33,969 MiB (`exact_archive`) vs **5,872 MiB** (`lore`)
  for the same 2,668 units.
* LoRe's per-video ratio against raw ranges from 5.18× to 5.92×.

**Accuracy differences are not statistically meaningful at this sample size.**

* All four conditions land within 3 questions of each other (66–69 of 90).
* Every pair was compared with an exact two-sided McNemar test on the same 90 questions; full
  results are in `tables.md`. The p-values range from 0.45 to 1.00.
* `lore` and `exact_archive` give the same letter on **85 of 90** questions: 3 questions only exact
  gets right, 2 only LoRe gets right.
* `lore` vs `window_only`: 3 questions only LoRe gets right, 1 only window_only gets right (p = 0.62).
* On the 74 questions asked after history had been evicted, the counts are: `exact_archive` 56,
  `stock_recent` 56, `lore` 55, `window_only` 53.

What this run does show is that LoRe's compressed archive is a drop-in replacement for the exact
archive in answer quality on this subset. It does **not** show that archive retrieval beats a
recent-frames window on StreamingBench's real-time track with Qwen3-VL-4B. Many questions labelled
`Prior` in this track remain answerable from the most recent 48 s.

## Where LoRe wins, and what it costs

**Wins (measured).**

1. **Bounded GPU, compact host memory, full history.** After an hour LoRe holds every one of the 900
   units with 288 MiB of GPU memory and 1.94 GiB of host RAM.
   * Stock vLLM-Omni needs 11.71 GiB of GPU KV for the same history, and only when given 0.90 of the
     GPU. At the LoRe engine's 0.45 share it rejects the stream after 17.4 min.
   * `exact_archive` needs 12.12 GiB of host RAM.
2. **Answer latency that stays interactive.** At 60 min LoRe's TTFT is 0.49 s against 22.96 s for the
   stock growing-context request, 47× lower. It also reads only the archive: no history is
   re-prefilled per question.
3. **Same answers as the uncompressed archive at about 1/6 the bytes.** On StreamingBench, 85 of 90
   predictions match `exact_archive` at 5.79× less archive memory, and accuracy is within one
   question.

**Costs and trade-offs (measured).**

1. **Ingest is about 5–8× slower than `exact_archive`, but still well within real time.**
   * Over the hour, LoRe ingests at p50 483 ms per unit (p95 525, max 628) against 63 ms for
     `exact_archive`. The budget at 0.5 FPS is 4,000 ms per unit, so the worst unit leaves 6.4×
     headroom and the effective rate is 5.2 frames/s against the 0.5 needed.
   * The cost is not growing with the archive. It is bimodal: about 230 ms or about 490 ms per unit
     depending on the stretch of video.
   * The bimodality tracks the FP64 solver: 503 of 1,882 cuSOLVER `gesvda` solves fell back to CPU
     LAPACK. Across 60 windows of 15 units, median ingest correlates with the window's fallback
     count at Pearson r = 0.79. Windows with ≤5 fallbacks run at 229 ms per unit; windows with ≥8
     run at 492 ms.
   * The movie shows the same pattern (r = 0.79). This is a correlation, not a profiled
     attribution, but it identifies the FP64 SVD path on this consumer GPU as the first thing to
     optimize.
2. **Calibrated retrieval scales with archive size.**
   * Patch-level scoring touches every archived unit's statistics. LoRe's retrieval time grows from
     45 ms (59 candidates) to 277 ms (884 candidates). ReKV mean-key scoring over the exact archive
     stays at 9–30 ms after the first query (72 ms at 5 min).
   * On StreamingBench this makes LoRe's mean TTFT 219 ms, against 142 ms for `exact_archive` and
     86–99 ms for the windows.
   * For hour-long streams, a coarse-to-fine step (mean-key prefilter, then patch rescoring) is the
     natural next optimization. It was not measured here.
3. **Fixed-slot padding and metadata limit the ratio.**
   * Ratios are against the unpadded raw KV of the archived units. Units average about 94 tokens in
     96-token slots, so `exact_archive` itself is 0.95–0.96×.
   * LoRe's ratio of 5.5–6.0× (vs K8/V16's nominal per-token reduction) is held down by sparse key
     residuals (19% of the LoRe archive), retrieval metadata (16%) and bases (7%).
4. **Segment length is capped by the window.** No segment can outlive the 16-unit window it was
   opened in. On long static shots the cap, not the content, ends 33% of the ego stream's segments
   (28 of the 84 cuts are window-eviction boundaries).

## Files

| file | content |
|---|---|
| `endurance_ego_{window_only,exact_archive,lore}.json` | 60-min stream: ledger timeline every 15 units (30 s), every per-unit ingest latency, queries with receipts, final ledger, segments |
| `endurance_ego_stock_{45,90}.json` | stock growing-context probes: prompt tokens, KV bytes, TTFT, failures (verbatim errors), vLLM's KV pool / `max_model_len` log lines |
| `endurance_movie_{window_only,exact_archive,lore}.json` | the same for RVS-Movie `tt0499549` (45.4 min) |
| `streamingbench_selection.json` | the deterministic video subset and its rule |
| `streamingbench_{stock_recent,window_only,exact_archive,lore}.json` | per-question records (id, clue type, ground truth, predicted letter, raw output, receipt summary) and per-video ledgers |
| `summary.json`, `tables.md` | aggregates and every table above, regenerated by `plot_results.py` |
| `memory_scaling_1h.png`, `endurance_latency_and_shots.png`, `streamingbench_comparison.png` | figures (220 dpi) |
