# vLLM-Omni-LoRe

Native integration of **LoRe: Low-Rank KV Cache Compression and Retrieval in Shot-Shared Subspaces for Streaming Video Question-Answering** into **vLLM-Omni**.

## Status

* **Stage 1 (this release)** — `lore_omni`: a framework-agnostic, GPU-accelerated streaming KV memory engine implementing all three LoRe pillars, with a GPU test suite.
* **Stage 2** — vLLM / vLLM-Omni runtime integration (`lore_omni.plugin` is a no-op placeholder until then).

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
evict one of its pages; its shared bases are fitted from `R_S` on its first eviction, after which
`R_S` is released and each evicted page is projected straight from its window slot into the archive.

## Tests

```bash
pytest -v   # requires a CUDA GPU
```

GPU micro-benchmarks (ingestion, scoring, reconstruction latency, compression) are printed in the
pytest terminal summary.
