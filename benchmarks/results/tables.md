### Endurance: RVS-Ego 60 min

| system | units | GPU (MiB) | host (MiB) | archive (MiB) | ratio vs raw | ingest p50 / p95 / max (ms) | worker ingest mean (ms) | effective FPS | segments |
|---|---|---|---|---|---|---|---|---|---|
| window_only | 900 | 216 | 0 | 0 | n/a | 60 / 61 / 118 | 47 | 33.2 | - |
| exact_archive | 900 | 216 | 12,413 | 12,247 | 0.96 | 63 / 87 / 649 | 61 | 26.3 | - |
| lore | 900 | 288 | 1,988 | 1,955 | 6.02 | 483 / 525 / 628 | 373 | 5.2 | 84 |

LoRe ingest vs. FP64 solver fallbacks (60 windows of 15 units): Pearson r = 0.79; median ingest 229 ms in 14 windows with <= 5 CPU fallbacks vs 492 ms in 35 windows with >= 8; p50 per 5 min: 228, 258, 228, 492, 488, 492, 492, 492, 331, 342, 493, 493

Stock vLLM-Omni @ gpu_memory_utilization 0.45: KV pool 24,575 tokens, max_model_len 24,512, 1409 tokens/min, context wall 17.4 min; first failed probe: 20

| minute | units | status | prompt tokens | KV (GiB) | TTFT (s) | latency (s) |
|---|---|---|---|---|---|---|
| 1 | 15 | ok | 1,412 | 0.19 | 0.15 | 0.58 |
| 2 | 30 | ok | 2,812 | 0.39 | 0.22 | 0.67 |
| 4 | 60 | ok | 5,632 | 0.77 | 0.48 | 0.94 |
| 6 | 90 | ok | 8,448 | 1.16 | 0.72 | 1.21 |
| 8 | 120 | ok | 11,268 | 1.55 | 0.99 | 1.49 |
| 10 | 150 | ok | 14,089 | 1.93 | 1.31 | 1.46 |
| 15 | 225 | ok | 21,139 | 2.90 | 2.43 | 3.00 |
| 20 | 300 | failed | n/a | n/a | n/a | n/a |
| 25 | 375 | failed | n/a | n/a | n/a | n/a |
| 30 | 450 | failed | n/a | n/a | n/a | n/a |
| 40 | 600 | failed | n/a | n/a | n/a | n/a |
| 50 | 750 | failed | n/a | n/a | n/a | n/a |
| 60 | 900 | failed | n/a | n/a | n/a | n/a |

Stock vLLM-Omni @ gpu_memory_utilization 0.9: KV pool 127,488 tokens, max_model_len 127,424, 1421 tokens/min, context wall 89.7 min; first failed probe: None

| minute | units | status | prompt tokens | KV (GiB) | TTFT (s) | latency (s) |
|---|---|---|---|---|---|---|
| 1 | 15 | ok | 1,412 | 0.19 | 0.14 | 0.58 |
| 2 | 30 | ok | 2,812 | 0.39 | 0.22 | 0.66 |
| 4 | 60 | ok | 5,632 | 0.77 | 0.48 | 0.94 |
| 6 | 90 | ok | 8,448 | 1.16 | 0.72 | 1.21 |
| 8 | 120 | ok | 11,268 | 1.55 | 1.00 | 1.50 |
| 10 | 150 | ok | 14,089 | 1.93 | 1.31 | 1.46 |
| 15 | 225 | ok | 21,139 | 2.90 | 2.43 | 3.00 |
| 20 | 300 | ok | 28,240 | 3.88 | 3.79 | 4.41 |
| 25 | 375 | ok | 35,364 | 4.86 | 5.64 | 6.31 |
| 30 | 450 | ok | 42,489 | 5.83 | 7.42 | 8.14 |
| 40 | 600 | ok | 56,738 | 7.79 | 11.81 | 12.63 |
| 50 | 750 | ok | 70,989 | 9.75 | 16.97 | 17.89 |
| 60 | 900 | ok | 85,239 | 11.71 | 22.96 | 23.97 |

Queries, lore:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 59 | 45.5 | 60.0 | 28.7 | 150.5 | 0.180 | 0.975 |
| 10 | 134 | 32.5 | 77.6 | 28.6 | 155.1 | 0.184 | 0.420 |
| 20 | 284 | 86.3 | 98.4 | 28.7 | 229.7 | 0.259 | 1.052 |
| 30 | 434 | 140.6 | 109.7 | 28.8 | 295.6 | 0.325 | 1.120 |
| 40 | 584 | 181.1 | 120.6 | 28.7 | 346.9 | 0.376 | 1.168 |
| 50 | 734 | 242.7 | 131.8 | 28.9 | 419.9 | 0.450 | 1.244 |
| 60 | 884 | 276.6 | 136.6 | 28.9 | 458.4 | 0.488 | 1.278 |

Queries, exact_archive:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 59 | 71.7 | 66.3 | 32.1 | 186.8 | 0.216 | 0.692 |
| 10 | 134 | 9.0 | 80.1 | 29.2 | 134.8 | 0.164 | 0.457 |
| 20 | 284 | 10.9 | 94.3 | 29.3 | 151.0 | 0.181 | 1.211 |
| 30 | 434 | 22.7 | 142.6 | 36.3 | 221.8 | 0.262 | 1.207 |
| 40 | 584 | 15.5 | 110.9 | 28.8 | 171.8 | 0.202 | 0.996 |
| 50 | 734 | 29.1 | 148.1 | 35.9 | 233.1 | 0.272 | 1.083 |
| 60 | 884 | 21.3 | 129.0 | 28.9 | 195.8 | 0.226 | 1.017 |

Queries, window_only:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 0 | 0.2 | 9.5 | 23.9 | 50.3 | 0.079 | 0.238 |
| 10 | 0 | 0.2 | 10.2 | 23.0 | 50.0 | 0.079 | 0.315 |
| 20 | 0 | 0.2 | 9.5 | 23.6 | 49.7 | 0.079 | 0.865 |
| 30 | 0 | 0.2 | 9.4 | 23.1 | 49.1 | 0.078 | 0.867 |
| 40 | 0 | 0.2 | 9.5 | 22.6 | 48.7 | 0.077 | 0.865 |
| 50 | 0 | 0.2 | 9.4 | 23.2 | 49.2 | 0.078 | 0.863 |
| 60 | 0 | 0.2 | 9.5 | 23.2 | 49.2 | 0.078 | 0.863 |

### Endurance: RVS-Movie tt0499549

| system | units | GPU (MiB) | host (MiB) | archive (MiB) | ratio vs raw | ingest p50 / p95 / max (ms) | worker ingest mean (ms) | effective FPS | segments |
|---|---|---|---|---|---|---|---|---|---|
| window_only | 681 | 216 | 0 | 0 | n/a | 61 / 62 / 122 | 47 | 32.7 | - |
| exact_archive | 681 | 216 | 9,310 | 9,213 | 0.96 | 63 / 67 / 399 | 56 | 28.5 | - |
| lore | 681 | 270 | 1,884 | 1,581 | 5.59 | 481 / 595 / 635 | 379 | 5.1 | 133 |

LoRe ingest vs. FP64 solver fallbacks (46 windows of 15 units): Pearson r = 0.79; median ingest 229 ms in 14 windows with <= 5 CPU fallbacks vs 490 ms in 24 windows with >= 8; p50 per 5 min: 257, 326, 228, 493, 486, 490, 492, 490, 361, 492

Queries, lore:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 59 | 34.9 | 62.3 | 28.9 | 143.6 | 0.173 | 0.974 |
| 10 | 134 | 36.3 | 80.2 | 28.8 | 162.7 | 0.192 | 0.987 |
| 20 | 284 | 69.4 | 115.5 | 28.8 | 230.1 | 0.260 | 1.060 |
| 30 | 434 | 141.6 | 110.4 | 28.8 | 297.3 | 0.327 | 1.127 |
| 40 | 584 | 194.0 | 128.1 | 28.8 | 367.2 | 0.396 | 1.194 |
| 46 | 665 | 222.6 | 132.8 | 29.0 | 400.9 | 0.431 | 1.231 |

Queries, exact_archive:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 59 | 71.2 | 65.1 | 32.2 | 186.3 | 0.217 | 1.020 |
| 10 | 134 | 32.3 | 78.4 | 29.6 | 157.9 | 0.188 | 0.989 |
| 20 | 284 | 40.6 | 105.8 | 35.6 | 201.8 | 0.241 | 1.174 |
| 30 | 434 | 13.3 | 98.3 | 29.0 | 157.1 | 0.187 | 0.990 |
| 40 | 584 | 16.0 | 110.2 | 29.0 | 171.6 | 0.202 | 1.006 |
| 46 | 665 | 17.0 | 128.1 | 29.0 | 190.6 | 0.221 | 1.025 |

Queries, window_only:

| minute | archived candidates | retrieval (ms) | reconstruction (ms) | attention (ms) | prefill (ms) | TTFT (s) | total (s) |
|---|---|---|---|---|---|---|---|
| 5 | 0 | 0.1 | 9.2 | 25.1 | 53.0 | 0.082 | 0.883 |
| 10 | 0 | 0.1 | 10.0 | 23.4 | 51.0 | 0.080 | 0.884 |
| 20 | 0 | 0.4 | 9.6 | 23.5 | 50.2 | 0.079 | 0.879 |
| 30 | 0 | 0.3 | 9.6 | 23.6 | 50.0 | 0.079 | 0.879 |
| 40 | 0 | 0.3 | 9.6 | 23.5 | 50.0 | 0.079 | 0.879 |
| 46 | 0 | 0.3 | 9.6 | 23.6 | 50.0 | 0.079 | 0.881 |

### StreamingBench

| condition | overall | Prior | Concurrent | unparsed | mean archive (MiB) | total KV (MiB) | ratio vs raw | ratio vs exact | segments/video | ingest ms/unit | eff. FPS | TTFT (ms) | retrieval / recon / attn / prefill (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock_recent | 76.7% (69/90) | 74.6% (44/59) | 80.6% (25/31) | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 99 | n/a |
| window_only | 73.3% (66/90) | 72.9% (43/59) | 74.2% (23/31) | 0 | 0.0 | 2,924 | n/a | n/a | 0.0 | 61 | 33.0 | 86 | 0.1 / 8.4 / 24.1 / 51.0 |
| exact_archive | 76.7% (69/90) | 74.6% (44/59) | 80.6% (25/31) | 0 | 1887.2 | 41,050 | 0.95 | n/a | 0.0 | 63 | 32.0 | 142 | 4.3 / 54.4 / 29.7 / 107.0 |
| lore | 75.6% (68/90) | 72.9% (43/59) | 80.6% (25/31) | 0 | 326.2 | 12,069 | 5.51 | 5.79 | 29.6 | 334 | 6.0 | 219 | 79.7 / 56.2 / 29.7 / 184.1 |

Paired comparisons (same 90 questions; exact two-sided McNemar test):

| pair | same prediction | only first correct | only second correct | p |
|---|---|---|---|---|
| stock_recent vs window_only | 81/90 | 5 | 2 | 0.45 |
| stock_recent vs exact_archive | 79/90 | 4 | 4 | 1.00 |
| stock_recent vs lore | 82/90 | 3 | 2 | 1.00 |
| window_only vs exact_archive | 79/90 | 3 | 6 | 0.51 |
| window_only vs lore | 84/90 | 1 | 3 | 0.62 |
| exact_archive vs lore | 85/90 | 3 | 2 | 1.00 |

Questions asked after some history had left the 12-unit window: 74 (46 Prior); correct: stock_recent 56/74, window_only 53/74, exact_archive 56/74, lore 55/74

Per video (correct / 5):

| sample | stock_recent | window_only | exact_archive | lore | LoRe archive (MiB) | exact archive (MiB) | LoRe segments |
|---|---|---|---|---|---|---|---|
| 42 | 2 | 3 | 2 | 2 | 196.1 | 1163.7 | 15 |
| 245 | 3 | 4 | 4 | 4 | 313.1 | 1759.4 | 34 |
| 472 | 5 | 5 | 4 | 5 | 283.4 | 1593.2 | 31 |
| 482 | 4 | 4 | 5 | 4 | 118.6 | 720.4 | 9 |
| 162 | 5 | 5 | 5 | 5 | 90.8 | 498.7 | 11 |
| 199 | 2 | 2 | 2 | 2 | 548.6 | 3200.2 | 47 |
| 449 | 4 | 3 | 3 | 3 | 506.6 | 3144.8 | 25 |
| 190 | 4 | 4 | 4 | 4 | 548.4 | 3131.0 | 52 |
| 109 | 3 | 3 | 2 | 3 | 443.3 | 2410.6 | 52 |
| 107 | 3 | 3 | 3 | 3 | 433.8 | 2369.0 | 51 |
| 197 | 4 | 3 | 5 | 4 | 394.5 | 2285.9 | 35 |
| 437 | 5 | 4 | 5 | 5 | 333.0 | 2064.2 | 17 |
| 227 | 5 | 4 | 5 | 5 | 343.7 | 2022.7 | 29 |
| 322 | 4 | 4 | 4 | 4 | 317.5 | 1925.7 | 21 |
| 241 | 4 | 4 | 4 | 4 | 336.6 | 1884.1 | 37 |
| 248 | 4 | 4 | 5 | 4 | 318.5 | 1773.3 | 37 |
| 490 | 5 | 5 | 5 | 5 | 293.1 | 1704.0 | 25 |
| 203 | 3 | 2 | 2 | 2 | 52.3 | 318.6 | 4 |
