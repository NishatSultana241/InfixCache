Repair-mechanism cost per request, MuSiQue, mixed layout, shuffled order, N=128 C=16, GPU 1.

## Llama-3-8B-Instruct

InfixCache arm best: recompute 54.4% of reused tokens, TTFT 0.251 s (wave 2)

| Section | ms/req |
|---|---|
| cache.insert_finished | 0.516 |
| cache.insert_unfinished | 0.602 |
| cache.match_prefix | 0.133 |
| splice.find_gaps | 0.945 |
| splice.fold | 0.250 |
| splice.score_partition | 0.227 |
| splice.walk_plan | 0.047 |
| **hot path total** | **2.719** |

EPIC full prefill: 78.09 ms/req, 80.3 us/token

| EPIC arm | fwd tokens/req | plan ms | install ms (H2D+gather) | select ms | fused prefill ms | fused excess ms | mechanism total ms | TTFT s (wave 2) |
|---|---|---|---|---|---|---|---|---|
| kvlinktok-2 | 56 | 0.011 | 5.82 | - | 48.90 | 44.42 | 50.25 | 0.434 |
| kvlinktok-16 | 184 | 0.029 | 5.61 | - | 51.95 | 37.15 | 42.80 | 0.451 |
| kvlink-15 | 182 | 0.030 | 5.52 | - | 52.53 | 37.93 | 43.47 | 0.460 |
| cacheblend-15 | 177 | 0.001 | 5.45 | 4.86 | 47.95 | 33.72 | 39.17 | 0.261 |

## Mistral-7B-Instruct-v0.3

InfixCache arm best: recompute 52.4% of reused tokens, TTFT 0.390 s (wave 2)

| Section | ms/req |
|---|---|
| cache.insert_finished | 0.641 |
| cache.insert_unfinished | 0.719 |
| cache.match_prefix | 0.133 |
| splice.find_gaps | 1.398 |
| splice.fold | 0.172 |
| splice.score_partition | 0.258 |
| splice.walk_plan | 0.047 |
| **hot path total** | **3.367** |

EPIC full prefill: 89.81 ms/req, 79.4 us/token

| EPIC arm | fwd tokens/req | plan ms | install ms (H2D+gather) | select ms | fused prefill ms | fused excess ms | mechanism total ms | TTFT s (wave 2) |
|---|---|---|---|---|---|---|---|---|
| kvlinktok-2 | 64 | 0.016 | 6.38 | - | 54.67 | 49.57 | 55.97 | 0.169 |
| kvlinktok-16 | 193 | 0.023 | 6.38 | - | 47.38 | 32.08 | 38.49 | 0.134 |
| kvlink-15 | 213 | 0.026 | 6.35 | - | 45.80 | 28.90 | 35.28 | 0.124 |
| cacheblend-15 | 208 | 0.001 | 6.38 | 5.67 | 57.43 | 40.91 | 47.29 | 0.152 |

