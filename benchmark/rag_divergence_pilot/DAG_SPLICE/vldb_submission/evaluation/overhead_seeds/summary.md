Two-turn LongBench 2wikimqa, Llama-3-8B, N=132 C=16, mean over seeds 0/4/7 (min-max in brackets).

| Arm | Lookup ms/req | Insert ms/req | Splice plan ms/req | Total ms/req | Peak cached tokens | Peak host RSS MB | Turn 1 TTFT s | Turn 2 TTFT s | Turn 1 F1 | Turn 2 F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| InfixCache (arm best) (3 seeds) | 1.3 [1.2-1.5] | 2.2 [2.0-2.4] | 1.1 [1.1-1.2] | 4.7 [4.4-5.0] | 252k | 6407 | 0.92 [0.70-1.06] | 0.11 [0.09-0.12] | 0.251 | 0.298 |
| InfixCache, no hang-borrowed (3 seeds) | 0.4 [0.4-0.5] | 2.2 [2.1-2.3] | 1.5 [1.5-1.5] | 4.2 [4.1-4.3] | 215k | 6417 | 1.40 [1.08-1.66] | 0.70 [0.64-0.74] | 0.274 | 0.302 |
| Content hash (3 seeds) | 0.4 [0.3-0.4] | 2.2 [2.2-2.2] | 2.0 [1.9-2.1] | 4.6 [4.5-4.6] | 239k | 6407 | 1.47 [1.28-1.60] | 0.60 [0.55-0.67] | 0.272 | 0.296 |
| Stock radix tree (3 seeds) | 0.6 [0.6-0.6] | 1.2 [1.1-1.3] | 0.0 [0.0-0.0] | 1.8 [1.7-1.9] | 454k | 6412 | 1.92 [1.64-2.23] | 0.07 [0.07-0.08] | 0.261 | 0.304 |
