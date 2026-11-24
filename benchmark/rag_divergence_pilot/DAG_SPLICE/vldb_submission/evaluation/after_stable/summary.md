# Evaluation: cached tokens, TTFT, E2E, task metric

Mixed layout (half own-text-first, half after), shuffled, N=128, wave 2 (96 requests), mean (min-max) over seeds. Cached = share of prompt tokens served from cache (SGLang best: prefix hits + reused infix spans). Script: run_eval.sh.

## Meta-Llama-3-8B-Instruct, musique (F1)

| C | Arm | seeds | cached | TTFT s | E2E s | metric | first | after |
|---|---|---|---|---|---|---|---|---|
