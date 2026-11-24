| Model | System | F1 (wave 2) | TTFT mean (wave 2) | n |
|---|---|---|---|---|
| Llama-3.1-8B | Full recompute | 0.458 | 0.294 s | 96 |
| Llama-3.1-8B | SGLang Radix | 0.465 | 0.270 s | 96 |
| Llama-3.1-8B | vLLM APC | 0.452 | 0.298 s | 96 |
| Llama-3.1-8B | CacheBlend 15% | 0.262 | 2.540 s | 96 |
| Llama-3.1-8B | EPIC LegoLink 15% | 0.282 | 0.417 s | 96 |
| Llama-3.1-8B | InfixCache | 0.451 | 0.232 s | 96 |
| Qwen2.5-7B YaRN ×4 | Full recompute | 0.424 | 0.277 s | 96 |
| Qwen2.5-7B YaRN ×4 | SGLang Radix | 0.422 | 0.302 s | 96 |
| Qwen2.5-7B YaRN ×4 | vLLM APC | 0.421 | 0.264 s | 96 |
| Qwen2.5-7B YaRN ×4 | CacheBlend 15% | 0.194 | 0.795 s | 96 |
| Qwen2.5-7B YaRN ×4 | InfixCache | 0.402 | 0.215 s | 96 |
wrote /workspace/InfixCache/benchmark/agentic/results/rope/e2e/q5_scaled_rope_all.pdf
