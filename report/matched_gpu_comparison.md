GPU A: Apple M5 Pro (mlx). GPU B: NVIDIA GeForce RTX 4060 Laptop GPU (cuda).

| Model | Recipe | Prompt | GPU A TTFT (ms) | GPU B TTFT (ms) | GPU A tok/s | GPU B tok/s | GPU A speedup vs BF16 | GPU B speedup vs BF16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen | bf16 | 512 | 70.9 | 87.9 | 70.8 | 58.3 | 1.00× | 1.00× |
| qwen | bf16 | 4096 | 502.9 | 705.8 | 68.5 | 44.0 | 1.00× | 1.00× |
| qwen | symmetric-int4-g128 | 512 | 63.4 | 116.8 | 146.1 | 34.8 | 2.06× | 0.60× |
| qwen | symmetric-int4-g128 | 4096 | 496.8 | 968.8 | 134.7 | 34.7 | 1.97× | 0.79× |
| qwen | calibrated-int4-g32 | 512 | 64.9 | 305.9 | 138.8 | 34.3 | 1.96× | 0.59× |
| qwen | calibrated-int4-g32 | 4096 | 501.5 | 2404.8 | 131.6 | 34.0 | 1.92× | 0.77× |
| smol | bf16 | 512 | 10.3 | 32.5 | 374.3 | 60.1 | 1.00× | 1.00× |
| smol | bf16 | 4096 | 71.5 | 135.6 | 320.2 | 62.4 | 1.00× | 1.00× |
| smol | symmetric-int4-g128 | 512 | 12.9 | 54.5 | 374.9 | 36.2 | 1.00× | 0.60× |
| smol | symmetric-int4-g128 | 4096 | 83.0 | 191.0 | 335.8 | 34.6 | 1.05× | 0.56× |

| Model | Recipe | GPU A perplexity | GPU B perplexity | GPU A PPL Δ vs BF16 | GPU B PPL Δ vs BF16 | GPU A weight GiB | GPU B weight GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen | bf16 | 8.114 | 8.113 | +0.00% | +0.00% | 2.875 | 2.875 |
| qwen | symmetric-int4-g128 | 9.471 | 9.482 | +16.71% | +16.88% | 1.083 | 1.083 |
| qwen | calibrated-int4-g32 | 8.452 | 8.444 | +4.16% | +4.08% | 1.121 | 1.121 |
| smol | bf16 | 12.800 | 12.809 | +0.00% | +0.00% | 0.251 | 0.251 |
| smol | symmetric-int4-g128 | 19.629 | 19.630 | +53.35% | +53.24% | 0.110 | 0.110 |
