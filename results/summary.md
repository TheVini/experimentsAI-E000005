| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| adamw | 10 | 1.68 ± 0.08 | [1.62, 1.73] | 16 | 0 | 1.63 / 2.05 |
| lion | 10 | 1.74 ± 0.12 | [1.66, 1.82] | 24 | 0 | 1.79 / 2.45 |
| muon | 10 | 1.58 ± 0.01 | [1.58, 1.59] | 45 | 0 | 1.51 / 1.62 |
| muon_ns1 | 10 | 1.65 ± 0.01 | [1.64, 1.65] | 26 | 0 | 1.73 / 1.96 |

Difference vs `adamw` (nats per character; Welch; Holm over 3 comparisons; TOST margin ±0.02 nats)

| Arm | Δ loss (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| lion | +0.06 | [-0.03, +0.16] | +0.63 | 0.1789 | 0.3577 | 0.8231 | no |
| muon | -0.09 | [-0.15, -0.04] | -1.67 | 0.0044 | 0.0132 | 0.9921 | no |
| muon_ns1 | -0.03 | [-0.09, +0.02] | -0.58 | 0.2287 | 0.3577 | 0.6834 | no |
