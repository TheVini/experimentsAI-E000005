# E000005 — Muon vs AdamW vs Lion on a small character-level transformer (Tiny Shakespeare)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000005 |
| Techniques | Muon optimizer, Lion optimizer, AdamW, small transformer |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + Muon: -0.094 nats/char vs AdamW at equal steps, 7x lower seed std; Muon variance far lower / − Muon 2.8x slower per run (unfused); Lion not better than AdamW and unstable; Tiny scale, equal steps not equal wall-clock |
| Potential benefits | Cheap small-scale check of optimizer claims; evidence that Lion needs careful tuning |
| Processing time | 00:30:41 |
| Conclusion | Muon beats tuned AdamW by 0.094 nats/char at equal steps (0.84M GPT); Lion inconclusive |
| Concluded on | 2026-12-19 |
| Fields that may benefit | language model training, optimization |
| Relevance at conclusion | 2.43 |
| Relevance at last commit | 2.53 |
| DOI (Zenodo) | [10.5281/zenodo.25572957](https://doi.org/10.5281/zenodo.25572957) (all versions); v1.0.0: [10.5281/zenodo.25572958](https://doi.org/10.5281/zenodo.25572958) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000005](https://huggingface.co/datasets/Vigomba/experimentsAI-E000005) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 2.43 · ERS at last commit: 2.53 · Total processing time: 0.5 h (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Muon (orthogonalized momentum for matrix parameters) and Lion (sign of interpolated momentum) are proposed as faster or better optimizers than AdamW. Independent
large-scale benchmarks report that speedups over a well-tuned AdamW are small and that unequal tuning explains many claimed gains (see References). This experiment
runs a **small-scale, fully tuned, 10-seed comparison** on a 0.84M-parameter character-level GPT at **equal step count** and **equal tuning budget**.

- **H1:** the mean test loss (nats per character) of Muon, and of Lion, differs from AdamW's by at least **0.02 nats** (two-sided; ≈ 1.3% of the expected loss of ≈ 1.5).
- **H0 (equivalence version):** a difference beyond ±0.02 nats is rejected only if TOST at α = 0.05 shows the true difference lies within ±0.02 nats; otherwise "inconclusive".
- **Ablation A1:** `muon_ns1` (1 Newton-Schulz step instead of 5) is in the same confirmatory family (3 comparisons vs AdamW).
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000005 pre-registration`, before any tuning or final run (a 100-step smoke test per arm may precede it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, character vocabulary (65), downloaded on first use by `src/data.py` from
`raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` (about 1.1 MB). Contiguous split 90% train / 5% validation / 5% test.
Validation is used only for tuning, the test split only in final runs. Loss is cross-entropy in nats/character over non-overlapping windows of 128 characters covering the split.

### 2.2 Model
GPT, pre-LayerNorm: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied embedding and output head, no biases in linear layers, ≈ 0.84M parameters, normal(0, 0.02) init.
Identical for all arms; only the optimizer differs.

### 2.3 Optimizers (arms)
| Arm | Matrix weights of the 4 blocks (16 matrices) | Embeddings, positional embeddings, LayerNorm, output head |
|---|---|---|
| `adamw` (baseline) | AdamW (β₁ = 0.9, β₂ tuned), decoupled weight decay tuned | AdamW, no weight decay, same lr |
| `lion` | Lion (β₁ = 0.9, β₂ tuned), decoupled weight decay tuned | Lion, no weight decay, same lr |
| `muon` | Muon: Nesterov momentum 0.95, 5 Newton-Schulz steps (quintic, coefficients 3.4445 / −4.7750 / 2.0315), update scaled by max(1, rows/cols)^½, decoupled weight decay tuned | AdamW (β = (0.9, 0.95)), no decay, separate tuned lr |
| `muon_ns1` (A1) | same with 1 Newton-Schulz step | same |

Schedule for all arms: linear warm-up over 5% of steps, then cosine decay to 10% of the peak learning rate. Batch 64 × 128 characters, bf16 autocast.
**Equal budget:** every arm trains for the same number of steps and gets 12 random-search trials with 3 tuned hyperparameters (AdamW/Lion: lr, weight decay, β₂; Muon: matrix lr, weight decay, auxiliary AdamW lr).
Learning-rate ranges are centred (log scale) on each optimizer's usual value, a factor 10 either side (`configs/search_space.yaml`). Trial *i* uses the same quantile draws in every arm. Tuning: 750 steps, one seed (1000), selection by validation loss; final runs: 1 500 steps.
**What is not matched:** wall-clock time. Muon's orthogonalization costs extra per step; seconds per run are reported for every arm as a secondary result.

### 2.4 Metrics
**Primary (one):** test loss in nats/character after the last step (no early stopping, no checkpoint selection). **Secondary:** seconds per run, divergence count, tuning spread, validation loss at the end of tuning.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds (0-9) per arm with the best configuration → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; all runs are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `adamw`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons** (`lion`, `muon`, `muon_ns1` vs `adamw`), Holm-corrected at α = 0.05; TOST margin ±0.02 nats for each.
Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 nats → difference; TOST significant → equivalent; neither → inconclusive. Muon vs Lion and anything else are exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000005-muon-adamw-lion
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. Test loss after the last of 1 500 steps, 10 seeds per arm, best configuration per arm from 12 tuning trials.
(The analysis script first crashed on a typo introduced by a bulk text replacement while adapting it from E000004; fixed and re-run on the same result files.)

### 3.1 Main result

| Arm | n | Test loss mean ± std (nats/char) | Median | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|---|
| adamw (baseline) | 10 | 1.678 ± 0.079 | 1.653 | [1.62, 1.73] | 16 | 0 | 1.633 / 2.05 |
| lion | 10 | 1.740 ± 0.116 | 1.688 | [1.66, 1.82] | 24 | 0 | 1.788 / 2.45 |
| muon | 10 | 1.584 ± 0.011 | 1.585 | [1.58, 1.59] | 45 | 0 | 1.509 / 1.62 |
| muon_ns1 (A1) | 10 | 1.646 ± 0.009 | 1.647 | [1.64, 1.65] | 26 | 0 | 1.728 / 1.96 |

Difference vs `adamw` (nats/char; Welch; Holm over 3 comparisons; TOST margin ±0.02):

| Arm | Δ loss | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|
| muon | −0.094 | [−0.151, −0.037] | −1.67 | 0.0044 | 0.013 | 0.99 | **difference: Muon better** |
| lion | +0.062 | [−0.032, +0.156] | +0.63 | 0.18 | 0.36 | 0.82 | inconclusive |
| muon_ns1 | −0.032 | [−0.089, +0.024] | −0.58 | 0.23 | 0.36 | 0.68 | inconclusive |

**Verdict under the pre-registered rules:** Muon (5 Newton-Schulz steps) reaches a 0.094-nat lower test loss than tuned AdamW at equal step count (Holm p = 0.013, |Δ| above the 0.02 margin). Lion and the 1-step Muon ablation are inconclusive.
Cost: Muon takes 2.8× the time per run of AdamW in this unfused implementation (45 s vs 16 s), so the comparison is at equal steps, **not** equal wall-clock.

### 3.2 Exploratory
- The AdamW mean is pulled up by one unstable seed (seed 1: 1.902; the other nine lie between 1.643 and 1.665, median 1.653). Lion has three such seeds (1.885-1.933). Muon has no outliers (all seeds within 1.569-1.601). On medians the gap is about 0.07 nats (1.585 vs 1.653), and no outlier-free statistic was pre-registered, so the pre-registered mean-based result stands.
- The tuned AdamW and Lion learning rates (0.0085 and 4.9e−4) sit in the upper part of their ranges, which is where runs became unstable: 0 of 12 AdamW trials, 6 of 12 Lion trials and 1 of 12 `muon_ns1` trials ended above 2.5 nats at tuning time, against 0 for Muon.
- Muon's tuned matrix learning rate was 0.033 with auxiliary AdamW rate 0.0029; the 1-step ablation (same configuration) loses about two thirds of the gain, so the orthogonalization quality matters (tuned independently, `muon_ns1` selected the same draw).

### 3.3 Negative and unexpected findings
- Lion did not beat AdamW; on mean it is slightly worse and noisier, at 1.5× the time per run (unfused Python loop over parameters).
- Muon's much lower seed variance (std 0.011 vs 0.079) is as notable as its mean gain.

### 3.4 Threats to validity
1. **Tiny scale:** 0.84M parameters, 1 500 steps (≈ 12 M tokens, ~11 epochs of the 1.1 M-character corpus), character-level. The literature finds Muon's advantage shrinks with scale and at equal wall-clock [1, 2]; nothing here transfers to billion-parameter training.
2. **Equal steps, not equal time:** Muon is 2.8× slower per run here; a wall-clock-matched comparison could reverse the verdict.
3. **Tuning:** 12 random trials, single tuning seed and 750 tuning steps (final runs use 1 500, with the same learning-rate schedule shape). AdamW's and Lion's best learning rates lie near the unstable region and the AdamW baseline might gain from a narrower range, longer tuning or gradient clipping (not used for any arm). Muon has a second tuned optimizer (auxiliary AdamW), i.e. effectively one more hyperparameter group, though all arms had three tuned hyperparameters.
4. Embeddings and output head use AdamW in the Muon arm (the usual recipe) but share the main optimizer in the other arms.
5. Test loss is on a 5% contiguous split of one corpus (about 56 k characters, 435 windows); validation loss was lower than test loss for Muon (1.51 vs 1.58), so the test split is harder than the validation split.
6. Dropout 0.1 and bf16 autocast were fixed for all arms. Not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-013 (positive for Muon):** Muon vs AdamW, 0.84M-parameter char-level GPT, equal steps and tuning budget: Δ test loss = −0.094 nats/char (95% CI [−0.151, −0.037], n = 10 seeds per arm, d = −1.67, Holm p = 0.013); 2.8× slower per run.
- **F-014 (null/inconclusive):** Lion vs AdamW: Δ = +0.062 (95% CI [−0.032, +0.156], d = +0.63, Holm p = 0.36, TOST ±0.02 p = 0.82); 6 of 12 Lion tuning trials unstable.
- **F-015 (ablation):** Muon with 1 Newton-Schulz step vs AdamW: Δ = −0.032 (95% CI [−0.089, +0.024], Holm p = 0.36): inconclusive; most of Muon's gain needs the full 5-step orthogonalization.

## 4. Paper draft

**Abstract.** Claims that Muon and Lion beat AdamW often rest on lightly tuned baselines. We compare all three on a 0.84M-parameter character-level transformer (Tiny Shakespeare) at equal step count and equal tuning budget (12 random-search trials, 3 hyperparameters each), with 10 seeds and pre-registered Welch/Holm/TOST tests. Muon lowers test loss by 0.094 nats/char (95% CI 0.037 to 0.151; 1.584 vs 1.678) and is far more stable across seeds (std 0.011 vs 0.079), at 2.8× the compute time per run in our implementation. Lion is not better than AdamW (+0.062, inconclusive). Cutting Muon to one Newton-Schulz step loses most of the gain. The result is a small-scale, equal-step finding; wall-clock-matched and larger-scale comparisons reportedly reduce or remove Muon's edge [1, 2].

**Introduction.** Muon orthogonalizes the momentum update of each weight matrix; Lion uses only its sign [3]. Benchmarks with careful tuning report modest speedups over AdamW [1, 2, 4]. We add a small, fully reproducible, many-seed data point.

**Related work.** [1] (11 optimizers, scales to 1.2B parameters, speedups at most 1.4× and shrinking with scale); [2] (paired data-, time- and tuning-budget benchmark of small LMs); [3] Lion; [4] large-scale optimizer benchmarking; recent Muon analyses [5, 6].

**Methods / Results.** See sections 2-3.

**Discussion.** The seed-variance gap suggests Muon's updates are better conditioned for this model than AdamW at the learning rates that tuning prefers. We did not test mechanisms. AdamW's extra tuning-time instability (one outlier seed at its best learning rate) is a baseline-robustness effect, not a failure of the method.

**Conclusion.** At 0.84M parameters and equal steps Muon wins clearly and Lion does not; whether this survives wall-clock matching and scale is outside this experiment. Next steps: wall-clock-matched comparison, gradient clipping and wider AdamW ranges, 10-100× larger models.

## 5. Relevance score

Both dates: 2026-12-19. ERS = **2.43** (N 1.0, E 3.5, R 2.5, TRL 3 → T 1.25, A 2, C 5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Muon/AdamW/Lion benchmarks with tuning and many seeds already exist [1, 2, 4]; this is a small-scale replication with a pre-registered protocol. 3 web queries, abstract-level reading. |
| E evidence | 3.5 | 10 seeds, Holm-significant effect with d = −1.67 for Muon; but tiny scale, equal steps only, an outlier seed in the baseline and near-boundary tuned learning rates. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, public dataset downloaded by script, logs; not run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 2 | Result at this scale is weakly informative for practitioners; useful as a cheap sanity check and as evidence that Lion needs care. |
| C timeliness | 5 | Optimizer choice for LM training, Muon in particular, is among the hottest current topics. |

Search queries: "Muon optimizer vs AdamW small transformer language model comparison tuned baselines"; "Lion optimizer symbolic discovery evolved sign momentum vs AdamW tuning"; "Fantastic pretraining optimizers and where to find them benchmark hyperparameter tuning".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. Wen, Hall, Ma, Liang, *Fantastic Pretraining Optimizers and Where to Find Them*, arXiv:2509.02046 — tuned-baseline benchmark; speedups over AdamW at most 1.4× and about 1.1× at 1.2B parameters.
2. *When Does Muon Actually Win? A Paired Data-, Time-, and Tuning-Budget Benchmark*, NeurIPS 2026 — small LMs (17.7M and 33.6M): Muon better per data, AdamW ahead at equal wall-clock by 3.4-7% (as reported in its abstract; not verified further).
3. Chen et al., *Symbolic Discovery of Optimization Algorithms* (Lion), arXiv:2302.06675.
4. *Benchmarking Optimizers for Large Language Model Pretraining*, arXiv:2509.01440.
5. *Muon: Training and Trade-offs*, arXiv:2509.24406.
6. *Navigating the LLM Valley* (Muon-related analysis), arXiv:2605.09176 (title as seen in search results; not verified).
7. Jordan et al., Muon implementation and Newton-Schulz coefficients (blog and code, 2024) — background knowledge, not retrieved here.
8. A. Karpathy, char-rnn, Tiny Shakespeare dataset.
