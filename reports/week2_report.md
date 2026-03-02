# Week 2 Report — Post-Training Mini-Stack (RM + DPO)

## Goal
Build a hiring-grade, reproducible post-training mini-stack:
**data → RM → DPO → evaluation → ablation**, and extract actionable conclusions.

Hardware: 6 × RTX 3090  
Training: DeepSpeed ZeRO-2, fp16, LoRA (PEFT)

---

## 1. Data & Preference Pair Mining

### Dataset
HelpSteer2 with fields:
`prompt`, `response`, `helpfulness`, `correctness`, `coherence`, `complexity`, `verbosity`.

### Composite score
Default composite score uses **quality3**:
\[
s = \text{mean}(\text{helpfulness}, \text{correctness}, \text{coherence})
\]

### Split (Leakage-resistant)
A deterministic **prompt-hash split** ensures the same prompt never appears in both train/val.

### Pair mining policies
- Exact tie: drop
- Near tie: drop if `|Δs| < 0.5`
- Length control: drop if `len_ratio > 3.0` (after discovering extreme outliers)

---

## 2. Reward Model (RM)

### Objective (weighted pairwise)
\[
\mathcal{L}_{RM} = -\log\sigma(r(x,y^+) - r(x,y^-))
\]
with optional sample weights.

### Result (val set)
- **pairwise_acc = 0.604**
- **margin_mean = 0.179**
- n = 508

Interpretation:
RM became a usable preference scorer (above random), enabling downstream sanity checks and analysis.

---

## 3. DPO Training & Diagnostics

### Evaluation metrics
We report both:
- **sum-logp preference** and
- **token-normalized preference** (to reduce length bias)

Key diagnostic metric:
\[
\Delta = (\log\pi_\theta(y^+) - \log\pi_\theta(y^-)) - (\log\pi_{ref}(y^+) - \log\pi_{ref}(y^-))
\]
- Δ-win-rate: fraction of samples where `Δ > 0`
- Δ-mean: mean of `Δ`

### Finding
On weak-preference pairs, the reference model often still prefers the rejected response in absolute log-likelihood.  
This makes DPO improvements harder to observe unless preference signal is strengthened.

---

## 4. Ablation — Preference Strength Threshold

We filter pairs by `score_diff >= threshold` (also keeping `len_ratio <= 3.0`).

### Data kept
| Setting | Train kept / total | Val kept / total |
|---|---:|---:|
| sd133 (>=1.33) | 2051 / 4665 (0.440) | 208 / 508 (0.409) |
| sd2 (>=2.0) | 975 / 4665 (0.209) | 102 / 508 (0.201) |

### DPO results (β=0.1)
| Setting | n | Δ-win-rate ↑ | Δ-mean ↑ | abs_logp_shift_mean ↑ | Δ-win-rate (norm) ↑ |
|---|---:|---:|---:|---:|---:|
| **sd133 (default)** | 208 | **0.611** | **+0.540** | 2.274 | **0.611** |
| sd2 (conservative) | 102 | 0.569 | +0.250 | 1.696 | 0.529 |

### Conclusion
Lowering the preference-strength threshold from 2.0 to 1.33:
- **significantly improves alignment signal** (higher Δ-win-rate and Δ-mean),
- at the cost of **larger distribution drift** from the reference model (higher `abs_logp_shift_mean`).

Default choice: **sd133** (best alignment gain).  
Conservative option: **sd2** (lower drift).

---

## 5. What’s Next (Week 3)
- Polish the repository into a deliverable artifact:
  - finalized README (reproducibility-first),
  - scripts for one-click runs,
  - concise results table and plots (optional),
  - link these results into the resume project section.