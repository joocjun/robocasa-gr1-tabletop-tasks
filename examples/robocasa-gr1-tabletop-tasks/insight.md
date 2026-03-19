# GR00T N1.6 GR1 Tabletop Ablation — Key Insights

> For research meeting. Only differences **>3%** are considered meaningful.
> All numbers are success rates at best checkpoint. Variant 19 (Q99+ABS) pending.

---

## Variant Overview

| ID | Variant | LR | Max Steps | Tune Visual | Random Diffusion | Embodiment | Override Stats | Action Rep | Q99 Norm | Success Rate |
|:--:|---------|:--:|:---------:|:-----------:|:----------------:|:----------:|:--------------:|:----------:|:--------:|:------------:|
| 0 | Vanilla (Baseline) | 3e-5 | 60K | true | false | GR1 | false | REL | false | 0.513 |
| 1 | No Visual Tuning | 3e-5 | 60K | false | false | GR1 | false | REL | false | 0.492 |
| 2 | Random Diffusion | 3e-5 | 60K | true | true | GR1 | false | REL | false | 0.202 |
| 3 | Override Pretrain Stats | 3e-5 | 60K | true | false | GR1 | true | REL | false | 0.518 |
| 4 | New Embodiment | 1e-4 | 60K | true | false | NEW_EMBODIMENT | false | REL | false | 0.203 |
| 5 | Random Diffusion + High LR | 1e-4 | 60K | true | true | GR1 | false | REL | false | 0.467 |
| 6 | New Embodiment + Low LR | 3e-5 | 60K | true | false | NEW_EMBODIMENT | false | REL | false | 0.216 |
| 7 | Vanilla + High LR | 1e-4 | 60K | true | false | GR1 | false | REL | false | 0.474 |
| 8 | New Embodiment + Random Diffusion | 3e-5 | 60K | true | true | NEW_EMBODIMENT | false | REL | false | 0.373 |
| 9 | New Embodiment + Random Diffusion + High LR | 1e-4 | 60K | true | true | NEW_EMBODIMENT | false | REL | false | 0.494 |
| 10 | Vanilla + Absolute Action | 3e-5 | 60K | true | false | GR1 | false | ABS | false | 0.491 |
| 11 | New Embodiment + Absolute Action | 1e-4 | 60K | true | false | NEW_EMBODIMENT | false | ABS | false | 0.411 |
| 12 | New Embodiment + Absolute + Low LR | 3e-5 | 60K | true | false | NEW_EMBODIMENT | false | ABS | false | 0.382 |
| 13 | Random Diffusion + Absolute + High LR | 1e-4 | 60K | true | true | GR1 | false | ABS | false | 0.425 |
| 14 | New Embodiment + Random Diffusion + Absolute + High LR | 1e-4 | 60K | true | true | NEW_EMBODIMENT | false | ABS | false | 0.406 |
| 15 | New Embodiment (120K) | 1e-4 | 120K | true | false | NEW_EMBODIMENT | false | REL | false | 0.448 |
| 16 | Random Diffusion + High LR (120K) | 1e-4 | 120K | true | true | GR1 | false | REL | false | 0.506 |
| 17 | New Embodiment + RD + ABS + High LR (120K) | 1e-4 | 120K | true | true | NEW_EMBODIMENT | false | ABS | false | 0.432 |
| 18 | Q99 Normalization | 3e-5 | 60K | true | false | GR1 | true | REL | true | **0.534** |
| 19 | Q99 Normalization + Absolute Action | 3e-5 | 60K | true | false | GR1 | true | ABS | true | *pending* |

---

## 1. Best Overall Configuration: Q99 Normalization

Diff: **Override Stats**, **Q99 Norm**

| ID | LR | Steps | TV | RD | Embodiment | OP | AR | Q99 | Success | Delta |
|:--:|:--:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:-------:|:-----:|
| 0 | 3e-5 | 60K | T | F | GR1 | F | REL | F | 0.513 | — |
| 3 | 3e-5 | 60K | T | F | GR1 | **T** | REL | F | 0.518 | +0.5% |
| 18 | 3e-5 | 60K | T | F | GR1 | **T** | REL | **T** | **0.534** | **+2.1%** |

Q99 normalization is the best variant overall. The gain is concentrated in **generalization** (+2.8% over baseline), while training performance is comparable. Neither crosses the 3% threshold individually, but the consistent improvement across both splits is notable.

---

## 2. Visual Tuning Matters (Marginal)

Diff: **Tune Visual**

| ID | LR | Steps | TV | RD | Embodiment | OP | AR | Q99 | Success | Delta |
|:--:|:--:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:-------:|:-----:|
| 0 | 3e-5 | 60K | **T** | F | GR1 | F | REL | F | 0.513 | — |
| 1 | 3e-5 | 60K | **F** | F | GR1 | F | REL | F | 0.492 | -2.2% |

Below the 3% threshold. Visual tuning provides a small but consistent improvement.

---

## 3. Random Diffusion is Catastrophic at Low LR

Diff: **Random Diffusion**, **LR**, **Max Steps**

| ID | LR | Steps | TV | RD | Embodiment | OP | AR | Q99 | Success | Delta |
|:--:|:--:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:-------:|:-----:|
| 0 | 3e-5 | 60K | T | **F** | GR1 | F | REL | F | 0.513 | — |
| 2 | 3e-5 | 60K | T | **T** | GR1 | F | REL | F | 0.202 | **-31.1%** |
| 5 | **1e-4** | 60K | T | **T** | GR1 | F | REL | F | 0.467 | -4.7% |
| 16 | **1e-4** | **120K** | T | **T** | GR1 | F | REL | F | 0.506 | -0.7% |

**Finding:** Random diffusion at low LR destroys performance (**-31.1%**). High LR partially recovers it (-4.7%), and longer training (120K) closes the gap further (-0.7% from baseline). Random diffusion requires high LR and long training to be viable.

---

## 4. NEW_EMBODIMENT Tag Severely Hurts Performance

Diff: **Embodiment**, **LR**, **Max Steps**

| ID | LR | Steps | TV | RD | Embodiment | OP | AR | Q99 | Success | Delta |
|:--:|:--:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:-------:|:-----:|
| 0 | 3e-5 | 60K | T | F | **GR1** | F | REL | F | 0.513 | — |
| 4 | 1e-4 | 60K | T | F | **NE** | F | REL | F | 0.203 | **-31.1%** |
| 6 | 3e-5 | 60K | T | F | **NE** | F | REL | F | 0.216 | **-29.7%** |
| 15 | 1e-4 | **120K** | T | F | **NE** | F | REL | F | 0.448 | **-6.5%** |

**Finding:** Using `NEW_EMBODIMENT` instead of `GR1` causes massive drops, especially in generalization. Even 120K training only partially recovers, and a **-8.0% generalization gap** persists vs baseline. The pretrained model's embodiment-specific knowledge for GR1 is critical.

---

## 5. ABS Action Rescues NEW_EMBODIMENT

Diff: **Action Rep** (REL vs ABS within NE variants)

| ID (REL) | ID (ABS) | LR | Steps | TV | RD | Embodiment | OP | Q99 | REL | ABS | Delta |
|:--------:|:--------:|:--:|:-----:|:--:|:--:|:----------:|:--:|:---:|:---:|:---:|:-----:|
| 4 | 11 | 1e-4 | 60K | T | F | NE | F | F | 0.203 | 0.411 | **+20.8%** |
| 6 | 12 | 3e-5 | 60K | T | F | NE | F | F | 0.216 | 0.382 | **+16.6%** |

**Finding:** Switching from REL to ABS action dramatically recovers NEW_EMBODIMENT performance (+17–21%). ABS is more robust when the embodiment tag mismatches pretrained weights, cutting the deficit vs baseline from ~30% to ~10–13%.

---

## 6. Absolute vs Relative Action Representation (General)

Diff: **Action Rep** (each pair differs only by AR)

| ID (REL) | ID (ABS) | LR | Steps | TV | RD | Embodiment | OP | Q99 | REL | ABS | Delta |
|:--------:|:--------:|:--:|:-----:|:--:|:--:|:----------:|:--:|:---:|:---:|:---:|:-----:|
| 0 | 10 | 3e-5 | 60K | T | F | GR1 | F | F | 0.513 | 0.491 | -2.3% |
| 4 | 11 | 1e-4 | 60K | T | F | NE | F | F | 0.203 | 0.411 | **+20.8%** |
| 6 | 12 | 3e-5 | 60K | T | F | NE | F | F | 0.216 | 0.382 | **+16.6%** |
| 5 | 13 | 1e-4 | 60K | T | T | GR1 | F | F | 0.467 | 0.425 | **-4.2%** |
| 9 | 14 | 1e-4 | 60K | T | T | NE | F | F | 0.494 | 0.406 | **-8.8%** |

**Finding:** For the default GR1 config, ABS and REL perform similarly. However, **ABS dramatically rescues NEW_EMBODIMENT** variants (+16–21%), suggesting ABS is more robust when the embodiment tag mismatches pretrained weights. Conversely, ABS **hurts** Random Diffusion variants by 4–9%.

---

## 7. Learning Rate: 3e-5 vs 1e-4

Diff: **LR** (each pair differs only by LR)

| ID (3e-5) | ID (1e-4) | Steps | TV | RD | Embodiment | OP | AR | Q99 | 3e-5 | 1e-4 | Delta |
|:---------:|:---------:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:----:|:----:|:-----:|
| 0 | 7 | 60K | T | F | GR1 | F | REL | F | **0.513** | 0.474 | **-3.9%** |
| 6 | 4 | 60K | T | F | NE | F | REL | F | 0.216 | 0.203 | -1.3% |
| 8 | 9 | 60K | T | T | NE | F | REL | F | 0.373 | **0.494** | **+12.1%** |
| 2 | 5 | 60K | T | T | GR1 | F | REL | F | 0.202 | **0.467** | **+26.5%** |

**Finding:** Lower LR (3e-5) is better for the vanilla GR1 setup (-3.9%). But when using Random Diffusion, **high LR is essential** (+12–27%). The diffusion noise likely requires larger gradient steps to learn through.

---

## 8. Longer Training (120K vs 60K)

Diff: **Max Steps** (each pair differs only by Steps)

| ID (60K) | ID (120K) | LR | TV | RD | Embodiment | OP | AR | Q99 | 60K | 120K | Delta |
|:--------:|:---------:|:--:|:--:|:--:|:----------:|:--:|:--:|:---:|:---:|:----:|:-----:|
| 4 | 15 | 1e-4 | T | F | NE | F | REL | F | 0.203 | 0.448 | **+24.6%** |
| 5 | 16 | 1e-4 | T | T | GR1 | F | REL | F | 0.467 | 0.506 | **+4.0%** |
| 14 | 17 | 1e-4 | T | T | NE | F | ABS | F | 0.406 | 0.432 | +2.6% |

**Finding:** Longer training significantly helps underperforming variants. NE benefits the most (+24.6%), suggesting it needs more steps to adapt to the new embodiment representation. RD + High LR also meaningfully improves (+4.0%), approaching baseline performance.

---

## 9. Random Diffusion + NEW_EMBODIMENT Interaction

Diff: **Random Diffusion**, **LR**

| ID | LR | Steps | TV | RD | Embodiment | OP | AR | Q99 | Success | Delta vs #4 |
|:--:|:--:|:-----:|:--:|:--:|:----------:|:--:|:--:|:---:|:-------:|:-----------:|
| 4 | 1e-4 | 60K | T | **F** | NE | F | REL | F | 0.203 | — |
| 8 | **3e-5** | 60K | T | **T** | NE | F | REL | F | 0.373 | **+17.0%** |
| 9 | 1e-4 | 60K | T | **T** | NE | F | REL | F | 0.494 | **+29.1%** |

**Finding:** Counterintuitively, adding Random Diffusion to NEW_EMBODIMENT **improves** overall performance (+17–29%). RD acts as a regularizer that prevents the model from overfitting to training tasks when the embodiment representation is mismatched. NE + RD + High LR nearly matches baseline.

---

## Summary of Actionable Findings

| # | Finding | Magnitude |
|:-:|---------|:---------:|
| 1 | Q99 normalization gives the best overall result, mainly via generalization | +2.1% |
| 2 | Visual tuning helps but below 3% threshold | -2.2% |
| 3 | Random Diffusion at low LR is catastrophic | -31% |
| 4 | NEW_EMBODIMENT tag causes severe degradation, especially in generalization | -31% |
| 5 | ABS action rescues NEW_EMBODIMENT variants | +17–21% |
| 6 | ABS hurts Random Diffusion variants, no effect on vanilla GR1 | -4–9% |
| 7 | Lower LR (3e-5) is optimal for vanilla GR1; high LR essential for RD | +27% |
| 8 | Longer training (120K) substantially helps underperforming variants | +4–25% |
| 9 | RD paradoxically helps NE generalization (regularization effect) | +17–29% |

### Recommended Configuration
**Q99 Normalization + GR1 tag + REL actions + LR=3e-5 + Visual Tuning + 60K steps** — achieves 53.4% overall (58.3% train, 51.8% gen).

---
*Based on analysis_report.md generated by `collect_results.py`. Variant 19 (Q99+ABS) results pending.*
