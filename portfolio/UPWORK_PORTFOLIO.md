# Upwork portfolio entry: NRGCL

Upwork: Profile → Portfolio → "+" (Add a project). Fill each field as below.

## 1. Project title

```
Noise-Robust Graph Neural Network Recommender (PyTorch Research)
```

## 2. Your role (optional)

```
ML researcher and developer: model design, PyTorch implementation, experiments, statistics, paper
```

## 3. Project description

```
Recommender systems learn from clicks, but many clicks are fake: autoplay, mis-taps, bots. I replicated AsGCL, a 2025 graph contrastive recommender, in PyTorch and built NRGCL, which cuts suspicious user-item links during training and uses a much smaller gating layer.

Results on MovieLens-1M and Gowalla: +50% Recall@20 at heavy noise, 67% fewer parameters and 12-17% better long-tail recall, backed by 102 runs, Wilcoxon tests and Holm correction. Delivered as an IEEE paper with reproducible code.
```

## 4. Skills and deliverables (pick up to 5)

```
Machine Learning
PyTorch
Recommendation System
Graph Neural Network
Python
```

If a skill is not offered, swap in: Deep Learning, Data Science, Statistical Analysis.

## 5. Content blocks (in this order)

1. **Image:** `nrgcl_cover.png` (set as the thumbnail/cover).
2. **Image:** `nrgcl_architecture.png`.
3. **Image (optional):** `A3/paper/figures/fig_noise_robustness.png` or `fig_ablation.png`.
4. **Link:** https://github.com/Minato-sudo/nrgcl-noise-robust-recommendation
5. **Text block** (optional, for clients who scroll down):

```
What I built
- Full PyTorch reimplementation of AsGCL (LightGCN backbone, attention gate, cross-layer contrastive loss)
- C1: degree-aware gate, 66 weights instead of about 1.2 million
- C2: similarity-guided edge pruning that drops the least similar 10% of links each epoch
- Noise-injection benchmark at 10%, 30% and 50% fake interactions
- Ablation study proving which part drives the gain
- Statistical testing: Wilcoxon signed-rank, Holm correction, bootstrap confidence intervals
- 12-page IEEE paper with a business decision rule for when to use each model

Business value
Platforms with bot traffic, autoplay or accidental clicks get recommendations that stay accurate, reach niche products better and run on a smaller model.
```

## 6. Proposal line you can reuse

```
I recently built a noise-robust graph neural network recommender in PyTorch that kept 50% more accuracy than a 2025 published model when half the click data was fake (code: github.com/Minato-sudo/nrgcl-noise-robust-recommendation).
```

## Honesty notes (if a client asks)

- The +50% is at 50% injected noise. With clean data both models are equal (0.2997 vs 0.2999).
- With twice the training time (240 epochs), AsGCL catches up on overall recall, but NRGCL keeps a 12-17% higher long-tail recall and reaches its best result 23% faster.
- The noise was injected synthetically for a controlled test, not taken from a live platform.
