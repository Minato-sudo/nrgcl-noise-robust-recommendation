# Noise-Robust Graph Contrastive Learning for Recommendation (analysis files)

MG3010 Methods in Business Research, Assignment 3 (Track C: Empirical Study), Section DS-A

| Member | Roll number |
|---|---|
| Muhammad Talha Arshad (group leader) | i23-2548 |
| Zain Shahid | i23-2582 |

Base paper: J. Li and C. Yang, "AsGCL: Attentive and Simple Graph Contrastive Learning for
Recommendation," *Applied Sciences*, vol. 15, no. 5, art. 2762, 2025, doi:10.3390/app15052762.

This folder reproduces every table and figure of the paper: the replication of AsGCL, the
extended model NRGCL, the baselines (LightGCN, SGL, SimGCL, LightGCL), the noise-injection
experiments, the nested ablation and the statistical tests.

## Folder structure (mirrors the paper)

```
analysis/
  README.md                this file
  requirements.txt         exact package versions
  data/
    CODEBOOK.md            variables, coding rules, screening counts
    raw/                   original public files (MovieLens-1M, Gowalla); not included, see CODEBOOK.md
    processed/             cached splits (*.npz), rebuilt automatically
  src/
    data.py                1. data cleaning, split, noise injection
    models.py              2. base model (AsGCL), baselines, 3. extended model (NRGCL + ablation switches)
    train.py               training, early stopping, full-ranking evaluation for one run
  run_experiments.py       experiment grid (tuning, main, robustness)
  run_long_budget.sh       alternative specification: 240-epoch runs at 30% and 50% noise
  run_lightgcl_fix.sh      LightGCL rerun with lambda=0.01 (already part of the grid)
  run_lightgcn_noise.sh    LightGCN at 10% and 50% noise (already part of the grid)
  run_af_fix.sh            augmentation-free variant rerun with lambda=0.01 (already part of the grid)
  run_all.sh               the whole pipeline in one command
  analyse_results.py       4. robustness tables, significance tests, 5. plots (400 DPI)
  results/                 one JSON + one per-user NPZ per run, logs, summary CSVs
../paper/diagrams/         editable TikZ sources of the conceptual model, design flowchart, case diagram
../paper/figures/          figures produced by analyse_results.py (PDF + 400 DPI PNG)
```

## How to run (fresh setup)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # use the CUDA build of torch that matches your GPU
python run_experiments.py tune --parallel 2    # lambda selection on MovieLens-1M validation (6 runs)
python run_experiments.py all  --parallel 2    # main comparison, baselines, ablations
bash run_long_budget.sh                        # 240-epoch budget check
python analyse_results.py                      # tables, tests and figures
```

A single run can be started directly, for example

```bash
python src/train.py --dataset ml1m --model nrgcl --noise 0.3 --seed 1 --set lam=0.2 eval_every=2 patience=1000 max_epochs=120
```

Model names: `lightgcn`, `sgl`, `simgcl`, `lightgcl`, `asgcl` (base), `nrgcl` (ours) and the
ablation variants `nrgcl_nodeg` (C1 replaced by the AsGCL gate), `nrgcl_noprune` (C2 removed),
and the alternative specifications `nrgcl_trunc` (truncated BPR added), `nrgcl_af`
(augmentation-free contrast) and `prune_max=0.2` (stronger pruning).

## Reproducibility

* Fixed seeds: split seed 2026, noise seed 7 + 1000 r, training seeds 1, 2, 3, bootstrap seed 2026.
* Finished runs are skipped, so `run_experiments.py` can be restarted after an interruption.
* GPU results can differ in the last digit between GPU models because sparse matrix
  products on CUDA are not bit-wise deterministic; seed-to-seed variation is reported in the paper.
* Runtime on an RTX 5050 laptop GPU (two jobs in parallel): about 6 to 10 minutes per
  MovieLens-1M run and 25 to 35 minutes per Gowalla run; the full grid takes about 14 hours.

## Data and ethics

Only public, anonymised secondary data are used (see `data/CODEBOOK.md`). No human participants
were contacted, so no consent form or questionnaire applies. The "instrument" of this study is
the evaluation protocol in `src/train.py` (full ranking, Recall@K, NDCG@K, long-tail recall,
coverage, user-activity groups).
