# NRGCL: Noise-Robust Graph Contrastive Learning for Recommendation

MG3010 Methods in Business Research, Section DS-A.
Muhammad Talha Arshad (i23-2548) and Zain Shahid (i23-2582).

Assignment 3 replicates AsGCL (J. Li and C. Yang, Applied Sciences, 2025,
doi:10.3390/app15052762) and extends it to NRGCL with a degree-aware gate (C1)
and similarity-guided edge pruning (C2), tested under injected noisy
interactions on MovieLens-1M and Gowalla.

## Layout

| Path | Contents |
|---|---|
| `A3/paper/` | IEEE LaTeX source of the report (main.tex, sections, figures, tables, references.bib) |
| `A3/analysis/` | Experiment code, run scripts, processed data, results, logs (see `A3/analysis/README.md`) |
| `A3/submission/` | Submitted files: report PDF, Overleaf source zip, analysis zip, quartile proof |
| `A3/quartile_proof/` | SCImago screenshots showing the base paper's journal is Q2 |
| `A3/package.sh` | Rebuilds the submission zips |
| Root files | Research proposal, Assignment 2 (systematic review) files, presentation and speaker notes |

Raw datasets are not included. Download MovieLens-1M from GroupLens and
Gowalla from the LightGCN repository; `A3/analysis/data/CODEBOOK.md` gives
the exact sources. Processed `ml1m.npz` and `gowalla.npz` are included so
experiments can be rerun directly.
