# Codebook

All data are public, anonymised secondary data. No personal information (names,
phone numbers, e-mails) exists in any file. User and item identifiers are integer
codes that cannot be linked to real people.

## Raw sources (`data/raw/`)

The raw files are not redistributed; download them from the sources below into `data/raw/`.
The processed splits in `data/processed/` are included, so the experiments run without them.

| Folder | Source | Licence / terms |
|---|---|---|
| `ml-1m/` | MovieLens-1M, GroupLens Research, https://grouplens.org/datasets/movielens/1m/ (Harper and Konstan, ACM TiiS 2015) | GroupLens research licence (see `ml-1m/README`) |
| `gowalla/` | Gowalla check-ins, split published with LightGCN, https://github.com/kuandeng/LightGCN/tree/master/Data/gowalla | Research use |

## Processed files (`data/processed/<dataset>.npz`)

Created by `src/data.py` on first use. Each file holds three integer arrays of shape (n, 2).

| Array | Column 0 | Column 1 | Meaning |
|---|---|---|---|
| `train` | `user_id` (0..n_users-1) | `item_id` (0..n_items-1) | Positive training interaction |
| `val` | `user_id` | `item_id` | Held-out interaction used for early stopping and lambda selection |
| `test` | `user_id` | `item_id` | Held-out interaction used once for the final test |

### Variables and coding rules

| Variable | Type | Values | Rule |
|---|---|---|---|
| `user_id` | integer code | 0 .. n_users-1 | Re-indexed from the raw id; original ids are not kept |
| `item_id` | integer code | 0 .. n_items-1 | Re-indexed from the raw id |
| positive interaction | binary | 1 (present) | MovieLens-1M: rating >= 3. Gowalla: any check-in |
| split | categorical | train / val / test | MovieLens-1M: 80/10/10 per user, seed 2026. Gowalla: public train/test, 10% of each user's train moved to val, seed 2026 |
| noise ratio `r` | numeric | 0, 0.1, 0.3, 0.5 | Fake training interactions added = r x |train|; random user paired with a random item never seen by that user in any split; seed = 7 + 1000 r |

### Screening (MovieLens-1M)
* Raw ratings: 1,000,209 (6,040 users, 3,706 items).
* Ratings >= 3: 836,478 (6,039 users, 3,628 items); no duplicate pairs; no missing values.
* Users with < 10 positives removed: 6 users, 44 interactions. Final: 836,434 interactions, 6,033 users, 3,628 items.

## Result files (`results/<dataset>/`)

| File | Content |
|---|---|
| `<model>_n<noise%>_s<seed>.json` | Configuration, data statistics, test metrics, user-group recall, cost, validation curve |
| `<model>_n<noise%>_s<seed>_users.npz` | Per-user test Recall@20 and NDCG@20 and activity group (0 cold, 1 medium, 2 active) |
| `summary_all_runs.csv` | One row per run (built by `analyse_results.py`) |
| `significance.csv` | Paired Wilcoxon tests, bootstrap CIs, Holm-adjusted p-values |

### Metric fields in the JSON files

| Field | Definition |
|---|---|
| `recall20`, `ndcg20`, `recall10`, `ndcg10` | Mean over test users, full ranking, train and val items masked |
| `tail_recall20` | Recall@20 counting only test items outside the top 20% most popular (clean train) items |
| `coverage20` | Share of all items that appear in at least one top-20 list |
| `tail_share20` | Share of recommended items that are long-tail items |
| `arp20` | Mean training popularity of recommended items |
| `recall20_by_group` | Recall@20 for users in the bottom, middle and top third of training activity |
| `sec_per_epoch`, `train_time_sec`, `peak_mem_mb`, `n_params` | Cost measures |
