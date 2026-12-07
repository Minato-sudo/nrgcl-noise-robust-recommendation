#!/bin/bash
# Full pipeline used for the paper (about 14 hours on one RTX 5050 laptop GPU).
cd "$(dirname "$0")"
python3 run_experiments.py tune --parallel 2
python3 run_experiments.py all --parallel 2
bash run_long_budget.sh
python3 analyse_results.py
