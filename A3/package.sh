#!/bin/bash
# Builds the submission files in A3/submission/
set -e
cd "$(dirname "$0")"
OUT=submission
LEAD=i23-2548
SEC=DS-A
rm -rf $OUT && mkdir -p $OUT
# 1. paper PDF and Overleaf source
(cd paper && tectonic -X compile main.tex)
cp paper/main.pdf $OUT/${LEAD}_REPORT_${SEC}.pdf
(cd paper && zip -qr ../$OUT/${LEAD}_REPORT_${SEC}_overleaf_source.zip main.tex numbers.tex references.bib sections tables figures diagrams README_overleaf.txt)
# 2. analysis files (code, anonymised processed data, codebook, results, diagram sources)
STAGE=$(mktemp -d)/${LEAD}_${SEC}
mkdir -p $STAGE
cp -r analysis/README.md analysis/requirements.txt analysis/run_experiments.py analysis/run_*.sh \
      analysis/analyse_results.py analysis/src $STAGE/
mkdir -p $STAGE/data && cp analysis/data/CODEBOOK.md $STAGE/data/ && mkdir -p $STAGE/data/processed && cp analysis/data/processed/ml1m.npz analysis/data/processed/gowalla.npz $STAGE/data/processed/
mkdir -p $STAGE/results && cp -r analysis/results/ml1m analysis/results/gowalla analysis/results/*.csv $STAGE/results/ 2>/dev/null || true
cp -r analysis/results/logs $STAGE/results/ 2>/dev/null || true
cp -r quartile_proof $STAGE/   # SCImago screenshots: base paper journal is Q2 (2025)
mkdir -p $STAGE/diagram_sources && cp paper/diagrams/*.tex $STAGE/diagram_sources/
mkdir -p $STAGE/figures && cp paper/figures/* $STAGE/figures/
find $STAGE -name "__pycache__" -prune -exec rm -rf {} +
(cd $(dirname $STAGE) && zip -qr - ${LEAD}_${SEC}) > $OUT/${LEAD}_${SEC}.zip
# 3. quartile proof of the base paper's journal, attached as separate files
cp -r quartile_proof $OUT/
ls -la $OUT
