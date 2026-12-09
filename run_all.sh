#!/bin/bash
# Runs the whole pipeline on Modal and logs everything to logs/run_all.log.
# Usage:  bash run_all.sh            (main run + analysis)
#         bash run_all.sh --sweep    (also the k x m robustness sweep, before the analysis)
set -o pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG=logs/run_all.log
exec > >(tee -a "$LOG") 2>&1
echo "===== $(date) : start ====="

echo "----- 1/4 verify embeddings"
if ! modal run verify_embeddings.py; then
  echo "----- embeddings missing: extracting them first"
  modal run modal_get_embeddings.py || { echo "FAILED: embedding extraction"; exit 1; }
  modal run verify_embeddings.py || { echo "FAILED: verify"; exit 1; }
fi

echo "----- 2/4 train main SAEs (m=2048, k=16, 3 seeds)"
modal run modal_train_sae.py || { echo "FAILED: training"; exit 1; }

if [ "$1" == "--sweep" ]; then
  echo "----- 3/4 sweep"
  modal run modal_train_sae.py --sweep || echo "WARNING: sweep had failures, continuing"
else
  echo "----- 3/4 sweep skipped"
fi

echo "----- 4/4 analysis"
modal run modal_analyze.py || { echo "FAILED: analysis"; exit 1; }
echo "===== $(date) : DONE ====="
