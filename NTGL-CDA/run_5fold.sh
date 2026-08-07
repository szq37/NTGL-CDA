#!/usr/bin/env bash
set -euo pipefail

MATRIX=${1:?matrix path required}
OUTPUT=${2:-results/ntgl_cda}
SEED=${3:-1}

python train_ntgl_cda.py --matrix "$MATRIX" --output "$OUTPUT" --seed "$SEED"
