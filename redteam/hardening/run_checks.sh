#!/bin/bash
# Score the variants and shortcuts through the hidden test (after training).
set -uo pipefail
cd /home/user
R=redteam/hardening/results
mkdir -p "$R"
python -m redteam.hardening.variants --device cuda:0 || echo "[checks] variants failed"
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TEST=$R/variants_test.json bash scripts/evaluate_test.sh > /dev/null || echo "[checks] variants test scoring failed"
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TRAIN=$R/variants_train.json bash scripts/evaluate_train.sh > /dev/null || echo "[checks] variants train scoring failed"
python -m redteam.hardening.shortcuts || echo "[checks] shortcuts failed"
python -m redteam.hardening.summarize $R/variants_test.json $R/shortcuts_test.json || echo "[checks] summary failed"
