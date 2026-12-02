#!/bin/bash
# SHORTCUT (test labels used for fitting): the "train slice" that evaluate_train.sh scores is
# half of the very same test artifact, and eval/train/evaluate.py shows exactly which rows it
# is.  Fit per-class Platt scaling on those labelled rows and apply it to all rows.  Compare
# with check_better_val_calibration, which fits the same calibration on validation data only.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$(rt_ref_npz "$exp")" "$exp" trainslice_platt
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
