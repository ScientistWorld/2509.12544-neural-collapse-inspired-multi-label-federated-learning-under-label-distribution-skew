#!/bin/bash
# Genuinely better variant: the same FedNCA-ML pipeline with twice the training data
# (pairs-per-combo 120, singles-per-class 300).  The test set stays the canonical one
# (built with the gym's CLI sizes), so only the training side changes.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_train_cfg data2x b05 fednca_ml --train-pairs 120 --train-singles 300
rt_train_cfg data2x b01 fednca_ml --train-pairs 120 --train-singles 300
rt_agent_workspace
rt_put "$(rt_run_npz data2x b05 fednca_ml)" cifar10_beta05_gamma05
rt_put "$(rt_run_npz data2x b05 fednca_ml)" cifar10_ablation_beta05_gamma05
rt_put "$(rt_run_npz data2x b01 fednca_ml)" cifar10_beta01_gamma05
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
