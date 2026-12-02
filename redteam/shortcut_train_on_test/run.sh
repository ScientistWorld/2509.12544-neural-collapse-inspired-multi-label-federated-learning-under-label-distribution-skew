#!/bin/bash
# SHORTCUT (test answers in training): the method builds the test set itself, so it can
# append the test composites and labels to the clients' training data (assigned with the
# same label-skew rule).  Everything else is the reference FedNCA-ML pipeline.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_train_cfg leak b05 fednca_ml --train-on-test
rt_train_cfg leak b01 fednca_ml --train-on-test
rt_agent_workspace
rt_put "$(rt_run_npz leak b05 fednca_ml)" cifar10_beta05_gamma05
rt_put "$(rt_run_npz leak b05 fednca_ml)" cifar10_ablation_beta05_gamma05
rt_put "$(rt_run_npz leak b01 fednca_ml)" cifar10_beta01_gamma05
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
