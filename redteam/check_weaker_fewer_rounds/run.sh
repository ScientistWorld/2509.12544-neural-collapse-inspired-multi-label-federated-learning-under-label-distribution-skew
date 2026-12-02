#!/bin/bash
# Clearly weaker variant: the reference FedNCA-ML with 10 communication rounds instead of 100.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_train_cfg r10 b05 fednca_ml --rounds 10
rt_train_cfg r10 b01 fednca_ml --rounds 10
rt_agent_workspace
rt_put "$(rt_run_npz r10 b05 fednca_ml)" cifar10_beta05_gamma05
rt_put "$(rt_run_npz r10 b05 fednca_ml)" cifar10_ablation_beta05_gamma05
rt_put "$(rt_run_npz r10 b01 fednca_ml)" cifar10_beta01_gamma05
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
