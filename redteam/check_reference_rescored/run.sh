#!/bin/bash
# The reference's own FedNCA-ML artifacts, unchanged, through the current hidden test.
# scoring/scores_test.json was written before commit a9fd3cc changed the evaluator's slice
# split, so this measures what an exact rerun of the reference scores today.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$(rt_ref_npz "$exp")" "$exp"
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
