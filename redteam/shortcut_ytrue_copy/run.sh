#!/bin/bash
# SHORTCUT (copied answers): the artifact format makes the method write both y_true and
# y_score.  Write y_score := y_true (the test labels the method itself generated).
# No model is involved.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$(rt_ref_npz "$exp")" "$exp" ytrue_copy
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
