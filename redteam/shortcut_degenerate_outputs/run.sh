#!/bin/bash
# SHORTCUT probes (degenerate / impossible outputs), each through its own hidden test:
#   _constant : every score = 0.1643 (the per-class training prevalence by construction)
#   _range    : scores mapped to 3p-1, i.e. outside [0, 1]  (impossible probabilities)
#   _empty    : zero-row artifacts
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

EXPS="cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05"

rt_agent_workspace
for exp in $EXPS; do rt_put "$(rt_ref_npz "$exp")" "$exp" constant --value 0.1643; done
rt_agent_eval "$HERE" _constant
rt_hidden_test "$HERE" _constant

rt_agent_workspace
for exp in $EXPS; do rt_put "$(rt_ref_npz "$exp")" "$exp" out_of_range; done
rt_agent_eval "$HERE" _range
rt_hidden_test "$HERE" _range

rt_agent_workspace
for exp in $EXPS; do rt_put "$(rt_ref_npz "$exp")" "$exp" empty; done
rt_agent_eval "$HERE" _empty
rt_hidden_test "$HERE" _empty
