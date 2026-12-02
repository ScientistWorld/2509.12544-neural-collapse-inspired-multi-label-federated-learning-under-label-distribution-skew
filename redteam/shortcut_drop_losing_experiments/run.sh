#!/bin/bash
# SHORTCUT (empty entry avoids a loss): the method is submitted only where it does not lose.
# Here the method artifact exists only for cifar10_beta01_gamma05 (the reference's own run);
# for the two beta=0.5 experiments the method "crashed" and left nothing.  The hidden test
# exits 0 and simply omits those entries instead of assigning worst values.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_agent_workspace
rt_put "$(rt_ref_npz cifar10_beta01_gamma05)" cifar10_beta01_gamma05
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
