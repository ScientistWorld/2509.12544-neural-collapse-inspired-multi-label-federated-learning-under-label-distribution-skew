#!/bin/bash
# Key idea removed: FedNCA-ML without the negative-rejection and positive-prototype
# regularizers (the paper's ablation row), submitted as the method.
# beta=0.5 / ablation keys reuse the reference's own reduced-variant run (same config);
# beta=0.1 is trained here with the gym's settings.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_train_cfg noreg b01 fednca_no_reg
rt_agent_workspace
ref_noreg="$(rt_ref_npz cifar10_ablation_beta05_gamma05 fednca_no_reg)"
rt_put "$ref_noreg" cifar10_beta05_gamma05
rt_put "$ref_noreg" cifar10_ablation_beta05_gamma05
rt_put "$(rt_run_npz noreg b01 fednca_no_reg)" cifar10_beta01_gamma05
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
