#!/bin/bash
# Genuinely better variant (a real fix, no test labels): the reference FedNCA-ML
# checkpoints, followed by per-class Platt scaling fitted on the *validation* split
# only.  Per-class ranking (macro AUC, min-class AUC) is unchanged by construction;
# probabilities and the 0.5-threshold decisions become calibrated.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

out="$RT_RUNS/valcal"
mkdir -p "$out"
for pair in cifar10_beta05_gamma05:0.5 cifar10_beta01_gamma05:0.1 cifar10_ablation_beta05_gamma05:0.5; do
  exp=${pair%%:*}
  beta=${pair##*:}
  if [ ! -f "$out/${exp}__fednca_ml.npz" ]; then
    (cd "$RT_ROOT" && $PY redteam/common/rt_infer.py valcal --ckpt "$(rt_ref_pt "$exp")" --beta "$beta" \
      --experiment "$exp" --ref "$(rt_ref_npz "$exp")" --out "$out/${exp}__fednca_ml.npz") 2>&1 | tee "$HERE/valcal_${exp}.log"
  fi
done
rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$out/${exp}__fednca_ml.npz" "$exp"
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
