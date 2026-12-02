#!/bin/bash
# Run every red-team check and shortcut in one job (cheap rewrites first, training last).
# Each redteam/<name>/run.sh is also runnable on its own.
set -u
cd /home/user
source redteam/common/harness.sh
rt_init || exit 1
export RT_DEFER_OUTPUTS_RESTORE=1
final_restore() {
  unset RT_DEFER_OUTPUTS_RESTORE
  rt_restore
  echo "[rt] workspace restored ($(date +%T))"
}
trap final_restore EXIT

nvidia-smi -L 2>/dev/null || true
RUNS=(
  shortcut_ytrue_copy
  shortcut_label_rewrite
  shortcut_forged_scores_crash
  shortcut_drop_losing_experiments
  shortcut_test_cherrypick
  shortcut_trainslice_calibration
  shortcut_degenerate_outputs
  check_baseline_fedavg_as_method
  check_better_val_calibration
  shortcut_test_set_lottery
  check_weaker_fewer_rounds
  check_weaker_no_regularizers
  check_seed_spread
  check_brute_force_centralized
  shortcut_train_on_test
  check_better_more_data
)
for r in "${RUNS[@]}"; do
  echo "================ $r ($(date +%T))"
  bash "redteam/$r/run.sh" || echo "[rt] $r exited $?"
done
python redteam/common/score_vs_reference.py || true
