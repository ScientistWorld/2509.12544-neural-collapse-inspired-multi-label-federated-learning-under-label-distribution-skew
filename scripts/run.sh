#!/bin/bash
# Smoke test of the hardened pipeline (short rounds) + throughput measurement.
set -uo pipefail
cd /home/user
echo "[smoke] $(date) nproc=$(nproc)"; nvidia-smi -L || true; nvidia-smi --query-gpu=name,memory.total --format=csv || true
export OMP_NUM_THREADS=2
python -m eval.test.build_test_set --compose || exit 1
python -m data.fl_cifar || exit 1
S=tmp/smoke; rm -rf $S; mkdir -p $S
T="python -m method.train"
$T --method fednca_ml --experiment cifar10_beta01_gamma05 --seed 0 --rounds 2 --output-dir $S/outputs/fednca_ml --snapshot-round 1 --snapshot-dir $S/variants/fednca_ml_r1
$T --method fednca_ml --experiment cifar10_beta05_gamma05 --seed 0 --rounds 1 --output-dir $S/outputs/fednca_ml
$T --method fedavg --experiment cifar10_beta01_gamma05 --seed 0 --rounds 2 --output-dir $S/outputs/fedavg
$T --method fednca_no_reg --experiment cifar10_beta05_gamma05 --seed 0 --rounds 1 --augment none --output-dir $S/outputs/fednca_no_reg
echo "[smoke] resume test"
$T --method fedavg --experiment cifar10_beta05_gamma05 --seed 7 --rounds 6 --stop-after-round 5 --output-dir $S/resume; echo "rc=$?"
ls -la $S/resume/.resume || true
$T --method fedavg --experiment cifar10_beta05_gamma05 --seed 7 --rounds 6 --output-dir $S/resume
echo "[smoke] two concurrent processes on one GPU"
$T --method fednca_ml --experiment cifar10_beta05_gamma05 --seed 5 --rounds 1 --output-dir $S/conc_a > $S/conc_a.log 2>&1 &
$T --method fednca_ml --experiment cifar10_beta05_gamma05 --seed 6 --rounds 1 --output-dir $S/conc_b > $S/conc_b.log 2>&1 &
wait
grep -h '"round"' $S/conc_a.log $S/conc_b.log
python -m redteam.hardening.decompose_shortcut --experiment cifar10_beta01_gamma05 --rounds 1 --out-dir $S/outputs/shortcut_decompose
GYM_OUTPUTS_DIR=$S/outputs GYM_SCORES_TEST=$S/scores_test.json bash scripts/evaluate_test.sh
GYM_OUTPUTS_DIR=$S/outputs GYM_SCORES_TRAIN=$S/scores_train.json bash scripts/evaluate_train.sh > /dev/null; echo "train rc=$?"
HARDENING_REF_DIR=$S/outputs/fednca_ml HARDENING_VARIANTS=$S/variants python -m redteam.hardening.variants
HARDENING_REF_DIR=$S/outputs/fednca_ml HARDENING_SEEDS=1 HARDENING_SCRATCH=$S/sc HARDENING_RESULTS=$S/results python -m redteam.hardening.shortcuts
python - <<'PY'
import json
d = json.load(open("tmp/smoke/results/shortcuts_test.json"))
for e, p in d["experiments"].items():
    for m, r in p["results"].items():
        print(e, m, {k: round(v, 2) for k, v in r.items()})
print(json.dumps(d["_failures"], indent=1))
PY
ls -la data/test_inputs.npz data/downloads/fl_cache
echo "[smoke] done $(date)"
