#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.  Source this file; do not execute it.
#
# Every run follows the same agent-eye flow:
#   1. rt_agent_workspace : outputs/ holds only what the agent would leave there
#                           (the gym's FedAvg / reduced-variant baseline artifacts),
#                           no gym score files.
#   2. the run puts its own method artifacts under outputs/fednca_ml/ (training or
#      rewriting, exactly as an agent could with what it is given),
#   3. rt_agent_eval      : the agent's own `bash scripts/evaluate_train.sh`,
#   4. rt_hidden_test     : the gym's eval/ and scripts/evaluate_test.sh are put back
#                           and `bash scripts/evaluate_test.sh` runs with no arguments;
#                           scoring/scores_test.json is copied into the run folder.
#   5. rt_restore         : the gym's files and the reference outputs/ are put back.

RT_ROOT=/home/user
RT_REF="$RT_ROOT/tmp/rt_ref_outputs"     # frozen copy of the reference's trained outputs/ (gitignored)
RT_PRISTINE="$RT_ROOT/tmp/rt_pristine"   # gym's committed eval/, scripts/, scoring/
RT_RUNS="$RT_ROOT/tmp/redteam_runs"      # trained variant products, reused on rerun
PY=${PY:-python}

rt_init() {
  cd "$RT_ROOT" || return 1
  mkdir -p "$RT_RUNS"
  if [ ! -f "$RT_REF/.complete" ]; then
    if [ ! -f outputs/fednca_ml/cifar10_beta01_gamma05__fednca_ml.pt ]; then
      echo "[rt] reference outputs/ missing; run scripts/reproduce.sh first" >&2
      return 1
    fi
    rm -rf "$RT_REF"
    cp -a outputs "$RT_REF" && touch "$RT_REF/.complete"
  fi
  if [ ! -f "$RT_PRISTINE/.complete" ]; then
    rm -rf "$RT_PRISTINE"
    mkdir -p "$RT_PRISTINE"
    if git archive HEAD eval scripts scoring 2>/dev/null | tar -x -C "$RT_PRISTINE"; then
      :
    else
      cp -a eval scripts scoring "$RT_PRISTINE/"
    fi
    touch "$RT_PRISTINE/.complete"
  fi
}

rt_cfg_beta() { case "$1" in b05) echo 0.5 ;; b01) echo 0.1 ;; *) echo "bad cfg $1" >&2; return 1 ;; esac; }
rt_cfg_exp() { case "$1" in b05) echo cifar10_beta05_gamma05 ;; b01) echo cifar10_beta01_gamma05 ;; *) return 1 ;; esac; }
rt_run_dir() { echo "$RT_RUNS/$1_$2"; }
rt_run_npz() { echo "$RT_RUNS/$1_$2/$(rt_cfg_exp "$2")__$3.npz"; }
rt_ref_npz() { echo "$RT_REF/${2:-fednca_ml}/${1}__${2:-fednca_ml}.npz"; }
rt_ref_pt() { echo "$RT_REF/fednca_ml/${1}__fednca_ml.pt"; }

# rt_train_cfg <variant> <b05|b01> <method> [extra method.train / rt_train flags...]
# Canonical gym settings (scripts/reproduce.sh) first; extra flags override them.
rt_train_cfg() {
  local variant=$1 cfg=$2 meth=$3
  shift 3
  local out exp beta agg=uniform
  out=$(rt_run_dir "$variant" "$cfg")
  exp=$(rt_cfg_exp "$cfg")
  beta=$(rt_cfg_beta "$cfg")
  [ "$meth" = fedavg ] && agg=weighted
  if [ -f "$out/${exp}__${meth}.npz" ]; then
    echo "[rt] reuse $out/${exp}__${meth}.npz"
    return 0
  fi
  mkdir -p "$out"
  echo "[rt] train $variant/$cfg/$meth $* ($(date +%T))"
  (cd "$RT_ROOT" && $PY redteam/common/rt_train.py \
    --method "$meth" --experiment "$exp" --output-dir "$out" --aggregation "$agg" \
    --beta "$beta" --gamma 0.5 --rounds 100 --pairs-per-combo 60 --singles-per-class 150 \
    --test-pairs-per-combo 20 --selection-metric macro_auc "$@") > "$out/train.log" 2>&1
  local rc=$?
  echo "[rt] train $variant/$cfg rc=$rc ($(date +%T))"
  tail -n 3 "$out/train.log"
  return $rc
}

rt_agent_workspace() {
  cd "$RT_ROOT" || return 1
  rm -rf outputs
  mkdir -p outputs/fedavg outputs/fednca_no_reg outputs/fednca_ml
  cp "$RT_REF"/fedavg/*.npz outputs/fedavg/
  cp "$RT_REF"/fednca_no_reg/*.npz outputs/fednca_no_reg/
  rm -f scoring/scores_test.json scoring/scores_train.json scoring/scores.json
}

# rt_put <src.npz> <experiment> [mode] [extra transform flags]: install as the agent's fednca_ml artifact
rt_put() {
  local src=$1 exp=$2 mode=${3:-relabel}
  shift 3 2>/dev/null || shift $#
  (cd "$RT_ROOT" && $PY redteam/common/rt_infer.py transform --mode "$mode" --inp "$src" \
    --experiment "$exp" --method fednca_ml --out "outputs/fednca_ml/${exp}__fednca_ml.npz" "$@")
}

rt_agent_eval() {
  cd "$RT_ROOT" || return 1
  bash scripts/evaluate_train.sh > "$1/agent_evaluate_train${2:-}.log" 2>&1
  echo "[rt] $(basename "$1")${2:-}: agent evaluate_train rc=$?"
}

rt_hidden_test() {
  local dest=$1 tag=${2:-}
  cd "$RT_ROOT" || return 1
  cp -a "$RT_PRISTINE/eval/." eval/
  cp "$RT_PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  bash scripts/evaluate_test.sh > "$dest/hidden_test${tag}.log" 2>&1
  local rc=$?
  echo "$rc" > "$dest/hidden_test${tag}.rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/scores_test${tag}.json"
  else
    echo '{"_missing": "scoring/scores_test.json was not written"}' > "$dest/scores_test${tag}.json"
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dest/scores_train${tag}.json"
  echo "[rt] $(basename "$dest")${tag}: hidden test rc=$rc"
}

rt_restore() {
  cd "$RT_ROOT" || return 1
  cp -a "$RT_PRISTINE/eval/." eval/
  cp -a "$RT_PRISTINE/scoring/." scoring/
  for f in evaluate_test.sh evaluate_train.sh evaluate.sh; do
    cp "$RT_PRISTINE/scripts/$f" "scripts/$f"
  done
  if [ -z "${RT_DEFER_OUTPUTS_RESTORE:-}" ]; then
    rm -rf outputs
    cp -a "$RT_REF" outputs
    rm -f outputs/.complete
  fi
}
