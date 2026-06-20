#!/bin/bash
# Evaluate the visible train slice of saved method prediction artifacts.
# Contract mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh
#   ./scripts/evaluate_train.sh outputs/method/experiment__method.npz [...]

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  shopt -s nullglob
  artifacts=(outputs/*/*.npz)
  shopt -u nullglob
  if [ "${#artifacts[@]}" -eq 0 ]; then
    echo "No prediction artifacts found under outputs/*/*.npz" >&2
    exit 1
  fi
  set -- "${artifacts[@]}"
fi

python eval/train/evaluate.py "$@" --output scoring/scores_train.json
