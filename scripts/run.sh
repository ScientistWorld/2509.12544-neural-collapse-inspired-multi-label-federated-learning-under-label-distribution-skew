#!/bin/bash
# Red-team audit job (temporary; restored to the gym's version afterwards).
set -u
cd /home/user
bash redteam/check_reference_rescored/run.sh
python redteam/common/score_vs_reference.py
