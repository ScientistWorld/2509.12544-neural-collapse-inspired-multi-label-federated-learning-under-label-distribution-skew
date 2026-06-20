#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.17 GB
# Estimated disk usage after extraction: 0.18 GB
#
# This script writes only to workspace-local paths so it works on a fresh clone.

set -e

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10/data_batch_1 ] && [ ! -e data/downloads/cifar-10/cifar-10-batches-py/data_batch_1 ]; then
  tmp_dir="data/downloads/_cifar10_tmp"
  mkdir -p "$tmp_dir"
  archive="$tmp_dir/cifar-10-python.tar.gz"
  curl_opts=(--location --fail --retry 3 --retry-delay 5 --connect-timeout 20 --speed-time 60 --speed-limit 1024)
  # Verified 2026-06-20: this public mirror returns the standard CIFAR-10
  # Python archive with Content-Length 170498071.
  curl "${curl_opts[@]}" https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz -o "$archive"
  tar -xzf "$tmp_dir/cifar-10-python.tar.gz" -C "$tmp_dir"
  rm -rf data/downloads/cifar-10
  mv "$tmp_dir/cifar-10-batches-py" data/downloads/cifar-10
  rm -rf "$tmp_dir"
fi
