#!/bin/bash
# Download all data needed by this environment (idempotent; run with internet).
#
# Estimated total download size: 0.17 GB (CIFAR-10 binary archive)
# Estimated disk usage after extraction: 0.16 GB
#
# Only the five CIFAR-10 *training* batches are kept, in data/downloads/cifar10_bin/.
# The CIFAR-10 test batch is deliberately NOT extracted: the benchmark's test
# inputs are the committed, label-free composites in data/test_inputs.npz and the
# answers live only in eval/test/.  No pretrained weights are used.
set -euo pipefail
cd /home/user

dest=data/downloads/cifar10_bin
mkdir -p "$dest"
members=(data_batch_1.bin data_batch_2.bin data_batch_3.bin data_batch_4.bin data_batch_5.bin batches.meta.txt)
missing=0
for m in "${members[@]}"; do
  [ -s "$dest/$m" ] || missing=1
done
if [ "$missing" -eq 1 ]; then
  tmp_dir=$(mktemp -d data/downloads/_cifar10_tmp.XXXX)
  archive="$tmp_dir/cifar-10-binary.tar.gz"
  curl_opts=(--location --fail --retry 3 --retry-delay 5 --connect-timeout 20 --speed-time 60 --speed-limit 1024)
  # Official host first, public mirror as fallback (both serve the same 170,052,171-byte archive).
  curl "${curl_opts[@]}" https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o "$archive" \
    || curl "${curl_opts[@]}" https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz -o "$archive"
  tar -xzf "$archive" -C "$tmp_dir" $(printf 'cifar-10-batches-bin/%s ' "${members[@]}")
  for m in "${members[@]}"; do
    mv "$tmp_dir/cifar-10-batches-bin/$m" "$dest/$m"
  done
  rm -rf "$tmp_dir"
fi
# Expected md5 of the training batches (cifar-10-binary.tar.gz, 2009 release).
md5sum -c - <<'MD5' >/dev/null
5dd7e06a14cb22eb9f671a540d1b7c25  data/downloads/cifar10_bin/data_batch_1.bin
5ea93a67294ea407fff1d09f752e9692  data/downloads/cifar10_bin/data_batch_2.bin
942cd6a4bcdd0dd3c604fbe906cb4421  data/downloads/cifar10_bin/data_batch_3.bin
ae636b3ba5c66a11e91e8cb52e771fcb  data/downloads/cifar10_bin/data_batch_4.bin
53f37980c15c3d472c316c40844f3f0d  data/downloads/cifar10_bin/data_batch_5.bin
MD5
echo "CIFAR-10 training batches ready in $dest"
