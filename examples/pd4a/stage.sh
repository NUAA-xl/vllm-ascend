#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage the two committed source trees with the compatible r406 native extensions.
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "usage: bash stage.sh VLLM_CHECKOUT ASCEND_CHECKOUT NEW_STAGE_DIR" >&2
    exit 2
fi
stage=$3
runtime=/vllm-workspace
ascend=$runtime/vllm-ascend/vllm_ascend
test -f "$runtime/vllm/vllm/_version.py"
test -f "$ascend/_build_info.py"
test -d "$ascend/_cann_ops_custom/vendors"
test -d "$ascend/lib"
mkdir "$stage"
git -C "$1" archive HEAD vllm | tar -xf - -C "$stage"
git -C "$2" archive HEAD vllm_ascend | tar -xf - -C "$stage"
test -f "$stage/vllm/v1/hisparse/imported_pages.py"
test -f "$stage/vllm_ascend/distributed/kv_transfer/pd_pool/pd4a_connector.py"
cp "$runtime/vllm/vllm/_version.py" "$stage/vllm/"
cp "$ascend"/{_build_info.py,_version.py} "$stage/vllm_ascend/"
for lib in "$ascend"/*.so "$ascend"/lib; do
    ln -s "$lib" "$stage/vllm_ascend/"
done
mkdir -p "$stage/vllm_ascend/_cann_ops_custom"
ln -s "$ascend/_cann_ops_custom/vendors" "$stage/vllm_ascend/_cann_ops_custom/"
git -C "$1" rev-parse HEAD
git -C "$2" rev-parse HEAD
