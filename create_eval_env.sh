#!/usr/bin/env bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Create the conda environment of the evaluation harness (both prediction tasks).
#
# Usage: bash create_eval_env.sh [env_name]   (default env_name: bigobench-eval)

set -eo pipefail

env_name="${1:-bigobench-eval}"

if ! command -v conda &> /dev/null; then
    echo "Conda not found! Please install Conda and make sure that it is available in your PATH." >&2
    exit 1
fi

echo "Creating the '$env_name' conda environment..."
conda create --yes --name "$env_name" python=3.10

eval "$($(conda info --base)/bin/conda shell.bash hook)"
conda activate "$env_name"

pip install numpy tenacity openai anthropic httpx fire matplotlib

cat << EOF

Done!
To activate the environment, run 'conda activate $env_name'.
EOF
