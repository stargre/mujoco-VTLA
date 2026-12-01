#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party outputs
if [ ! -d third_party/LLaMA-Factory/.git ]; then
  git clone --branch v0.9.2 --depth 1 https://github.com/hiyouga/LLaMA-Factory.git third_party/LLaMA-Factory
fi
test "$(git -C third_party/LLaMA-Factory describe --tags --exact-match)" = v0.9.2
python -m pip install -e 'third_party/LLaMA-Factory[torch,metrics]'
python -m pip install -e .
python -m pip check
git -C third_party/LLaMA-Factory rev-parse HEAD > outputs/llamafactory-commit.txt
python -m pip freeze > outputs/train-freeze.txt
