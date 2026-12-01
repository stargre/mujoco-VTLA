#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info[:3] == (3,8,13), sys.version'
mkdir -p third_party
if [ ! -d third_party/LIBERO/.git ]; then
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
fi
git -C third_party/LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
test "$(git -C third_party/LIBERO rev-parse HEAD)" = 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install torch==1.11.0 torchvision==0.12.0 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r third_party/LIBERO/requirements.txt mujoco==2.3.7 numba==0.58.1
python -m pip install --no-deps -e third_party/LIBERO
python -m pip install -e .
python -m pip check
python scripts/doctor.py
