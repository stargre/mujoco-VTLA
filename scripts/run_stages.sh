#!/usr/bin/env bash
# Stop at first failed prerequisite. No success markers are manufactured.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
python -m pytest tests -q 2>&1 | tee outputs/unit-tests.log
python scripts/doctor.py 2>&1 | tee outputs/doctor.log
python scripts/smoke_libero.py 2>&1 | tee outputs/stage1.log
python scripts/test_tactile_physics.py 2>&1 | tee outputs/stage2.log
python scripts/smoke_insertion.py 2>&1 | tee outputs/stage3.log
python scripts/collect.py --count 100 --allow-intermediate-tactile 2>&1 | tee outputs/collect100.log
python scripts/prepare_data.py 2>&1 | tee outputs/prepare.log
echo '100-sample pipeline completed. Inspect outputs and optical-sensor limitations before scaling.'
