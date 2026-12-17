#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

source .venv/bin/activate

export PYTHONPATH="$PWD/mission/src:${PYTHONPATH:-}"
export CYCLO_TORCHSCRIPT="$PWD/models/actor_1216_7400_verified.ts"
export CYCLO_SIM2REAL="$PWD/configs/cyclo_1216_sim2real.yaml"
export CYCLO_TRAIN_ENV_CFG="$PWD/configs/cyclo_1216_env.yaml"
export CYCLO_SENSOR_REFERENCE_Z_OFFSET=0.0
export CYCLO_HISTORY_LAYOUT=term-major
export CYCLO_ALIGN_ROBOT=1

mkdir -p mission/logs

case "${1:-teleop}" in
    auto)
        python mission/scripts/run_course.py \
            --policy k1_course.terrain_policy:make_policy \
            --fall dnf \
            --csv mission/logs/auto_result.csv
        ;;
    teleop)
        python mission/scripts/run_course.py \
            --policy k1_course.terrain_policy:make_policy \
            --teleop \
            --fall respawn \
            --csv mission/logs/teleop_result.csv
        ;;
    *)
        echo "Usage: ./run_demo.sh [auto|teleop]"
        exit 1
        ;;
esac
