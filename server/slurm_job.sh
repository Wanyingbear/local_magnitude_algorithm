#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$1" in
    train)
        "$MAG_PYTHON" -B -u -m pipeline.repeated_task2 --workers "$SLURM_CPUS_PER_TASK" \
            --shard-count "$MAG_SHARDS" --shard-index "$SLURM_ARRAY_TASK_ID"
        ;;
    report)
        "$MAG_PYTHON" -B run_experiment.py report
        ;;
    *) echo "Expected train or report" >&2; exit 2 ;;
esac
