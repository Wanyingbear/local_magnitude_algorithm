#!/usr/bin/env bash
# Usage: bash server/submit_slurm.sh [shards] [CPUs per shard] [max concurrent shards]
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
shards=${1:-80}
workers=${2:-8}
concurrent=${3:-10}
for value in "$shards" "$workers" "$concurrent"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Use positive integer arguments." >&2; exit 2; }
done
cd "$root"
mkdir -p results/k50/ten_seeds/slurm_logs
export MAG_SHARDS="$shards"
export MAG_PYTHON="${MAG_PYTHON:-$(command -v python)}"
array=$(sbatch --parsable --chdir="$root" --job-name=mag-folds \
    --cpus-per-task="$workers" --array="0-$((shards-1))%$concurrent" \
    --output="results/k50/ten_seeds/slurm_logs/train-%A_%a.log" \
    server/slurm_job.sh train)
array_id=${array%%;*}
echo "Submitted training array $array_id"
sbatch --parsable --chdir="$root" --job-name=mag-results --cpus-per-task=1 \
    --dependency="afterok:$array_id" --output="results/k50/ten_seeds/slurm_logs/report-%j.log" \
    server/slurm_job.sh report
