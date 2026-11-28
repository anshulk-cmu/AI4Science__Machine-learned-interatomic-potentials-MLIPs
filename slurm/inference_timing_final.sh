#!/bin/bash
# Inference timing of the final checkpoints of the 8 long runs (seed 0) on one H100 of Babel, with the protocol of
# docs/inference-timing.md (scripts/inference_timing.py: the same pilot validation inputs, 5 warm-up and 25 timed calls,
# float32, graph, energy, energy plus forces), plus Element and Global with merged experts (--merge).
#   sbatch --job-name=mlip_timing_final --output=/data/user_data/anshulk/mlip/logs/mlip_timing_final_%j.out slurm/inference_timing_final.sh
# Seed 0 is the default; SEED=<n>,RUNS_DIR=... as in eval_rows.sh. DRY_RUN=1 prints the checkpoints and the output and stops.
# A requeue after a preemption starts the timing again in a new folder.
#SBATCH --account=bapoczos
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-gpu=2
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --exclude=babel-l9-32
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=anshulk@andrew.cmu.edu
umask 002
export PYTHONNOUSERSITE=1
set -uo pipefail
trap 'echo "signal at $(date)"; exit 0' USR1 TERM
SHARED=${SHARED:-/data/user_data/anshulk/mlip}
RUNS_DIR=${RUNS_DIR:-$SHARED/runs}
SEED=${SEED:-0}
REPO=${REPO:-$SHARED/code-babel/AI4Science-MLIPs}
PY=${PY:-/home/anshulk/mlipEnv/bin/python}
VARIANTS="dense dense_scaled global_frozen global element local6 local_global local12"
OUT=$SHARED/eval/timing_final_s${SEED}_${SLURM_JOB_ID:-manual}${SLURM_RESTART_COUNT:+r$SLURM_RESTART_COUNT}
CKPTS=()
for v in $VARIANTS; do
  c=$(ls $RUNS_DIR/long_${v}_s${SEED}_400000/train/*/checkpoints/final/inference_ckpt.pt) || exit 1
  CKPTS+=(--ckpt "$v:$SEED:$c")
done
if [ -n "${DRY_RUN:-}" ]; then printf '%s\n' "${CKPTS[@]}"; echo "output $OUT/inference_timing_final.csv"; exit 0; fi
mkdir -p "$OUT/work"
# work in a copy, so a code update during the job cannot change it (the loader imports training/ and local_routing/)
cp -r "$REPO/scripts" "$REPO/training" "$REPO/local_routing" "$REPO/configs" "$REPO/manifests" "$OUT/work/" || exit 1
cd "$OUT/work"
export FAIRCHEM_CACHE_DIR=$SHARED/cache/fairchem WARP_CACHE_PATH=$SHARED/cache/warp
NODE=$(hostname -s)
{
  echo "$(date) node $NODE job ${SLURM_JOB_ID:-} restart ${SLURM_RESTART_COUNT:-0} code $(git -C "$REPO" rev-parse --short HEAD)"
  echo "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tr '\n' ';')"
  echo "other compute processes on this GPU before the run: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  echo "jobs on node $NODE at start (all users): $(squeue -h -w "$NODE" -o '%i' | wc -l)"
} | tee "$OUT/summary.txt"
$PY -u -B scripts/inference_timing.py run --out "$OUT/inference_timing_final.csv" --src "$SHARED/data/omol25/val" \
  --rows manifests/pilot_val_5k.txt --merge "${CKPTS[@]}" > "$OUT/inference_timing_final.log" 2>&1 &
wait $!
RC=$?
echo "$(date) exit $RC; jobs on node $NODE at end (all users): $(squeue -h -w "$NODE" -o '%i' | wc -l)" | tee -a "$OUT/summary.txt"
exit $RC
