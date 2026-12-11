#!/bin/bash
#SBATCH --job-name=xwc-dl
#SBATCH --account=nn8106k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/work/projects/nn8106k/siyan/cross-windcast/logs/download_%j.out
# Hourly data for 0-36 h forecasts, with the WindCast v1 downloaders (accel nodes reach the
# internet through the proxy; one stream per archive, as v1 slurm/download.slurm):
#   mnst     MET Nordic v4 u10 / v10, stations window (ROOT/metnordic_st), every hour
#   meps_h   MEPS leads 13-17, 19-23, 25-29, 31-35 h (ROOT/meps_h; 0-12, 18, 24, 30, 36 h are in ROOT/meps)
#   arome_h  the same for AROME-Arctic (ROOT/arome_arctic_h)
# Files on disk are skipped, so the 6-hourly MET Nordic files and the existing _h runs are
# not fetched again. A stream that has not printed "done:" when the job nears its limit is
# resumed by a resubmitted job, at most MAX_RESUBMIT times.
#   sbatch slurm/download_hourly.slurm                 # all streams
#   sbatch slurm/download_hourly.slurm mnst            # some streams
#   START=2025-04-01 END=2026-12-10 sbatch slurm/download_hourly.slurm
set -uo pipefail
ulimit -c 0
V1=/cluster/home/siyan/github/windcast
SELF=/cluster/home/siyan/github/cross-windcast/slurm/download_hourly.slurm
PY=/cluster/projects/nn8106k/siyan/envs/wfno-arm312/bin/python
W=/cluster/work/projects/nn8106k/siyan/windcast
MAX_RESUBMIT=${MAX_RESUBMIT:-6}
N=${RESUBMIT_COUNT:-0}
START_MN=${START:-2024-03-01}
START_NWP=${START:-2024-02-28}
END=${END:-2026-12-10}
cd "$V1"
export PYTHONPATH="$V1" OMP_NUM_THREADS=1
STREAMS=("$@")
[ ${#STREAMS[@]} -eq 0 ] && STREAMS=(mnst meps_h arome_h)

LEADS_H="--leads 13 14 15 16 17 19 20 21 22 23 25 26 27 28 29 31 32 33 34 35"
declare -A CMD LOG
CMD[mnst]="scripts/download_metnordic.py --window stations --start $START_MN --end $END --hours $(seq -s ' ' 0 23)"
LOG[mnst]=$W/metnordic_st/logs/dl_hourly.log
CMD[meps_h]="scripts/download_meps.py --start $START_NWP --end $END $LEADS_H --out $W/meps_h"
LOG[meps_h]=$W/meps_h/logs/dl_hourly.log
CMD[arome_h]="scripts/download_meps.py --model arome_arctic --start $START_NWP --end $END $LEADS_H --out $W/arome_arctic_h"
LOG[arome_h]=$W/arome_arctic_h/logs/dl_hourly.log

echo "job $SLURM_JOB_ID on $(hostname), streams: ${STREAMS[*]}, $START_MN / $START_NWP .. $END, resubmit $N/$MAX_RESUBMIT"
declare -A PID
for s in "${STREAMS[@]}"; do
  mkdir -p "$(dirname "${LOG[$s]}")"
  echo "=== job $SLURM_JOB_ID $(date -Is) start" >> "${LOG[$s]}"
  $PY -u ${CMD[$s]} >> "${LOG[$s]}" 2>&1 &
  PID[$s]=$!
done

# stop the streams a few minutes before the time limit, so the resubmission happens here
LIMIT=$(( $(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }') - 600 ))
while :; do
  alive=0
  for s in "${STREAMS[@]}"; do kill -0 "${PID[$s]}" 2>/dev/null && alive=1; done
  [ $alive -eq 0 ] && break
  if [ "$(date +%s)" -ge "$LIMIT" ]; then
    echo "$(date -Is) time limit near, stopping streams"
    for s in "${STREAMS[@]}"; do kill "${PID[$s]}" 2>/dev/null; done
    sleep 30
    break
  fi
  sleep 60
done

left=()
for s in "${STREAMS[@]}"; do
  last=$(grep -E "^done:|^=== job" "${LOG[$s]}" | tail -n 1)
  echo "$s: ${last:-no output}"
  [[ "$last" == done:* ]] || left+=("$s")
done
if [ ${#left[@]} -gt 0 ] && [ "$N" -lt "$MAX_RESUBMIT" ]; then
  echo "resubmitting for: ${left[*]}"
  RESUBMIT_COUNT=$((N + 1)) MAX_RESUBMIT=$MAX_RESUBMIT sbatch --export=ALL "$SELF" "${left[@]}"
elif [ ${#left[@]} -gt 0 ]; then
  echo "not finished after $MAX_RESUBMIT resubmissions: ${left[*]}"
else
  echo "all streams done"
fi
