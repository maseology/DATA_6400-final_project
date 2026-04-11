#!/bin/bash

N_ENSEMBLE=9
BASE_SEED=1000
SCRIPT="LSTM-global-concat.py"

MAX_JOBS=2   # number of parallel runs

for ((i=1; i<=N_ENSEMBLE; i++)); do
    ENSEMBLE_ID=$(printf "%02d" $i)
    SEED=$((BASE_SEED + i * 7919))

    echo "============================================================"
    echo "Launching member $ENSEMBLE_ID with seed $SEED"
    echo "============================================================"

    python $SCRIPT --ensemble_id $ENSEMBLE_ID --seed $SEED

    # # stop if a run fails
    # if [ $? -ne 0 ]; then
    #     echo "Run $ENSEMBLE_ID failed. Exiting."
    #     exit 1
    # fi

done

# wait for all remaining jobs
wait

echo "All ensemble runs completed."