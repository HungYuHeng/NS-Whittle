#!/bin/bash
#SBATCH --job-name=experiment_array
#SBATCH --array=1-250       
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/task_%A_%a.out
#SBATCH --error=logs/task_%A_%a.err
#SBATCH --account=gts-kwang692-paid

# 讀取對應參數組合
PARAMS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" param_list_budget_scale.txt)
set -- $PARAMS
algo=$1
random_seed=$2
budget_scale=$3
# 執行實驗
python run_experiment.py \
    --algorithm $algo \
    --random_seed $random_seed \
    --T 300000 \
    --num_episodes 1 \
    --change_rate 1.0 \
    --noise_std 0.1 \
    --noise_mean 0.0 \
    --n_arms 10 \
    --W_ratio 0.5 \
    --W_scale 1.0 \
    --budget_scale $budget_scale \
    --arm_budget_ratio  0.2 \
    --n_states 2 \
    --double 1 \
    --freq_decay 1 \
    --std_decay 0 \
    --start_decay 500 \
    --path "./results/2_state/"

