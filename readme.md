# Non-Stationary Restless Multi-Armed Bandit

This repository contains code for implementing and evaluating algorithms for non-stationary restless multi-armed bandit (RMAB) problems.

## Overview

The non-stationary RMAB problem involves:
- Multiple arms that evolve according to Markov decision processes
- Transition probabilities that change over time
- Limited budget to activate arms at each timestep
- Goal of maximizing cumulative reward

## Algorithms

The following algorithms are implemented:

- **Whittle Index Policy**: Optimal policy for RMABs, and is used to compute regret
- **Online Whittle**: Online learning version of Whittle index
- **NS-Whittle**: Adaptation of Online Whittle index for non-stationary settings (Ours)
- **Random-K**: Random selection of K arms
- **No-Action**: Baseline policy that takes no actions

## Usage

Run experiments using: run.sh


##

# sbatch run_experiments.slurm
# sbatch run_experiments_budget_scale.slurm
# squeue -u $USER
# scancel -u $USER
# pace-quota



