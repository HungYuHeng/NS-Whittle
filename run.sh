for algo in whittle online_whittle ns_whittle random_k; do
    for random_seed in {11..60}; do
        echo "$algo $random_seed"
    done
done > param_list.txt

for algo in ns_whittle; do
    for random_seed in {11..60}; do
        for budget_scale in 0.0; do
            echo "$algo $random_seed $budget_scale"
        done
    done
done > param_list_budget_scale.txt



# for algo in whittle online_whittle ns_whittle random_k; do
#     for random_seed in 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60; do
#         echo python run_experiment.py \
#             --algo $algo \
#             --random_seed $random_seed \
#             --T 300000 \
#             --num_episodes 1 \
#             --change_rate 1.0 \
#             --noise_std 0.1 \
#             --noise_mean 0.0 \
#             --n_arms 10 \
#             --W_ratio 0.5 \
#             --W_scale 1.0 \
#             --arm_budget_ratio  0.2 \
#             --n_states 2 \
#             --double 1 \
#             --freq_decay 1 \
#             --std_decay 0 \
#             --start_decay 500 \
#             --path "./results/2_state/"
#     done
# done | xargs -d '\n' -P 200 -I {} sh -c '{}'


# for random_seed in 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60; do
#     for W_ratio in 0.1 0.25 0.5 0.75 0.9; do
#         echo python run_experiment.py \
#             --algo ns_whittle \
#             --T 300000 \
#             --random_seed "$random_seed" \
#             --num_episodes 1 \
#             --change_rate 1.0 \
#             --noise_std 0.1 \
#             --noise_mean 0.0 \
#             --n_arms 10 \
#             --W_ratio "$W_ratio" \
#             --arm_budget_ratio  0.2 \
#             --n_states 2 \
#             --double 1 \
#             --freq_decay 1 \
#             --std_decay 0 \
#             --start_decay 500 \
#             --path "./results/2_state_W_ratio/"
#     done
# done | xargs -d '\n' -P 250 -I {} sh -c '{}'