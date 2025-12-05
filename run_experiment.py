import argparse
from non_stationary_rmab import NonStationaryRestlessBandit
from whittle_index import WhittleIndexPolicy
from ns_whittle import NSWhittleIndexPolicy

from online_whittle import OnlineWhittleIndexPolicy
import numpy as np
from tqdm import tqdm   
import pickle
import os
from no_action_policy import NoActionPolicy, RandomKPolicy

def generate_transition_budget(T, tatal_budget):
    transition_budget = np.zeros(T)
    for t in range(T):
        transition_budget[t] = np.random.uniform(0, 0.1)
    return transition_budget * tatal_budget/sum(transition_budget)

if __name__ == '__main__':
    os.makedirs("results", exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', type=str,
                        help='Algorithm to use: whittle or ns_whittle or online_whittle or no_action or random_k', 
                        default='ns_whittle')
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--num_episodes', type=int, default=1)
    parser.add_argument('--U', type=int, default=10) 
    parser.add_argument('--delta', type=float, default=0.1)
    parser.add_argument('--lambda_0', type=float, default=0.0)
    parser.add_argument('--max_iterations', type=int, default=10)
    parser.add_argument('--tolerance', type=float, default=1e-3)
    parser.add_argument('--learning_rate', type=float, default=0.1)
    parser.add_argument('--n_arms', type=int, default=10)
    parser.add_argument('--arm_budget_ratio', type=float, default=0.2)
    parser.add_argument('--n_states', type=int, default=2)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--T', type=int, default=1000) 
    parser.add_argument('--noise_std', type=float, default=0.1)
    parser.add_argument('--noise_mean', type=float, default=0.0)
    parser.add_argument('--change_rate', type=float, default=0.5)
    parser.add_argument('--freq_decay', type=int, default=0)
    parser.add_argument('--std_decay', type=int, default=0)
    parser.add_argument('--num_processes', type=int, default=None, help='Number of processes to use. Default is number of CPU cores.')
    parser.add_argument('--W_ratio', type=float, default=0.5, help='W ratio')
    parser.add_argument('--W_scale', type=float, default=1.0, help='W scale')
    parser.add_argument('--double', type=int, default=1, help='double trick')
    parser.add_argument('--path', type=str, default='./results/')
    parser.add_argument('--start_decay', type=int, default=500)
    parser.add_argument('--budget_scale', type=float, default=0.0, help='budget scale')

    
    os.environ["OMP_NUM_THREADS"] = str(8)  # OpenMP
    os.environ["MKL_NUM_THREADS"] = str(8)  # MKL
    os.environ["NUMEXPR_NUM_THREADS"] = str(8)  # Numexpr
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(8)  # VecLib
    args = parser.parse_args()
    os.makedirs(args.path, exist_ok=True)
    
    for episode in range(args.num_episodes):
        
        env = NonStationaryRestlessBandit(
            n_arms=args.n_arms,
            n_states=args.n_states,
            seed=args.random_seed + episode,
            gamma=args.gamma,
            T=args.T,
            budget=int(args.n_arms*args.arm_budget_ratio),
            noise_std = args.noise_std,
            noise_mean = args.noise_mean,
            change_rate = args.change_rate,
            freq_decay = args.freq_decay,
            std_decay = args.std_decay,
            start_decay = args.start_decay
        )
        state = env.state.copy()
        
        record = {"reward": [], "transition_active_true": [], "transition_active_pred": [],  
                "transition_passive_true": [], "transition_passive_pred": [], "action": [], "info": []}
        record["budget"] = env.transition_budget

        # Select policy
        if args.algorithm == 'whittle':
            policy = WhittleIndexPolicy(
                env,
                max_iterations=args.max_iterations,
                tolerance=args.tolerance,
            )
        elif args.algorithm == 'ns_whittle':
            policy = NSWhittleIndexPolicy(
                env,
                U=args.U,
                delta=args.delta,
                lambda_0=args.lambda_0,
                max_iterations=args.max_iterations,
                tolerance=args.tolerance,
                learning_rate=args.learning_rate,
                W_ratio=args.W_ratio,
                W_scale=args.W_scale,
                double=args.double,
                budget_scale=args.budget_scale
            )
        elif args.algorithm == 'online_whittle':
            policy = OnlineWhittleIndexPolicy(
                env,
                U=args.U,
                delta=args.delta,
                lambda_0=args.lambda_0,
                max_iterations=args.max_iterations,
                tolerance=args.tolerance,
                learning_rate=args.learning_rate,
            )
        elif args.algorithm == 'no_action':
            policy = NoActionPolicy(args.n_arms)
            policy.estimated_transitions_active = env.pre_generated_transitions_active[0]
            policy.estimated_transitions_passive = env.pre_generated_transitions_passive[0]
        elif args.algorithm == 'random_k':
            policy = RandomKPolicy(args.n_arms, int(args.n_arms*args.arm_budget_ratio))
            policy.estimated_transitions_active = env.pre_generated_transitions_active[0]
            policy.estimated_transitions_passive = env.pre_generated_transitions_passive[0]
        else:
            raise ValueError(f"Unknown algorithm: {args.algorithm}")

        filename = f"{args.path}{args.algorithm}_double_{args.double}_T_{args.T}_n_arms_{args.n_arms}_n_states_{args.n_states}_noise_std_{args.noise_std}_noise_mean_{args.noise_mean}_W_ratio_{args.W_ratio}_W_scale_{args.W_scale}_budget_scale_{args.budget_scale}_change_rate_{args.change_rate}_freq_decay_{args.freq_decay}_std_decay_{args.std_decay}_start_decay_{args.start_decay}_random_seed_{args.random_seed}_episode_{episode}.pkl"
        for t in tqdm(range(args.T), desc=f"Episode {episode}"):
            action = policy.get_action(state)

            # record["transition_active_true"].append(env.pre_generated_transitions_active[t])
            # record["transition_active_pred"].append(policy.estimated_transitions_active)
            # record["transition_passive_true"].append(env.pre_generated_transitions_passive[t])
            # record["transition_passive_pred"].append(policy.estimated_transitions_passive)

            next_state, reward, done, info = env.step(action)

            policy.update_history(state, action, next_state, reward, time_step = t)
            state = next_state
            record["reward"].append(sum(reward))
            record["action"].append(action)
            # Save results
            # if t % 100 == 0:
            #     pickle.dump(record, open(filename, "wb"))
        record["budget_violation_time"] = env.budget_violation_time
        print(f"Episode {episode} - Total reward: {sum(record['reward'])}")
        
        
        state = env.reset(args.random_seed + episode + 1)
        # Save results
        pickle.dump(record, open(filename, "wb"))

    print("All episodes completed!")
