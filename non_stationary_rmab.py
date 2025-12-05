import numpy as np
from typing import List, Tuple, Optional, Dict
import random
from tqdm import tqdm

class NonStationaryRestlessBandit():
    
    def __init__(self, n_arms: int, n_states: int, budget: int, T: int,
                 gamma: float = 0.9, noise_std: float = 0.1, seed: int = None, 
                 noise_mean: float = 0.0, change_rate: float = 0.5, 
                 freq_decay: int = 0, std_decay: int = 0, start_decay: int = 100):
        """
        Initialize a non-stationary restless multi-armed bandit environment.
        
        Args:
            n_arms: Number of arms in the bandit
            n_states: Number of states per arm
            budget: Maximum number of arms that can be pulled in each round
            transition_budget: List of budgets for each time step, generated from N(0,1)
            gamma: Discount factor for future rewards
            noise_std: Standard deviation of the Gaussian noise added to rewards
        """
        super(NonStationaryRestlessBandit, self).__init__()
        
        # Store parameters
        self.n_arms = n_arms
        self.n_states = n_states
        self.budget = budget
        self.T = T
        self.gamma = float(gamma)
        self.noise_std = noise_std
        self.noise_mean = noise_mean
        self.change_rate = change_rate
        self.freq_decay = freq_decay
        self.std_decay = std_decay
        self.start_decay = start_decay
        # Set seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        # Initialize transition matrices and rewards for both active and passive actions
        self.rewards_active = []  # Rewards when arm is pulled
        self.rewards_passive = []  # Rewards when arm is not pulled

        for _ in range(self.n_arms):
            # Random rewards for each state and action
            R_active = np.sort(np.random.rand(self.n_states))
            # R_passive = np.random.rand(self.n_states) * 0  # Passive rewards are typically lower
            self.rewards_active.append(R_active)
            self.rewards_passive.append(R_active)
            
        # Track time step
        self.time_step = 0

        # Count the time of budget violation
        self.budget_violation_time = 0
        
        # Generate the state transition 
        self.generate_transitions()

        # Initialize state
        self.state = np.zeros(self.n_arms, dtype=int)
        
    def reset(self, seed: int = None) -> np.ndarray:
        """
        Reset the environment to initial state.
        """
        
        # Set seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        # Initialize transition matrices and rewards for both active and passive actions
        self.rewards_active = []  # Rewards when arm is pulled
        self.rewards_passive = []  # Rewards when arm is not pulled
        
        for _ in range(self.n_arms):
            # Random rewards for each state and action
            R_active = np.sort(np.random.rand(self.n_states)) 
            R_active = (R_active - np.min(R_active))/ (np.max(R_active) - np.min(R_active))
            # R_passive = np.random.rand(self.n_states) * 0  # Passive rewards are typically lower
            self.rewards_active.append(R_active)
            self.rewards_passive.append(R_active)
            
        # Track time step
        self.time_step = 0

        # Count the time of budget violation
        self.budget_violation_time = 0
        
        # Generate the state transition 
        self.generate_transitions()

        # Initialize state
        self.state = np.zeros(self.n_arms, dtype=int)

        return self.state.copy()
    def probability_to_logit(self, probability):
        """
        Convert probability to logit
        
        Args:
            probability: float between 0 and 1
            
        Returns:
            logit: float (can be any real number)
        """
        return np.log(probability / (1 - probability))


    def logits_to_probabilities(self, logits):
        """
        Convert array of logits to probabilities using softmax
        
        Args:
            logits: numpy array of logits
            
        Returns:
            probabilities: numpy array of probabilities that sum to 1
        """
        # Apply softmax: exp(logit) / sum(exp(logit))
        exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
        probabilities = exp_logits / np.sum(exp_logits)
        return probabilities
    
    def prob_n_less_m(self, n_probs, m_probs):
        n_probs = self.logits_to_probabilities(n_probs)
        m_probs = self.logits_to_probabilities(m_probs)
        prob = 0.0
        for i in range(self.n_states):
            for j in range(i, self.n_states):
                prob += n_probs[i] * m_probs[j]
        return prob
    
    def generate_transitions(self):
        # Initialize current transition with indexibility
        self.current_transitions_active = np.zeros((self.n_arms, self.n_states, self.n_states)) 
        self.current_transitions_passive = np.zeros((self.n_arms, self.n_states, self.n_states))
        for arm in range(self.n_arms):
            for i in range(self.n_states):
                # Indices for neighbors
                left = i - 1 if i > 0 else i
                right = i + 1 if i < self.n_states - 1 else i

                # Active: right > left
                if left == i and right == i:
                    # Only one state
                    self.current_transitions_active[arm, i, i] = 1.0
                elif left == i:
                    # At left boundary
                    self.current_transitions_active[arm, i, i] = 0.2
                    self.current_transitions_active[arm, i, right] = 0.8
                elif right == i:
                    # At right boundary
                    self.current_transitions_active[arm, i, left] = 0.2
                    self.current_transitions_active[arm, i, i] = 0.8
                else:
                    self.current_transitions_active[arm, i, left] = 0.2
                    self.current_transitions_active[arm, i, i] = 0.2
                    self.current_transitions_active[arm, i, right] = 0.6

                # Passive: left > right
                if left == i and right == i:
                    self.current_transitions_passive[arm, i, i] = 1.0
                elif left == i:
                    self.current_transitions_passive[arm, i, i] = 0.8
                    self.current_transitions_passive[arm, i, right] = 0.2
                elif right == i:
                    self.current_transitions_passive[arm, i, left] = 0.8
                    self.current_transitions_passive[arm, i, i] = 0.2
                else:
                    self.current_transitions_passive[arm, i, left] = 0.6
                    self.current_transitions_passive[arm, i, i] = 0.2
                    self.current_transitions_passive[arm, i, right] = 0.2

            
        # Convert current transitions to logits
        active_logits = np.zeros((self.n_arms, self.n_states, self.n_states))
        passive_logits = np.zeros((self.n_arms, self.n_states, self.n_states))

        


        # Pre-generate all transitions with proper shape
        self.pre_generated_logits_active = np.zeros((self.T, self.n_arms, self.n_states, self.n_states))
        self.pre_generated_logits_passive = np.zeros((self.T, self.n_arms, self.n_states, self.n_states))
        self.pre_generated_transitions_active = np.zeros((self.T, self.n_arms, self.n_states, self.n_states))
        self.pre_generated_transitions_passive = np.zeros((self.T, self.n_arms, self.n_states, self.n_states))

        for arm in range(self.n_arms):
            for state in range(self.n_states):
                active_logits[arm, state, :] = self.probability_to_logit(self.current_transitions_active[arm, state, :] + 1e-10)
                passive_logits[arm, state, :] = self.probability_to_logit(self.current_transitions_passive[arm, state, :] + 1e-10)
        active_logits = active_logits / np.linalg.norm(active_logits)
        passive_logits = passive_logits / np.linalg.norm(passive_logits)

        self.pre_generated_logits_active[0, :, :, :] = active_logits
        self.pre_generated_logits_passive[0, :, :, :] = passive_logits

        for arm in range(self.n_arms):
            for state in range(self.n_states):
                self.pre_generated_transitions_active[0, arm, state, :] = self.logits_to_probabilities(active_logits[arm, state, :])
                self.pre_generated_transitions_passive[0, arm, state, :] = self.logits_to_probabilities(passive_logits[arm, state, :])
        
        # Track the total variation used
        T_candidate = [self.start_decay*(2**i) for i in range(1000)]
        self.transition_budget = np.zeros((self.n_arms, self.T))
        for t in tqdm(range(1, self.T)):
            
            if t in T_candidate:
                if self.freq_decay:
                    self.change_rate = self.change_rate * 0.5
                if self.std_decay:
                    self.noise_std = self.noise_std * 0.5
            
            for arm in range(self.n_arms):
                for state in range(self.n_states):
                    # Add Gaussian noise to logits
                    # sample a boolean value with probability self.change_rate  
                    change = random.random() < self.change_rate
                    if not change:
                        # sample a new transition matrix
                        active_logits_perturbed = self.pre_generated_logits_active[t-1, arm, state, :] 
                        passive_logits_perturbed = self.pre_generated_logits_passive[t-1, arm, state, :] 
                        active_logits_perturbed = active_logits_perturbed / np.linalg.norm(active_logits_perturbed)
                        passive_logits_perturbed = passive_logits_perturbed / np.linalg.norm(passive_logits_perturbed)
                    else:
                        # sample a new transition matrix
                        active_logits_perturbed = self.pre_generated_logits_active[t-1, arm, state, :] + np.random.normal(0, self.noise_std, size=(self.n_states))
                        passive_logits_perturbed = self.pre_generated_logits_passive[t-1, arm, state, :] + np.random.normal(0, self.noise_std, size=(self.n_states))
                        active_logits_perturbed = active_logits_perturbed / np.linalg.norm(active_logits_perturbed)
                        passive_logits_perturbed = passive_logits_perturbed / np.linalg.norm(passive_logits_perturbed)
                        
                        # rejection sampling
                        while self.prob_n_less_m(passive_logits_perturbed, active_logits_perturbed) < self.prob_n_less_m(active_logits_perturbed, passive_logits_perturbed):
                            active_logits_perturbed = self.pre_generated_logits_active[t-1, arm, state, :] + np.random.normal(0, self.noise_std, size=(self.n_states))
                            passive_logits_perturbed = self.pre_generated_logits_passive[t-1, arm, state, :] + np.random.normal(0, self.noise_std, size=(self.n_states))
                            active_logits_perturbed = active_logits_perturbed / np.linalg.norm(active_logits_perturbed)
                            passive_logits_perturbed = passive_logits_perturbed / np.linalg.norm(passive_logits_perturbed)

                    self.pre_generated_logits_active[t, arm, state, :] = active_logits_perturbed
                    self.pre_generated_logits_passive[t, arm, state, :] = passive_logits_perturbed
                    self.pre_generated_transitions_active[t, arm, state, :] = self.logits_to_probabilities(active_logits_perturbed)
                    self.pre_generated_transitions_passive[t, arm, state, :] = self.logits_to_probabilities(passive_logits_perturbed)
                # Get the budget for the current time step
                self.transition_budget[arm, t] = max(
                    np.max(np.sum(np.abs(self.pre_generated_transitions_active[t, arm] - self.pre_generated_transitions_active[t-1, arm]), axis=1)),
                    np.max(np.sum(np.abs(self.pre_generated_transitions_passive[t, arm] - self.pre_generated_transitions_passive[t-1, arm]), axis=1))
                )
                if self.transition_budget[arm, t] == np.inf:
                    raise ValueError(f"Transition budget is infinite at time {t} for arm {arm}")
                
        self.current_transitions_active = self.pre_generated_transitions_active[0]
        self.current_transitions_passive = self.pre_generated_transitions_passive[0]

    def _update_transitions(self, arm, state, action):
        """
        Update transition matrices within the budget constraint for the current time step.
        """
        # Get the current transition matrix
        current_transitions = self.current_transitions_active[arm][state] if action == 1 else self.current_transitions_passive[arm][state]
        if self.noise_std == 0.0:
            return current_transitions
        # Generate random perturbations 
        perturbation = np.random.normal(self.noise_mean, self.noise_std, size=(self.n_states))
        
        # For active transitions, to ensure positive propability
        perturbation = np.maximum(perturbation, -current_transitions)
        
        # Calculate total variation
        perturbation = np.array(perturbation)

        
        # Update active transitions without pre-normalization of perturbation
        current_transitions = np.clip(current_transitions + perturbation, 0.01, 1)
        # Normalize after adding perturbation
        current_transitions = (current_transitions) / (current_transitions).sum(axis=0, keepdims=True)
        # if np.isnan(current_transitions_temp).any():
        #     current_transitions_temp = (current_transitions + 0.0001) / (current_transitions + 0.0001).sum(axis=0, keepdims=True)
        # current_transitions = current_transitions_temp
            
        return current_transitions
    
    def get_reward(self, arm: int, action: int) -> float:
        """
        Get the reward for pulling an arm, with added random noise.
        """
        # Select reward based on action
        base_reward = self.rewards_active[arm][self.state[arm]] if action == 1 else self.rewards_passive[arm][self.state[arm]]
        noise = np.random.normal(0, 0.1)
        return base_reward # + noise
    
    def step(self, actions: List[int]) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.
        """
        if sum(actions) > self.budget:
            self.budget_violation_time += 1
            # raise ValueError(f"Action budget exceeded. Budget: {self.budget}, Actions: {sum(actions)}")
        
        # Calculate rewards with noise
        rewards = [self.get_reward(i, a) for i, a in enumerate(actions)]
        
        # Update states using appropriate transition matrices based on actions
        for arm in range(self.n_arms):
            current_state = self.state[arm]
            # Select transition matrix based on action
            transition_matrix = self.current_transitions_active[arm] if actions[arm] == 1 else self.current_transitions_passive[arm]
            next_state = np.random.choice(
                self.n_states,
                p=transition_matrix[current_state]
            )
            self.state[arm] = next_state
        
        # Update transitions using pre-generated arrays
        self.time_step += 1
        if self.time_step < self.T:
            self.current_transitions_active = self.pre_generated_transitions_active[self.time_step]
            self.current_transitions_passive = self.pre_generated_transitions_passive[self.time_step]
        
        # The environment never terminates
        done = False
        
        # Additional information
        info = {
            'rewards': rewards,
            'actions': actions,
            'current_budget': [self.transition_budget[n][self.time_step - 1] for n in range(self.n_arms)] if self.time_step > 0 else [0.0 for _ in range(self.n_arms)]
        }
        
        # for computing regret
        return self.state.copy(), rewards, done, info
    
    def compute_regret(self, policy) -> float:
        """
        Compute the regret for a given policy.
        """
        V_optimal = self.compute_optimal_value_function()
        V_policy = self.compute_policy_value_function(policy)
        return np.sum(V_optimal - V_policy, axis=0)[self.state]

    def compute_optimal_value_function(self, max_iterations: int = 1000, tolerance: float = 1e-6) -> np.ndarray:
        """
        Compute the optimal value function using value iteration.
        
        Args:
            time_step: Current time step to compute value function for
            max_iterations: Maximum number of iterations for value iteration
            tolerance: Convergence tolerance
            
        Returns:
            Optimal value function for each state
        """
        # Initialize value function
        V = np.zeros((self.n_arms, self.n_states))
        
        for _ in range(max_iterations):
            V_prev = V.copy()
            
            # For each arm
            for arm in range(self.n_arms):
                # For each state
                for state in range(self.n_states):
                    # Get transition matrices for current time step
                    P_active = self.current_transitions_active[arm, state]
                    P_passive = self.current_transitions_passive[arm, state]
                    
                    # Compute value for both actions
                    V_active = self.rewards_active[arm][state] + self.gamma * np.sum(P_active * V_prev[arm])
                    V_passive = self.rewards_passive[arm][state] + self.gamma * np.sum(P_passive * V_prev[arm])
                    
                    # Take maximum over actions
                    V[arm, state] = max(V_active, V_passive)
            
            # Check convergence
            if np.max(np.abs(V - V_prev)) < tolerance:
                break
                
        return V

    def compute_policy_value_function(self, policy, 
                                    max_iterations: int = 1000, tolerance: float = 1e-6) -> np.ndarray:
        """
        Compute the value function under a given policy (action_list).
        
        Args:
            time_step: Current time step to compute value function for
            action_list: List of actions to take in each state
            max_iterations: Maximum number of iterations for value iteration
            tolerance: Convergence tolerance
            
        Returns:
            Value function under the policy for each state
        """
        # Initialize value function
        V = np.zeros((self.n_arms, self.n_states))
        
        for _ in range(max_iterations):
            V_prev = V.copy()
            
            # For each arm
            for arm in range(self.n_arms):
                # For each state
                for state in range(self.n_states):
                    # Get action for this state
                    action = policy.get_action(state)
                    
                    # Get transition matrix based on action
                    P = (self.current_transitions_active[arm, state] if action == 1 
                         else self.current_transitions_passive[arm, state])
                    
                    # Get reward based on action
                    R = (self.rewards_active[arm][state] if action == 1 
                         else self.rewards_passive[arm][state])
                    
                    # Compute value
                    V[arm, state] = R + self.gamma * np.sum(P * V_prev[arm])
            
            # Check convergence
            if np.max(np.abs(V - V_prev)) < tolerance:
                break
                
        return V

    def compute_value_difference(self, action_list: List[int]) -> float:
        """
        Compute the difference between optimal value function and policy value function.
        
        Args:
            time_step: Current time step
            action_list: List of actions to take in each state
            
        Returns:
            Maximum difference between optimal and policy value functions
        """
        V_optimal = self.compute_optimal_value_function()
        V_policy = self.compute_policy_value_function(action_list)
        
        # Compute maximum difference across all arms and states
        max_diff = np.sum(V_optimal - V_policy, axis=0)[self.state]
        
        return max_diff 
    
if __name__ == "__main__":
    
    env = NonStationaryRestlessBandit(n_arms=10, n_states=10, budget=100, T=1000, gamma=0.9, noise_std=0.1, seed=0)
    a = 1