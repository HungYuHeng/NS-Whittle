import numpy as np
from typing import List, Dict, Tuple, Optional
import math
import queue
from collections import Counter
import copy
class NSWhittleIndexPolicy:
    def __init__(self, env, U: int = 10, delta: float = 0.1, 
                 lambda_0: float = 0.0, max_iterations: int = 100, 
                 tolerance: float = 1e-6, learning_rate: float = 0.1,
                 W_ratio: int = 0.5, W_scale: int = 1.0, double: bool = False, budget_scale: float = 1.0):  # Add history length parameter
        """
        Robust Whittle Index Policy for Non-stationary RMABs using Extended Value Iteration.
        
        Args:
            env: The RMAB environment
            U: Number of iterations for Extended Value Iteration
            kappa: Confidence parameter
            eta: Uncertainty parameter for transition model
            lambda_0: Initial Lagrange multiplier
            max_iterations: Maximum number of iterations for Whittle index computation
            tolerance: Convergence tolerance
            learning_rate: Learning rate for gradient descent
            W: Maximum length of history to maintain for each state-action pair
        """
            
        self.env = env
        self.U = U  # Number of iterations for EVI
        self.delta = delta  # Confidence parameter
        self.lambda_0 = lambda_0  # Initial Lagrange multiplier
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.learning_rate = learning_rate
        self.W = np.zeros(self.env.n_arms)
        self.eta = np.zeros(self.env.n_arms)
        self.double = double
        self.W_ratio = W_ratio
        self.W_scale = W_scale
        self.budget_scale = budget_scale

        self.transition_budget = []
        for arm in range(self.env.n_arms):
            self.transition_budget.append(self.env.transition_budget[arm] * self.budget_scale)

        # T = 1000, 2000, 4000, 8000 ... reset
        if self.double:
            temp_T = 10000
            for arm in range(self.env.n_arms):
                if np.sum(self.transition_budget[arm]) == 0:
                    self.W[arm] = self.env.T
                    self.eta[arm] = 1 / self.env.T 
                else:
                    self.W[arm] = self.env.n_states*(np.sum(self.transition_budget[arm]) ** (-0.5)) * int(temp_T**self.W_ratio) * self.W_scale  # Maximum history length to maintain
                    if self.W[arm] == np.inf:
                        self.eta[arm] = 0
                    else:
                        self.eta[arm] = (np.sum(self.transition_budget[arm]) * self.W[arm] / temp_T) ** 0.5  # Uncertainty parameter
        else:
            for arm in range(self.env.n_arms):
                if np.sum(self.transition_budget[arm]) == 0:
                    self.W[arm] = self.env.T
                    self.eta[arm] = 1 / self.env.T 
                else:       
                    self.W[arm] = self.env.n_states*(np.sum(self.transition_budget[arm]) ** (-0.5)) * int(self.env.T**W_ratio) * W_scale  # Maximum history length to maintain
                    if self.W[arm] == np.inf:
                        self.eta[arm] = 0
                    else:
                        self.eta[arm] = (np.sum(self.transition_budget[arm]) * self.W[arm] / self.env.T) ** 0.5  # Uncertainty parameter
        
        self.transition_count = np.zeros((self.env.n_arms, self.env.n_states, 2,self.env.n_states))
        self.transition_total_count = np.zeros((self.env.n_arms, self.env.n_states, 2,self.env.n_states))
        self.transition_queues = [queue.Queue(maxsize=self.W[arm]) for arm in range(self.env.n_arms)]
        # Initialize Q functions for each arm
        self.Q_values = {}  # Will store Q values indexed by (arm, state, action, lambda)
        
        # Keep track of the estimated transition matrices
        self.estimated_transitions_active = []
        self.estimated_transitions_passive = []
        self.central_transitions_active = []
        self.central_transitions_passive = []
        # Initialize estimated transitions from environment
        for arm in range(self.env.n_arms):
            self.estimated_transitions_active.append(
                np.ones((self.env.n_states, self.env.n_states)) / self.env.n_states)  # Uniform distribution
            self.central_transitions_active.append(
                np.ones((self.env.n_states, self.env.n_states)) / self.env.n_states)  # Uniform distribution
            
            self.estimated_transitions_passive.append(
                np.ones((self.env.n_states, self.env.n_states)) / self.env.n_states)  # Uniform distribution
            self.central_transitions_passive.append(
                np.ones((self.env.n_states, self.env.n_states)) / self.env.n_states)  # Uniform distribution
        
        # Initialize Q-values for all arms, states, and actions
        for arm in range(self.env.n_arms):
            for state in range(self.env.n_states):
                for action in [0, 1]:
                    self.Q_values[(arm, state, action)] = 0
        
    def compute_radius(self, arm: int, state: int, action: int) -> float:
        """
        Compute the uncertainty radius for the transition model.
        
        Args:
            arm: The arm index
            state: The state of the arm
            action: The action (0 or 1)
            
        Returns:
            float: The uncertainty radius
        """
        # Get the number of samples for this state-action pair
        
        n_samples = sum(self.transition_count[arm][state][action])
        if n_samples == 0:
            n_samples = 1.0
        
        # Compute radius based on samples (simplified for implementation)
        # This is a common approach to set confidence radius in reinforcement learning
        return 0.05 * math.sqrt(2 * self.env.n_states * math.log(self.env.n_states * 2 * self.env.T / self.delta) / n_samples) + self.eta[arm]
    
    def get_uncertainty_set(self, arm: int, state: int, action: int) -> Tuple[np.ndarray, float]:
        """
        Compute the uncertainty set H_t,i(s, a, η) as defined in equation (13).
        
        Args:
            arm: The arm index
            state: The state of the arm
            action: The action (0 or 1)
            
        Returns:
            Tuple[np.ndarray, float]: The estimated transition matrix and radius
        """
        # Get the estimated transition matrix
        if action == 1:
            P_est = self.central_transitions_active[arm][state].copy()
        else:
            P_est = self.central_transitions_passive[arm][state].copy()
        
        # Compute the uncertainty radius
        radius = self.compute_radius(arm, state, action)
        
        return P_est, radius
    
    def extended_value_iteration(self, lambda_val: float) -> Dict:
        """
        Implement Extended Value Iteration (Algorithm 2) for all arms.
        
        Args:
            lambda_val: Current Lagrange multiplier
            
        Returns:
            Dict: Updated Q-values for all arms, states, and actions
        """
        # Initialize Q values for all arms, states, and actions
        Q_values = {}
        self.P_est = {}
        # use previous Q values as initial Q values
        
        for arm in range(self.env.n_arms):
            for state in range(self.env.n_states):
                for action in [0, 1]:
                    Q_values[(arm, state, action, 0)] = self.Q_values[(arm, state, action)]
        
        # Perform U iterations of EVI
        for u in range(self.U):
            for arm in range(self.env.n_arms):
                for state in range(self.env.n_states):
                    for action in [0, 1]:
                        # Get reward and action cost term
                        reward = self.get_expected_reward(arm, state, action)
                        action_cost = action * lambda_val
                        
                        # Get uncertainty set
                        P_est, radius = self.get_uncertainty_set(arm, state, action)
                        
                        
                        # Compute worst-case expected next state value
                        next_values = []
                        for next_state in range(self.env.n_states):
                            # For each possible next state
                            max_Q_next = max([
                                Q_values.get((arm, next_state, a, u-1), 0) 
                                for a in [0, 1]
                            ])
                            next_values.append(max_Q_next)
                        
                        # Find the indices of next_values sorted from lowest to highest
                        sorted_indices = np.argsort(next_values)
                        adjusted_probs = P_est.copy()
                        
                        # Move probability mass from lowest value states to highest value states
                        prob_to_move = radius
                        if prob_to_move > 0:
                            for i in range(len(sorted_indices)):
                                low_idx = sorted_indices[i]
                                high_idx = sorted_indices[-1]
                                amount = min(prob_to_move, adjusted_probs[low_idx])
                                if low_idx != high_idx and amount > 0:
                                    adjusted_probs[low_idx] -= amount
                                    adjusted_probs[high_idx] += amount
                                    prob_to_move -= amount
                                if prob_to_move <= 0:
                                    break
                        
                        # Compute expected next state value with numerical stability
                        expected_next_value = 0.0
                        for next_state in range(self.env.n_states):
                            if adjusted_probs[next_state] > 0:
                                expected_next_value += adjusted_probs[next_state] * next_values[next_state]

                        self.P_est[(arm, state, action)] = adjusted_probs
                        
                        # Update Q-value using Bellman equation
                        Q_values[(arm, state, action, u)] = reward - action_cost + self.env.gamma * expected_next_value
            
            # Check if the Q-values have converged
            
            if u > 1:
                all_keys = set(Q_values.keys()) | set(prev_Q_values.keys())
                max_diff = max(
                    abs(Q_values.get(k, 0) - prev_Q_values.get(k, 0))
                    for k in all_keys
                )
                if max_diff < self.tolerance:
                    break
            prev_Q_values = Q_values.copy()
            
        # Only keep Q-values from final iteration U
        self.Q_values = {k[:3]: v for k, v in Q_values.items() if k[3] == u}
        # Return the final Q-values
        return Q_values
    
    def compute_whittle_index(self, arm: int, state: int) -> float:
        """
        Compute the Whittle index for a given arm and state.
        
        Args:
            arm: Index of the arm
            state: Current state of the arm
            
        Returns:
            float: Whittle index value
        """
        # Binary search for the Whittle index
        left = -1.0
        right = 1.0
        
        while right - left > self.tolerance:
            mid = (left + right) / 2
            value_active, value_passive = self._compute_value_function(arm, state, mid)
            
            if value_active > value_passive:
                left = mid
            else:
                right = mid

        self.lamdba = mid
        return (left + right) / 2
    
    def _compute_value_function(self, arm: int, state: int, lambda_: float) -> float:
        """
        Compute the value function for a given arm, state, and action.
        
        Args:
            arm: Index of the arm
            state: Current state of the arm
            lambda_: Lagrange multiplier (Whittle index)
            action: Action to take (0 or 1)
            
        Returns:
            float: Value function value
        """
        # Initialize value function
        V = np.zeros(self.env.n_states)

        for _ in range(self.max_iterations):
            
            V_prev = V.copy()
            Q = np.zeros((self.env.n_states, 2))  # Q-values for S X A

            for s in range(self.env.n_states):
                
                # Compute Q-values
                
                # Action 0 (passive)
                Q[s,0] = self.env.rewards_passive[arm][s] + self.env.gamma * np.dot(
                    self.estimated_transitions_passive[arm][s], V
                )
                
                # Action 1 (active)
                Q[s,1] = self.env.rewards_active[arm][s] - lambda_ + self.env.gamma * np.dot(
                    self.estimated_transitions_active[arm][s], V
                )
                
                # Update value function
                V[s] = max(Q[s])

            # Check convergence
            if np.max(np.abs(V - V_prev)) < self.tolerance:
                break
        
        return Q[state,1], Q[state,0]

    
    def get_action(self, state: np.ndarray) -> List[int]:
        """
        Get the action based on the Whittle indices policy as defined in equation (21).
        
        Args:
            state: Current state of all arms
            
        Returns:
            List[int]: Binary actions for each arm
            
        Raises:
            ValueError: If state is invalid
        """


        _ = self.extended_value_iteration(self.lambda_0)
            
        # Convert dictionary to arrays for active and passive transitions
        n_arms = self.env.n_arms
        n_states = self.env.n_states
        
        # Initialize arrays for active and passive transitions
        active_transitions = np.zeros((n_arms, n_states, n_states))
        passive_transitions = np.zeros((n_arms, n_states, n_states))
        
        # Fill the arrays with transition probabilities
        for (arm, state_idx, action), probs in self.P_est.items():
            if action == 1:  # Active transitions
                active_transitions[arm, state_idx] = probs
            else:  # Passive transitions
                passive_transitions[arm, state_idx] = probs
        
        self.estimated_transitions_active = active_transitions
        self.estimated_transitions_passive = passive_transitions

        # Compute Whittle indices for all arms
        indices = np.zeros(self.env.n_arms)
        for arm in range(self.env.n_arms):
            indices[arm] = self.compute_whittle_index(arm, state[arm])
        
        # Select top-k arms based on Whittle indices
        actions = np.zeros(self.env.n_arms, dtype=int)
        top_k_indices = np.argsort(indices)[-self.env.budget:]
        actions[top_k_indices] = 1
        
        # next set lambda value to be K-th highest Whittle index
        lambda_val = indices[top_k_indices[-1]]
        self.lambda_0 = lambda_val

        

        return actions.tolist()
        
    def get_expected_reward(self, arm: int, state: int, action: int) -> float:
        """
        Get the expected reward for an arm, state, and action.
        
        Args:
            arm: The arm index
            state: The state of the arm
            action: The action (0 or 1)
            
        Returns:
            float: The expected reward
        """
        if action == 1:
            return self.env.rewards_active[arm][state]
        else:
            return self.env.rewards_passive[arm][state]
    
    def update_history(self, states: np.ndarray, actions: List[int], next_states: np.ndarray, rewards: List[float], time_step: int):
        """
        Update the transition and reward history, maintaining only the W most recent entries.
        
        Args:
            state: Current state of all arms
            actions: Actions taken for each arm
            next_state: Next state of all arms
            rewards: Rewards received for each arm
            
        Raises:
            ValueError: If any input is invalid
        """
        # T = 100, 200, 400, 800 ... reset
        T_candidate = [10000, 20000, 40000, 80000, 160000, 320000, 640000, 1280000, 2560000, 5120000, 10240000, 20480000, 40960000, 81920000, 163840000, 327680000, 655360000, 1310720000, 2621440000, 5242880000, 10485760000]
        double = time_step in T_candidate
        if double and self.double:
            temp_T = T_candidate[T_candidate.index(time_step) + 1] - time_step
            for arm in range(self.env.n_arms):
                if np.sum(self.transition_budget[arm]) == 0:
                    self.W[arm] = self.env.T
                    self.eta[arm] = 1 / self.env.T 
                else:
                    self.W[arm] = self.env.n_states*(np.sum(self.transition_budget[arm]) ** (-0.5)) * int(temp_T**self.W_ratio) * self.W_scale  # Maximum history length to maintain
                    if self.W[arm] == np.inf:
                        self.eta[arm] = 0
                    else:
                        self.eta[arm] = (np.sum(self.transition_budget[arm]) * self.W[arm] / temp_T) ** 0.5  # Uncertainty parameter
                
                new_q = queue.Queue(maxsize=int(self.W[arm])+1)
                while not self.transition_queues[arm].empty():
                    new_q.put(self.transition_queues[arm].get())
                self.transition_queues[arm] = new_q


               
        # Update history for each arm
        for arm in range(self.env.n_arms):
            current_state = states[arm]
            action = actions[arm]
            next_state = next_states[arm]

            # Update count array
            self.transition_count[arm][current_state][action][next_state] += 1
            self.transition_total_count[arm][current_state][action][next_state] += 1

            # Update queue
            transition = (current_state, action, next_state)
            
            # If queue is full, remove oldest entry and update count
            if self.transition_queues[arm].full():
                old_s, old_a, old_s_next = self.transition_queues[arm].get()
                self.transition_count[arm][old_s][old_a][old_s_next] -= 1
                if self.transition_count[arm][old_s][old_a][old_s_next] < 0:
                    raise ValueError("transition count is less than 0")
            
            # Add new transition
            self.transition_queues[arm].put(transition)

        for arm in range(self.env.n_arms):
            for state in range(self.env.n_states):
                for action in [0, 1]:
                    if sum(self.transition_count[arm][state][action]) > 0:
                        probs = self.transition_count[arm][state][action] / sum(self.transition_count[arm][state][action])
                        if action == 1:
                            self.central_transitions_active[arm][state] = probs
                        else:
                            self.central_transitions_passive[arm][state] = probs
                    elif sum(self.transition_total_count[arm][state][action]) > 0:
                        probs = self.transition_total_count[arm][state][action] / sum(self.transition_total_count[arm][state][action])
                        if action == 1:
                            self.central_transitions_active[arm][state] = probs
                        else:
                            self.central_transitions_passive[arm][state] = probs
                    else:
                        self.central_transitions_active[arm][state] = np.ones(self.env.n_states) / self.env.n_states
                        
