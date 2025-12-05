import numpy as np
from typing import List, Tuple, Optional
from non_stationary_rmab import NonStationaryRestlessBandit
class WhittleIndexPolicy:
    def __init__(self, env: None, max_iterations: int = 1000, tolerance: float = 1e-6):
        """
        Initialize the Whittle index policy.
        
        Args:
            env: The restless bandit environment
            max_iterations: Maximum number of iterations for value iteration
            tolerance: Convergence tolerance for value iteration
        """
        self.env = env
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        if env is not None:
            self.whittle_indices = np.zeros(env.n_arms)
        else:
            self.whittle_indices = None
        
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
                    self.env.current_transitions_passive[arm][s], V
                )
                
                # Action 1 (active)
                Q[s,1] = self.env.rewards_active[arm][s] - lambda_ + self.env.gamma * np.dot(
                    self.env.current_transitions_active[arm][s], V
                )
                
                # Update value function
                V[s] = max(Q[s])

            # Check convergence
            if np.max(np.abs(V - V_prev)) < self.tolerance:
                break
        
        return Q[state,1], Q[state,0]
    
    def update_history(self, state: np.ndarray, actions: List[int], next_state: np.ndarray, rewards: List[float], time_step: int):
        return

    def get_action(self, state: np.ndarray) -> List[int]:
        """
        Get the action based on Whittle indices.
        
        Args:
            state: Current state of all arms
            
        Returns:
            List[int]: Binary actions for each arm
        """

        self.estimated_transitions_active = self.env.current_transitions_active
        self.estimated_transitions_passive = self.env.current_transitions_passive

        # Compute Whittle indices for all arms
        indices = np.zeros(self.env.n_arms)
        for arm in range(self.env.n_arms):
            indices[arm] = self.compute_whittle_index(arm, state[arm])
        
        # Select top-k arms based on Whittle indices
        actions = np.zeros(self.env.n_arms, dtype=int)
        top_k_indices = np.argsort(indices)[-self.env.budget:]
        actions[top_k_indices] = 1
        
        return actions.tolist()

if __name__ == "__main__":
    
    env = NonStationaryRestlessBandit(n_arms=2, n_states=2, budget=10, T=100, gamma=0.9, noise_std=0.0, seed=0)
    env.rewards_active[0] = [0, 1]
    env.rewards_active[1] = [0, 1]
    env.rewards_active = np.array(env.rewards_active)
    env.rewards_passive[0] = [0, 1]
    env.rewards_passive[1] = [0, 1]
    env.rewards_passive = np.array(env.rewards_passive)
    policy = WhittleIndexPolicy(env)
    w = policy.compute_whittle_index(0, 0)
    print(w)
    