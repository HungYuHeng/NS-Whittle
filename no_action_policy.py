import numpy as np
from typing import List
import random

class NoActionPolicy:
    """
    A baseline policy that always selects no arms (all actions are 0).
    """
    def __init__(self, n_arms: int):
        """
        Initialize the no-action policy.
        
        Args:
            n_arms: Number of arms in the bandit
        """
        self.n_arms = n_arms
    
    def get_action(self, state: np.ndarray) -> List[int]:
        """
        Always return a list of zeros (no arms selected).
        
        Args:
            state: Current state of the bandit (not used in this policy)
            
        Returns:
            List of zeros with length equal to number of arms
        """
        return [0] * self.n_arms 
    def update_history(self, state: np.ndarray, actions: List[int], next_state: np.ndarray, rewards: List[float], time_step: int):
        pass
    
class RandomKPolicy:
    """
    A policy that randomly selects K arms each step.
    """
    def __init__(self, n_arms: int, k: int, seed: int = None):
        """
        Initialize the random K policy.
        
        Args:
            n_arms: Number of arms in the bandit
            k: Number of arms to select each step
            seed: Random seed for reproducibility
        """
        self.n_arms = n_arms
        self.k = k
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def get_action(self, state: np.ndarray) -> List[int]:
        """
        Randomly select K arms.
        
        Args:
            state: Current state of the bandit (not used in this policy)
            
        Returns:
            List of binary values (0 or 1) with length equal to number of arms,
            where exactly K values are 1
        """
        # Create a list of zeros
        actions = [0] * self.n_arms
        
        # Randomly select K indices to set to 1
        selected_indices = random.sample(range(self.n_arms), self.k)
        for idx in selected_indices:
            actions[idx] = 1
            
        return actions 
    def update_history(self, state: np.ndarray, actions: List[int], next_state: np.ndarray, rewards: List[float], time_step: int):
        pass