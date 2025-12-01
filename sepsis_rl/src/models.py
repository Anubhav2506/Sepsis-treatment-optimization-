"""
Neural network models for Sepsis RL project.
Contains QNetwork (Class 7) and ClinicianPolicy (Class 8).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class QNetwork(nn.Module):
    """
    Class 7: Deep Q-Network for value function approximation.
    Implements a feedforward neural network for Q-value estimation.
    """
    
    def __init__(self, state_dim: int = 6, action_dim: int = 25, 
                 hidden_dims: Optional[list] = None, dropout: float = 0.1):
        """
        Initialize the Q-Network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions (default: [128, 128, 64])
            dropout: Dropout probability
        """
        super(QNetwork, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 128, 64]
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        # Output layer (Q-values for all actions)
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: State tensor of shape (batch_size, state_dim) or (state_dim,)
            
        Returns:
            Q-values for all actions, shape (batch_size, action_dim) or (action_dim,)
        """
        # Ensure state is 2D
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        q_values = self.network(state)
        
        # Return 1D if input was 1D
        if q_values.shape[0] == 1 and state.dim() == 1:
            return q_values.squeeze(0)
        
        return q_values
    
    def get_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Get action using epsilon-greedy policy.
        
        Args:
            state: State array
            epsilon: Exploration probability
            
        Returns:
            Selected action index
        """
        if np.random.random() < epsilon:
            return np.random.randint(0, self.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            q_values = self.forward(state_tensor)
            action = q_values.argmax().item()
        
        return action


class ClinicianPolicy(nn.Module):
    """
    Class 8: Clinician policy network for baseline comparison.
    Implements a policy network that mimics clinician decision-making patterns.
    """
    
    def __init__(self, state_dim: int = 6, action_dim: int = 25,
                 hidden_dims: Optional[list] = None):
        """
        Initialize the clinician policy network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dims: List of hidden layer dimensions (default: [64, 64])
        """
        super(ClinicianPolicy, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [64, 64]
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # Output layer (action probabilities)
        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Softmax(dim=-1))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: State tensor of shape (batch_size, state_dim) or (state_dim,)
            
        Returns:
            Action probabilities, shape (batch_size, action_dim) or (action_dim,)
        """
        # Ensure state is 2D
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        action_probs = self.network(state)
        
        # Return 1D if input was 1D
        if action_probs.shape[0] == 1 and state.dim() == 1:
            return action_probs.squeeze(0)
        
        return action_probs
    
    def get_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        Sample action from the policy.
        
        Args:
            state: State array
            deterministic: If True, return most likely action; otherwise sample
            
        Returns:
            Selected action index
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            action_probs = self.forward(state_tensor)
            
            if deterministic:
                action = action_probs.argmax().item()
            else:
                # Sample from distribution
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample().item()
        
        return action
    
    def get_action_prob(self, state: np.ndarray, action: int) -> float:
        """
        Get probability of a specific action given state.
        
        Args:
            state: State array
            action: Action index
            
        Returns:
            Probability of the action
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            action_probs = self.forward(state_tensor)
            prob = action_probs[action].item()
        
        return prob
    
    def get_rule_based_action(self, state: np.ndarray) -> int:
        """
        Get action based on simple clinical rules (baseline).
        This mimics basic clinician decision-making patterns.
        
        Args:
            state: State array [hr, bp, o2, sofa, age, weight]
            
        Returns:
            Rule-based action index
        """
        # Extract state components (assuming normalized state)
        # In practice, you'd need to denormalize or use raw values
        hr, bp, o2, sofa = state[0], state[1], state[2], state[3]
        
        # Simple rule-based logic
        # If BP is low, give vasopressor
        if bp < 0.0:  # Assuming normalized, negative means low
            vasopressor = 2  # Medium dose
        elif bp < -0.5:
            vasopressor = 3  # High dose
        else:
            vasopressor = 0  # No vasopressor
        
        # If O2 is low, give fluid (helps with perfusion)
        if o2 < 0.0:  # Assuming normalized
            fluid = 2  # Medium bolus
        elif o2 < -0.5:
            fluid = 3  # Large bolus
        else:
            fluid = 1  # Small bolus
        
        # Convert to action index (5 fluids x 5 vasopressors)
        action = fluid * 5 + vasopressor
        return min(action, 24)  # Ensure valid action
