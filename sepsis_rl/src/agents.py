"""
RL Agent modules for Sepsis RL project.
Contains ReplayMemory (Class 9) and DoubleDQNAgent (Class 10).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
from typing import Tuple, Optional, List
import random
from src.models import QNetwork


class ReplayMemory:
    """
    Class 9: Experience replay buffer for storing and sampling transitions.
    Implements a circular buffer for DQN training.
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Initialize the replay memory.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        self.position = 0
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """
        Store a transition in the replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        transition = (state, action, reward, next_state, done)
        self.memory.append(transition)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """
        Sample a batch of transitions from the replay buffer.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            List of (state, action, reward, next_state, done) tuples
        """
        if len(self.memory) < batch_size:
            batch_size = len(self.memory)
        
        return random.sample(self.memory, batch_size)
    
    def __len__(self) -> int:
        """Return the current size of the replay buffer."""
        return len(self.memory)
    
    def clear(self):
        """Clear all transitions from the replay buffer."""
        self.memory.clear()
        self.position = 0


class DoubleDQNAgent:
    """
    Class 10: Double Deep Q-Network agent for offline RL.
    Implements Double DQN algorithm with target network and experience replay.
    """
    
    def __init__(self, state_dim: int = 6, action_dim: int = 25, 
                 lr: float = 1e-4, gamma: float = 0.99, 
                 replay_size: int = 10000, batch_size: int = 64,
                 target_update_freq: int = 1000, device: Optional[str] = None):
        """
        Initialize the Double DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            replay_size: Size of replay buffer
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
            device: Device to run on ('cuda' or 'cpu')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize networks
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay memory
        self.memory = ReplayMemory(capacity=replay_size)
        
        # Training statistics
        self.train_step = 0
        self.loss_history = []
    
    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            epsilon: Exploration probability
            
        Returns:
            Selected action
        """
        if np.random.random() < epsilon:
            return np.random.randint(0, self.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            action = q_values.argmax(1).item()
        
        return action
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        Store a transition in the replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.memory.push(state, action, reward, next_state, done)
    
    def update(self) -> Optional[float]:
        """
        Perform one training step using a batch from replay memory.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch
        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN: use main network to select actions, target network to evaluate
        with torch.no_grad():
            # Select best actions using main network
            next_actions = self.q_network(next_states).argmax(1)
            # Evaluate using target network
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        loss_value = loss.item()
        self.loss_history.append(loss_value)
        
        return loss_value
    
    def save_checkpoint(self, filepath: str):
        """
        Save agent checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_step': self.train_step,
            'loss_history': self.loss_history
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load agent checkpoint.
        
        Args:
            filepath: Path to load checkpoint from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_step = checkpoint.get('train_step', 0)
        self.loss_history = checkpoint.get('loss_history', [])
        print(f"Checkpoint loaded from {filepath}")
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for all actions given a state.
        
        Args:
            state: Current state
            
        Returns:
            Array of Q-values for all actions
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().squeeze()
    
    def evaluate(self, env, n_episodes: int = 10) -> dict:
        """
        Evaluate the agent on the environment.
        
        Args:
            env: Environment to evaluate on
            n_episodes: Number of episodes to run
            
        Returns:
            Dictionary with evaluation metrics
        """
        total_rewards = []
        episode_lengths = []
        
        for _ in range(n_episodes):
            state, _ = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action = self.select_action(state, epsilon=0.0)  # No exploration
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                state = next_state
            
            total_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths)
        }
