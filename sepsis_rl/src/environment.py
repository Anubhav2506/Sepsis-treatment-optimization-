"""
Environment modules for Sepsis RL project.
Contains RewardCalculator (Class 5) and SepsisEnvironment (Class 6).
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List
import gymnasium as gym
from gymnasium import spaces
from src.feature_engineering import StateSpaceBuilder, ActionSpaceWrapper


class RewardCalculator:
    """
    Class 5: Calculates rewards based on patient state and treatment outcomes.
    Implements reward shaping for sepsis treatment optimization.
    """
    
    def __init__(self, reward_weights: Optional[Dict[str, float]] = None):
        """
        Initialize the reward calculator.
        
        Args:
            reward_weights: Dictionary of weights for different reward components
        """
        if reward_weights is None:
            reward_weights = {
                'hr': 0.2,
                'bp': 0.3,
                'o2': 0.3,
                'sofa': 0.2,
                'survival': 1.0,
                'stabilization': 0.5
            }
        self.reward_weights = reward_weights
        
        # Target ranges for optimal patient state
        self.target_ranges = {
            'hr': (70, 100),
            'bp': (100, 140),
            'o2': (95, 100),
            'sofa': (0, 4)
        }
        
    def calculate_reward(self, state: np.ndarray, next_state: np.ndarray, 
                        done: bool, info: Optional[Dict] = None) -> float:
        """
        Calculate reward based on state transition.
        
        Args:
            state: Current state vector [hr, bp, o2, sofa, age, weight]
            next_state: Next state vector
            done: Whether episode is done
            info: Additional info dictionary with raw values
            
        Returns:
            Calculated reward
        """
        reward = 0.0
        
        # Extract state components (assuming order: hr, bp, o2, sofa, age, weight)
        if info is not None:
            # Use raw values from info if available
            hr = info.get('hr', state[0] if len(state) > 0 else 80)
            bp = info.get('bp', state[1] if len(state) > 1 else 120)
            o2 = info.get('o2', state[2] if len(state) > 2 else 95)
            sofa = info.get('sofa', state[3] if len(state) > 3 else 5)
            
            next_hr = info.get('next_hr', next_state[0] if len(next_state) > 0 else hr)
            next_bp = info.get('next_bp', next_state[1] if len(next_state) > 1 else bp)
            next_o2 = info.get('next_o2', next_state[2] if len(next_state) > 2 else o2)
            next_sofa = info.get('next_sofa', next_state[3] if len(next_state) > 3 else sofa)
        else:
            # Use state values directly (assuming they're not normalized)
            hr, bp, o2, sofa = state[0], state[1], state[2], state[3]
            next_hr, next_bp, next_o2, next_sofa = next_state[0], next_state[1], next_state[2], next_state[3]
        
        # Heart rate reward
        hr_reward = self._calculate_component_reward(hr, next_hr, 'hr')
        reward += self.reward_weights['hr'] * hr_reward
        
        # Blood pressure reward
        bp_reward = self._calculate_component_reward(bp, next_bp, 'bp')
        reward += self.reward_weights['bp'] * bp_reward
        
        # Oxygen saturation reward
        o2_reward = self._calculate_component_reward(o2, next_o2, 'o2')
        reward += self.reward_weights['o2'] * o2_reward
        
        # SOFA score reward (lower is better)
        sofa_reward = self._calculate_sofa_reward(sofa, next_sofa)
        reward += self.reward_weights['sofa'] * sofa_reward
        
        # Survival/stabilization bonus
        if done:
            if next_sofa < 2 and next_bp > 100 and next_o2 > 95:
                # Patient stabilized
                reward += self.reward_weights['stabilization']
            elif next_sofa > 15:
                # Patient died
                reward -= self.reward_weights['survival']
            else:
                # Episode ended for other reasons
                reward += 0.1
        
        # Penalties for extreme values
        if next_hr < 40 or next_hr > 150:
            reward -= 0.5
        if next_bp < 70 or next_bp > 180:
            reward -= 0.5
        if next_o2 < 80:
            reward -= 1.0
        
        return np.clip(reward, -3.0, 2.0)
    
    def _calculate_component_reward(self, current: float, next_val: float, component: str) -> float:
        """
        Calculate reward for a specific component based on improvement and target range.
        
        Args:
            current: Current value
            next_val: Next value
            component: Component name ('hr', 'bp', 'o2')
            
        Returns:
            Component reward
        """
        target_min, target_max = self.target_ranges[component]
        
        # Distance from target range
        current_dist = self._distance_from_range(current, target_min, target_max)
        next_dist = self._distance_from_range(next_val, target_min, target_max)
        
        # Reward improvement (moving closer to target)
        improvement = current_dist - next_dist
        
        # Bonus for being in target range
        in_range_bonus = 0.5 if target_min <= next_val <= target_max else 0.0
        
        return improvement + in_range_bonus
    
    def _calculate_sofa_reward(self, current: float, next_val: float) -> float:
        """
        Calculate reward for SOFA score (lower is better).
        
        Args:
            current: Current SOFA score
            next_val: Next SOFA score
            
        Returns:
            SOFA reward
        """
        # Improvement (decrease in SOFA)
        improvement = current - next_val
        
        # Bonus for low SOFA
        low_sofa_bonus = 0.5 if next_val < 4 else 0.0
        
        return improvement + low_sofa_bonus
    
    def _distance_from_range(self, value: float, min_val: float, max_val: float) -> float:
        """
        Calculate distance from target range.
        
        Args:
            value: Value to check
            min_val: Minimum of range
            max_val: Maximum of range
            
        Returns:
            Distance (0 if in range, positive otherwise)
        """
        if value < min_val:
            return min_val - value
        elif value > max_val:
            return value - max_val
        else:
            return 0.0


class SepsisEnvironment(gym.Env):
    """
    Class 6: Gymnasium-compatible environment for sepsis treatment RL.
    Simulates patient state transitions based on treatment actions.
    """
    
    def __init__(self, data_path: Optional[str] = None, state_dim: int = 6, 
                 action_dim: int = 25, use_synthetic: bool = True):
        """
        Initialize the sepsis environment.
        
        Args:
            data_path: Path to patient data CSV
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            use_synthetic: Whether to use synthetic data generation
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.data_path = data_path
        self.use_synthetic = use_synthetic
        
        # Initialize components
        self.state_builder = StateSpaceBuilder(state_dim=state_dim)
        self.action_wrapper = ActionSpaceWrapper()
        self.reward_calculator = RewardCalculator()
        
        # Load or generate data
        self.trajectories: List[pd.DataFrame] = []
        self.current_trajectory_idx = 0
        self.current_timestep = 0
        self.current_trajectory: Optional[pd.DataFrame] = None
        
        if use_synthetic and data_path:
            # Load synthetic data
            self._load_data()
        elif use_synthetic:
            # Will generate on reset
            pass
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(action_dim)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        
        # Current state
        self.state: Optional[np.ndarray] = None
        self.raw_state: Optional[Dict] = None
        
    def _load_data(self):
        """Load patient trajectory data."""
        if self.data_path and os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path)
            # Group by patient_id to get trajectories
            for patient_id in df['patient_id'].unique():
                trajectory = df[df['patient_id'] == patient_id].sort_values('timestep')
                self.trajectories.append(trajectory)
        else:
            # Generate synthetic data on the fly
            from src.data_modules import SyntheticDataGenerator
            generator = SyntheticDataGenerator(n_trajectories=100, trajectory_length=50)
            if self.data_path:
                generator.generate_and_save(self.data_path)
                self._load_data()
            else:
                # Generate in memory
                for i in range(100):
                    traj = generator.generate_trajectory(i)
                    self.trajectories.append(traj)
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional options
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        # Load data if not already loaded
        if len(self.trajectories) == 0:
            self._load_data()
        
        # Select random trajectory
        if len(self.trajectories) > 0:
            self.current_trajectory_idx = self.np_random.integers(0, len(self.trajectories))
            self.current_trajectory = self.trajectories[self.current_trajectory_idx].copy()
            self.current_timestep = 0
        else:
            # Fallback: create minimal trajectory
            self.current_trajectory = pd.DataFrame([{
                'hr': 90, 'bp': 110, 'o2': 92, 'sofa': 6,
                'age': 60, 'weight': 70
            }])
            self.current_timestep = 0
        
        # Get initial state
        initial_row = self.current_trajectory.iloc[0]
        self.raw_state = {
            'hr': initial_row.get('hr', 90),
            'bp': initial_row.get('bp', 110),
            'o2': initial_row.get('o2', 92),
            'sofa': initial_row.get('sofa', 6),
            'age': initial_row.get('age', 60),
            'weight': initial_row.get('weight', 70)
        }
        
        self.state = self.state_builder.build_state(self.raw_state)
        
        info = {'raw_state': self.raw_state.copy()}
        return self.state.astype(np.float32), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            next_state, reward, terminated, truncated, info
        """
        if self.current_trajectory is None or self.current_timestep >= len(self.current_trajectory):
            # Episode ended
            return self.state, 0.0, True, False, {}
        
        current_row = self.current_trajectory.iloc[self.current_timestep]
        
        # Get next state from trajectory
        if self.current_timestep + 1 < len(self.current_trajectory):
            next_row = self.current_trajectory.iloc[self.current_timestep + 1]
            next_raw_state = {
                'hr': next_row.get('next_hr', next_row.get('hr', current_row.get('hr', 90))),
                'bp': next_row.get('next_bp', next_row.get('bp', current_row.get('bp', 110))),
                'o2': next_row.get('next_o2', next_row.get('o2', current_row.get('o2', 92))),
                'sofa': next_row.get('next_sofa', next_row.get('sofa', current_row.get('sofa', 6))),
                'age': current_row.get('age', 60),
                'weight': current_row.get('weight', 70)
            }
        else:
            # Last timestep
            next_raw_state = self.raw_state.copy()
        
        # Calculate reward
        next_state = self.state_builder.build_state(next_raw_state)
        done = current_row.get('done', False) or (self.current_timestep + 1 >= len(self.current_trajectory))
        
        info = {
            'raw_state': self.raw_state.copy(),
            'hr': self.raw_state['hr'],
            'bp': self.raw_state['bp'],
            'o2': self.raw_state['o2'],
            'sofa': self.raw_state['sofa'],
            'next_hr': next_raw_state['hr'],
            'next_bp': next_raw_state['bp'],
            'next_o2': next_raw_state['o2'],
            'next_sofa': next_raw_state['sofa']
        }
        
        reward = self.reward_calculator.calculate_reward(
            self.state, next_state, done, info
        )
        
        # Update state
        self.state = next_state
        self.raw_state = next_raw_state
        self.current_timestep += 1
        
        return self.state.astype(np.float32), float(reward), bool(done), False, info
