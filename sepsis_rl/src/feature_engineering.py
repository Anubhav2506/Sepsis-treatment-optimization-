"""
Feature engineering modules for Sepsis RL project.
Contains StateSpaceBuilder (Class 3) and ActionSpaceWrapper (Class 4).
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class StateSpaceBuilder:
    """
    Class 3: Builds and normalizes state representations from raw patient data.
    Handles feature extraction, scaling, and state vector construction.
    """
    
    def __init__(self, state_dim: int = 6, normalize: bool = True, scaler_type: str = 'standard'):
        """
        Initialize the state space builder.
        
        Args:
            state_dim: Dimension of the state vector (default: 6 for HR, BP, O2, SOFA, Age, Weight)
            normalize: Whether to normalize features
            scaler_type: Type of scaler ('standard' or 'minmax')
        """
        self.state_dim = state_dim
        self.normalize = normalize
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
        self.is_fitted = False
        self.feature_names = ['hr', 'bp', 'o2', 'sofa', 'age', 'weight']
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> 'StateSpaceBuilder':
        """
        Fit the scaler on training data.
        
        Args:
            data: Training data (DataFrame or array)
            
        Returns:
            Self for method chaining
        """
        if isinstance(data, pd.DataFrame):
            state_features = self._extract_features(data)
        else:
            state_features = data
            
        if self.normalize:
            self.scaler.fit(state_features)
            self.is_fitted = True
            
        return self
    
    def _extract_features(self, data: Union[pd.DataFrame, Dict]) -> np.ndarray:
        """
        Extract state features from raw data.
        
        Args:
            data: DataFrame or dictionary with patient data
            
        Returns:
            Array of state features
        """
        if isinstance(data, pd.DataFrame):
            # Extract features from DataFrame
            features = []
            for feature in self.feature_names:
                if feature in data.columns:
                    features.append(data[feature].values)
                else:
                    # If feature missing, use zeros
                    features.append(np.zeros(len(data)))
            return np.column_stack(features)
        elif isinstance(data, dict):
            # Extract features from dictionary
            features = []
            for feature in self.feature_names:
                features.append(data.get(feature, 0.0))
            return np.array(features).reshape(1, -1)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")
    
    def build_state(self, data: Union[pd.DataFrame, Dict, np.ndarray]) -> np.ndarray:
        """
        Build normalized state vector from raw data.
        
        Args:
            data: Raw patient data (DataFrame, dict, or array)
            
        Returns:
            Normalized state vector
        """
        if isinstance(data, np.ndarray):
            state_features = data
        else:
            state_features = self._extract_features(data)
        
        # Normalize if enabled and scaler is fitted
        if self.normalize and self.is_fitted:
            state_features = self.scaler.transform(state_features)
        elif self.normalize and not self.is_fitted:
            # If not fitted, use basic normalization
            state_features = (state_features - state_features.mean(axis=0)) / (state_features.std(axis=0) + 1e-8)
        
        # Ensure correct dimensionality
        if state_features.ndim == 1:
            state_features = state_features.reshape(1, -1)
            
        # Truncate or pad to state_dim
        if state_features.shape[1] > self.state_dim:
            state_features = state_features[:, :self.state_dim]
        elif state_features.shape[1] < self.state_dim:
            padding = np.zeros((state_features.shape[0], self.state_dim - state_features.shape[1]))
            state_features = np.hstack([state_features, padding])
        
        return state_features.squeeze() if state_features.shape[0] == 1 else state_features
    
    def build_batch_states(self, data_list: List[Union[pd.DataFrame, Dict]]) -> np.ndarray:
        """
        Build state vectors for a batch of data points.
        
        Args:
            data_list: List of data points (DataFrames or dicts)
            
        Returns:
            Array of state vectors (batch_size, state_dim)
        """
        states = []
        for data in data_list:
            state = self.build_state(data)
            states.append(state)
        return np.array(states)
    
    def get_state_dim(self) -> int:
        """Get the state dimension."""
        return self.state_dim


class ActionSpaceWrapper:
    """
    Class 4: Wraps and manages the action space for sepsis treatment.
    Maps between discrete action indices and (fluid, vasopressor) tuples.
    """
    
    def __init__(self, n_fluids: int = 5, n_vasopressors: int = 5):
        """
        Initialize the action space wrapper.
        
        Args:
            n_fluids: Number of fluid action options
            n_vasopressors: Number of vasopressor action options
        """
        self.n_fluids = n_fluids
        self.n_vasopressors = n_vasopressors
        self.action_dim = n_fluids * n_vasopressors
        
        # Action names for interpretability
        self.fluid_names = [
            'No Fluid',
            'Small Bolus (250ml)',
            'Medium Bolus (500ml)',
            'Large Bolus (1000ml)',
            'Very Large Bolus (2000ml)'
        ]
        
        self.vasopressor_names = [
            'No Vasopressor',
            'Low Dose Norepinephrine',
            'Medium Dose Norepinephrine',
            'High Dose Norepinephrine',
            'Very High Dose Norepinephrine'
        ]
        
    def action_to_tuple(self, action: int) -> Tuple[int, int]:
        """
        Convert discrete action index to (fluid, vasopressor) tuple.
        
        Args:
            action: Discrete action index (0 to action_dim - 1)
            
        Returns:
            Tuple of (fluid_action, vasopressor_action)
        """
        if not (0 <= action < self.action_dim):
            raise ValueError(f"Action {action} out of range [0, {self.action_dim})")
            
        fluid_action = action // self.n_vasopressors
        vasopressor_action = action % self.n_vasopressors
        
        return (fluid_action, vasopressor_action)
    
    def tuple_to_action(self, fluid_action: int, vasopressor_action: int) -> int:
        """
        Convert (fluid, vasopressor) tuple to discrete action index.
        
        Args:
            fluid_action: Fluid action index (0 to n_fluids - 1)
            vasopressor_action: Vasopressor action index (0 to n_vasopressors - 1)
            
        Returns:
            Discrete action index
        """
        if not (0 <= fluid_action < self.n_fluids):
            raise ValueError(f"Fluid action {fluid_action} out of range [0, {self.n_fluids})")
        if not (0 <= vasopressor_action < self.n_vasopressors):
            raise ValueError(f"Vasopressor action {vasopressor_action} out of range [0, {self.n_vasopressors})")
            
        return fluid_action * self.n_vasopressors + vasopressor_action
    
    def get_action_name(self, action: int) -> str:
        """
        Get human-readable name for an action.
        
        Args:
            action: Discrete action index
            
        Returns:
            String description of the action
        """
        fluid_idx, vaso_idx = self.action_to_tuple(action)
        fluid_name = self.fluid_names[fluid_idx] if fluid_idx < len(self.fluid_names) else f"Fluid {fluid_idx}"
        vaso_name = self.vasopressor_names[vaso_idx] if vaso_idx < len(self.vasopressor_names) else f"Vasopressor {vaso_idx}"
        return f"{fluid_name} + {vaso_name}"
    
    def get_action_dim(self) -> int:
        """Get the action space dimension."""
        return self.action_dim
    
    def sample_action(self) -> int:
        """
        Sample a random action from the action space.
        
        Returns:
            Random action index
        """
        return np.random.randint(0, self.action_dim)
    
    def get_all_actions(self) -> List[int]:
        """
        Get list of all possible actions.
        
        Returns:
            List of all action indices
        """
        return list(range(self.action_dim))
    
    def is_valid_action(self, action: int) -> bool:
        """
        Check if an action is valid.
        
        Args:
            action: Action index to check
            
        Returns:
            True if action is valid, False otherwise
        """
        return 0 <= action < self.action_dim
