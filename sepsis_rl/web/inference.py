"""
Inference engine for Sepsis RL project.
Contains ModelInferenceEngine (Class 14).
"""

import torch
import numpy as np
import yaml
import os
from typing import Dict, Optional, Tuple
from src.models import QNetwork
from src.feature_engineering import StateSpaceBuilder, ActionSpaceWrapper


class ModelInferenceEngine:
    """
    Class 14: Model inference engine for real-time sepsis treatment recommendations.
    Loads trained models and provides action predictions.
    """
    
    def __init__(self, config_path: str = "config.yaml", model_path: Optional[str] = None):
        """
        Initialize the inference engine.
        
        Args:
            config_path: Path to configuration file
            model_path: Path to trained model checkpoint (overrides config if provided)
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set model path
        if model_path is None:
            model_path = self.config.get('MODEL_PATH', 'models/sepsis_double_dqn.pth')
        self.model_path = model_path
        
        # Initialize components
        self.state_dim = self.config.get('STATE_DIM', 6)
        self.action_dim = self.config.get('ACTION_DIM', 25)
        
        self.state_builder = StateSpaceBuilder(state_dim=self.state_dim, normalize=True)
        self.action_wrapper = ActionSpaceWrapper()
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the trained Q-network model."""
        if not os.path.exists(self.model_path):
            print(f"Warning: Model file not found at {self.model_path}")
            print("Initializing untrained model...")
            self.model = QNetwork(self.state_dim, self.action_dim).to(self.device)
            self.model.eval()
            return
        
        try:
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Initialize model
            self.model = QNetwork(self.state_dim, self.action_dim).to(self.device)
            
            # Load state dict
            if 'q_network_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['q_network_state_dict'])
            elif 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()
            print(f"Model loaded successfully from {self.model_path}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Initializing untrained model...")
            self.model = QNetwork(self.state_dim, self.action_dim).to(self.device)
            self.model.eval()
    
    def predict_action(self, state_dict: Dict[str, float], 
                      return_q_values: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """
        Predict optimal action for given patient state.
        
        Args:
            state_dict: Dictionary with patient state values
                       Expected keys: 'hr', 'bp', 'o2', 'sofa', 'age', 'weight'
            return_q_values: Whether to return Q-values for all actions
            
        Returns:
            Tuple of (action_index, optional_q_values_array)
        """
        # Build state vector
        state = self.state_builder.build_state(state_dict)
        
        # Convert to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.model(state_tensor)
            q_values_np = q_values.cpu().numpy().squeeze()
        
        # Select best action
        action = np.argmax(q_values_np)
        
        if return_q_values:
            return action, q_values_np
        else:
            return action, None
    
    def predict_action_from_array(self, state_array: np.ndarray,
                                 return_q_values: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """
        Predict optimal action from state array.
        
        Args:
            state_array: State vector array
            return_q_values: Whether to return Q-values for all actions
            
        Returns:
            Tuple of (action_index, optional_q_values_array)
        """
        # Build state vector (normalize if needed)
        state = self.state_builder.build_state(state_array)
        
        # Convert to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.model(state_tensor)
            q_values_np = q_values.cpu().numpy().squeeze()
        
        # Select best action
        action = np.argmax(q_values_np)
        
        if return_q_values:
            return action, q_values_np
        else:
            return action, None
    
    def get_action_explanation(self, action: int) -> Dict[str, str]:
        """
        Get human-readable explanation of an action.
        
        Args:
            action: Action index
            
        Returns:
            Dictionary with action explanation
        """
        action_name = self.action_wrapper.get_action_name(action)
        fluid_idx, vaso_idx = self.action_wrapper.action_to_tuple(action)
        
        explanation = {
            'action_index': action,
            'action_name': action_name,
            'fluid_action': fluid_idx,
            'vasopressor_action': vaso_idx,
            'fluid_name': self.action_wrapper.fluid_names[fluid_idx] if fluid_idx < len(self.action_wrapper.fluid_names) else f"Fluid {fluid_idx}",
            'vasopressor_name': self.action_wrapper.vasopressor_names[vaso_idx] if vaso_idx < len(self.action_wrapper.vasopressor_names) else f"Vasopressor {vaso_idx}"
        }
        
        return explanation
    
    def get_top_actions(self, state_dict: Dict[str, float], top_k: int = 5) -> list:
        """
        Get top-k recommended actions with their Q-values.
        
        Args:
            state_dict: Dictionary with patient state values
            top_k: Number of top actions to return
            
        Returns:
            List of dictionaries with action info and Q-values
        """
        action, q_values = self.predict_action(state_dict, return_q_values=True)
        
        # Get top-k actions
        top_indices = np.argsort(q_values)[-top_k:][::-1]
        
        top_actions = []
        for idx in top_indices:
            action_info = self.get_action_explanation(idx)
            action_info['q_value'] = float(q_values[idx])
            top_actions.append(action_info)
        
        return top_actions
    
    def reload_model(self, model_path: Optional[str] = None):
        """
        Reload the model from file.
        
        Args:
            model_path: Optional new model path
        """
        if model_path:
            self.model_path = model_path
        self._load_model()
    
    def is_model_loaded(self) -> bool:
        """Check if model is successfully loaded."""
        return self.model is not None
