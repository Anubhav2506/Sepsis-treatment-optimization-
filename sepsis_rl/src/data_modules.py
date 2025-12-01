"""
Data modules for Sepsis RL project.
Contains SyntheticDataGenerator (Class 1) and MIMICDataLoader (Class 2).
"""

import numpy as np
import pandas as pd
import os
from typing import Optional, List, Dict, Tuple


class SyntheticDataGenerator:
    """
    Class 1: Generates synthetic sepsis patient trajectories for training.
    Creates realistic patient data with state transitions and actions.
    """
    
    def __init__(self, n_trajectories: int = 1000, trajectory_length: int = 50, seed: int = 42):
        """
        Initialize the synthetic data generator.
        
        Args:
            n_trajectories: Number of patient trajectories to generate
            trajectory_length: Length of each trajectory (time steps)
            seed: Random seed for reproducibility
        """
        self.n_trajectories = n_trajectories
        self.trajectory_length = trajectory_length
        self.seed = seed
        np.random.seed(seed)
        
    def generate_trajectory(self, patient_id: int) -> pd.DataFrame:
        """
        Generate a single patient trajectory.
        
        Args:
            patient_id: Unique identifier for the patient
            
        Returns:
            DataFrame with columns: patient_id, timestep, hr, bp, o2, sofa, age, weight, 
                                   fluid_action, vasopressor_action, reward, next_hr, 
                                   next_bp, next_o2, next_sofa, done
        """
        # Initialize patient baseline characteristics
        age = np.random.uniform(30, 80)
        weight = np.random.uniform(50, 100)
        
        # Initialize state variables
        hr = np.random.uniform(60, 120)  # Heart rate
        bp = np.random.uniform(90, 140)  # Blood pressure (systolic)
        o2 = np.random.uniform(85, 100)  # Oxygen saturation
        sofa = np.random.uniform(0, 10)  # SOFA score
        
        trajectory = []
        
        for timestep in range(self.trajectory_length):
            # Sample actions (5 fluids x 5 vasopressors = 25 actions)
            fluid_action = np.random.randint(0, 5)  # 0-4: different fluid types/doses
            vasopressor_action = np.random.randint(0, 5)  # 0-4: different vasopressor types/doses
            
            # Calculate reward based on current state
            reward = self._calculate_reward(hr, bp, o2, sofa)
            
            # Simulate state transition based on actions and current state
            next_hr, next_bp, next_o2, next_sofa = self._simulate_transition(
                hr, bp, o2, sofa, fluid_action, vasopressor_action
            )
            
            # Determine if episode is done (patient stabilized or died)
            done = (sofa < 2 and bp > 100 and o2 > 95) or (sofa > 15) or (timestep == self.trajectory_length - 1)
            
            trajectory.append({
                'patient_id': patient_id,
                'timestep': timestep,
                'hr': hr,
                'bp': bp,
                'o2': o2,
                'sofa': sofa,
                'age': age,
                'weight': weight,
                'fluid_action': fluid_action,
                'vasopressor_action': vasopressor_action,
                'action': fluid_action * 5 + vasopressor_action,  # Combined action index
                'reward': reward,
                'next_hr': next_hr,
                'next_bp': next_bp,
                'next_o2': next_o2,
                'next_sofa': next_sofa,
                'done': done
            })
            
            # Update state for next iteration
            hr, bp, o2, sofa = next_hr, next_bp, next_o2, next_sofa
            
            if done and timestep < self.trajectory_length - 1:
                break
                
        return pd.DataFrame(trajectory)
    
    def _calculate_reward(self, hr: float, bp: float, o2: float, sofa: float) -> float:
        """
        Calculate reward based on patient state.
        Higher reward for better physiological parameters.
        """
        # Normalize to [0, 1] ranges
        hr_norm = 1.0 - abs(hr - 80) / 80  # Optimal around 80
        bp_norm = 1.0 - abs(bp - 120) / 60  # Optimal around 120
        o2_norm = (o2 - 85) / 15  # Higher is better, range 85-100
        sofa_norm = 1.0 - sofa / 20  # Lower is better
        
        # Weighted combination
        reward = 0.2 * hr_norm + 0.3 * bp_norm + 0.3 * o2_norm + 0.2 * sofa_norm
        
        # Penalty for extreme values
        if hr < 40 or hr > 150:
            reward -= 0.5
        if bp < 70 or bp > 180:
            reward -= 0.5
        if o2 < 80:
            reward -= 1.0
            
        return np.clip(reward, -2.0, 1.0)
    
    def _simulate_transition(self, hr: float, bp: float, o2: float, sofa: float,
                            fluid_action: int, vasopressor_action: int) -> Tuple[float, float, float, float]:
        """
        Simulate state transition based on actions.
        """
        # Fluid effects
        fluid_effects = {
            0: {'bp': 0, 'o2': 0},  # No fluid
            1: {'bp': 2, 'o2': 1},  # Small fluid bolus
            2: {'bp': 5, 'o2': 2},  # Medium fluid bolus
            3: {'bp': 8, 'o2': 3},  # Large fluid bolus
            4: {'bp': 10, 'o2': 4}  # Very large fluid bolus
        }
        
        # Vasopressor effects
        vasopressor_effects = {
            0: {'bp': 0, 'hr': 0},  # No vasopressor
            1: {'bp': 3, 'hr': -2},  # Low dose
            2: {'bp': 6, 'hr': -4},  # Medium dose
            3: {'bp': 9, 'hr': -6},  # High dose
            4: {'bp': 12, 'hr': -8}  # Very high dose
        }
        
        effect = fluid_effects[fluid_action]
        vaso_effect = vasopressor_effects[vasopressor_action]
        
        # Apply effects with some randomness
        next_bp = bp + effect['bp'] + vaso_effect['bp'] + np.random.normal(0, 2)
        next_o2 = o2 + effect['o2'] + np.random.normal(0, 1)
        next_hr = hr + vaso_effect['hr'] + np.random.normal(0, 3)
        
        # SOFA score changes based on overall improvement/deterioration
        improvement = (next_bp - bp) / 10 + (next_o2 - o2) / 5
        next_sofa = sofa - improvement * 0.5 + np.random.normal(0, 0.3)
        
        # Clip to realistic ranges
        next_hr = np.clip(next_hr, 30, 200)
        next_bp = np.clip(next_bp, 50, 200)
        next_o2 = np.clip(next_o2, 70, 100)
        next_sofa = np.clip(next_sofa, 0, 20)
        
        return next_hr, next_bp, next_o2, next_sofa
    
    def generate_and_save(self, output_path: str) -> pd.DataFrame:
        """
        Generate all trajectories and save to CSV.
        
        Args:
            output_path: Path to save the CSV file
            
        Returns:
            Combined DataFrame with all trajectories
        """
        all_trajectories = []
        
        for patient_id in range(self.n_trajectories):
            trajectory = self.generate_trajectory(patient_id)
            all_trajectories.append(trajectory)
            
        combined_df = pd.concat(all_trajectories, ignore_index=True)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save to CSV
        combined_df.to_csv(output_path, index=False)
        print(f"Generated {self.n_trajectories} trajectories and saved to {output_path}")
        
        return combined_df


class MIMICDataLoader:
    """
    Class 2: Loader for MIMIC-III dataset (placeholder for real data integration).
    Provides interface for loading and preprocessing MIMIC-III sepsis data.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the MIMIC data loader.
        
        Args:
            data_path: Path to MIMIC-III data file (optional)
        """
        self.data_path = data_path
        self.data: Optional[pd.DataFrame] = None
        
    def load(self, data_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load MIMIC-III data from file.
        
        Args:
            data_path: Path to data file (overrides instance data_path if provided)
            
        Returns:
            Loaded DataFrame
        """
        path = data_path or self.data_path
        if path is None:
            raise ValueError("No data path provided")
            
        if not os.path.exists(path):
            raise FileNotFoundError(f"Data file not found: {path}")
            
        self.data = pd.read_csv(path)
        return self.data
    
    def preprocess(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Preprocess MIMIC-III data for RL training.
        
        Args:
            df: DataFrame to preprocess (uses self.data if None)
            
        Returns:
            Preprocessed DataFrame
        """
        data = df if df is not None else self.data
        if data is None:
            raise ValueError("No data available. Call load() first.")
            
        # Placeholder preprocessing steps
        # In real implementation, this would include:
        # - Handling missing values
        # - Normalizing features
        # - Creating action mappings
        # - Creating reward signals
        
        processed = data.copy()
        
        # Example: Normalize numerical columns if they exist
        numeric_cols = ['hr', 'bp', 'o2', 'sofa', 'age', 'weight']
        for col in numeric_cols:
            if col in processed.columns:
                processed[col] = (processed[col] - processed[col].mean()) / (processed[col].std() + 1e-8)
        
        return processed
    
    def get_trajectories(self, df: Optional[pd.DataFrame] = None) -> List[pd.DataFrame]:
        """
        Split data into individual patient trajectories.
        
        Args:
            df: DataFrame to split (uses self.data if None)
            
        Returns:
            List of DataFrames, one per patient trajectory
        """
        data = df if df is not None else self.data
        if data is None:
            raise ValueError("No data available. Call load() first.")
            
        if 'patient_id' not in data.columns:
            raise ValueError("Data must contain 'patient_id' column")
            
        trajectories = []
        for patient_id in data['patient_id'].unique():
            patient_data = data[data['patient_id'] == patient_id].copy()
            patient_data = patient_data.sort_values('timestep')
            trajectories.append(patient_data)
            
        return trajectories
