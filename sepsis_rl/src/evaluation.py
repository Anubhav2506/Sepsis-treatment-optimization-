"""
Evaluation modules for Sepsis RL project.
Contains SafetyConstraint (Class 11) and PolicyEvaluator (Class 12).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from src.agents import DoubleDQNAgent
from src.environment import SepsisEnvironment


class SafetyConstraint:
    """
    Class 11: Safety constraints for sepsis treatment policies.
    Ensures actions comply with clinical safety guidelines.
    """
    
    def __init__(self, max_fluid_rate: float = 2000.0, max_vasopressor_dose: float = 0.5,
                 min_bp_threshold: float = 70.0, max_hr_threshold: float = 150.0,
                 min_o2_threshold: float = 80.0):
        """
        Initialize safety constraints.
        
        Args:
            max_fluid_rate: Maximum fluid rate per hour (ml)
            max_vasopressor_dose: Maximum vasopressor dose
            min_bp_threshold: Minimum safe blood pressure
            max_hr_threshold: Maximum safe heart rate
            min_o2_threshold: Minimum safe oxygen saturation
        """
        self.max_fluid_rate = max_fluid_rate
        self.max_vasopressor_dose = max_vasopressor_dose
        self.min_bp_threshold = min_bp_threshold
        self.max_hr_threshold = max_hr_threshold
        self.min_o2_threshold = min_o2_threshold
        
        # Action mapping (assuming 5 fluids x 5 vasopressors)
        self.fluid_doses = [0, 250, 500, 1000, 2000]  # ml
        self.vasopressor_doses = [0, 0.1, 0.2, 0.3, 0.5]  # dose units
    
    def is_action_safe(self, action: int, state: np.ndarray, 
                      previous_actions: Optional[List[int]] = None) -> Tuple[bool, str]:
        """
        Check if an action is safe given the current state.
        
        Args:
            action: Action index to check
            state: Current state vector
            previous_actions: List of previous actions (for cumulative constraints)
            
        Returns:
            Tuple of (is_safe, reason)
        """
        # Decode action (assuming 5 fluids x 5 vasopressors)
        fluid_idx = action // 5
        vasopressor_idx = action % 5
        
        fluid_dose = self.fluid_doses[fluid_idx] if fluid_idx < len(self.fluid_doses) else 0
        vasopressor_dose = self.vasopressor_doses[vasopressor_idx] if vasopressor_idx < len(self.vasopressor_doses) else 0
        
        # Extract state components (assuming order: hr, bp, o2, sofa, age, weight)
        # Note: state might be normalized, so we check thresholds carefully
        hr = state[0] if len(state) > 0 else 80
        bp = state[1] if len(state) > 1 else 120
        o2 = state[2] if len(state) > 2 else 95
        
        # Check fluid constraints
        if fluid_dose > self.max_fluid_rate:
            return False, f"Fluid dose {fluid_dose}ml exceeds maximum {self.max_fluid_rate}ml"
        
        # Check vasopressor constraints
        if vasopressor_dose > self.max_vasopressor_dose:
            return False, f"Vasopressor dose {vasopressor_dose} exceeds maximum {self.max_vasopressor_dose}"
        
        # Check cumulative fluid over recent actions (if provided)
        if previous_actions is not None and len(previous_actions) > 0:
            recent_fluids = [self.fluid_doses[a // 5] for a in previous_actions[-3:]]
            total_recent_fluid = sum(recent_fluids)
            if total_recent_fluid + fluid_dose > self.max_fluid_rate * 2:
                return False, f"Cumulative fluid dose too high: {total_recent_fluid + fluid_dose}ml"
        
        # State-based constraints
        # If BP is already very high, avoid high vasopressor
        if bp > 0.5 and vasopressor_dose > 0.2:  # Assuming normalized state
            return False, "High vasopressor dose with already elevated BP"
        
        # If HR is very high, avoid high vasopressor
        if hr > 0.5 and vasopressor_dose > 0.2:  # Assuming normalized state
            return False, "High vasopressor dose with already elevated HR"
        
        # If O2 is critically low, prioritize fluid/oxygen over vasopressor
        if o2 < -1.0 and vasopressor_dose > 0.3:  # Assuming normalized state
            return False, "High vasopressor dose with critically low O2"
        
        return True, "Action is safe"
    
    def filter_actions(self, actions: List[int], state: np.ndarray,
                      previous_actions: Optional[List[int]] = None) -> List[int]:
        """
        Filter out unsafe actions from a list.
        
        Args:
            actions: List of action indices
            state: Current state vector
            previous_actions: List of previous actions
            
        Returns:
            List of safe action indices
        """
        safe_actions = []
        for action in actions:
            is_safe, _ = self.is_action_safe(action, state, previous_actions)
            if is_safe:
                safe_actions.append(action)
        return safe_actions
    
    def get_safe_action_mask(self, state: np.ndarray, action_dim: int = 25,
                            previous_actions: Optional[List[int]] = None) -> np.ndarray:
        """
        Get a boolean mask of safe actions.
        
        Args:
            state: Current state vector
            action_dim: Dimension of action space
            previous_actions: List of previous actions
            
        Returns:
            Boolean array where True indicates safe action
        """
        mask = np.zeros(action_dim, dtype=bool)
        for action in range(action_dim):
            is_safe, _ = self.is_action_safe(action, state, previous_actions)
            mask[action] = is_safe
        return mask


class PolicyEvaluator:
    """
    Class 12: Evaluates RL policies on sepsis treatment tasks.
    Provides comprehensive evaluation metrics and comparison capabilities.
    """
    
    def __init__(self, env: SepsisEnvironment, safety_constraint: Optional[SafetyConstraint] = None):
        """
        Initialize the policy evaluator.
        
        Args:
            env: Environment to evaluate on
            safety_constraint: Optional safety constraint checker
        """
        self.env = env
        self.safety_constraint = safety_constraint
    
    def evaluate_agent(self, agent: DoubleDQNAgent, n_episodes: int = 100,
                      use_safety: bool = True, epsilon: float = 0.0) -> Dict:
        """
        Evaluate an agent on the environment.
        
        Args:
            agent: Agent to evaluate
            n_episodes: Number of episodes to run
            use_safety: Whether to apply safety constraints
            epsilon: Exploration probability (0 for evaluation)
            
        Returns:
            Dictionary with evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        episode_survival = []
        episode_stabilization = []
        unsafe_action_counts = []
        state_history = []
        action_history = []
        
        for episode in range(n_episodes):
            state, info = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            unsafe_count = 0
            previous_actions = []
            
            episode_states = [state.copy()]
            episode_actions = []
            
            while not done:
                # Select action
                if use_safety and self.safety_constraint is not None:
                    # Get Q-values and filter unsafe actions
                    q_values = agent.get_q_values(state)
                    safe_mask = self.safety_constraint.get_safe_action_mask(
                        state, agent.action_dim, previous_actions
                    )
                    
                    # Mask unsafe actions
                    q_values[~safe_mask] = -np.inf
                    action = np.argmax(q_values)
                    
                    # Check if action is safe
                    is_safe, _ = self.safety_constraint.is_action_safe(
                        action, state, previous_actions
                    )
                    if not is_safe:
                        unsafe_count += 1
                else:
                    action = agent.select_action(state, epsilon=epsilon)
                
                # Take step
                next_state, reward, terminated, truncated, step_info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                previous_actions.append(action)
                episode_states.append(next_state.copy())
                episode_actions.append(action)
                
                state = next_state
            
            # Determine outcome
            final_state = episode_states[-1]
            raw_state = step_info.get('raw_state', {})
            final_sofa = raw_state.get('sofa', final_state[3] if len(final_state) > 3 else 5)
            final_bp = raw_state.get('bp', final_state[1] if len(final_state) > 1 else 120)
            final_o2 = raw_state.get('o2', final_state[2] if len(final_state) > 2 else 95)
            
            survived = final_sofa <= 15
            stabilized = (final_sofa < 2 and final_bp > 100 and final_o2 > 95)
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_survival.append(1 if survived else 0)
            episode_stabilization.append(1 if stabilized else 0)
            unsafe_action_counts.append(unsafe_count)
            state_history.append(episode_states)
            action_history.append(episode_actions)
        
        # Compute statistics
        metrics = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'survival_rate': np.mean(episode_survival),
            'stabilization_rate': np.mean(episode_stabilization),
            'mean_unsafe_actions': np.mean(unsafe_action_counts),
            'total_unsafe_actions': np.sum(unsafe_action_counts),
            'state_history': state_history,
            'action_history': action_history
        }
        
        return metrics
    
    def compare_policies(self, agents: Dict[str, DoubleDQNAgent], 
                        n_episodes: int = 100) -> Dict:
        """
        Compare multiple policies.
        
        Args:
            agents: Dictionary mapping policy names to agents
            n_episodes: Number of episodes per policy
            
        Returns:
            Dictionary with comparison metrics
        """
        results = {}
        for name, agent in agents.items():
            print(f"Evaluating {name}...")
            metrics = self.evaluate_agent(agent, n_episodes=n_episodes)
            results[name] = metrics
        
        return results
    
    def compute_treatment_statistics(self, action_history: List[List[int]]) -> Dict:
        """
        Compute statistics about treatment patterns.
        
        Args:
            action_history: List of action sequences from episodes
            
        Returns:
            Dictionary with treatment statistics
        """
        all_actions = [action for episode_actions in action_history for action in episode_actions]
        
        if len(all_actions) == 0:
            return {}
        
        # Decode actions
        fluid_actions = [a // 5 for a in all_actions]
        vasopressor_actions = [a % 5 for a in all_actions]
        
        # Compute statistics
        stats = {
            'total_actions': len(all_actions),
            'fluid_distribution': {
                f'fluid_{i}': fluid_actions.count(i) / len(fluid_actions)
                for i in range(5)
            },
            'vasopressor_distribution': {
                f'vasopressor_{i}': vasopressor_actions.count(i) / len(vasopressor_actions)
                for i in range(5)
            },
            'mean_episode_length': np.mean([len(actions) for actions in action_history]),
            'std_episode_length': np.std([len(actions) for actions in action_history])
        }
        
        return stats
