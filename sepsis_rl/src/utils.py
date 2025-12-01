"""
Utility modules for Sepsis RL project.
Contains Visualizer (Class 13).
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional, Tuple
import pandas as pd


class Visualizer:
    """
    Class 13: Visualization utilities for training metrics and policy analysis.
    Provides plotting capabilities for RL training and evaluation.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size (width, height)
        """
        self.figsize = figsize
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            try:
                plt.style.use('seaborn-darkgrid')
            except:
                plt.style.use('default')
    
    def plot_training_curves(self, loss_history: List[float], reward_history: Optional[List[float]] = None,
                            save_path: Optional[str] = None, show: bool = True):
        """
        Plot training curves (loss and rewards).
        
        Args:
            loss_history: List of loss values
            reward_history: Optional list of reward values
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(1, 2 if reward_history else 1, figsize=self.figsize)
        
        if reward_history:
            axes = axes.flatten()
        else:
            axes = [axes]
        
        # Plot loss
        axes[0].plot(loss_history, alpha=0.7, color='blue')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Training Step')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)
        
        # Smooth loss curve
        if len(loss_history) > 100:
            window = min(100, len(loss_history) // 10)
            smoothed = pd.Series(loss_history).rolling(window=window, center=True).mean()
            axes[0].plot(smoothed, color='red', linewidth=2, label='Smoothed')
            axes[0].legend()
        
        # Plot rewards if provided
        if reward_history:
            axes[1].plot(reward_history, alpha=0.7, color='green')
            axes[1].set_title('Episode Rewards')
            axes[1].set_xlabel('Episode')
            axes[1].set_ylabel('Reward')
            axes[1].grid(True, alpha=0.3)
            
            # Smooth reward curve
            if len(reward_history) > 100:
                window = min(100, len(reward_history) // 10)
                smoothed = pd.Series(reward_history).rolling(window=window, center=True).mean()
                axes[1].plot(smoothed, color='orange', linewidth=2, label='Smoothed')
                axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_episode_trajectory(self, state_history: List[np.ndarray], 
                               action_history: List[int],
                               reward_history: Optional[List[float]] = None,
                               save_path: Optional[str] = None, show: bool = True):
        """
        Plot a single episode trajectory showing state evolution.
        
        Args:
            state_history: List of state vectors
            action_history: List of actions taken
            reward_history: Optional list of rewards
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        n_steps = len(state_history)
        if n_steps == 0:
            return
        
        # Extract state components
        states = np.array(state_history)
        hrs = states[:, 0] if states.shape[1] > 0 else np.zeros(n_steps)
        bps = states[:, 1] if states.shape[1] > 1 else np.zeros(n_steps)
        o2s = states[:, 2] if states.shape[1] > 2 else np.zeros(n_steps)
        sofas = states[:, 3] if states.shape[1] > 3 else np.zeros(n_steps)
        
        # Create subplots
        n_plots = 4 + (1 if reward_history else 0)
        fig, axes = plt.subplots(n_plots, 1, figsize=(self.figsize[0], 2 * n_plots))
        
        if n_plots == 1:
            axes = [axes]
        
        timesteps = np.arange(n_steps)
        
        # Plot HR
        axes[0].plot(timesteps, hrs, marker='o', markersize=4, color='red')
        axes[0].set_ylabel('Heart Rate')
        axes[0].set_title('Patient State Trajectory')
        axes[0].grid(True, alpha=0.3)
        
        # Plot BP
        axes[1].plot(timesteps, bps, marker='o', markersize=4, color='blue')
        axes[1].set_ylabel('Blood Pressure')
        axes[1].grid(True, alpha=0.3)
        
        # Plot O2
        axes[2].plot(timesteps, o2s, marker='o', markersize=4, color='green')
        axes[2].set_ylabel('O2 Saturation')
        axes[2].grid(True, alpha=0.3)
        
        # Plot SOFA
        axes[3].plot(timesteps, sofas, marker='o', markersize=4, color='purple')
        axes[3].set_ylabel('SOFA Score')
        axes[3].set_xlabel('Timestep')
        axes[3].grid(True, alpha=0.3)
        
        # Plot rewards if provided
        if reward_history:
            axes[4].plot(timesteps[:len(reward_history)], reward_history, 
                        marker='o', markersize=4, color='orange')
            axes[4].set_ylabel('Reward')
            axes[4].set_xlabel('Timestep')
            axes[4].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_action_distribution(self, action_history: List[List[int]],
                                action_names: Optional[List[str]] = None,
                                save_path: Optional[str] = None, show: bool = True):
        """
        Plot distribution of actions taken.
        
        Args:
            action_history: List of action sequences from episodes
            action_names: Optional list of action names
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        all_actions = [action for episode_actions in action_history for action in episode_actions]
        
        if len(all_actions) == 0:
            return
        
        # Count actions
        unique_actions, counts = np.unique(all_actions, return_counts=True)
        action_counts = dict(zip(unique_actions, counts))
        
        # Create labels
        if action_names is None:
            labels = [f'Action {i}' for i in unique_actions]
        else:
            labels = [action_names[i] if i < len(action_names) else f'Action {i}' 
                     for i in unique_actions]
        
        # Plot
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.bar(range(len(unique_actions)), [action_counts.get(a, 0) for a in unique_actions],
               color='steelblue', alpha=0.7)
        ax.set_xticks(range(len(unique_actions)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Frequency')
        ax.set_title('Action Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_evaluation_metrics(self, metrics: Dict, save_path: Optional[str] = None, 
                               show: bool = True):
        """
        Plot evaluation metrics comparison.
        
        Args:
            metrics: Dictionary with evaluation metrics
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        # Extract metrics
        mean_reward = metrics.get('mean_reward', 0)
        std_reward = metrics.get('std_reward', 0)
        survival_rate = metrics.get('survival_rate', 0)
        stabilization_rate = metrics.get('stabilization_rate', 0)
        
        # Plot 1: Mean reward with error bars
        axes[0].bar(['Mean Reward'], [mean_reward], yerr=[std_reward], 
                   color='green', alpha=0.7, capsize=10)
        axes[0].set_ylabel('Reward')
        axes[0].set_title('Mean Episode Reward')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Survival and stabilization rates
        rates = [survival_rate, stabilization_rate]
        labels = ['Survival Rate', 'Stabilization Rate']
        axes[1].bar(labels, rates, color=['blue', 'orange'], alpha=0.7)
        axes[1].set_ylabel('Rate')
        axes[1].set_title('Patient Outcomes')
        axes[1].set_ylim([0, 1])
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Episode length distribution
        if 'state_history' in metrics:
            episode_lengths = [len(states) for states in metrics['state_history']]
            axes[2].hist(episode_lengths, bins=20, color='purple', alpha=0.7, edgecolor='black')
            axes[2].set_xlabel('Episode Length')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('Episode Length Distribution')
            axes[2].grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Treatment statistics
        if 'action_history' in metrics:
            all_actions = [a for ep_actions in metrics['action_history'] for a in ep_actions]
            if len(all_actions) > 0:
                fluid_actions = [a // 5 for a in all_actions]
                fluid_counts = [fluid_actions.count(i) for i in range(5)]
                axes[3].bar(range(5), fluid_counts, color='teal', alpha=0.7)
                axes[3].set_xlabel('Fluid Action Level')
                axes[3].set_ylabel('Frequency')
                axes[3].set_title('Fluid Treatment Distribution')
                axes[3].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_policy_comparison(self, comparison_results: Dict[str, Dict],
                              save_path: Optional[str] = None, show: bool = True):
        """
        Plot comparison of multiple policies.
        
        Args:
            comparison_results: Dictionary mapping policy names to metrics
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        policies = list(comparison_results.keys())
        mean_rewards = [comparison_results[p].get('mean_reward', 0) for p in policies]
        survival_rates = [comparison_results[p].get('survival_rate', 0) for p in policies]
        stabilization_rates = [comparison_results[p].get('stabilization_rate', 0) for p in policies]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Mean rewards
        axes[0].bar(policies, mean_rewards, color='green', alpha=0.7)
        axes[0].set_ylabel('Mean Reward')
        axes[0].set_title('Mean Episode Rewards')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Survival rates
        axes[1].bar(policies, survival_rates, color='blue', alpha=0.7)
        axes[1].set_ylabel('Survival Rate')
        axes[1].set_title('Survival Rates')
        axes[1].set_ylim([0, 1])
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Stabilization rates
        axes[2].bar(policies, stabilization_rates, color='orange', alpha=0.7)
        axes[2].set_ylabel('Stabilization Rate')
        axes[2].set_title('Stabilization Rates')
        axes[2].set_ylim([0, 1])
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
