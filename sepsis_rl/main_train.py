"""
Main training script for Sepsis RL project.
Trains a Double DQN agent on sepsis treatment optimization.
"""

import os
import sys
import yaml
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_modules import SyntheticDataGenerator
from src.environment import SepsisEnvironment
from src.agents import DoubleDQNAgent
from src.evaluation import PolicyEvaluator, SafetyConstraint
from src.utils import Visualizer


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    print("=" * 60)
    print("Sepsis RL Training - Double DQN")
    print("=" * 60)
    
    # Load configuration
    print("\n[1/6] Loading configuration...")
    config = load_config("config.yaml")
    
    # Extract hyperparameters
    gamma = config.get('GAMMA', 0.99)
    lr = config.get('LR', 1e-4)
    batch_size = config.get('BATCH_SIZE', 64)
    replay_size = config.get('REPLAY_SIZE', 10000)
    target_update_freq = config.get('TARGET_UPDATE_FREQ', 1000)
    state_dim = config.get('STATE_DIM', 6)
    action_dim = config.get('ACTION_DIM', 25)
    episodes = config.get('EPISODES', 5000)
    data_path = config.get('DATA_PATH', 'data/raw/synthetic_sepsis.csv')
    model_path = config.get('MODEL_PATH', 'models/sepsis_double_dqn.pth')
    
    print(f"  - Episodes: {episodes}")
    print(f"  - Learning Rate: {lr}")
    print(f"  - Gamma: {gamma}")
    print(f"  - Batch Size: {batch_size}")
    
    # Generate synthetic data
    print("\n[2/6] Generating synthetic data...")
    data_dir = os.path.dirname(data_path)
    if data_dir:
        os.makedirs(data_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        print(f"  - Generating data and saving to {data_path}...")
        generator = SyntheticDataGenerator(n_trajectories=1000, trajectory_length=50)
        generator.generate_and_save(data_path)
        print("  - Data generation complete!")
    else:
        print(f"  - Data file already exists at {data_path}, skipping generation.")
    
    # Initialize environment
    print("\n[3/6] Initializing environment...")
    env = SepsisEnvironment(
        data_path=data_path,
        state_dim=state_dim,
        action_dim=action_dim,
        use_synthetic=True
    )
    print("  - Environment initialized!")
    
    # Initialize agent
    print("\n[4/6] Initializing Double DQN agent...")
    agent = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        replay_size=replay_size,
        batch_size=batch_size,
        target_update_freq=target_update_freq
    )
    print("  - Agent initialized!")
    
    # Initialize evaluator
    print("\n[5/6] Initializing evaluator...")
    safety_constraint = SafetyConstraint()
    evaluator = PolicyEvaluator(env, safety_constraint=safety_constraint)
    print("  - Evaluator initialized!")
    
    # Initialize visualizer
    visualizer = Visualizer()
    
    # Training loop
    print("\n[6/6] Starting training...")
    print("=" * 60)
    
    # Training statistics
    episode_rewards = []
    episode_lengths = []
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.995
    epsilon = epsilon_start
    
    # Evaluation frequency
    eval_freq = 500
    save_freq = 1000
    
    # Create models directory
    model_dir = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    
    for episode in range(episodes):
        # Reset environment
        state, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Select action
            action = agent.select_action(state, epsilon=epsilon)
            
            # Take step
            next_state, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.update()
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_length += 1
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        # Store statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Print progress
        if (episode + 1) % 100 == 0:
            recent_rewards = episode_rewards[-100:]
            recent_lengths = episode_lengths[-100:]
            avg_reward = np.mean(recent_rewards)
            avg_length = np.mean(recent_lengths)
            avg_loss = np.mean(agent.loss_history[-100:]) if len(agent.loss_history) > 0 else 0.0
            
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Length: {avg_length:.1f} | "
                  f"Avg Loss: {avg_loss:.4f} | "
                  f"Epsilon: {epsilon:.3f}")
        
        # Periodic evaluation
        if (episode + 1) % eval_freq == 0:
            print(f"\n  Evaluating agent at episode {episode + 1}...")
            eval_metrics = evaluator.evaluate_agent(agent, n_episodes=10, use_safety=True, epsilon=0.0)
            print(f"  - Mean Reward: {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}")
            print(f"  - Survival Rate: {eval_metrics['survival_rate']:.2%}")
            print(f"  - Stabilization Rate: {eval_metrics['stabilization_rate']:.2%}")
        
        # Periodic checkpoint saving
        if (episode + 1) % save_freq == 0:
            checkpoint_path = model_path.replace('.pth', f'_episode_{episode + 1}.pth')
            agent.save_checkpoint(checkpoint_path)
    
    # Training complete
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    # Save final model
    print(f"\nSaving final model to {model_path}...")
    agent.save_checkpoint(model_path)
    print("Model saved!")
    
    # Final evaluation
    print("\nRunning final evaluation...")
    final_metrics = evaluator.evaluate_agent(agent, n_episodes=100, use_safety=True, epsilon=0.0)
    
    print("\nFinal Evaluation Results:")
    print(f"  - Mean Reward: {final_metrics['mean_reward']:.2f} ± {final_metrics['std_reward']:.2f}")
    print(f"  - Mean Episode Length: {final_metrics['mean_length']:.1f} ± {final_metrics['std_length']:.1f}")
    print(f"  - Survival Rate: {final_metrics['survival_rate']:.2%}")
    print(f"  - Stabilization Rate: {final_metrics['stabilization_rate']:.2%}")
    print(f"  - Mean Unsafe Actions: {final_metrics['mean_unsafe_actions']:.2f}")
    
    # Plot training curves
    print("\nGenerating training plots...")
    try:
        visualizer.plot_training_curves(
            loss_history=agent.loss_history,
            reward_history=episode_rewards,
            save_path="models/training_curves.png",
            show=False
        )
        print("Training curves saved to models/training_curves.png")
    except Exception as e:
        print(f"Warning: Could not generate training curves: {e}")
    
    print("\n" + "=" * 60)
    print("Training script completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
