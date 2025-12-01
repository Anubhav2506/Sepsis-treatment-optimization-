# Sepsis Treatment RL Project

A comprehensive Reinforcement Learning project for Sepsis Treatment Optimization using Offline Double DQN.

## Project Structure

```
sepsis_rl/
├── config.yaml              # Configuration file
├── requirements.txt         # Python dependencies
├── main_train.py           # Main training script
├── README.md               # This file
├── data/
│   ├── raw/                # Raw data files
│   └── processed/          # Processed data files
├── models/                 # Saved model checkpoints
├── src/
│   ├── __init__.py
│   ├── data_modules.py     # Classes 1-2: Data generation and loading
│   ├── feature_engineering.py  # Classes 3-4: State/action space builders
│   ├── environment.py      # Classes 5-6: Environment and reward calculator
│   ├── models.py           # Classes 7-8: Neural network models
│   ├── agents.py           # Classes 9-10: RL agent and replay memory
│   ├── evaluation.py       # Classes 11-12: Evaluation and safety constraints
│   └── utils.py            # Class 13: Visualization utilities
└── web/
    ├── app.py              # Streamlit app entry point
    ├── interface.py        # Class 15: Web application interface
    └── inference.py        # Class 14: Model inference engine
```

## The 15 Classes

1. **SyntheticDataGenerator** (`src/data_modules.py`) - Generates synthetic sepsis patient trajectories
2. **MIMICDataLoader** (`src/data_modules.py`) - Loads and preprocesses MIMIC-III data
3. **StateSpaceBuilder** (`src/feature_engineering.py`) - Builds and normalizes state representations
4. **ActionSpaceWrapper** (`src/feature_engineering.py`) - Manages action space and mappings
5. **RewardCalculator** (`src/environment.py`) - Calculates rewards based on patient state
6. **SepsisEnvironment** (`src/environment.py`) - Gymnasium-compatible RL environment
7. **QNetwork** (`src/models.py`) - Deep Q-Network for value function approximation
8. **ClinicianPolicy** (`src/models.py`) - Baseline clinician policy network
9. **ReplayMemory** (`src/agents.py`) - Experience replay buffer
10. **DoubleDQNAgent** (`src/agents.py`) - Double Deep Q-Network agent
11. **SafetyConstraint** (`src/evaluation.py`) - Safety constraints for treatment policies
12. **PolicyEvaluator** (`src/evaluation.py`) - Comprehensive policy evaluation
13. **Visualizer** (`src/utils.py`) - Visualization utilities for training metrics
14. **ModelInferenceEngine** (`web/inference.py`) - Real-time inference engine
15. **SepsisWebApp** (`web/interface.py`) - Streamlit web application

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train the Double DQN agent:

```bash
python main_train.py
```

The training script will:
1. Load configuration from `config.yaml`
2. Generate synthetic data if not present
3. Initialize the environment and agent
4. Run the training loop for the specified number of episodes
5. Save model checkpoints periodically
6. Generate training curves

### Web Interface

Launch the Streamlit web application:

```bash
streamlit run web/app.py
```

The web interface allows you to:
- Input patient state parameters
- Get treatment recommendations from the trained model
- View top-k action recommendations
- Track treatment history

## Configuration

Edit `config.yaml` to adjust hyperparameters:

```yaml
# RL Hyperparameters
GAMMA: 0.99
LR: 1e-4
BATCH_SIZE: 64
REPLAY_SIZE: 10000
TARGET_UPDATE_FREQ: 1000

# Environment/Data Parameters
STATE_DIM: 6  # HR, BP, O2, SOFA, Age, Weight
ACTION_DIM: 25 # 5 fluids x 5 vasopressors
EPISODES: 5000
DATA_PATH: "data/raw/synthetic_sepsis.csv"
MODEL_PATH: "models/sepsis_double_dqn.pth"
```

## State and Action Spaces

### State Space (6 dimensions)
- Heart Rate (HR)
- Blood Pressure (BP)
- Oxygen Saturation (O2)
- SOFA Score
- Age
- Weight

### Action Space (25 actions)
- 5 fluid administration levels × 5 vasopressor administration levels
- Actions range from no treatment to maximum treatment

## Features

- **Offline RL**: Trains on offline data (synthetic or MIMIC-III)
- **Double DQN**: Uses Double Deep Q-Network for stable learning
- **Safety Constraints**: Enforces clinical safety guidelines
- **Comprehensive Evaluation**: Multiple metrics including survival and stabilization rates
- **Web Interface**: Interactive Streamlit app for real-time recommendations
- **Visualization**: Training curves and policy analysis tools

## Disclaimer

This is a research tool and should not be used as the sole basis for clinical decisions. Always consult with qualified medical professionals.

## License

This project is for educational and research purposes.

