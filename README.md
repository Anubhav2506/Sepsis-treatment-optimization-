<p align="center">
  <img src="https://img.shields.io/badge/RL-Double%20DQN-8B5CF6?style=for-the-badge&logo=pytorch&logoColor=white" alt="Double DQN"/>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Gymnasium-RL%20Env-0081A5?style=for-the-badge&logo=openaigym&logoColor=white" alt="Gymnasium"/>
</p>

<h1 align="center">🩺 Sepsis Treatment Optimization</h1>

<p align="center">
  <strong>Reinforcement Learning–driven clinical decision support for optimal sepsis management</strong>
</p>

<p align="center">
  <em>An Offline Double DQN agent trained on patient trajectory data to recommend optimal IV-fluid and vasopressor dosing strategies — reducing mortality risk through data-driven, interpretable treatment policies.</em>
</p>

---

## 🧠 Why Reinforcement Learning for Sepsis?

Sepsis is a life-threatening organ dysfunction triggered by the body's dysregulated response to infection. It is the **#1 cause of in-hospital mortality** worldwide, killing over **11 million people annually**. Treatment decisions — how much IV fluid to give, when to start vasopressors, and at what dose — are highly time-sensitive and patient-specific.

Traditional clinical protocols rely on static guidelines (e.g., Surviving Sepsis Campaign), but **every patient's hemodynamic trajectory is unique**. Reinforcement Learning flips the paradigm: instead of one-size-fits-all rules, an RL agent learns individualized treatment policies by optimizing long-term patient outcomes from historical ICU data.

**This project implements an Offline Double DQN** that learns from retrospective patient trajectories — recommending fluid and vasopressor doses that maximize the probability of patient survival.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        SEPSIS RL PIPELINE                               │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────────┐  │
│  │  Data Layer      │    │  RL Core         │    │  Evaluation        │  │
│  │─────────────────│    │─────────────────│    │─────────────────────│  │
│  │ SyntheticDataGen │───▶│ SepsisEnvironment│───▶│ PolicyEvaluator    │  │
│  │ MIMICDataLoader  │    │ RewardCalculator │    │ SafetyConstraint   │  │
│  │ StateSpaceBuilder│    │ Double DQN Agent │    │ Counterfactual Eval│  │
│  │ ActionSpaceWrapr │    │ ReplayMemory     │    │                    │  │
│  └─────────────────┘    └─────────────────┘    └─────────────────────┘  │
│           │                      │                        │              │
│           ▼                      ▼                        ▼              │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │  Inference & Visualization                                       │    │
│  │──────────────────────────────────────────────────────────────────│    │
│  │  ModelInference → Streamlit Web App → Treatment Recommendation   │    │
│  │  Visualizer → Training Curves, Q-value Heatmaps, Policy Maps     │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔁 **Offline Double DQN** | Reduces overestimation bias via dual Q-networks with separate action-selection and evaluation |
| 🧪 **Synthetic Data Engine** | Generates realistic patient trajectories with clinically grounded vital sign dynamics |
| 🏥 **MIMIC-III Integration** | Data loader for real ICU data from the MIMIC-III clinical database |
| 🎯 **25-Action Treatment Space** | 5 IV-fluid levels × 5 vasopressor levels = 25 discrete treatment combinations |
| 📊 **6-Dimensional State Space** | Heart Rate · Blood Pressure · SpO₂ · SOFA Score · Age · Weight |
| 🛡️ **Safety Constraints** | Hard clinical guardrails that prevent physiologically dangerous dosing recommendations |
| 📈 **Counterfactual Evaluation** | Off-policy evaluation using Importance Sampling and WIS estimators |
| 🖥️ **Streamlit Web App** | Interactive clinical dashboard for real-time treatment recommendations |

---

## 🔬 Reinforcement Learning Formulation

### State Space (s ∈ ℝ⁶)
```
s = [Heart Rate, Mean Arterial Pressure, SpO₂, SOFA Score, Age, Weight]
```
All features are z-score normalized before being fed to the Q-network.

### Action Space (a ∈ {0, 1, ..., 24})
```
Action = (fluid_level × 5) + vasopressor_level

   Vasopressor ──▶
   ┌───┬───┬───┬───┬───┐
F  │ 0 │ 1 │ 2 │ 3 │ 4 │  ← 0: None
l  ├───┼───┼───┼───┼───┤
u  │ 5 │ 6 │ 7 │ 8 │ 9 │  ← 1: Low
i  ├───┼───┼───┼───┼───┤
d  │10 │11 │12 │13 │14 │  ← 2: Medium
   ├───┼───┼───┼───┼───┤
▼  │15 │16 │17 │18 │19 │  ← 3: High
   ├───┼───┼───┼───┼───┤
   │20 │21 │22 │23 │24 │  ← 4: Very High
   └───┴───┴───┴───┴───┘
```

### Reward Function
```
R(s, a, s') = w₁ · ΔSOFA + w₂ · ΔVitals + w₃ · Survival_Bonus + w₄ · Action_Penalty
```
- **ΔSOFA**: Reduction in organ failure severity (positive = improving)
- **ΔVitals**: Movement toward clinically normal vital sign ranges
- **Survival Bonus**: +15 terminal reward for patient discharge
- **Death Penalty**: −15 terminal penalty for patient mortality
- **Action Penalty**: Small penalty for extreme doses to encourage conservative treatment

### Double DQN Update Rule
```
Q(s, a) ← Q(s, a) + α [r + γ · Q_target(s', argmax_a' Q_online(s', a')) − Q(s, a)]
```
The online network selects the best action; the target network evaluates it — decoupling action selection from evaluation to reduce maximization bias.

---

## 📂 Project Structure

```
sepsis_rl/
├── config.yaml                # Hyperparameters and paths
├── requirements.txt           # Python dependencies
├── main_train.py              # Main training pipeline
├── README.md                  # Module-level documentation
│
├── src/                       # Core RL modules
│   ├── __init__.py
│   ├── data_modules.py        # SyntheticDataGenerator, MIMICDataLoader
│   ├── feature_engineering.py # StateSpaceBuilder, ActionSpaceWrapper
│   ├── environment.py         # SepsisEnvironment, RewardCalculator
│   ├── models.py              # QNetwork, DuelingQNetwork
│   ├── agents.py              # DoubleDQNAgent, ReplayMemory
│   ├── evaluation.py          # PolicyEvaluator, SafetyConstraint
│   └── utils.py               # Visualizer (training curves, Q-heatmaps)
│
└── web/                       # Streamlit clinical dashboard
    ├── app.py                 # Entry point
    ├── interface.py           # SepsisWebApp UI class
    └── inference.py           # ModelInference engine
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Anubhav2506/Sepsis-treatment-optimization-.git
cd Sepsis-treatment-optimization-/sepsis_rl
pip install -r requirements.txt
```

### 2. Train the Agent

```bash
python main_train.py
```

This will:
1. Load `config.yaml` hyperparameters
2. Generate synthetic patient trajectories (or load existing data)
3. Initialize the Gymnasium-compatible `SepsisEnvironment`
4. Train the Double DQN agent for 5,000 episodes
5. Run off-policy evaluation with safety constraint verification
6. Save the trained model to `models/sepsis_double_dqn.pth`

### 3. Launch the Web Dashboard

```bash
cd web
streamlit run app.py
```

The Streamlit app provides:
- **Patient Vitals Input** — Enter heart rate, BP, SpO₂, SOFA, age, weight
- **Real-Time Recommendation** — Instant IV-fluid + vasopressor dosing suggestion
- **Q-Value Visualization** — See the agent's confidence across all 25 actions
- **Treatment History** — Track the trajectory of AI recommendations over time

---

## ⚙️ Configuration

All hyperparameters are centralized in [`config.yaml`](sepsis_rl/config.yaml):

```yaml
# RL Hyperparameters
GAMMA: 0.99               # Discount factor
LR: 1e-4                  # Learning rate (Adam)
BATCH_SIZE: 64             # Mini-batch size for replay
REPLAY_SIZE: 10000         # Experience replay buffer capacity
TARGET_UPDATE_FREQ: 1000   # Steps between target network syncs

# Environment Parameters
STATE_DIM: 6              # HR, BP, O2, SOFA, Age, Weight
ACTION_DIM: 25            # 5 fluids × 5 vasopressors
EPISODES: 5000            # Training episodes
```

---

## 🧩 The 15-Class Architecture

| # | Class | Module | Purpose |
|---|-------|--------|---------|
| 1 | `SyntheticDataGenerator` | `data_modules.py` | Generates realistic patient trajectories with correlated vitals |
| 2 | `MIMICDataLoader` | `data_modules.py` | Loads and preprocesses MIMIC-III ICU data |
| 3 | `StateSpaceBuilder` | `feature_engineering.py` | Normalizes and structures 6-dim state vectors |
| 4 | `ActionSpaceWrapper` | `feature_engineering.py` | Maps 25 discrete actions to clinical dose combinations |
| 5 | `RewardCalculator` | `environment.py` | Computes composite rewards from vital sign changes and outcomes |
| 6 | `SepsisEnvironment` | `environment.py` | Gymnasium-compatible MDP with patient dynamics |
| 7 | `QNetwork` | `models.py` | Standard feedforward Q-network (FC layers + ReLU) |
| 8 | `DuelingQNetwork` | `models.py` | Dueling architecture with separate value and advantage streams |
| 9 | `ReplayMemory` | `agents.py` | Circular experience replay buffer with uniform sampling |
| 10 | `DoubleDQNAgent` | `agents.py` | Offline Double DQN with ε-greedy exploration and soft target updates |
| 11 | `PolicyEvaluator` | `evaluation.py` | Off-policy evaluation using WIS and counterfactual estimation |
| 12 | `SafetyConstraint` | `evaluation.py` | Hard clinical guardrails (dose limits, vital sign boundaries) |
| 13 | `Visualizer` | `utils.py` | Training curves, Q-value heatmaps, and policy visualization |
| 14 | `ModelInference` | `web/inference.py` | Loads trained model and generates real-time treatment predictions |
| 15 | `SepsisWebApp` | `web/interface.py` | Streamlit UI for clinical decision support interface |

---

## 📊 Training Pipeline

```
          ┌─────────────────────────────────────────────┐
          │            TRAINING LOOP (5000 ep)           │
          ├─────────────────────────────────────────────┤
          │                                             │
Step 1    │  env.reset() → initial patient state        │
          │          ↓                                  │
Step 2    │  agent.select_action(state, ε-greedy)       │
          │          ↓                                  │
Step 3    │  env.step(action) → next_state, reward      │
          │          ↓                                  │
Step 4    │  replay.push(s, a, r, s', done)             │
          │          ↓                                  │
Step 5    │  agent.train(batch from replay)             │
          │    └─ Q_online selects action               │
          │    └─ Q_target evaluates value              │
          │    └─ MSE loss → Adam optimizer             │
          │          ↓                                  │
Step 6    │  Every 1000 steps: sync target network      │
          │          ↓                                  │
Step 7    │  PolicyEvaluator.evaluate(agent, env)       │
          │    └─ Counterfactual off-policy metrics     │
          │    └─ SafetyConstraint.check(action, state) │
          │                                             │
          └─────────────────────────────────────────────┘
```

---

## 🛡️ Safety & Clinical Guardrails

The `SafetyConstraint` module enforces hard clinical rules that **override** the RL agent's recommendations when patient safety is at risk:

- 🚫 **Maximum Fluid Threshold** — Prevents fluid overload in patients with low cardiac output
- 🚫 **Vasopressor Ceiling** — Caps vasopressor dose when MAP is already within normal range
- 🚫 **Hypotension Guard** — Blocks fluid reduction when MAP < 65 mmHg
- ✅ **Action Masking** — Invalid actions are masked in the Q-network output before argmax

---

## 📈 Evaluation Methodology

| Metric | Method | Description |
|--------|--------|-------------|
| Expected Return | Weighted IS | Off-policy return estimation using importance sampling |
| Policy Agreement | Action Match % | How often the RL policy agrees with clinician actions |
| Safety Rate | Constraint Audit | Fraction of recommendations passing all safety checks |
| Mortality Proxy | SOFA Trajectory | Average SOFA score reduction under the learned policy |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **RL Framework** | PyTorch 2.0+ (custom Double DQN) |
| **Environment** | Gymnasium (custom `SepsisEnvironment`) |
| **Data Processing** | Pandas, NumPy, scikit-learn |
| **Visualization** | Matplotlib (training curves, Q-heatmaps) |
| **Web Interface** | Streamlit |
| **Configuration** | PyYAML |

---

## 📚 References

- [Komorowski et al., 2018 — *The Artificial Intelligence Clinician*](https://www.nature.com/articles/s41591-018-0213-5) — Foundational work on RL for sepsis treatment
- [Van Hasselt et al., 2016 — *Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461) — The Double DQN algorithm
- [Wang et al., 2016 — *Dueling Network Architectures*](https://arxiv.org/abs/1511.06581) — Dueling Q-network architecture
- [Raghu et al., 2017 — *Continuous State-Space Models for Optimal Sepsis Treatment*](https://arxiv.org/abs/1705.08422) — Continuous-action RL for sepsis
- [MIMIC-III Clinical Database](https://physionet.org/content/mimiciii/1.4/) — Critical care patient data

---

## ⚠️ Disclaimer

> **This project is for academic and research purposes only.** It is not a certified medical device and must not be used for real clinical decision-making. All treatment decisions should be made by qualified healthcare professionals. The synthetic data used for training does not represent real patient outcomes.

---

<p align="center">
  <sub>Built with 🩺 by <a href="https://github.com/Anubhav2506">Anubhav</a> — Reinforcement Learning for Healthcare</sub>
</p>
