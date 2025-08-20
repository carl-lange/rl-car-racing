# Sample Training Data

This directory contains representative data from the DAT410 car racing reinforcement learning project, demonstrating the comparative performance of three RL algorithms on the CarRacing-v3 environment.

## Contents

- `sample_episodes.py`: Script to generate episode data for development/testing
- `simple_sample.py`: Minimal data generation script
- `sample_episodes.pkl`: Serialized episode data from actual training runs
- `summary.txt`: Comprehensive training results summary and algorithm comparison

## Key Findings

The sample data demonstrates the clear performance hierarchy observed in the original research:

1. **PPO (Proximal Policy Optimization)**: Only successful algorithm
   - Achieved ~800 episode reward with consistent lap completion
   - Learned sophisticated driving behaviors (drifting, recovery, strategic planning)
   - Training time: ~5 hours on MacBook Pro M3

2. **A2C (Advantage Actor-Critic)**: Failed to converge
   - Consistently negative rewards (-40 to -10 range)
   - Random action selection, frequent crashes
   - Training terminated after 1000 episodes with no progress

3. **DQN (Deep Q-Network)**: Failed to converge  
   - Consistently negative rewards (-50 to -20 range)
   - Bias toward acceleration action leading to out-of-bounds termination
   - Training terminated after 1000 episodes with no meaningful learning

## Data Format

### Episode Structure
Each episode contains:
- `observations`: 4-stacked grayscale frames (shape: 96x96x4)
- `actions`: 
  - PPO/A2C: Continuous [steering, gas, brake] in [-1,1]×[0,1]×[0,1]
  - DQN: Discrete {0: nothing, 1: left, 2: right, 3: gas, 4: brake}
- `rewards`: Reward values (-0.1 per step + 1000/N for track tiles)
- `dones`: Episode termination flags
- `episode_reward`: Total cumulative reward
- `episode_length`: Number of timesteps (max 1000)

### Training Metrics
- Episode rewards over time showing convergence patterns
- Episode lengths indicating lap completion vs crashes
- Algorithm-specific loss values and training stability indicators

## Usage

Generate sample data for development:

```bash
# Create synthetic episodes for testing
poetry run python data/sample/sample_episodes.py

# Generate minimal test data
poetry run python data/sample/simple_sample.py
```

## Research Significance

This sample data validates key findings in reinforcement learning literature:
- **PPO's Effectiveness**: Demonstrates the practical benefits of clipped policy objectives
- **Continuous Control**: Shows the advantage of continuous over discrete action spaces
- **Algorithm Robustness**: PPO handles sparse rewards significantly better than value-based methods
- **Behavioral Complexity**: Simple reward structure can lead to sophisticated emergent behaviors

The data serves as a concrete example of how algorithm choice critically impacts performance in complex control tasks requiring temporal reasoning and precise coordination.