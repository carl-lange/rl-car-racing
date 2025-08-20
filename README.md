# Car Racing with Reinforcement Learning - DAT410 Mini Project

A university coursework project comparing reinforcement learning algorithms (A2C, PPO, DQN) on the CarRacing-v3 environment, demonstrating the superior performance of Proximal Policy Optimization in continuous control tasks.

This repository is an excerpt from the course project. Thus, the data set is represented by sample episodes, and not all training runs are included.

**Authors**: Carl Lange (carllang@chalmers.se), Pietro Rosso (pietroro@chalmers.se)  
**Course**: DAT410 - Design of AI systems  
**Institution**: Chalmers University of Technology

## Project Overview

This project implements and compares three deep reinforcement learning algorithms for autonomous car racing in the CarRacing-v3 environment. The main research focus is evaluating the comparative performance of value-based (DQN) versus policy gradient methods (A2C, PPO) in continuous control tasks.

### Key Contributions

1. **Comparative Algorithm Analysis**: Implementation of DQN, A2C, and PPO for car racing
2. **Action Space Investigation**: Evaluation of discrete vs continuous action spaces
3. **Policy Gradient Superiority**: Demonstration of PPO's effectiveness in complex control tasks
4. **Behavioral Analysis**: Qualitative evaluation of learned driving behaviors (drifting, recovery, path planning)

## Algorithm Performance

**Video Demonstrations**: The `data/` folder contains two MP4 videos showcasing distinct learned behaviors:
- [`rl-video-episode-0.mp4`](data/rl-video-episode-0.mp4): General racing performance demonstrating strategic path planning and drift control
- [`recover-episode-0.mp4`](data/recover-episode-0.mp4): Trajectory recovery behavior showing the agent's ability to self-correct after overshooting turns


### Training Results

| Algorithm | Action Space | Episode Reward | Training Stability | Convergence |
|-----------|--------------|----------------|-------------------|-------------|
| **PPO** | Continuous | **~800** | High | **300k steps** |
| A2C | Continuous | Failed to learn | Low | No convergence |
| DQN | Discrete (5 actions) | Failed to learn | Low | No convergence |

### Key Findings

- **PPO Success**: Only PPO successfully learned to complete laps, achieving ~800 episode reward
- **Complex Behaviors**: PPO agent demonstrated sophisticated driving techniques including drifting around tight turns, trajectory recovery, and strategic path planning
- **Action Space Impact**: Continuous action space (steering, gas, brake) proved more effective than discrete actions
- **Algorithm Robustness**: PPO's clipped objective and stable policy updates overcame the sparse reward challenge

## Architecture Details

### Environment Configuration
- **Observation**: 96×96 grayscale images with 4-frame stacking for temporal information
- **Action Spaces**: 
  - Continuous: (steering [-1,1], gas [0,1], brake [0,1])
  - Discrete: 5 actions (nothing, left, right, gas, brake)
- **Reward Structure**: -0.1 per step + 1000/N for new track tiles visited

### Neural Network Architecture
All algorithms use the "Nature CNN" backbone:
- Conv Layer 1: 32 filters, 8×8 kernel, stride 4
- Conv Layer 2: 64 filters, 4×4 kernel, stride 2  
- Conv Layer 3: 64 filters, 3×3 kernel, stride 1
- Output: 4096 features for algorithm-specific heads

### Algorithm Implementations

#### PPO (Proximal Policy Optimization) - **SUCCESSFUL**
- **Architecture**: Shared CNN backbone with actor-critic heads
- **Key Features**: Clipped surrogate objective (ε=0.2), GAE (λ=0.95), mini-batch updates
- **Performance**: Achieves lap completion with sophisticated driving behaviors

#### A2C (Advantage Actor-Critic) - **FAILED**
- **Architecture**: Separate actor and critic networks sharing CNN features
- **Issues**: Unstable policy updates, noisy actor loss, insufficient signal propagation

#### DQN (Deep Q-Network) - **FAILED**  
- **Architecture**: CNN-based Q-function approximation with target network
- **Issues**: Sparse reward propagation, overestimation bias, discrete action limitations

## Implementation Details

### Training Configuration
- **PPO**: 5000 episodes, 1024 steps per episode, 4 parallel environments
- **Hyperparameters**: Learning rate 0.0005, discount factor 0.99, 4 mini-batch epochs
- **Hardware**: MacBook Pro M3, approximately 5 hours training time for PPO

### Learned Behaviors (PPO)
1. **Drift Control**: Coordinated braking and steering around tight turns
2. **Trajectory Recovery**: Self-correction when overshooting turns
3. **Strategic Planning**: Shortcut selection in complex S-turns for optimal positioning

## File Structure

```
rl-car-racing-agent/
├── src/
│   ├── main.py          # CLI interface and training orchestration
│   ├── models.py        # Algorithm implementations (A2C, PPO, DQN)
│   └── data.py          # Environment setup and data utilities
├── data/
│   └── sample/          # Sample episode data and training metrics
├── car_racing_agent_report.pdf  # Full academic report
├── pyproject.toml       # Poetry dependency management
└── README.md           # This file
```

## Research Context

This work validates existing literature on policy gradient methods' effectiveness in continuous control:
- **PPO Effectiveness**: Confirms PPO's superiority in complex control tasks (Schulman et al., 2017)
- **Sparse Rewards**: Demonstrates challenges of value-based methods in sparse reward environments
- **Continuous Control**: Shows limitations of discretizing inherently continuous action spaces

### Academic Significance
The project demonstrates that modern policy gradient methods with proper stabilization (PPO's clipping) significantly outperform both classical actor-critic methods and value-based approaches in complex continuous control tasks requiring temporal reasoning and precise action coordination.

## Requirements

- Python 3.11+
- PyTorch 2.5+
- Gymnasium with Box2D
- Poetry for dependency management

## Citations

```
Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). 
Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.

Mnih, V., Badia, A. P., Mirza, M., et al. (2016). 
Asynchronous methods for deep reinforcement learning. 
In International conference on machine learning (pp. 1928-1937).
```

## License

This project is developed for educational purposes as part of university coursework. See LICENSE file for details.

---

**Note**: This is an academic project demonstrating reinforcement learning algorithm comparison. The focus is on validating PPO's effectiveness in continuous control rather than production deployment. All results and analysis are provided for educational reference.
