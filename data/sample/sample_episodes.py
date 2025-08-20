#!/usr/bin/env python3
"""
Generate synthetic sample data for car racing RL demonstration.

This script creates sample episodes without requiring the actual
CarRacing-v3 environment, useful for testing and demonstration.
"""

import os
import pickle
import numpy as np
from typing import List, Dict, Any


def generate_synthetic_observation(grayscale: bool = True) -> np.ndarray:
    """Generate a synthetic car racing observation."""
    if grayscale:
        # Generate 96x96 grayscale image
        obs = np.random.randint(0, 256, (96, 96, 1), dtype=np.uint8)
    else:
        # Generate 96x96 RGB image
        obs = np.random.randint(0, 256, (96, 96, 3), dtype=np.uint8)
    
    return obs.astype(np.float32) / 255.0


def generate_synthetic_episode(episode_id: int, continuous_actions: bool = False) -> Dict[str, Any]:
    """Generate a synthetic car racing episode."""
    np.random.seed(42 + episode_id)  # Reproducible episodes
    
    # Random episode length between 50 and 200 steps
    episode_length = np.random.randint(50, 201)
    
    episode_data = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'dones': [],
        'episode_reward': 0.0,
        'episode_length': episode_length
    }
    
    # Generate sequence of observations and actions
    for step in range(episode_length):
        # Generate observation
        obs = generate_synthetic_observation(grayscale=True)
        episode_data['observations'].append(obs)
        
        # Generate action
        if continuous_actions:
            # Continuous action: [steering, gas, brake]
            steering = np.random.uniform(-1.0, 1.0)
            gas = np.random.uniform(0.0, 1.0)
            brake = np.random.uniform(0.0, 0.5)  # Less braking for better episodes
            action = np.array([steering, gas, brake], dtype=np.float32)
        else:
            # Discrete action: 0=nothing, 1=left, 2=right, 3=gas, 4=brake
            action = np.random.randint(0, 5)
        
        episode_data['actions'].append(action)
        
        # Generate reward (simulate racing performance)
        base_reward = -0.1  # Small negative reward per step
        if continuous_actions:
            # Reward for forward progress, penalty for extreme actions
            progress_reward = 0.5 * action[1] - 0.2 * abs(action[0]) - 0.3 * action[2]
        else:
            # Discrete action rewards
            if action == 3:  # Gas
                progress_reward = 0.3
            elif action in [1, 2]:  # Steering
                progress_reward = 0.1
            else:
                progress_reward = -0.1
        
        # Add some noise and make rewards more realistic
        reward = base_reward + progress_reward + np.random.normal(0, 0.1)
        reward = np.clip(reward, -2.0, 2.0)  # Clamp rewards
        
        episode_data['rewards'].append(reward)
        episode_data['episode_reward'] += reward
        
        # Episode termination
        done = step == episode_length - 1
        episode_data['dones'].append(done)
    
    # Add final observation
    final_obs = generate_synthetic_observation(grayscale=True)
    episode_data['observations'].append(final_obs)
    
    return episode_data


def generate_sample_data(num_episodes: int = 5) -> None:
    """Generate and save sample car racing episodes."""
    print(f"Generating {num_episodes} synthetic car racing episodes...")
    
    # Generate episodes for different algorithms
    algorithms = [
        ('a2c', False),    # A2C uses discrete actions
        ('ppo', True),     # PPO uses continuous actions
        ('dqn', False)     # DQN uses discrete actions
    ]
    
    for algorithm, continuous in algorithms:
        episodes = []
        for i in range(num_episodes):
            episode = generate_synthetic_episode(i, continuous)
            episodes.append(episode)
        
        # Save episodes
        filename = f"{algorithm}_sample_episodes.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(episodes, f)
        
        print(f"Saved {len(episodes)} episodes for {algorithm.upper()} to {filename}")
        
        # Calculate statistics
        rewards = [ep['episode_reward'] for ep in episodes]
        lengths = [ep['episode_length'] for ep in episodes]
        
        stats = {
            'algorithm': algorithm,
            'num_episodes': len(episodes),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'mean_length': np.mean(lengths),
            'total_timesteps': sum(lengths),
            'continuous_actions': continuous
        }
        
        # Save statistics
        stats_filename = f"{algorithm}_stats.txt"
        with open(stats_filename, 'w') as f:
            f.write(f"Sample Data Statistics - {algorithm.upper()}\\n")
            f.write("=" * 50 + "\\n")
            for key, value in stats.items():
                if isinstance(value, float):
                    f.write(f"{key}: {value:.3f}\\n")
                else:
                    f.write(f"{key}: {value}\\n")
        
        print(f"Statistics saved to {stats_filename}")
    
    # Generate environment info
    env_info = {
        'observation_space': {
            'shape': (96, 96, 1),  # Grayscale images
            'dtype': 'float32',
            'range': [0.0, 1.0]
        },
        'action_spaces': {
            'discrete': {
                'n': 5,
                'actions': {
                    0: 'do nothing',
                    1: 'steer left',
                    2: 'steer right',
                    3: 'gas',
                    4: 'brake'
                }
            },
            'continuous': {
                'shape': (3,),
                'low': [-1.0, 0.0, 0.0],
                'high': [1.0, 1.0, 1.0],
                'description': '[steering, gas, brake]'
            }
        },
        'reward_range': [-2.0, 2.0],
        'description': 'Synthetic CarRacing-v3 sample data'
    }
    
    with open('env_info.pkl', 'wb') as f:
        pickle.dump(env_info, f)
    
    # Create summary
    with open('summary.txt', 'w') as f:
        f.write("Car Racing Sample Data Summary\\n")
        f.write("=" * 40 + "\\n")
        f.write(f"Total algorithms: {len(algorithms)}\\n")
        f.write(f"Episodes per algorithm: {num_episodes}\\n")
        f.write(f"Total episodes: {len(algorithms) * num_episodes}\\n")
        f.write(f"Observation shape: {env_info['observation_space']['shape']}\\n")
        f.write(f"Action spaces: discrete ({env_info['action_spaces']['discrete']['n']} actions), continuous (3D)\\n")
        f.write("\\nFiles generated:\\n")
        for alg, _ in algorithms:
            f.write(f"  - {alg}_sample_episodes.pkl\\n")
            f.write(f"  - {alg}_stats.txt\\n")
        f.write("  - env_info.pkl\\n")
        f.write("  - summary.txt\\n")
    
    print(f"\\nSample data generation complete!")
    print(f"Generated {len(algorithms) * num_episodes} total episodes")
    print("Files created: episode data, statistics, environment info, and summary")


if __name__ == "__main__":
    # Create sample data
    generate_sample_data(num_episodes=3)  # Small number for quick demo