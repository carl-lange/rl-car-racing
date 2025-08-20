"""
Environment Setup and Data Utilities for Car Racing RL

This module provides environment wrappers, data preprocessing utilities,
and sample data generation for the CarRacing-v3 environment.
"""

import gymnasium as gym
import numpy as np
import cv2
import pickle
import os
from typing import Tuple, List, Dict, Any, Optional
from gymnasium.wrappers import GrayscaleObservation, NormalizeObservation, FrameStackObservation


def create_car_racing_env(grayscale: bool = True, frame_stack: int = 4, 
                         continuous: bool = True, normalize: bool = True) -> gym.Env:
    """
    Create and configure CarRacing-v3 environment with common wrappers.
    
    Args:
        grayscale: Whether to convert observations to grayscale
        frame_stack: Number of frames to stack (0 for no stacking)
        continuous: Whether to use continuous action space
        normalize: Whether to normalize observations
        
    Returns:
        Configured Gymnasium environment
    """
    env = gym.make(
        "CarRacing-v3",
        render_mode="rgb_array",
        lap_complete_percent=0.95,
        domain_randomize=False,
        continuous=continuous
    )
    
    # Apply wrappers in order
    if grayscale:
        env = GrayscaleObservation(env)
    
    if frame_stack > 1:
        env = FrameStackObservation(env, frame_stack)
    
    if normalize:
        env = NormalizeObservation(env)
    
    return env


def set_global_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CarRacingDataCollector:
    """Collect and manage training data from car racing environment."""
    
    def __init__(self, env: gym.Env, max_episodes: int = 100):
        self.env = env
        self.max_episodes = max_episodes
        self.data = []
        
    def collect_random_episodes(self, num_episodes: int = 10) -> List[Dict[str, Any]]:
        """
        Collect episodes using random actions for demonstration purposes.
        
        Args:
            num_episodes: Number of episodes to collect
            
        Returns:
            List of episode data dictionaries
        """
        episodes = []
        
        for episode in range(min(num_episodes, self.max_episodes)):
            obs, _ = self.env.reset()
            episode_data = {
                'observations': [obs.copy()],
                'actions': [],
                'rewards': [],
                'dones': [],
                'episode_reward': 0,
                'episode_length': 0
            }
            
            done = False
            while not done:
                action = self.env.action_space.sample()
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_data['observations'].append(next_obs.copy())
                episode_data['actions'].append(action)
                episode_data['rewards'].append(reward)
                episode_data['dones'].append(done)
                episode_data['episode_reward'] += reward
                episode_data['episode_length'] += 1
                
                obs = next_obs
                
                # Limit episode length for demo purposes
                if episode_data['episode_length'] >= 200:
                    break
            
            episodes.append(episode_data)
            print(f"Episode {episode + 1}: Reward = {episode_data['episode_reward']:.2f}, "
                  f"Length = {episode_data['episode_length']}")
        
        return episodes
    
    def save_episodes(self, episodes: List[Dict], filename: str) -> None:
        """Save collected episodes to file."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'wb') as f:
            pickle.dump(episodes, f)
        print(f"Saved {len(episodes)} episodes to {filename}")
    
    def load_episodes(self, filename: str) -> List[Dict[str, Any]]:
        """Load episodes from file."""
        with open(filename, 'rb') as f:
            episodes = pickle.load(f)
        print(f"Loaded {len(episodes)} episodes from {filename}")
        return episodes


def generate_sample_data(save_dir: str = "data/sample", num_episodes: int = 5) -> None:
    """
    Generate sample training data for demonstration purposes.
    
    Args:
        save_dir: Directory to save sample data
        num_episodes: Number of sample episodes to generate
    """
    print("Generating sample car racing data...")
    
    # Create environment
    env = create_car_racing_env(grayscale=True, frame_stack=1, continuous=False)
    set_global_seeds(42)
    
    # Collect sample data
    collector = CarRacingDataCollector(env, max_episodes=num_episodes)
    episodes = collector.collect_random_episodes(num_episodes)
    
    # Save data
    os.makedirs(save_dir, exist_ok=True)
    collector.save_episodes(episodes, os.path.join(save_dir, "sample_episodes.pkl"))
    
    # Save environment info
    env_info = {
        'observation_space': {
            'shape': env.observation_space.shape,
            'dtype': str(env.observation_space.dtype)
        },
        'action_space': {
            'n': env.action_space.n if hasattr(env.action_space, 'n') else None,
            'shape': getattr(env.action_space, 'shape', None),
            'dtype': str(getattr(env.action_space, 'dtype', 'int'))
        },
        'num_episodes': len(episodes),
        'total_timesteps': sum(ep['episode_length'] for ep in episodes)
    }
    
    with open(os.path.join(save_dir, "env_info.pkl"), 'wb') as f:
        pickle.dump(env_info, f)
    
    # Generate summary statistics
    rewards = [ep['episode_reward'] for ep in episodes]
    lengths = [ep['episode_length'] for ep in episodes]
    
    summary = {
        'num_episodes': len(episodes),
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'min_reward': np.min(rewards),
        'max_reward': np.max(rewards),
        'mean_length': np.mean(lengths),
        'std_length': np.std(lengths),
        'total_timesteps': sum(lengths)
    }
    
    with open(os.path.join(save_dir, "summary.txt"), 'w') as f:
        f.write("Car Racing Sample Data Summary\n")
        f.write("=" * 40 + "\n")
        for key, value in summary.items():
            f.write(f"{key}: {value:.2f}\n")
    
    env.close()
    print(f"Sample data generated and saved to {save_dir}")
    print(f"Summary: {summary['num_episodes']} episodes, "
          f"mean reward: {summary['mean_reward']:.2f}")


class EpisodeBuffer:
    """Buffer for storing episode transitions during training."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.buffer = []
        
    def add_episode(self, episode_data: Dict[str, Any]) -> None:
        """Add complete episode to buffer."""
        self.buffer.append(episode_data)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def sample_transitions(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample random transitions from buffer."""
        if not self.buffer:
            return {}
        
        # Collect all transitions
        states, actions, rewards, next_states, dones = [], [], [], [], []
        
        for episode in self.buffer:
            for i in range(len(episode['actions'])):
                states.append(episode['observations'][i])
                actions.append(episode['actions'][i])
                rewards.append(episode['rewards'][i])
                next_states.append(episode['observations'][i + 1])
                dones.append(episode['dones'][i])
        
        # Sample batch
        if len(states) < batch_size:
            batch_size = len(states)
        
        indices = np.random.choice(len(states), batch_size, replace=False)
        
        return {
            'states': np.array([states[i] for i in indices]),
            'actions': np.array([actions[i] for i in indices]),
            'rewards': np.array([rewards[i] for i in indices]),
            'next_states': np.array([next_states[i] for i in indices]),
            'dones': np.array([dones[i] for i in indices])
        }
    
    def get_stats(self) -> Dict[str, float]:
        """Get buffer statistics."""
        if not self.buffer:
            return {}
        
        rewards = [ep['episode_reward'] for ep in self.buffer]
        lengths = [ep['episode_length'] for ep in self.buffer]
        
        return {
            'num_episodes': len(self.buffer),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_length': np.mean(lengths),
            'total_transitions': sum(lengths)
        }


def preprocess_observation(obs: np.ndarray, target_size: Tuple[int, int] = (96, 96)) -> np.ndarray:
    """
    Preprocess observation for neural network input.
    
    Args:
        obs: Raw observation from environment
        target_size: Target image size (height, width)
        
    Returns:
        Preprocessed observation
    """
    # Handle different observation formats
    if len(obs.shape) == 4:  # Batch dimension
        obs = obs[0]
    
    # Convert to grayscale if RGB
    if len(obs.shape) == 3 and obs.shape[-1] == 3:
        obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        obs = np.expand_dims(obs, axis=-1)
    
    # Resize if necessary
    if obs.shape[:2] != target_size:
        if len(obs.shape) == 3:
            obs = cv2.resize(obs, target_size[::-1])
            obs = np.expand_dims(obs, axis=-1)
        else:
            obs = cv2.resize(obs, target_size[::-1])
    
    # Normalize to [0, 1]
    obs = obs.astype(np.float32) / 255.0
    
    return obs


def create_action_mapping(continuous: bool = False) -> Dict[str, Any]:
    """
    Create action mapping for the environment.
    
    Args:
        continuous: Whether using continuous action space
        
    Returns:
        Dictionary with action information
    """
    if continuous:
        return {
            'type': 'continuous',
            'shape': (3,),  # [steering, gas, brake]
            'low': np.array([-1.0, 0.0, 0.0]),
            'high': np.array([1.0, 1.0, 1.0]),
            'description': 'Continuous control: [steering, gas, brake]'
        }
    else:
        return {
            'type': 'discrete',
            'n': 5,  # Number of discrete actions
            'actions': {
                0: 'do nothing',
                1: 'steer left',
                2: 'steer right',
                3: 'gas',
                4: 'brake'
            },
            'description': 'Discrete actions for simplified control'
        }


if __name__ == "__main__":
    # Generate sample data when run directly
    print("Generating sample data for RL car racing agent...")
    generate_sample_data()