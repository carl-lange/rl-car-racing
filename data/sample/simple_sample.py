#!/usr/bin/env python3
"""
Generate simple sample data for car racing RL demonstration.
This version uses only standard library to avoid dependency issues.
"""

import os
import pickle
import random


def generate_simple_sample_data():
    """Generate minimal sample data using only standard library."""
    
    # Sample episode data structure
    episodes = []
    
    for i in range(3):  # 3 sample episodes
        episode = {
            'episode_id': i,
            'episode_reward': round(random.uniform(-100, 500), 2),
            'episode_length': random.randint(50, 200),
            'algorithm': 'sample',
            'observations_shape': [96, 96, 1],  # Grayscale images
            'actions_shape': [5],  # Discrete actions
            'description': 'Synthetic car racing episode data'
        }
        episodes.append(episode)
    
    # Save sample data
    with open('sample_episodes.pkl', 'wb') as f:
        pickle.dump(episodes, f)
    
    # Create summary
    with open('summary.txt', 'w') as f:
        f.write("Car Racing Sample Data Summary\\n")
        f.write("=" * 40 + "\\n")
        f.write(f"Number of episodes: {len(episodes)}\\n")
        f.write(f"Observation shape: {episodes[0]['observations_shape']}\\n")
        f.write(f"Action space: {episodes[0]['actions_shape'][0]} discrete actions\\n")
        f.write("\\nEpisode rewards:\\n")
        for ep in episodes:
            f.write(f"  Episode {ep['episode_id']}: {ep['episode_reward']}\\n")
        f.write(f"\\nMean reward: {sum(ep['episode_reward'] for ep in episodes) / len(episodes):.2f}\\n")
        f.write("\\nNote: This is synthetic data for demonstration purposes.\\n")
        f.write("Install full dependencies to generate realistic episode data.\\n")
    
    print(f"Generated {len(episodes)} sample episodes")
    print("Files created: sample_episodes.pkl, summary.txt")


if __name__ == "__main__":
    generate_simple_sample_data()