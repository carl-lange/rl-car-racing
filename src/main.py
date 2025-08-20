#!/usr/bin/env python3
"""
Reinforcement Learning Car Racing Agent

A command-line interface for training and evaluating A2C, PPO, and DQN agents
on the CarRacing-v3 environment. Uses original algorithm implementations from
the DAT410 MARL-Tanks project.

Usage:
    python main.py --algorithm ppo --mode train --total-updates 1000
    python main.py --algorithm a2c --mode train --timesteps 10000 
    python main.py --algorithm dqn --mode train --steps 100000
"""

import argparse
import os
import shutil
import yaml
import torch
from torch.utils.tensorboard import SummaryWriter

from models import PPOAgent, Actor, Critic, DQLAlgorithm, set_all_seeds, train_a2c
from data import create_car_racing_env


class PPOAlgorithm:
    """PPO Algorithm wrapper using original implementation."""
    
    def __init__(self, hyperparameters: dict, writer=None):
        self.hp = hyperparameters
        self.n_envs = hyperparameters['num_envs']
        self.writer = writer

        import gymnasium as gym
        make_env = lambda: gym.make(
            "CarRacing-v3",
            render_mode="rgb_array",
            lap_complete_percent=0.95,
            domain_randomize=False,
            continuous=True
        )
        make_gray = lambda: gym.wrappers.GrayscaleObservation(make_env())
        make_stack = lambda: gym.wrappers.FrameStackObservation(make_gray(), stack_size=hyperparameters['num_stack'])
        make_norm = lambda: gym.wrappers.NormalizeObservation(make_stack())

        self.env = gym.vector.AsyncVectorEnv([make_norm for _ in range(self.n_envs)])

        obs, _ = self.env.reset()
        image_shape = obs.shape[1:]
        action_dim = self.env.single_action_space.shape[0]

        self.agent = PPOAgent(
            image_shape=image_shape,
            action_dim=action_dim,
            actor_lr=hyperparameters['actor_lr'],
            critic_lr=hyperparameters['critic_lr'],
            cnn_lr=hyperparameters['cnn_lr'],
            temperature=hyperparameters['temperature'],
            gamma=hyperparameters['gamma'],
            gae_lambda=hyperparameters['gae_lambda'],
            clip_epsilon=hyperparameters['clip_epsilon'],
            ppo_epochs=hyperparameters['ppo_epochs'],
            mini_batch_size=hyperparameters['mini_batch_size'],
            writer=writer
        )

        self.total_updates = hyperparameters['total_updates']
        self.n_steps = hyperparameters['num_steps']
        self.current_update = 0
        self.total_timesteps = 0

    def train(self):
        """Run PPO training using original implementation."""
        from models import preprocess_state
        from collections import deque
        import numpy as np
        import time
        
        start_time = time.time()
        ep_rewards_buffer = deque(maxlen=100)
        ep_lengths_buffer = deque(maxlen=100)
        
        obs, _ = self.env.reset()
        episode_rewards = np.zeros(self.n_envs)
        episode_lengths = np.zeros(self.n_envs)

        for update in range(self.total_updates):
            states = []
            actions = []
            log_probs = []
            rewards = []
            dones = []
            values = []

            # rollout and collect experiences for n steps
            for step in range(self.n_steps):
                state_tensor = preprocess_state(obs)
                with torch.no_grad():
                    action, log_prob, value = self.agent.act(state_tensor)

                action_np = action.cpu().numpy()
                log_prob_np = log_prob.cpu().numpy()
                value_np = value.cpu().numpy()

                # execute the action
                next_obs, reward, terminated, truncated, infos = self.env.step(action_np)
                done = np.logical_or(terminated, truncated).astype(np.float32)

                states.append(obs)
                actions.append(action_np)
                log_probs.append(log_prob_np)
                rewards.append(reward)
                dones.append(done)
                values.append(value_np)

                episode_rewards += reward
                episode_lengths += 1

                # we need to mark steps as done because the reward is terminal
                for i, d in enumerate(done):
                    if d:
                        ep_rewards_buffer.append(episode_rewards[i])
                        ep_lengths_buffer.append(episode_lengths[i])
                        episode_rewards[i] = 0
                        episode_lengths[i] = 0

                obs = next_obs

            # each rollout takes num_steps in each environment
            self.total_timesteps += self.n_steps * self.n_envs

            # Get value for last observation (for GAE)
            state_tensor = preprocess_state(obs)
            with torch.no_grad():
                _, _, last_value = self.agent.act(state_tensor)

            states = np.array(states)
            actions = np.array(actions)
            log_probs = np.array(log_probs)
            rewards = np.array(rewards)
            dones = np.array(dones)
            values = np.array(values)

            advantages, returns = self.agent.compute_gae(rewards, values, dones, last_value)

            # shapes depend on number of parallel envs, so they have to be reshaped
            T, N = rewards.shape
            flat_states = states.reshape(T * N, *states.shape[2:])
            flat_actions = actions.reshape(T * N, -1)
            flat_log_probs = log_probs.reshape(T * N)
            flat_returns = returns.reshape(T * N)
            flat_advantages = advantages.reshape(T * N)

            update_statistics = self.agent.ppo_update(
                flat_states, flat_actions, flat_log_probs, flat_returns, flat_advantages
            )

            if len(ep_rewards_buffer) > 0:
                ep_rew_mean = np.mean(ep_rewards_buffer)
                ep_len_mean = np.mean(ep_lengths_buffer)
            else:
                ep_rew_mean = 0.0
                ep_len_mean = 0.0
                
            if self.writer:
                self.writer.add_scalar("rollout/ep_rew_mean", ep_rew_mean, self.total_timesteps)
                self.writer.add_scalar("rollout/ep_len_mean", ep_len_mean, self.total_timesteps)
                self.writer.add_scalar("train/policy_gradient_loss", update_statistics["policy_loss"], self.total_timesteps)
                self.writer.add_scalar("train/value_loss", update_statistics["value_loss"], self.total_timesteps)

            if update % 10 == 0:
                print(f"Update {update}/{self.total_updates} | total_steps={self.total_timesteps} | ep_rew_mean={ep_rew_mean:.2f}")
                
            if update % 50 == 0:
                model_path = f"models/ppo_model_{update}.pt"
                os.makedirs("models", exist_ok=True)
                torch.jit.save(torch.jit.script(self.agent.model), model_path)
                print(f"Model saved at {model_path}")
                
            self.current_update += 1

        if self.writer is not None:
            self.writer.close()
        self.env.close()


def train_a2c_wrapper(args):
    """A2C training wrapper using original implementation."""
    # Create a basic config file for A2C if it doesn't exist
    config = {
        'environment': {
            'name': 'CarRacing-v3',
            'seed': args.seed
        },
        'training': {
            'total_timesteps': args.timesteps,
            'n_steps': 1000,
            'learning_rate': 0.0003,
            'gamma': 0.99,
            'beta': 0.01
        }
    }
    
    config_path = 'a2c_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    # Import and run the original training function
    from models import train_a2c
    train_a2c()


def train_dqn(args):
    """DQN training using original implementation."""
    import gymnasium as gym
    from gymnasium.wrappers import GrayscaleObservation, NormalizeObservation, FrameStackObservation
    
    env = gym.make("CarRacing-v3",
                   render_mode="rgb_array",
                   lap_complete_percent=0.95,
                   domain_randomize=True,
                   continuous=False)

    env = GrayscaleObservation(env)
    env = FrameStackObservation(env, 4)
    env = NormalizeObservation(env)

    hyperparameters = {
        'lr': args.learning_rate,
        'gamma': 0.99,
        'epsilon': 1.0,
        'epsilon_decay': 0.995,
        'buffer_size': 2000,
        'batch_size': 32,
        'n_steps': args.steps,
        'target_update_freq': 1000,
    }

    wrapper = DQLAlgorithm(hyperparameters, env)
    wrapper.train(render=args.render)


def train_ppo(args):
    """PPO training using original implementation."""
    hyperparameters = {
        'actor_lr': args.learning_rate,
        'critic_lr': args.learning_rate,
        'cnn_lr': 0.001,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'ppo_epochs': 4,
        'mini_batch_size': 256,
        'num_steps': 1024,
        'num_envs': 4,
        'total_updates': args.total_updates,
        'temperature': 1.0,
        'num_stack': 4,
        'seed': args.seed,
        'run_id': f"ppo_{args.seed}",
    }

    log_dir = f"logs/{hyperparameters['run_id']}"
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir=log_dir)
    print(f"Logging to {log_dir}")

    ppo_algo = PPOAlgorithm(hyperparameters, writer=writer)
    ppo_algo.train()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train and evaluate RL agents on CarRacing-v3 using original DAT410 algorithms',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--algorithm', '-a', choices=['a2c', 'ppo', 'dqn'], required=True,
                        help='RL algorithm to use')
    parser.add_argument('--mode', '-m', choices=['train'], default='train',
                        help='Mode (currently only training is supported)')
    
    # Algorithm-specific parameters
    parser.add_argument('--learning-rate', '-lr', type=float, default=0.0005,
                        help='Learning rate (default: 0.0005)')
    parser.add_argument('--seed', '-s', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--render', '-r', action='store_true',
                        help='Render environment during training (DQN only)')
    
    # PPO-specific
    parser.add_argument('--total-updates', type=int, default=1000,
                        help='Number of PPO updates (default: 1000)')
    
    # A2C-specific  
    parser.add_argument('--timesteps', type=int, default=10000,
                        help='Number of A2C training timesteps (default: 10000)')
    
    # DQN-specific
    parser.add_argument('--steps', type=int, default=100000,
                        help='Number of DQN training steps (default: 100000)')
    
    args = parser.parse_args()
    
    # Set random seeds
    set_all_seeds(args.seed)
    
    print(f"Training {args.algorithm.upper()} agent with seed {args.seed}")
    
    try:
        if args.algorithm == 'ppo':
            train_ppo(args)
        elif args.algorithm == 'a2c':
            train_a2c_wrapper(args)
        elif args.algorithm == 'dqn':
            train_dqn(args)
            
        print(f"\n{args.algorithm.upper()} training completed!")
        print(f"Models saved in models/ directory")
        print(f"TensorBoard logs available in logs/ directory")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()