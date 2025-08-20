"""
Reinforcement Learning Models for Car Racing

This module contains implementations of A2C, PPO, and DQN algorithms for the CarRacing-v3 environment.
Original algorithm implementations from the DAT410 MARL-Tanks project.
"""

import os
import shutil
import time
from collections import deque
from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import cv2
import random
import yaml


# =============================================================================
# Base Algorithm Class
# =============================================================================

class Algorithm(ABC):
    def __init__(self, hyperparameters: dict):
        pass

    @abstractmethod
    def train(self):
        return NotImplementedError

    @abstractmethod
    def get_action(self, obs):
        return NotImplementedError


# =============================================================================
# Utility Functions
# =============================================================================

def set_all_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def preprocess_state(state):
    if not isinstance(state, np.ndarray):
        state = np.array(state)
    state_tensor = torch.tensor(state, dtype=torch.float32)
    return state_tensor

def compute_n_step_returns(rewards, values, gamma):
    n = len(rewards)
    returns = np.zeros(n)
    returns[-1] = rewards[-1] + gamma * values[-1]

    for i in range(n-2, -1, -1):
        returns[i] = rewards[i] + gamma * returns[i+1]

    return returns

def entropy(log_probs):
    log_probs = torch.tensor(log_probs)
    return -torch.sum(log_probs * torch.exp(log_probs))


# =============================================================================
# PPO Implementation
# =============================================================================

class CombinedModel(nn.Module):
    def __init__(self, in_channels, action_dim, critic_lr, actor_lr, cnn_lr, temperature, writer=None):
        super(CombinedModel, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        flattened_dim = 4096

        # Actor network: outputs mean for each action dimension
        self.actor = nn.Sequential(
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

        # Critic network: outputs state value
        self.critic = nn.Sequential(
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.temperature = temperature
        self.cnn.apply(init_weights)
        self.actor.apply(init_weights)
        self.critic.apply(init_weights)

        # Single optimizer for all parts with different LRs
        self.optimizer = optim.Adam([
            {'params': self.cnn.parameters(), 'lr': cnn_lr},
            {'params': self.actor.parameters(), 'lr': actor_lr},
            {'params': self.critic.parameters(), 'lr': critic_lr},
            {'params': self.log_std, 'lr': actor_lr}
        ])

        # gradient hooks for tensorboard
        if writer is not None:
            for name, param in self.named_parameters():
                if param.requires_grad:
                    hook_name = name.replace('.', '_')
                    def hook_closure(grad, n=hook_name):
                        writer.add_scalar(f'Gradients/{n}_norm', grad.norm().item())
                    param.register_hook(hook_closure)

    def forward(self, x):
        features = self.cnn(x)
        actor_mean = self.actor(features) / self.temperature
        critic_value = self.critic(features)
        return actor_mean, critic_value

    def get_dist(self, actor_mean):
        # For continuous actions, create a Normal distribution.
        std = torch.exp(self.log_std)
        return torch.distributions.Normal(actor_mean, std)


class PPOAgent:
    def __init__(self, image_shape, action_dim, actor_lr, critic_lr, cnn_lr,
                 temperature, gamma, gae_lambda,
                 clip_epsilon, ppo_epochs, mini_batch_size, writer=None):
        in_channels = image_shape[0]
        self.model = CombinedModel(
            in_channels, action_dim, critic_lr, actor_lr, cnn_lr, temperature, writer=writer
        )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size

    def act(self, state):
        actor_mean, value = self.model(state)
        dist = self.model.get_dist(actor_mean)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value

    def compute_gae(self, rewards, values, dones, last_value):
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32)
        dones_t = torch.as_tensor(dones, dtype=torch.float32)
        values_t = torch.as_tensor(values, dtype=torch.float32)
        last_val_t = torch.as_tensor(last_value, dtype=torch.float32)

        T, N, _ = values_t.shape
        values_t = values_t.squeeze(-1)

        advantages_t = torch.zeros((T, N), dtype=torch.float32)
        last_gae_lambda = torch.zeros(N, dtype=torch.float32)

        for t in reversed(range(T)):
            if t == T - 1:
                next_non_terminal = 1.0 - dones_t[t]
                next_value = last_val_t.squeeze() if last_val_t.dim() > 1 else last_val_t
            else:
                next_non_terminal = 1.0 - dones_t[t + 1]
                next_value = values_t[t + 1]
            delta = rewards_t[t] + self.gamma * next_value * next_non_terminal - values_t[t]
            last_gae_lambda = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lambda
            advantages_t[t] = last_gae_lambda

        returns_t = advantages_t + values_t
        return advantages_t.cpu().numpy(), returns_t.cpu().numpy()

    def ppo_update(self, states, actions, old_log_probs, returns, advantages):
        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.float32)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32)
        returns = torch.tensor(returns, dtype=torch.float32).unsqueeze(1)
        advantages = torch.tensor(advantages, dtype=torch.float32).unsqueeze(1)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        policy_loss_list = []
        value_loss_list = []
        entropy_loss_list = []
        approx_kl_list = []
        clip_fraction_list = []

        dataset_size = states.shape[0]
        indices = np.arange(dataset_size)

        # Main PPO loop. Repeated 4 times
        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)

            # get random mini-batches
            for start in range(0, dataset_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_inds = indices[start:end]

                mb_states = states[mb_inds]
                mb_actions = actions[mb_inds]
                mb_old_log_probs = old_log_probs[mb_inds].unsqueeze(1)
                mb_returns = returns[mb_inds]
                mb_advantages = advantages[mb_inds]

                actor_mean, value = self.model(mb_states)
                dist = self.model.get_dist(actor_mean)
                new_log_probs = dist.log_prob(mb_actions).sum(dim=-1, keepdim=True)

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                l1 = ratio * mb_advantages
                l2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_advantages
                policy_loss = -torch.min(l1, l2).mean()

                value_loss = nn.MSELoss()(value, mb_returns)
                entropy_loss = dist.entropy().sum(dim=-1).mean()

                # PPO combined loss
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_loss

                self.model.optimizer.zero_grad()
                loss.backward()

                # clipping normalized gradients helps stabilize updates
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.model.optimizer.step()

                with torch.no_grad():
                    # PPO approx KL divergence between old and new policy. Difference of log probs == ratio of probs.
                    approx_kl = (mb_old_log_probs - new_log_probs).mean().cpu().item()
                    clip_fraction = (ratio.gt(1 + self.clip_epsilon) | ratio.lt(1 - self.clip_epsilon)).float().mean().cpu().item()

                policy_loss_list.append(policy_loss.item())
                value_loss_list.append(value_loss.item())
                entropy_loss_list.append(entropy_loss.item())
                approx_kl_list.append(approx_kl)
                clip_fraction_list.append(clip_fraction)

        stats = {
            "policy_loss": np.mean(policy_loss_list),
            "value_loss": np.mean(value_loss_list),
            "entropy_loss": -np.mean(entropy_loss_list),
            "approx_kl": np.mean(approx_kl_list),
            "clip_fraction": np.mean(clip_fraction_list),
        }
        return stats


# =============================================================================
# A2C Implementation
# =============================================================================

class Actor(nn.Module):
    def __init__(self, obs_shape, action_shape, is_continuous_act: bool, hyperparameters: dict):
        super(Actor, self).__init__()

        dummy_input = torch.zeros(1, *obs_shape).permute(0, 3, 1, 2)
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 512),  # Updated to match the flattened feature map size
            nn.ReLU(),
            nn.Linear(512, action_shape)
        )
        self.net(dummy_input)

        self.is_continuous_act = is_continuous_act

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=hyperparameters['learning_rate'])

    def forward(self, obs: np.ndarray) -> torch.Tensor:
        obs = np.expand_dims(obs.transpose(2, 0, 1), 0)
        obs = torch.from_numpy(obs).float()
        return self.net(obs)

    def get_action(self, obs):
        if self.is_continuous_act: # TODO
            return self.forward(obs)
        else:
            return torch.argmax(self.forward(obs))

    def get_log_prob(self, obs, action):
        policy =  self.forward(obs)[0]
        return policy[action].item()

    def backprop(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class Critic(nn.Module):
    """The critic network estimates the value of a state.
    The input is four stacked 96x96x3 images, and the output is a single value.
    """
    def __init__(self, obs_shape, hyperparameters: dict):
        super(Critic, self).__init__()

        dummy_input = torch.zeros(1, *obs_shape).permute(0, 3, 1, 2)

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 512),  # Updated to match the flattened feature map size
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        self.net(dummy_input)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=hyperparameters['learning_rate'])

    def forward(self, obs):
        obs = np.expand_dims(obs.transpose(2, 0, 1), 0)
        obs = torch.from_numpy(obs).float()
        return self.net(obs)

    def get_value(self, obs):
        return self.forward(obs).item()

    def get_log_prob(self, obs, action):
        return self.forward(obs)

    def backprop(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


# =============================================================================
# DQN Implementation
# =============================================================================

class DQN(nn.Module):
    def __init__(self, image_shape, output_dim):
        super(DQN, self).__init__()
        n_channels, height, width = image_shape
        self.conv = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_pool(x)
        return self.fc(x)


def preprocess_state_dqn(state, grayscale=True):
    return torch.tensor(state, dtype=torch.float32).unsqueeze(0)


class DQNAgent:
    def __init__(self, image_shape, action_dim, lr, gamma, epsilon, epsilon_decay, buffer_size, target_update_freq):
        self.image_shape = image_shape
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.memory = deque(maxlen=buffer_size)
        self.model = DQN(image_shape, action_dim)
        self.target_model = DQN(image_shape, action_dim)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.train_step = 0
        self.target_update_freq = target_update_freq

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_dim)
        q_values = self.model(state)
        return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        # Sample a batch and convert them to tensors
        minibatch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)

        states = torch.cat(states)
        next_states = torch.cat(next_states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        # Current Q values for all actions
        q_values = self.model(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q values
        next_q_values = self.target_model(next_states)
        max_next_q_values = torch.max(next_q_values, dim=1)[0]
        target = rewards + self.gamma * max_next_q_values * (1 - dones)

        loss = nn.MSELoss()(q_value, target.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Increment training steps and update target network if necessary
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        if self.epsilon > 0.01:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def save_model(self, filepath):
        torch.save(self.model.state_dict(), filepath)


class DQLAlgorithm(Algorithm, ABC):
    def __init__(self, hyperparameters: dict, env: gym.Env):
        self.env = env
        self.batch_size = hyperparameters['batch_size']
        self.n_steps = hyperparameters['n_steps']
        self.dqn_agent = DQNAgent(
            env.observation_space.shape,
            env.action_space.n,
            hyperparameters['lr'],
            hyperparameters['gamma'],
            hyperparameters['epsilon'],
            hyperparameters['epsilon_decay'],
            hyperparameters['buffer_size'],
            hyperparameters['target_update_freq'],
        )
        self.writer = SummaryWriter(log_dir='logs/dql')

    def train(self, render=True, log_interval=1000):
        if render:
            cv2.namedWindow("frame", cv2.WINDOW_NORMAL)

        state, _ = self.env.reset()
        preprocessed_state = preprocess_state(state)
        total_reward = 0
        episode_length = 0
        done = False
        step = 0  # Step counter

        while step < self.n_steps:
            if render:
                frame = self.env.render()
                if frame is not None:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    cv2.imshow("frame", frame_bgr)
                    cv2.waitKey(1)

            action = self.dqn_agent.act(preprocessed_state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            preprocessed_next_state = preprocess_state(next_state)
            done = terminated or truncated

            self.dqn_agent.remember(preprocessed_state, action, reward, preprocessed_next_state, done)
            preprocessed_state = preprocessed_next_state
            total_reward += reward
            episode_length += 1
            step += 1

            if step % log_interval == 0:
                loss = self.dqn_agent.replay(self.batch_size)

                # Log metrics to TensorBoard
                self.writer.add_scalar('Total Reward', total_reward, step)
                self.writer.add_scalar('Episode Length', episode_length, step)
                self.writer.add_scalar('Epsilon', self.dqn_agent.epsilon, step)

                print(f"Step {step}/{self.n_steps} - Total Reward: {total_reward}, Episode Length: {episode_length}, Loss: {loss}")

            if done:
                # Reset environment at the end of the episode
                state, _ = self.env.reset()
                preprocessed_state = preprocess_state(state)
                total_reward = 0
                episode_length = 0
                done = False

        self.dqn_agent.save_model("models/dqn_model.pth")
        self.env.close()
        cv2.destroyAllWindows()
        self.writer.close()

    def get_action(self, obs):
        return self.dqn_agent.act(preprocess_state(obs))


# =============================================================================
# A2C Training Function
# =============================================================================

def train_a2c():
    """Original A2C training function from the MARL-Tanks project."""
    config = yaml.load(open("a2c_config.yaml", "r"), Loader=yaml.FullLoader)
    seed = config["environment"]["seed"]
    set_all_seeds(seed)

    env = gym.make(config["environment"]["name"], render_mode="rgb_array", lap_complete_percent=0.95, domain_randomize=False, continuous=False)
    act_space = env.action_space
    act_shape = 3 if isinstance(act_space, gym.spaces.Discrete) else act_space.shape[0]
    obs_shape = env.observation_space.shape

    actor_hyperparameters = {"learning_rate": config["training"]["learning_rate"]}
    critic_hyperparameters = {"learning_rate": config["training"]["learning_rate"]}

    actor = Actor(obs_shape, act_shape, is_continuous_act=False, hyperparameters=actor_hyperparameters)
    critic = Critic(obs_shape, hyperparameters=critic_hyperparameters)

    n_timesteps = config["training"]["total_timesteps"]
    n_steps = config["training"]["n_steps"] # number of steps for computing returns
    gamma = config["training"]["gamma"]
    beta = config["training"]["beta"]

    for iteration in range(n_timesteps):
        states, actions, rewards, log_probs, values = [], [], [], [], []

        obs, _ = env.reset()

        for t in range(n_steps):
            action = actor.get_action(obs).item()
            log_prob = actor.get_log_prob(obs, action)
            next_obs, reward, done, truncated, info = env.step(action)

            state_value = critic.get_value(obs)
            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)
            values.append(state_value)

            obs = next_obs

        with torch.no_grad():
            final_value = critic.get_value(obs) if not done else 0

        values[-1] = final_value

        returns = compute_n_step_returns(rewards, values, gamma)

        # the advantage is the difference between the actual returns and the value estimates
        advantages = returns - values

        actor_loss = (-np.array(log_probs) * advantages).mean() - beta * entropy(log_probs)
        critic_loss = ((returns - values) ** 2).mean()

        # ensure losses are tensors
        actor_loss = torch.tensor(actor_loss, requires_grad=True)
        critic_loss = torch.tensor(critic_loss, requires_grad=True)

        actor.backprop(actor_loss)
        critic.backprop(critic_loss)

        if iteration % 100 == 0:
            print(f"Iteration {iteration}, actor loss: {actor_loss}, critic loss: {critic_loss}")