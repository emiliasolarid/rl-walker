import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import collections
import random
import copy
import math
import gymnasium as gym
import rldurham as rld


class ReplayBuffer:
    def __init__(self, max_size=1_000_000):
        self.buffer = collections.deque(maxlen=max_size)

    def store(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.FloatTensor(np.array(actions)),
            torch.FloatTensor(np.array(rewards)).unsqueeze(1),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(np.array(dones)).unsqueeze(1),
        )

    def size(self):
        return len(self.buffer)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, act_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super(Critic, self).__init__()
        # twin Q-networks
        self.fc1 = nn.Linear(obs_dim + act_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)
        self.fc4 = nn.Linear(obs_dim + act_dim, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        q1 = F.relu(self.fc1(sa))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)
        q2 = F.relu(self.fc4(sa))
        q2 = F.relu(self.fc5(q2))
        q2 = self.fc6(q2)
        return q1, q2

    def q1_only(self, state, action):
        sa = torch.cat([state, action], dim=1)
        q1 = F.relu(self.fc1(sa))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)
        return q1


class TD3Agent:
    def __init__(self, env,
                 lr_actor=3e-4,
                 lr_critic=3e-4,
                 gamma=0.99,
                 tau=0.005,
                 policy_noise=0.2,
                 noise_clip=0.5,
                 policy_delay=2,
                 batch_size=256,
                 buffer_size=1_000_000,
                 warmup_steps=10_000,
                 ):
        self.discrete_act, self.discrete_obs, self.act_dim, self.obs_dim = rld.env_info(env)
        self.actor = Actor(self.obs_dim, self.act_dim)
        self.critic = Critic(self.obs_dim, self.act_dim)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.memory = ReplayBuffer(max_size=buffer_size)
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.total_steps = 0
        self.update_count = 0

    def select_action(self, state, noise_scale=0.1):
        # random actions during warmup to fill the buffer
        if self.total_steps < self.warmup_steps:
            return np.random.uniform(-1, 1, size=self.act_dim).astype(np.float32)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor).squeeze(0).numpy()
        if noise_scale > 0:
            noise = np.random.normal(0, noise_scale, size=self.act_dim).astype(np.float32)
            action = action + noise
        return np.clip(action, -1.0, 1.0)

    def train(self):
        if self.memory.size() < self.batch_size or self.total_steps < self.warmup_steps:
            return
        state, action, reward, next_state, done = self.memory.sample(self.batch_size)

        # target policy smoothing
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            noise = torch.randn_like(next_action) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_action = (next_action + noise).clamp(-1.0, 1.0)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target = reward + (1.0 - done) * self.gamma * target_q

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target) + F.mse_loss(current_q2, target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # delayed policy update
        self.update_count += 1
        if self.update_count % self.policy_delay == 0:
            actor_loss = -self.critic.q1_only(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic_target, self.critic)

    def _soft_update(self, target_net, source_net):
        for tp, sp in zip(target_net.parameters(), source_net.parameters()):
            tp.data.copy_(self.tau * sp.data + (1.0 - self.tau) * tp.data)


# environment setup
env = rld.make("rldurham/Walker", render_mode="rgb_array")
seed, observation, info = rld.seed_everything(42, env)

env = rld.Recorder(
    env,
    smoothing=10,
    video=True,
    video_folder="videos",
    video_prefix="rstm26-agent-video",
    logs=True,
)
recorder = env
recorder.video = False
tracker = rld.InfoTracker()

# agent config
agent = TD3Agent(env,
    lr_actor=3e-4,
    lr_critic=3e-4,
    gamma=0.99,
    tau=0.005,
    policy_noise=0.2,
    noise_clip=0.5,
    policy_delay=2,
    batch_size=256,
    warmup_steps=10_000,
)

max_episodes = 1000

# noise: cosine decay then hard cutoff for clean exploitation at the end
noise_start = 0.2
noise_end = 0.05
noise_cutoff_episode = 800  # zero noise after this

# reward scaling - tried 0.1 first but learning was way too slow
reward_scale = 0.2

train_every = 2

# cosine LR decay so it doesn't overshoot late in training
lr_start = 3e-4
lr_end = 3e-5

print(f"Training {max_episodes} episodes (easy)")
print(f"Warmup: {agent.warmup_steps} steps")

# training loop
for episode in range(max_episodes):
    progress = episode / max_episodes

    # noise schedule with hard cutoff
    if episode >= noise_cutoff_episode:
        noise_scale = 0.0
    else:
        noise_progress = episode / noise_cutoff_episode
        noise_scale = noise_end + 0.5 * (noise_start - noise_end) * (1 + math.cos(math.pi * noise_progress))

    # cosine LR decay
    lr = lr_end + 0.5 * (lr_start - lr_end) * (1 + math.cos(math.pi * progress))
    for param_group in agent.actor_optimizer.param_groups:
        param_group['lr'] = lr
    for param_group in agent.critic_optimizer.param_groups:
        param_group['lr'] = lr

    recorder.video = (episode + 1) % 100 == 0
    state, info = env.reset()
    done = False
    episode_reward = 0
    step_in_episode = 0

    while not done:
        action = agent.select_action(state, noise_scale=noise_scale)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # clip big negative rewards, then scale down
        clipped_reward = max(reward, -1.0) * reward_scale

        agent.memory.store(state, action, clipped_reward, next_state, float(done))
        agent.total_steps += 1
        step_in_episode += 1

        if step_in_episode % train_every == 0:
            agent.train()

        state = next_state
        episode_reward += reward

    env.add_stats(info, ignore_existing=True)
    tracker.track(info)

    if (episode + 1) % 100 == 0:
        print(f"Ep {episode+1}/{max_episodes} | "
              f"Steps: {agent.total_steps:,} | "
              f"Noise: {noise_scale:.4f} | "
              f"LR: {lr:.2e} | "
              f"Reward: {episode_reward:.1f}")

env.close()
env.write_log(folder="logs", file="rstm26-agent-log.txt")
print("\nDone. Log saved to logs/rstm26-agent-log.txt")

tracker.plot(r_mean_=True, r_std_=True, r_sum=dict(linestyle=':', marker='x'))
plt.savefig("training_curve.png", dpi=150, bbox_inches='tight')
plt.close()