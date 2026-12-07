
import gymnasium
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy
import time
import matplotlib.pyplot as plt
from collections import deque

# Hyperparams
WARMUP_STEPS = 1000
GAMMA = 0.99
TAU = 0.01
ACTOR_LR = 0.001
CRITIC_LR = 0.002
BUFFER_SIZE = 1000000
BATCH_SIZE = 64
NOISE_DECAY = 0.999995
MIN_NOISE = 0.01
TRAIN_FREQ = 25
NUM_EPISODES = 2000

STATE_DIM = 8
ACTION_DIM = 2

# Random seed
seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Create the LunarLander environment
env = gymnasium.make("LunarLander-v3", continuous=True)
env.action_space.seed(seed)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

# Neural networks
actor = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2), nn.Tanh())
critic = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

target_actor = copy.deepcopy(actor)
target_critic = copy.deepcopy(critic)

actor_optimizer = optim.Adam(actor.parameters(), lr=ACTOR_LR)
critic_optimizer = optim.Adam(critic.parameters(), lr=CRITIC_LR)

replay_buffer = deque(maxlen=BUFFER_SIZE)
noise_std = 0.2
env_steps = 0
gradient_updates = 0
episode_rewards = []
episode_steps = []

start_time = time.perf_counter()

# Training loop
for episode in range(NUM_EPISODES):

    state, _ = env.reset(seed=seed if episode == 0 else None)
    done = False
    total_reward = 0
    steps = 0

    while not done:
        if env_steps < WARMUP_STEPS:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = actor(torch.tensor(state, dtype=torch.float32)).numpy()
            action = action + np.random.normal(0, noise_std, size=action_dim)
            action = np.clip(action, -1, 1)

        next_state, reward, terminated, truncated, info = env.step(action)
        replay_buffer.append((state, action, reward, next_state, terminated, truncated))
        env_steps += 1
        steps += 1
        total_reward += reward
        noise_std = max(MIN_NOISE, noise_std * NOISE_DECAY)

        if env_steps > WARMUP_STEPS and env_steps % TRAIN_FREQ == 0:
            batch = random.sample(replay_buffer, BATCH_SIZE)
            states = torch.tensor(np.array([x[0] for x in batch]), dtype=torch.float32)
            actions = torch.tensor(np.array([x[1] for x in batch]), dtype=torch.float32)
            rewards = torch.tensor([[x[2]] for x in batch], dtype=torch.float32)
            next_states = torch.tensor(np.array([x[3] for x in batch]), dtype=torch.float32)
            terminateds = torch.tensor([[x[4]] for x in batch], dtype=torch.float32)

            with torch.no_grad():
                next_actions = target_actor(next_states)
                y = rewards + GAMMA * (1 - terminateds) * target_critic(torch.cat((next_states, next_actions), dim=1))

            current_q = critic(torch.cat((states, actions), dim=1))
            critic_loss = nn.functional.mse_loss(current_q, y)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            critic.requires_grad_(False)
            predicted_actions = actor(states)
            actor_loss = -critic(torch.cat((states, predicted_actions), dim=1)).mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            critic.requires_grad_(True)

            with torch.no_grad():
                for target_param, param in zip(target_actor.parameters(), actor.parameters()):
                    target_param.mul_(1 - TAU).add_(param, alpha=TAU)

                for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                    target_param.mul_(1 - TAU).add_(param, alpha=TAU)

            gradient_updates += 1

        state = next_state
        done = terminated or truncated

    episode_rewards.append(total_reward)
    episode_steps.append(steps)

    if (episode + 1) % 100 == 0:
        print(f"Episode {episode + 1}/{NUM_EPISODES}: Reward = {total_reward:.2f}")

runtime = time.perf_counter() - start_time

print(f"Training runtime: {runtime:.2f} seconds")
print(f"Total environment steps: {env_steps}")
print(f"Total gradient updates: {gradient_updates}")

plt.plot(episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Episode Reward")
plt.title("DDPG LunarLander Training")
plt.savefig("training_results.png")

env.close()

# Save trained model
torch.save(actor.state_dict(), "ddpg_actor.pth")

# Evaluation
eval_seeds = [123, 456, 789]
eval_rewards = []

actor.eval()

for eval_seed in eval_seeds:
    eval_env = gymnasium.make("LunarLander-v3", continuous=True)
    seed_rewards = []

    for episode in range(10):
        state, _ = eval_env.reset(seed=eval_seed if episode == 0 else None)
        done = False
        total_reward = 0

        while not done:
            with torch.no_grad():
                action = actor(torch.tensor(state, dtype=torch.float32)).numpy()

            next_state, reward, terminated, truncated, info = eval_env.step(action)

            total_reward += reward
            state = next_state
            done = terminated or truncated

        seed_rewards.append(total_reward)
        eval_rewards.append(total_reward)

        print(f"Seed {eval_seed}, Episode {episode + 1}: Reward = {total_reward:.2f}")

    print(f"Seed {eval_seed} Mean Reward: {np.mean(seed_rewards):.2f}")
    eval_env.close()

overall_mean = np.mean(eval_rewards)

print(f"Overall Mean Reward: {overall_mean:.2f}")
print(f"Above 200: {overall_mean > 200}")

plt.show()
