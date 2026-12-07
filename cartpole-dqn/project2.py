import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
from collections import deque
import time
import matplotlib.pyplot as plt
import random

# seeds
seed = 42
eval_seed = 123
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Create the environment
env = gym.make("CartPole-v1", render_mode="rgb_array")
env.action_space.seed(seed)

#  Hyperaparamaters
replay_capacity = 20000 
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
learning_rate = 0.001
episodes = 1000
batch_size = 32
train_freq = 4
target_update_freq = 200

# Initialization:
# Q-Network
model = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 2))

# Target Q-Network
target_model = copy.deepcopy(model)
target_model.eval()

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Replay buffer
replay_buffer = deque(maxlen=replay_capacity)

# Counters
env_steps = 0
gradient_updates = 0

episode_returns = []
start_time = time.perf_counter()

for episode in range(episodes):
    state, info = env.reset(seed=seed + episode)
    terminated = False
    truncated = False
    episode_return = 0
    
    while not terminated and not truncated:
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = model(torch.tensor(state, dtype=torch.float32)).argmax().item()

        
        next_state, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        env_steps += 1
        training_reward = -10 if terminated else reward
        replay_buffer.append((state, action, training_reward, next_state, terminated, truncated))
        state = next_state

        if env_steps % train_freq == 0 and len(replay_buffer) >= batch_size:
            batch = random.sample(replay_buffer, batch_size)
            states, actions, rewards, next_states, terminates, truncates = zip(*batch)
            states = torch.tensor(np.array(states), dtype=torch.float32)
            actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
            dones = torch.tensor(terminates, dtype=torch.float32) 

            with torch.no_grad():
                y = rewards + gamma * (1 - dones) * target_model(next_states).max(dim=1).values

            loss = criterion(model(states).gather(1, actions).squeeze(1), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            gradient_updates += 1

            if gradient_updates % target_update_freq == 0:
                target_model.load_state_dict(model.state_dict())

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    episode_returns.append(episode_return)

    if (episode + 1) % 100 == 0:
        print(f"Episode {episode + 1}/{episodes}, "
            f"Average Return: {np.mean(episode_returns[-100:]):.2f}, "
          f"Time: {time.perf_counter() - start_time:.1f}s")
        
training_time = time.perf_counter() - start_time

model.eval()
target_model.eval()

for param in model.parameters():
    param.requires_grad_(False)

for param in target_model.parameters():
    param.requires_grad_(False)

eval_env = gym.make("CartPole-v1")
eval_returns = []

for episode in range(100):
    state, info = eval_env.reset(seed=eval_seed + episode)
    terminated = False
    truncated = False
    episode_return = 0
    
    while not terminated and not truncated:
        with torch.no_grad():
            action = model(torch.tensor(state, dtype=torch.float32)).argmax().item()

        next_state, reward, terminated, truncated, info = eval_env.step(action)
        episode_return += reward
        state = next_state
        
    eval_returns.append(episode_return)

mean_return = np.mean(eval_returns)
print(f"Evaluation Mean Return: {mean_return:.2f}")
print(f"Reached 475 Threshold: {mean_return >= 475}")

eval_env.close()


print(f"Training Time: {training_time:.2f} seconds")

# Plot training progression
plt.figure(figsize=(10, 6))

# Episode returns
plt.plot(episode_returns, alpha=0.4, label="Episode Return")

# 100-episode moving average
moving_avg = np.convolve(episode_returns, np.ones(100) / 100, mode="valid")
plt.plot(range(99, len(episode_returns)), moving_avg, label="100-Episode Moving Average")

# Solved threshold
plt.axhline(y=475, color="red", linestyle="--", label="Solved Threshold")

plt.xlabel("Episode")
plt.ylabel("Native Episode Return")
plt.title("CartPole DQN Training Progress")
plt.legend()
plt.grid(True)

plt.savefig("training_progress.png")
plt.show()

env.close()
            
            





