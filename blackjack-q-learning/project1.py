import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make('Blackjack-v1', natural=False, sab=True)

state_size = tuple(observation.n for observation in env.observation_space)
action_size = env.action_space.n

q_table = np.zeros((*state_size, action_size))

alpha = .1
gamma = .99
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
num_episodes = 10000
episode_rewards = []
training_seed = 42

np.random.seed(training_seed)
state, info = env.reset(seed=training_seed)
env.action_space.seed(training_seed)

for _ in range(num_episodes):
    state, info = env.reset()
    terminated = False
    truncated = False
    episode_reward = 0

    while not terminated and not truncated:

        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward

        if terminated:
            target = reward
        else:
            target = reward + gamma * np.max(q_table[next_state])
        
        q_table[state][action] += alpha * (target - q_table[state][action])
        state = next_state

    episode_rewards.append(episode_reward)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

env.close()

# Evaluation
evaluation_seed = 123
eval_env = gym.make('Blackjack-v1', natural=False, sab=True)
eval_env.reset(seed=evaluation_seed)

evaluation_rewards = []

for _ in range(10000):
    state, info = eval_env.reset()
    terminated = False
    truncated = False
    episode_reward = 0

    while not terminated and not truncated:
        action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = eval_env.step(action)

        episode_reward += reward
        state = next_state

    evaluation_rewards.append(episode_reward)

evaluation_rewards = np.array(evaluation_rewards)

print("Mean Return:", np.mean(evaluation_rewards))
print("Win Rate:", np.mean(evaluation_rewards == 1))
print("Draw Rate:", np.mean(evaluation_rewards == 0))
print("Loss Rate:", np.mean(evaluation_rewards == -1))

eval_env.close()

window = 1000

average_rewards = np.convolve(episode_rewards, np.ones(window) / window, mode='valid')

plt.plot(range(window, num_episodes + 1), average_rewards)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Blackjack Q-Learning Training Progress")
plt.grid(True)

plt.savefig("training_progress.png")

with open("q_table.txt", "w") as file:
    file.write("Blackjack Q-Table\n")
    file.write("Rows: Player Sum (4-21)\n")
    file.write("Columns: Dealer Showing Card (1-10)\n")
    file.write("Usable Ace: 0 = No, 1 = Yes\n")
    file.write("Actions: 0 = Stick, 1 = Hit\n\n")
    for ace in range(2):
        for action in range(2):
            file.write(f"\nUsable Ace: {ace}\n")
            file.write(f"Action: {action} ({'Stick' if action == 0 else 'Hit'})\n")

            file.write(f"{'Player':>8}")
            for dealer in range(1, 11):
                file.write(f"{dealer:>9}")
            file.write("\n")

            for player in range(4, 22):
                file.write(f"{player:>8}")
                for dealer in range(1, 11):
                    file.write(f"{q_table[player, dealer, ace, action]:>9.3f}")
                file.write("\n")