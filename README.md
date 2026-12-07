# Reinforcement Learning Projects

A collection of three Fall 2026 University of Maryland computer science reinforcement learning coursework projects. The experiments progress from tabular Q-learning to deep value-based learning and continuous-control actor-critic learning, using Python, NumPy, PyTorch, Gymnasium and Matplotlib.

## Projects

| Project | Algorithm | Evaluation from submitted run |
|---|---|---|
| [Blackjack](blackjack-q-learning/) | Tabular Q-learning | -0.068 mean return, 10,000 episodes |
| [CartPole](cartpole-dqn/) | Deep Q-network (DQN) | 161.81 mean return, 100 episodes; below 475 benchmark |
| [LunarLander](lunarlander-ddpg/) | Deep Deterministic Policy Gradient (DDPG) | 150.08 mean return, 30 episodes; below 200 benchmark |

Each directory contains the submitted training/evaluation script, recorded dependency versions, a saved training plot, and a README describing the methodology, results and limitations. Blackjack also includes its saved Q-table.

## Running the experiments

Create a compatible Python environment, enter the relevant project directory, install its requirements, and run the script listed in the project's README. Separate environments are recommended for the different dependencies, particularly LunarLander's Box2D requirement. Training creates local outputs; existing archived plots illustrate the recorded runs.

## Scope and reproducibility

These are course projects, not production systems or novel research claims. Algorithm implementations follow the assignment scope. Results are taken from the submitted artifacts, not newly reproduced benchmarks. CartPole and LunarLander did not meet their respective assignment thresholds. The code is retained as submitted, with documentation reorganized for readability.
