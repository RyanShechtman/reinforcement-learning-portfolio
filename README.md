# Reinforcement learning in Gymnasium

How does an agent choose an action when the state grows from a hand of cards to the position and velocity of a spacecraft? These three University of Maryland projects move from a table of action values to a neural network and then to continuous control.

**Python · NumPy · PyTorch · Gymnasium · Matplotlib**  
University of Maryland, Fall 2026 · [See the follow-up project, Neural Snake](https://github.com/RyanShechtman/snake-reinforcement-learning)

## Evaluation

| Environment | Learning method | Training episodes | Evaluation episodes | Mean return |
|---|---|---:|---:|---:|
| [Blackjack](blackjack-q-learning/) | Tabular Q-learning | 10,000 | 10,000 | −0.068 |
| [CartPole](cartpole-dqn/) | Deep Q-network (DQN) | 1,000 | 100 | 161.81 |
| [LunarLander](lunarlander-ddpg/) | Deep deterministic policy gradient (DDPG) | 2,000 | 30 | 150.08 |

Each environment scores performance differently. The table reports evaluation results from the submitted runs. The plots below show what happened **during training**.

## Training curves

### 1. Blackjack · Learning when to hit or stick

The agent looks up action values by player total, dealer card and whether an ace can count as 11. The 1,000-episode moving average fluctuated throughout training. The final greedy policy won 42.12% of evaluation hands and lost 48.92%.

[![Blackjack mean reward over a moving window of 1,000 episodes](blackjack-q-learning/training_progress.png)](blackjack-q-learning/)

[Training code](blackjack-q-learning/project1.py) · [Learned Q-table](blackjack-q-learning/q_table.txt)

### 2. CartPole · Estimating action values from motion

A neural network maps four measurements to the values of pushing left or right. The agent learns from replayed transitions using a separate target network. Returns rose early and remained variable. Evaluation used the environment's original rewards and fell short of the 475 benchmark.

[![CartPole episode returns, their 100-episode average and the 475 benchmark](cartpole-dqn/training_progress.webp)](cartpole-dqn/)

[Training code](cartpole-dqn/project2.py) · [Network and training settings](cartpole-dqn/)

### 3. LunarLander · Controlling two thrusters

An actor chooses continuous engine commands and a critic estimates their value. The last training episode scored 222.14. Across 30 evaluation episodes without exploration noise, the same policy averaged 150.08, below the 200 benchmark. The three evaluation seeds produced means ranging from 122.27 to 182.15.

[![LunarLander returns over 2,000 episodes showing later gains and occasional sharp drops](lunarlander-ddpg/training_results.webp)](lunarlander-ddpg/)

[Training code](lunarlander-ddpg/project3.py) · [Per-seed evaluation results](lunarlander-ddpg/#evaluation-by-seed)

## Run an experiment

Use a separate Python environment for each project. For example, from the repository root, activate a fresh environment and run the following commands.

```bash
cd blackjack-q-learning
python -m pip install -r requirements.txt
python project1.py
```

Each project folder includes its dependencies, settings and run instructions. LunarLander also requires Box2D. Running the scripts writes local outputs and can replace saved training artifacts, so use a fresh clone if you want to keep the original files intact.

The submitted code and plots are preserved. Results come from the original coursework runs. Each project used a single training run, so the evaluation results do not measure variation across independent training runs.
