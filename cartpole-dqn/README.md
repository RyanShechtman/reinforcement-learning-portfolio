# CartPole — Deep Q-network (DQN)

Fall 2026 reinforcement learning coursework. Train a PyTorch DQN to balance the pole in Gymnasium `CartPole-v1`, using a replay buffer, epsilon-greedy exploration and a periodically synchronized target network.

## Results from the submitted run

| Metric | Value |
|---|---:|
| Training episodes | 1,000 |
| Greedy evaluation episodes | 100 |
| Mean native evaluation return | 161.81 |
| Assignment benchmark | 475 |
| Benchmark reached | No |
| Reported training time | 76.32 seconds |

![CartPole training progress](training_progress.webp)

The curve shows native episode returns and a 100-episode moving average. Training improved over the initial episodes but remained variable and did not meet the benchmark. The training objective includes a -10 penalty on true termination; evaluation uses native environment rewards.

## Configuration

- Q-network: 4 → 24 → 24 → 2, with ReLU hidden layers.
- Replay buffer: 20,000; batch size: 32; discount: 0.95.
- Adam learning rate: 0.001; update every 4 environment steps; target synchronization every 200 gradient updates.
- Epsilon: 1.0 to 0.01, multiplied by 0.995 after each episode.
- Training seeds: 42 + episode index; evaluation seeds: 123 + episode index.
- Reported hardware: Intel Core i7-1165G7 CPU.

## Run

From this directory in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
python project2.py
```

The script trains a policy, evaluates it greedily on 100 episodes, and writes `training_progress.png`. The included WebP is the archived training plot. Dependencies and results are from the submitted work; no independent reproduction is claimed.
