# LunarLander — Deep Deterministic Policy Gradient (DDPG)

Fall 2026 reinforcement learning coursework. Train a PyTorch actor-critic policy for continuous control in Gymnasium `LunarLander-v3` with `continuous=True`. The training script uses experience replay, target actor and critic networks, soft target updates, and decaying Gaussian action noise.

## Results from the submitted run

| Metric | Value |
|---|---:|
| Training episodes | 2,000 |
| Environment steps | 1,306,869 |
| Gradient updates | 52,234 |
| Final training episode return | 222.14 |
| Evaluation episodes | 30 (10 per seed) |
| Mean evaluation return | 150.08 |
| Assignment benchmark | 200 |
| Benchmark reached | No |
| Reported training time | 478.53 seconds |

![LunarLander training returns](training_results.webp)

Training shows improvement, with many returns above 200 after episode 1,000, but substantial fluctuations remain. The final training return is not the evaluation mean. The 30 evaluation episodes were collected without exploration noise from one trained policy, not independent training runs.

### Evaluation by seed

| Evaluation seed | Reported mean return |
|---|---:|
| 123 | 182.15 |
| 456 | 122.27 |
| 789 | 145.83 |

**Individual Evaluation Returns**

Seed 123: 220.56, 90.22, 258.73, 218.98, 229.74, 98.19, 122.62, 244.14, 223.42, 114.88

Seed 456: 90.58, 118.30, 108.37, 146.35, 127.84, 242.19, 87.56, 126.02, 73.69, 101.80

Seed 789: 93.09, 233.17, 231.93, 113.01, 118.65, 233.34, 106.70, 109.66, 98.49, 120.20

## Configuration

- Actor: 8 → 128 → 128 → 2 (ReLU, tanh output); critic: 10 → 128 → 128 → 1.
- Replay capacity: 1,000,000; batch size: 64; discount: 0.99; soft-update rate: 0.01.
- Actor/critic Adam learning rates: 0.001 / 0.002; 1,000-step random warmup; update every 25 environment steps.
- Gaussian noise starts at 0.2 and decays each step by 0.999995 to a 0.01 floor.
- Training seed: 42; evaluation seeds: 123, 456, 789.
- Reported hardware: Intel Core i7-1165G7 CPU.

## Run

From this directory in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
python project3.py
```

Box2D installation may require platform-specific build dependencies. The script writes `training_results.png` and saves `ddpg_actor.pth` after training; it then evaluates the policy. The included WebP is the archived training plot. Dependency pins and results come from the submitted work; they have not been independently reproduced. The trained checkpoint is not bundled, since the script regenerates it.
