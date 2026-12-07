# Blackjack — Tabular Q-learning

Fall 2026 reinforcement learning coursework. Train a tabular agent in Gymnasium `Blackjack-v1` (`natural=False`, `sab=True`) using epsilon-greedy exploration and temporal-difference Q-learning. The policy selects stick on ties.

## Results from the submitted run

| Metric | Value |
|---|---:|
| Training episodes | 10,000 |
| Greedy evaluation episodes | 10,000 |
| Mean evaluation return | -0.068 |
| Win rate | 42.12% |
| Draw rate | 8.96% |
| Loss rate | 48.92% |

The learned policy still has a negative mean return. This is a simulated learning exercise, not a claim of a profitable or optimal policy.

![Blackjack training progress](training_progress.png)

The plot uses a 1,000-episode moving average. The saved [Q-table](q_table.txt) lists values for each player sum, dealer card, usable-ace flag, and action.

## Configuration

- Learning rate: 0.1; discount: 0.99.
- Epsilon: 1.0, decayed by 0.995 each episode to a floor of 0.01.
- Training seed: 42; evaluation seed: 123.
- Reported runtime: 1.9 seconds on an Intel Core i7-1165G7 CPU.

## Run

From this directory in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
python project1.py
```

The script trains and evaluates the agent, prints metrics, and writes `training_progress.png` and `q_table.txt`. The dependency versions are those recorded in the coursework submission; the archived result has not been independently reproduced for this repository.
