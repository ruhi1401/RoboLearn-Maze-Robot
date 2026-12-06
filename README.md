# RoboLearn: A Robot That Teaches Itself

A Python simulation where a robot learns to escape a maze using
reinforcement learning (Q-learning). The robot is never told the route.
It gets rewards for reaching the goal and penalties for hitting walls,
and improves with practice.

## How to run

```
python robolearn.py
```

Requires Python 3. No external libraries needed.

## What it shows

- Reinforcement learning (reward and penalty)
- Exploration vs exploitation
- A learning curve showing the robot getting smarter over 600 practice runs
- Comparison with a robot that does not learn

## Try it yourself

Open `robolearn.py` and change:

- `MAZE` to design your own maze
- `EPISODES` to give the robot more or fewer practice runs
- `ALPHA` and `GAMMA` to change how fast and how far-sighted it learns

## Tools

Python 3
