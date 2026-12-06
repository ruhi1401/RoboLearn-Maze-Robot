"""
RoboLearn - A robot that teaches itself to escape a maze.

Concepts shown: reinforcement learning (Q-learning), reward and penalty,
exploration vs exploitation, trial and error.
Runs on plain Python 3. No extra libraries needed.

Legend:  S = start   G = goal   # = wall   . = free   * = robot's learned path
"""
import random

MAZE = [
    "S.#.....",
    "..#.##..",
    "....#...",
    ".##.#.#.",
    "....#.#.",
    ".####.#.",
    "......#G",
]

ROWS, COLS = len(MAZE), len(MAZE[0])
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

# Rewards
STEP_COST = -1       # every move costs a little energy
WALL_HIT = -5        # bumping into a wall hurts
GOAL_REWARD = 100    # reaching the goal is great

# Learning settings (try changing these in class!)
EPISODES = 600       # how many practice runs the robot gets
ALPHA = 0.5          # learning speed
GAMMA = 0.95         # how much it cares about future rewards
MAX_STEPS = 200      # give up on a run after this many moves


def find(symbol):
    for r in range(ROWS):
        for c in range(COLS):
            if MAZE[r][c] == symbol:
                return (r, c)


START, GOAL = find("S"), find("G")


def move(state, action):
    """Return (new_state, reward, done) after taking an action."""
    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or MAZE[nr][nc] == "#":
        return state, WALL_HIT, False          # bumped, stays in place
    if (nr, nc) == GOAL:
        return (nr, nc), GOAL_REWARD, True
    return (nr, nc), STEP_COST, False


def train():
    q = {(r, c): [0.0] * 4 for r in range(ROWS) for c in range(COLS)}
    steps_log = []
    for ep in range(EPISODES):
        epsilon = max(0.05, 1.0 - ep / (EPISODES * 0.7))  # explore early, exploit later
        state, steps = START, 0
        for steps in range(1, MAX_STEPS + 1):
            if random.random() < epsilon:
                action = random.randrange(4)               # explore
            else:
                best = max(q[state])
                action = random.choice([i for i, v in enumerate(q[state]) if v == best])
            new_state, reward, done = move(state, action)
            q[state][action] += ALPHA * (reward + GAMMA * max(q[new_state]) - q[state][action])
            state = new_state
            if done:
                break
        steps_log.append(steps)
    return q, steps_log


def random_robot_steps(trials=200):
    """How long does a robot with NO learning take? (for comparison)"""
    total = 0
    for _ in range(trials):
        state = START
        for steps in range(1, MAX_STEPS + 1):
            state, _, done = move(state, random.randrange(4))
            if done:
                break
        total += steps
    return total / trials


def best_path(q):
    path, state = [START], START
    for _ in range(ROWS * COLS):
        action = q[state].index(max(q[state]))
        state, _, done = move(state, action)
        path.append(state)
        if done:
            return path
    return path


def show_maze(path=None):
    cells = set(path or [])
    for r in range(ROWS):
        line = ""
        for c in range(COLS):
            ch = MAZE[r][c]
            if (r, c) in cells and ch == ".":
                ch = "*"
            line += ch + " "
        print("   " + line)


def show_learning_curve(steps_log, chunk=50):
    print("\nAverage steps per practice run (shorter bar = smarter robot):")
    for i in range(0, len(steps_log), chunk):
        block = steps_log[i:i + chunk]
        avg = sum(block) / len(block)
        print(f"  Runs {i + 1:>3}-{i + len(block):<3} | {'#' * int(avg / 4):<50} {avg:5.1f}")


if __name__ == "__main__":
    random.seed()
    print("=== RoboLearn: a robot that teaches itself ===\n")
    print("The maze:")
    show_maze()

    print(f"\nA robot with no learning needs about {random_robot_steps():.0f} steps "
          f"(capped at {MAX_STEPS}) to find the goal by luck.")
    print(f"Now the robot practices {EPISODES} times and learns from rewards...")

    q, log = train()
    show_learning_curve(log)

    path = best_path(q)
    print(f"\nLearned route ({len(path) - 1} steps):")
    show_maze(path)
    print("\nThe robot was never told the route. It learned it from rewards and penalties.")
