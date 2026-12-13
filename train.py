"""
Train a Q-learning agent to control the signal and compare it with
a fixed-timer controller and a simple 'longest queue first' rule.

Run:  python train.py
Outputs (results/): q_table.npy, training_curve.png, comparison.png, results.md
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from traffic_env import TrafficEnv, MIN_GREEN_STEPS

EPISODES = 3000
ALPHA, GAMMA = 0.1, 0.95
EPS_START, EPS_END = 1.0, 0.02
EVAL_EPISODES = 100
FIXED_GREEN_STEPS = 6          # fixed timer: 30 s per phase
os.makedirs("results", exist_ok=True)


def train():
    env = TrafficEnv(seed=0)
    rng = np.random.default_rng(1)
    Q = np.zeros((env.n_states, env.n_actions))
    rewards = []
    for ep in range(EPISODES):
        eps = max(EPS_END, EPS_START * (1 - ep / (EPISODES * 0.8)))
        s, done, total = env.reset(), False, 0.0
        while not done:
            a = rng.integers(env.n_actions) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            Q[s, a] += ALPHA * (r + GAMMA * np.max(Q[s2]) * (not done) - Q[s, a])
            s, total = s2, total + r
        rewards.append(total)
    return Q, rewards


def run_policy(policy, episodes=EVAL_EPISODES):
    waits, queues = [], []
    for i in range(episodes):
        env = TrafficEnv(seed=10_000 + i)          # same seeds for every policy
        s, done = env.reset(), False
        while not done:
            s, _, done = env.step(policy(env, s))
        waits.append(env.avg_wait_seconds())
        queues.append(env.avg_queue())
    return np.mean(waits), np.mean(queues)


def main():
    Q, rewards = train()
    np.save("results/q_table.npy", Q)

    policies = {
        "Fixed timer (30s)": lambda env, s: int(env.steps_in_phase >= FIXED_GREEN_STEPS),
        "Longest queue first": lambda env, s: int(
            env.steps_in_phase >= MIN_GREEN_STEPS and env.q[1 - env.phase] > env.q[env.phase] + 2),
        "Q-learning agent": lambda env, s: int(np.argmax(Q[s])),
    }
    results = {name: run_policy(p) for name, p in policies.items()}

    # --- training curve
    k = 50
    smooth = np.convolve(rewards, np.ones(k) / k, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(smooth, color="#1f77b4")
    plt.title("Q-learning training curve (50-episode moving average)")
    plt.xlabel("Episode"); plt.ylabel("Total reward")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/training_curve.png", dpi=150); plt.close()

    # --- comparison chart
    names = list(results)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#999999", "#ff7f0e", "#2ca02c"]
    ax[0].bar(names, [results[n][0] for n in names], color=colors)
    ax[0].set_title("Avg waiting time per vehicle (s)")
    ax[1].bar(names, [results[n][1] for n in names], color=colors)
    ax[1].set_title("Avg queue length per direction")
    for a in ax:
        a.tick_params(axis="x", rotation=15)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig("results/comparison.png", dpi=150); plt.close()

    # --- results table
    base = results["Fixed timer (30s)"][0]
    lines = ["| Controller | Avg wait (s) | Avg queue | Wait vs fixed |",
             "|---|---|---|---|"]
    for n in names:
        w, q = results[n]
        lines.append(f"| {n} | {w:.1f} | {q:.1f} | {(w / base - 1) * 100:+.1f}% |")
    table = "\n".join(lines)
    open("results/results.md", "w").write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
