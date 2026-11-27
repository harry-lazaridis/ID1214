"""
Evaluate every trained agent in results/ with sticky actions.

    python evaluate.py                 # all runs, 20 episodes per level
    python evaluate.py --episodes 5    # quicker

For each run (config + seed) and each level (1-1 = trained on, 1-2 = unseen)
we play N episodes with sticky_prob = 0.25. Sticky actions make the game
random, so an agent cannot just replay a memorised button sequence.

Writes results/eval.csv (one row per episode) and prints, per configuration
and level, the mean and std over seeds of each seed's mean result.
"""

import argparse
import csv
import pickle
from collections import deque
from pathlib import Path

import neat
import numpy as np

from envs import make_env

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CONFIGS = ["neat_tiles", "ppo_tiles", "ppo_pixels"]


class Agent:
    """Wraps a trained NEAT genome or PPO model behind one interface."""

    def __init__(self, run_dir):
        run_dir = Path(run_dir)
        self.config_name = run_dir.parent.name  # e.g. "ppo_pixels"
        self.obs = self.config_name.split("_")[1]  # "tiles" or "pixels"
        if self.config_name == "neat_tiles":
            from train_neat import load_config, neat_action
            with open(run_dir / "best.pkl", "rb") as f:
                genome = pickle.load(f)
            self.net = neat.nn.FeedForwardNetwork.create(genome, load_config())
            self._act = lambda obs: neat_action(self.net, obs)
        else:
            from stable_baselines3 import PPO
            self.model = PPO.load(run_dir / "model.zip", device="cpu")
            self._act = lambda obs: int(self.model.predict(obs, deterministic=True)[0])

    def reset(self, obs):
        # PPO + pixels was trained on 4 stacked frames. Rebuild that stack the
        # same way VecFrameStack does: zeros at the start, newest frame last.
        # act() appends each new frame, so after the first call the stack is
        # [0, 0, 0, first frame], exactly as during training.
        self.stack = deque([np.zeros_like(obs)] * 4, maxlen=4)

    def act(self, obs):
        if self.config_name == "ppo_pixels":
            self.stack.append(obs)
            obs = np.concatenate(self.stack, axis=-1)  # (84, 84, 4)
        return self._act(obs)


def play_episode(agent, env, seed):
    """Play one episode, return (reward, furthest x, reached flag)."""
    obs, info = env.reset(seed=seed)  # seed -> which sticky actions happen
    agent.reset(obs)
    total = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total += reward
        if terminated or truncated:
            return total, env.best_x, bool(info["flag_get"])


def find_runs():
    for config in CONFIGS:
        for run_dir in sorted((RESULTS / config).glob("seed*")):
            if (run_dir / "best.pkl").exists() or (run_dir / "model.zip").exists():
                yield run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--levels", nargs="+", default=["1-1", "1-2"])
    args = parser.parse_args()

    rows = []
    for run_dir in find_runs():
        agent = Agent(run_dir)
        for level in args.levels:
            env = make_env(agent.obs, level=level, sticky_prob=args.sticky)
            for ep in range(args.episodes):
                reward, x, flag = play_episode(agent, env, seed=ep)
                rows.append(dict(config=agent.config_name, seed=run_dir.name[4:],
                                 level=level, episode=ep, reward=round(reward, 1),
                                 x_pos=x, flag=int(flag)))
            env.close()
            mine = [r for r in rows if r["config"] == agent.config_name
                    and r["seed"] == run_dir.name[4:] and r["level"] == level]
            print(f"{agent.config_name:11s} {run_dir.name:6s} {level}: "
                  f"reward {np.mean([r['reward'] for r in mine]):7.1f}  "
                  f"x {np.mean([r['x_pos'] for r in mine]):6.0f}  "
                  f"flags {sum(r['flag'] for r in mine)}/{args.episodes}")

    if not rows:
        print("no trained runs found in", RESULTS)
        return
    with open(RESULTS / "eval.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary: first average over the episodes of each seed, then report the
    # mean and standard deviation of those per-seed averages.
    print("\nconfig      level  reward (mean ± std over seeds)   x_pos           flag rate")
    for config in CONFIGS:
        for level in args.levels:
            seeds = sorted({r["seed"] for r in rows if r["config"] == config})
            if not seeds:
                continue
            per_seed = {k: [np.mean([r[k] for r in rows if r["config"] == config
                                     and r["level"] == level and r["seed"] == s])
                            for s in seeds] for k in ("reward", "x_pos", "flag")}
            print(f"{config:11s} {level}   {np.mean(per_seed['reward']):7.1f} ± {np.std(per_seed['reward']):6.1f}"
                  f"   ({len(seeds)} seeds)     {np.mean(per_seed['x_pos']):6.0f} ± {np.std(per_seed['x_pos']):5.0f}"
                  f"   {np.mean(per_seed['flag']):.2f}")
    print("\nwrote", RESULTS / "eval.csv")


if __name__ == "__main__":
    main()
