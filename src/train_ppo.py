"""
Train PPO (stable-baselines3) on Mario.

    python train_ppo.py --obs pixels --seed 0 --frames 5000000   # CnnPolicy
    python train_ppo.py --obs tiles  --seed 0 --frames 5000000   # MlpPolicy

  pixels: 84x84 grayscale, 4 frames stacked, convolutional network (CnnPolicy)
  tiles : the same 169 tile values NEAT sees, no frame stack, small MLP

Training stops when the emulator frame budget is used up (same budget as NEAT).

Output in results/ppo_<obs>/seed<N>/:
    progress.csv  one row per finished episode (frames so far, reward, x)
    model.zip     the trained agent (used by evaluate.py and watch.py)
"""

import argparse
import csv
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import (SubprocVecEnv, VecFrameStack,
                                              VecNormalize)

from envs import make_env

ROOT = Path(__file__).resolve().parent.parent


class FrameBudget(BaseCallback):
    """
    Counts emulator frames, logs every finished episode to a CSV file and
    stops training when the frame budget is reached.
    """

    def __init__(self, budget, csv_path):
        super().__init__()
        self.budget = budget
        self.frames = 0
        self.file = open(csv_path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["frames", "reward", "x_pos", "flag"])

    def _on_step(self):
        # self.locals["infos"] has one info dict per parallel env for this step
        for info in self.locals["infos"]:
            self.frames += info["frames"]
            if "episode" in info:  # added by the Monitor wrapper at episode end
                self.writer.writerow([self.frames, round(info["episode"]["r"], 1),
                                      info["x_pos"], int(info["flag_get"])])
        self.logger.record("mario/frames", self.frames)
        return self.frames < self.budget  # returning False stops training

    def _on_training_end(self):
        self.file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", choices=["pixels", "tiles"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=5_000_000,
                        help="emulator frame budget")
    parser.add_argument("--n-envs", type=int, default=8,
                        help="parallel environments (one process each)")
    args = parser.parse_args()

    out = ROOT / "results" / f"ppo_{args.obs}" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    # n_envs copies of the env, each in its own process. make_vec_env also
    # wraps each env in a Monitor, which records episode reward and length.
    env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(obs=args.obs, level="1-1", sticky_prob=0.0))
    if args.obs == "pixels":
        env = VecFrameStack(env, n_stack=4)  # obs becomes 84x84x4
    # Scale rewards for the optimiser only (the env reward is in the hundreds).
    # The logged episode rewards above come from the Monitor and stay raw.
    env = VecNormalize(env, norm_obs=False, norm_reward=True)

    model = PPO(
        "CnnPolicy" if args.obs == "pixels" else "MlpPolicy",
        env,
        n_steps=512,          # steps per env before each update (512*8 = 4096)
        batch_size=256,
        n_epochs=4,
        learning_rate=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,        # small bonus for exploring
        seed=args.seed,
        device="auto" if args.obs == "pixels" else "cpu",  # GPU only helps the CNN
        verbose=1,
    )
    # total_timesteps is just an upper limit, FrameBudget stops training earlier
    model.learn(total_timesteps=args.frames, callback=FrameBudget(args.frames, out / "progress.csv"))
    model.save(out / "model.zip")
    env.close()
    print(f"done, saved to {out}")


if __name__ == "__main__":
    main()
