"""
Watch a trained agent play in a window.

    python watch.py ../results/neat_tiles/seed0
    python watch.py ../results/ppo_pixels/seed0 --level 1-2 --sticky 0.25
    python watch.py ../results/ppo_tiles/seed0 --episodes 3

Add --video out.mp4 to save a video instead of opening a window
(useful for the presentation, or if no window can be opened).
"""

import argparse
import time

import cv2

from envs import draw_grid, make_env
from evaluate import Agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="folder with best.pkl (NEAT) or model.zip (PPO)")
    parser.add_argument("--level", default="1-1")
    parser.add_argument("--sticky", type=float, default=0.0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--video", help="save to this .mp4 file instead of a window")
    parser.add_argument("--grid", action="store_true",
                        help="draw the tile grid on the video (what NEAT sees)")
    args = parser.parse_args()

    agent = Agent(args.run)
    env = make_env(agent.obs, level=args.level, sticky_prob=args.sticky,
                   render_mode=None if args.video else "human")
    video = None
    if args.video:  # one video frame per agent step; 15 fps = real game speed
        video = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (512, 480))

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        agent.reset(obs)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            total += reward
            if video:
                frame = env.nes.screen.copy()
                img = draw_grid(frame, env.nes.ram) if args.grid else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                video.write(cv2.resize(img, (512, 480), interpolation=cv2.INTER_NEAREST))
            else:
                env.render()
                time.sleep(1 / 15)  # one agent step = 4 frames, so 15 steps/s = real speed
            if terminated or truncated:
                break
        end = "reached the flag!" if info["flag_get"] else ("died" if terminated else "stuck (no progress)")
        print(f"episode {ep}: reward {total:.1f}, x {env.best_x}, {end}")

    if video:
        video.release()
        print("saved", args.video)
    env.close()


if __name__ == "__main__":
    main()
