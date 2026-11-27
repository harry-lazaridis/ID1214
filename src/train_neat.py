"""
Train NEAT on the 13x13 tile grid.

    python train_neat.py --seed 0 --frames 5000000

Each generation, every genome plays one episode of 1-1 (no sticky actions).
Its fitness is the summed env reward of that episode, the same signal PPO gets.
The frame budget counts emulator frames summed over all genomes in all
generations, so it is directly comparable to PPO's budget.

Output in results/neat_tiles/seed<N>/:
    progress.csv  one row per generation (frames so far, best/mean fitness, ...)
    best.pkl      the best genome found (used by evaluate.py and watch.py)
"""

import argparse
import csv
import multiprocessing as mp
import pickle
from pathlib import Path

import neat
import numpy as np

from envs import make_env

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "neat-config.txt"


def load_config():
    return neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                       neat.DefaultSpeciesSet, neat.DefaultStagnation,
                       str(CONFIG_PATH))


def neat_action(net, obs):
    """The network has one output per action; press the largest one."""
    return int(np.argmax(net.activate(obs)))


# --- worker processes -------------------------------------------------------
# Creating an env loads the ROM, so each worker process makes ONE env when it
# starts and reuses it for every genome it is given.
_env = None


def _init_worker():
    global _env
    _env = make_env("tiles", level="1-1", sticky_prob=0.0)


def play_genome(genome, config):
    """Play one episode. Returns (fitness, emulator frames used, furthest x)."""
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    obs, info = _env.reset(seed=0)
    fitness, frames = 0.0, 0
    while True:
        obs, reward, terminated, truncated, info = _env.step(neat_action(net, obs))
        fitness += reward
        frames += info["frames"]
        if terminated or truncated:
            return fitness, frames, info["x_pos"]


# --- main loop ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=5_000_000,
                        help="emulator frame budget, summed over all genomes")
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    args = parser.parse_args()

    out = ROOT / "results" / "neat_tiles" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    config = load_config()
    pop = neat.Population(config, seed=args.seed)  # seeds NEAT's random numbers
    pool = mp.Pool(args.workers, initializer=_init_worker)

    total_frames = 0
    best_ever = None
    log = open(out / "progress.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["generation", "frames", "best_fitness", "mean_fitness",
                     "best_x", "species", "best_nodes", "best_connections"])

    def evaluate_generation(genomes, config):
        """neat-python calls this once per generation with all genomes."""
        nonlocal total_frames, best_ever
        jobs = [(g, config) for _, g in genomes]
        results = pool.starmap(play_genome, jobs)  # run genomes in parallel

        for (_, genome), (fitness, frames, x) in zip(genomes, results):
            genome.fitness = fitness
            genome.best_x = x
            total_frames += frames

        best = max((g for _, g in genomes), key=lambda g: g.fitness)
        if best_ever is None or best.fitness > best_ever.fitness:
            best_ever = best
            with open(out / "best.pkl", "wb") as f:
                pickle.dump(best_ever, f)

        fits = [g.fitness for _, g in genomes]
        n_nodes = len(best.nodes)
        n_conns = sum(c.enabled for c in best.connections.values())
        writer.writerow([pop.generation, total_frames, round(best.fitness, 1),
                         round(float(np.mean(fits)), 1), best.best_x,
                         len(pop.species.species), n_nodes, n_conns])
        log.flush()
        print(f"gen {pop.generation:3d} | frames {total_frames:>10,} | "
              f"best {best.fitness:7.1f} (x={best.best_x}) | "
              f"mean {np.mean(fits):6.1f} | species {len(pop.species.species)}")

    # Run one generation at a time until the frame budget is used up.
    while total_frames < args.frames:
        pop.run(evaluate_generation, 1)

    pool.close()
    log.close()
    print(f"done. best fitness {best_ever.fitness:.1f}, saved to {out}")


if __name__ == "__main__":
    main()
