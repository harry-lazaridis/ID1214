"""
Plot learning curves (and evaluation results if evaluate.py has been run).

    python plot_results.py

Learning curves: episode reward vs emulator frames, all configurations in one
plot. Each line is the mean over seeds, the shaded band is +- 1 std.
  - PPO: rolling mean of the training episodes' rewards
  - NEAT: the mean fitness of each generation (solid) and the best genome
    of each generation (dashed). NEAT's "best" is the max over 150 genomes,
    so it is not directly comparable to PPO's average, which is why both
    NEAT lines are shown.

Writes results/learning_curves.png and results/eval_bars.png (as PNG for the
report; use the PDF versions for sharp figures in LaTeX).
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# One fixed colour per configuration (categorical palette, slots 1-3)
COLORS = {"neat_tiles": "#2a78d6", "ppo_tiles": "#eb6834", "ppo_pixels": "#1baf7a"}
LABELS = {"neat_tiles": "NEAT + tiles", "ppo_tiles": "PPO + tiles",
          "ppo_pixels": "PPO + pixels"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else None


def rolling_mean(y, window=100):
    """Mean of the last `window` values at every point (smooths noisy episodes)."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.empty(len(y))
    for i in range(len(y)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def mean_std_over_seeds(curves, grid):
    """Put every seed's curve on the same x grid, then mean and std over seeds."""
    ys = np.array([np.interp(grid, x, y) for x, y in curves])
    return ys.mean(axis=0), ys.std(axis=0)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_learning_curves():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for config in COLORS:
        runs = sorted((RESULTS / config).glob("seed*/progress.csv"))
        lines = []  # (key, linestyle, label)
        if config == "neat_tiles":
            lines = [("mean_fitness", "-", "mean of generation"),
                     ("best_fitness", "--", "best of generation")]
        else:
            lines = [("reward", "-", None)]
        data = [d for d in (read_csv(p) for p in runs) if d is not None]
        if not data:
            continue
        # only plot the frame range where every seed has data
        start = max(d["frames"][0] for d in data)
        end = min(d["frames"][-1] for d in data)
        grid = np.linspace(start, end, 300)
        for key, ls, extra in lines:
            curves = []
            for d in data:
                y = d[key] if config == "neat_tiles" else rolling_mean(d[key])
                curves.append((d["frames"], y))
            mean, std = mean_std_over_seeds(curves, grid)
            label = f"{LABELS[config]}" + (f" ({extra})" if extra else "") + f", n={len(data)}"
            ax.plot(grid / 1e6, mean, ls, color=COLORS[config], linewidth=2, label=label)
            ax.fill_between(grid / 1e6, mean - std, mean + std, color=COLORS[config], alpha=0.15,
                            linewidth=0)
    style(ax)
    ax.set_xlabel("emulator frames (millions)", color=TEXT)
    ax.set_ylabel("episode reward", color=TEXT)
    ax.set_title("Learning curves on 1-1 (mean ± std over seeds)", color=TEXT, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"learning_curves.{ext}", dpi=150)
    print("wrote", RESULTS / "learning_curves.png")


def plot_eval():
    path = RESULTS / "eval.csv"
    if not path.exists():
        print("no eval.csv yet, run evaluate.py first to get the evaluation plot")
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    levels = sorted({r["level"] for r in rows})
    configs = [c for c in COLORS if any(r["config"] == c for r in rows)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(configs)
    for i, config in enumerate(configs):
        means, stds = [], []
        for level in levels:
            seeds = sorted({r["seed"] for r in rows if r["config"] == config})
            per_seed = [np.mean([float(r["reward"]) for r in rows if r["config"] == config
                                 and r["level"] == level and r["seed"] == s]) for s in seeds]
            means.append(np.mean(per_seed))
            stds.append(np.std(per_seed))
        x = np.arange(len(levels)) + (i - (len(configs) - 1) / 2) * width
        ax.bar(x, means, width * 0.92, yerr=stds, color=COLORS[config], label=LABELS[config],
               error_kw=dict(ecolor=MUTED, capsize=3, linewidth=1))
        for xi, m in zip(x, means):  # value on top of each bar
            ax.text(xi, m, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    style(ax)
    ax.grid(False, axis="x")
    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels([f"{l} ({'trained' if l == '1-1' else 'unseen'})" for l in levels], color=TEXT)
    ax.set_ylabel("episode reward (sticky actions 0.25)", color=TEXT)
    ax.set_title("Evaluation: mean over seeds of each seed's mean, error bar = std",
                 color=TEXT, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"eval_bars.{ext}", dpi=150)
    print("wrote", RESULTS / "eval_bars.png")


if __name__ == "__main__":
    plot_learning_curves()
    plot_eval()
