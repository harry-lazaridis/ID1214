# How the code works

This file explains every part of the project: what each file does, why it is
written that way, and how to run it. Read it top to bottom once, then use it
as a reference.

**Contents**
1. [The big picture](#1-the-big-picture)
2. [Setup](#2-setup)
3. [Running things (quick start)](#3-running-things-quick-start)
4. [`envs.py`: the shared environment](#4-envspy-the-shared-environment)
5. [`train_neat.py` and `neat-config.txt`](#5-train_neatpy-and-neat-configtxt)
6. [`train_ppo.py`](#6-train_ppopy)
7. [`evaluate.py`](#7-evaluatepy)
8. [`watch.py`](#8-watchpy)
9. [`plot_results.py`](#9-plot_resultspy)
10. [`run_all.sh` and how long things take](#10-run_allsh-and-how-long-things-take)
11. [Output files](#11-output-files)
12. [Design decisions to mention in the report](#12-design-decisions-to-mention-in-the-report)
13. [Things to check or change](#13-things-to-check-or-change)

---

## 1. The big picture

We compare two ways of learning to play Super Mario Bros level 1-1:

| Configuration | Learning method | What the agent sees | Network |
|---|---|---|---|
| **NEAT + tiles** | neuroevolution (neat-python) | 13x13 tile grid from RAM (169 numbers) | small evolved network, starts as 169 → 7 |
| **PPO + tiles** | reinforcement learning (stable-baselines3) | the same 169 numbers | MLP, two hidden layers of 64 |
| **PPO + pixels** | reinforcement learning (stable-baselines3) | 84x84 grayscale image, 4 frames stacked | CNN (the "Nature DQN" CNN) |

PPO + tiles is the bridge between the other two. Compared with NEAT, it changes
only the *learning method*, since the input is the same. Compared with PPO +
pixels, it changes only the *input*, since the method is the same. That lets
the report separate "which algorithm is better" from "which input is better".

Everything else is identical, and all of it lives in one class (`MarioBase` in
`envs.py`), so the agents *cannot* accidentally get different rules.

```
                    ┌──────────────────────────────────────────────┐
                    │ MarioBase (envs.py)                          │
                    │  level, 7 actions, frame skip 4, env reward, │
                    │  ends on death / flag / 150 steps stuck,     │
                    │  sticky actions (evaluation only)            │
                    └───────────────┬──────────────────────────────┘
                     ┌──────────────┴──────────────┐
               MarioTiles                      MarioPixels
             169 tile values                 84x84 grayscale
              │            │                        │
       train_neat.py   train_ppo.py --obs tiles   train_ppo.py --obs pixels
              │            │                        │   (+ 4-frame stack)
              └────────────┴──────── results/ ──────┘
                                       │
                    evaluate.py (sticky 0.25, 1-1 and 1-2) → eval.csv
                    plot_results.py → learning_curves.png, eval_bars.png
                    watch.py → window or .mp4
```

## 2. Setup

The `venv/` folder already has everything. If you set up a new machine:

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install pyglet==1.5.31
```

The second line is a separate step on purpose. `nes_py 9.0.1` says it needs
`pyglet<=1.5.21`, but 1.5.21 does not work on Windows with Python 3.13+, and
1.5.31 works fine everywhere (tested on Linux too). If pyglet 1.5.31 were in
`requirements.txt`, pip would refuse to install anything because of the
version conflict. Installed afterwards, pip only prints a warning, which you
can ignore.

The versions in `requirements.txt` are the ones we tested with (Python 3.14).
The important ones:

- `gym_super_mario_bros 9.1` and `nes_py 9.0` work directly with `gymnasium 1.4`
  and `numpy 2`. The old advice to pin `gym==0.26.2` and `numpy<2` does not
  apply to these versions.
- `neat-python 2.0`. This version refuses to start unless *every* setting is
  written in the config file, which is why `configs/neat-config.txt` is long.
- `stable-baselines3 2.9` with `torch 2.15`. The GPU is used for the CNN.

## 3. Running things (quick start)

Always run from the `src/` folder:

```bash
cd src
source ../venv/bin/activate

# check that the tile grid matches the screen (saves tiles_check_*.png)
python envs.py

# train one run of each configuration (5M frames is the default budget)
python train_neat.py --seed 0
python train_ppo.py --obs tiles  --seed 0
python train_ppo.py --obs pixels --seed 0

# watch a trained agent
python watch.py ../results/neat_tiles/seed0
python watch.py ../results/ppo_pixels/seed0 --level 1-2 --sticky 0.25
python watch.py ../results/neat_tiles/seed0 --video neat.mp4 --grid   # save a video

# evaluate everything that has been trained, then plot
python evaluate.py
python plot_results.py

# or do the full experiment (3 configs x 3 seeds + evaluate + plot) in one go
bash run_all.sh
```

For a quick demo, use a small budget, e.g. `--frames 1000000`. Every script has
`--help`.

## 4. `envs.py`: the shared environment

### 4.1 What happens in one `step`

The agent picks one of 7 actions (`SIMPLE_MOVEMENT`):

| index | buttons |
|---|---|
| 0 | nothing |
| 1 | right |
| 2 | right + A (jump) |
| 3 | right + B (run) |
| 4 | right + A + B |
| 5 | A |
| 6 | left |

`MarioBase.step(action)` then:

1. **Repeats the action for 4 emulator frames (frame skip 4).** The game runs
   at 60 frames per second, so deciding every frame is pointless and 4x
   slower. The rewards of the 4 frames are summed.
2. **Sticky actions** (only when `sticky_prob > 0`, which we use only during
   evaluation). Before each frame, with probability `sticky_prob` the
   *previous* frame's action is used instead of the new one. This is the
   standard trick from the Atari benchmark (Machado et al., 2018) to make a
   deterministic game random. Without it, an agent could memorise one exact
   button sequence that only works when nothing ever changes.
3. **Stops early** if Mario dies or reaches the flag. For a single level the
   Mario env already sets `terminated=True` in both cases.
4. **Checks progress.** If Mario has not passed his furthest `x` for 150 agent
   steps (600 frames, 10 s of game time), the episode is cut off with
   `truncated=True`. Without this, an agent stuck in front of a pipe would keep
   going until the 400 s game timer runs out, which wastes a lot of frames.
   This matters most for NEAT, which plays 150 episodes per generation.
5. **Reports `info["frames"]`**, the number of emulator frames this step used
   (4, or fewer if the episode ended mid-skip). Both training scripts add these
   up to enforce the frame budget.

### 4.2 The reward

We use the env's built-in reward without changing it. In this version of
gym_super_mario_bros it is the sum of:

| part | value |
|---|---|
| progress | how many pixels Mario moved right (negative if left) |
| time | −1 each time the in-game clock ticks down |
| score | in-game score increase / 100 |
| coins | +5 per coin |
| powerup | +5 per power-up level gained (−5 lost) |
| completion | +50 for reaching the flag |
| death | −25 when Mario dies |

So the reward is dominated by "go right", plus a bonus for the flag and a
penalty for dying. A full run of 1-1 gives roughly 3000+.

### 4.3 The tile observation (`MarioTiles`)

The game keeps the level in RAM, which is much easier for a small network to
use than pixels. `tile_grid(ram)` builds a 13x13 grid with Mario in the
middle:

- **Blocks:** RAM `0x500`–`0x69F` holds the level as 2 "pages", each 13 rows ×
  16 columns, one byte per 16×16-pixel tile (0 = empty). The pages are a ring
  buffer: level column `c` is stored in page `(c // 16) % 2`, column `c % 16`.
  Any non-zero byte becomes **1**.
- **Enemies:** up to 5 at a time. Slot `i` is in use if `ram[0x0F+i] != 0`, its
  position is `x = ram[0x6E+i]*256 + ram[0x87+i]`, `y = ram[0xCF+i]`. The
  enemy's cell becomes **−1**.
- **Everything else is 0.** Cells above or below the level stay 0.

Converting a position in pixels to a tile:

```
column = (x + 8) // 16      x + 8 is the centre of the 16 px wide sprite
row    = (y - 8) // 16
```

The row formula needs explaining. The sprite is drawn 16 px *below* the y
stored in RAM, and tile row 0 starts at screen y = 32 (the score bar is above
it). The sprite's centre is therefore at `y + 16 + 8 − 32 = y − 8`. We checked
this against screenshots. The formula from the old prototype notes,
`(y − 16) // 16`, is right while Mario stands on the ground, but in the middle
of a jump it puts him one row too high.

**Why the RAM values are cast with `int()`:** the RAM is a `uint8` numpy
array, so `ram[0x6D] * 256` overflows (numpy 2 raises an error). Converting
to a Python `int` first avoids that.

**How to check the grid:** run `python envs.py`. Mario walks right and the
script saves `tiles_check_*.png` with the grid drawn on top: green = block,
red = enemy, cyan = Mario's cell. It also prints the grid as text (`B` / `E` /
`.`). `python watch.py <run> --video x.mp4 --grid` does the same for a whole
episode.

### 4.4 The pixel observation (`MarioPixels`)

The 240×256 colour frame is converted to grayscale and shrunk to 84×84, the
standard size from the DQN/Atari papers. One frame alone doesn't show which
way things are moving, so PPO gets the last **4 frames stacked**. That
stacking is done in `train_ppo.py` with stable-baselines3's `VecFrameStack`,
not in the env.

## 5. `train_neat.py` and `neat-config.txt`

### 5.1 What NEAT does

NEAT (NeuroEvolution of Augmenting Topologies, Stanley & Miikkulainen 2002)
evolves neural networks with a genetic algorithm. Each **genome** describes
one network: its nodes and its weighted connections. In every **generation**:

1. Every genome is turned into a network and plays one episode. Its
   **fitness** is the summed env reward of that episode, the same number PPO
   tries to maximise.
2. Genomes are grouped into **species** by how similar their structure and
   weights are. Genomes mainly compete inside their species, which protects
   new structures that are not yet good.
3. The best genomes of each species have children, made by crossover and
   mutation (change weights, add or remove connections, add or remove hidden
   nodes). The 2 best of each species are copied unchanged (elitism).

The network gets the 169 tile values and has 7 outputs, one per action. We
press the action with the **largest output** (`neat_action`).

### 5.2 The loop in the code

- `pop.run(evaluate_generation, 1)` runs one generation. We call it again and
  again until the **frame budget** is used up. The budget counts frames from
  every genome in every generation, so NEAT and PPO are compared on how much
  game they were allowed to play.
- Genomes are played **in parallel** with `multiprocessing.Pool`, one process
  per CPU core. Each worker creates its env once in `_init_worker`, because
  loading the ROM for every genome would be slow.
- `play_genome` returns `(fitness, frames, x)`. We use our own pool rather
  than neat-python's `ParallelEvaluator` because that one can only return the
  fitness, and we also need the frame count.
- Training uses no sticky actions, so the game is deterministic and a genome
  gets the same fitness every time it is played.

### 5.3 The config file (`configs/neat-config.txt`)

The settings that matter most:

| setting | value | why |
|---|---|---|
| `pop_size` | 150 | the usual NEAT population size |
| `initial_connection` | `full_direct` | every input connected to every output, no hidden nodes. In the prototype, starting with one random connection gave ~100 species and crashed |
| `compatibility_threshold` | 1.5 | gave 4–6 species in the prototype (1.3 → 20–25, 2.0 → 1–2) |
| `conn_add_prob` / `node_add_prob` | 0.3 / 0.1 | how often new structure is tried |
| `weight_mutate_rate` / `power` | 0.8 / 0.5 | most children get slightly changed weights |
| `max_stagnation` | 15 | a species that has not improved for 15 generations is removed |
| `elitism` | 2 | the 2 best per species survive unchanged |
| `no_fitness_termination` | True | we stop on the frame budget, not on reaching a fitness value |

The `response_*` and `time_constant_*` settings are all fixed and unused, but
neat-python 2.0 still requires them in the file.

## 6. `train_ppo.py`

### 6.1 What PPO does

PPO (Proximal Policy Optimization, Schulman et al. 2017) is a policy-gradient
reinforcement learning method. It trains one network with two heads:

- the **policy**, which gives a probability for each of the 7 actions, and
- the **value**, which estimates how much reward will follow from here.

It plays for a while (`n_steps` × `n_envs` = 512 × 8 = 4096 steps), computes
for each step whether things went better or worse than the value head expected
(the *advantage*, using GAE), and then moves the policy towards the actions that
went better. The *clip* keeps each update small so learning stays stable.

### 6.2 The code

- `make_vec_env(..., vec_env_cls=SubprocVecEnv)` runs **8 copies of the env
  in 8 processes**, so data is collected in parallel. It also wraps each env
  in a `Monitor`, which records each episode's total reward.
- `--obs pixels`: `VecFrameStack(n_stack=4)` + `CnnPolicy` (on the GPU).
  `--obs tiles`: no frame stack, the same input as NEAT, + `MlpPolicy` (on the
  CPU, since a small MLP isn't faster on the GPU).
- `VecNormalize(norm_obs=False, norm_reward=True)` divides the rewards by a
  running estimate of their spread *before the optimiser sees them*. The env
  reward is in the hundreds, and the value network learns badly on numbers
  that large. This doesn't change which behaviour is best (the reward is
  scaled, not changed), and the rewards we *log* come from the `Monitor`, so
  they are the raw env reward, exactly like NEAT's fitness.
- `FrameBudget` is a callback that runs after every step. It adds up
  `info["frames"]`, writes a row to `progress.csv` whenever an episode ends,
  and stops training when the budget is reached. `total_timesteps` passed to
  `learn()` is only an upper limit.

### 6.3 Hyperparameters

The same for both observations, so the only difference is the input and
network:

| setting | value | meaning |
|---|---|---|
| `n_steps` | 512 | steps per env before each update |
| `batch_size` | 256 | minibatch size in the update |
| `n_epochs` | 4 | passes over the collected data per update |
| `learning_rate` | 2.5e-4 | Adam step size |
| `gamma` | 0.99 | discount: how much future reward counts |
| `gae_lambda` | 0.95 | GAE smoothing of the advantage |
| `clip_range` | 0.1 | max change of the policy per update |
| `ent_coef` | 0.01 | small bonus for keeping the policy random (exploration) |

These are the usual Atari settings for PPO.

## 7. `evaluate.py`

Finds every trained run in `results/` and plays it with sticky actions
(`--sticky 0.25`), `--episodes 20` per level, on **1-1** (the training level)
and **1-2** (never seen during training).

- The `Agent` class hides the difference between a NEAT genome (`best.pkl`)
  and a PPO model (`model.zip`). For PPO + pixels it rebuilds the 4-frame
  stack the same way `VecFrameStack` does during training: zeros at the start,
  newest frame last.
- PPO uses `deterministic=True`, so it always picks the most likely action.
  NEAT's argmax is deterministic too. The randomness in evaluation comes only
  from the sticky actions.
- Episode `k` is seeded with `k`, so every agent gets the same sticky-action
  random numbers and the results can be reproduced.
- **Statistics:** for each seed we first average its 20 episodes. Then we
  report the **mean and std of those 3 per-seed averages**. The std therefore
  shows how much the result depends on the training seed, which is what the
  research design asks for.

`results/eval.csv` has one row per episode (config, seed, level, episode,
reward, x_pos, flag), so you can compute anything else later.

## 8. `watch.py`

Shows one trained agent playing in a window (`render_mode="human"`) at roughly
real speed. Options: `--level 1-2`, `--sticky 0.25`, `--episodes 3`.
`--video file.mp4` saves a video instead (handy for the presentation), and
`--grid` draws the tile grid on the video so you can show what NEAT "sees".

## 9. `plot_results.py`

- **`learning_curves.png`**: episode reward vs emulator frames, one colour per
  configuration, mean over seeds with a ±1 std band. For PPO we plot a rolling
  mean over 100 training episodes. For NEAT we plot both the *mean* fitness of
  each generation (solid) and the *best* genome of each generation (dashed). Be
  careful when comparing these lines: NEAT's best is the maximum over 150
  tries, while PPO's line is an average. The fair comparison is the evaluation
  plot.
- **`eval_bars.png`**: evaluation reward on 1-1 and 1-2 per configuration,
  error bars = std over seeds.

Both are also saved as PDF, which looks sharper in LaTeX:
`\includegraphics{learning_curves.pdf}`.

## 10. `run_all.sh` and how long things take

`bash run_all.sh [frames]` trains 3 seeds × 3 configurations, then runs
`evaluate.py` and `plot_results.py`.

Measured on this machine (8 CPU cores):

- The emulator runs at about **750 frames/s per core**. That is the C++
  emulator itself; our Python code is a tiny part of the time.
- NEAT (8 workers): about 6000 frames/s, so **5M frames ≈ 15 min**.
- PPO (8 envs, plus the network updates): about 2500 frames/s, so **5M frames
  ≈ 35 min**.
- The full experiment at 5M frames per run takes about **4–5 hours**.

5M frames is enough to see learning, but probably not enough for PPO + pixels
to finish the level. Papers usually use 10M+. Choose the budget from the time
you have, and use the **same** budget for every configuration.

## 11. Output files

```
results/
  neat_tiles/seed0/progress.csv   generation, frames, best_fitness, mean_fitness,
                                  best_x, species, best_nodes, best_connections
  neat_tiles/seed0/best.pkl       best genome found (pickle)
  ppo_tiles/seed0/progress.csv    frames, reward, x_pos, flag (one row per episode)
  ppo_tiles/seed0/model.zip       trained PPO model
  ppo_pixels/seed0/...            same as ppo_tiles
  eval.csv                        one row per evaluation episode
  learning_curves.png/.pdf
  eval_bars.png/.pdf
```

`results/` is in `.gitignore`. Copy the plots you want into the report
yourselves.

## 12. Design decisions to mention in the report

- **Same budget in emulator frames**, not in "episodes" or "updates". NEAT
  counts frames from all genomes, so evolution's population cost is included.
- **Same reward** for both: NEAT's fitness is the episode's summed env reward.
- **Same input for NEAT and PPO + tiles**, so the method comparison is fair.
- **Sticky actions only in evaluation.** During training the game is
  deterministic. At test time it is not, which shows whether an agent learned
  to *react* or just memorised a sequence. In our first tiny test run, a NEAT
  genome that scored 1304 without sticky actions scored only 433 with them.
- **Unseen level 1-2** tests generalisation. The tile input should help here,
  since 1-2 looks very different in pixels (underground, other colours) but
  similar in tiles.
- **Stall limit of 150 steps** ends hopeless episodes. It is the same for all
  configurations.
- **Reward scaling (VecNormalize) for PPO** only changes the size of the
  numbers inside the optimiser, not the goal.

## 13. Things to check or change

- **Look at the tile grid yourselves** on a few screenshots (`python envs.py`,
  `watch.py --grid`), especially on 1-2 and with pipes and enemies close by.
  Some non-zero tiles are not solid (e.g. coins). They are counted as blocks
  for now.
- **Number of NEAT species:** watch the `species` column in the printout. If it
  is far from 4–6, adjust `compatibility_threshold`.
- **If PPO doesn't learn:** try a larger budget first, then `ent_coef` or
  `learning_rate`. Change them for both PPO configurations at the same time.
- **Python 3.14** starts `multiprocessing` workers with *forkserver* by
  default. That's why the worker function must live at the top level of the
  file and the script needs `if __name__ == "__main__":`.
