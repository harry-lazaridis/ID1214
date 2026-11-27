"""
Shared Mario environments for NEAT and PPO.

MarioBase holds every rule both agents share (see CLAUDE.md):
  - one level, the 7 actions in SIMPLE_MOVEMENT
  - frame skip 4 (one agent action = 4 emulator frames)
  - the env's built-in reward, summed over the skipped frames
  - the episode ends on death, at the flag, or after `max_stall` agent
    steps without new progress to the right
  - optional sticky actions (used only for evaluation)

Only the observation differs, so the two subclasses below override `_observe`:
  - MarioTiles : 13x13 tile grid read from RAM, flattened to 169 values
  - MarioPixels: one 84x84 grayscale frame (the 4-frame stack is added by
                 stable-baselines3's VecFrameStack in train_ppo.py)

Run `python envs.py` to save a screenshot with the tile grid drawn on top,
so you can check that the grid matches the picture.
"""

import cv2
import gymnasium as gym
import numpy as np
import gym_super_mario_bros  # noqa: F401  (importing registers the Mario envs)
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

ACTIONS = SIMPLE_MOVEMENT  # 7 button combinations
GRID = 13  # the tile grid is GRID x GRID cells, Mario in the middle


class MarioBase(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, level="1-1", skip=4, sticky_prob=0.0, max_stall=150,
                 render_mode=None):
        super().__init__()
        env = gym.make(f"SuperMarioBros-{level}-v0", render_mode=render_mode)
        self.env = JoypadSpace(env, ACTIONS)
        self.nes = env.unwrapped  # the emulator itself, it has the .ram array
        self.skip = skip
        self.sticky_prob = sticky_prob
        self.max_stall = max_stall
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def _observe(self, frame):
        """Turn the emulator state into an observation. Subclasses decide."""
        raise NotImplementedError

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random (used for sticky actions)
        frame, info = self.env.reset()
        self.prev_action = 0  # action 0 is NOOP
        self.best_x = info["x_pos"]
        self.stall = 0
        return self._observe(frame), info

    def step(self, action):
        total_reward = 0.0
        frames = 0
        for _ in range(self.skip):
            # Sticky actions: with probability sticky_prob the previous button
            # press "sticks" for this frame instead of the new one.
            if self.np_random.random() < self.sticky_prob:
                a = self.prev_action
            else:
                a = int(action)
            self.prev_action = a

            frame, reward, terminated, truncated, info = self.env.step(a)
            total_reward += reward
            frames += 1
            # For a single level the env already sets terminated=True on death
            # and on reaching the flag, so we just stop skipping frames.
            if terminated or truncated:
                break

        # End runs where Mario makes no progress (stuck at a pipe, walking
        # left...). This saves many frames, especially for NEAT.
        if info["x_pos"] > self.best_x:
            self.best_x = info["x_pos"]
            self.stall = 0
        else:
            self.stall += 1
            if self.stall >= self.max_stall:
                truncated = True

        info["frames"] = frames  # emulator frames used by this step
        return self._observe(frame), total_reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class MarioTiles(MarioBase):
    """Observation: 169 values, 1 = block, -1 = enemy, 0 = empty."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(GRID * GRID,), dtype=np.float32)

    def _observe(self, frame):
        return tile_grid(self.nes.ram).flatten()


class MarioPixels(MarioBase):
    """Observation: one 84x84 grayscale image, values 0-255."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)

    def _observe(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return small[:, :, None]  # add a channel axis -> (84, 84, 1)


def make_env(obs, **kwargs):
    """make_env("tiles") or make_env("pixels", level="1-2", sticky_prob=0.25)"""
    return {"tiles": MarioTiles, "pixels": MarioPixels}[obs](**kwargs)


# --------------------------------------------------------------------------
# Reading the tile grid from RAM
# --------------------------------------------------------------------------

def mario_tile(ram):
    """Mario's position as (row, column) in level tiles (16x16 pixels)."""
    x = int(ram[0x6D]) * 256 + int(ram[0x86])  # x in pixels in the level
    y = int(ram[0xCE])                           # y in pixels on the screen
    # The sprite is drawn 16 px below y and tile row 0 starts at screen y=32,
    # so the sprite's centre is at y + 16 + 8 - 32 = y - 8 in level pixels.
    # The same holds for x: x + 8 is the centre of the 16 px wide sprite.
    return (y - 8) // 16, (x + 8) // 16


def tile_grid(ram):
    """
    Build the 13x13 grid around Mario.

    The level is stored in RAM 0x500-0x69F as 2 pages, each 13 rows x 16
    columns, one byte per tile (0 = empty). The pages are a ring buffer:
    level column c is stored in page (c // 16) % 2, column c % 16.
    """
    # int() everywhere: RAM values are uint8 and would overflow at 256
    grid = np.zeros((GRID, GRID), dtype=np.float32)
    m_row, m_col = mario_tile(ram)
    half = GRID // 2

    # blocks
    for r in range(GRID):
        row = m_row - half + r
        if not 0 <= row < 13:  # above or below the level: leave empty
            continue
        for c in range(GRID):
            col = m_col - half + c
            if col < 0:
                continue
            addr = 0x500 + ((col // 16) % 2) * 208 + row * 16 + col % 16
            if ram[addr] != 0:
                grid[r, c] = 1.0

    # enemies (up to 5 at a time)
    for i in range(5):
        if ram[0x0F + i] == 0:  # slot not in use
            continue
        ex = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i])
        ey = int(ram[0xCF + i])
        r = (ey - 8) // 16 - m_row + half  # same rule as mario_tile
        c = (ex + 8) // 16 - m_col + half
        if 0 <= r < GRID and 0 <= c < GRID:
            grid[r, c] = -1.0
    return grid


def draw_grid(frame, ram):
    """Draw the tile grid on a screenshot (only used to check it by eye)."""
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
    grid = tile_grid(ram)
    m_row, m_col = mario_tile(ram)
    # level x of the screen's left edge (0x3AD = Mario's x on the screen)
    screen_left = int(ram[0x6D]) * 256 + int(ram[0x86]) - int(ram[0x3AD])
    half = GRID // 2
    for r in range(GRID):
        for c in range(GRID):
            # top-left pixel of this cell on the screen (tile row 0 starts at y=32)
            px = (m_col - half + c) * 16 - screen_left
            py = (m_row - half + r) * 16 + 32
            color = {1.0: (0, 255, 0), -1.0: (0, 0, 255), 0.0: (80, 80, 80)}[grid[r, c]]
            thick = 2 if grid[r, c] != 0 else 1
            if r == half and c == half:
                color, thick = (255, 255, 0), 2  # Mario's cell
            cv2.rectangle(img, (px, py), (px + 15, py + 15), color, thick)
    return img


if __name__ == "__main__":
    # Walk right for a while and save screenshots with the grid on top.
    env = MarioTiles()
    env.reset()
    for t in range(1, 121):
        obs, r, term, trunc, info = env.step(t % 10 < 7 and 4 or 1)  # 4=right+A+B (jump), 1=right
        if t % 30 == 0:
            frame = env.nes.screen.copy()
            cv2.imwrite(f"tiles_check_{t}.png", cv2.resize(draw_grid(frame, env.nes.ram), (512, 480),
                                                       interpolation=cv2.INTER_NEAREST))
            print(f"step {t}: x={info['x_pos']}  grid (B=block, E=enemy):")
            for row in tile_grid(env.nes.ram):
                print("".join({1.0: "B", -1.0: "E", 0.0: "."}[v] for v in row))
        if term or trunc:
            break
    env.close()
