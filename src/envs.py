import cv2
import gymnasium
import numpy as np
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

ACTIONS = SIMPLE_MOVEMENT

class MarioBase(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, 
                 level="1-1",
                 skip=4,
                 sticky_prob=0.0,
                 max_stall=150,
                 render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        env = gym_super_mario_bros.make(
                f"SuperMarioBros-{level}-v0",
                apply_api_compatibility=True,
                render_mode=render_mode or "rgb_array",
                )
        
        self.env = JoypadSpace(env, ACTIONS)
        self.nes = self._find_nes(self.env)
        self.skip = skip
        self.sticky_prob = sticky_prob
        self.max_stall = max_stall
        self.action_space = gymnasium.spaces.Discrete(len(ACTIONS))

    @staticmethod
    def _find_nes(env):
        while not hasattr(env, "ram"):
            env = env.env
        return env

    def _observe(self, frame):
        raise NotImplementedError

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        frame, info = self.env.reset()
        self.prev_action = 0
        self.lives = None
        self.best_x = 0
        self.stall = 0
        self.frames = 0
        return self._observe(frame), info

        def step(self, action):
        total = 0.0
        terminated = truncated = False
        info = {}
        for _ in range(self.skip):
            # sticky actions: sometimes the old button press "sticks"
            if self.np_random.random() < self.sticky_prob:
                a = self.prev_action
            else:
                a = int(action)
            self.prev_action = a

            frame, reward, terminated, truncated, info = self.env.step(a)
            self.frames += 1
            total += reward
            if self.lives is None:
                self.lives = info["life"]
            if info["life"] < self.lives:  # died -> episode over
                terminated = True
            if info["flag_get"]:
                terminated = True
            if terminated or truncated:
                break

        # stop runs where Mario is stuck (saves lots of time for NEAT)
        if info["x_pos"] > self.best_x:
            self.best_x = info["x_pos"]
            self.stall = 0
        else:
            self.stall += 1
            if self.max_stall and self.stall >= self.max_stall:
                truncated = True

        info["frames"] = self.frames
        info["best_x"] = self.best_x
        return self._observe(frame), total, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
