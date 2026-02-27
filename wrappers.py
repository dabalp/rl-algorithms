from __future__ import annotations

import numpy as np
from gymnasium import ObservationWrapper, Wrapper, make
from gymnasium.spaces import Box
from gymnasium.wrappers import (
    AddRenderObservation,
    AtariPreprocessing,
    FrameStackObservation,
    GrayscaleObservation,
    ResizeObservation,
)


class ImageOnlyObservation(ObservationWrapper):
    """Extract image observation from dict observations."""

    def __init__(self, env, key: str = "image"):
        super().__init__(env)
        self.key = key
        image_space = env.observation_space.spaces[key]
        self.observation_space = Box(
            low=image_space.low,
            high=image_space.high,
            shape=image_space.shape,
            dtype=image_space.dtype,
        )

    def observation(self, observation):
        return observation[self.key]


class ChannelFirstStackedObservation(ObservationWrapper):
    """Convert stacked HWC observations to (C*stack, H, W)."""

    def __init__(self, env, frame_stack: int):
        super().__init__(env)
        h, w, c = env.observation_space.shape[-3:]
        self.observation_space = Box(
            low=0,
            high=255,
            shape=(c * frame_stack, h, w),
            dtype=np.uint8,
        )

    def observation(self, observation):
        obs = np.asarray(observation)
        # FrameStackObservation returns (stack, H, W, C)
        obs = obs.transpose(0, 3, 1, 2)
        return obs.reshape(-1, obs.shape[-2], obs.shape[-1]).astype(np.uint8)


class FrozenLakeRandomMapOnReset(Wrapper):
    """Regenerate a FrozenLake random map every N reset() calls."""

    def __init__(
        self,
        env,
        *,
        env_id: str,
        map_size: int,
        random_p: float,
        is_slippery: bool,
        reset_interval: int = 1,
    ):
        super().__init__(env)
        self._env_id = env_id
        self._map_size = int(map_size)
        self._random_p = float(random_p)
        self._is_slippery = bool(is_slippery)
        self._reset_interval = max(1, int(reset_interval))
        self._reset_count = 0

    def _rebuild_env(self, seed: int | None = None):
        import gymnasium as gym
        from gymnasium.envs.toy_text.frozen_lake import generate_random_map

        if seed is None:
            desc = generate_random_map(size=self._map_size, p=self._random_p)
        else:
            desc = generate_random_map(size=self._map_size, p=self._random_p, seed=seed)
        old_env = self.env
        self.env = gym.make(
            self._env_id,
            desc=desc,
            render_mode="rgb_array",
            is_slippery=self._is_slippery,
        )
        old_env.close()

    def reset(self, *, seed=None, options=None):
        # Keep the current map for N episodes, then sample a new one.
        should_rebuild = self._reset_count > 0 and (
            self._reset_count % self._reset_interval == 0
        )
        if should_rebuild:
            self._rebuild_env(seed=seed)
        self._reset_count += 1
        return self.env.reset(seed=seed, options=options)


def make_env(
    name: str,
    frame_stack: int = 3,
    pixel_resize: int | None = None,
    pixel_grayscale: bool = False,
    frozenlake_map_size: int = 4,
    frozenlake_random_map: bool = False,
    frozenlake_random_p: float = 0.8,
    frozenlake_is_slippery: bool = False,
    frozenlake_random_map_each_reset: bool = False,
    frozenlake_random_map_reset_interval: int = 1,
):
    suite, task = name.split("-", 1)

    if suite == "MiniGrid":
        import minigrid  # noqa: F401 (registers environments)
        from minigrid.wrappers import RGBImgObsWrapper

        env = make(name, render_mode="rgb_array")
        env = RGBImgObsWrapper(env)
        env = ImageOnlyObservation(env, key="image")
        if pixel_resize is not None:
            env = ResizeObservation(env, (pixel_resize, pixel_resize))
        if pixel_grayscale:
            env = GrayscaleObservation(env, keep_dim=True)
    elif suite == "atari":
        import ale_py  # noqa: F401 (registers ALE environments)

        env = make(task, frameskip=1, render_mode="rgb_array")
        env = AtariPreprocessing(
            env,
            frame_skip=1,
            grayscale_obs=True,
            grayscale_newaxis=True,
            scale_obs=False,
        )
    elif suite == "FrozenLake":
        import gymnasium as gym
        from gymnasium.envs.toy_text.frozen_lake import generate_random_map

        make_kwargs = {
            "render_mode": "rgb_array",
            "is_slippery": frozenlake_is_slippery,
        }
        if frozenlake_random_map:
            make_kwargs["desc"] = generate_random_map(
                size=frozenlake_map_size,
                p=frozenlake_random_p,
            )
        elif frozenlake_map_size in (4, 8):
            make_kwargs["map_name"] = f"{frozenlake_map_size}x{frozenlake_map_size}"
        else:
            raise ValueError(
                "FrozenLake custom map sizes (e.g. 3x3) require "
                "frozenlake_random_map=true, or a custom desc implementation."
            )
        env = gym.make(name, **make_kwargs)
        if frozenlake_random_map and frozenlake_random_map_each_reset:
            env = FrozenLakeRandomMapOnReset(
                env,
                env_id=name,
                map_size=frozenlake_map_size,
                random_p=frozenlake_random_p,
                is_slippery=frozenlake_is_slippery,
                reset_interval=frozenlake_random_map_reset_interval,
            )
        # FrozenLake observations are discrete state IDs by default; convert to
        # rendered RGB frames so pixel-based agents (e.g. DQN conv encoder) work.
        env = AddRenderObservation(env)
        if pixel_resize is not None:
            env = ResizeObservation(env, (pixel_resize, pixel_resize))
        if pixel_grayscale:
            env = GrayscaleObservation(env, keep_dim=True)
    else:
        raise ValueError(f"Unsupported environment suite: {suite}")

    env = FrameStackObservation(env, stack_size=frame_stack)
    env = ChannelFirstStackedObservation(env, frame_stack=frame_stack)
    return env
