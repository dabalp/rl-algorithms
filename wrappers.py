from __future__ import annotations

import numpy as np
from gymnasium import ObservationWrapper, make
from gymnasium.spaces import Box
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation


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


def make_env(name: str, frame_stack: int = 3):
    suite, task = name.split("-", 1)

    if suite == "MiniGrid":
        import minigrid  # noqa: F401 (registers environments)
        from minigrid.wrappers import RGBImgObsWrapper

        env = make(name, render_mode="rgb_array")
        env = RGBImgObsWrapper(env)
        env = ImageOnlyObservation(env, key="image")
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
    else:
        raise ValueError(f"Unsupported environment suite: {suite}")

    env = FrameStackObservation(env, stack_size=frame_stack)
    env = ChannelFirstStackedObservation(env, frame_stack=frame_stack)
    return env
