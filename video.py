from __future__ import annotations

from pathlib import Path

import torch
from tensordict import TensorDict
from torchrl.record import VideoRecorder as TorchRLVideoRecorder


class VideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20, camera_id=0, logger=None):
        self.render_size = render_size
        self.fps = fps
        self.camera_id = camera_id
        self.enabled = False
        self._video_recorder = None

        if root_dir is not None and logger is not None:
            self._video_recorder = TorchRLVideoRecorder(
                logger=logger,
                tag="eval/video",
                in_keys=["pixels"],
                skip=1,
                make_grid=False,
                fps=fps,
            )

    def init(self, env, enabled=True):
        self.enabled = enabled and self._video_recorder is not None
        if self.enabled:
            self.record(env)

    def _record_frame(self, frame):
        td = TensorDict(
            {"pixels": torch.as_tensor(frame, dtype=torch.uint8)},
            batch_size=[],
        )
        self._video_recorder(td)

    def record(self, env):
        if not self.enabled:
            return
        if hasattr(env, "physics"):
            frame = env.physics.render(
                height=self.render_size,
                width=self.render_size,
                camera_id=self.camera_id,
            )
        else:
            frame = env.render()
        self._record_frame(frame)

    def save(self, file_name):
        if not self.enabled:
            return
        step = None
        try:
            step = int(Path(file_name).stem)
        except ValueError:
            pass
        self._video_recorder.dump(step=step)


class TrainVideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20, camera_id=0, logger=None):
        self.render_size = render_size
        self.fps = fps
        self.camera_id = camera_id
        self.enabled = False
        self._video_recorder = None

        if root_dir is not None and logger is not None:
            self._video_recorder = TorchRLVideoRecorder(
                logger=logger,
                tag="train/video",
                in_keys=["pixels"],
                skip=1,
                make_grid=False,
                fps=fps,
            )

    def init(self, obs, enabled=True):
        self.enabled = enabled and self._video_recorder is not None
        if self.enabled:
            self.record(obs)

    def record(self, obs):
        if not self.enabled:
            return
        # Keep current behavior: visualize latest 3 stacked channels as RGB.
        frame = torch.as_tensor(obs[-3:], dtype=torch.uint8)
        td = TensorDict({"pixels": frame}, batch_size=[])
        self._video_recorder(td)

    def save(self, file_name):
        if not self.enabled:
            return
        step = None
        try:
            step = int(Path(file_name).stem)
        except ValueError:
            pass
        self._video_recorder.dump(step=step)
