from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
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
        self._local_frames = []
        self._local_dir = None

        if root_dir is not None:
            self._local_dir = Path(root_dir) / "videos" / "eval"
            self._local_dir.mkdir(parents=True, exist_ok=True)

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
        self.enabled = enabled
        self._local_frames = []
        if self.enabled:
            self.record(env)

    @staticmethod
    def _to_hwc_uint8(frame):
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=-1)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return arr.astype(np.uint8)

    def _record_frame(self, frame):
        frame_hwc = self._to_hwc_uint8(frame)
        self._local_frames.append(frame_hwc)
        if self._video_recorder is None:
            return
        td = TensorDict(
            {"pixels": torch.as_tensor(frame_hwc, dtype=torch.uint8)},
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
        if self._local_dir is not None and self._local_frames:
            local_path = self._local_dir / file_name
            if local_path.suffix != ".mp4":
                local_path = local_path.with_suffix(".mp4")
            imageio.mimsave(local_path, self._local_frames, fps=self.fps)
        step = None
        try:
            step = int(Path(file_name).stem)
        except ValueError:
            pass
        if self._video_recorder is not None:
            self._video_recorder.dump(step=step)


class TrainVideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20, camera_id=0, logger=None):
        self.render_size = render_size
        self.fps = fps
        self.camera_id = camera_id
        self.enabled = False
        self._video_recorder = None
        self._local_frames = []
        self._local_dir = None

        if root_dir is not None:
            self._local_dir = Path(root_dir) / "videos" / "train"
            self._local_dir.mkdir(parents=True, exist_ok=True)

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
        self.enabled = enabled
        self._local_frames = []
        if self.enabled:
            self.record(obs)

    @staticmethod
    def _obs_to_hwc_uint8(obs):
        arr = np.asarray(obs)
        if arr.ndim == 3:
            if arr.shape[0] >= 3:
                frame = arr[-3:]
                frame = np.transpose(frame, (1, 2, 0))
            elif arr.shape[0] == 1:
                frame = np.repeat(np.transpose(arr, (1, 2, 0)), 3, axis=-1)
            else:
                frame = np.transpose(arr, (1, 2, 0))
        elif arr.ndim == 2:
            frame = np.repeat(np.expand_dims(arr, axis=-1), 3, axis=-1)
        else:
            raise ValueError(f"Unsupported observation shape for train video: {arr.shape}")
        return frame.astype(np.uint8)

    def record(self, obs):
        if not self.enabled:
            return
        frame_hwc = self._obs_to_hwc_uint8(obs)
        self._local_frames.append(frame_hwc)
        if self._video_recorder is None:
            return
        td = TensorDict(
            {"pixels": torch.as_tensor(frame_hwc, dtype=torch.uint8)},
            batch_size=[],
        )
        self._video_recorder(td)

    def save(self, file_name):
        if not self.enabled:
            return
        if self._local_dir is not None and self._local_frames:
            local_path = self._local_dir / file_name
            if local_path.suffix != ".mp4":
                local_path = local_path.with_suffix(".mp4")
            imageio.mimsave(local_path, self._local_frames, fps=self.fps)
        step = None
        try:
            step = int(Path(file_name).stem)
        except ValueError:
            pass
        if self._video_recorder is not None:
            self._video_recorder.dump(step=step)
