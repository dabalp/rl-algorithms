from __future__ import annotations

from torchrl.data import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import RandomSampler
from torchrl.data.replay_buffers.storages import LazyTensorStorage


def make_replay_buffer(*, capacity: int, batch_size: int) -> TensorDictReplayBuffer:
    return TensorDictReplayBuffer(
        storage=LazyTensorStorage(max_size=capacity),
        sampler=RandomSampler(),
        batch_size=batch_size,
    )

