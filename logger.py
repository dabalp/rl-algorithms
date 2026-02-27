from __future__ import annotations

import datetime
from collections import defaultdict
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torchrl.record.loggers import CSVLogger, TensorboardLogger, WandbLogger


COMMON_TRAIN_FORMAT = [
    ("frame", "F", "int"),
    ("step", "S", "int"),
    ("episode", "E", "int"),
    ("episode_length", "L", "int"),
    ("episode_reward", "R", "float"),
    ("rollout_reward", "RR", "float"),
    ("rollout_done_episodes", "DE", "int"),
    ("fps", "FPS", "float"),
    ("total_time", "T", "time"),
]

COMMON_EVAL_FORMAT = [
    ("frame", "F", "int"),
    ("step", "S", "int"),
    ("episode", "E", "int"),
    ("episode_length", "L", "int"),
    ("episode_reward", "R", "float"),
    ("total_time", "T", "time"),
]


class AverageMeter:
    def __init__(self):
        self._sum = 0.0
        self._count = 0

    def update(self, value, n=1):
        self._sum += float(value)
        self._count += n

    def value(self):
        return self._sum / max(1, self._count)


class Logger:
    def __init__(
        self, log_dir, use_tb, use_wandb, cfg=None, original_cwd: str | None = None
    ):
        log_dir = Path(log_dir)
        if use_wandb:
            self.backend = WandbLogger(
                exp_name=cfg.experiment,
                save_dir=str(log_dir),
                project="rl-algo-FrozenLake",
            )
            self._log_wandb_config(cfg=cfg, run_dir=log_dir, original_cwd=original_cwd)
        elif use_tb:
            self.backend = TensorboardLogger(exp_name="train", log_dir=str(log_dir))
        else:
            # Use tensor format to avoid optional PyAV dependency for mp4 encoding.
            self.backend = CSVLogger(
                exp_name="train", log_dir=str(log_dir), video_format="pt"
            )
        self._train_meters = defaultdict(AverageMeter)
        self._eval_meters = defaultdict(AverageMeter)

    def _log_wandb_config(self, cfg, run_dir: Path, original_cwd: str | None):
        if cfg is None or not hasattr(self.backend, "experiment"):
            return
        run = self.backend.experiment
        run.config.update(
            OmegaConf.to_container(cfg, resolve=True), allow_val_change=True
        )

        files_to_save = [
            run_dir / ".hydra" / "config.yaml",
            run_dir / ".hydra" / "hydra.yaml",
            run_dir / ".hydra" / "overrides.yaml",
        ]
        if original_cwd is not None:
            repo_root = Path(original_cwd)
            files_to_save.extend(
                [
                    repo_root / "config.yaml",
                    repo_root / f"agent/{cfg.agent.name}.yaml",
                ]
            )
        for path in files_to_save:
            if path.exists():
                run.save(str(path), policy="now")

    def log(self, key, value, step):
        assert key.startswith("train") or key.startswith("eval")
        if isinstance(value, torch.Tensor):
            value = value.item()
        meters = self._train_meters if key.startswith("train") else self._eval_meters
        meters[key].update(value)
        self.backend.log_scalar(key, float(value), step)

    def log_metrics(self, metrics, step, ty):
        for key, value in metrics.items():
            self.log(f"{ty}/{key}", value, step)

    def _prime(self, meters):
        data = {}
        for key, meter in meters.items():
            if "/" in key:
                name = key.split("/", 1)[1].replace("/", "_")
            elif key.startswith("train_"):
                name = key[len("train_") :]
            elif key.startswith("eval_"):
                name = key[len("eval_") :]
            else:
                name = key
            data[name] = meter.value()
        return data

    def _format(self, key, value, ty):
        if ty == "int":
            return f"{key}: {int(value)}"
        if ty == "float":
            return f"{key}: {value:.04f}"
        if ty == "time":
            return f"{key}: {str(datetime.timedelta(seconds=int(value)))}"
        raise ValueError(f"invalid format type: {ty}")

    def _dump_console(self, data, ty):
        fmt = COMMON_TRAIN_FORMAT if ty == "train" else COMMON_EVAL_FORMAT
        parts = [f"| {ty:<14}"]
        for key, disp, t in fmt:
            parts.append(self._format(disp, data.get(key, 0), t))
        print(" | ".join(parts))

    def dump(self, step, ty=None):
        if ty in (None, "eval"):
            data = self._prime(self._eval_meters)
            data["frame"] = step
            self._dump_console(data, "eval")
            self._eval_meters.clear()
        if ty in (None, "train"):
            data = self._prime(self._train_meters)
            data["frame"] = step
            self._dump_console(data, "train")
            self._train_meters.clear()

    def log_and_dump_ctx(self, step, ty):
        return LogAndDumpCtx(self, step, ty)


class LogAndDumpCtx:
    def __init__(self, logger, step, ty):
        self._logger = logger
        self._step = step
        self._ty = ty

    def __enter__(self):
        return self

    def __call__(self, key, value):
        self._logger.log(f"{self._ty}/{key}", value, self._step)

    def __exit__(self, *args):
        self._logger.dump(self._step, self._ty)
