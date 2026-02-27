import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig

import utils
from logger import Logger
from trainers.off_policy import OffPolicyTrainer
from trainers.on_policy import OnPolicyTrainer

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"

torch.backends.cudnn.benchmark = True

TRAINER_REGISTRY = {
    "off_policy": OffPolicyTrainer,
    "on_policy": OnPolicyTrainer,
}


class Workspace:
    def __init__(self, cfg):
        self.cfg = cfg
        self.work_dir = Path(HydraConfig.get().runtime.output_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(cfg.device)
        utils.set_seed_everywhere(cfg.seed)
        original_cwd = hydra.utils.get_original_cwd()

        self.logger = Logger(
            self.work_dir,
            use_tb=cfg.use_tb,
            use_wandb=cfg.use_wandb,
            cfg=cfg,
            original_cwd=original_cwd,
        )
        trainer_name = cfg.trainer_name
        if trainer_name not in TRAINER_REGISTRY:
            valid = ", ".join(sorted(TRAINER_REGISTRY))
            raise ValueError(f"Unknown trainer '{trainer_name}'. Expected one of: {valid}")

        trainer_cls = TRAINER_REGISTRY[trainer_name]
        self.trainer = trainer_cls(
            cfg=cfg,
            logger=self.logger,
            work_dir=self.work_dir,
            name=trainer_name,
        )

    def train(self):
        self.trainer.train()


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg):
    workspace = Workspace(cfg)
    workspace.train()


if __name__ == "__main__":
    main()
