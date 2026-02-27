from __future__ import annotations

from pathlib import Path

import hydra
import torch
from tensordict import TensorDict

import utils
from replay import make_replay_buffer
from video import TrainVideoRecorder, VideoRecorder
from wrappers import make_env


class OffPolicyTrainer:
    def __init__(self, cfg, logger, work_dir: Path, name=None, **kwargs):
        self.cfg = cfg
        self.logger = logger
        self.work_dir = work_dir
        self.name = name or "off_policy"

        pixel_resize = getattr(cfg, "pixel_resize", None)
        pixel_grayscale = bool(getattr(cfg, "pixel_grayscale", False))
        frozenlake_kwargs = {
            "frozenlake_map_size": int(getattr(cfg, "frozenlake_map_size", 4)),
            "frozenlake_random_map": bool(getattr(cfg, "frozenlake_random_map", False)),
            "frozenlake_random_p": float(getattr(cfg, "frozenlake_random_p", 0.8)),
            "frozenlake_is_slippery": bool(
                getattr(cfg, "frozenlake_is_slippery", False)
            ),
            "frozenlake_random_map_each_reset": bool(
                getattr(cfg, "frozenlake_random_map_each_reset", False)
            ),
            "frozenlake_random_map_reset_interval": int(
                getattr(cfg, "frozenlake_random_map_reset_interval", 1)
            ),
        }
        self.train_env = make_env(
            cfg.task,
            frame_stack=cfg.frame_stack,
            pixel_resize=pixel_resize,
            pixel_grayscale=pixel_grayscale,
            **frozenlake_kwargs,
        )
        self.eval_env = make_env(
            cfg.task,
            frame_stack=cfg.frame_stack,
            pixel_resize=pixel_resize,
            pixel_grayscale=pixel_grayscale,
            **frozenlake_kwargs,
        )

        action_space = self.train_env.action_space
        if not hasattr(action_space, "n"):
            raise ValueError(
                "OffPolicyTrainer currently supports discrete action spaces only."
            )

        self.agent = hydra.utils.instantiate(
            cfg.agent,
            obs_type=cfg.obs_type,
            obs_shape=self.train_env.observation_space.shape,
            action_shape=(action_space.n,),
        )
        self.agent_is_recurrent = bool(getattr(self.agent, "is_recurrent", False))
        sequence_length = int(getattr(self.cfg.agent, "sequence_length", 1))
        self.replay_buffer = make_replay_buffer(
            capacity=cfg.replay_buffer_size,
            batch_size=cfg.batch_size,
            recurrent=self.agent_is_recurrent,
            sequence_length=sequence_length,
        )

        self.video_recorder = VideoRecorder(
            self.work_dir if cfg.save_video else None,
            camera_id=0 if "quadruped" not in cfg.domain else 2,
            logger=self.logger.backend,
        )
        self.train_video_recorder = TrainVideoRecorder(
            self.work_dir if cfg.save_train_video else None,
            camera_id=0 if "quadruped" not in cfg.domain else 2,
            logger=self.logger.backend,
        )

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.action_repeat

    def _agent_act(self, obs, step, deterministic=False):
        try:
            return self.agent.act(obs, step, deterministic=deterministic)
        except TypeError:
            return self.agent.act(obs, step)

    def _agent_reset_actor_state(self):
        if hasattr(self.agent, "reset_actor_state"):
            self.agent.reset_actor_state()

    def _add_transition(self, obs, action, reward, discount, next_obs, done):
        td = TensorDict(
            {
                "obs": torch.as_tensor(obs, dtype=torch.uint8),
                "action": torch.as_tensor([action], dtype=torch.int64),
                "reward": torch.as_tensor([reward], dtype=torch.float32),
                "discount": torch.as_tensor([discount], dtype=torch.float32),
                "next_obs": torch.as_tensor(next_obs, dtype=torch.uint8),
                "done": torch.as_tensor([done], dtype=torch.bool),
            },
            batch_size=[],
        )
        self.replay_buffer.add(td)

    def eval(self):
        step, episode, total_reward = 0, 0, 0.0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episode):
            obs, _ = self.eval_env.reset()
            self._agent_reset_actor_state()
            self.video_recorder.init(self.eval_env, enabled=(episode == 0))
            done = False
            while not done:
                with torch.no_grad(), utils.eval_mode(self.agent):
                    action = self._agent_act(obs, self.global_step, deterministic=False)
                next_obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = terminated or truncated
                self.video_recorder.record(self.eval_env)
                total_reward += float(reward)
                step += 1
                obs = next_obs
            episode += 1
            self.video_recorder.save(f"{self.global_frame}.mp4")

        with self.logger.log_and_dump_ctx(self.global_frame, ty="eval") as log:
            log("episode_reward", total_reward / episode)
            log("episode_length", step * self.cfg.action_repeat / episode)
            log("episode", self.global_episode)
            log("step", self.global_step)

    def train(self):
        train_until_step = utils.Until(
            self.cfg.num_train_frames, self.cfg.action_repeat
        )
        seed_until_step = utils.Until(self.cfg.num_seed_frames, self.cfg.action_repeat)
        eval_every_step = utils.Every(
            self.cfg.eval_every_frames, self.cfg.action_repeat
        )

        episode_step, episode_reward = 0, 0.0
        obs, _ = self.train_env.reset()
        self._agent_reset_actor_state()
        done = False
        self.train_video_recorder.init(obs)
        metrics = None

        while train_until_step(self.global_step):
            if done:
                self._global_episode += 1
                self.train_video_recorder.save(f"{self.global_frame}.mp4")
                if metrics is not None:
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat
                    with self.logger.log_and_dump_ctx(
                        self.global_frame, ty="train"
                    ) as log:
                        log("fps", episode_frame / max(1e-6, elapsed_time))
                        log("total_time", total_time)
                        log("episode_reward", episode_reward)
                        log("episode_length", episode_frame)
                        log("episode", self.global_episode)
                        log("buffer_size", len(self.replay_buffer))
                        log("step", self.global_step)

                obs, _ = self.train_env.reset()
                self._agent_reset_actor_state()
                done = False
                self.train_video_recorder.init(obs)
                if self.global_frame in self.cfg.snapshots:
                    self.save_snapshot()
                episode_step = 0
                episode_reward = 0.0

            if eval_every_step(self.global_step):
                self.logger.log(
                    "eval_total_time", self.timer.total_time(), self.global_frame
                )
                self.eval()

            with torch.no_grad(), utils.eval_mode(self.agent):
                action = self._agent_act(obs, self.global_step, deterministic=False)

            next_obs, reward, terminated, truncated, _ = self.train_env.step(action)
            done = terminated or truncated
            discount = 0.0 if done else 1.0

            self._add_transition(
                obs=obs,
                action=action,
                reward=float(reward),
                discount=float(discount),
                next_obs=next_obs,
                done=bool(done),
            )

            obs = next_obs
            episode_reward += float(reward)
            self.train_video_recorder.record(obs)
            episode_step += 1
            self._global_step += 1

            if (not seed_until_step(self.global_step)) and (
                len(self.replay_buffer) >= self.cfg.batch_size
            ):
                metrics = self.agent.update(self.replay_buffer, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, ty="train")

    def save_snapshot(self):
        snapshot_dir = self.work_dir / Path(self.cfg.snapshot_dir)
        snapshot_dir.mkdir(exist_ok=True, parents=True)
        snapshot = (
            snapshot_dir / f"snapshot_{self.global_frame}_{self.cfg.experiment}.pt"
        )
        payload = {
            "agent": self.agent,
            "_global_step": self._global_step,
            "_global_episode": self._global_episode,
        }
        with snapshot.open("wb") as f:
            torch.save(payload, f)
