from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import hydra
import numpy as np
import torch

import utils
from storage.rollout import RolloutBuffer
from video import VideoRecorder
from wrappers import make_env


class OnPolicyTrainer:
    def __init__(self, cfg, logger, work_dir: Path, name=None, **kwargs):
        self.cfg = cfg
        self.logger = logger
        self.work_dir = work_dir
        self.name = name or "on_policy"

        self.num_envs = cfg.num_envs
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
        self.train_env = self._make_vector_env(
            cfg.task,
            cfg.frame_stack,
            cfg.num_envs,
            pixel_resize,
            pixel_grayscale,
            frozenlake_kwargs,
        )
        self.eval_env = make_env(
            cfg.task,
            frame_stack=cfg.frame_stack,
            pixel_resize=pixel_resize,
            pixel_grayscale=pixel_grayscale,
            **frozenlake_kwargs,
        )

        action_space = self.train_env.single_action_space
        if not hasattr(action_space, "n"):
            raise ValueError("OnPolicyTrainer currently supports discrete action spaces only.")

        self.agent = hydra.utils.instantiate(
            cfg.agent,
            obs_type=cfg.obs_type,
            obs_shape=self.train_env.single_observation_space.shape,
            action_shape=(action_space.n,),
        )
        self.agent_is_recurrent = bool(getattr(self.agent, "is_recurrent", False))
        self.rollout_buffer = RolloutBuffer(
            rollout_steps=cfg.rollout_steps,
            num_envs=cfg.num_envs,
            obs_shape=self.train_env.single_observation_space.shape,
        )

        self.video_recorder = VideoRecorder(
            self.work_dir if cfg.save_video else None,
            camera_id=0 if "quadruped" not in cfg.domain else 2,
            logger=self.logger.backend,
        )

        self.timer = utils.Timer()
        self._global_frame = 0
        self._global_episode = 0
        self._episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self._episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self._finished_returns = []
        self._finished_lengths = []
        self._last_finished_return = 0.0
        self._last_finished_length = 0
        self._last_rollout_reward_mean = 0.0
        self._last_rollout_done_count = 0
        self._obs, _ = self.train_env.reset(seed=cfg.seed)
        self._last_dones = np.zeros(self.num_envs, dtype=bool)
        self._agent_reset_actor_state()

    @staticmethod
    def _make_vector_env(
        task: str,
        frame_stack: int,
        num_envs: int,
        pixel_resize: int | None = None,
        pixel_grayscale: bool = False,
        frozenlake_kwargs: dict | None = None,
    ):
        frozenlake_kwargs = dict(frozenlake_kwargs or {})
        env_fns = [
            lambda: make_env(
                task,
                frame_stack=frame_stack,
                pixel_resize=pixel_resize,
                pixel_grayscale=pixel_grayscale,
                **frozenlake_kwargs,
            )
            for _ in range(num_envs)
        ]
        return gym.vector.SyncVectorEnv(env_fns)

    @property
    def global_frame(self):
        return self._global_frame

    @property
    def global_step(self):
        return self._global_frame // max(1, self.cfg.action_repeat)

    @property
    def global_episode(self):
        return self._global_episode

    def _agent_reset_actor_state(self):
        if hasattr(self.agent, "reset_actor_state"):
            self.agent.reset_actor_state()

    def _agent_act(self, obs, step, deterministic=False, prev_dones=None):
        try:
            return self.agent.act(
                obs, step, deterministic=deterministic, prev_dones=prev_dones
            )
        except TypeError:
            return self.agent.act(obs, step, deterministic=deterministic)

    def _agent_act_with_info(self, obs, deterministic=False, prev_dones=None):
        try:
            return self.agent.act_with_info(
                obs, deterministic=deterministic, prev_dones=prev_dones
            )
        except TypeError:
            return self.agent.act_with_info(obs, deterministic=deterministic)

    def _agent_value(self, obs, prev_dones=None):
        try:
            return self.agent.value(obs, prev_dones=prev_dones)
        except TypeError:
            return self.agent.value(obs)

    def eval(self):
        step, episode, total_reward = 0, 0, 0.0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episode):
            obs, _ = self.eval_env.reset()
            self._agent_reset_actor_state()
            prev_done = np.array([False], dtype=bool)
            self.video_recorder.init(self.eval_env, enabled=(episode == 0))
            done = False
            while not done:
                with torch.no_grad(), utils.eval_mode(self.agent):
                    action = self._agent_act(
                        obs,
                        self.global_step,
                        deterministic=True,
                        prev_dones=prev_done,
                    )
                next_obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = terminated or truncated
                prev_done[:] = done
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

    def _collect_rollout(self):
        self.rollout_buffer.reset()
        obs = self._obs
        rollout_reward_sum = 0.0
        rollout_done_count = 0

        for _ in range(self.cfg.rollout_steps):
            with torch.no_grad(), utils.eval_mode(self.agent):
                actions, log_probs, values = self._agent_act_with_info(
                    obs,
                    deterministic=False,
                    prev_dones=self._last_dones,
                )

            next_obs, rewards, terminated, truncated, _ = self.train_env.step(actions)
            dones = np.logical_or(terminated, truncated)
            rollout_reward_sum += float(np.sum(rewards))
            rollout_done_count += int(np.sum(dones))
            self.rollout_buffer.add(
                obs=obs,
                actions=actions,
                rewards=rewards,
                dones=dones,
                log_probs=log_probs,
                values=values,
            )

            self._episode_returns += rewards.astype(np.float32)
            self._episode_lengths += 1
            done_idx = np.where(dones)[0]
            for idx in done_idx:
                self._global_episode += 1
                finished_return = float(self._episode_returns[idx])
                finished_length = int(self._episode_lengths[idx] * self.cfg.action_repeat)
                self._finished_returns.append(finished_return)
                self._finished_lengths.append(finished_length)
                self._last_finished_return = finished_return
                self._last_finished_length = finished_length
                self._episode_returns[idx] = 0.0
                self._episode_lengths[idx] = 0

            obs = next_obs
            self._last_dones = dones
            self._global_frame += self.num_envs * self.cfg.action_repeat

        with torch.no_grad(), utils.eval_mode(self.agent):
            last_values = self._agent_value(obs, prev_dones=self._last_dones)
        self.rollout_buffer.compute_returns_and_advantages(
            last_values=last_values,
            gamma=self.cfg.agent.gamma,
            gae_lambda=self.cfg.agent.gae_lambda,
        )
        self._last_rollout_reward_mean = rollout_reward_sum / max(1, self.num_envs)
        self._last_rollout_done_count = rollout_done_count
        self._obs = obs

    def _log_train(self):
        if self._last_rollout_done_count == 0:
            return

        elapsed_time, total_time = self.timer.reset()
        rollout_frames = self.cfg.rollout_steps * self.num_envs * self.cfg.action_repeat
        episode_reward = self._last_finished_return
        episode_length = float(self._last_finished_length)

        with self.logger.log_and_dump_ctx(self.global_frame, ty="train") as log:
            log("fps", rollout_frames / max(1e-6, elapsed_time))
            log("total_time", total_time)
            log("episode_reward", episode_reward)
            log("episode_length", episode_length)
            log("episode", self.global_episode)
            log("step", self.global_step)

        self._finished_returns.clear()
        self._finished_lengths.clear()

    def train(self):
        next_eval_frame = 0
        while self.global_frame < self.cfg.num_train_frames:
            if self.global_frame >= next_eval_frame:
                self.logger.log("eval_total_time", self.timer.total_time(), self.global_frame)
                self.eval()
                next_eval_frame += self.cfg.eval_every_frames

            self._collect_rollout()
            metrics = self.agent.update(self.rollout_buffer, self.global_step)
            self.logger.log_metrics(metrics, self.global_frame, ty="train")
            # Always log rollout-level scalars so W&B/TB have dense on-policy curves.
            self.logger.log(
                "train/rollout_reward",
                self._last_rollout_reward_mean,
                self.global_frame,
            )
            self.logger.log(
                "train/rollout_done_episodes",
                self._last_rollout_done_count,
                self.global_frame,
            )
            self.logger.log("train/episode", self.global_episode, self.global_frame)
            self.logger.log("train/step", self.global_step, self.global_frame)
            self._log_train()

            if self.global_frame in self.cfg.snapshots:
                self.save_snapshot()

    def save_snapshot(self):
        snapshot_dir = self.work_dir / Path(self.cfg.snapshot_dir)
        snapshot_dir.mkdir(exist_ok=True, parents=True)
        snapshot = snapshot_dir / f"snapshot_{self.global_frame}_{self.cfg.experiment}.pt"
        payload = {
            "agent": self.agent,
            "_global_frame": self._global_frame,
            "_global_episode": self._global_episode,
        }
        with snapshot.open("wb") as f:
            torch.save(payload, f)
