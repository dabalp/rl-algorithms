# DQN agent

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import utils


class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()

        assert len(obs_shape) == 3

        self.convnet = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 2, stride=2),
            # nn.Conv2d(9, 32, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            self.repr_dim = self.convnet(dummy).reshape(1, -1).shape[1]

        self.apply(utils.weight_init)

    def forward(self, obs):
        # obs = obs.permute(
        #     0, 3, 1, 2
        # )  # permute can swap all dimensions while transpose only 2
        obs = obs / 255.0 - 0.5
        h = self.convnet(obs)
        # h = h.view(h.shape[0], -1)
        h = h.reshape(-1, self.repr_dim)
        return h


class QNetEncoder(nn.Module):
    def __init__(self, obs_shape, hidden_dim, action_dim):
        super().__init__()

        assert len(obs_shape) == 3
        self.features = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 2, stride=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            self.repr_dim = self.features(dummy).reshape(1, -1).shape[1]

        self.convnet = nn.Sequential(
            self.features,
            nn.Flatten(),
            nn.Linear(self.repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0
        h = self.convnet(obs)
        return h


class QNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, action_dim, normalize_pixels=False):
        super(QNet, self).__init__()
        self.normalize_pixels = normalize_pixels
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.apply(utils.weight_init)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        if self.normalize_pixels:
            x = x / 255.0
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class DQNAgent:
    def __init__(
        self,
        name,
        obs_type,
        obs_shape,
        action_shape,
        hidden_dim,
        q_net_type,
        lr,
        gamma,
        batch_size,
        tau,
        update_every_steps,
        device,
        use_wandb,
        nstep,
        epsilon,
    ):
        self.name = name
        self.obs_type = obs_type
        self.obs_shape = obs_shape
        self.action_dim = action_shape[0]
        self.hidden_dim = hidden_dim
        self.q_net_type = q_net_type
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.update_every_steps = update_every_steps
        self.device = device
        self.use_wandb = use_wandb
        self.epsilon = epsilon

        # if obs_type == "pixels":
        #     self.encoder = Encoder(obs_shape).to(self.device)
        #     self.obs_dim = self.encoder.repr_dim

        # else:
        #     self.encoder = nn.Identity()
        #     self.obs_dim = obs_shape[0]

        if self.q_net_type == "cnn":
            self.q_net = QNetEncoder(self.obs_shape, self.hidden_dim, self.action_dim).to(
                self.device
            )
            self.target_net = QNetEncoder(
                self.obs_shape, self.hidden_dim, self.action_dim
            ).to(self.device)
        elif self.q_net_type == "mlp":
            input_dim = int(np.prod(self.obs_shape))
            normalize_pixels = self.obs_type == "pixels"
            self.q_net = QNet(
                input_dim,
                self.hidden_dim,
                self.action_dim,
                normalize_pixels=normalize_pixels,
            ).to(self.device)
            self.target_net = QNet(
                input_dim,
                self.hidden_dim,
                self.action_dim,
                normalize_pixels=normalize_pixels,
            ).to(self.device)
        else:
            raise ValueError(
                f"Unknown q_net_type '{self.q_net_type}'. Expected one of: cnn, mlp"
            )
        self.target_net.load_state_dict(self.q_net.state_dict())

        # optimizers
        self.q_net_optim = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)

        # if obs_type == "pixels":
        #     self.encoder_optim = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
        # else:
        #     self.encoder_optim = None

        self.train()
        self.target_net.train()

    def train(self, training=True):
        self.training = training
        # self.encoder.train(training)
        self.q_net.train(training)

    def act(self, obs, step, deterministic=False):
        obs = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        if deterministic or (np.random.rand() > self.epsilon):
            with torch.no_grad():  # probably don't need this as it is done before act
                # q_values = self.q_net(self.encoder(obs))
                q_values = self.q_net(obs)
            action = q_values.argmax().item()
        else:
            action = np.random.randint(self.action_dim)

        return action

    def learn(self, obs, actions, rewards, discount, next_obs, step):
        metrics = dict()
        # print(obs.shape, actions.shape, rewards.shape, next_obs.shape)
        # Update Q network
        # q_values = self.q_net(self.encoder(obs))
        q_values = self.q_net(obs)
        # we unsqueeze(-1) the actions to get shape (batch_size, 1) which matchtes
        # rewards shape of (batch_size, 1). Unsqueeze is not required and alternatively
        # we can make sure rewards to be shape of (batch_size)
        q_values = q_values.gather(1, actions.unsqueeze(-1))

        with torch.no_grad():
            # next_q_values = self.target_net(self.encoder(next_obs))
            next_q_values = self.target_net(next_obs)
            # next_q_values shape is [batch_size, action_dim], getting max(1)[0} will
            # give shape of [batch_size], hence unsqueeze(-1) to get [batch_size, 1]
            # which will match the shape rewards and q_values
            # next_q_values = next_q_values.max(1)[0].view(self.batch_size, 1)
            next_q_values = next_q_values.max(1)[0].unsqueeze(-1)
            # next_q_values = next_q_values.max(1)[0]

            # discount will be zero for terminal states, so we don't need to worry to do
            # any masking
            next_q_values = rewards + self.gamma * discount * next_q_values

        # print(q_values.shape, next_q_values.shape)
        q_loss = F.mse_loss(q_values, next_q_values)

        if self.use_wandb:
            metrics["q_loss"] = q_loss.item()
            metrics["q_val"] = q_values.mean().item()
            metrics["q_target"] = next_q_values.mean().item()

        # if self.encoder_optim is not None:
        #     self.encoder_optim.zero_grad()
        self.q_net_optim.zero_grad()
        q_loss.backward()
        self.q_net_optim.step()
        # if self.encoder_optim is not None:
        #     self.encoder_optim.step()

        return metrics

    def update(self, replay_buffer, step):
        metrics = dict()

        if step % self.update_every_steps != 0:
            return metrics

        batch = replay_buffer.sample()
        obs = batch["obs"].to(self.device).float()
        next_obs = batch["next_obs"].to(self.device).float()
        actions = batch["action"].to(self.device).long().squeeze(-1)
        rewards = batch["reward"].to(self.device).float()
        discount = batch["discount"].to(self.device).float()

        # Update Q network
        metrics.update(self.learn(obs, actions, rewards, discount, next_obs, step))

        # Update target network
        with torch.no_grad():
            utils.soft_update_params(self.q_net, self.target_net, self.tau)

        return metrics
