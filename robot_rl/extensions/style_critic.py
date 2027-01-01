# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Style critics for off-policy learners: the discriminators' reward gets its own Q-functions next to the task's."""

from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Callable
from tensordict import TensorDict
from typing import Any

from robot_rl.modules import TargetNetwork
from robot_rl.storage import ReplayBuffer

from .style import StyleDiscriminators


class StyleCritics(nn.Module):
    """Twin Q-functions of the style reward, and the style push they add to an actor trained on a task critic.

    Style rewards are never stored: a sampled transition is scored by the current discriminators, so old
    transitions follow them as they learn. The actor ascends the task critic plus the style critic, with the style
    gradient rescaled to ``discriminators.weight`` times the task gradient's running magnitude. With
    ``state_weighting`` a state's style push also shrinks by ``1 + cos`` of the angle between the two gradients, so it
    is full where they agree or are unrelated and zero where they are opposite.

    References:
        - Kostrikov et al. "Discriminator-Actor-Critic." ICLR (2019) -- discriminator rewards from replay.
        - Xu et al. "Composite Motion Learning with Task Control." SIGGRAPH (2023) -- one critic per reward.
    """

    def __init__(
        self,
        discriminators: StyleDiscriminators,
        critic_1: nn.Module,
        critic_2: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        learning_rate: float,
        tau: float,
        gamma: float,
        max_grad_norm: float,
        style_gamma: float | None = None,
        scale_momentum: float = 0.01,
        device: str = "cpu",
    ) -> None:
        """Build the targets and the optimizer around the given discriminators and critics.

        Args:
            discriminators: The style reward and its expert data.
            critic_1: First style Q-function.
            critic_2: Second style Q-function.
            optimizer: Optimizer class of the critics.
            learning_rate: Learning rate of the critics.
            tau: Polyak coefficient of their targets.
            gamma: Discount factor of the sampled batches, the task's.
            max_grad_norm: Gradient-norm clip of the critics.
            style_gamma: Discount factor of the style return; None uses ``gamma``. A style reward is never negative, so
                with a long horizon its value is mostly how long the robot stays where some expert pays, which can
                outweigh leaving for the task. A short horizon keeps the push about how to move now.
            scale_momentum: Update rate of the running gradient magnitudes.
            device: Device.
        """
        super().__init__()
        self.device = device
        # a plain reference: the discriminators' state dict carries its own clock and is saved on its own
        self._discriminators_ref = (discriminators,)
        self.critic_1, self.critic_2 = critic_1.to(device), critic_2.to(device)
        self.critic_1_target = TargetNetwork(self.critic_1, tau).to(device)
        self.critic_2_target = TargetNetwork(self.critic_2, tau).to(device)
        self.critic_parameters = [*self.critic_1.parameters(), *self.critic_2.parameters()]
        self.optimizer = optimizer(self.critic_parameters, lr=learning_rate)
        # a batch arrives discounted by gamma; each step is rediscounted by this to its power
        self.rediscount = 1.0 if style_gamma is None else style_gamma / gamma
        self.max_grad_norm = max_grad_norm
        self.scale_momentum = scale_momentum
        # running mean square of each critic's gradient w.r.t. the standardized action noise; negative = no data yet
        self.register_buffer("task_square", torch.full((), -1.0, device=device))
        self.register_buffer("style_square", torch.full((), -1.0, device=device))
        self._states: list[torch.Tensor] = []
        self._gates: list[list[torch.Tensor | None]] = []
        self._stats: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}

    @property
    def discriminators(self) -> StyleDiscriminators:
        """The style reward's discriminators."""
        return self._discriminators_ref[0]

    def train(self, mode: bool = True) -> StyleCritics:
        """Set training mode for the critics and the discriminators."""
        super().train(mode)
        self.discriminators.train(mode)
        return self

    @property
    def reward_groups(self) -> list[str]:
        """Observation groups a style reward is computed from."""
        gates = [g for g in self.discriminators.gate_groups if g is not None]
        return list(dict.fromkeys([*self.discriminators.state_groups, *gates]))

    def record(self, next_obs: TensorDict, terminated: torch.Tensor) -> None:
        """Keep a collected step's style states for the discriminator update and count them in the statistics.

        Args:
            next_obs: Observations after the step, with a timed-out env's own last observation.
            terminated: Envs whose ``next_obs`` belongs to the following episode; they are left out.
        """
        self.critic_1.update_normalization(next_obs)
        self.critic_2.update_normalization(next_obs)
        kept = next_obs.select(*self.reward_groups)[~terminated.view(-1).bool()]
        if kept.batch_size[0] == 0:
            return
        self.discriminators.update_normalization(kept)
        rewards = self.discriminators.compute_rewards(kept)
        for k, name in enumerate(self.discriminators.names):
            self._log(f"Style/{name}_reward", rewards[:, k].mean())
        self._states.append(self.discriminators.get_style_state(kept).clone())
        self._gates.append(self.discriminators.gate_masks(kept))

    def update_discriminators(self) -> dict[str, float]:
        """Train the discriminators on the steps recorded since the last call."""
        if not self._states:
            return {}
        states = torch.cat(self._states)
        gates = [None if g[0] is None else torch.cat(g) for g in zip(*self._gates, strict=True)]  # type: ignore[arg-type]
        self._states, self._gates = [], []
        return self.discriminators.update(states, gates)

    @torch.no_grad()
    def rewards(self, batch: ReplayBuffer.Batch) -> torch.Tensor:
        """Discounted (n-step) style return of a sampled batch under the current discriminators, ``(B,)``."""
        obs, discounts, terminated = batch.step_next_observations, batch.step_discounts, batch.step_terminated
        if obs is None or discounts is None or terminated is None:
            raise ValueError("The replay buffer must be built with step_obs_groups to score style.")
        scores = self.discriminators.compute_rewards(obs.reshape(-1), update_statistics=False)
        per_step = (scores * self.discriminators.stream_weights).sum(dim=-1).view_as(discounts)
        discounts = discounts * self.rediscount ** torch.arange(discounts.shape[1], device=discounts.device)
        # a terminated step's next observation is the next episode's spawn
        return (per_step * (1.0 - terminated.float()) * discounts).sum(dim=-1)

    def update_critics(self, batch: ReplayBuffer.Batch, next_actions: torch.Tensor, discount: torch.Tensor) -> None:
        """One gradient step of both critics toward the style return.

        Args:
            batch: Sampled batch.
            next_actions: The policy's actions at ``batch.next_observations``.
            discount: The task's discount of the bootstrap value, zero after a true termination.
        """
        obs, next_obs = batch.observations, batch.next_observations
        with torch.no_grad():
            rewards = self.rewards(batch)
            steps = batch.effective_n_steps
            discount = discount * self.rediscount ** (1.0 if steps is None else steps.view(-1).float())
            q_next = torch.min(
                self.critic_1_target(next_obs, next_actions), self.critic_2_target(next_obs, next_actions)
            ).view(-1)
            target = rewards + discount * q_next
        q1 = self.critic_1(obs, batch.actions).view(-1)
        q2 = self.critic_2(obs, batch.actions).view(-1)
        loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic_parameters, self.max_grad_norm)
        self.optimizer.step()
        self.critic_1_target.update()
        self.critic_2_target.update()
        self._log("Loss/style_critic", loss)
        self._log("Critic/style_q", q1.mean())

    def action_gradient(
        self, obs: TensorDict, actions: torch.Tensor, task_q: Callable[[torch.Tensor], torch.Tensor], unit: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the direction the actor's actions should move in, and the task value at ``actions``.

        Args:
            obs: Observations.
            actions: The policy's sampled actions.
            task_q: Task value ``(B,)`` of a batch of actions at ``obs``.
            unit: How far each action moves per unit of the policy's standardized noise; the gradients' angle and
                magnitude are measured in noise units, so joints with different ranges count alike.

        Returns:
            The combined gradient ``(B, num_actions)`` in action units and the detached task values.
        """
        leaf = actions.detach().requires_grad_(True)
        with torch.enable_grad():
            q_task = task_q(leaf)
            q_style = torch.min(self.critic_1(obs, leaf), self.critic_2(obs, leaf)).view(-1)
            task = torch.autograd.grad(q_task.sum(), leaf)[0]
            style = torch.autograd.grad(q_style.sum(), leaf)[0]
        with torch.no_grad():
            task_n, style_n = task * unit, style * unit
            self._track("task_square", task_n.square().sum(dim=-1).mean())
            self._track("style_square", style_n.square().sum(dim=-1).mean())
            scale = (self.task_square / self.style_square.clamp_min(1e-20)).sqrt()  # type: ignore[union-attr, operator]
            cos = torch.cosine_similarity(task_n, style_n, dim=-1, eps=1e-12)
            weight = (1.0 + cos).clamp(0.0, 1.0) if self.discriminators.state_weighting else torch.ones_like(cos)
            self._log("Style/gradient_cosine", cos.mean())
            self._log("Style/state_weight", weight.mean())
            self._log("Style/state_weight_below_half", (weight < 0.5).float().mean())
            self._log("Style/gradient_scale", scale)
            combined = task + self.discriminators.weight * scale * weight.unsqueeze(-1) * style
        return combined, q_task.detach()

    def pop_stats(self) -> dict[str, float]:
        """Return the means logged since the last call and clear them."""
        stats = {key: (value / self._counts[key]).item() for key, value in self._stats.items()}
        self._stats, self._counts = {}, {}
        return {**stats, "Style/weight": self.discriminators.weight}

    def forward(self, *args: Any, **kwargs: Any) -> None:
        """Disallow generic forward calls for this module."""
        raise RuntimeError("Forward is not implemented. Use action_gradient / update_critics instead.")

    def _log(self, key: str, value: torch.Tensor) -> None:
        self._stats[key] = self._stats.get(key, 0.0) + value.detach()
        self._counts[key] = self._counts.get(key, 0) + 1

    def _track(self, name: str, value: torch.Tensor) -> None:
        stored = getattr(self, name)
        rate = torch.where(stored < 0, torch.ones_like(stored), torch.full_like(stored, self.scale_momentum))
        stored.lerp_(value, rate)
