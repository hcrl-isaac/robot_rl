# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import copy
import torch
import torch.nn as nn
from collections.abc import Callable, Iterable
from itertools import chain
from tensordict import TensorDict
from typing import Any

from robot_rl.env import VecEnv
from robot_rl.extensions import (
    RandomNetworkDistillation,
    StyleDiscriminators,
    Symmetry,
    resolve_rnd_config,
    resolve_style_config,
    resolve_symmetry_config,
)
from robot_rl.extensions.style_critic import StyleCritics
from robot_rl.models import FuseModel, MLPModel
from robot_rl.models.sequence_estimator import SequenceEstimator
from robot_rl.modules import TargetNetwork
from robot_rl.modules.rnn import HiddenState
from robot_rl.storage import ReplayBuffer
from robot_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer


def _first_slot(state: HiddenState) -> torch.Tensor:
    """Return the ``h`` tensor of a GRU state or an LSTM ``(h, c)`` pair."""
    return state[0] if isinstance(state, tuple) else state  # type: ignore[return-value]


def _param_grad_norm(params: Iterable[torch.Tensor]) -> torch.Tensor:
    """Return the total L2 gradient norm over ``params`` (zero if none has a gradient)."""
    grads = [p.grad.norm() for p in params if p.grad is not None]
    return torch.stack(grads).norm() if grads else torch.zeros(())


class SAC:
    """Soft Actor-Critic (SAC) algorithm.

    Reference:
        - Haarnoja et al. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a
          Stochastic Actor." arXiv preprint arXiv:1801.01290 (2018).
        - Sabatini et al. "Bridging the Gap: Enabling Soft Actor Critic for High Performance Legged
          Locomotion." arXiv preprint arXiv:2605.24975 (2026).
    """

    def __init__(
        self,
        actor: MLPModel,
        critic_1: FuseModel,
        critic_2: FuseModel,
        replay_buffer: ReplayBuffer,
        num_actions: int,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        actor_learning_rate: float = 1e-3,
        critic_learning_rate: float = 1e-3,
        alpha_learning_rate: float = 1e-3,
        actor_optimizer: str = "adam",
        critic_optimizer: str = "adam",
        auto_alpha: bool = True,
        alpha: float = 0.05,
        tau: float = 0.005,
        gamma: float = 0.99,
        target_entropy_scale: float = 1.0,
        backup_entropy: bool = True,
        max_grad_norm: float = 1.0,
        policy_frequency: int = 1,
        n_steps: int = 1,
        seq_len: int = 16,
        burn_in: int = 8,
        num_windows: int | None = None,
        critic_sees_hidden: bool = False,
        critic_on_actor_windows: bool = False,
        window_episode_start: bool = False,
        aux_obs_group: str | None = None,
        aux_loss_weight: float = 1.0,
        attn_target_group: str | None = None,
        attn_loss_weight: float = 1.0,
        estimator: SequenceEstimator | None = None,
        estimator_obs_group: str | None = None,
        estimator_view_group: str | None = None,
        window_priority_group: str | None = None,
        window_priority: float = 1.0,
        window_priority_anneal_updates: int = 0,
        estimator_learning_rate: float = 1e-3,
        compile_mode: str | None = None,
        encoder_bf16: bool = False,
        compile_encoder: bool = False,
        cudnn_benchmark: bool = True,
        encoder_channels_last: bool = True,
        allow_tf32: bool = False,
        device: str = "cpu",
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        style_cfg: dict | None = None,
        style_gamma: float | None = None,
        style_critics: tuple[FuseModel, FuseModel] | None = None,
        multi_gpu_cfg: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the SAC algorithm. See the module docstring for the design."""
        self.device = device
        # bf16 autocast of the recurrent actor's encoding in the updates (image encoders); heads and log-probs stay fp32
        self.encoder_bf16 = encoder_bf16 and str(device).startswith("cuda")
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND (intrinsic reward) -- optional, shared extension (owns its own predictor optimizer).
        self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg) if rnd_cfg else None

        # Symmetry augmentation -- optional, shared extension.
        if symmetry_cfg is not None and (actor.is_recurrent or critic_1.is_recurrent):
            raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
        self.symmetry = Symmetry(**symmetry_cfg) if symmetry_cfg else None

        # Style discriminators with their own critics -- optional.
        self.style: StyleCritics | None = None
        if style_cfg is not None and style_critics is not None:
            if actor.is_recurrent or self.is_multi_gpu:
                raise ValueError("Style critics support feedforward actors on a single GPU only.")
            self.style = StyleCritics(
                StyleDiscriminators(device=device, **style_cfg),
                *style_critics,
                optimizer=resolve_optimizer(critic_optimizer),  # type: ignore[arg-type]
                learning_rate=critic_learning_rate,
                tau=tau,
                gamma=gamma,
                style_gamma=style_gamma,
                max_grad_norm=max_grad_norm,
                device=device,
            )

        # Models
        self.actor = actor.to(device)
        on_cuda = str(device).startswith("cuda")
        if on_cuda and getattr(self.actor, "cnns", None):
            # the update's conv shapes are fixed, so cuDNN's per-shape algorithm search pays for itself at once
            torch.backends.cudnn.benchmark = torch.backends.cudnn.benchmark or cudnn_benchmark
            if encoder_channels_last:
                # NHWC weights let cuDNN skip the per-call NCHW<->NHWC transposes around every bf16 conv
                for cnn in self.actor.cnns.values():
                    cnn.to(memory_format=torch.channels_last)
        if allow_tf32 and on_cuda:
            # process-wide: TF32 matmuls and convs carry ~1e-3 relative error
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if compile_encoder and on_cuda:
            # in place, so the state-dict keys and checkpoints are unchanged
            for cnn in getattr(self.actor, "cnns", {}).values():
                cnn.compile()
        self.critic_1 = critic_1.to(device)
        self.critic_2 = critic_2.to(device)
        self.critic_1_target = TargetNetwork(self.critic_1, tau).to(device)
        self.critic_2_target = TargetNetwork(self.critic_2, tau).to(device)

        # Replay buffer
        self.replay_buffer = replay_buffer
        self.transition = ReplayBuffer.Transition()

        # Hyperparameters
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.gamma = gamma
        self.auto_alpha = auto_alpha
        # with log-probs above zero the entropy term in the backup is a per-step cost, which pays early terminations
        self.backup_entropy = backup_entropy
        self.alpha = alpha
        self.actor_learning_rate = actor_learning_rate
        self.policy_frequency = policy_frequency
        self.n_steps = n_steps
        self.max_grad_norm = max_grad_norm
        # Recurrent actors train on contiguous windows: `burn_in` steps re-derive the stale stored
        # state without gradients, then `seq_len` steps carry the loss.
        self.recurrent = actor.is_recurrent
        self.seq_len = seq_len
        self.burn_in = burn_in
        # windows per actor update; None sizes them so the loss steps add up to one minibatch
        self.num_windows = num_windows
        # the critics read the actor's (detached) recurrent latent and train on the actor's own windows, so an
        # action is valued given the memory that produced it, at the latents the actor update queries
        self.critic_sees_hidden = bool(critic_sees_hidden) and self.recurrent
        # the critics train on the actor's loss steps, bootstrapping through its own unroll, instead of on a
        # separate flat batch: the window encoding is shared, at the cost of correlated critic samples
        self.critic_on_actor_windows = bool(critic_on_actor_windows) and self.recurrent
        if self.critic_on_actor_windows and (self.critic_sees_hidden or attn_target_group is not None):
            # the attention loss reads the last forward, which the window's no-grad extension would overwrite
            raise ValueError("critic_on_actor_windows excludes critic_sees_hidden and attn_target_group.")
        self.window_episode_start = window_episode_start
        # supervised target for the recurrent actor's aux head (e.g. privileged ball position)
        self.aux_obs_group = aux_obs_group
        self.aux_loss_weight = aux_loss_weight
        # (u, v, visible) target cell for an attention actor's cross-modal attention
        self.attn_target_group = attn_target_group
        self.attn_loss_weight = attn_loss_weight
        # a separate supervised estimator of a privileged group, fed to no network; the view group's last
        # column flags the steps where the actor saw the quantity, so masked and visible error log apart
        self.estimator = estimator.to(device) if estimator is not None else None
        self.estimator_obs_group = estimator_obs_group
        self.estimator_view_group = estimator_view_group
        # recurrent windows where the seen flag in this group drops are drawn `window_priority` times as often,
        # annealed linearly to uniform over `window_priority_anneal_updates` updates (0 keeps it fixed)
        self.window_priority_group = window_priority_group
        self.window_priority = window_priority
        self.window_priority_anneal_updates = window_priority_anneal_updates
        self._num_recurrent_updates = 0
        if self.estimator is not None and self.is_multi_gpu:
            raise ValueError("The supervised estimator is single-GPU only.")
        self.estimator_optimizer = (
            torch.optim.Adam(self.estimator.parameters(), lr=estimator_learning_rate)
            if self.estimator is not None
            else None
        )
        # mean |h| over rollout steps since the last update, to compare against the training-side state
        self._rollout_hidden_abs = torch.zeros((), device=device)
        self._rollout_hidden_steps = 0
        self._last_critic_losses = (0.0, 0.0)
        self.update_step = 0
        self.intrinsic_rewards: torch.Tensor | None = None

        self.target_entropy = -target_entropy_scale * num_actions

        # Temperature (log-space); learned against the target entropy when auto_alpha.
        self.log_alpha = torch.log(torch.tensor(self.alpha, device=self.device)).detach().clone()
        self.log_alpha.requires_grad_(auto_alpha)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_learning_rate) if auto_alpha else None

        # Optimizers over the trainable (online) parameters. Target params are frozen and excluded.
        self.actor_parameters = [p for p in self.actor.parameters() if p.requires_grad]
        self.critic_parameters = [
            p for p in chain(self.critic_1.parameters(), self.critic_2.parameters()) if p.requires_grad
        ]
        self.actor_optimizer = resolve_optimizer(actor_optimizer)(self.actor_parameters, lr=actor_learning_rate)
        self.critic_optimizer = resolve_optimizer(critic_optimizer)(self.critic_parameters, lr=critic_learning_rate)

        # Apply torch.compile to the forward+loss+backward paths.
        if compile_mode not in (None, "eager", "none") and not self.recurrent:
            self._critic_losses_and_backward = torch.compile(self._critic_losses_and_backward, mode=compile_mode)
            if self.style is None:  # the style push differentiates twice inside, which compile does not trace
                self._actor_loss_and_backward = torch.compile(self._actor_loss_and_backward, mode=compile_mode)

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample a stochastic action and record the transition's observation/action."""
        if self.recurrent:
            # the state that PRODUCES this action, captured before the forward advances it
            hs = self.actor.get_hidden_state(batch_size=obs.batch_size[0], device=self.device)
            self.transition.hidden_state = tuple(h.clone() for h in hs) if isinstance(hs, tuple) else hs.clone()
            self._rollout_hidden_abs += _first_slot(hs).detach().abs().mean()
            self._rollout_hidden_steps += 1
        with torch.no_grad():
            action = self.actor(obs, stochastic_output=True)
        self.transition.observations = obs
        self.transition.actions = action
        return action

    def process_env_step(self, next_obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record a step and insert the transition into the replay buffer.

        Handles the off-policy timeout distinction: on a *timeout* the true (pre-reset) next observation comes
        from ``extras['time_outs_obs']`` and the bootstrap continues (``next_terminated=0``); on a true
        *termination* the bootstrap is masked out. Degrades gracefully (uses ``next_obs`` as-is) when the env
        does not provide ``time_outs``/``time_outs_obs``.
        """
        num_envs = dones.shape[0]
        dones_bool = dones.view(-1).bool().to(self.device)

        if "time_outs" in extras and extras["time_outs"] is not None:
            time_outs = extras["time_outs"].view(-1).bool().to(self.device)
            if extras.get("time_outs_obs") is not None:
                # the mask must carry one trailing singleton per feature dim of each group: (N, 1) for a
                # flat obs, (N, 1, 1, 1) for an image. A fixed (N, 1) right-aligns against a 4D group and
                # collides with its height instead of broadcasting.
                def _mask_for(value: torch.Tensor) -> torch.Tensor:
                    return time_outs.view(-1, *([1] * (value.dim() - 1)))

                true_next_obs = TensorDict(
                    {
                        key: torch.where(
                            _mask_for(next_obs[key]),
                            extras["time_outs_obs"][key].to(self.device),
                            next_obs[key],
                        )
                        for key in next_obs.keys()  # noqa: SIM118 -- TensorDict iterates its batch dim, not keys
                    },
                    batch_size=next_obs.batch_size,
                )
            else:
                true_next_obs = next_obs
            next_terminated = dones_bool & ~time_outs
        else:
            true_next_obs = next_obs
            next_terminated = dones_bool

        # Update normalizers on the observed next states.
        self.actor.update_normalization(true_next_obs)
        self.critic_1.update_normalization(true_next_obs)
        self.critic_2.update_normalization(true_next_obs)
        if self.rnd:
            self.rnd.update_normalization(true_next_obs)

        if self.style is not None:
            self.style.record(true_next_obs, next_terminated)

        rew = rewards.clone().to(self.device)
        if self.rnd:
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(true_next_obs)
            rew = rew + self.intrinsic_rewards

        self.transition.rewards = rew
        self.transition.next_observations = true_next_obs
        self.transition.dones = dones_bool
        self.transition.next_terminated = next_terminated.byte()
        # SAC carries no latent context; provide an empty (z_dim=0) tensor for the shared buffer.
        self.transition.context = torch.zeros(num_envs, 0, device=self.device)

        self.replay_buffer.add_transitions(self.transition)
        self.transition.clear()
        if self.recurrent:
            self.actor.reset(dones_bool)

    def update(self) -> dict:
        """Run the off-policy SAC updates over sampled mini-batches; returns mean losses."""
        if self.recurrent:
            return self._update_recurrent()
        # losses add up on the device and are read once at the end: a read per minibatch stalls the host
        mean_critic_1_loss = torch.zeros((), device=self.device)
        mean_critic_2_loss = torch.zeros((), device=self.device)
        mean_actor_loss = torch.zeros((), device=self.device)
        mean_alpha_loss = torch.zeros((), device=self.device)
        mean_rnd_loss = torch.zeros((), device=self.device) if self.rnd else None
        mean_logp = torch.zeros((), device=self.device)
        mean_reward = torch.zeros((), device=self.device)
        num_actor_updates = 0
        style_dict = self.style.update_discriminators() if self.style is not None else {}

        n_updates = self.num_learning_epochs * self.num_mini_batches
        for _ in range(n_updates):
            batch = self.replay_buffer.sample_mini_batch(self.device)
            obs_b = batch.observations
            next_obs_b = batch.next_observations
            actions_b = batch.actions
            rewards_b = batch.rewards.view(-1)
            not_terminated = 1.0 - batch.next_terminated.view(-1).float()

            # Critic update -- bootstrapped target with entropy and n-step discount.
            critic_1_loss, critic_2_loss = self._update_critics(
                batch, obs_b, next_obs_b, actions_b, rewards_b, not_terminated
            )

            # Alpha and actor updates, delayed by policy_frequency.
            new_actions, logp = self.actor.act_and_log_prob(obs_b)
            mean_logp += logp.detach().mean()
            mean_reward += rewards_b.mean()

            if self.auto_alpha:
                alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                if self.is_multi_gpu and self.log_alpha.grad is not None:
                    torch.distributed.all_reduce(self.log_alpha.grad, op=torch.distributed.ReduceOp.SUM)
                    self.log_alpha.grad /= self.gpu_world_size
                self.alpha_optimizer.step()
                mean_alpha_loss += alpha_loss.detach()

            if self.update_step % self.policy_frequency == 0:
                for p in self.critic_parameters:
                    p.requires_grad_(False)
                actor_loss = self._update_actor(obs_b, new_actions, logp)
                for p in self.critic_parameters:
                    p.requires_grad_(True)
                mean_actor_loss += actor_loss
                num_actor_updates += 1

            # Soft-update the target critics.
            self.critic_1_target.update()
            self.critic_2_target.update()

            # RND predictor update (RND owns its optimizer).
            if self.rnd:
                rnd_loss = self.rnd.compute_loss(obs_b)
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters(list(self.rnd.predictor.parameters()))
                self.rnd.optimizer.step()
                mean_rnd_loss += rnd_loss.detach()

            mean_critic_1_loss += critic_1_loss
            mean_critic_2_loss += critic_2_loss
            self.update_step += 1

        if self.auto_alpha:
            self.alpha = self.log_alpha.exp().item()
        loss_dict = {
            "Loss/critic_1": mean_critic_1_loss.item() / n_updates,
            "Loss/critic_2": mean_critic_2_loss.item() / n_updates,
            "Loss/actor": mean_actor_loss.item() / max(num_actor_updates, 1),
            "Loss/alpha": mean_alpha_loss.item() / n_updates if self.auto_alpha else 0.0,
            "Train/alpha": self.alpha,
            "Actor/logp": mean_logp.item() / n_updates,
            "Critic/reward": mean_reward.item() / n_updates,
        }
        if self.style is not None:
            loss_dict.update({**style_dict, **self.style.pop_stats()})
        if self.rnd:
            loss_dict["Loss/rnd"] = mean_rnd_loss.item() / n_updates
        return loss_dict

    def _update_recurrent(self) -> tuple[dict, dict]:
        """SAC updates for a recurrent actor; returns mean losses and diagnostics.

        The critics are feedforward, so they train on independent transitions exactly as in the plain
        update; their bootstrap action comes from the actor holding the state stepped from the stored
        one; with ``critic_on_actor_windows`` they train on the actor's loss steps instead. The actor trains on
        contiguous windows replayed from their stored starting state: the burn-in prefix under no-grad, then
        the loss steps, with the state zeroed at every episode start.
        """
        sums = {"critic_1": 0.0, "critic_2": 0.0, "actor": 0.0, "alpha": 0.0}
        diag: dict[str, float] = {}
        counts: dict[str, int] = {}

        def _acc(key: str, value: torch.Tensor | float) -> None:
            # sums stay on the device and are read once at the end: a read per minibatch stalls the host
            value = value.detach() if isinstance(value, torch.Tensor) else value
            diag[key] = diag.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1

        def _acc_diag(key: str, value: torch.Tensor | float) -> None:
            if num_updates == 0:
                _acc(key, value)

        num_updates = 0
        num_actor_updates = 0
        for _ in range(self.num_learning_epochs * self.num_mini_batches):
            batch = self.replay_buffer.sample_sequences(
                self.seq_len,
                self.burn_in,
                self.device,
                num_windows=self.num_windows,
                priority_group=self.window_priority_group,
                priority=self._current_window_priority(),
                episode_start=self.window_episode_start,
                next_observations=self.critic_1.obs_groups if self.critic_on_actor_windows else self.critic_sees_hidden,
                extend=self.n_steps - 1 if self.critic_on_actor_windows else 0,
            )
            if batch is None:
                break
            full_batch = batch
            if self.critic_on_actor_windows:
                batch = _window_head(batch, batch.burn_in + self.seq_len)
            elif not self.critic_sees_hidden:
                self._update_critics_recurrent(_acc)
            if self.estimator is not None:
                self._update_estimator(batch, _acc)

            burn = batch.burn_in
            obs, resets = batch.observations, batch.resets
            if self.window_priority_group is not None:
                seen = obs[self.window_priority_group][..., -1] > 0.5
                lost = seen[:-1] & ~seen[1:] & ~(resets[1:] > 0)
                _acc("Recurrent/window_loses_view", lost[max(burn - 1, 0) :].any(dim=0).float().mean())
            train_obs, train_resets = obs[burn:], resets[burn:]
            seq_len, batch_size = train_obs.batch_size
            flat = seq_len * batch_size
            flat_obs = train_obs.reshape(flat)
            actions_b = batch.actions[burn:].reshape(flat, -1)
            with torch.no_grad():
                h0 = batch.init_hidden
                if burn > 0:
                    with self._encoder_autocast():
                        _, h0 = self.actor.encode_sequence(obs[:burn], h0, resets[:burn])
                    h0 = _to_float(h0)
                if num_updates == 0:
                    # diagnostics only: one window batch per call measures the same quantities
                    self._recurrent_state_diagnostics(batch, h0, _acc)
            if self.critic_sees_hidden:
                self._update_critics_on_windows(batch, h0, _acc)

            # Alpha and actor on the window; gradients stop at the burn-in boundary.
            with self._encoder_autocast():
                if self.critic_on_actor_windows:
                    latent, h_end, states = self.actor.encode_sequence_with_states(train_obs, h0, train_resets)
                else:
                    latent, _ = self.actor.encode_sequence(train_obs, h0, train_resets)
            if self.critic_on_actor_windows:
                self._update_critics_on_actor_windows(full_batch, latent, h_end, states, _acc)
            latent = latent.float().reshape(flat, -1)
            new_actions, logp = self.actor.act_and_log_prob_from_latent(latent)
            logp = logp.reshape(-1)
            with torch.no_grad():
                _acc("Actor/logp", logp.mean())
                attn_entropy = getattr(self.actor, "attention_entropy", lambda: None)()
                if attn_entropy is not None:
                    _acc("Actor/attn_entropy", attn_entropy)
                # sign of the auto-alpha drive: > 0 means entropy is below target and alpha will rise
                _acc("Actor/entropy_gap", (logp + self.target_entropy).mean())
            if self.auto_alpha:
                alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                if self.is_multi_gpu and self.log_alpha.grad is not None:
                    torch.distributed.all_reduce(self.log_alpha.grad, op=torch.distributed.ReduceOp.SUM)
                    self.log_alpha.grad /= self.gpu_world_size
                self.alpha_optimizer.step()
                sums["alpha"] += alpha_loss.detach()
            if self.update_step % self.policy_frequency == 0:
                for p in self.critic_parameters:
                    p.requires_grad_(False)
                pi_in = self._critic_input(new_actions, latent)
                q1_pi = self.critic_1(flat_obs, pi_in).view(-1)
                q2_pi = self.critic_2(flat_obs, pi_in).view(-1)
                min_q_pi = torch.min(q1_pi, q2_pi)
                rl_term = (self.log_alpha.exp().detach() * logp - min_q_pi).mean()
                actor_loss = rl_term
                if self.aux_obs_group is not None:
                    target = train_obs[self.aux_obs_group].reshape(flat, -1)
                    pred = self.actor.aux_prediction(latent)  # type: ignore[attr-defined]
                    aux_loss = nn.functional.mse_loss(pred, target)
                    actor_loss = actor_loss + self.aux_loss_weight * aux_loss
                    _acc("Loss/actor_aux", aux_loss.detach())
                    _acc("Loss/actor_rl", rl_term.detach())
                    _acc("Actor/aux_abs_err", (pred - target).detach().abs().mean())
                    err = (pred - target).detach()
                    r2 = 1.0 - err.pow(2).mean(0) / target.var(0, unbiased=False).clamp_min(1e-8)
                    _acc("Actor/aux_r2", r2.mean())
                    for i in range(r2.numel()):
                        _acc(f"Actor/aux_r2/{i}", r2[i])
                    if num_updates == 0:
                        # how hard each loss pulls the shared latent, to set the aux weight; the RL path runs through
                        # compiled modules, so its share is read off the total in a hook on the real backward
                        g_aux = torch.autograd.grad(self.aux_loss_weight * aux_loss, latent, retain_graph=True)[0]
                        _acc("Actor/grad_norm_latent_aux", g_aux.norm())
                        latent.register_hook(
                            lambda g, g_aux=g_aux: _acc("Actor/grad_norm_latent_rl", (g - g_aux).norm())
                        )
                if self.attn_target_group is not None:
                    uvv = train_obs[self.attn_target_group].reshape(flat, -1)
                    visible = uvv[:, 2]
                    log_p = self.actor.attention_target_log_prob(uvv[:, :2])  # type: ignore[attr-defined]
                    attn_loss = -(log_p * visible).sum() / visible.sum().clamp(min=1.0)
                    actor_loss = actor_loss + self.attn_loss_weight * attn_loss
                    _acc("Loss/actor_attn", attn_loss.detach())
                    _acc(
                        "Actor/attn_target_prob", (log_p.detach().exp() * visible).sum() / visible.sum().clamp(min=1.0)
                    )
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters(self.actor_parameters)
                _acc("Actor/grad_norm", nn.utils.clip_grad_norm_(self.actor_parameters, self.max_grad_norm))
                _acc_diag("Actor/grad_norm_rnn", _param_grad_norm(self.actor.rnn.parameters()))  # type: ignore[attr-defined]
                if hasattr(self.actor, "cnns"):
                    _acc_diag("Actor/grad_norm_cnn", _param_grad_norm(self.actor.cnns.parameters()))
                self.actor_optimizer.step()
                for p in self.critic_parameters:
                    p.requires_grad_(True)
                if num_updates == 0:
                    with torch.no_grad():
                        # policy-action Q minus data-action Q: a growing gap is the actor exploiting critic error
                        data_in = self._critic_input(actions_b, latent)
                        q_data = torch.min(self.critic_1(flat_obs, data_in), self.critic_2(flat_obs, data_in)).view(-1)
                        _acc("Critic/q_pi_gap", (min_q_pi - q_data).mean())
                sums["actor"] += actor_loss.detach()
                num_actor_updates += 1
            self.critic_1_target.update()
            self.critic_2_target.update()
            sums["critic_1"] += self._last_critic_losses[0]
            sums["critic_2"] += self._last_critic_losses[1]
            self.update_step += 1
            num_updates += 1
        if self.window_priority_group is not None:
            _acc("Recurrent/window_priority", self._current_window_priority())
            self._num_recurrent_updates += 1
        with torch.no_grad():
            # the flat and window samplers must agree with the buffer on the mean reward; a gap is a sampling bug
            n = len(self.replay_buffer)
            _acc("Buffer/reward_all", self.replay_buffer.rewards[:n].float().mean())
            flat = self.replay_buffer.sample_mini_batch(self.device, obs_groups=())
            _acc("Buffer/reward_flat_sample", flat.rewards.float().mean())
            win = self.replay_buffer.sample_sequences(
                self.seq_len,
                self.burn_in,
                self.device,
                episode_start=self.window_episode_start,
                next_observations=False,
            )
            if win is not None:
                _acc("Buffer/reward_window_sample", win.rewards.float().mean())
        if self._rollout_hidden_steps > 0:
            _acc("Recurrent/hidden_abs_rollout", self._rollout_hidden_abs / self._rollout_hidden_steps)
            self._rollout_hidden_abs.zero_()
            self._rollout_hidden_steps = 0
        if self.auto_alpha:
            self.alpha = self.log_alpha.exp().item()
        sums = {k: float(v) for k, v in sums.items()}
        n = max(num_updates, 1)
        losses = {
            "Loss/critic_1": sums["critic_1"] / n,
            "Loss/critic_2": sums["critic_2"] / n,
            "Loss/actor": sums["actor"] / max(num_actor_updates, 1),
            "Loss/alpha": sums["alpha"] / n if self.auto_alpha else 0.0,
            "Train/alpha": self.alpha,
        }
        return losses, {k: float(v) / counts[k] for k, v in diag.items()}

    def _current_window_priority(self) -> float:
        """Return the window-priority weight for this update, annealed linearly to 1."""
        if self.window_priority_group is None or self.window_priority_anneal_updates <= 0:
            return self.window_priority
        frac = min(1.0, self._num_recurrent_updates / self.window_priority_anneal_updates)
        return self.window_priority + frac * (1.0 - self.window_priority)

    def _critic_input(self, actions: torch.Tensor, latent: torch.Tensor | None) -> torch.Tensor:
        """Fuse the critics' input: the action, plus the actor's detached latent when the critics read it."""
        if not self.critic_sees_hidden:
            return actions
        return torch.cat([actions, latent.detach()], dim=-1)

    def _update_critics_on_windows(
        self, batch: ReplayBuffer.SequenceBatch, h0: HiddenState, acc: Callable[[str, torch.Tensor | float], None]
    ) -> None:
        """One twin-critic step on the loss steps of the actor's windows, with the actor's latents as input.

        The latent at each step comes from the same window unroll the actor trains on; the bootstrap latent is one
        more recurrent step through the stored next observation, so a timeout bootstraps through its true next state.
        """
        burn = batch.burn_in
        obs, next_obs, resets = batch.observations[burn:], batch.next_observations[burn:], batch.resets[burn:]
        seq_len, batch_size = obs.batch_size
        flat = seq_len * batch_size
        with torch.no_grad():
            latent, _, states = self.actor.encode_sequence_with_states(obs, h0, resets)  # type: ignore[attr-defined]
            latent = latent.reshape(flat, -1)
            # (L, layers, B, H) -> (layers, L*B, H): each step's post-step state, flat like the observations
            if isinstance(states, tuple):
                state_flat = tuple(st.permute(1, 0, 2, 3).reshape(st.shape[1], flat, -1) for st in states)
            else:
                state_flat = states.permute(1, 0, 2, 3).reshape(states.shape[1], flat, -1)
            flat_next_obs = next_obs.reshape(flat)
            next_latent = self.actor.encode_step(flat_next_obs, state_flat)
            next_actions, next_logp = self.actor.act_and_log_prob_from_latent(next_latent)
            next_in = self._critic_input(next_actions, next_latent)
            q1_t = self.critic_1_target(flat_next_obs, next_in).view(-1)
            q2_t = self.critic_2_target(flat_next_obs, next_in).view(-1)
            min_q_t = torch.min(q1_t, q2_t) - self._backup_alpha() * next_logp
            rewards = batch.rewards[burn:].reshape(-1)
            not_terminated = 1.0 - batch.next_terminated[burn:].reshape(-1).float()
            target_q = rewards + self.gamma * not_terminated * min_q_t
        flat_obs = obs.reshape(flat)
        data_in = self._critic_input(batch.actions[burn:].reshape(flat, -1), latent)
        self._critic_step(flat_obs, data_in, target_q, rewards, acc)

    def _encoder_autocast(self) -> contextlib.AbstractContextManager:
        """bf16 autocast for the actor's encoding when ``encoder_bf16`` is on; a no-op otherwise."""
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.encoder_bf16)

    def _update_critics_recurrent(self, acc: Callable[[str, torch.Tensor | float], None]) -> None:
        """One twin-critic step on independent transitions, bootstrapping through the recurrent actor.

        The next-state action is sampled with the state the actor reaches from the pre-step state stored at
        the bootstrap step (the n-th step of an n-step sample) through that step's observation, which is the
        rollout state up to staleness.
        """
        # the start step's actor groups are read only when the critics take the actor's latent there
        groups = set(self.critic_1.obs_groups)
        if self.critic_sees_hidden:
            groups |= {*self.actor.obs_groups, *getattr(self.actor, "obs_groups_2d", [])}
        batch = self.replay_buffer.sample_mini_batch(self.device, obs_groups=groups)
        target_q, latent_b = self._flat_critic_target(batch)
        data_in = self._critic_input(batch.actions, latent_b)
        self._critic_step(batch.observations, data_in, target_q, batch.rewards.view(-1), acc)

    @torch.no_grad()
    def _flat_critic_target(self, batch: ReplayBuffer.Batch) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a flat (n-step) batch's targets, and the actor's start-step latent if the critics read it."""
        obs_b, next_obs_b = batch.observations, batch.next_observations
        rewards_b = batch.rewards.view(-1)
        not_terminated = 1.0 - batch.next_terminated.view(-1).float()
        boot_obs = batch.bootstrap_observations if batch.bootstrap_observations is not None else obs_b
        boot_hidden = batch.bootstrap_hidden if batch.bootstrap_hidden is not None else batch.hidden
        with self._encoder_autocast():
            h_next = self.actor.step_state(boot_obs, boot_hidden)
            next_latent = self.actor.encode_step(next_obs_b, h_next)
        h_next, next_latent = _to_float(h_next), next_latent.float()
        next_actions, next_logp = self.actor.act_and_log_prob_from_latent(next_latent)
        next_in = self._critic_input(next_actions, next_latent)
        q1_t = self.critic_1_target(next_obs_b, next_in).view(-1)
        q2_t = self.critic_2_target(next_obs_b, next_in).view(-1)
        min_q_t = torch.min(q1_t, q2_t) - self._backup_alpha() * next_logp
        target_q = rewards_b + self._bootstrap_discount(batch) * not_terminated * min_q_t
        with self._encoder_autocast():
            latent_b = self.actor.encode_step(obs_b, batch.hidden).float() if self.critic_sees_hidden else None
        return target_q, latent_b

    def _critic_step(
        self,
        obs: TensorDict,
        data_in: torch.Tensor,
        target_q: torch.Tensor,
        rewards: torch.Tensor,
        acc: Callable[[str, torch.Tensor | float], None],
    ) -> None:
        """One twin-critic gradient step of ``Q(obs, data_in)`` toward ``target_q``, logging its diagnostics."""
        q1 = self.critic_1(obs, data_in).view(-1)
        q2 = self.critic_2(obs, data_in).view(-1)
        critic_1_loss = nn.functional.mse_loss(q1, target_q)
        critic_2_loss = nn.functional.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad()
        (critic_1_loss + critic_2_loss).backward()
        if self.is_multi_gpu:
            self.reduce_parameters(self.critic_parameters)
        acc("Critic/grad_norm", nn.utils.clip_grad_norm_(self.critic_parameters, self.max_grad_norm))
        self.critic_optimizer.step()
        self._last_critic_losses = (critic_1_loss.detach(), critic_2_loss.detach())
        with torch.no_grad():
            acc("Critic/q_data", q1.mean())
            acc("Critic/q_target", target_q.mean())
            acc("Critic/td_abs", (q1 - target_q).abs().mean())
            acc("Critic/reward", rewards.mean())

    def _update_critics_on_actor_windows(
        self,
        batch: ReplayBuffer.SequenceBatch,
        latent: torch.Tensor,
        state: HiddenState,
        states: HiddenState,
        acc: Callable[[str, torch.Tensor | float], None],
    ) -> None:
        """One twin-critic step on the actor's loss steps, from the actor's own (detached) unroll of them.

        Args:
            batch: The window batch, extended by ``n_steps - 1`` steps past the loss steps.
            latent: The actor's head input over the loss steps, ``(seq_len, B, latent)``.
            state: The actor's state after the last loss step.
            states: The state after every loss step, ``(seq_len, layers, B, hidden)``.
            acc: Diagnostics accumulator.
        """
        flat_obs, actions, target_q, rewards = self._window_critic_target(batch, latent, state, states)
        self._critic_step(flat_obs, actions, target_q, rewards, acc)

    @torch.no_grad()
    def _window_critic_target(
        self, batch: ReplayBuffer.SequenceBatch, latent: torch.Tensor, state: HiddenState, states: HiddenState
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the loss steps' n-step targets, bootstrapped through the actor's window unroll.

        Each return stops at its first episode end, as the flat n-step sampler's does. The bootstrap latent is the
        unroll's next step, except where the next stored observation differs from it (an episode end, or the
        window's last step): there the stored next observation is encoded once more from the unroll's state.

        Returns:
            The loss steps' observations and actions (flat), their targets and their n-step returns.
        """
        burn, seq_len, n = batch.burn_in, self.seq_len, self.n_steps
        lat, sts = latent.detach().float(), _to_float(_detach(states))
        if n > 1:
            tail = slice(burn + seq_len, None)
            with self._encoder_autocast():
                lat_x, _, sts_x = self.actor.encode_sequence_with_states(  # type: ignore[attr-defined]
                    batch.observations[tail], _to_float(_detach(state)), batch.resets[tail]
                )
            lat, sts = torch.cat([lat, lat_x.float()]), _cat_states(sts, _to_float(sts_x))
        num_windows = lat.shape[1]
        dones = batch.dones[burn:]
        returns, horizon, final = _window_nstep_returns(batch.rewards[burn:], dones, seq_len, n, self.gamma)

        next_lat = torch.cat([lat[1:], torch.zeros_like(lat[:1])])
        fresh = dones > 0
        fresh[-1] = True
        k, b = fresh.nonzero(as_tuple=True)
        count = k.numel()
        # pad to a multiple of 256 so the encoder sees few distinct batch sizes (each a compile and a cuDNN search)
        pad = -count % 256
        k, b = torch.cat([k, k[:1].expand(pad)]), torch.cat([b, b[:1].expand(pad)])
        actor_groups = [*self.actor.obs_groups, *getattr(self.actor, "obs_groups_2d", [])]
        storage = batch.indices.device
        idx = batch.indices[burn:][k.to(storage), b.to(storage)]
        x_obs = self.replay_buffer.read_next_observations(idx, self.device, actor_groups)
        with self._encoder_autocast():
            x_lat = self.actor.encode_step(x_obs, _state_at(sts, k, b))
        next_lat[k[:count], b[:count]] = x_lat[:count].float()

        cols = torch.arange(num_windows, device=lat.device).expand(seq_len, -1)
        boot_latent = next_lat[final, cols].reshape(seq_len * num_windows, -1)
        boot_obs = batch.next_observations[burn:][final, cols].reshape(seq_len * num_windows)
        next_actions, next_logp = self.actor.act_and_log_prob_from_latent(boot_latent)
        q1_t = self.critic_1_target(boot_obs, next_actions).view(-1)
        q2_t = self.critic_2_target(boot_obs, next_actions).view(-1)
        min_q_t = torch.min(q1_t, q2_t) - self._backup_alpha() * next_logp
        not_terminated = 1.0 - batch.next_terminated[burn:].squeeze(-1)[final, cols].reshape(-1).float()
        returns = returns.reshape(-1)
        target_q = returns + self.gamma ** horizon.reshape(-1).float() * not_terminated * min_q_t
        loss = slice(burn, burn + seq_len)
        flat_obs = batch.observations[loss].reshape(seq_len * num_windows)
        actions = batch.actions[loss].reshape(seq_len * num_windows, -1)
        return flat_obs, actions, target_q, returns

    def _recurrent_state_diagnostics(
        self, batch: ReplayBuffer.SequenceBatch, h0: HiddenState, acc: Callable[[str, torch.Tensor | float], None]
    ) -> None:
        """Hidden-state health of one window batch, from the re-derived state at the loss boundary.

        ``state_staleness`` compares that state with the one the rollout actor actually held there, over
        windows whose burn-in stayed inside one episode; ``init_carryover`` is how much of it still
        depends on the stored start state after burn-in.
        """
        burn = batch.burn_in
        num_windows = batch.resets.shape[1]
        h_now = _first_slot(h0).transpose(0, 1).reshape(num_windows, -1)
        same_episode = 1.0 - (batch.resets[: burn + 1].sum(dim=0) > 0).float()
        same_sum = same_episode.sum().clamp(min=1.0)
        acc("Recurrent/episode_starts_per_window", batch.resets[burn:].sum(dim=0).mean())
        acc("Recurrent/burn_in_crosses_episode", 1.0 - same_episode.mean())
        acc("Recurrent/hidden_abs_train", h_now.abs().mean())
        acc("Recurrent/hidden_saturation", (h_now.abs() > 0.95).float().mean())
        if batch.ages is not None:
            acc("Recurrent/sample_age", batch.ages.mean())
        if batch.init_hidden is not None:
            h_init = _first_slot(batch.init_hidden).transpose(0, 1).reshape(num_windows, -1)
            acc("Recurrent/zero_init_frac", (h_init.abs().sum(dim=1) == 0).float().mean())
        if batch.burn_hidden is not None:
            h_stored = _first_slot(batch.burn_hidden).transpose(0, 1).reshape(num_windows, -1)
            rel = (h_now - h_stored).norm(dim=1) / h_stored.norm(dim=1).clamp(min=1e-6)
            acc("Recurrent/state_staleness", (rel * same_episode).sum() / same_sum)
        if burn > 0:
            _, h_zero = self.actor.encode_sequence(batch.observations[:burn], None, batch.resets[:burn])
            h_zero = _first_slot(h_zero).transpose(0, 1).reshape(num_windows, -1)
            rel = (h_now - h_zero).norm(dim=1) / h_now.norm(dim=1).clamp(min=1e-6)
            acc("Recurrent/init_carryover", (rel * same_episode).sum() / same_sum)

    def _update_critics(
        self,
        batch: ReplayBuffer.Batch,
        obs_b: TensorDict,
        next_obs_b: TensorDict,
        actions_b: torch.Tensor,
        rewards_b: torch.Tensor,
        not_terminated: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One twin-critic gradient step; returns the two critic losses."""
        self.critic_optimizer.zero_grad()
        critic_1_loss, critic_2_loss = self._critic_losses_and_backward(
            batch, obs_b, next_obs_b, actions_b, rewards_b, not_terminated
        )
        # clone in eager context: compiled outputs live in the cudagraph pool and are invalidated by the
        # next replay of any graph (the in-graph clone does not escape the pool)
        critic_1_loss, critic_2_loss = critic_1_loss.clone(), critic_2_loss.clone()
        if self.is_multi_gpu:
            self.reduce_parameters(self.critic_parameters)
        nn.utils.clip_grad_norm_(self.critic_parameters, self.max_grad_norm)
        self.critic_optimizer.step()
        if self.style is not None:
            with torch.no_grad():
                next_actions = self.actor(next_obs_b, stochastic_output=True)
            self.style.update_critics(batch, next_actions, self._bootstrap_discount(batch) * not_terminated)
        return critic_1_loss, critic_2_loss

    def _backup_alpha(self) -> torch.Tensor | float:
        """Entropy weight in the critic target: alpha, or 0 when the backup leaves entropy to the actor loss."""
        return self.log_alpha.exp() if self.backup_entropy else 0.0

    def _bootstrap_discount(self, batch: ReplayBuffer.Batch) -> torch.Tensor | float:
        """Discount on the bootstrap: gamma to the per-sample horizon the batch aggregated (gamma^1 single-step)."""
        if batch.effective_n_steps is not None:
            return self.gamma ** batch.effective_n_steps.view(-1).float()
        return self.gamma**self.n_steps

    def _critic_losses_and_backward(
        self,
        batch: ReplayBuffer.Batch,
        obs_b: TensorDict,
        next_obs_b: TensorDict,
        actions_b: torch.Tensor,
        rewards_b: torch.Tensor,
        not_terminated: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compiled region: twin-critic losses + backward (no optimizer ops, no graph breaks)."""
        with torch.no_grad():
            next_actions, next_logp = self.actor.act_and_log_prob(next_obs_b)
            q1_t = self.critic_1_target(next_obs_b, next_actions).view(-1)
            q2_t = self.critic_2_target(next_obs_b, next_actions).view(-1)
            min_q_t = torch.min(q1_t, q2_t) - self._backup_alpha() * next_logp
            target_q = rewards_b + self._bootstrap_discount(batch) * not_terminated * min_q_t

        q1 = self.critic_1(obs_b, actions_b).view(-1)
        q2 = self.critic_2(obs_b, actions_b).view(-1)
        critic_1_loss = nn.functional.mse_loss(q1, target_q)
        critic_2_loss = nn.functional.mse_loss(q2, target_q)
        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        return critic_1_loss.detach(), critic_2_loss.detach()

    def _update_actor(self, obs_b: TensorDict, new_actions: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        """One actor gradient step against the frozen critics; returns the actor loss."""
        self.actor_optimizer.zero_grad()
        actor_loss = self._actor_loss_and_backward(obs_b, new_actions, logp).clone()
        if self.is_multi_gpu:
            self.reduce_parameters(self.actor_parameters)
        nn.utils.clip_grad_norm_(self.actor_parameters, self.max_grad_norm)
        self.actor_optimizer.step()
        return actor_loss

    def _actor_loss_and_backward(
        self, obs_b: TensorDict, new_actions: torch.Tensor, logp: torch.Tensor
    ) -> torch.Tensor:
        """Compiled region: actor loss + backward (no optimizer ops, no graph breaks)."""
        if self.style is not None:
            unit = self.actor.distribution.noise_sensitivity(new_actions.detach()).detach()  # type: ignore[union-attr, operator]

            def task_q(actions: torch.Tensor) -> torch.Tensor:
                return torch.min(self.critic_1(obs_b, actions), self.critic_2(obs_b, actions)).view(-1)

            push, q_pi = self.style.action_gradient(obs_b, new_actions, task_q, unit)
            entropy_term = self.log_alpha.exp().detach() * logp
            # the actions' gradient is the combined push; the value reported is the task's own actor loss
            (entropy_term - (new_actions * push).sum(dim=-1)).mean().backward()
            return (entropy_term.detach() - q_pi).mean()
        q1_pi = self.critic_1(obs_b, new_actions).view(-1)
        q2_pi = self.critic_2(obs_b, new_actions).view(-1)
        actor_loss = (self.log_alpha.exp().detach() * logp - torch.min(q1_pi, q2_pi)).mean()
        actor_loss.backward()
        return actor_loss.detach()

    def train_mode(self) -> None:
        """Set the actor and critics to training mode."""
        self.actor.train()
        self.critic_1.train()
        self.critic_2.train()
        if self.rnd:
            self.rnd.train()
        if self.style is not None:
            self.style.train()

    def eval_mode(self) -> None:
        """Set the actor and critics to evaluation mode."""
        self.actor.eval()
        self.critic_1.eval()
        self.critic_2.eval()
        if self.rnd:
            self.rnd.eval()
        if self.style is not None:
            self.style.eval()

    def act_inference(self, obs: TensorDict, stochastic: bool = False) -> torch.Tensor:
        """Return the policy's action, the squashed mean unless ``stochastic``."""
        return self.actor(obs, stochastic_output=stochastic)

    def get_policy(self) -> MLPModel:
        """Return the actor (policy) model."""
        return self.actor

    def log_info(self) -> dict:
        """Extra per-iteration values for the runner's log call (learning rate, action std, RND weight)."""
        return {
            "learning_rate": self.actor_learning_rate,
            "action_std": self.get_policy().output_std,
            "rnd_weight": self.rnd.weight if self.rnd else None,
        }

    def eval(self, env: VecEnv, max_steps: int = 200, stochastic: bool = False, action_repeat: int = 1) -> list[dict]:
        """Roll out the policy for ``max_steps`` env steps (each ``env.step`` renders a frame for a video wrapper).

        Args:
            env: Vectorized environment to roll out in.
            max_steps: Number of environment steps to run.
            stochastic: Act with the deterministic squashed mean when False; sample the action when True.
            action_repeat: Hold each queried action for this many ``env.step`` calls before re-querying the actor.

        Returns:
            An empty list (this rollout collects no eval metrics); present for parity with the other algorithms
            so the out-of-process video recorder can drive SAC the same way.
        """
        was_training = self.actor.training
        self.eval_mode()
        if hasattr(env, "eval_mode"):
            env.eval_mode()

        obs = env.get_observations() if hasattr(env, "get_observations") else env.reset()[0]
        if self.recurrent:
            self.actor.reset()
        action_repeat = max(1, action_repeat)

        with torch.inference_mode():
            actions = self.actor(obs, stochastic_output=stochastic)
            for step in range(max_steps):
                if step > 0 and step % action_repeat == 0:
                    actions = self.actor(obs, stochastic_output=stochastic)
                obs, _, _, _ = env.step(actions)

        if self.recurrent:
            self.actor.reset()
        if was_training:
            self.train_mode()
            if hasattr(env, "train_mode"):
                env.train_mode()
        return []

    def reset_rollout_state(self) -> None:
        """Clear rollout-only state after the env is reset underneath the agent."""
        if self.recurrent:
            self.actor.reset()

    def _update_estimator(
        self, batch: ReplayBuffer.SequenceBatch, acc: Callable[[str, torch.Tensor | float], None]
    ) -> None:
        """Fit the estimator on a sampled window and log its error on all, masked and visible steps."""
        obs, burn = batch.observations, batch.burn_in
        x = torch.cat([obs[g] for g in self.actor.obs_groups if obs[g].dim() == 3], dim=-1)
        pred = self.estimator(x, batch.resets)[burn:]  # type: ignore[misc]
        target = obs[self.estimator_obs_group][burn:]
        loss = nn.functional.mse_loss(pred, target)
        self.estimator_optimizer.zero_grad()  # type: ignore[union-attr]
        loss.backward()
        self.estimator_optimizer.step()  # type: ignore[union-attr]
        with torch.no_grad():
            err = (pred - target).abs().mean(-1)
            acc("Loss/estimator", loss.detach())
            acc("Estimator/abs_err", err.mean())
            # what predicting the window's mean target would score, as a no-information floor
            acc("Estimator/abs_err_mean_guess", (target - target.mean(dim=(0, 1))).abs().mean())
            if self.estimator_view_group is not None:
                seen = obs[self.estimator_view_group][burn:, :, -1] > 0.5
                acc("Estimator/masked_frac", (~seen).float().mean())
                if (~seen).any():
                    acc("Estimator/abs_err_masked", err[~seen].mean())
                if seen.any():
                    acc("Estimator/abs_err_visible", err[seen].mean())

    def save(self) -> dict:
        """Return a dict of model/optimizer/temperature states for checkpointing."""
        saved = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_1_state_dict": self.critic_1.state_dict(),
            "critic_2_state_dict": self.critic_2.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }
        if self.auto_alpha and self.alpha_optimizer is not None:
            saved["alpha_optimizer_state_dict"] = self.alpha_optimizer.state_dict()
        if self.rnd:
            saved["rnd_state_dict"] = self.rnd.state_dict()
        if self.style is not None:
            saved["style_state_dict"] = self.style.state_dict()
            saved["style_discriminators_state_dict"] = self.style.discriminators.state_dict()
            saved["style_optimizer_state_dict"] = self.style.optimizer.state_dict()
            saved["style_discriminator_optimizer_state_dict"] = self.style.discriminators.optimizer.state_dict()
        if self.estimator is not None:
            saved["estimator_state_dict"] = self.estimator.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Load model/optimizer/temperature states; targets are re-synced from the loaded critics."""
        if load_cfg is None:
            full = "critic_1_state_dict" in loaded_dict
            load_cfg = {"actor": True, "critic": full, "optimizer": full, "iteration": full, "rnd": full}
        if load_cfg.get("actor"):
            self.actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
        if load_cfg.get("critic"):
            self.critic_1.load_state_dict(loaded_dict["critic_1_state_dict"], strict=strict)
            self.critic_2.load_state_dict(loaded_dict["critic_2_state_dict"], strict=strict)
            self.critic_1_target.hard_sync()
            self.critic_2_target.hard_sync()
        if load_cfg.get("optimizer"):
            self.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
            if self.auto_alpha and "alpha_optimizer_state_dict" in loaded_dict:
                self.alpha_optimizer.load_state_dict(loaded_dict["alpha_optimizer_state_dict"])
            if "log_alpha" in loaded_dict:
                self.log_alpha.data.copy_(loaded_dict["log_alpha"].to(self.device))
                self.alpha = self.log_alpha.exp().item()
        if load_cfg.get("rnd") and self.rnd and "rnd_state_dict" in loaded_dict:
            self.rnd.load_state_dict(loaded_dict["rnd_state_dict"], strict=strict)
        if load_cfg.get("critic") and self.style is not None and "style_state_dict" in loaded_dict:
            self.style.load_state_dict(loaded_dict["style_state_dict"], strict=strict)
            self.style.discriminators.load_state_dict(loaded_dict["style_discriminators_state_dict"], strict=strict)
            if load_cfg.get("optimizer"):
                self.style.optimizer.load_state_dict(loaded_dict["style_optimizer_state_dict"])
                self.style.discriminators.optimizer.load_state_dict(
                    loaded_dict["style_discriminator_optimizer_state_dict"]
                )
        if self.estimator is not None and "estimator_state_dict" in loaded_dict:
            self.estimator.load_state_dict(loaded_dict["estimator_state_dict"], strict=strict)
        return load_cfg.get("iteration", False)

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters from rank 0 to all GPUs."""
        params = [self.actor.state_dict(), self.critic_1.state_dict(), self.critic_2.state_dict()]
        torch.distributed.broadcast_object_list(params, src=0)
        self.actor.load_state_dict(params[0])
        self.critic_1.load_state_dict(params[1])
        self.critic_2.load_state_dict(params[2])
        self.critic_1_target.hard_sync()
        self.critic_2_target.hard_sync()

    def reduce_parameters(self, parameters: list) -> None:
        """Average gradients across GPUs for the given parameters (in place)."""
        grads = [p.grad.reshape(-1) for p in parameters if p.grad is not None]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for p in parameters:
            if p.grad is not None:
                numel = p.numel()
                p.grad.data.copy_(all_grads[offset : offset + numel].view_as(p.grad.data))
                offset += numel

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str, inference: bool = False) -> SAC:
        """Build the SAC algorithm from a config dict.

        ``inference=True`` builds a minimal replay buffer for play/eval.
        """
        # resolve on a copy: the runner logs the cfg it was given
        cfg = copy.deepcopy(cfg)
        alg_class: type[SAC] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore
        critic_class: type[FuseModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore

        default_sets = ["actor", "critic"]
        if cfg["algorithm"].get("rnd_cfg") is not None:
            default_sets.append("rnd_state")
        style_cfg = cfg["algorithm"].get("style_cfg")
        if style_cfg is not None:
            default_sets.append("style")
            style_cfg["load_experts"] = style_cfg.get("load_experts", True) and not inference
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)
        cfg["algorithm"] = resolve_style_config(cfg["algorithm"], obs, cfg["obs_groups"])

        num_actions = env.num_actions
        if cfg["algorithm"].pop("action_range_from_env", False):
            low, high, start = env.action_range  # type: ignore[attr-defined]
            cfg["actor"]["distribution_cfg"].update(low=low.tolist(), high=high.tolist(), start=start.tolist())
        estimator_hidden_dim = cfg["algorithm"].pop("estimator_hidden_dim", 128)
        aux_group = cfg["algorithm"].get("aux_obs_group")
        if aux_group is not None:
            cfg["actor"]["aux_target_dim"] = obs[aux_group].shape[-1]
        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", num_actions, **cfg["actor"]).to(device)
        # Twin Q-critics: generic FuseModel fusing obs + action (+ the recurrent actor's latent) -> scalar Q.
        critic_in = num_actions
        if cfg["algorithm"].get("critic_sees_hidden", False) and actor.is_recurrent:
            critic_in += actor.latent_dim  # type: ignore[attr-defined]
        critic_1: FuseModel = critic_class(
            obs, cfg["obs_groups"], "critic", input_dims=[critic_in], output_dim=1, **cfg["critic"]
        ).to(device)
        critic_2: FuseModel = critic_class(
            obs, cfg["obs_groups"], "critic", input_dims=[critic_in], output_dim=1, **cfg["critic"]
        ).to(device)

        style_critics = None
        reward_groups: list[str] = []
        if style_cfg is not None:
            style_critics = tuple(
                critic_class(obs, cfg["obs_groups"], "critic", input_dims=[num_actions], output_dim=1, **cfg["critic"])
                for _ in range(2)
            )
            gates = [e.get("gate_group") for e in style_cfg["experts"]]
            reward_groups = list(dict.fromkeys([*style_cfg["group_dims"], *(g for g in gates if g is not None)]))

        estimator = None
        estimator_group = cfg["algorithm"].get("estimator_obs_group")
        if estimator_group is not None:
            input_dim = sum(obs[g].shape[-1] for g in actor.obs_groups if obs[g].dim() == 2)
            estimator = SequenceEstimator(input_dim, obs[estimator_group].shape[-1], estimator_hidden_dim)

        buffer_size = int(cfg["algorithm"].get("replay_buffer_size", 1_000_000))
        capacity_per_env = 1 if inference else max(buffer_size // env.num_envs, 1)
        storage_device = cfg.get("storage_device") or device
        hidden_kwargs: dict = {}
        if actor.is_recurrent:
            rnn = actor.rnn.rnn  # type: ignore[attr-defined]
            hidden_kwargs = {
                "hidden_dim": rnn.hidden_size,
                "hidden_layers": rnn.num_layers,
                "hidden_is_lstm": actor.rnn.is_lstm,  # type: ignore[attr-defined]
            }
        stored_obs, next_only = obs, []
        half = cfg["algorithm"].pop("replay_half_precision", False)
        if style_cfg is not None:
            # flags and rewards' inputs are read after the step only; groups nothing reads are not stored
            read = [*actor.obs_groups, *critic_1.obs_groups]
            next_only = [g for g in reward_groups if g not in read]
            stored_obs = obs.select(*dict.fromkeys([*read, *reward_groups]))
        replay_buffer = ReplayBuffer(
            env.num_envs,
            capacity_per_env,
            stored_obs,
            [num_actions],
            z_dim=0,
            batch_size=cfg["algorithm"].get("mini_batch_size", 256),
            device=storage_device,
            keep_terminal=True,
            n_steps=cfg["algorithm"].get("n_steps", 1),
            gamma=cfg["algorithm"].get("gamma", 0.99),
            obs_quantize=cfg["algorithm"].get("replay_obs_quantize"),
            obs_dtypes={k: torch.float16 for k, v in stored_obs.items() if v.dtype == torch.float32} if half else None,
            step_obs_groups=reward_groups,
            next_only_groups=next_only,
            **hidden_kwargs,
        )

        return alg_class(
            actor,
            critic_1,
            critic_2,
            replay_buffer,
            num_actions,
            device=device,
            estimator=estimator,
            style_critics=style_critics,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg.get("multi_gpu"),
        )


def _window_nstep_returns(
    rewards: torch.Tensor, dones: torch.Tensor, seq_len: int, n: int, gamma: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the n-step returns of the first ``seq_len`` steps of ``(seq_len + n - 1, B)`` windows.

    They are summed as the flat n-step sampler sums them.

    Args:
        rewards: Per-step rewards ``(seq_len + n - 1, B)``.
        dones: Per-step episode ends (terminations and timeouts), same shape.
        seq_len: Steps that get a return.
        n: Return horizon; a return stops at (and includes) its first episode end.
        gamma: Discount.

    Returns:
        The returns ``(seq_len, B)``, the steps each one summed, and the window index of its bootstrap step.
    """
    all_rewards = rewards.unfold(0, n, 1)[:seq_len]  # (seq_len, B, n)
    all_dones = dones.unfold(0, n, 1)[:seq_len]
    offsets = torch.arange(n, device=rewards.device)
    dones_shifted = torch.cat([torch.zeros_like(all_dones[..., :1]), all_dones[..., :-1]], dim=-1)
    done_masks = torch.cumprod(1.0 - dones_shifted, dim=-1)
    discounts = torch.pow(torch.tensor(gamma, device=rewards.device), offsets.float())
    returns = (all_rewards * done_masks * discounts.view(1, 1, -1)).sum(dim=-1)
    first_done = torch.argmax((all_dones > 0).float(), dim=-1)
    first_done = torch.where(all_dones.sum(dim=-1) == 0, torch.full_like(first_done, n - 1), first_done)
    final = first_done + torch.arange(seq_len, device=rewards.device).unsqueeze(-1)
    return returns, first_done + 1, final


def _window_head(batch: ReplayBuffer.SequenceBatch, steps: int) -> ReplayBuffer.SequenceBatch:
    """Return the first ``steps`` steps of a window batch (dropping an n-step extension), without next observations."""

    def head(x: Any) -> Any:
        return None if x is None else x[:steps]

    return ReplayBuffer.SequenceBatch(
        batch.observations[:steps],
        None,
        batch.actions[:steps],
        batch.rewards[:steps],
        batch.gammas[:steps],
        batch.context[:steps],
        batch.next_terminated[:steps],
        batch.resets[:steps],
        batch.init_hidden,
        batch.burn_in,
        batch.burn_hidden,
        batch.ages,
        head(batch.dones),
        head(batch.indices),
    )


def _detach(state: HiddenState) -> HiddenState:
    """Return a recurrent state (a tensor, or an LSTM's ``(h, c)``) detached from the graph."""
    if isinstance(state, tuple):
        return tuple(x.detach() for x in state)  # type: ignore[return-value]
    return state.detach()  # type: ignore[union-attr]


def _cat_states(a: HiddenState, b: HiddenState) -> HiddenState:
    """Concatenate two per-step state stacks ``(L, layers, B, hidden)`` along time."""
    if isinstance(a, tuple):
        return tuple(torch.cat([x, y]) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]
    return torch.cat([a, b])  # type: ignore[list-item]


def _state_at(states: HiddenState, k: torch.Tensor, b: torch.Tensor) -> HiddenState:
    """Gather the post-step states at (step ``k``, window ``b``) pairs as ``(layers, K, hidden)``."""
    if isinstance(states, tuple):
        return tuple(s[k, :, b].transpose(0, 1).contiguous() for s in states)  # type: ignore[return-value]
    return states[k, :, b].transpose(0, 1).contiguous()  # type: ignore[index]


def _to_float(state: HiddenState) -> HiddenState:
    """Return a recurrent state (a tensor, or an LSTM's ``(h, c)``) in fp32."""
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(x.float() for x in state)  # type: ignore[return-value]
    return state.float()
