"""Fine-tune a world-model FB-CPR agent to track one motion clip by gradients through its frozen world model.

The low-level actor ``pi_z`` stays frozen. The tracking latent ``z_track_t = B(clip frame t+1)`` is corrected by a
residual, ``z_t = proj(z_track_t + dz_t)``, which starts at zero so the untrained residual reproduces zero-shot
tracking. Two residual forms act in latent space (an open-loop sequence per frame, and a policy of the imagined
state), and one acts on the actor's action, as the comparison to changing the actor itself.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from collections.abc import Callable
from dataclasses import dataclass
from tensordict import TensorDict
from typing import Any

RESIDUALS = ("open_loop", "latent_policy", "action_policy")
REWARDS = ("features", "fb")


def project(z: torch.Tensor) -> torch.Tensor:
    """Project onto FB-CPR's latent sphere of radius ``sqrt(z_dim)``."""
    return math.sqrt(z.shape[-1]) * nn.functional.normalize(z, dim=-1)


def _zero_mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
    last = nn.Linear(hidden, out_dim)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*net, last)


class Residual(nn.Module):
    """A zero-initialized correction to the tracking latent (latent kinds) or to the actor's action."""

    def __init__(self, kind: str, frames: int, z_dim: int, obs_dim: int, action_dim: int, hidden: int = 256) -> None:
        """Build the residual.

        Args:
            kind: One of :data:`RESIDUALS`.
            frames: Clip frames a per-frame open-loop residual covers.
            z_dim: Latent width.
            obs_dim: Width of the actor's flattened normalized observation (the policies' input).
            action_dim: Action width.
            hidden: Hidden width of the residual policies.
        """
        super().__init__()
        if kind not in RESIDUALS:
            raise ValueError(f"residual '{kind}' is not one of {RESIDUALS}")
        self.kind = kind
        if kind == "open_loop":
            self.dz = nn.Parameter(torch.zeros(frames, z_dim))
        else:
            out = z_dim if kind == "latent_policy" else action_dim
            self.net = _zero_mlp(obs_dim + z_dim, out, hidden)

    def latent(self, obs_n: torch.Tensor, z_track: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Return the latent residual ``dz`` (zero for the action residual)."""
        if self.kind == "open_loop":
            return self.dz[frame]
        if self.kind == "latent_policy":
            return self.net(torch.cat([obs_n, z_track], dim=-1))
        return torch.zeros_like(z_track)

    def action(self, obs_n: torch.Tensor, z_track: torch.Tensor) -> torch.Tensor | None:
        """Return the action residual, or None for the latent kinds."""
        return self.net(torch.cat([obs_n, z_track], dim=-1)) if self.kind == "action_policy" else None


@dataclass
class ClipTargets:
    """A clip's per-frame targets, frame ``t`` indexing what step ``t`` aims for (clip frame ``t + 1``)."""

    z_track: torch.Tensor
    """Tracking latents ``B(frame t+1)``, ``(T, z_dim)``."""
    reward_z: torch.Tensor
    """``Sigma_B^-1 z_track``, FB's implicit reward weights per frame, ``(T, z_dim)``."""
    joint_pos_rel: torch.Tensor
    """Target joint positions relative to the default pose, ``(T, num_joints)``."""
    root_height: torch.Tensor
    """Target root height [m], ``(T,)``."""
    z_tail: torch.Tensor | None = None
    """Projected discounted mean of the tracking latents from frame ``t`` on (the handoff value's task), ``(T, z)``."""


class ClipPolicy:
    """The frozen actor driven by the residual-corrected tracking latent (also used to act in the simulator)."""

    def __init__(
        self, alg: Any, residual: Residual, targets: ClipTargets, actor_group: str, decision_every: int = 1
    ) -> None:
        """Wrap a loaded FB-CPR algorithm.

        Args:
            alg: The loaded (world-model) FB-CPR algorithm.
            residual: The residual being trained.
            targets: The clip's targets.
            actor_group: The observation group the actor reads.
            decision_every: Control steps a correction is held for, recomputed at frames divisible by it.
        """
        self.alg, self.residual, self.targets, self.actor_group = alg, residual, targets, actor_group
        self.decision_every = decision_every
        self.held: torch.Tensor | None = None
        self.last_z: torch.Tensor | None = None

    def reset(self) -> None:
        """Forget the held correction, so the next call computes one (start of a rollout)."""
        self.held = None

    def __call__(
        self, raw: TensorDict, frame: torch.Tensor, normalize: Callable[[TensorDict], TensorDict]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the action and the latent residual at clip frame ``frame`` from raw observations."""
        frame = frame.clamp(max=self.targets.z_track.shape[0] - 1)
        norm = normalize(raw)
        z_track = self.targets.z_track[frame]
        if self.residual.kind == "action_plan":
            self.last_z = project(z_track)
            return self.residual.planned(frame), torch.zeros_like(z_track)
        obs_n = norm[self.actor_group]
        dz = self.residual.latent(obs_n, z_track, frame)
        if self.residual.kind != "action_policy":
            # only the correction is held; z_track keeps following the clip every step
            if self.held is not None and self.decision_every > 1:
                decide = (frame % self.decision_every == 0).unsqueeze(-1)
                dz = torch.where(decide, dz, self.held)
            self.held = dz
        z = project(z_track + dz)
        self.last_z = z
        action = self.alg.actor(norm, z)
        da = self.residual.action(obs_n, z_track)
        if da is not None:
            action, dz = action + da, da
        return action, dz


class PlanResidual(nn.Module):
    """Per-env latent corrections over a planning window, optionally refining a trained residual policy."""

    kind = "plan"

    def __init__(self, batch: int, horizon: int, z_dim: int, base: Residual | None = None) -> None:
        """Start every correction at zero.

        Args:
            batch: Envs planned for at once.
            horizon: Planned steps; the window starts at :attr:`start`.
            z_dim: Latent dimension.
            base: A trained latent residual the plan is added to; None plans from ``z_track``.
        """
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(batch, horizon, z_dim))
        self.base = base
        self.register_buffer("start", torch.zeros(batch, dtype=torch.long))
        self.register_buffer("prev_z", torch.zeros(batch, z_dim))
        self.has_prev = False

    def latent(self, obs_n: torch.Tensor, z_track: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Return the planned correction at clip frame ``frame``, plus the base residual's."""
        step = (frame - self.start).clamp(0, self.delta.shape[1] - 1)
        dz = self.delta[torch.arange(frame.shape[0], device=frame.device), step]
        return dz if self.base is None else dz + self.base.latent(obs_n, z_track, frame)

    def action(self, obs_n: torch.Tensor, z_track: torch.Tensor) -> None:
        """Plans correct only the latent."""
        return None


class ActionPlan(nn.Module):
    """Per-env open-loop action sequences over a planning window: the joint-space counterpart of the latent plan."""

    kind = "action_plan"

    def __init__(self, batch: int, horizon: int, action_dim: int) -> None:
        """Hold ``horizon`` actions per env; the window starts at :attr:`start`.

        Args:
            batch: Envs planned for at once.
            horizon: Planned steps.
            action_dim: Action width.
        """
        super().__init__()
        self.actions = nn.Parameter(torch.zeros(batch, horizon, action_dim))
        self.register_buffer("start", torch.zeros(batch, dtype=torch.long))
        self.has_prev = False

    def planned(self, frame: torch.Tensor) -> torch.Tensor:
        """Return each env's planned action at clip frame ``frame`` (the last one past the window)."""
        step = (frame - self.start).clamp(0, self.actions.shape[1] - 1)
        return self.actions[torch.arange(frame.shape[0], device=frame.device), step]


def latent_change(policy: ClipPolicy, rollout: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return the rollouts' mean ``sum_t |z_t - z_{t-1}|^2`` over applied latents, from the last applied one."""
    plan = policy.residual
    z = project(policy.targets.z_track[rollout["frames"]] + rollout["residuals"])  # (H, B, z)
    if plan.has_prev:
        z = torch.cat([plan.prev_z.unsqueeze(0), z])
    return (z[1:] - z[:-1]).pow(2).sum(-1).sum(0).mean()


def plan_objective(
    alg: Any,
    policy: ClipPolicy,
    horizon: int,
    loss_fn: Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, dict[str, torch.Tensor]]],
    compile_mode: str | None = None,
) -> Callable[[TensorDict, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Return the planning objective ``(starts, frames) -> (loss, imagined return)``, compiled if a mode is given.

    Args:
        alg: The loaded world-model FB-CPR algorithm.
        policy: A clip policy whose residual is a :class:`PlanResidual`.
        horizon: Imagined steps per rollout.
        loss_fn: Maps a rollout to the loss and its logs (:func:`tracking_loss` with its settings bound).
        compile_mode: ``torch.compile`` mode, e.g. ``reduce-overhead``; None runs eagerly.
    """

    def objective(starts: TensorDict, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loss, logs = loss_fn(imagine_tracking(alg, policy, starts, frames, horizon))
        return loss, logs["returns"]

    return objective if compile_mode is None else torch.compile(objective, mode=compile_mode)


def plan_latent(
    policy: ClipPolicy,
    objective: Callable[[TensorDict, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    starts: TensorDict,
    frames: torch.Tensor,
    steps: int,
    lr: float,
    shift: bool = False,
) -> dict[str, float]:
    """Optimize ``policy``'s :class:`PlanResidual` by Adam through the frozen world model, from zero or shifted.

    Args:
        policy: A clip policy whose residual is a :class:`PlanResidual`.
        objective: From :func:`plan_objective` for this policy.
        starts: Raw current observations, ``(B, ...)``.
        frames: The clip frame each env aims for next, ``(B,)``.
        steps: Adam steps.
        lr: Adam learning rate.
        shift: Start from the previous plan moved forward by the elapsed steps, its last decision repeated.

    Returns:
        The imagined return before the first and after the last step.
    """
    plan = policy.residual
    with torch.no_grad():
        if shift:
            horizon, k = plan.delta.shape[1], policy.decision_every
            last = (horizon - 1) // k * k
            elapsed = int((frames - plan.start)[0])
            idx = (torch.arange(horizon, device=frames.device) + elapsed).clamp(max=last)
            plan.delta.copy_(plan.delta[:, idx])
        else:
            plan.delta.zero_()
        plan.start.copy_(frames)
    return _adam(plan.delta, objective, starts, frames, steps, lr)


def _adam(
    param: torch.Tensor, objective: Callable, starts: TensorDict, frames: torch.Tensor, steps: int, lr: float
) -> dict[str, float]:
    optimizer = torch.optim.Adam([param], lr=lr)
    first = None
    for _ in range(steps):
        loss, ret = objective(starts, frames)
        first = float(ret.mean()) if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        _, ret = objective(starts, frames)
    first = float(ret.mean()) if first is None else first
    return {"return_before": first, "return_after": float(ret.mean())}


def sample_latent(
    policy: ClipPolicy,
    objective: Callable[[TensorDict, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    starts: TensorDict,
    frames: torch.Tensor,
    samples: int,
    sigma: float,
) -> dict[str, float]:
    """Set ``policy``'s :class:`PlanResidual` to the best of ``samples`` corrections per env, no gradients.

    Candidate 0 is the zero correction; the rest are i.i.d. ``N(0, sigma^2)`` per step and latent dimension, and the
    policy projects ``z_track + dz`` onto the sphere. Each candidate costs one batched rollout.

    Args:
        policy: A clip policy whose residual is a :class:`PlanResidual`.
        objective: Returns the loss and the per-env imagined return ``(B,)``.
        starts: Raw current observations, ``(B, ...)``.
        frames: The clip frame each env aims for next, ``(B,)``.
        samples: Candidates per env, the zero correction included.
        sigma: Per-element std of the sampled corrections.

    Returns:
        The imagined return of the zero correction and of the chosen one.
    """
    plan = policy.residual
    with torch.no_grad():
        plan.start.copy_(frames)
        plan.delta.zero_()
        # Clone: a CUDA-graph-compiled objective overwrites its outputs on the next call.
        best_ret = objective(starts, frames)[1].clone()
        first, best = float(best_ret.mean()), torch.zeros_like(plan.delta)
        for _ in range(samples - 1):
            plan.delta.normal_(0.0, sigma)
            ret = objective(starts, frames)[1].clone()
            better = ret > best_ret
            best = torch.where(better[:, None, None], plan.delta, best)
            best_ret = torch.where(better, ret, best_ret)
        plan.delta.copy_(best)
    return {"return_before": first, "return_after": float(best_ret.mean())}


def plan_actions(
    alg: Any,
    policy: ClipPolicy,
    nominal: ClipPolicy,
    objective: Callable[[TensorDict, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    starts: TensorDict,
    frames: torch.Tensor,
    steps: int,
    lr: float,
) -> dict[str, float]:
    """Optimize ``policy``'s :class:`ActionPlan` by Adam through the frozen world model, from ``nominal``'s actions.

    Args:
        alg: The loaded world-model FB-CPR algorithm.
        policy: A clip policy whose residual is an :class:`ActionPlan`.
        nominal: The zero-shot clip policy whose imagined actions start the plan.
        objective: From :func:`plan_objective` for ``policy``.
        starts: Raw current observations, ``(B, ...)``.
        frames: The clip frame each env aims for next, ``(B,)``.
        steps: Adam steps.
        lr: Adam learning rate.

    Returns:
        The imagined return before the first and after the last step.
    """
    plan = policy.residual
    with torch.no_grad():
        rollout = imagine_tracking(alg, nominal, starts, frames, plan.actions.shape[1])
        plan.actions.copy_(rollout["actions"].transpose(0, 1))
        plan.start.copy_(frames)
    return _adam(plan.actions, objective, starts, frames, steps, lr)


def imagine_tracking(
    alg: Any, policy: ClipPolicy, starts: TensorDict, frames: torch.Tensor, horizon: int
) -> dict[str, torch.Tensor]:
    """Roll the clip policy ``horizon`` steps through the frozen world model from logged rows.

    Args:
        alg: The loaded world-model FB-CPR algorithm.
        policy: The clip policy.
        starts: Raw logged rows, ``(B, ...)``, holding the world model's state group and the actor's groups.
        frames: The clip frame each start row aims for next, ``(B,)``.
        horizon: Imagined steps.

    Returns:
        Raw model states ``(H, B, state_dim)`` after each step, normalized observations at each step's end, the
        residuals ``(H, B, .)``, the frames ``(H, B)``, and the last actions.
    """
    learner, wm = alg.learner, alg.world_model
    state_raw, ctx_raw, _, _ = learner.wm_inputs(starts)
    s, ctx_n, _ = wm.normalize(state_raw, ctx_raw, None)
    goal_n = s.new_zeros(s.shape[0], 0)
    groups = learner.imagined_obs.groups
    noise = {g: s.new_zeros(s.shape[0], w) for g, w in learner.imagined_obs.noise_width.items()}
    obs = starts.select(*groups)
    policy.reset()
    states, norms, residuals, steps, actions = [], [], [], [], []
    for k in range(horizon):
        f = frames + k
        action, dz = policy(obs, f, alg._normalize)
        s, _, _ = wm.step(s, action, ctx_n, goal_n)
        obs_bar = wm.observe(s, ctx_n, goal_n) if learner.imagined_obs.reads_obs_head else None
        raw_s = wm.denormalize_state(s)
        obs = learner.imagined_obs.step(obs, raw_s, ctx_raw, obs_bar, action, None, noise)
        states.append(raw_s)
        norms.append(alg._normalize(obs))
        residuals.append(dz)
        steps.append(f)
        actions.append(action)
    return {
        "states": torch.stack(states),
        "norms": norms,
        "residuals": torch.stack(residuals),
        "frames": torch.stack(steps).clamp(max=policy.targets.z_track.shape[0] - 1),
        "last_obs": obs,
        "actions": torch.stack(actions),
    }


def tracking_loss(
    alg: Any,
    policy: ClipPolicy,
    rollout: dict[str, torch.Tensor],
    reward: str,
    joint_slice: slice,
    height_slice: slice,
    height_weight: float,
    residual_weight: float,
    bootstrap: bool,
    reward_scale: float = 1.0,
    terminal_scale: float | torch.Tensor = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the negative imagined return plus the residual penalty, and the terms to log.

    Args:
        alg: The loaded algorithm.
        policy: The clip policy.
        rollout: From :func:`imagine_tracking`.
        reward: ``features`` (joint and root-height error against the clip) or ``fb`` (``B(s')^T Sigma^-1 z``).
        joint_slice: Joint positions (relative) inside the model state.
        height_slice: Root height inside the model state.
        height_weight: Weight of the root-height error against the joint error.
        residual_weight: Weight of the trust-region penalty ``|dz|^2`` (or ``|da|^2``).
        bootstrap: Add ``gamma^H F(s_H, a_H, z_H)^T z_H`` to the FB return.
        reward_scale: Factor on every reward (and the bootstrap), so rewards of any scale meet the same penalty.
        terminal_scale: Weight of the handoff value ``F(s_H, pi(s_H, z), z)^T z`` at ``z = z_tail``; 0 adds none. A
            tensor weight lets one compiled objective serve every clip.
    """
    t = policy.targets
    frames, states = rollout["frames"], rollout["states"]
    H = frames.shape[0]
    joint_err = (states[..., joint_slice] - t.joint_pos_rel[frames]).norm(dim=-1)
    height_err = (states[..., height_slice].squeeze(-1) - t.root_height[frames]).abs()
    if reward == "features":
        rewards = -(joint_err + height_weight * height_err)
    elif reward == "fb":
        b_next = torch.stack([alg.backward_map(n) for n in rollout["norms"]]).float()
        rewards = (b_next * t.reward_z[frames]).sum(dim=-1)
    else:
        raise ValueError(f"reward '{reward}' is not one of {REWARDS}")
    reward_std = rewards.detach().std()
    rewards = reward_scale * rewards
    discounts = alg.gamma ** torch.arange(H, device=rewards.device, dtype=rewards.dtype)
    ret = (discounts[:, None] * rewards).sum(dim=0)
    if bootstrap and reward == "fb":
        last = frames[-1] + 1
        action, _ = policy(rollout["last_obs"], last, alg._normalize)
        z_h = project(t.z_track[last.clamp(max=t.z_track.shape[0] - 1)])
        q = (alg.forward_map(rollout["norms"][-1], z_h, action) * z_h).sum(-1)
        ret = ret + reward_scale * alg.gamma**H * (q.mean(0) if q.dim() > 1 else q)
    if isinstance(terminal_scale, torch.Tensor) or terminal_scale:
        z_h = t.z_tail[(frames[-1] + 1).clamp(max=t.z_tail.shape[0] - 1)]
        norm_h = rollout["norms"][-1]
        q = (alg.forward_map(norm_h, z_h, alg.actor(norm_h, z_h)) * z_h).sum(-1)
        ret = ret + terminal_scale * alg.gamma**H * (q.mean(0) if q.dim() > 1 else q)
    penalty = rollout["residuals"].pow(2).sum(-1).mean()
    loss = -ret.mean() + residual_weight * penalty
    z_track = t.z_track[frames]
    if policy.residual.kind in ("action_policy", "action_plan"):
        cos = torch.ones_like(z_track[..., 0])
    else:
        cos = nn.functional.cosine_similarity(project(z_track + rollout["residuals"]), z_track, dim=-1)
    logs = {
        "imagined_return": ret.mean().detach(),
        "returns": ret.detach(),
        "reward_std": reward_std,
        "imagined_joint_error": joint_err.mean().detach(),
        "imagined_height_error": height_err.mean().detach(),
        "residual_norm": rollout["residuals"].norm(dim=-1).mean().detach(),
        "residual_angle_deg": torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean().detach(),
    }
    return loss, logs


def tail_latents(z_track: torch.Tensor, gamma: float, window: int) -> torch.Tensor:
    """Return, per frame, the projected ``gamma``-discounted mean of the next ``window`` tracking latents."""
    weights = gamma ** torch.arange(window, device=z_track.device, dtype=z_track.dtype)
    padded = torch.cat([z_track, z_track[-1:].expand(window - 1, -1)])
    tails = padded.unfold(0, window, 1)  # (T, z_dim, window)
    return project((tails * weights).sum(-1))


def gae(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return GAE advantages and returns of ``(T, B)`` decisions in one episode that ends after the last.

    Args:
        rewards: Reward each decision collected (discounted within its hold), ``(T, B)``.
        values: Value estimates at each decision, ``(T, B)``.
        gamma: Discount between decisions.
        lam: GAE lambda.
    """
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        next_value = values[t + 1] if t + 1 < rewards.shape[0] else torch.zeros_like(values[t])
        running = rewards[t] + gamma * next_value - values[t] + gamma * lam * running
        adv[t] = running
    return adv, adv + values


def ppo_update(
    residual: Residual,
    log_std: torch.Tensor,
    value: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    epochs: int = 5,
    minibatches: int = 4,
    clip: float = 0.2,
) -> dict[str, float]:
    """Clipped PPO epochs on a Gaussian latent residual whose mean is ``residual``.

    Args:
        residual: The latent residual policy (the Gaussian's mean).
        log_std: Per-dimension log standard deviation of ``dz``.
        value: Maps ``cat(obs_n, z_track, progress)`` to the value.
        optimizer: Over the residual, ``log_std`` and the value.
        batch: Flat ``obs_n``, ``z_track``, ``progress``, ``dz``, ``log_prob``, ``advantage`` and ``return``.
        epochs: Passes over the batch.
        minibatches: Minibatches per pass.
        clip: PPO ratio clip.
    """
    n = batch["dz"].shape[0]
    adv = (batch["advantage"] - batch["advantage"].mean()) / (batch["advantage"].std() + 1e-8)
    logs = {}
    for _ in range(epochs):
        for idx in torch.randperm(n, device=adv.device).chunk(minibatches):
            mean = residual.latent(batch["obs_n"][idx], batch["z_track"][idx], idx)
            dist = torch.distributions.Normal(mean, log_std.exp())
            ratio = (dist.log_prob(batch["dz"][idx]).sum(-1) - batch["log_prob"][idx]).exp()
            surrogate = torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx])
            v_in = torch.cat([batch["obs_n"][idx], batch["z_track"][idx], batch["progress"][idx]], dim=-1)
            value_loss = (value(v_in).squeeze(-1) - batch["return"][idx]).pow(2).mean()
            loss = -surrogate.mean() + 0.5 * value_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0)
            optimizer.step()
            logs = {"value_loss": value_loss.item(), "ratio_dev": (ratio - 1).abs().mean().item()}
    logs["std"] = log_std.exp().mean().item()
    return logs
