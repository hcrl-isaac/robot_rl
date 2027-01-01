# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests for SAC with style discriminators and their own critics."""

import pytest
import torch
from pathlib import Path
from tensordict import TensorDict

from robot_rl.algorithms import SAC
from robot_rl.storage import ReplayBuffer
from tests.algorithms.test_sac import ACT_DIM, NUM_ENVS, OBS_DIM, _DummyVecEnv, _make_cfg

STYLE_DIM = 5


class _StyleEnv(_DummyVecEnv):
    """The dummy env with a style group and a gate flag."""

    def _obs(self) -> TensorDict:
        groups = {
            "policy": torch.randn(self.num_envs, self.obs_dim),
            "style": torch.randn(self.num_envs, STYLE_DIM),
            "flight": (torch.rand(self.num_envs, 1) < 0.5).float(),
            "unused": torch.randn(self.num_envs, 2),
        }
        return TensorDict(groups, batch_size=self.num_envs)

    def step(self, actions: torch.Tensor) -> tuple:
        obs, rewards, dones, extras = super().step(actions)
        extras["time_outs_obs"] = self._obs()
        return obs, rewards, dones, extras


def _build(tmp_path: Path, state_weighting: bool = True, **algorithm: object) -> tuple[SAC, _StyleEnv]:
    path = tmp_path / "expert.pt"
    torch.save({"states": torch.randn(200, STYLE_DIM) + 1.0}, path)
    env = _StyleEnv()
    cfg = _make_cfg()
    cfg["obs_groups"]["style"] = ["style"]
    cfg["algorithm"].update(
        style_cfg={
            "experts": [
                {"name": "a", "data_path": str(path), "weight": 0.5},
                {"name": "b", "data_path": str(path), "weight": 0.5, "gate_group": "flight"},
            ],
            "hidden_dims": [16],
            "batch_size": 16,
            "weight": 0.25,
            "reward_normalization": False,
            "state_weighting": state_weighting,
        },
        **algorithm,
    )
    return SAC.construct_algorithm(env.get_observations(), env, cfg, device="cpu"), env


def _collect(alg: SAC, env: _StyleEnv, steps: int = 12) -> None:
    # as the runner collects: anything kept from here is an inference tensor
    with torch.inference_mode():
        obs = env.get_observations()
        for _ in range(steps):
            obs, rewards, dones, extras = env.step(alg.act(obs))
            alg.process_env_step(obs, rewards, dones, extras)


@pytest.mark.parametrize("n_steps", [1, 3])
def test_update_trains_every_network(tmp_path: Path, n_steps: int) -> None:
    """One update moves the actor, the style critics and the discriminators, with finite logs."""
    alg, env = _build(tmp_path, n_steps=n_steps, replay_half_precision=True)
    _collect(alg, env)
    nets = [alg.actor, alg.style.critic_1, alg.style.critic_2_target, *alg.style.discriminators.discriminators]
    before = [torch.cat([p.detach().flatten().clone() for p in n.parameters()]) for n in nets]
    out = alg.update()
    for net, old in zip(nets, before, strict=True):
        assert not torch.equal(torch.cat([p.detach().flatten() for p in net.parameters()]), old)
    assert {"Style/state_weight", "Style/a_reward", "Loss/style_critic", "Loss/style_b"} <= set(out)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())


def test_replay_keeps_only_what_is_read(tmp_path: Path) -> None:
    """Style groups are stored after the step only, and a group nothing reads is not stored."""
    alg, _ = _build(tmp_path)
    assert set(alg.replay_buffer.observations.keys()) == {"policy"}
    assert set(alg.replay_buffer.next_observations.keys()) == {"policy", "style", "flight"}


def test_style_return_follows_the_current_discriminators(tmp_path: Path) -> None:
    """The n-step style return equals a hand sum over stored steps, and changes when a discriminator does."""
    alg, env = _build(tmp_path, n_steps=3)
    _collect(alg, env)
    buf, disc = alg.replay_buffer, alg.style.discriminators
    starts, envs = torch.arange(6), torch.arange(6)
    batch = buf._nstep_batch(starts, envs)
    got = alg.style.rewards(batch)
    for i in range(6):
        total = 0.0
        for k in range(3):
            idx = (starts[i] + k) * NUM_ENVS + envs[i]
            score = disc.compute_rewards(buf.next_observations[idx : idx + 1], update_statistics=False)
            alive = 1.0 - buf.next_terminated[idx].float().item()
            total += 0.99**k * alive * (score * disc.stream_weights).sum().item()
            if buf.dones[idx]:
                break
        assert got[i].item() == pytest.approx(total, abs=1e-5)
    with torch.no_grad():
        disc.discriminators[0][-1].bias.add_(0.5)
    assert not torch.allclose(alg.style.rewards(batch), got)


@pytest.mark.parametrize("n_steps", [1, 3])
def test_style_gamma_discounts_style_alone(tmp_path: Path, n_steps: int) -> None:
    """A style discount equals training the style critics with that task discount, and leaves the task's alone."""
    short, env = _build(tmp_path, n_steps=n_steps, style_gamma=0.5)
    _collect(short, env)
    buf = short.replay_buffer
    batch = buf._nstep_batch(torch.arange(6), torch.arange(6)) if n_steps > 1 else buf.sample_mini_batch("cpu")
    buf.gamma = 0.5
    torch.manual_seed(0)
    batch_half = buf._nstep_batch(torch.arange(6), torch.arange(6)) if n_steps > 1 else batch
    plain, _ = _build(tmp_path, n_steps=n_steps, gamma=0.5)
    plain.style.load_state_dict(short.style.state_dict())
    plain.style.discriminators.load_state_dict(short.style.discriminators.state_dict())
    assert torch.allclose(short.style.rewards(batch), plain.style.rewards(batch_half))
    losses = []
    for alg, b in ((short, batch), (plain, batch_half)):
        alg.style.update_critics(b, torch.zeros_like(b.actions), alg._bootstrap_discount(b))
        losses.append(alg.style.pop_stats()["Loss/style_critic"])
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    assert short.gamma == 0.99


def _linear_critics(alg: SAC, task: torch.Tensor, style: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the combined push when both critics are linear in the action with the given gradients."""
    alg.style.critic_1.forward = lambda obs, a: (a * style).sum(-1, keepdim=True)
    alg.style.critic_2.forward = lambda obs, a: (a * style).sum(-1, keepdim=True)
    obs = TensorDict({"policy": torch.randn(4, OBS_DIM)}, batch_size=4)
    actions = torch.zeros(4, ACT_DIM)
    return alg.style.action_gradient(obs, actions, lambda a: (a * task).sum(-1), torch.ones(4, ACT_DIM))


def test_opposed_style_is_dropped_and_unrelated_style_kept(tmp_path: Path) -> None:
    """Style at weight 0.25 adds a quarter of the task gradient's size where unrelated, nothing where opposed."""
    x, y = torch.tensor([2.0, 0.0, 0.0]), torch.tensor([0.0, 10.0, 0.0])
    push, _ = _linear_critics(_build(tmp_path)[0], x, y)
    assert torch.allclose(push, torch.tensor([2.0, 0.5, 0.0]).expand(4, 3), atol=1e-5)
    push, _ = _linear_critics(_build(tmp_path)[0], x, -10 * x)
    assert torch.allclose(push, x.expand(4, 3), atol=1e-5)
    push, _ = _linear_critics(_build(tmp_path, state_weighting=False)[0], x, -10 * x)
    assert torch.allclose(push, 0.75 * x.expand(4, 3), atol=1e-5)


def test_zero_style_weight_is_plain_sac(tmp_path: Path) -> None:
    """With no style weight the actor's gradient equals plain SAC's."""
    alg, env = _build(tmp_path)
    alg.style.discriminators.weight = 0.0
    obs = env.get_observations()
    torch.manual_seed(3)
    alg.actor_optimizer.zero_grad()
    actions, logp = alg.actor.act_and_log_prob(obs)
    alg._actor_loss_and_backward(obs, actions, logp)
    with_style = [p.grad.clone() for p in alg.actor_parameters]
    style, alg.style = alg.style, None
    torch.manual_seed(3)
    alg.actor_optimizer.zero_grad()
    actions, logp = alg.actor.act_and_log_prob(obs)
    alg._actor_loss_and_backward(obs, actions, logp)
    alg.style = style
    for a, p in zip(with_style, alg.actor_parameters, strict=True):
        assert torch.allclose(a, p.grad, atol=1e-6)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Style critics, discriminators and gradient scales survive a checkpoint."""
    alg, env = _build(tmp_path)
    _collect(alg, env)
    alg.update()
    other, _ = _build(tmp_path)
    other.load(alg.save())
    for part in (lambda a: a.style, lambda a: a.style.discriminators):
        for a, b in zip(part(alg).state_dict().values(), part(other).state_dict().values(), strict=True):
            assert torch.equal(torch.as_tensor(a), torch.as_tensor(b))


def test_half_precision_replay_stays_finite() -> None:
    """A value past the half-precision range is stored at the range's edge, not as infinity."""
    obs = TensorDict({"policy": torch.full((2, 1), 1e6)}, batch_size=2)
    buf = ReplayBuffer(2, 4, obs, [1], 0, 2, keep_terminal=True, obs_dtypes={"policy": torch.float16})
    assert torch.isfinite(buf._stored(obs, buf.observations)["policy"]).all()


def test_action_range_from_env(tmp_path: Path) -> None:
    """The policy's range is the env's, per action."""
    env = _StyleEnv()
    env.action_range = (torch.tensor([-1.0, -2.0, -3.0]), torch.tensor([1.0, 4.0, 3.0]), torch.tensor([0.0, 0.0, 1.5]))
    cfg = _make_cfg()
    cfg["algorithm"]["action_range_from_env"] = True
    cfg["actor"]["distribution_cfg"]["init_mean_scale"] = 1e-3
    alg = SAC.construct_algorithm(env.get_observations(), env, cfg, device="cpu")
    assert alg.actor.distribution._scale.tolist() == [1.0, 3.0, 3.0]
    actions = alg.act_inference(env.get_observations())
    assert actions.shape == (NUM_ENVS, ACT_DIM)
    assert torch.allclose(actions.mean(0), env.action_range[2], atol=0.1)
