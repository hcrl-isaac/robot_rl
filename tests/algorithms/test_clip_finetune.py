"""Clip fine-tuning: an untrained residual reproduces zero-shot tracking, and training raises the return."""

import torch
from typing import Any

import pytest

from robot_rl.algorithms.clip_finetune import (
    RESIDUALS,
    ClipPolicy,
    ClipTargets,
    Residual,
    imagine_tracking,
    project,
    tracking_loss,
)

from .test_world_model_fb_cpr import _build

STEPS, H = 12, 4


def _setup(kind: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    from .test_world_model_fb_cpr import _ExpertBuffer

    monkeypatch.setattr("robot_rl.algorithms.fb_cpr.TrajectoryBuffer", _ExpertBuffer)
    torch.manual_seed(0)
    alg, env = _build(4)
    rows, _ = alg.learner.replay_buffer.sample_rows(32, device="cpu")
    z = project(torch.randn(STEPS, alg.z_dim))
    width = rows[alg.learner.spec.state_group].shape[-1]
    targets = ClipTargets(z, z.clone(), torch.randn(STEPS, width - 1), torch.ones(STEPS))
    actor_group = next(g for g in alg.learner.imagined_obs.groups if g != alg.learner.spec.state_group)
    residual = Residual(kind, STEPS, alg.z_dim, rows[actor_group].shape[-1], env.num_actions)
    return alg, rows, targets, ClipPolicy(alg, residual, targets, actor_group), width


@pytest.mark.parametrize("kind", RESIDUALS)
def test_zero_residual_reproduces_zero_shot_tracking(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """At initialization the policy acts exactly as the actor under the tracking latent."""
    alg, rows, targets, policy, _ = _setup(kind, monkeypatch)
    frames = torch.randint(0, STEPS, (rows.batch_size[0],))
    action, _ = policy(rows, frames, alg._normalize)
    torch.testing.assert_close(action, alg.actor(alg._normalize(rows), targets.z_track[frames]))


@pytest.mark.parametrize("kind", RESIDUALS)
@pytest.mark.parametrize("reward", ["features", "fb"])
def test_training_raises_the_imagined_return(kind: str, reward: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A few residual updates through the frozen world model raise the imagined return."""
    alg, rows, _, policy, width = _setup(kind, monkeypatch)
    # a fresh model's dynamics start as the identity, blind to the action
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model):
        net.requires_grad_(False)
    frames = torch.randint(0, STEPS - H, (rows.batch_size[0],))
    opt = torch.optim.Adam(policy.residual.parameters(), lr=1e-2)
    returns = []
    for _ in range(30):
        rollout = imagine_tracking(alg, policy, rows, frames, H)
        loss, logs = tracking_loss(alg, policy, rollout, reward, slice(1, width), slice(0, 1), 1.0, 0.0, True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        returns.append(float(logs["imagined_return"]))
    assert returns[-1] > returns[0], returns


def test_held_correction_changes_only_at_decision_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``decision_every = 4`` the latent correction is recomputed at frames 0 and 4 and held in between."""
    alg, rows, _, policy, _ = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(policy.residual.net[-1].weight, std=0.1)
    policy.decision_every = 4
    policy.reset()
    one = rows[:1]
    dzs = [policy(one, torch.tensor([f]), alg._normalize)[1] for f in range(6)]
    for f in (1, 2, 3):
        torch.testing.assert_close(dzs[f], dzs[0])
    torch.testing.assert_close(dzs[5], dzs[4])
