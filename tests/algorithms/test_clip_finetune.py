"""Clip fine-tuning: an untrained residual reproduces zero-shot tracking, and training raises the return."""

import torch
from typing import Any

import pytest

from robot_rl.algorithms.clip_finetune import (
    RESIDUALS,
    ActionPlan,
    ClipPolicy,
    ClipTargets,
    PlanResidual,
    Residual,
    gae,
    imagine_tracking,
    latent_change,
    plan_actions,
    plan_latent,
    plan_objective,
    ppo_update,
    project,
    sample_latent,
    tail_latents,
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
    targets = ClipTargets(z, z.clone(), torch.randn(STEPS, width - 1), torch.ones(STEPS), tail_latents(z, 0.9, 3))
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


@pytest.mark.parametrize("warm", [False, True])
def test_planning_raises_the_imagined_return(warm: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero plan reproduces its base, and Adam steps on the plan raise the imagined return."""
    alg, rows, targets, policy, width = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    torch.nn.init.normal_(policy.residual.net[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model, policy.residual):
        net.requires_grad_(False)
    base = policy.residual if warm else None
    plan_policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], H, alg.z_dim, base), targets, policy.actor_group, 2)
    frames = 2 * torch.randint(0, (STEPS - H) // 2, (rows.batch_size[0],))
    plan_policy.residual.start.copy_(frames)
    if warm:
        policy.decision_every = 2
        policy.reset()
        expected = policy(rows, frames, alg._normalize)[0]
    else:
        expected = alg.actor(alg._normalize(rows), targets.z_track[frames])
    torch.testing.assert_close(plan_policy(rows, frames, alg._normalize)[0], expected)

    def loss_fn(rollout: dict) -> tuple:
        return tracking_loss(alg, plan_policy, rollout, "features", slice(1, width), slice(0, 1), 1.0, 0.0, False)

    logs = plan_latent(plan_policy, plan_objective(alg, plan_policy, H, loss_fn), rows, frames, 20, 0.05)
    assert logs["return_after"] > logs["return_before"], logs


def _frozen_plan(monkeypatch: pytest.MonkeyPatch, plan_kind: str) -> tuple[Any, ...]:
    alg, rows, targets, policy, width = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model):
        net.requires_grad_(False)
    batch = rows.batch_size[0]
    zero = ClipPolicy(alg, PlanResidual(batch, H, alg.z_dim), targets, policy.actor_group, 2)
    if plan_kind == "action":
        plan = ActionPlan(batch, H, alg.actor(alg._normalize(rows), targets.z_track[:1].expand(batch, -1)).shape[-1])
        plan_policy = ClipPolicy(alg, plan, targets, policy.actor_group, 2)
    else:
        plan_policy = zero
    frames = 2 * torch.randint(0, (STEPS - H) // 2, (batch,))

    def loss_fn(rollout: dict) -> tuple:
        return tracking_loss(alg, plan_policy, rollout, "features", slice(1, width), slice(0, 1), 1.0, 0.0, False)

    return alg, rows, frames, zero, plan_policy, plan_objective(alg, plan_policy, H, loss_fn)


def test_best_of_n_never_lowers_the_imagined_return(monkeypatch: pytest.MonkeyPatch) -> None:
    """The zero correction is a candidate, so the chosen plan's return is at least zero-shot's in every env."""
    _, rows, frames, _, policy, objective = _frozen_plan(monkeypatch, "latent")
    logs = sample_latent(policy, objective, rows, frames, 8, 0.5)
    with torch.no_grad():
        _, chosen = objective(rows, frames)
        policy.residual.delta.zero_()
        _, base = objective(rows, frames)
    assert (chosen >= base - 1e-5).all()
    assert logs["return_after"] > logs["return_before"], logs


def test_action_plan_starts_at_the_policy_and_adam_raises_the_return(monkeypatch: pytest.MonkeyPatch) -> None:
    """With zero Adam steps the action plan replays zero-shot's imagined return; Adam steps raise it."""
    alg, rows, frames, zero, policy, objective = _frozen_plan(monkeypatch, "action")
    logs = plan_actions(alg, policy, zero, objective, rows, frames, 0, 0.05)
    with torch.no_grad():
        nominal = imagine_tracking(alg, zero, rows, frames, H)
    torch.testing.assert_close(policy(rows, frames, alg._normalize)[0], nominal["actions"][0])
    logs = plan_actions(alg, policy, zero, objective, rows, frames, 20, 0.05)
    assert logs["return_after"] > logs["return_before"], logs


def test_gae_matches_discounted_returns_at_lambda_one() -> None:
    """With lambda 1 the returns are the discounted reward sums to the episode's end."""
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    _, returns = gae(rewards, torch.randn(3, 1), 0.5, 1.0)
    torch.testing.assert_close(returns, torch.tensor([[1 + 0.5 * 2 + 0.25 * 3], [2 + 0.5 * 3], [3.0]]))


def test_ppo_update_moves_the_mean_toward_rewarded_samples() -> None:
    """Samples with positive advantage pull the residual's mean toward them."""
    torch.manual_seed(0)
    residual = Residual("latent_policy", 1, 2, 3, 1, hidden=16)
    log_std = torch.nn.Parameter(torch.zeros(2))
    value = torch.nn.Linear(6, 1)
    obs, z = torch.randn(256, 3), torch.randn(256, 2)
    dz = torch.randn(256, 2)
    batch = {
        "obs_n": obs,
        "z_track": z,
        "progress": torch.zeros(256, 1),
        "dz": dz,
        "log_prob": torch.distributions.Normal(0.0, 1.0).log_prob(dz).sum(-1),
        "advantage": dz[:, 0],
        "return": torch.zeros(256),
    }
    opt = torch.optim.Adam([*residual.parameters(), log_std, *value.parameters()], lr=1e-2)
    ppo_update(residual, log_std, value, opt, batch)
    assert residual.latent(obs, z, None)[:, 0].mean() > 0


def test_tail_latents_of_one_frame_are_the_tracking_latents() -> None:
    """A one-frame window returns each frame's own (projected) latent; the last frame repeats past the end."""
    z = project(torch.randn(5, 4))
    torch.testing.assert_close(tail_latents(z, 0.9, 1), z)
    torch.testing.assert_close(tail_latents(z, 0.9, 3)[-1], z[-1])


def test_terminal_value_enters_the_loss_and_planning_raises_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The handoff value changes the loss, and planning still raises the imagined return with it."""
    alg, rows, targets, _, width = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model):
        net.requires_grad_(False)
    actor_group = next(g for g in alg.learner.imagined_obs.groups if g != alg.learner.spec.state_group)
    policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], H, alg.z_dim), targets, actor_group, 2)
    frames = 2 * torch.randint(0, (STEPS - H) // 2, (rows.batch_size[0],))

    def loss_fn(rollout: dict, scale: float = 1.0) -> tuple:
        return tracking_loss(
            alg, policy, rollout, "features", slice(1, width), slice(0, 1), 1.0, 0.0, False, terminal_scale=scale
        )

    with torch.no_grad():
        policy.residual.start.copy_(frames)
        rollout = imagine_tracking(alg, policy, rows, frames, H)
        assert loss_fn(rollout)[0] != loss_fn(rollout, 0.0)[0]
    logs = plan_latent(policy, plan_objective(alg, policy, H, loss_fn), rows, frames, 20, 0.05)
    assert logs["return_after"] > logs["return_before"], logs


def test_compiled_objective_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compiled planning objective (one graph, no breaks) returns the eager loss and gradient."""
    alg, rows, targets, policy, width = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model):
        net.requires_grad_(False)
    plan_policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], H, alg.z_dim), targets, policy.actor_group, 2)
    frames = 2 * torch.randint(0, (STEPS - H) // 2, (rows.batch_size[0],))
    plan_policy.residual.start.copy_(frames)
    torch.nn.init.normal_(plan_policy.residual.delta, std=0.1)

    def loss_fn(rollout: dict) -> tuple:
        return tracking_loss(
            alg, plan_policy, rollout, "features", slice(1, width), slice(0, 1), 1.0, 0.01, False, terminal_scale=0.5
        )

    eager = plan_objective(alg, plan_policy, H, loss_fn)
    grads = []
    for objective in (eager, torch.compile(eager, fullgraph=True)):
        plan_policy.residual.delta.grad = None
        loss, _ = objective(rows, frames)
        loss.backward()
        grads.append((loss.detach(), plan_policy.residual.delta.grad.clone()))
    torch.testing.assert_close(grads[1][0], grads[0][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grads[1][1], grads[0][1], rtol=1e-4, atol=1e-5)


def test_shifted_plan_moves_decisions_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shifted replan starts from the last plan moved by the elapsed steps, its last decision repeated."""
    alg, rows, targets, policy, _ = _setup("latent_policy", monkeypatch)
    plan_policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], 8, alg.z_dim), targets, policy.actor_group, 2)
    plan = plan_policy.residual
    with torch.no_grad():
        plan.delta.copy_(torch.arange(8.0).view(1, 8, 1).expand_as(plan.delta))
    frames = torch.full((rows.batch_size[0],), 2)

    def objective(starts: Any, f: torch.Tensor) -> tuple:
        return plan.delta.sum() * 0.0, torch.zeros(())

    plan_latent(plan_policy, objective, rows, frames, 0, 0.1, shift=True)
    torch.testing.assert_close(plan.delta[0, :, 0], torch.tensor([2.0, 3, 4, 5, 6, 6, 6, 6]))
    assert int(plan.start[0]) == 2


def test_latent_change_counts_the_step_from_the_last_applied_latent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Holding the last applied latent costs nothing; starting away from it costs its squared distance."""
    alg, rows, targets, policy, _ = _setup("latent_policy", monkeypatch)
    plan_policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], H, alg.z_dim), targets, policy.actor_group, 2)
    frames = torch.zeros(rows.batch_size[0], dtype=torch.long)
    rollout = {"frames": frames.expand(H, -1), "residuals": torch.zeros(H, rows.batch_size[0], alg.z_dim)}
    assert float(latent_change(plan_policy, rollout)) == 0.0
    plan_policy.residual.prev_z.copy_(-targets.z_track[0].expand_as(plan_policy.residual.prev_z))
    plan_policy.residual.has_prev = True
    expected = (2 * targets.z_track[0]).pow(2).sum()
    torch.testing.assert_close(latent_change(plan_policy, rollout), expected)


def test_compiled_objective_is_reused_across_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    """One compiled objective serves new targets, plans and terminal weights, with the eager values and no recompile."""
    from torch._dynamo.utils import counters

    alg, rows, _, policy, width = _setup("latent_policy", monkeypatch)
    torch.nn.init.normal_(alg.world_model.dynamics[-1].weight, std=0.1)
    for net in (alg.actor, alg.backward_map, alg.forward_map, alg.world_model):
        net.requires_grad_(False)
    torch._dynamo.reset()
    frames = 2 * torch.randint(0, (STEPS - H) // 2, (rows.batch_size[0],))
    compiles = []
    for scale in (0.5, 0.9):
        z = project(torch.randn(STEPS, alg.z_dim))
        targets = ClipTargets(z, z.clone(), torch.randn(STEPS, width - 1), torch.ones(STEPS), tail_latents(z, 0.9, 3))
        plan_policy = ClipPolicy(alg, PlanResidual(rows.batch_size[0], H, alg.z_dim), targets, policy.actor_group, 2)
        plan_policy.residual.start.copy_(frames)
        torch.nn.init.normal_(plan_policy.residual.delta, std=0.1)
        weight = torch.tensor(scale)

        def loss_fn(rollout: dict, plan_policy: ClipPolicy = plan_policy, weight: torch.Tensor = weight) -> tuple:
            return tracking_loss(
                alg, plan_policy, rollout, "features", slice(1, width), slice(0, 1), 1.0, 0.01, False, weight
            )

        eager = plan_objective(alg, plan_policy, H, loss_fn)
        compiled = torch.compile(eager, fullgraph=True)
        torch.testing.assert_close(compiled(rows, frames)[0], eager(rows, frames)[0], rtol=1e-4, atol=1e-5)
        compiles.append(counters["aot_autograd"]["total"])
    assert compiles[1] == compiles[0], compiles
