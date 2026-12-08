"""CPU tests for Distillation-PPO: a CNN+GRU student cloning a privileged MLP teacher under a PPO term."""

import torch
from tensordict import TensorDict

import pytest

from robot_rl.algorithms import DistillationPPO

NUM_ENVS = 6
OBS_DIM = 5
IMG = (1, 8, 8)
ACT_DIM = 3
STEPS = 4


class _DummyDistillVecEnv:
    """A VecEnv with the student's 1D and image groups, the teacher's privileged group and a critic group."""

    def __init__(self, done_prob: float = 0.2) -> None:
        self.num_envs = NUM_ENVS
        self.num_actions = ACT_DIM
        self.done_prob = done_prob
        self.cfg = None

    def _obs(self) -> TensorDict:
        return TensorDict(
            {
                "policy": torch.randn(self.num_envs, OBS_DIM),
                "image": torch.rand(self.num_envs, *IMG),
                "teacher": torch.randn(self.num_envs, OBS_DIM + 2),
                "critic": torch.randn(self.num_envs, OBS_DIM + 2),
            },
            batch_size=self.num_envs,
        )

    def get_observations(self) -> TensorDict:
        return self._obs()

    def step(self, actions: torch.Tensor) -> tuple:
        dones = (torch.rand(self.num_envs) < self.done_prob).long()
        extras = {"time_outs": torch.zeros(self.num_envs, dtype=torch.bool)}
        return self._obs(), torch.randn(self.num_envs), dones, extras


def _cfg(**algorithm: object) -> dict:
    return {
        "num_steps_per_env": STEPS,
        "obs_groups": {"student": ["policy", "image"], "teacher": ["teacher"], "critic": ["critic"]},
        "student": {
            "class_name": "CNNRNNModel",
            "hidden_dims": [16],
            "obs_normalization": True,
            "rnn_type": "gru",
            "rnn_hidden_dim": 8,
            "rnn_num_layers": 1,
            "cnn_cfg": {
                "output_channels": [2],
                "kernel_size": 3,
                "stride": 2,
                "activation": "elu",
                "global_pool": "avg",
            },
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5},
        },
        "teacher": {
            "class_name": "MLPModel",
            "hidden_dims": [16],
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [16], "obs_normalization": True},
        "algorithm": {
            "class_name": "DistillationPPO",
            "num_learning_epochs": 2,
            "gradient_length": 2,
            "learning_rate": 1e-3,
            "max_grad_norm": 1.0,
            "loss_type": "mse",
            "bc_weight": 1.0,
            "bc_weight_final": 0.1,
            "bc_anneal_updates": 4,
            **algorithm,
        },
        "multi_gpu": None,
    }


def _build(**algorithm: object) -> tuple[DistillationPPO, _DummyDistillVecEnv]:
    env = _DummyDistillVecEnv()
    alg = DistillationPPO.construct_algorithm(env.get_observations(), env, _cfg(**algorithm), device="cpu")
    alg.teacher_loaded = True
    alg.train_mode()
    return alg, env


def _rollout(alg: DistillationPPO, env: _DummyDistillVecEnv) -> None:
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(STEPS):
            actions = alg.act(obs)
            obs, rewards, dones, extras = env.step(actions)
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)


class TestDistillationPPO:
    """The combined update trains both models, anneals the cloning weight and checkpoints the critic."""

    def test_update_reports_every_loss_and_moves_both_models(self) -> None:
        """One update logs the cloning, surrogate, value and entropy losses and steps the student and the critic."""
        torch.manual_seed(0)
        alg, env = _build()
        before_s = [p.detach().clone() for p in alg.student.parameters()]
        before_c = [p.detach().clone() for p in alg.critic.parameters()]
        _rollout(alg, env)
        losses = alg.update()
        for key in ("Loss/behavior", "Loss/surrogate", "Loss/value", "Train/entropy", "Train/clip_fraction"):
            assert key in losses and torch.isfinite(torch.tensor(losses[key])), key
        for key in ("Train/kl", "Train/bc_weight", "Train/bc_learning_rate"):
            assert key in losses and torch.isfinite(torch.tensor(losses[key])), key
        assert abs(losses["Train/bc_weight"] - 1.0) < 1e-9
        assert any(not torch.equal(b, p) for b, p in zip(before_s, alg.student.parameters(), strict=True))
        assert any(not torch.equal(b, p) for b, p in zip(before_c, alg.critic.parameters(), strict=True))

    def test_nll_cloning_pulls_the_student_toward_the_teacher(self) -> None:
        """With the default likelihood loss, the teacher's action grows more likely under the student."""
        torch.manual_seed(0)
        alg, env = _build(loss_type="nll", bc_weight=1.0, bc_weight_final=1.0, critic_warmup_updates=10)
        assert alg.nll_cloning
        obs = env.get_observations()
        teacher_action = alg.teacher(obs).detach()
        with torch.no_grad():
            alg.student.reset()
            alg.student(obs, stochastic_output=True)
            before = alg.student.get_output_log_prob(teacher_action).mean().item()
        for _ in range(6):
            _rollout(alg, env)
            losses = alg.update()
            assert torch.isfinite(torch.tensor(losses["Loss/behavior"]))
        with torch.no_grad():
            alg.student.reset()
            alg.student(obs, stochastic_output=True)
            after = alg.student.get_output_log_prob(teacher_action).mean().item()
        assert after > before

    def test_bc_weight_anneals_linearly_then_holds(self) -> None:
        """The cloning weight falls linearly to its final value over the anneal window and then stays there."""
        torch.manual_seed(0)
        alg, env = _build()
        weights = []
        for _ in range(6):
            _rollout(alg, env)
            weights.append(alg.update()["Train/bc_weight"])
        assert torch.allclose(torch.tensor(weights), torch.tensor([1.0, 0.775, 0.55, 0.325, 0.1, 0.1]))

    def test_adaptive_schedule_moves_only_the_rl_rate(self) -> None:
        """An unreachable KL target shrinks the PPO-phase rate; the cloning phase and the critic keep their own."""
        torch.manual_seed(0)
        alg, env = _build(
            schedule="adaptive",
            desired_kl=1e-12,
            critic_learning_rate=5e-3,
            bc_learning_rate=2e-3,
            min_learning_rate=1e-6,
            learning_rate=1e-3,
            rl_epochs=2,
        )
        assert alg.optimizer.param_groups[1]["lr"] == pytest.approx(5e-3)
        for _ in range(3):
            _rollout(alg, env)
            losses = alg.update()
        assert losses["Train/kl"] > 0.0
        assert alg.learning_rate < 1e-3
        # the cloning replays run last, at the scaled cloning rate
        assert abs(losses["Train/bc_learning_rate"] - 2e-3 * losses["Train/bc_weight"]) < 1e-12
        assert alg.optimizer.param_groups[0]["lr"] == pytest.approx(losses["Train/bc_learning_rate"])
        assert alg.optimizer.param_groups[1]["lr"] == pytest.approx(5e-3)
        fixed, env = _build(learning_rate=1e-3)
        _rollout(fixed, env)
        fixed.update()
        assert fixed.learning_rate == pytest.approx(1e-3)

    def test_critic_warmup_keeps_the_surrogate_out_of_the_loss(self) -> None:
        """During warm-up the student's parameters only move by the cloning and entropy-free losses."""
        torch.manual_seed(0)
        alg, env = _build(critic_warmup_updates=1, bc_weight=0.0, bc_weight_final=0.0)
        before = [p.detach().clone() for p in alg.student.parameters()]
        _rollout(alg, env)
        alg.update()
        # a zero cloning weight and no surrogate leave the student untouched; the critic still learns
        assert all(torch.equal(b, p) for b, p in zip(before, alg.student.parameters(), strict=True))
        _rollout(alg, env)
        alg.update()
        assert any(not torch.equal(b, p) for b, p in zip(before, alg.student.parameters(), strict=True))

    def test_checkpoint_round_trip_and_teacher_only_load(self) -> None:
        """A full checkpoint restores the critic; an RL checkpoint loads only the teacher."""
        torch.manual_seed(0)
        alg, env = _build()
        _rollout(alg, env)
        alg.update()
        saved = alg.save()
        assert {"student_state_dict", "teacher_state_dict", "critic_state_dict", "optimizer_state_dict"} <= set(saved)
        other, _ = _build()
        assert other.load(saved, None, True)
        for a, b in zip(alg.critic.parameters(), other.critic.parameters(), strict=True):
            assert torch.equal(a, b)
        fresh, _ = _build()
        critic_before = [p.detach().clone() for p in fresh.critic.parameters()]
        assert not fresh.load({"actor_state_dict": alg.teacher.state_dict()}, None, True)
        assert fresh.teacher_loaded
        assert all(torch.equal(b, p) for b, p in zip(critic_before, fresh.critic.parameters(), strict=True))
