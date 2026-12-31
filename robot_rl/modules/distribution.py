# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import functools
import math
import numpy as np
import torch
import torch.nn as nn
from collections.abc import Sequence
from torch.distributions import Beta, Normal
from typing import Any

from robot_rl.utils.utils import resolve_callable


class Distribution(nn.Module):
    """Base class for distribution modules.

    Distribution modules encapsulate the stochastic output of a neural model. They define the output structure expected
    from the MLP, manage learnable distribution parameters, and provide methods for sampling, log probability
    computation, and entropy calculation.

    Subclasses must implement all abstract methods and properties to define a specific distribution type.
    """

    def __init__(self, output_dim: int) -> None:
        """Initialize the distribution module.

        Args:
            output_dim: Dimension of the action/output space.
        """
        super().__init__()
        self.output_dim = output_dim

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the distribution parameters given the MLP output.

        Args:
            mlp_output: Raw output from the MLP.
        """
        raise NotImplementedError

    def sample(self, **kwargs: Any) -> torch.Tensor:
        """Sample from the distribution.

        Returns:
            Sampled values.
        """
        raise NotImplementedError

    def sample_and_log_prob(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample and return the sample together with its log probability, summed over the last dimension.

        The default computes the two separately; distributions with a reparameterized sample whose log-prob is
        best evaluated from the pre-sample latent (e.g. squashed Gaussians) should override this so both are
        derived from the *same* draw.

        Returns:
            A tuple ``(sample, log_prob)``.
        """
        sample = self.sample(**kwargs)
        return sample, self.log_prob(sample)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Extract the deterministic (mean) output from the raw MLP output.

        Args:
            mlp_output: Raw output from the MLP.

        Returns:
            The deterministic output (typically the distribution mean).
        """
        raise NotImplementedError

    def as_deterministic_output_module(self) -> nn.Module:
        """Return an export-friendly module that extracts the deterministic output from the MLP output."""
        raise NotImplementedError

    @property
    def input_dim(self) -> int | list[int]:
        """Return the input dimension required by the distribution."""
        raise NotImplementedError

    @classmethod
    def output_dim_for_input_width(cls, width: int) -> int:
        """Return the ``output_dim`` whose :attr:`input_dim` flattens to ``width`` MLP outputs.

        Args:
            width: Width of the MLP's last layer.
        """
        return width

    @property
    def mean(self) -> torch.Tensor:
        """Return the mean of the distribution."""
        raise NotImplementedError

    @property
    def std(self) -> torch.Tensor:
        """Return the standard deviation (or spread measure) of the distribution."""
        raise NotImplementedError

    @property
    def entropy(self) -> torch.Tensor:
        """Return the entropy of the distribution, summed over the last dimension."""
        raise NotImplementedError

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return the distribution parameters as a tuple of tensors.

        These are the distribution-specific parameters needed to reconstruct the distribution (e.g., mean and std for
        Gaussian, alpha and beta for Beta). They are stored during rollouts and used for KL divergence computation.
        """
        raise NotImplementedError

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Compute the log probability of the given outputs, summed over the last dimension.

        Args:
            outputs: Values to compute the log probability for.

        Returns:
            Log probability summed over the last dimension.
        """
        raise NotImplementedError

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute the KL divergence KL(old || new) between two distributions of this type.

        The KL divergence measures how the old distribution diverges from the new distribution.
        This is used for adaptive learning rate scheduling in policy optimization.

        Args:
            old_params: Parameters of the old distribution (as returned by :attr:`params`).
            new_params: Parameters of the new distribution (as returned by :attr:`params`).

        Returns:
            KL divergence summed over the last dimension.
        """
        raise NotImplementedError

    def export_std(self) -> torch.Tensor | None:
        """Return the input-independent std of a plain Gaussian for export, or ``None`` for any other distribution."""
        return None

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Initialize distribution-specific weights in the MLP.

        This is called after MLP creation to set up any special weight initialization
        required by the distribution (e.g., initializing std head weights).

        Args:
            mlp: The MLP module whose weights may need initialization.
        """
        pass


class GaussianDistribution(Distribution):
    """Gaussian distribution module with state-independent standard deviation.

    This distribution parameterizes stochastic outputs using a multivariate Gaussian with diagonal covariance. The
    standard deviation can be a learnable parameter or a constant. It can be parameterized in either "scalar" space or
    "log" space and is clamped to a specified range.

    .. note::
        If the standard deviation type is set to "log", the provided arguments are still interpreted in scalar space,
        and converted to log space internally.
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_range: tuple[float, float] = (1e-6, 1e6),
        std_type: str = "scalar",
        learn_std: bool = True,
    ) -> None:
        """Initialize the Gaussian distribution module.

        Args:
            output_dim: Dimension of the action/output space.
            init_std: Initial standard deviation.
            std_range: Range for the standard deviation. Should be a tuple of (min, max) values for clamping.
            std_type: Parameterization of the standard deviation: "scalar" or "log".
            learn_std: Whether the standard deviation should be learnable. If False, it will be fixed to `init_std`.
        """
        super().__init__(output_dim)
        self.std_type = std_type

        # Learnable std parameters
        if std_type == "scalar":
            self.std_param = nn.Parameter(init_std * torch.ones(output_dim), requires_grad=learn_std)
        elif std_type == "log":
            self.log_std_param = nn.Parameter(torch.log(init_std * torch.ones(output_dim)), requires_grad=learn_std)
        else:
            raise ValueError(f"Unknown standard deviation type: {std_type}. Should be 'scalar' or 'log'.")

        # Clamp the std range to ensure numerical stability and store log space range if needed
        self.std_range = list(std_range)
        self.std_range[0] = max(self.std_range[0], 1e-6)  # Avoid zero std for numerical stability
        self.log_std_range = [float(np.log(self.std_range[0])), float(np.log(self.std_range[1]))]

        # Internal torch distribution (populated by update())
        self._distribution: Normal | None = None

        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

    def _clamped_std(self) -> torch.Tensor:
        """Return the std parameter clamped to its configured range."""
        if self.std_type == "scalar":
            return self.std_param.clamp(self.std_range[0], self.std_range[1])
        return torch.exp(self.log_std_param.clamp(self.log_std_range[0], self.log_std_range[1]))

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the Gaussian distribution from MLP output."""
        self._distribution = Normal(mlp_output, self._clamped_std())

    def export_std(self) -> torch.Tensor | None:
        """Return the clamped std as a detached constant for export."""
        return self._clamped_std().detach().clone()

    def sample(self, **kwargs: Any) -> torch.Tensor:
        """Sample from the Gaussian distribution."""
        return self._distribution.sample()  # type: ignore

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Extract the mean from the MLP output."""
        return mlp_output

    def as_deterministic_output_module(self) -> nn.Module:
        """Return an export-friendly module that extracts the mean from the MLP output."""
        return _IdentityDeterministicOutput()

    @property
    def input_dim(self) -> int:
        """Return the input dimension required by the distribution."""
        return self.output_dim

    @property
    def mean(self) -> torch.Tensor:
        """Return the mean of the Gaussian distribution."""
        return self._distribution.mean  # type: ignore

    @property
    def std(self) -> torch.Tensor:
        """Return the standard deviation of the Gaussian distribution."""
        return self._distribution.stddev  # type: ignore

    @property
    def entropy(self) -> torch.Tensor:
        """Return the entropy of the Gaussian distribution, summed over the last dimension."""
        return self._distribution.entropy().sum(dim=-1)  # type: ignore

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return (mean, std) of the current Gaussian distribution."""
        return (self.mean, self.std)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Compute the log probability under the Gaussian, summed over the last dimension."""
        return self._distribution.log_prob(outputs).sum(dim=-1)  # type: ignore

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute KL(old || new) between two Gaussian distributions."""
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        return torch.distributions.kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std)).sum(dim=-1)


class HeteroscedasticGaussianDistribution(GaussianDistribution):
    """Gaussian distribution module with state-dependent standard deviation.

    This distribution parameterizes stochastic outputs using a multivariate Gaussian with diagonal covariance. The
    standard deviation is output by the MLP alongside the mean, making it state-dependent. It can be parameterized in
    either "scalar" space or "log" space, and is clamped to a specified range.

    .. note::
        If the standard deviation type is set to "log", the provided arguments are still interpreted in scalar space,
        and converted to log space internally.
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_range: tuple[float, float] = (1e-6, 1e6),
        std_type: str = "scalar",
    ) -> None:
        """Initialize the heteroscedastic Gaussian distribution module.

        Args:
            output_dim: Dimension of the action/output space.
            init_std: Initial standard deviation (used to initialize the MLP's std head bias).
            std_range: Range for the standard deviation. Should be a tuple of (min, max) values for clamping.
            std_type: Parameterization of the standard deviation: "scalar" or "log".
        """
        # Skip GaussianDistribution.__init__ to avoid creating unnecessary learnable std parameters.
        Distribution.__init__(self, output_dim)
        self.std_type = std_type
        self.init_std = init_std

        if std_type not in ("scalar", "log"):
            raise ValueError(f"Unknown standard deviation type: {std_type}. Should be 'scalar' or 'log'.")

        # Clamp the std range to ensure numerical stability and store log space range if needed
        self.std_range = list(std_range)
        self.std_range[0] = max(self.std_range[0], 1e-6)  # Avoid zero std for numerical stability
        self.log_std_range = [float(np.log(self.std_range[0])), float(np.log(self.std_range[1]))]

        # Internal torch distribution (populated by update())
        self._distribution: Normal | None = None

        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the Gaussian distribution from MLP output."""
        if self.std_type == "scalar":
            mean, std = torch.unbind(mlp_output, dim=-2)
            std = torch.clamp(std, self.std_range[0], self.std_range[1])
        elif self.std_type == "log":
            mean, log_std = torch.unbind(mlp_output, dim=-2)
            log_std = torch.clamp(log_std, self.log_std_range[0], self.log_std_range[1])
            std = torch.exp(log_std)
        self._distribution = Normal(mean, std)

    def export_std(self) -> torch.Tensor | None:
        """Return ``None``: the std is state-dependent, so it cannot be exported as a constant."""
        return None

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Extract the mean from the MLP output (first slice of the second-to-last dimension)."""
        return mlp_output[..., 0, :]

    def as_deterministic_output_module(self) -> nn.Module:
        """Return export-friendly module that extracts the mean from the MLP output."""
        return _FirstSliceDeterministicOutput()

    @property
    def input_dim(self) -> list[int]:
        """Return the input dimension required by the distribution.

        The MLP must output a tensor of shape ``[..., 2, output_dim]`` where the first slice along the second-to-last
        dimension is the mean and the second is the standard deviation (or log standard deviation).
        """
        return [2, self.output_dim]

    @classmethod
    def output_dim_for_input_width(cls, width: int) -> int:
        """Return the ``output_dim`` whose ``[2, output_dim]`` input flattens to ``width`` MLP outputs."""
        return width // 2

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Initialize the std head weights in the MLP."""
        # Initialize weights and biases for the std portion of the last layer
        torch.nn.init.zeros_(mlp[-2].weight[self.output_dim :])  # type: ignore
        if self.std_type == "scalar":
            torch.nn.init.constant_(mlp[-2].bias[self.output_dim :], self.init_std)  # type: ignore
        elif self.std_type == "log":
            init_std_log = torch.log(torch.tensor(self.init_std + 1e-7))
            torch.nn.init.constant_(mlp[-2].bias[self.output_dim :], init_std_log)  # type: ignore


class TruncatedGaussianDistribution(GaussianDistribution):
    """Truncated Gaussian (Normal) distribution module with state-independent standard deviation.

    This distribution parametrizes actions using a multivariate Gaussian with diagonal covariance. The standard
    deviation can be a fixed or learnable parameter that is independent of the model input. It can be parameterized in
    either "scalar" space (directly) or "log" space. The distribution output is truncated, but gradients are preserved.
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_type: str = "scalar",
        learn_std: bool = True,
        low: float = -1.0,
        high: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        """Initialize the truncated Gaussian distribution module.

        Args:
            output_dim: Dimension of the action/output space.
            init_std: Initial standard deviation.
            std_type: Parameterization of the standard deviation: "scalar" or "log".
            learn_std: Whether the std is learnable. If False, it is held fixed at ``init_std``.
            low: Lower bound for Gaussian output.
            high: Upper bound for Gaussian output.
            eps: A small tolerance to subtract from the upper bound and add to the lower bound.
        """
        Distribution.__init__(self, output_dim)
        self.std_type = std_type

        if std_type == "scalar":
            self.std_param = nn.Parameter(init_std * torch.ones(output_dim), requires_grad=learn_std)
        elif std_type == "log":
            self.log_std_param = nn.Parameter(torch.log(init_std * torch.ones(output_dim)), requires_grad=learn_std)
        else:
            raise ValueError(f"Unknown standard deviation type: {std_type}. Should be 'scalar' or 'log'.")

        self._distribution: Normal | None = None

        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

        self._low = low
        self._high = high
        self._eps = eps
        # Affine factors for the tanh-shaped mean.
        self._mean_scale = (high - low) / 2
        self._mean_offset = (high + low) / 2

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the truncated Gaussian distribution from MLP output, with the mean shaped by tanh into (low, high)."""
        mean = self._mean_scale * torch.tanh(mlp_output) + self._mean_offset
        if self.std_type == "scalar":
            std = self.std_param.expand_as(mean)
        elif self.std_type == "log":
            std = torch.exp(self.log_std_param).expand_as(mean)
        self._distribution = Normal(mean, std)

    def export_std(self) -> torch.Tensor | None:
        """Return ``None``: a truncated Gaussian is not described by ``(mean, std)`` alone."""
        return None

    def sample(self, std_clip: float | None = None) -> torch.Tensor:
        """Sample from the Gaussian distribution.

        Uses :meth:`Normal.rsample` so the sampled action carries gradient w.r.t. the actor's parameters via ``mean``.
        """
        x = self._distribution.rsample()  # type: ignore
        if std_clip is not None:
            x = torch.clamp(x, self.mean - std_clip, self.mean + std_clip)
        return self._clamp(x)

    def _clamp(self, x: torch.Tensor) -> torch.Tensor:
        """Clamp sampled x to range [low + eps, high - eps] while preserving original gradient."""
        clamped_x = torch.clamp(x, self._low + self._eps, self._high - self._eps)
        return x - x.detach() + clamped_x.detach()

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Extract the mean from the MLP output, shaped by tanh into (low, high)."""
        return self._mean_scale * torch.tanh(mlp_output) + self._mean_offset

    def as_deterministic_output_module(self) -> nn.Module:
        """Return an export-friendly module that returns the MLP output shaped by tanh into ``[low, high]``."""
        return _TanhScaledDeterministicOutput(self._mean_scale, self._mean_offset)


class BetaDistribution(Distribution):
    """Beta distribution module for bounded action spaces.

    This distribution parameterizes stochastic outputs using a Beta distribution, which naturally constrains samples
    to [0, 1]. Samples are linearly rescaled to ``action_range``, which defaults to ``(-1.0, 1.0)``.

    The MLP must output a tensor of shape ``[..., 2, output_dim]``, where the first slice along the second-to-last
    dimension contains the raw alpha parameters and the second contains the raw beta parameters. Both are passed
    through ``Softplus + 1`` to ensure they are strictly greater than 1, which guarantees a unimodal distribution.
    """

    def __init__(
        self,
        output_dim: int,
        action_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        """Initialize the Beta distribution module.

        Args:
            output_dim: Dimension of the action/output space.
            action_range: Interval ``(min, max)`` to which Beta samples in ``[0, 1]`` are linearly rescaled.
                Defaults to ``(-1.0, 1.0)``.
        """
        super().__init__(output_dim)

        # Compute scaling and offset for rescaling samples
        self.action_range = action_range
        self._range_scale = action_range[1] - action_range[0]
        self._range_offset = action_range[0]
        self._log_range_scale = np.log(self._range_scale)

        self._distribution: Beta | None = None
        self._alpha: torch.Tensor | None = None
        self._beta: torch.Tensor | None = None

        # Disable args validation for speedup
        Beta.set_default_validate_args(False)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the Beta distribution from MLP output."""
        alpha_raw, beta_raw = torch.unbind(mlp_output, dim=-2)
        self._alpha = torch.nn.functional.softplus(alpha_raw) + 1.0
        self._beta = torch.nn.functional.softplus(beta_raw) + 1.0
        self._distribution = Beta(self._alpha, self._beta)

    def sample(self, **kwargs: Any) -> torch.Tensor:
        """Sample from the Beta distribution and rescale to ``action_range``."""
        return self._distribution.sample() * self._range_scale + self._range_offset  # type: ignore

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Extract the mean from the MLP output and rescale to ``action_range``."""
        alpha_raw, beta_raw = torch.unbind(mlp_output, dim=-2)
        alpha = torch.nn.functional.softplus(alpha_raw) + 1.0
        beta = torch.nn.functional.softplus(beta_raw) + 1.0
        return (alpha / (alpha + beta)) * self._range_scale + self._range_offset

    def as_deterministic_output_module(self) -> nn.Module:
        """Return export-friendly module that computes the mean from the MLP output."""
        return _BetaDeterministicOutput(self._range_scale, self._range_offset)

    @property
    def input_dim(self) -> list[int]:
        """Return the input dimension required by the distribution.

        The MLP must output a tensor of shape ``[..., 2, output_dim]`` where the first slice along the second-to-last
        dimension is the raw alpha parameter and the second is the raw beta parameter.
        """
        return [2, self.output_dim]

    @classmethod
    def output_dim_for_input_width(cls, width: int) -> int:
        """Return the ``output_dim`` whose ``[2, output_dim]`` input flattens to ``width`` MLP outputs."""
        return width // 2

    @property
    def mean(self) -> torch.Tensor:
        """Return the mean of the Beta distribution, rescaled to ``action_range``."""
        return (self._alpha / (self._alpha + self._beta)) * self._range_scale + self._range_offset  # type: ignore

    @property
    def std(self) -> torch.Tensor:
        """Return the standard deviation of the Beta distribution, rescaled to ``action_range``."""
        return self._distribution.stddev * self._range_scale  # type: ignore

    @property
    def entropy(self) -> torch.Tensor:
        """Return the entropy of the Beta distribution, summed over the last dimension."""
        return self._distribution.entropy().sum(dim=-1)  # type: ignore

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return ``(alpha, beta)`` of the current Beta distribution."""
        return (self._alpha, self._beta)  # type: ignore

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Compute the log probability under the Beta distribution, summed over the last dimension.

        Outputs are unscaled from ``action_range`` back to ``[0, 1]`` before computing the log probability.
        The Jacobian correction for the linear rescaling is included.
        """
        unscaled = (outputs - self._range_offset) / self._range_scale
        unscaled = unscaled.clamp(1e-6, 1.0 - 1e-6)
        # Jacobian correction: log p(y) = log p(x) - log(scale), where y = x * scale + offset
        return (self._distribution.log_prob(unscaled) - self._log_range_scale).sum(dim=-1)  # type: ignore

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute KL(old || new) between two Beta distributions."""
        old_alpha, old_beta = old_params
        new_alpha, new_beta = new_params
        return torch.distributions.kl_divergence(Beta(old_alpha, old_beta), Beta(new_alpha, new_beta)).sum(dim=-1)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Initialize the beta-parameter head weights to zero for a near-uniform initial distribution."""
        torch.nn.init.zeros_(mlp[-2].weight[self.output_dim :])  # type: ignore
        torch.nn.init.zeros_(mlp[-2].bias[self.output_dim :])  # type: ignore


def _vmf_bessel_terms(kappa: torch.Tensor, half: int, cf_extra: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""``(log C_p(kappa), A_p(kappa))`` for a scalar concentration and ``p = 2 * half``, differentiably.

    Uses a downward recurrence for the Bessel ratios :math:`r_k = I_k(\kappa)/I_{k-1}(\kappa)`, which are bounded
    in ``(0, 1)`` and hence numerically stable. ``log I_{p/2-1}`` is then accumulated from
    :math:`\log I_0(\kappa) = \kappa + \log(\text{i0e}(\kappa))` and the log-ratios; everything is plain arithmetic
    so autograd yields the exact gradients (with :math:`\frac{d}{d\kappa}(-\log C_p) = A_p`).
    """
    nu = half - 1  # order of the normalizer's Bessel term, I_{p/2-1}; A_p = r_{p/2} = ratios[half]
    m = half + cf_extra
    # Downward recurrence r_k = 1/(2k/kappa + r_{k+1}); seed r_{m+1} at the continued-fraction fixed
    # point (sqrt(1+s^2)-s, s=(m+1)/kappa) so it converges immediately for large kappa.
    ratios: list[torch.Tensor | None] = [None] * (half + 1)
    s = (m + 1) / kappa
    r = torch.sqrt(1.0 + s * s) - s
    for k in range(m, 0, -1):
        r = 1.0 / (2.0 * k / kappa + r)
        if k <= half:
            ratios[k] = r
    a_ratio = ratios[half]  # I_{p/2}/I_{p/2-1}
    # log I_{nu} = log I_0 + sum_{j=1}^{nu} log r_j, with log I_0 = kappa + log(i0e(kappa)).
    log_i_nu = kappa + torch.log(torch.special.i0e(kappa))
    for j in range(1, nu + 1):
        log_i_nu = log_i_nu + torch.log(ratios[j])
    log_norm = nu * torch.log(kappa) - half * math.log(2.0 * math.pi) - log_i_nu
    return log_norm.squeeze(), a_ratio.squeeze()


_vmf_bessel_terms_fused = torch.compile(_vmf_bessel_terms, fullgraph=True, dynamic=False)
# per-state concentrations: one fused kernel over a batch whose size varies between rollout and update
_vmf_bessel_terms_fused_rows = torch.compile(_vmf_bessel_terms, fullgraph=True, dynamic=None)


@functools.cache
def _has_triton() -> bool:
    """Whether inductor can generate GPU kernels here."""
    from torch.utils._triton import has_triton

    return has_triton()


# Proposals per row in the vMF rejection sampler. Wood's acceptance rate is at least 0.7 for p = 256, so a
# row misses all 32 with probability below 1e-17.
VMF_PROPOSALS = 32


def _wood_b(kappa: torch.Tensor, d: float) -> torch.Tensor:
    """Wood's ``b = (-2 kappa + sqrt(4 kappa^2 + d^2)) / d``, written without the cancellation at large kappa."""
    return d / (2.0 * kappa + torch.sqrt(4.0 * kappa * kappa + d * d))


def _wood_noise(kappa: torch.Tensor, d: float, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first accepted of :data:`VMF_PROPOSALS` ``Beta(d/2, d/2)`` proposals per row, and whether any was."""
    kappa = kappa.double()  # the acceptance test's terms cancel to well below float32's resolution
    b = _wood_b(kappa, d)
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + d * torch.log((1.0 - x0 * x0).clamp_min(1e-300))
    conc = torch.full((), d / 2.0, device=device)
    z_prop = Beta(conc, conc, validate_args=False).sample((batch, VMF_PROPOSALS)).double()
    w_prop = (1.0 - (1.0 + b) * z_prop) / (1.0 - (1.0 - b) * z_prop)
    u = torch.rand(batch, VMF_PROPOSALS, device=device, dtype=torch.float64)
    accept = kappa * w_prop + d * torch.log((1.0 - x0 * w_prop).clamp_min(1e-300)) - c >= torch.log(u)
    first = accept.to(torch.uint8).argmax(dim=1, keepdim=True)  # argmax returns the first maximal index
    return z_prop.gather(1, first).squeeze(1), accept.any(dim=1)


class VonMisesFisherDistribution(Distribution):
    r"""von Mises-Fisher distribution on the unit hypersphere :math:`S^{d-1}`.

    The directional analogue of a Gaussian: a unit mean direction :math:`\hat{\mu}` and a scalar concentration
    :math:`\kappa \ge 0`; samples are unit vectors. Entropy is bounded above by the uniform-sphere entropy
    (:math:`\kappa \to 0`) and vanishes as :math:`\kappa \to \infty`. ``init_std`` sets the initial
    concentration :math:`\kappa_0 = 1/\text{init\_std}^2` and :attr:`std` reports :math:`1/\sqrt{\kappa}`, so a
    smaller std means more concentrated (matching Gaussian semantics). :meth:`sample_and_log_prob` is
    reparameterized for SAC-style updates; the :math:`\kappa`-dependence of the rejection acceptance probability
    is ignored.

    Reference:
        - Wood. "Simulation of the von Mises Fisher distribution." Communications in Statistics 23(1) (1994).
        - Davidson et al. "Hyperspherical Variational Auto-Encoders." arXiv preprint arXiv:1804.00891 (2018).
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        learn_std: bool = True,
        kappa_range: tuple[float, float] = (1e-2, 1e5),
        cf_extra_terms: int = 64,
        state_dependent_kappa: bool = False,
    ) -> None:
        """Initialize the von Mises-Fisher distribution module.

        Args:
            output_dim: Dimension ``p`` of the ambient space (the sphere is ``S^{p-1}``). Must be even.
            init_std: Initial (asymptotic tangent) standard deviation; sets ``kappa = 1 / init_std**2``.
            learn_std: Whether the concentration is a learnable parameter. If False, it is fixed at its initial value.
            kappa_range: ``(min, max)`` clamp applied to the concentration for numerical stability.
            cf_extra_terms: Extra terms used to seed the backward Bessel-ratio recurrence (higher = more accurate).
            state_dependent_kappa: Whether the MLP outputs ``log kappa`` per state as an extra last output, in place
                of the single learnable concentration.
        """
        super().__init__(output_dim)
        if output_dim % 2 != 0:
            raise ValueError(f"VonMisesFisherDistribution requires an even output_dim, got {output_dim}.")

        # Concentration in log-space for positivity: one learnable scalar, or the MLP's extra output per state.
        init_kappa = 1.0 / max(init_std, 1e-6) ** 2
        self.state_dependent_kappa = state_dependent_kappa
        self.init_log_kappa = math.log(init_kappa)
        if not state_dependent_kappa:
            self.log_kappa = nn.Parameter(torch.log(torch.tensor([init_kappa])), requires_grad=learn_std)
        self.kappa_range = (float(kappa_range[0]), float(kappa_range[1]))
        self.log_kappa_range = (math.log(self.kappa_range[0]), math.log(self.kappa_range[1]))
        self._cf_extra = int(cf_extra_terms)

        # Current state (populated by update())
        self._mu: torch.Tensor | None = None  # [B, p] unit mean direction
        self._kappa: torch.Tensor | None = None  # scalar concentration, or [...] per state
        self._log_norm: torch.Tensor | None = None  # log C_p(kappa)
        self._a_ratio: torch.Tensor | None = None  # A_p(kappa) = I_{p/2}(kappa) / I_{p/2-1}(kappa)

    def _bessel_terms(self, kappa: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(log C_p(kappa), A_p(kappa))`` for a scalar concentration, differentiably.

        See :func:`_vmf_bessel_terms`; fused on CUDA with Triton, and by the enclosing graph when compiled.
        """
        # inside a compiled region the Triton check would break the graph (dynamo does not trace it)
        fused = not torch.compiler.is_compiling() and kappa.is_cuda and _has_triton()
        fn = _vmf_bessel_terms_fused if fused else _vmf_bessel_terms
        return fn(kappa, self.output_dim // 2, self._cf_extra)

    def _bessel_terms_rows(self, kappa: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`_bessel_terms` for a tensor of per-state concentrations, fused over the batch on CUDA."""
        fused = not torch.compiler.is_compiling() and kappa.is_cuda and _has_triton()
        if not fused:
            return _vmf_bessel_terms(kappa, self.output_dim // 2, self._cf_extra)
        kappa = kappa.reshape(-1)
        torch._dynamo.mark_dynamic(kappa, 0)  # only the batch varies; the Bessel order stays a constant
        log_norm, a_ratio = _vmf_bessel_terms_fused_rows(kappa, self.output_dim // 2, self._cf_extra)
        return log_norm.reshape(self._kappa_shape), a_ratio.reshape(self._kappa_shape)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the distribution: mean direction = normalized MLP output, concentration = kappa param or output."""
        if self.state_dependent_kappa:
            self._mu = torch.nn.functional.normalize(mlp_output[..., : self.output_dim], dim=-1)
            log_kappa = mlp_output[..., self.output_dim].clamp(*self.log_kappa_range)
            self._kappa = torch.exp(log_kappa)
            self._kappa_shape = self._kappa.shape
            self._log_norm, self._a_ratio = self._bessel_terms_rows(self._kappa)
            return
        self._mu = torch.nn.functional.normalize(mlp_output, dim=-1)
        self._kappa = torch.exp(self.log_kappa).clamp(self.kappa_range[0], self.kappa_range[1])
        self._log_norm, self._a_ratio = self._bessel_terms(self._kappa)

    def sample(self, std_clip: float | None = None) -> torch.Tensor:
        """Sample unit vectors from the vMF distribution via Wood's rejection algorithm (no gradient).

        Supports arbitrary leading dims (e.g. meta-RL's [batch, seq, p] tensors): leading dims are flattened
        for the per-row rejection sampler, then restored. ``std_clip`` is accepted for interface compatibility
        but unused (vMF spread is set by the concentration).
        """
        with torch.no_grad():
            return self._rsample()

    def sample_and_log_prob(self, std_clip: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized ``(sample, log_prob)`` from a single draw.

        Gradients flow to the mean direction and concentration through both the sample and its log-prob;
        the acceptance probability's kappa-dependence is ignored (Davidson et al., 2018).
        """
        x = self._rsample()
        return x, self.log_prob(x)

    def _rsample(self) -> torch.Tensor:
        """Sample unit vectors, differentiably w.r.t. ``(mu, kappa)`` when grad is enabled.

        The rejection noise (accepted Beta draws) is sampled without gradient; the tangential component
        ``w = mu . x`` is then rebuilt from it as a differentiable function of the concentration, and the
        orthogonal-projection construction keeps the sample differentiable in the mean direction.
        """
        mu = self._mu  # [..., p]
        p = mu.shape[-1]
        lead = mu.shape[:-1]
        flat_mu = mu.reshape(-1, p)  # [N, p]
        n = flat_mu.shape[0]
        device = mu.device
        d = float(p - 1)
        kappa = self._kappa.reshape(-1) if self.state_dependent_kappa else self._kappa.squeeze()
        with torch.no_grad():
            noise_kappa = kappa.detach().unsqueeze(-1) if self.state_dependent_kappa else kappa.detach()
            z = self._sample_weight_noise(n, p, noise_kappa, device)  # [N]
        b = _wood_b(kappa, d)
        w = (1.0 - (1.0 + b) * z) / (1.0 - (1.0 - b) * z)
        # Direction orthogonal to mu, uniform on the (p-2)-subsphere.
        v = torch.randn(n, p, device=device)
        v = v - (v * flat_mu).sum(dim=-1, keepdim=True) * flat_mu
        v = torch.nn.functional.normalize(v, dim=-1)
        x = w.unsqueeze(-1) * flat_mu + torch.sqrt((1.0 - w * w).clamp_min(1e-12)).unsqueeze(-1) * v
        x = torch.nn.functional.normalize(x, dim=-1)  # defensive re-normalization
        return x.reshape(*lead, p)

    def _sample_weight_noise(self, batch: int, p: int, kappa: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Rejection-sample the Beta noise behind the tangential component ``w`` (Wood, 1994).

        Each row keeps the first accepted of :data:`VMF_PROPOSALS` proposals (fixed shapes, no host sync); a row
        with none keeps ``z = 0.5``, the mode.
        """
        z, accepted = _wood_noise(kappa, float(p - 1), batch, device)
        return torch.where(accepted, z, 0.5).float()

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Return the unit mean direction (the deterministic action is the mode of the vMF)."""
        return torch.nn.functional.normalize(mlp_output[..., : self.output_dim], dim=-1)

    def as_deterministic_output_module(self) -> nn.Module:
        """Return an export-friendly module that normalizes the MLP output to the unit mean direction."""
        return _NormalizeDeterministicOutput(self.output_dim if self.state_dependent_kappa else None)

    @property
    def input_dim(self) -> int:
        """Return the MLP width: the raw mean direction, plus ``log kappa`` when the concentration is per state."""
        return self.output_dim + int(self.state_dependent_kappa)

    @classmethod
    def output_dim_for_input_width(cls, width: int) -> int:
        """Return the even ``output_dim`` of a ``width``-wide MLP output; an odd width carries ``log kappa`` last."""
        return width - width % 2

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Start a per-state concentration at ``init_std`` in every state."""
        if self.state_dependent_kappa:
            head = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
            torch.nn.init.zeros_(head.weight[self.output_dim :])
            torch.nn.init.constant_(head.bias[self.output_dim :], self.init_log_kappa)

    @property
    def mean(self) -> torch.Tensor:
        """Return the unit mean direction."""
        return self._mu  # type: ignore

    @property
    def std(self) -> torch.Tensor:
        """Return the (asymptotic tangent) standard deviation ``1/sqrt(kappa)``, broadcast to the mean's shape."""
        kappa = self._kappa.unsqueeze(-1) if self.state_dependent_kappa else self._kappa  # type: ignore
        return torch.ones_like(self._mu) * kappa.rsqrt()  # type: ignore

    @property
    def entropy(self) -> torch.Tensor:
        r"""Return the vMF entropy ``-log C_p(kappa) - kappa * A_p(kappa)``, broadcast over leading dims."""
        ent = -self._log_norm - self._kappa.squeeze() * self._a_ratio
        lead = self._mu.shape[:-1]  # type: ignore
        if self.state_dependent_kappa:
            return ent.reshape(lead)
        return ent.reshape((1,) * len(lead)).expand(lead)  # type: ignore

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return ``(mean_direction, kappa)``; kappa broadcast to ``[..., 1]`` over leading dims for KL."""
        lead = self._mu.shape[:-1]  # type: ignore
        if self.state_dependent_kappa:
            return (self._mu, self._kappa.unsqueeze(-1))  # type: ignore
        kappa_b = self._kappa.reshape((1,) * len(lead) + (1,)).expand(*lead, 1)  # type: ignore
        return (self._mu, kappa_b)  # type: ignore

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Compute ``log C_p(kappa) + kappa * (mu . x)`` for unit-vector ``outputs``."""
        dot = (self._mu * outputs).sum(dim=-1)  # type: ignore
        kappa = self._kappa if self.state_dependent_kappa else self._kappa.squeeze()  # type: ignore
        return self._log_norm + kappa * dot

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        r"""Compute ``KL(old || new)`` between two vMF distributions.

        :math:`\mathrm{KL} = \log C_p(\kappa_0) - \log C_p(\kappa_1)
        + A_p(\kappa_0)\,(\kappa_0 - \kappa_1\,\hat{\mu}_0^\top\hat{\mu}_1)`.
        """
        mu0, kappa0_b = old_params
        mu1, kappa1_b = new_params
        if self.state_dependent_kappa:
            kappa0, kappa1 = kappa0_b.squeeze(-1), kappa1_b.squeeze(-1)
            self._kappa_shape = kappa0.shape
            log_norm0, a0 = self._bessel_terms_rows(kappa0)
            log_norm1, _ = self._bessel_terms_rows(kappa1)
        else:
            kappa0 = kappa0_b.reshape(-1)[0]
            kappa1 = kappa1_b.reshape(-1)[0]
            log_norm0, a0 = self._bessel_terms(kappa0)
            log_norm1, _ = self._bessel_terms(kappa1)
        dot = (mu0 * mu1).sum(dim=-1)
        return (log_norm0 - log_norm1) + a0 * (kappa0 - kappa1 * dot)


class SquashedTanhGaussianDistribution(Distribution):
    r"""Squashed (tanh) diagonal Gaussian for SAC-style reparameterized, bounded actions.

    A diagonal Gaussian in *pre-squash* space (mean = MLP output, state-independent std) is passed through
    ``tanh`` and affinely mapped onto ``(low, high)``: :math:`a = \text{scale}\cdot\tanh(u) + \text{offset}`.
    Sampling is reparameterized (``rsample``) so gradients flow through the action, and :meth:`log_prob`
    includes the tanh change-of-variables (Jacobian) correction. The scalar std is learnable or fixed and is
    clamped in log-space to ``[log_std_min, log_std_max]``.

    Use :meth:`sample_and_log_prob` for the SAC actor update: it derives the action and its log-prob from the
    *same* pre-squash draw (numerically stable). :meth:`log_prob` on an arbitrary action inverts the squash
    with ``atanh`` and is less precise near the bounds.
    """

    def __init__(
        self,
        output_dim: int,
        init_noise_std: float = 1.0,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        learn_std: bool = True,
        low: float | Sequence[float] = -1.0,
        high: float | Sequence[float] = 1.0,
        eps: float = 1e-6,
        state_dependent_std: bool = False,
        init_mean_scale: float | None = None,
        unit_log_prob: bool = False,
        start: float | Sequence[float] = 0.0,
    ) -> None:
        """Initialize the squashed-tanh Gaussian distribution module.

        Args:
            output_dim: Dimension of the action/output space.
            init_noise_std: Initial (pre-squash) standard deviation.
            log_std_min: Lower clamp on the log standard deviation.
            log_std_max: Upper clamp on the log standard deviation.
            learn_std: Whether the std is learnable. If False it is held fixed at ``init_noise_std``.
            low: Lower bound of the squashed action range, one value or one per dimension.
            high: Upper bound of the squashed action range, one value or one per dimension.
            eps: Small tolerance for the ``atanh`` inversion in :meth:`log_prob`.
            state_dependent_std: Whether the MLP outputs the log-std per state (after the mean) instead of the
                learnable parameter.
            init_mean_scale: Std of the mean head's initial weights, with its bias set so that every action starts
                near ``start``. None keeps the default initialization.
            unit_log_prob: Give densities of the action rescaled to ``[-1, 1]``, so that a target entropy means the
                same whatever the ranges are.
            start: Where ``init_mean_scale`` starts the actions, one value or one per dimension; kept off the bounds.
        """
        super().__init__(output_dim)
        self.state_dependent_std = state_dependent_std
        self.init_log_std = math.log(init_noise_std)
        if not state_dependent_std:
            self.log_std_param = nn.Parameter(
                torch.log(init_noise_std * torch.ones(output_dim)), requires_grad=learn_std
            )
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self._eps = eps
        self.init_mean_scale = init_mean_scale
        self.unit_log_prob = unit_log_prob
        self._start = torch.as_tensor(start, dtype=torch.float).expand(output_dim).clone()
        low_t = torch.atleast_1d(torch.as_tensor(low, dtype=torch.float)).clone()
        high_t = torch.atleast_1d(torch.as_tensor(high, dtype=torch.float)).clone()
        if not (high_t > low_t).all():
            raise ValueError("Every upper action bound must be above its lower bound.")
        # not in the state dict: the bounds are configuration, and older checkpoints carry none
        self.register_buffer("_scale", (high_t - low_t) / 2, persistent=False)
        self.register_buffer("_offset", (high_t + low_t) / 2, persistent=False)

        self._mean_pre: torch.Tensor | None = None  # pre-squash mean (MLP output)
        self._std: torch.Tensor | None = None
        self._distribution: Normal | None = None

        Normal.set_default_validate_args(False)

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the pre-squash Gaussian from MLP output (mean, then the per-state log-std if enabled)."""
        if self.state_dependent_std:
            self._mean_pre = mlp_output[..., : self.output_dim]
            log_std = mlp_output[..., self.output_dim :].clamp(self.log_std_min, self.log_std_max)
            self._std = torch.exp(log_std)
        else:
            self._mean_pre = mlp_output
            log_std = self.log_std_param.clamp(self.log_std_min, self.log_std_max)
            self._std = torch.exp(log_std).expand_as(mlp_output)
        self._distribution = Normal(self._mean_pre, self._std)

    def _squash(self, pre_tanh: torch.Tensor) -> torch.Tensor:
        """Map a pre-squash sample into ``(low, high)`` via tanh + affine scaling."""
        return self._scale * torch.tanh(pre_tanh) + self._offset

    def _log_prob_from_pre_tanh(self, pre_tanh: torch.Tensor) -> torch.Tensor:
        """Log-prob of the squashed action derived from its pre-squash sample, summed over the last dim.

        Applies the tanh Jacobian correction with the numerically stable identity
        ``log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))`` plus ``log(scale)`` for the affine map.
        """
        base = self._distribution.log_prob(pre_tanh)  # type: ignore
        jac = 2.0 * (math.log(2.0) - pre_tanh - torch.nn.functional.softplus(-2.0 * pre_tanh))
        logp = (base - jac).sum(dim=-1)
        return logp if self.unit_log_prob else logp - torch.log(self._scale).expand(self.output_dim).sum()

    def sample(self, std_clip: float | None = None) -> torch.Tensor:
        """Reparameterized sample of a squashed action (``std_clip`` accepted for interface compat, unused)."""
        return self._squash(self._distribution.rsample())  # type: ignore

    def sample_and_log_prob(self, std_clip: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized ``(action, log_prob)`` from a single pre-squash draw (the SAC actor-update path)."""
        pre_tanh = self._distribution.rsample()  # type: ignore
        return self._squash(pre_tanh), self._log_prob_from_pre_tanh(pre_tanh)

    def noise_sensitivity(self, outputs: torch.Tensor) -> torch.Tensor:
        """How far each action dimension moves per unit of its standardized Gaussian noise, at ``outputs``."""
        t = (outputs - self._offset) / self._scale
        return self._scale * (1.0 - t.square()).clamp_min(0.0) * self._std  # type: ignore[operator]

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Log-prob of an arbitrary squashed action, inverting the squash with ``atanh`` (less precise)."""
        t = ((outputs - self._offset) / self._scale).clamp(-1.0 + self._eps, 1.0 - self._eps)
        pre_tanh = torch.atanh(t)
        return self._log_prob_from_pre_tanh(pre_tanh)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Return the squashed mean action (the deterministic policy output)."""
        return self._squash(mlp_output[..., : self.output_dim])

    def as_deterministic_output_module(self) -> nn.Module:
        """Return an export-friendly module that squashes the MLP output into ``[low, high]``."""
        return _TanhScaledDeterministicOutput(self._scale, self._offset, self.output_dim)

    @property
    def input_dim(self) -> int:
        """Return the MLP width: the pre-squash mean, plus the log-std when it is per state."""
        return self.output_dim * (2 if self.state_dependent_std else 1)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Start a per-state std at ``init_noise_std`` in every state, and the mean near zero when asked to."""
        head = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
        if self.init_mean_scale is not None:
            torch.nn.init.normal_(head.weight[: self.output_dim], std=self.init_mean_scale)
            start = ((self._start - self._offset.cpu()) / self._scale.cpu()).clamp(-0.95, 0.95)
            with torch.no_grad():
                head.bias[: self.output_dim] = torch.atanh(start).to(head.bias)
        if self.state_dependent_std:
            torch.nn.init.zeros_(head.weight[self.output_dim :])
            torch.nn.init.constant_(head.bias[self.output_dim :], self.init_log_std)

    @property
    def mean(self) -> torch.Tensor:
        """Return the squashed mean action."""
        return self._squash(self._mean_pre)  # type: ignore

    @property
    def std(self) -> torch.Tensor:
        """Return the pre-squash standard deviation."""
        return self._std  # type: ignore

    @property
    def entropy(self) -> torch.Tensor:
        """Return the *pre-squash* Gaussian entropy summed over the last dim.

        The true squashed entropy has no closed form (SAC uses ``-log_prob`` instead); this exposes the
        pre-squash Gaussian entropy so generic entropy consumers keep working.
        """
        return self._distribution.entropy().sum(dim=-1)  # type: ignore

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """Return ``(pre_squash_mean, std)`` of the current distribution."""
        return (self._mean_pre, self._std)  # type: ignore

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute KL between the *pre-squash* Gaussians."""
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        return torch.distributions.kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std)).sum(dim=-1)


class VonMisesFisherTanhGaussianDistribution(Distribution):
    """A vMF direction over the leading dimensions joined with a squashed-tanh Gaussian over the last ``tail_dim``.

    For an action that is a latent on the sphere plus a few bounded commands (e.g. a gaze target): the two parts
    are independent, so log-probabilities and entropies add.
    """

    def __init__(
        self,
        output_dim: int,
        tail_dim: int = 2,
        init_std: float = 1.0,
        learn_std: bool = True,
        kappa_range: tuple[float, float] = (1e-2, 1e5),
        tail_init_noise_std: float = 0.5,
        tail_learn_std: bool = True,
        tail_low: float = -1.0,
        tail_high: float = 1.0,
        state_dependent_kappa: bool = False,
        tail_state_dependent_std: bool = False,
    ) -> None:
        """Initialize both parts.

        Args:
            output_dim: Total action dimension; the first ``output_dim - tail_dim`` are the vMF direction.
            tail_dim: Number of trailing bounded dimensions.
            init_std: The vMF part's initial tangent std (``kappa = 1 / init_std**2``).
            learn_std: Whether the vMF concentration is learnable.
            kappa_range: Clamp on the vMF concentration.
            tail_init_noise_std: The tail's initial pre-squash std.
            tail_learn_std: Whether the tail's std is learnable.
            tail_low: Lower bound of the tail actions.
            tail_high: Upper bound of the tail actions.
            state_dependent_kappa: Whether the vMF part reads its ``log kappa`` from the network per state.
            tail_state_dependent_std: Whether the tail reads its log-std from the network per state.
        """
        super().__init__(output_dim)
        self.head_dim = output_dim - tail_dim
        self.head = VonMisesFisherDistribution(
            self.head_dim, init_std, learn_std, kappa_range, state_dependent_kappa=state_dependent_kappa
        )
        self.tail = SquashedTanhGaussianDistribution(
            tail_dim,
            tail_init_noise_std,
            learn_std=tail_learn_std,
            low=tail_low,
            high=tail_high,
            state_dependent_std=tail_state_dependent_std,
        )

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split an action into its vMF and tail parts."""
        return x[..., : self.head_dim], x[..., self.head_dim :]

    def _split_mlp(self, mlp_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the network output into the vMF part's inputs (with a per-state ``log kappa``) and the tail's."""
        width = self.head.input_dim
        return mlp_output[..., :width], mlp_output[..., width:]

    def update(self, mlp_output: torch.Tensor) -> None:
        """Update the vMF part from the leading outputs and the squashed Gaussian from the trailing ones."""
        head, tail = self._split_mlp(mlp_output)
        self.head.update(head)
        self.tail.update(tail)

    def sample(self, std_clip: float | None = None) -> torch.Tensor:
        """Sample both parts and join them."""
        return torch.cat([self.head.sample(), self.tail.sample()], dim=-1)

    def sample_and_log_prob(self, std_clip: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized joint sample and its log-prob (the sum of the parts')."""
        head, head_logp = self.head.sample_and_log_prob()
        tail, tail_logp = self.tail.sample_and_log_prob()
        return torch.cat([head, tail], dim=-1), head_logp + tail_logp

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        """Return the vMF mean direction joined with the squashed tail mean."""
        head, tail = self._split_mlp(mlp_output)
        return torch.cat([self.head.deterministic_output(head), self.tail.deterministic_output(tail)], dim=-1)

    def as_deterministic_output_module(self) -> nn.Module:
        """Export module applying each part's deterministic output to its slice."""
        return _SplitDeterministicOutput(
            self.head.input_dim, self.head.as_deterministic_output_module(), self.tail.as_deterministic_output_module()
        )

    @property
    def input_dim(self) -> int:
        """The MLP outputs the raw vMF direction (and its ``log kappa``) then the tail's pre-squash mean."""
        return self.head.input_dim + self.tail.input_dim

    @classmethod
    def output_dim_for_input_width(cls, width: int) -> int:
        """Return the action dimension for a ``width``-wide output; not inferable when kappa is per state."""
        return width

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        """Initialize only the per-state spread rows: the vMF ``log kappa`` after its direction, the tail log-std."""
        last = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
        if self.head.state_dependent_kappa:
            row = slice(self.head_dim, self.head_dim + 1)
            torch.nn.init.zeros_(last.weight[row])
            torch.nn.init.constant_(last.bias[row], self.head.init_log_kappa)
        if self.tail.state_dependent_std:
            rows = slice(self.head.input_dim + self.tail.output_dim, self.head.input_dim + self.tail.input_dim)
            torch.nn.init.zeros_(last.weight[rows])
            torch.nn.init.constant_(last.bias[rows], self.tail.init_log_std)

    @property
    def mean(self) -> torch.Tensor:
        """The joined means."""
        return torch.cat([self.head.mean, self.tail.mean], dim=-1)

    @property
    def std(self) -> torch.Tensor:
        """The joined spreads (vMF tangent std, tail pre-squash std)."""
        return torch.cat([self.head.std, self.tail.std], dim=-1)

    @property
    def entropy(self) -> torch.Tensor:
        """The sum of the parts' entropies."""
        return self.head.entropy + self.tail.entropy

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        """The vMF parameters followed by the tail's."""
        return (*self.head.params, *self.tail.params)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Return the sum of the parts' log-probs."""
        head, tail = self._split(outputs)
        return self.head.log_prob(head) + self.tail.log_prob(tail)

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Return the sum of the parts' KL divergences."""
        return self.head.kl_divergence(old_params[:2], new_params[:2]) + self.tail.kl_divergence(
            old_params[2:], new_params[2:]
        )


class _SplitDeterministicOutput(nn.Module):
    """Exportable module applying one deterministic output to the leading slice and another to the rest."""

    def __init__(self, split: int, head: nn.Module, tail: nn.Module) -> None:
        super().__init__()
        self.split = split
        self.head = head
        self.tail = tail

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.head(mlp_output[..., : self.split]), self.tail(mlp_output[..., self.split :])], dim=-1)


class _IdentityDeterministicOutput(nn.Module):
    """Exportable module that returns the MLP output as is."""

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output


class _NormalizeDeterministicOutput(nn.Module):
    """Exportable module that L2-normalizes the MLP output (its first ``dim`` entries) to the vMF mean direction."""

    def __init__(self, dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        out = mlp_output if self.dim is None else mlp_output[..., : self.dim]
        return torch.nn.functional.normalize(out, dim=-1)


class _ClampedDeterministicOutput(nn.Module):
    """Exportable module that returns the MLP output clamped to ``[low, high]``."""

    def __init__(self, low: float, high: float) -> None:
        super().__init__()
        self.low = low
        self.high = high

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.clamp(mlp_output, self.low, self.high)


class _TanhScaledDeterministicOutput(nn.Module):
    """Exportable module that returns ``scale * tanh(mlp_output) + offset`` over the first ``dim`` outputs."""

    def __init__(self, scale: float | torch.Tensor, offset: float | torch.Tensor, dim: int | None = None) -> None:
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float).detach().clone())
        self.register_buffer("offset", torch.as_tensor(offset, dtype=torch.float).detach().clone())
        self.dim = dim

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        out = mlp_output if self.dim is None else mlp_output[..., : self.dim]
        return self.scale * torch.tanh(out) + self.offset


class _FirstSliceDeterministicOutput(nn.Module):
    """Exportable module that extracts the mean from the MLP output (first slice of the second-to-last dimension)."""

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output[..., 0, :]


class _BetaDeterministicOutput(nn.Module):
    """Exportable module that computes the mean of the Beta distribution from the MLP output."""

    def __init__(self, range_scale: float, range_offset: float) -> None:
        super().__init__()
        self.range_scale = range_scale
        self.range_offset = range_offset

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        alpha_raw, beta_raw = torch.unbind(mlp_output, dim=-2)
        alpha = torch.nn.functional.softplus(alpha_raw) + 1.0
        beta = torch.nn.functional.softplus(beta_raw) + 1.0
        return (alpha / (alpha + beta)) * self.range_scale + self.range_offset


def bound_by_clip_actions(distribution_cfg: dict, clip_actions: float) -> bool:
    """Set a truncated-Gaussian distribution cfg's bounds to ``+-clip_actions``, in place.

    Args:
        distribution_cfg: A distribution cfg; one that names no class is left alone.
        clip_actions: The runner's action clip.

    Returns:
        Whether the cfg names :class:`TruncatedGaussianDistribution` or a subclass of it, and so was bounded.
    """
    class_name = distribution_cfg.get("class_name")
    if class_name is None or not issubclass(resolve_callable(class_name), TruncatedGaussianDistribution):
        return False
    distribution_cfg["low"], distribution_cfg["high"] = -clip_actions, clip_actions
    return True
