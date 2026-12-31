# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Iterable
from tensordict import TensorDict


class ReplayBuffer:
    """Storage for the data collected across rollouts.

    The replay storage is populated by adding transitions during the rollout phase.
    """

    class Transition:
        """Storage for a single state transition.

        This class is populated incrementally during the rollout phase and then passed to
        :meth:`ReplayBuffer.add_transition` to record the data.
        """

        def __init__(self) -> None:
            """Initialize an empty transition container."""
            self.observations: TensorDict | None = None
            """Observations at the current step."""

            self.actions: torch.Tensor | None = None
            """Actions taken at the current step."""

            self.rewards: torch.Tensor | None = None
            """Rewards received after the action."""

            self.dones: torch.Tensor | None = None
            """Done flags indicating episode termination or timeout at the current step."""

            self.context: torch.Tensor | None = None
            """Latent context (z) vectors at the current step."""

            self.next_observations: TensorDict | None = None
            """Observations after the current step."""

            self.next_terminated: torch.Tensor | None = None
            """Done flags indicating episode termination after the current step."""

            self.hidden_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None
            """Recurrent state BEFORE this step, ``(layers, num_envs, hidden)``; LSTM passes ``(h, c)``."""

        def clear(self) -> None:
            """Reset all transition fields to None."""
            self.__init__()

    class Batch:
        """A batch of data yielded by the replay buffer.

        This class provides named access to mini-batch fields.
        """

        def __init__(
            self,
            observations: TensorDict,
            next_observations: TensorDict,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            gammas: torch.Tensor,
            context: torch.Tensor,
            next_terminated: torch.Tensor | None = None,
            effective_n_steps: torch.Tensor | None = None,
            hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
            bootstrap_observations: TensorDict | None = None,
            bootstrap_hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
            step_next_observations: TensorDict | None = None,
            step_discounts: torch.Tensor | None = None,
            step_terminated: torch.Tensor | None = None,
        ) -> None:
            """Initialize a batch container over rollout data."""
            self.observations: TensorDict = observations
            """Batch of observations."""

            self.next_observations: TensorDict = next_observations
            """Batch of next observations."""

            self.actions: torch.Tensor = actions
            """Batch of actions."""

            self.rewards: torch.Tensor = rewards
            """Batch of rewards."""

            self.gammas: torch.Tensor = gammas
            """Batch of gammas."""

            self.context: torch.Tensor = context
            """Batch of latent context (z) vectors."""

            self.next_terminated: torch.Tensor | None = next_terminated
            """Batch of terminated flags after the step (true termination only)."""

            self.effective_n_steps: torch.Tensor | None = effective_n_steps
            """Per-sample number of steps actually aggregated (<= n_steps; 1-step or capped at an episode end)."""
            self.hidden = hidden
            """Stored recurrent state before each step, ``(layers, N, hidden)``; ``None`` if the buffer stores none."""
            self.bootstrap_observations = bootstrap_observations
            """Observation of the step whose next observation is bootstrapped from (n-step); ``None`` = this step's."""
            self.bootstrap_hidden = bootstrap_hidden
            """Stored recurrent state before that bootstrap step; ``None`` = ``hidden``."""
            self.step_next_observations = step_next_observations
            """``step_obs_groups`` after every aggregated step, ``(B, n)``; ``None`` if the buffer names no groups."""
            self.step_discounts = step_discounts
            """``(B, n)`` weight of each step in the n-step return; 0 past the first episode end."""
            self.step_terminated = step_terminated
            """``(B, n)`` true-termination flags, whose next observation is the following episode's first."""

    class SequenceBatch:
        """A time-major batch of contiguous per-env windows, for recurrent updates.

        Tensors are ``(L, B, ...)``. A window may span several episodes: ``resets`` marks the steps that
        open a new one, where the recurrent state must be zeroed before the step is consumed. The
        leading ``burn_in`` steps are meant to be replayed WITHOUT gradients to re-derive the hidden
        state; only the steps after them carry a loss.
        """

        def __init__(
            self,
            observations: TensorDict,
            next_observations: TensorDict | None,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            gammas: torch.Tensor,
            context: torch.Tensor,
            next_terminated: torch.Tensor,
            resets: torch.Tensor,
            init_hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
            burn_in: int,
            burn_hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
            ages: torch.Tensor | None = None,
            dones: torch.Tensor | None = None,
            indices: torch.Tensor | None = None,
        ) -> None:
            """Initialize a sequence batch over contiguous rollout windows."""
            self.observations: TensorDict = observations
            self.next_observations: TensorDict | None = next_observations
            """Stored next observations, ``(L, B)``; None when the sampler was asked to skip them."""
            self.actions: torch.Tensor = actions
            self.rewards: torch.Tensor = rewards
            self.gammas: torch.Tensor = gammas
            self.context: torch.Tensor = context
            self.next_terminated: torch.Tensor = next_terminated
            self.resets: torch.Tensor = resets
            """``(L, B)`` 1 at steps that begin a new episode (the previous step was a done); row 0 is 0."""
            self.init_hidden = init_hidden
            """Stored recurrent state at the window's first step; ``None`` if the buffer stores none."""
            self.burn_in: int = burn_in
            """Leading steps to replay without gradients before computing any loss."""
            self.burn_hidden = burn_hidden
            """Stored state before step ``burn_in``: what the rollout actor held where the loss segment starts."""
            self.ages = ages
            """``(B,)`` window age as a fraction of the buffer's per-env capacity (0 = just written)."""
            self.dones = dones
            """``(L, B)`` 1 at steps that end an episode (termination or timeout)."""
            self.indices = indices
            """``(L, B)`` storage index of each step, on the storage device, for reading more of a step later."""

    def __init__(
        self,
        num_envs: int,
        capacity_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        z_dim: int,
        batch_size: int,
        device: str = "cpu",
        keep_terminal: bool = False,
        n_steps: int = 1,
        gamma: float = 0.99,
        hidden_dim: int = 0,
        hidden_layers: int = 1,
        hidden_is_lstm: bool = False,
        obs_dtypes: dict[str, torch.dtype] | None = None,
        obs_quantize: dict[str, tuple[float, float]] | None = None,
        step_obs_groups: list[str] | None = None,
        next_only_groups: list[str] | None = None,
    ) -> None:
        """Initialize the buffer storage.

        Args:
            num_envs: Number of parallel environments feeding the buffer.
            capacity_per_env: Stored transitions per environment (total capacity = ``capacity_per_env * num_envs``).
            obs: A representative observation TensorDict used to size the obs/next-obs storage.
            actions_shape: Shape of a single environment's action.
            z_dim: Latent-context dimension (use ``0`` for algorithms without a latent, e.g. SAC).
            batch_size: Mini-batch size returned by :meth:`sample_mini_batch`.
            device: Storage device.
            keep_terminal: If ``False`` (default; FbCpr), transitions whose ``dones`` is set are dropped, since
                their stored next-obs is a post-reset state. If ``True`` (SAC), all transitions are kept and the
                caller supplies the true pre-reset ``next_observations`` and ``next_terminated``.
            n_steps: Number of steps for n-step returns; ``1`` (default) is single-step. ``>1`` requires
                ``keep_terminal=True`` and returns the discounted n-step return, stopped at episode boundaries.
            gamma: Discount factor used for the n-step return (unused for ``n_steps == 1``).
            hidden_dim: Recurrent hidden size stored per transition; ``0`` (default) stores none.
            hidden_layers: Number of recurrent layers, for sizing the stored state.
            hidden_is_lstm: Store two slots per step (``h`` and ``c``) instead of one.
            obs_dtypes: Storage dtype of the named observation groups (e.g. ``float16`` for a long history); each is
                sampled back in the group's own dtype. Groups not named are stored as given.
            obs_quantize: ``(low, high)`` value range of the named observation groups, stored as ``uint8`` in 256
                levels over that range and read back in the group's own dtype; values outside it are clamped.
            step_obs_groups: Groups whose next observation is returned for every step of an (n-step) sample, so a
                reward can be recomputed from them at sampling time.
            next_only_groups: Groups stored for the next observation alone.
        """
        # store inputs
        self.num_envs = num_envs
        self.capacity_per_env = capacity_per_env
        self.capacity = capacity_per_env * num_envs
        self.device = device
        self.keep_terminal = keep_terminal
        self.n_steps = n_steps
        self.gamma = gamma
        self.step_obs_groups = list(step_obs_groups or [])
        if n_steps > 1 and not keep_terminal:
            raise ValueError("n_steps > 1 requires keep_terminal=True (n-step needs the per-env time sequence).")

        # Core
        # We only take value.shape[1:] to ignore num_envs dimension
        self._obs_dtypes = {key: value.dtype for key, value in obs.items()}
        self._quantize = dict(obs_quantize or {})
        stored = {**(obs_dtypes or {}), **{key: torch.uint8 for key in self._quantize}}
        self.observations = TensorDict(
            {
                key: torch.zeros(self.capacity, *value.shape[1:], dtype=stored.get(key, value.dtype), device=device)
                for key, value in obs.items()
            },
            batch_size=self.capacity,
            device=self.device,
        )
        self.actions = torch.zeros(self.capacity, *actions_shape, device=self.device)
        self.rewards = torch.zeros(self.capacity, device=self.device)
        self.context = torch.zeros(self.capacity, z_dim, device=self.device)
        self.next_observations: TensorDict = self.observations.clone()
        for key in next_only_groups or []:
            # e.g. what a reward is recomputed from: no network reads it at the current step
            del self.observations[key]
        self.next_terminated = torch.zeros(self.capacity, 1, device=self.device).byte()
        self.dones = torch.zeros(self.capacity, 1, device=self.device).byte()  # episode ends (n-step boundaries)
        self.gammas = torch.zeros(self.capacity, 1, device=self.device)

        # recurrent state as it was BEFORE each stored step, so a sampled window can be replayed from
        # its own start (stale under training; sample_sequences burns in)
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.hidden_is_lstm = hidden_is_lstm
        self.hidden: torch.Tensor | None = None
        if hidden_dim > 0:
            slots = 2 if hidden_is_lstm else 1
            self.hidden = torch.zeros(self.capacity, slots, hidden_layers, hidden_dim, device=self.device)

        # counter for the number of transitions stored
        self._curr_idx = 0
        self._is_full = False

        # tensor for selecting mini batches
        self._indices = torch.zeros(batch_size, device=self.device, dtype=torch.long)

    def __len__(self) -> int:
        """Get the total number of transitions currently stored in the buffer."""
        return self.capacity if self._is_full else self._curr_idx

    def stored_observations(self, groups: list[str]) -> TensorDict:
        """Return the stored observations of ``groups``, filled rows only."""
        return self.observations[: len(self)].select(*groups)

    def add_transitions(self, transition: Transition) -> None:
        """Add a transition to the buffer."""
        # Drop transitions whose next_obs is a post-reset state (dones set), unless keep_terminal is set (SAC,
        # where next_obs is the true pre-reset obs). If dones is None, all are valid.
        if transition.dones is None or self.keep_terminal:
            valid_idxs = torch.arange(self.num_envs, device=self.device)
        else:
            valid_idxs = torch.argwhere(~transition.dones.view(-1).bool()).flatten()
        num_valid = len(valid_idxs)
        # Exit if no transitions are valid to store
        if num_valid == 0:
            return
        # Raise error if buffer is too small to store transitions
        if num_valid >= self.capacity:
            raise RuntimeError(
                f"Cannot store {num_valid} transitions in replay buffer of size {self.capacity}. "
                "You may need to increase buffer capacity or decrease num_envs."
            )

        buf_idxs = (torch.arange(0, num_valid, device=self.device) + self._curr_idx) % self.capacity
        self.observations.update_at_(self._stored(transition.observations[valid_idxs], self.observations), buf_idxs)  # type: ignore
        self.next_observations.update_at_(
            self._stored(transition.next_observations[valid_idxs], self.next_observations), buf_idxs
        )  # type: ignore
        self.actions.index_copy_(0, buf_idxs, transition.actions[valid_idxs].to(self.device))  # type: ignore
        self.rewards.index_copy_(0, buf_idxs, transition.rewards[valid_idxs].to(self.device))  # type: ignore
        self.context.index_copy_(0, buf_idxs, transition.context[valid_idxs].to(self.device))  # type: ignore
        self.next_terminated.index_copy_(
            0, buf_idxs, transition.next_terminated[valid_idxs].to(self.device).unsqueeze(-1)
        )  # type: ignore
        # Episode-end flags (for n-step boundaries); zeros when the caller doesn't provide dones.
        dones_src = transition.dones if transition.dones is not None else torch.zeros(self.num_envs, device=self.device)
        self.dones.index_copy_(0, buf_idxs, dones_src.view(-1)[valid_idxs].byte().to(self.device).unsqueeze(-1))

        if self.hidden is not None and transition.hidden_state is not None:
            hs = transition.hidden_state
            parts = list(hs) if isinstance(hs, (tuple, list)) else [hs]
            # (layers, num_envs, hidden) per slot -> (num_valid, slots, layers, hidden)
            stacked = torch.stack([p.detach().to(self.device) for p in parts], dim=0)
            self.hidden.index_copy_(0, buf_idxs, stacked[:, :, valid_idxs].permute(2, 0, 1, 3).contiguous())

        # increment the counter
        self._curr_idx += num_valid
        if self._curr_idx >= self.capacity:
            self._is_full = True
            self._curr_idx -= self.capacity

    def _stored(self, observations: TensorDict, storage: TensorDict) -> TensorDict:
        """The groups of ``observations`` that ``storage`` holds, on its device and in its dtypes."""
        out = observations.select(*storage.keys()).to(self.device)
        for key, value in storage.items():
            if key in self._quantize:
                low, high = self._quantize[key]
                out[key] = ((out[key] - low) * (255.0 / (high - low))).round().clamp(0, 255).to(torch.uint8)
            elif out[key].dtype != value.dtype:
                if value.dtype.is_floating_point and out[key].is_floating_point():
                    # a value past the storage range would come back infinite
                    limit = torch.finfo(value.dtype).max
                    out[key] = out[key].clamp(-limit, limit)
                out[key] = out[key].to(value.dtype)
        return out

    def _read(
        self, observations: TensorDict, idx: torch.Tensor, device: str | None, groups: Iterable[str] | None = None
    ) -> TensorDict:
        """``observations[idx]`` on ``device``, each group back in its own dtype; ``groups`` limits what is read."""
        if groups is not None:
            observations = observations.select(*groups)
        out = observations[idx].to(device)
        for key in out.keys():  # noqa: SIM118 -- TensorDict iterates its batch dim, not keys
            dtype = self._obs_dtypes[key]
            if key in self._quantize:
                low, high = self._quantize[key]
                # in place: a full-size image batch per op is most of the read
                out[key] = out[key].to(dtype).mul_((high - low) / 255.0).add_(low)
            elif out[key].dtype != dtype:
                out[key] = out[key].to(dtype)
        return out

    def sample_mini_batch(self, device: str | None = None, obs_groups: Iterable[str] | None = None) -> Batch:
        """Randomly sample a mini-batch from the replay buffer (with n-step aggregation when ``n_steps > 1``).

        Args:
            device: Device to move the batch to.
            obs_groups: Groups of ``observations`` to read in an n-step batch, whose bootstrap step comes separately
                as ``bootstrap_observations``; None reads all. A single-step batch always reads all.

        Returns:
            The sampled :class:`Batch`.
        """
        if self.n_steps > 1:
            nstep = self._sample_nstep(device, obs_groups)
            if nstep is not None:
                return nstep
            # not enough consecutive data for a full n-step yet -> fall through to single-step sampling

        # Sample indices from uniform distribution
        self._indices.random_(0, len(self))

        steps = {}
        if self.step_obs_groups:
            idx = self._indices.unsqueeze(-1)
            steps = {
                "step_next_observations": self._read(self.next_observations, idx, device, self.step_obs_groups),
                "step_discounts": torch.ones(idx.shape, device=device or self.device),
                "step_terminated": self.next_terminated[idx].squeeze(-1).to(device),
            }
        return ReplayBuffer.Batch(
            self._read(self.observations, self._indices, device),
            self._read(self.next_observations, self._indices, device),
            self.actions[self._indices].to(device),
            self.rewards[self._indices].to(device),
            self.gammas[self._indices].to(device),
            self.context[self._indices].to(device),
            self.next_terminated[self._indices].to(device),
            hidden=self._gather_hidden(self._indices, device) if self.hidden is not None else None,
            effective_n_steps=torch.ones(len(self._indices), 1, dtype=torch.long, device=device or self.device)
            if self.n_steps > 1
            else None,
            **steps,
        )

    def _sample_nstep(self, device: str | None = None, obs_groups: Iterable[str] | None = None) -> Batch | None:
        """Sample a mini-batch with n-step returns over the per-env time sequence (keep_terminal layout).

        A stored index is ``row * num_envs + env``, so env ``e``'s consecutive steps are ``num_envs`` apart. Start
        indices whose n-step window would cross the circular write head are excluded; the discounted return is
        summed until the first episode end, and ``effective_n_steps`` records how many steps were aggregated.
        Returns ``None`` if there is not yet a full n-step window anywhere in the buffer.
        """
        batch_size = self._indices.shape[0]
        cap_rows = self.capacity_per_env
        filled_rows = cap_rows if self._is_full else self._curr_idx // self.num_envs
        write_row = self._curr_idx // self.num_envs
        max_offset = self.n_steps - 1

        # Valid start rows: their n-step window must not cross the write head (same mask for every env).
        rows = torch.arange(filled_rows, device=self.device)
        if self._is_full:
            before = rows < write_row
            safe = torch.where(before, (rows + max_offset) < write_row, (rows + max_offset) < (cap_rows + write_row))
        else:
            safe = (rows + max_offset) < filled_rows
        valid_rows = rows[safe]
        if valid_rows.numel() == 0:
            return None

        # Sample (start row, env) pairs and build the n consecutive flat indices per sample.
        start_rows = valid_rows[torch.randint(valid_rows.numel(), (batch_size,), device=self.device)]
        envs = torch.randint(self.num_envs, (batch_size,), device=self.device)
        return self._nstep_batch(start_rows, envs, device, obs_groups)

    def _nstep_batch(
        self,
        start_rows: torch.Tensor,
        envs: torch.Tensor,
        device: str | None = None,
        obs_groups: Iterable[str] | None = None,
    ) -> Batch:
        """Return the n-step batch from storage rows ``start_rows`` of envs ``envs`` (see :meth:`_sample_nstep`)."""
        cap_rows = self.capacity_per_env
        start_flat = start_rows * self.num_envs + envs
        offsets = torch.arange(self.n_steps, device=self.device)
        step_rows = (start_rows.unsqueeze(-1) + offsets) % cap_rows  # [B, n]
        step_flat = step_rows * self.num_envs + envs.unsqueeze(-1)  # [B, n]

        all_rewards = self.rewards[step_flat]  # [B, n]
        all_dones = self.dones[step_flat].squeeze(-1).float()  # [B, n]

        # Mask that is 1 up to and including the first episode end, 0 afterwards; discounted n-step return.
        dones_shifted = torch.cat([torch.zeros_like(all_dones[..., :1]), all_dones[..., :-1]], dim=-1)
        done_masks = torch.cumprod(1.0 - dones_shifted, dim=-1)
        discounts = torch.pow(torch.tensor(self.gamma, device=self.device), offsets.float())
        n_step_rewards = (all_rewards * done_masks * discounts.view(1, -1)).sum(dim=-1)  # [B]

        # First episode end within the window -> effective horizon + the index whose next-state we bootstrap from.
        first_done = torch.argmax((all_dones > 0).float(), dim=-1)
        no_dones = all_dones.sum(dim=-1) == 0
        first_done = torch.where(no_dones, torch.full_like(first_done, self.n_steps - 1), first_done)
        effective_n = (first_done + 1).unsqueeze(-1).long()  # [B, 1]
        final_flat = step_flat.gather(1, first_done.unsqueeze(-1)).squeeze(-1)  # [B]
        steps = {}
        if self.step_obs_groups:
            steps = {
                "step_next_observations": self._read(self.next_observations, step_flat, device, self.step_obs_groups),
                "step_discounts": (done_masks * discounts.view(1, -1)).to(device),
                "step_terminated": self.next_terminated[step_flat].squeeze(-1).to(device),
            }

        return ReplayBuffer.Batch(
            self._read(self.observations, start_flat, device, obs_groups),
            self._read(self.next_observations, final_flat, device),
            self.actions[start_flat].to(device),
            n_step_rewards.to(device),
            self.gammas[start_flat].to(device),
            self.context[start_flat].to(device),
            self.next_terminated[final_flat].to(device),
            effective_n.to(device),
            hidden=self._gather_hidden(start_flat, device) if self.hidden is not None else None,
            bootstrap_observations=self._read(self.observations, final_flat, device),
            bootstrap_hidden=self._gather_hidden(final_flat, device) if self.hidden is not None else None,
            **steps,
        )

    def sample_sequences(
        self,
        seq_len: int,
        burn_in: int = 0,
        device: str | None = None,
        num_windows: int | None = None,
        priority_group: str | None = None,
        priority: float = 1.0,
        episode_start: bool = False,
        oversample: int = 4,
        next_observations: bool | Iterable[str] = True,
        extend: int = 0,
    ) -> SequenceBatch | None:
        """Sample contiguous per-env windows for a recurrent update.

        A stored index is ``row * num_envs + env``, so env ``e``'s consecutive steps are ``num_envs``
        apart -- the same walk :meth:`_sample_nstep` uses. Windows that would cross the circular write
        head are excluded. Every step is a valid transition (the buffer keeps terminal steps with their
        true next observation); episode boundaries inside a window are reported as ``resets``.

        Args:
            seq_len: Steps that carry a loss.
            burn_in: Leading steps replayed without gradients to re-derive the hidden state. Stored
                states drift as the network trains, so off-policy this should be nonzero.
            device: Device to move the batch to.
            num_windows: Windows per batch. Defaults to ``batch_size // (burn_in + seq_len)`` so the
                flattened steps match the configured mini-batch; a window batch otherwise multiplies
                the mini-batch by the window length, which with image observations is an easy OOM.
            priority_group: Observation group whose last column is a 0/1 seen flag; windows whose loss
                segment contains a seen-to-unseen step within one episode are drawn ``priority`` times as often.
            priority: Relative weight of those windows; 1 samples uniformly.
            episode_start: Start every window on an episode's first step, whose stored state is zero, so the
                window's recurrent state is exact instead of re-derived from a stored (stale) state.
            oversample: Candidate windows drawn per kept window when weighting; it caps how far the weight can
                raise the share of those windows.
            next_observations: False leaves the batch's ``next_observations`` None, for callers that never read them;
                a list of groups reads only those.
            extend: Steps appended after the loss steps (e.g. an n-step bootstrap's horizon); they leave the
                default window count unchanged.

        Returns:
            A :class:`SequenceBatch` of ``L = burn_in + seq_len + extend`` steps, or ``None`` while no window of
            that length fits in the stored data.
        """
        total_len = burn_in + seq_len + extend
        if burn_in + seq_len < 1:
            raise ValueError("sample_sequences needs burn_in + seq_len >= 1")
        batch_size = num_windows if num_windows is not None else max(self._indices.shape[0] // (total_len - extend), 1)
        cap_rows = self.capacity_per_env
        filled_rows = cap_rows if self._is_full else self._curr_idx // self.num_envs
        write_row = self._curr_idx // self.num_envs
        max_offset = total_len - 1

        rows = torch.arange(filled_rows, device=self.device)
        if self._is_full:
            before = rows < write_row
            safe = torch.where(before, (rows + max_offset) < write_row, (rows + max_offset) < (cap_rows + write_row))
        else:
            safe = (rows + max_offset) < filled_rows
        valid_rows = rows[safe]
        if valid_rows.numel() == 0:
            return None

        weighted = priority_group is not None and priority != 1.0
        draws = batch_size * max(oversample, 1) if weighted else batch_size
        if episode_start:
            # keep the candidates whose previous stored step ended an episode; redraw from them to fill the batch
            cand = valid_rows[torch.randint(valid_rows.numel(), (draws * 16,), device=self.device)]
            cand_envs = torch.randint(self.num_envs, (draws * 16,), device=self.device)
            prev_flat = ((cand - 1) % cap_rows) * self.num_envs + cand_envs
            starts = self.dones[prev_flat].view(-1).bool()  # an unfilled predecessor row reads as no done
            if self._is_full:  # the oldest row's predecessor slot holds the newest step, not its previous one
                starts &= cand != write_row
            if not starts.any():
                return None
            pick = torch.randint(int(starts.sum()), (draws,), device=self.device)
            start_rows, envs = cand[starts][pick], cand_envs[starts][pick]
        else:
            start_rows = valid_rows[torch.randint(valid_rows.numel(), (draws,), device=self.device)]
            envs = torch.randint(self.num_envs, (draws,), device=self.device)
        offsets = torch.arange(total_len, device=self.device)
        if weighted:
            rows_c = (start_rows.unsqueeze(-1) + offsets) % cap_rows
            flat_c = (rows_c * self.num_envs + envs.unsqueeze(-1)).reshape(-1)
            seen = (self.observations[priority_group][flat_c][..., -1] > 0.5).reshape(draws, total_len)
            done = self.dones[flat_c].reshape(draws, total_len).bool()
            lost = seen[:, :-1] & ~seen[:, 1:] & ~done[:, :-1]
            has = lost[:, max(burn_in - 1, 0) : burn_in + seq_len - 1].any(dim=1)
            keep = torch.multinomial(1.0 + (priority - 1.0) * has.float(), batch_size, replacement=False)
            start_rows, envs = start_rows[keep], envs[keep]
        step_rows = (start_rows.unsqueeze(-1) + offsets) % cap_rows  # [B, L]
        step_flat = (step_rows * self.num_envs + envs.unsqueeze(-1)).reshape(-1)  # [B*L]

        def _tm(flat: torch.Tensor) -> torch.Tensor:
            """Gathered [B*L, ...] -> time-major [L, B, ...]."""
            return flat.reshape(batch_size, total_len, *flat.shape[1:]).transpose(0, 1).contiguous()

        # a step opens a new episode when the previous stored step was a done; the window's first step
        # starts from its stored state, which is already zero if it begins an episode
        dones = self.dones[step_flat].reshape(batch_size, total_len).float()
        resets = torch.cat([torch.zeros_like(dones[:, :1]), dones[:, :-1]], dim=1).transpose(0, 1).contiguous()

        init_hidden = burn_hidden = None
        if self.hidden is not None:
            init_hidden = self._gather_hidden(step_rows[:, 0] * self.num_envs + envs, device)
            burn_hidden = self._gather_hidden(step_rows[:, min(burn_in, max_offset)] * self.num_envs + envs, device)
        ages = ((write_row - start_rows) % cap_rows).float() / cap_rows

        obs = self._read(self.observations, step_flat, device).reshape(batch_size, total_len).transpose(0, 1)
        next_obs = None
        if next_observations is not False:
            groups = None if next_observations is True else next_observations
            next_obs = self._read(self.next_observations, step_flat, device, groups).reshape(batch_size, total_len)
            next_obs = next_obs.transpose(0, 1)
        return ReplayBuffer.SequenceBatch(
            obs,
            next_obs,
            _tm(self.actions[step_flat]).to(device),
            _tm(self.rewards[step_flat]).to(device),
            _tm(self.gammas[step_flat]).to(device),
            _tm(self.context[step_flat]).to(device),
            _tm(self.next_terminated[step_flat]).to(device),
            resets.to(device),
            init_hidden,
            burn_in,
            burn_hidden,
            ages.to(device),
            dones.transpose(0, 1).contiguous().to(device),
            step_flat.reshape(batch_size, total_len).transpose(0, 1),
        )

    def read_next_observations(
        self, idx: torch.Tensor, device: str | None = None, groups: Iterable[str] | None = None
    ) -> TensorDict:
        """Read the stored next observations at storage indices ``idx`` (e.g. a window's ``indices``) on ``device``."""
        return self._read(self.next_observations, idx, device, groups)

    def _gather_hidden(
        self, flat_idx: torch.Tensor, device: str | None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Gather the stored recurrent state at ``flat_idx`` as ``(layers, B, hidden)``; ``(h, c)`` for LSTMs."""
        h = self.hidden[flat_idx].permute(1, 2, 0, 3).contiguous()  # type: ignore[index]  # (slots, layers, B, H)
        return (h[0].to(device), h[1].to(device)) if self.hidden_is_lstm else h[0].to(device)
