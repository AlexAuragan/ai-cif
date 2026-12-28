import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Categorical

from ai_cif.model.model import BattleModel, TransformerBattleModel
from ai_cif.training.trajectory import PackedRollout, Trajectory
from ai_cif.vectorization.tensorizer import BattleBatch


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    public_value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    epochs: int = 4
    minibatch_size: int = 256

    # Stop the epochs when the decision-weighted mean approx KL of the
    # update exceeds kl_target * kl_ratio_threshold.
    kl_target: float = 0.2
    kl_ratio_threshold: float | None = None

    # GAE
    gamma: float = 1.0
    gae_lambda: float = 0.95

    def __post_init__(self) -> None:
        numeric_fields = (
            "learning_rate",
            "clip_epsilon",
            "value_coef",
            "public_value_coef",
            "entropy_coef",
            "max_grad_norm",
            "kl_target",
            "gamma",
            "gae_lambda",
        )

        for name in numeric_fields:
            try:
                finite = math.isfinite(getattr(self, name))
            except TypeError as error:
                raise ValueError(f"{name} must be a real number") from error

            if not finite:
                raise ValueError(f"{name} must be finite")

        if self.kl_ratio_threshold is not None:
            try:
                finite = math.isfinite(self.kl_ratio_threshold)
            except TypeError as error:
                raise ValueError(
                    "kl_ratio_threshold must be a real number or None"
                ) from error

            if not finite:
                raise ValueError("kl_ratio_threshold must be finite")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")

        if not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be in (0, 1)")

        for name in (
            "value_coef",
            "public_value_coef",
            "entropy_coef",
            "max_grad_norm",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError("epochs must be a nonnegative integer")

        if self.epochs < 0:
            raise ValueError("epochs must be >= 0")

        if isinstance(self.minibatch_size, bool) or not isinstance(
            self.minibatch_size, int
        ):
            raise TypeError("minibatch_size must be a positive integer")

        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be > 0")

        if self.kl_target <= 0:
            raise ValueError("kl_target must be > 0")

        if self.kl_ratio_threshold is not None and self.kl_ratio_threshold <= 0:
            raise ValueError("kl_ratio_threshold must be > 0 or None")

        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")

        if not 0 <= self.gae_lambda <= 1:
            raise ValueError("gae_lambda must be in [0, 1]")


@dataclass(frozen=True)
class PPOMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float

    approx_kl: float
    max_approx_kl: float
    # approx_kl / kl_target, directly comparable to kl_ratio_threshold.
    kl_ratio: float
    clip_fraction: float

    early_stop: bool

    mean_value: float
    mean_return: float

    explained_variance: float

    # None when the rollout has no oracle observations.
    public_value_loss: float | None = None


def compute_gae(
    rollout: PackedRollout,
    old_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.empty_like(old_values)
    returns = torch.empty_like(old_values)

    decision_rewards = rollout.decision_rewards

    offset = 0

    for trajectory_index, trajectory_length_tensor in enumerate(
        rollout.trajectory_lengths
    ):
        trajectory_length = int(trajectory_length_tensor.item())
        end = offset + trajectory_length

        values = old_values[offset:end]
        terminal_reward = rollout.rewards[trajectory_index].to(
            device=values.device, dtype=values.dtype
        )

        zero = values.new_zeros(())
        next_value = zero
        next_advantage = zero

        for local_index in range(trajectory_length - 1, -1, -1):
            is_terminal = local_index == trajectory_length - 1

            step_reward = (
                zero
                if decision_rewards is None
                else decision_rewards[offset + local_index].to(
                    device=values.device, dtype=values.dtype
                )
            )
            reward = step_reward + (
                terminal_reward if is_terminal else zero
            )

            value = values[local_index]

            delta = reward + gamma * next_value - value

            advantage = delta + gamma * gae_lambda * next_advantage

            advantages[offset + local_index] = advantage
            returns[offset + local_index] = advantage + value

            next_value = value
            next_advantage = advantage

        offset = end

    return advantages, returns


def _rollout_old_values(
    model: BattleModel | TransformerBattleModel,
    rollout: PackedRollout,
    device: torch.device,
    minibatch_size: int,
    oracle_observations: BattleBatch | None = None,
) -> torch.Tensor:
    if rollout.oracle_observations is None:
        return rollout.old_values

    if oracle_observations is None:
        oracle_observations = rollout.oracle_observations

    values: list[torch.Tensor] = []

    model.eval()

    with torch.inference_mode():
        for start in range(0, rollout.decision_count, minibatch_size):
            end = min(start + minibatch_size, rollout.decision_count)

            indices = torch.arange(start, end, dtype=torch.long)

            oracle_batch = oracle_observations.index_select(indices).to(device)

            batch_values = model._privileged_value(oracle_batch)

            # Old values live on CPU for GAE; no complete oracle batch is copied
            # back merely to compute these values.
            values.append(batch_values.cpu())

    return torch.cat(values, dim=0)


def ppo_update(
    model: BattleModel | TransformerBattleModel,
    optimizer: torch.optim.Optimizer,
    trajectories: list[Trajectory] | PackedRollout,
    config: PPOConfig,
    device: torch.device,
) -> PPOMetrics:
    rollout = (
        trajectories
        if isinstance(trajectories, PackedRollout)
        else PackedRollout.from_trajectories(trajectories)
    )

    if rollout.decision_count == 0:
        raise ValueError("No decisions to train on")

    cpu_device = torch.device("cpu")

    # These return the original tensors when already on CPU. Only minibatches
    # are transferred to the training device below.
    observations = rollout.observations.to(cpu_device)
    oracle_observations = (
        rollout.oracle_observations.to(cpu_device)
        if rollout.oracle_observations is not None
        else None
    )

    old_values_cpu = _rollout_old_values(
        model=model,
        rollout=rollout,
        device=device,
        minibatch_size=config.minibatch_size,
        oracle_observations=oracle_observations,
    )

    advantages_cpu, returns_cpu = compute_gae(
        rollout,
        old_values=old_values_cpu,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )

    if advantages_cpu.numel() > 1:
        advantages_cpu = (advantages_cpu - advantages_cpu.mean()) / (
            advantages_cpu.std(unbiased=False) + 1e-8
        )

    actions = rollout.actions.to(device)
    old_log_probs = rollout.old_log_probs.to(device)
    old_values = old_values_cpu.to(device)
    returns = returns_cpu.to(device)
    advantages = advantages_cpu.to(device)

    count = rollout.decision_count

    metric_sums: dict[str, Tensor] = {}
    metric_count = 0
    maximum_approx_kl: Tensor | None = None

    model.train()

    early_stop = False

    for _ in range(config.epochs):
        permutation = torch.randperm(count, device=device)
        # One transfer per epoch avoids a GPU-to-CPU synchronization in every
        # minibatch while CPU observations and device tensors share an order.
        cpu_permutation = permutation.cpu()

        for start in range(0, count, config.minibatch_size):
            cpu_indices = cpu_permutation[start : start + config.minibatch_size]
            indices = permutation[start : start + config.minibatch_size]

            batch = observations.index_select(cpu_indices).to(device)

            oracle_batch = (
                oracle_observations.index_select(cpu_indices).to(device)
                if oracle_observations is not None
                else None
            )

            batch_size = int(cpu_indices.shape[0])
            batch_actions = actions.index_select(0, indices)
            batch_old_log_probs = old_log_probs.index_select(0, indices)
            batch_returns = returns.index_select(0, indices)
            batch_advantages = advantages.index_select(0, indices)

            # The public and selected value heads share this single model pass.
            logits, public_values, values = model.forward_with_values(
                batch, oracle_batch=oracle_batch
            )

            distribution = Categorical(logits=logits)

            new_log_probs = distribution.log_prob(batch_actions)
            entropy = distribution.entropy().mean()

            log_ratio = new_log_probs - batch_old_log_probs
            ratio = torch.exp(log_ratio)

            # Nonnegative Monte Carlo KL estimator, equivalent to k3 in
            # http://joschu.net/blog/kl-approx.html.
            approx_kl = ((ratio - 1.0) - log_ratio).mean()

            clip_fraction = (
                ((ratio - 1.0).abs() > config.clip_epsilon).float().mean()
            )

            unclipped = ratio * batch_advantages

            clipped = (
                torch.clamp(
                    ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
                )
                * batch_advantages
            )

            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = torch.nn.functional.mse_loss(values, batch_returns)

            public_value_loss = (
                torch.nn.functional.mse_loss(public_values, batch_returns)
                if oracle_batch is not None
                else None
            )

            total_loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * entropy
            )

            if public_value_loss is not None:
                total_loss = (
                    total_loss + config.public_value_coef * public_value_loss
                )

            minibatch_metrics = {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "total_loss": total_loss,
                "approx_kl": approx_kl,
                "clip_fraction": clip_fraction,
            }

            if public_value_loss is not None:
                minibatch_metrics["public_value_loss"] = public_value_loss

            # Record every evaluated batch, including one that triggers early
            # stopping. Metrics are decision-weighted, not minibatch-weighted.
            for name, value in minibatch_metrics.items():
                weighted = value.detach() * batch_size
                metric_sums[name] = metric_sums.get(name, 0.0) + weighted

            metric_count += batch_size
            detached_kl = approx_kl.detach()
            maximum_approx_kl = (
                detached_kl
                if maximum_approx_kl is None
                else torch.maximum(maximum_approx_kl, detached_kl)
            )

            if config.kl_ratio_threshold is not None:
                # Stop on the decision-weighted mean approx KL of the update
                # so far, not a single minibatch's estimate: taking a max over
                # many noisy minibatch estimates trips the threshold on almost
                # every update even when the update's overall drift is small.
                # This synchronization is necessary to make the stopping
                # decision. No metrics otherwise synchronize inside the loop.
                kl_value = float(
                    (metric_sums["approx_kl"] / metric_count).item()
                )

                if kl_value > config.kl_target * config.kl_ratio_threshold:
                    early_stop = True
                    break

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm
            )

            optimizer.step()

        if early_stop:
            break

    model.eval()

    value_explained_variance = explained_variance(old_values, returns)

    def weighted_metric(name: str) -> float:
        if metric_count == 0 or name not in metric_sums:
            return 0.0

        return float((metric_sums[name] / metric_count).item())

    approx_kl = weighted_metric("approx_kl")

    return PPOMetrics(
        policy_loss=weighted_metric("policy_loss"),
        value_loss=weighted_metric("value_loss"),
        entropy=weighted_metric("entropy"),
        total_loss=weighted_metric("total_loss"),
        approx_kl=approx_kl,
        max_approx_kl=(
            0.0
            if maximum_approx_kl is None
            else float(maximum_approx_kl.item())
        ),
        kl_ratio=approx_kl / config.kl_target,
        clip_fraction=weighted_metric("clip_fraction"),
        early_stop=early_stop,
        mean_value=float(old_values.mean().item()),
        mean_return=float(returns.mean().item()),
        explained_variance=value_explained_variance,
        public_value_loss=(
            weighted_metric("public_value_loss")
            if oracle_observations is not None
            else None
        ),
    )


def explained_variance(
    predictions: torch.Tensor, targets: torch.Tensor
) -> float:
    target_variance = torch.var(targets, unbiased=False)

    if target_variance <= 1e-8:
        return 0.0

    residual_variance = torch.var(targets - predictions, unbiased=False)

    return float((1.0 - residual_variance / target_variance).item())
