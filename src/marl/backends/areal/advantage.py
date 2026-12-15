"""Precomputed team-advantage hook (plan v2 §4.3 tail, §5.2 check 4).

Wired as ``actor.advantage.compute.implementation =
marl.backends.areal.advantage.precomputed_team_advantage``.

Contract against the locked AReaL v2.1.2 ``AdvantageInputs`` /
``AdvantageResult``:

- The batch arrives padded ``[bs, seq]`` (``batched_call`` output).  The last
  prefix token's logits row predicts the first sampled token, so the whole
  training signal is shifted ONCE from token positions to prediction
  positions (``aligned[..., :-1] = values[..., 1:]``, tail zero-filled).
- ``loss_mask`` marks trainable prediction positions; ``logprobs`` carries
  the rollout behavior logprob there (PPO denominator); ``marl_scaled_adv``
  arrives already team-equal-scaled by ``batch.prepare_step_batch`` and is
  masked to prediction positions.
- Official team scores stay on the row ``rewards`` field for statistics;
  framework token-reward monitors are zero; KL is zero (``kl_ctl: 0.0``).

The pure function ``compute_fields`` is CPU-testable; the hook wrapper
imports AReaL lazily.
"""

from __future__ import annotations

import torch


def to_prediction_positions(values: torch.Tensor) -> torch.Tensor:
    """Shift token-position values onto prediction positions: prediction row
    ``i`` scores the token actually sampled at position ``i + 1``.  The tail
    position has no next token and is zero-filled."""
    aligned = torch.zeros_like(values)
    aligned[..., :-1] = values[..., 1:]
    return aligned


def compute_fields(data: dict) -> dict:
    """Pure §5.2 hook body over the batched dict → AdvantageResult fields."""
    sampled_positions = data["loss_mask"].bool()
    mask = to_prediction_positions(sampled_positions)
    advantages = to_prediction_positions(data["marl_scaled_adv"].float())
    behavior_logp = to_prediction_positions(data["logprobs"].float())
    zero = torch.zeros_like(advantages)
    return {
        "advantages": advantages.masked_fill(~mask, 0.0),
        "returns": zero,
        "loss_mask": mask.float(),
        "logprobs": behavior_logp.masked_fill(~mask, 0.0),
        "rewards": data["rewards"],
        "total_rewards": zero,
        "kl_rewards": zero,
        "extras": {"input_token_loss_mask": sampled_positions},
    }


def precomputed_team_advantage(inputs):
    """AReaL Advantage-compute implementation (duck-typed ``inputs.data``;
    constructs the locked ``AdvantageResult`` lazily)."""
    try:
        from areal.trainer.ppo.advantage import AdvantageResult
    except Exception:                            # pragma: no cover - CPU tests
        from types import SimpleNamespace as _NS

        class AdvantageResult(_NS):
            pass

    return AdvantageResult(**compute_fields(inputs.data))
