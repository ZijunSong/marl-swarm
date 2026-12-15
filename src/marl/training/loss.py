"""Per-token PG losses (spec §5.2).

    L_PG = -1/|B| Σ_g 1/|T_g| Σ_t min(ρ_t A_t, clip(ρ_t, 1±ε) A_t)

- Advantages enter as constants.  ``grpo_clip`` masks nothing;
  ``s3_icepop`` additionally masks tokens with ρ ∉ [0.2, 5].
- Teacher-forced scoring row: the k-th sampled token (0-based) of a segment
  with prefix length ``len(x)`` is scored at logits row ``len(x) + k - 1``.
- Long sequences compute log-softmax in fixed-size chunks over masked target
  rows only (activation-memory control); packing is only allowed when the
  mask and positions are exactly equivalent (never by default).
"""

from __future__ import annotations

import math

ICEPOP_RATIO_MIN = 0.2
ICEPOP_RATIO_MAX = 5.0


# ---------------------------------------------------------------------------
# Row-index math (shared by trainer and doctor)
# ---------------------------------------------------------------------------


def scoring_rows(prefix_len: int, n_sampled: int) -> list:
    """Logits rows used to score the sampled tokens: row len(x)+k-1 for the
    k-th generated token (0-based)."""
    return [prefix_len + k - 1 for k in range(n_sampled)]


def token_logprobs_from_logits(logits_rows, sampled_token_ids, temperature: float = 1.0):
    """Exact per-token log-probabilities of ``sampled_token_ids`` given
    ``logits_rows`` where ``logits_rows[k]`` is the scoring row of token k.
    Pure-python reference implementation (tests / doctor)."""
    logps = []
    for row, token in zip(logits_rows, sampled_token_ids):
        max_logit = max(row)
        exp = [math.exp(v - max_logit) for v in row]
        denom = sum(exp)
        logps.append(math.log(max(exp[token], 1e-30) / denom))
    return logps


def chunked_log_softmax_rows(logits_row_fn, prefix_len: int, sampled_token_ids: list,
                             chunk_size: int = 1024, temperature: float = 1.0):
    """Long sequences: fetch and normalize only the masked target rows, in
    chunks of ``chunk_size`` rows.  ``logits_row_fn(i)`` returns row i.
    Returns per-token logprobs of the sampled tokens."""
    rows_idx = scoring_rows(prefix_len, len(sampled_token_ids))
    logps = []
    for start in range(0, len(rows_idx), chunk_size):
        batch_idx = rows_idx[start:start + chunk_size]
        batch_tokens = sampled_token_ids[start:start + chunk_size]
        rows = [logits_row_fn(i) for i in batch_idx]
        logps.extend(token_logprobs_from_logits(rows, batch_tokens))
    return logps


# ---------------------------------------------------------------------------
# Loss kernels (advantages and behavior logprobs are constants)
# ---------------------------------------------------------------------------


def pg_token_terms(ratio: float, advantage: float, clip_epsilon: float = 0.2,
                   objective: str = "grpo_clip") -> tuple:
    """Returns ``(loss_term, clipped, masked)`` for one token."""
    clipped_ratio = min(max(ratio, 1.0 - clip_epsilon), 1.0 + clip_epsilon)
    surrogate = ratio * advantage
    clipped_surrogate = clipped_ratio * advantage
    loss_term = -min(surrogate, clipped_surrogate)
    # "clipped" bookkeeping: did the ratio actually get clamped to [1±eps]?
    # (sign-based checks flip wrongly for negative advantages)
    clipped = abs(clipped_ratio - ratio) > 1e-12
    masked = False
    if objective == "s3_icepop":
        masked = not (ICEPOP_RATIO_MIN <= ratio <= ICEPOP_RATIO_MAX)
        if masked:
            loss_term = 0.0
    return loss_term, clipped, masked


def span_loss_terms(span, new_logprobs: list, clip_epsilon: float = 0.2,
                    objective: str = "grpo_clip") -> dict:
    """Weighted loss over one span's tokens.  ``new_logprobs`` come from the
    teacher-forced forward; ``span.behavior_logprobs`` are the frozen μ."""
    total = 0.0
    clipped_count = 0
    masked_count = 0
    ratios = []
    for new_lp, mu_lp, token in zip(new_logprobs, span.behavior_logprobs,
                                    span.sampled_token_ids):
        ratio = math.exp(new_lp - mu_lp)
        ratios.append(ratio)
        term, clipped, masked = pg_token_terms(ratio, span.advantage,
                                               clip_epsilon, objective)
        total += term * span.token_weight
        clipped_count += int(clipped)
        masked_count += int(masked)
    n = len(span.sampled_token_ids)
    return {"loss": total, "n_tokens": n, "clipped": clipped_count,
            "masked": masked_count,
            "ratio_min": min(ratios) if ratios else 1.0,
            "ratio_max": max(ratios) if ratios else 1.0,
            "sign_flips": sum(1 for r, a in zip(ratios, [span.advantage])
                              if (r > 1.0) != (a > 0.0)) if ratios else 0}


def batch_loss(batch, new_logprobs_by_span: dict, clip_epsilon: float = 0.2,
               objective: str = "grpo_clip", kl_coef: float = 0.0) -> dict:
    """Full weighted loss: Σ_spans Σ_tokens term * token_weight.  The
    1/(|B|·|T_g|) weight is precomputed per span (spec §5.2)."""
    total = 0.0
    stats = {"n_tokens": 0, "clipped": 0, "masked": 0,
             "ratio_min": float("inf"), "ratio_max": float("-inf")}
    for i, span in enumerate(batch.spans):
        new_logprobs = new_logprobs_by_span[i]
        terms = span_loss_terms(span, new_logprobs, clip_epsilon, objective)
        total += terms["loss"]
        stats["n_tokens"] += terms["n_tokens"]
        stats["clipped"] += terms["clipped"]
        stats["masked"] += terms["masked"]
        stats["ratio_min"] = min(stats["ratio_min"], terms["ratio_min"])
        stats["ratio_max"] = max(stats["ratio_max"], terms["ratio_max"])
    if kl_coef > 0.0:
        # optional KL regularizer (k3 estimator), default 0 (spec §5.2)
        for i, span in enumerate(batch.spans):
            for new_lp, mu_lp in zip(new_logprobs_by_span[i], span.behavior_logprobs):
                total += kl_coef * (mu_lp - new_lp) - kl_coef * math.exp(new_lp - mu_lp) + kl_coef
    stats["ratio_min"] = stats["ratio_min"] if math.isfinite(stats["ratio_min"]) else 1.0
    stats["ratio_max"] = stats["ratio_max"] if math.isfinite(stats["ratio_max"]) else 1.0
    return {"loss": total, **stats}
