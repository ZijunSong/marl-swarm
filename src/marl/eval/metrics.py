"""Metrics and reporting (spec §10.1).

- Official scores / success rates, p50/p95, paired-difference bootstrap CIs
  over the same tasks and evaluation seeds, per-training-seed stratification.
- Dashboard blocks: 任务表现 (official scores & success), 稳定性 (reward
  variance, valid-group rate, token budget usage, ratio/clip distributions,
  tool errors and versions), 协作证据 (message delivered/read/used, graph
  coverage, per-role and per-action-type credit share, anchor sources and
  post-intervention effect trends).
"""

from __future__ import annotations

import math
import random
from typing import Optional


def percentile(values: list, q: float) -> Optional[float]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, int(math.floor(q / 100.0 * (len(vals) - 1) + 0.5))))
    return vals[k]


def success_rate(results: list) -> Optional[float]:
    vals = [bool(r.get("success")) for r in results]
    return sum(vals) / len(vals) if vals else None


def mean_official(results: list) -> Optional[float]:
    vals = [r.get("official_score") for r in results if r.get("official_score") is not None]
    return sum(vals) / len(vals) if vals else None


def paired_bootstrap_ci(scores_a: dict, scores_b: dict, seed: int = 0,
                        n_boot: int = 2000, alpha: float = 0.05) -> dict:
    """Paired difference CI over the same task ids (spec §10.1)."""
    shared = sorted(set(scores_a) & set(scores_b))
    if not shared:
        return {"n_pairs": 0, "mean_diff": None, "ci": None}
    diffs = [scores_a[t] - scores_b[t] for t in shared]
    rng = random.Random(seed)
    boots = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {"n_pairs": n,
            "mean_diff": sum(diffs) / n,
            "ci": [round(lo, 6), round(hi, 6)],
            "level": 1 - alpha}


def dashboard_blocks(run_stats: dict, group_stats: list, credit_stats: dict) -> dict:
    """Assemble the three dashboard blocks from training-side aggregates."""
    ratios = run_stats.get("ratio_samples", [])
    clipped = run_stats.get("clip_fraction_samples", [])
    return {
        "task_performance": {
            "mean_official_score": mean_official(run_stats.get("results", [])),
            "success_rate": success_rate(run_stats.get("results", [])),
            "per_split": run_stats.get("per_split", {}),
        },
        "stability": {
            "reward_variance": run_stats.get("reward_variance"),
            "valid_group_rate": run_stats.get("valid_group_rate"),
            "token_budget_usage": run_stats.get("token_budget_usage"),
            "ratio_p50": percentile(ratios, 50),
            "ratio_p95": percentile(ratios, 95),
            "clip_fraction_mean": (sum(clipped) / len(clipped)) if clipped else None,
            "tool_errors": run_stats.get("tool_errors", {}),
            "policy_versions": run_stats.get("policy_versions", []),
        },
        "collaboration_evidence": {
            "messages_delivered": credit_stats.get("messages_delivered", 0),
            "messages_read": credit_stats.get("messages_read", 0),
            "messages_used": credit_stats.get("messages_used", 0),
            "graph_coverage": credit_stats.get("graph_coverage"),
            "credit_share_by_role": credit_stats.get("credit_share_by_role", {}),
            "credit_share_by_action": credit_stats.get("credit_share_by_action", {}),
            "anchor_sources": credit_stats.get("anchor_sources", {}),
            "intervention_effect_trend": credit_stats.get("intervention_trend", []),
        },
    }


def credit_share(credit_map: dict, decisions_by_key: dict) -> dict:
    """Per-role and per-action-type credit shares from a credit map."""
    by_role: dict = {}
    by_action: dict = {}
    for key, value in credit_map.items():
        dec = decisions_by_key.get(key, {})
        role = dec.get("role", "unknown")
        action = dec.get("kind", "unknown")
        by_role[role] = by_role.get(role, 0.0) + float(value)
        by_action[action] = by_action.get(action, 0.0) + float(value)
    total = sum(abs(v) for v in by_role.values()) or 1.0
    return {
        "credit_share_by_role": {k: round(v / total, 4) for k, v in by_role.items()},
        "credit_share_by_action": {k: round(v / total, 4)
                                   for k, v in by_action.items()},
    }
