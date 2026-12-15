"""Anchor computation (spec §8.3).

Two anchor families, both derived from already-logged evidence:

- **Terminal**: q_term = clip(A_g, -1, 1) placed on the outcome node; the
  parent chain is whatever the sealed submission actually consumed (program /
  patch / item state / interaction terminal).  Attempts without a submission
  and without a native terminal reuse the overall failure signal.
- **Verified progress**: d = phi(after) - phi(before) for two versions
  comparable under the *same* verification rule (identical test suite /
  identical environment condition).  Only adapter-confirmed observations
  count; model self-reports, arbitrary assertions, repeated queries and
  duplicate purchases never anchor.  Anchors are deduplicated by semantic
  key, and the team's total absolute strength is capped at 0.5:
  q_l = 0.5 * d_l / max(1, sum_j |d_j|).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from marl.types import EpisodeRecord, EventKind

PROGRESS_CAP = 0.5


@dataclass
class Anchor:
    node_id: str
    value: float
    kind: str                       # terminal | progress
    semantic_key: str = ""
    evidence: dict = field(default_factory=dict)


def clip_advantage(a: float) -> float:
    return max(-1.0, min(1.0, a))


def terminal_anchor(record: EpisodeRecord, team_advantage: float,
                    outcome_node_id: str) -> Anchor:
    q_term = clip_advantage(team_advantage)
    has_submission = record.submission is not None
    return Anchor(node_id=outcome_node_id, value=q_term, kind="terminal",
                  semantic_key=f"{record.spec.team_id}:terminal",
                  evidence={
                      "has_submission": has_submission,
                      "submission_kind": record.submission.kind if has_submission else None,
                      "note": "overall failure signal" if not has_submission else "",
                  })


def progress_anchors(record: EpisodeRecord, graph) -> list:
    """Verified-progress anchors from TOOL_RESULT progress observations.

    The 'before' phi for a semantic key is the previous *comparable*
    observation under the same verification rule; round-trip duplicates with
    identical signatures merge (no repeated credit).
    """
    by_key: dict = {}       # semantic_key -> {"phi": last, "seq": seq, "node": id}
    raw: list = []
    for ev in record.event_manifest:
        if ev["kind"] != EventKind.TOOL_RESULT.value:
            continue
        payload = ev.get("extra", {}).get("payload", {})
        progress = payload.get("progress_observation")
        if not progress:
            continue
        key = progress.get("semantic_key")
        phi = progress.get("phi_after")
        verifier = progress.get("verified_by")
        if not key or phi is None or not verifier:
            continue
        obs_node = f"observation:{ev['seq']}"
        if obs_node not in graph.nodes:
            continue
        prev = by_key.get(key)
        if prev is not None and prev["verifier"] != verifier:
            # different verification rule -> not comparable, skip
            continue
        if prev is not None and abs(prev["phi"] - phi) < 1e-12:
            # identical signature: round-trip / duplicate -> no new anchor
            continue
        d = phi if prev is None else phi - prev["phi"]
        raw.append({
            "semantic_key": key, "d": d, "node_id": obs_node,
            "seq": ev["seq"], "phi_after": phi,
            "phi_before": prev["phi"] if prev else 0.0,
            "verifier": verifier,
        })
        by_key[key] = {"phi": phi, "verifier": verifier, "seq": ev["seq"]}

    total_abs = sum(abs(item["d"]) for item in raw)
    anchors = []
    for item in raw:
        q = PROGRESS_CAP * item["d"] / max(1.0, total_abs)
        anchors.append(Anchor(node_id=item["node_id"], value=q, kind="progress",
                              semantic_key=item["semantic_key"],
                              evidence={k: item[k] for k in
                                        ("phi_before", "phi_after", "verifier")}))
    return anchors


def compute_anchors(record: EpisodeRecord, graph, team_advantage: float) -> list:
    outcome_id = f"outcome:{record.spec.team_id}"
    anchors = [terminal_anchor(record, team_advantage, outcome_id)]
    anchors.extend(progress_anchors(record, graph))
    return anchors


def anchor_report(anchors: list) -> dict:
    progress = [a for a in anchors if a.kind == "progress"]
    terminal = [a for a in anchors if a.kind == "terminal"]
    return {
        "n_terminal": len(terminal),
        "n_progress": len(progress),
        "terminal_value": terminal[0].value if terminal else None,
        "progress_total_abs": sum(abs(a.value) for a in progress),
        "by_semantic_key": {a.semantic_key: a.value for a in progress},
    }


def signed_flow_prediction(anchor_values: list) -> float:
    """Signed raw reflux mass on an intervention edge — the calibration
    predictor direction (spec §8.5 step 5)."""
    return math.copysign(1.0, sum(anchor_values)) if anchor_values else 0.0
