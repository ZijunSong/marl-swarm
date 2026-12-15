"""Atomic journaling of events, token spans and results (spec §4.2).

Everything is written to a temporary file first and atomically published via
``os.replace``.  Recovery uses the last committed checkpoint plus confirmed
groups; a group is consumed by exactly one update (enforced by the
``GroupLedger`` bookkeeping here).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

from marl.types import EpisodeRecord, to_dict


def atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def atomic_append_jsonl(path: str, row: dict) -> None:
    """Append via rewrite is O(n); for rollout shards we instead write whole
    shard files atomically.  This helper is used for small append-only logs."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_ref(obj) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EpisodeJournal:
    """Writes one episode's events/chunks/decisions/score into a run directory."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)

    def write_episode(self, record: EpisodeRecord) -> str:
        team_id = record.spec.team_id
        ep_dir = os.path.join(self.run_dir, "episodes", team_id)
        os.makedirs(ep_dir, exist_ok=True)
        payload = to_dict(record)
        payload["journal_ref"] = sha256_ref({
            "events": payload["event_manifest"],
            "chunks": payload["chunk_manifest"],
            "decisions": payload["decisions"],
        })
        atomic_write_json(os.path.join(ep_dir, "episode.json"), payload)
        atomic_append_jsonl(os.path.join(self.run_dir, "index.jsonl"), {
            "team_id": team_id,
            "group_id": record.spec.group_id,
            "task_id": record.spec.task.task_id if record.spec.task else None,
            "attempt_index": record.spec.attempt_index,
            "policy_version": record.spec.policy_version,
            "status": record.status.value,
            "error_class": record.error_class.value,
            "official_score": record.score.official_score if record.score else None,
            "success": record.score.success if record.score else None,
            "team_generated_tokens": record.team_generated_tokens,
            "journal_ref": payload["journal_ref"],
        })
        return ep_dir

    def write_group_manifest(self, group_id: str, manifest: dict) -> str:
        path = os.path.join(self.run_dir, "groups", f"{group_id}.json")
        atomic_write_json(path, manifest)
        return path

    def write_run_config(self, cfg: dict) -> str:
        path = os.path.join(self.run_dir, "resolved_config.json")
        atomic_write_json(path, cfg)
        return path


@dataclass
class GroupLedger:
    """Tracks which group manifests are confirmed; a group is consumed by
    exactly one training update."""

    run_dir: str
    consumed: dict = field(default_factory=dict)   # group_id -> update_index

    def confirm_group(self, group_id: str, update_index: int) -> bool:
        if group_id in self.consumed:
            return False
        self.consumed[group_id] = update_index
        atomic_write_json(os.path.join(self.run_dir, "group_ledger.json"),
                          {"consumed": self.consumed})
        return True

    def is_consumed(self, group_id: str) -> bool:
        return group_id in self.consumed
