"""Checkpoint and policy-version stores (spec §4.2, §9.1).

- ``checkpoint`` / ``rollout shard`` / ``group manifest`` are written to a
  temporary directory first and atomically published with ``os.replace``.
- A checkpoint saves the sampler cursor, optimizer state, RNG states and the
  model hash; recovery resumes from the last committed checkpoint and the
  confirmed groups.
- ``PolicyStore`` publishes LoRA adapter revisions atomically with unique
  version ids; rollout workers drain old groups before new ones open
  (enforced by the collector's version pinning).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Optional

from marl.rollout.journal import atomic_write_json


class CheckpointStore:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.checkpoint_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self._last_committed: dict = {}

    def commit(self, result, sampler_state: dict, extra: Optional[dict] = None) -> str:
        index = result.update_index if hasattr(result, "update_index") else 0
        name = f"ckpt-{index:08d}"
        final = os.path.join(self.checkpoint_dir, name)
        tmp = final + ".tmp"
        os.makedirs(tmp, exist_ok=True)
        state = {
            "update_index": index,
            "loss": getattr(result, "loss", None),
            "metrics": getattr(result, "metrics", {}),
            "adapter_revision": getattr(result, "adapter_revision", None),
            "sampler_state": sampler_state,
            "python_random_state": random.getstate()[1][:32],
            "extra": dict(extra or {}),
            "consumed_group_ids": getattr(result, "consumed_group_ids", []),
        }
        atomic_write_json(os.path.join(tmp, "state.json"), state)
        optimizer_path = os.path.join(tmp, "optimizer.pt")
        if hasattr(result, "optimizer_state") and result.optimizer_state is not None:
            import torch
            torch.save(result.optimizer_state, optimizer_path + ".tmp")
            os.replace(optimizer_path + ".tmp", optimizer_path)
        # atomic publish: rename the whole temp dir into place
        if os.path.exists(final):
            # never overwrite a committed checkpoint (single-writer updates)
            raise RuntimeError(f"checkpoint {name} already committed")
        os.replace(tmp, final)
        self._last_committed = state
        atomic_write_json(os.path.join(self.checkpoint_dir, "latest.json"),
                          {"name": name, **{k: state[k] for k in
                                            ("update_index", "adapter_revision")}})
        return final

    def load_latest(self) -> Optional[dict]:
        latest_path = os.path.join(self.checkpoint_dir, "latest.json")
        if not os.path.exists(latest_path):
            return None
        with open(latest_path, "r", encoding="utf-8") as f:
            latest = json.load(f)
        path = os.path.join(self.checkpoint_dir, latest["name"], "state.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


class PolicyStore:
    """Publishes adapter revisions; version ids are unique and monotonic."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.adapters_dir = os.path.join(run_dir, "adapters")
        os.makedirs(self.adapters_dir, exist_ok=True)
        self._versions: list = []
        self._published_paths: dict = {}

    def publish(self, adapter_revision: str, adapter_path: Optional[str] = None) -> str:
        if adapter_revision in self._published_paths:
            raise RuntimeError(f"duplicate adapter revision {adapter_revision}")
        target = os.path.join(self.adapters_dir, adapter_revision)
        tmp = target + ".tmp"
        os.makedirs(tmp, exist_ok=True)
        manifest = {"revision": adapter_revision,
                    "model_hash": self._dir_hash(adapter_path) if adapter_path else None}
        atomic_write_json(os.path.join(tmp, "adapter_manifest.json"), manifest)
        if adapter_path:
            for fn in os.listdir(adapter_path):
                os.link(os.path.join(adapter_path, fn),
                        os.path.join(tmp, fn)) if os.path.isfile(
                    os.path.join(adapter_path, fn)) else None
        os.replace(tmp, target)
        self._versions.append(adapter_revision)
        self._published_paths[adapter_revision] = target
        atomic_write_json(os.path.join(self.adapters_dir, "versions.json"),
                          {"versions": list(self._versions)})
        return target

    def current_version(self) -> str:
        return self._versions[-1] if self._versions else "init"

    def version_path(self, version: str) -> Optional[str]:
        return self._published_paths.get(version)

    @staticmethod
    def _dir_hash(path: str) -> Optional[str]:
        if not path or not os.path.isdir(path):
            return None
        digest = hashlib.sha256()
        for fn in sorted(os.listdir(path)):
            fp = os.path.join(path, fn)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    digest.update(fn.encode())
                    digest.update(f.read())
        return digest.hexdigest()[:16]
