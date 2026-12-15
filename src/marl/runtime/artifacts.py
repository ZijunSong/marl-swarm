"""Immutable artifact versions, visibility and read provenance (spec §8.1).

- Artifact ids are content hashes scoped by ``team_id`` (immutable version ids
  when a parent version is given).
- Receivers may only call ``read_artifact`` after obtaining the access
  credential through ``read_messages`` deliveries (or producing it themselves).
- ``write_program`` / ``export_patch`` / environment observations can create
  versions automatically.
- Every observed read / test / apply / submit writes provenance rows consumed
  by the collaboration graph (spec §8.2 edge evidence).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ArtifactVersion:
    artifact_id: str                  # team-scoped content hash
    parent_id: Optional[str]
    team_id: str
    kind: str                         # program | patch | test_result | state | ...
    content: Any
    content_ref: str                  # sha256 of the serialized content
    created_by: str                   # actor name or "env"
    created_seq: int
    visible_to: set = field(default_factory=set)   # actor names holding credentials


@dataclass
class ProvenanceRow:
    """One observable consumption of an artifact (read / test / apply / submit)."""

    kind: str                         # read | test | apply | submit
    actor: str
    artifact_id: str
    seq: int
    detail: dict = field(default_factory=dict)


class ArtifactStore:
    def __init__(self, team_id: str):
        self.team_id = team_id
        self._versions: dict = {}
        self.provenance: list = []

    # -- creation -----------------------------------------------------------
    def put(self, content, kind: str, created_by: str, created_seq: int,
            parent_id: Optional[str] = None,
            visible_to=None) -> ArtifactVersion:
        content_ref = content_hash(content)
        version_key = (kind, parent_id, content_ref)
        existing = self._by_key.get(version_key) if hasattr(self, "_by_key") else None
        if existing is not None:
            return existing
        artifact_id = f"{self.team_id}:{content_ref[:16]}"
        version = ArtifactVersion(
            artifact_id=artifact_id,
            parent_id=parent_id,
            team_id=self.team_id,
            kind=kind,
            content=content,
            content_ref=content_ref,
            created_by=created_by,
            created_seq=created_seq,
            visible_to=set(visible_to or []) | {created_by},
        )
        self._versions[artifact_id] = version
        self._by_key = getattr(self, "_by_key", {})
        self._by_key[version_key] = version
        return version

    # -- access -------------------------------------------------------------
    def get(self, artifact_id: str) -> Optional[ArtifactVersion]:
        return self._versions.get(artifact_id)

    def exists(self, artifact_id: str) -> bool:
        return artifact_id in self._versions

    def grant(self, artifact_id: str, actor: str) -> bool:
        """Access credential delivered via a message read (or self-production)."""
        version = self._versions.get(artifact_id)
        if version is None:
            return False
        version.visible_to.add(actor)
        return True

    def can_read(self, artifact_id: str, actor: str) -> bool:
        version = self._versions.get(artifact_id)
        return version is not None and actor in version.visible_to

    def read(self, artifact_id: str, actor: str, seq: int) -> Optional[ProvenanceRow]:
        version = self._versions.get(artifact_id)
        if version is None or actor not in version.visible_to:
            return None
        row = ProvenanceRow(kind="read", actor=actor, artifact_id=artifact_id, seq=seq)
        self.provenance.append(row)
        return row

    def record(self, kind: str, actor: str, artifact_id: str, seq: int,
               detail: Optional[dict] = None) -> ProvenanceRow:
        row = ProvenanceRow(kind=kind, actor=actor, artifact_id=artifact_id,
                            seq=seq, detail=dict(detail or {}))
        self.provenance.append(row)
        return row

    def all_versions(self) -> list:
        return list(self._versions.values())

    def last_version_of_kind(self, kind: str, before_seq: int = 10**12,
                             compatible_with=None) -> Optional[ArtifactVersion]:
        """Latest version of a kind strictly before ``before_seq``; optionally
        restricted to versions whose parent chain matches ``compatible_with``."""
        best = None
        for v in self._versions.values():
            if v.kind != kind or v.created_seq >= before_seq:
                continue
            if compatible_with is not None and v.parent_id != compatible_with:
                continue
            if best is None or v.created_seq > best.created_seq:
                best = v
        return best


def content_hash(content) -> str:
    payload = json.dumps(_jsonsafe(content), ensure_ascii=False, sort_keys=True,
                         default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _jsonsafe(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonsafe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonsafe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
