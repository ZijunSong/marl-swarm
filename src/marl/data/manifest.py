"""Data manifests, locks, dedup and schedules (spec §7).

Every row of ``tasks.jsonl`` carries at least
``task_id, split, domain, origin_id, source_revision, public_ref, grader_ref,
difficulty, fixture_digest``.  Training only ever receives ``public_ref`` plus
an environment handle; ``grader_ref`` / ``private_eval_ref`` resolve inside
the judge service.  ``source.lock.json`` freezes revisions; evaluation IDs are
frozen first and screened out of the training pool (normalized text hash +
near-duplicate match).
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import difflib
from dataclasses import asdict, dataclass, field
from typing import Optional

from marl.rollout.journal import atomic_write_json

MANIFEST_FIELDS = ["task_id", "split", "domain", "origin_id", "source_revision",
                   "public_ref", "grader_ref", "difficulty", "fixture_digest"]


@dataclass
class ManifestRow:
    task_id: str
    split: str
    domain: str
    origin_id: str
    source_revision: str
    public_ref: str
    grader_ref: str
    difficulty: str = "unknown"
    fixture_digest: str = ""
    extra: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        out = {k: getattr(self, k) for k in MANIFEST_FIELDS}
        out["extra"] = self.extra
        return out

    @classmethod
    def from_row(cls, row: dict) -> "ManifestRow":
        return cls(**{k: row[k] for k in MANIFEST_FIELDS},
                   extra=row.get("extra", {}))


def read_manifest(path: str) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(ManifestRow.from_row(json.loads(line)))
    return rows


def write_manifest(path: str, rows: list) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.to_row(), ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def write_source_lock(path: str, lock: dict) -> str:
    lock = {"lock_revision": hashlib.sha256(json.dumps(
        lock, sort_keys=True).encode()).hexdigest()[:16], **lock}
    atomic_write_json(path, lock)
    return path


# ---------------------------------------------------------------------------
# dedup / overlap screening (spec §7 step 2)
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """De-HTML, lowercase, collapse whitespace — canonical statement hash."""
    text = html.unescape(str(text))
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip().lower()
    return text


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def near_duplicate(a: str, b: str, threshold: float = 0.92) -> bool:
    na, nb = normalize_text(a), normalize_text(b)
    if abs(len(na) - len(nb)) > max(len(na), len(nb)) * 0.3:
        return False
    return difflib.SequenceMatcher(None, na[:4000], nb[:4000]).ratio() >= threshold


def screen_overlap(train_rows: list, eval_rows: list,
                   train_statements: dict, eval_statements: dict,
                   near_dup_threshold: float = 0.92) -> dict:
    """Remove suspected overlaps from the training pool.  Returns the filtered
    pool and a screening report (exact + near matches)."""
    eval_hashes = {text_fingerprint(s) for s in eval_statements.values()}
    eval_keys = {r.task_id: eval_statements.get(r.task_id, "") for r in eval_rows}
    kept, removed = [], []
    for row in train_rows:
        statement = train_statements.get(row.task_id, "")
        fp = text_fingerprint(statement) if statement else ""
        dup = False
        if fp and fp in eval_hashes:
            dup = True
            reason = "exact_normalized_hash"
        else:
            for eval_stmt in list(eval_statements.values())[:2000]:
                if statement and near_duplicate(statement, eval_stmt,
                                                near_dup_threshold):
                    dup = True
                    reason = "near_duplicate"
                    break
        if dup:
            removed.append({"task_id": row.task_id, "reason": reason})
        else:
            kept.append(row)
    return {"kept": kept, "removed": removed,
            "n_removed": len(removed), "n_kept": len(kept)}


def export_task_schedule(rows: list, seed: int, path: str) -> str:
    """Fixed-seed difficulty-mixed schedule (spec §7 step 4): identical across
    experiment arms so success rates cannot trigger different sampling."""
    rng = random.Random(f"task-schedule:{seed}")
    order = list(range(len(rows)))
    rng.shuffle(order)
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for idx in order:
            row = rows[idx]
            f.write(json.dumps({"position": idx, "task_id": row.task_id,
                                "split": row.split,
                                "difficulty": row.difficulty},
                               ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path
