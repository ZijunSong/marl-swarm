"""Evaluation runner (spec §4.2, §10.1).

- One team attempt per task as the primary metric.
- Infrastructure failures are retried under the same configuration; reports
  show ``assigned / scored / unresolved`` and keep the missing-case semantics.
- Each run archives per-team records and per-task scores; p50/p95 model-side
  and end-to-end latencies are kept for the dashboard.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

from marl.rollout.journal import atomic_write_json
from marl.types import EpisodeStatus, ManifestRow


def load_manifest_rows(path: str) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class Evaluator:
    def __init__(self, runner_factory, max_infra_retries: int = 2,
                 concurrency: int = 4, log_fn=print):
        self.runner_factory = runner_factory   # (task) -> TeamRunner
        self.max_infra_retries = max_infra_retries
        self._sem = asyncio.Semaphore(concurrency)
        self.log = log_fn

    async def run(self, manifest_path: str, policy_version: str, run_id: str,
                  team_size: int, budget, terminal_mode, chunk_tokens: int,
                  communication: bool, roles=None, out_dir: str = "eval_out",
                  limit: int = None, base_seed: int = 17) -> dict:
        rows = load_manifest_rows(manifest_path)
        if limit:
            rows = rows[:limit]
        t0 = time.time()
        results = await asyncio.gather(*[
            self._eval_task(row, i, policy_version, run_id, team_size, budget,
                            terminal_mode, chunk_tokens, communication, roles,
                            base_seed)
            for i, row in enumerate(rows)])
        wall = time.time() - t0
        n_assigned = len(rows)
        n_scored = sum(1 for r in results if r["status"] == "scored")
        n_unresolved = n_assigned - n_scored
        report = {
            "run_id": run_id,
            "policy_version": policy_version,
            "manifest": manifest_path,
            "n_assigned": n_assigned,
            "n_scored": n_scored,
            "n_unresolved": n_unresolved,
            "mean_official_score": _mean([r["official_score"] for r in results
                                          if r["official_score"] is not None]),
            "success_rate": _mean([r["success"] for r in results]),
            "wall_time_s": round(wall, 2),
            "results": results,
        }
        os.makedirs(out_dir, exist_ok=True)
        atomic_write_json(os.path.join(out_dir, "eval_report.json"), report)
        return report

    async def _eval_task(self, row: dict, index: int, policy_version: str,
                         run_id: str, team_size: int, budget, terminal_mode,
                         chunk_tokens: int, communication: bool, roles,
                         base_seed: int) -> dict:
        async with self._sem:
            from marl.runtime.episode import assign_team_names
            from marl.types import TaskSpec, TeamSpec
            task = TaskSpec(
                task_id=row["task_id"], domain=row["domain"], split=row["split"],
                source_revision=row["source_revision"],
                evaluator_revision=row["grader_ref"],
                public_input=row["extra"].get("public_input",
                                              row["extra"]),
                private_eval_ref=row["public_ref"],
                extra=row["extra"])
            for attempt in range(self.max_infra_retries + 1):
                names = assign_team_names(base_seed + index, team_size, roles)
                spec = TeamSpec(
                    run_id=run_id, group_id=f"eval-{row['task_id']}",
                    attempt_index=attempt, team_id=f"eval-{row['task_id']}-a{attempt}",
                    policy_version=policy_version, seed=base_seed + index,
                    actor_specs=[{"actor_slot": i, "public_name": n["public_name"],
                                  "role": n["role"]} for i, n in enumerate(names)],
                    budget=budget, task=task, communication=communication,
                    terminal_mode=terminal_mode, chunk_tokens=chunk_tokens)
                runner = self.runner_factory(task)
                t0 = time.time()
                record = await runner.run(spec)
                wall = time.time() - t0
                if record.status == EpisodeStatus.INFRA_FAILED \
                        and attempt < self.max_infra_retries:
                    self.log(f"[eval] {row['task_id']} infra failure, retry "
                             f"{attempt + 1}")
                    continue
                return {
                    "task_id": row["task_id"],
                    "status": record.score.status if record.score else "unresolved",
                    "official_score": (record.score.official_score
                                       if record.score else None),
                    "success": (record.score.success if record.score
                                and record.status == EpisodeStatus.COMPLETED
                                else False),
                    "grader_version": record.score.grader_version if record.score else None,
                    "team_generated_tokens": record.team_generated_tokens,
                    "wall_time_s": round(wall, 3),
                    "retry": attempt,
                }


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 6) if vals else None
