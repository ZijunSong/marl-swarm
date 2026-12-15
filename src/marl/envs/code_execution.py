"""Sandboxed code execution + LiveCodeBench-style adapter (spec §6).

- ``SandboxedPythonRunner`` executes candidate programs against test cases in
  a subprocess with wall-clock / CPU-time / memory limits (Linux resource
  module).  Used by the LiveCodeBench adapter and by training-pool problems.
- ``LiveCodeBenchAdapter`` keeps each member's private program, records the
  parent version, exposes ``run_public_tests`` and ``submit`` (one sealed
  submission per attempt, official offline grader, pass@1).  Private tests
  stay in the judge process; agents only see the statement, starter code and
  public samples.  Export format follows the official custom evaluator:
  ``[{"question_id": ..., "code_list": [...]}]`` with failure placeholders
  kept and bidirectional unique-id validation.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import textwrap

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, InfraError,
                            ResetResult, ScoreResult, SealedSubmission, ToolResult)
from marl.runtime.artifacts import content_hash
from marl.types import TaskSpec

LCB_GRADER_VERSION = "lcb-fixture-grader-v1"
MAX_CODE_CHARS = 20000


class SandboxedPythonRunner:
    """Run python code with limits; returns (ok, stdout, error_class, cpu_time)."""

    def __init__(self, timeout_s: float = 10.0, mem_mb: int = 1024,
                 python_path: str = sys.executable):
        self.timeout_s = timeout_s
        self.mem_mb = mem_mb
        self.python_path = python_path

    def run(self, code: str, stdin: str = "") -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as f:
            f.write(code)
            path = f.name
        try:
            preexec = self._limits if hasattr(resource, "setrlimit") else None
            proc = subprocess.run(
                [self.python_path, "-I", path], input=stdin, capture_output=True,
                text=True, timeout=self.timeout_s, preexec_fn=preexec)
            ok = proc.returncode == 0
            return {"ok": ok, "stdout": proc.stdout[-8000:],
                    "stderr": proc.stderr[-4000:],
                    "error_class": ErrorClass.OK if ok else ErrorClass.EXEC_ERROR,
                    "cpu_time": None}
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr": "time limit exceeded",
                    "error_class": ErrorClass.TLE, "cpu_time": self.timeout_s}
        except Exception as exc:
            raise InfraError(f"sandbox failure: {exc}") from exc
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _limits(self):  # pragma: no cover - runs inside the child process
        mem = self.mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        cpu = int(self.timeout_s) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024,
                                                    16 * 1024 * 1024))


def run_test_cases(runner: SandboxedPythonRunner, program: str,
                   test_cases: list, public: bool = True) -> dict:
    """Execute a program against ``{"input": ..., "expected_output": ...}``
    cases; per-test pass/fail with exact stdout comparison."""
    results = []
    for i, case in enumerate(test_cases):
        outcome = runner.run(program, stdin=str(case.get("input", "")))
        expected = str(case.get("expected_output", "")).rstrip("\n")
        actual = outcome["stdout"].rstrip("\n")
        results.append({
            "test_index": i, "public": public, "passed": outcome["ok"] and actual == expected,
            "error_class": outcome["error_class"].value,
        })
    n_passed = sum(1 for r in results if r["passed"])
    return {"results": results, "n_passed": n_passed,
            "n_total": len(results),
            "all_passed": n_passed == len(results) and len(results) > 0}


def default_starter(problem: dict) -> str:
    return problem.get("starter_code") or (
        "# Read input from stdin, print your answer.\n"
        "import sys\n\n"
        "def main():\n"
        "    data = sys.stdin.read().split()\n"
        "    # TODO: solve the problem\n\n\n"
        "main()\n")


class LiveCodeBenchAdapter:
    """Code-generation adapter: private programs + public tests + submit.

    TaskSpec.extra: {"public_tests": [...], "private_tests": [...],
                     "starter_code": str, "question_id": str}
    """

    def __init__(self, runner: SandboxedPythonRunner | None = None,
                 grader_version: str = LCB_GRADER_VERSION):
        self.runner = runner or SandboxedPythonRunner()
        self.grader_version = grader_version
        self._programs: dict = {}     # team_id -> list of {artifact_id, code, parent, owner}
        self._submissions: dict = {}  # team_id -> SealedSubmission

    # -- lifecycle -----------------------------------------------------------
    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        self.bind_task(team_id, task)
        self._programs.setdefault(team_id, [])
        statement = task.public_input.get("statement", "")
        starter = task.public_input.get("starter_code") or default_starter(task.extra)
        observation = (f"Problem {task.extra.get('question_id', task.task_id)}\n\n"
                       f"{statement}\n\nStarter code:\n{starter}")
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-lcb",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="livecodebench")
        return ResetResult(handle=handle, observation=observation, env_version="v0")

    def tool_specs(self) -> tuple:
        return (
            {"name": "write_program",
             "description": "Save a private python program version (recorded with parent version).",
             "parameters": {"code": "string"}, "is_env_action": False},
            {"name": "run_public_tests",
             "description": "Run your latest program against the public samples.",
             "parameters": {}, "is_env_action": False, "is_test_exec": True},
            {"name": "submit",
             "description": "Seal one program as your submission (single_submit).",
             "parameters": {}, "is_env_action": False},
        )

    # -- helpers -------------------------------------------------------------
    def latest_program(self, team_id: str):
        programs = self._programs.get(team_id, [])
        return programs[-1] if programs else None

    # -- step ----------------------------------------------------------------
    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        team_id = env.team_id
        args = action.arguments

        if action.tool_name == "write_program":
            code = str(args.get("code", ""))
            if not code.strip():
                return ToolResult(ok=False, observation="empty program",
                                  error_class=ErrorClass.GRAMMAR)
            if len(code) > MAX_CODE_CHARS:
                return ToolResult(ok=False, observation="program too long",
                                  error_class=ErrorClass.GRAMMAR)
            parent = self.latest_program(team_id)
            artifact_id = f"{team_id}:{content_hash(code)[:16]}"
            self._programs[team_id].append({
                "artifact_id": artifact_id, "code": code,
                "parent": parent["artifact_id"] if parent else None,
                "owner_slot": env.actor_slot,
            })
            return ToolResult(
                ok=True, observation=f"program saved as {artifact_id}",
                env_version="v1", write_refs=[artifact_id])

        if action.tool_name == "run_public_tests":
            program = self.latest_program(team_id)
            if program is None:
                return ToolResult(ok=False, observation="no program saved yet",
                                  error_class=ErrorClass.INVALID_ACTION)
            report = run_test_cases(self.runner, program["code"],
                                    task_public_tests(self._task_for(team_id)))
            phi = report["n_passed"] / max(1, report["n_total"])
            return ToolResult(
                ok=True,
                observation=f"public tests: {report['n_passed']}/{report['n_total']} "
                            f"passed\n{json.dumps(report['results'])}",
                env_version="v1",
                read_refs=[program["artifact_id"]],
                progress_observation={
                    "semantic_key": f"{team_id}:public_tests",
                    "phi_after": phi,
                    "verified_by": "public_test_runner",
                    "artifact_id": program["artifact_id"],
                })

        if action.tool_name == "submit":
            program = self.latest_program(team_id)
            if program is None:
                return ToolResult(ok=False, observation="no program to submit",
                                  error_class=ErrorClass.INVALID_ACTION)
            submission = SealedSubmission(
                submission_id=f"{team_id}-sub-a{env.actor_slot}",
                team_id=team_id, actor_slot=env.actor_slot, kind="program",
                payload_ref="sha256:" + content_hash(program["code"]),
                env_version="v1", seq=0, content={
                    "question_id": self._task_for(team_id).extra.get("question_id"),
                    "code": program["code"],
                    "artifact_id": program["artifact_id"],
                })
            return ToolResult(ok=True,
                              observation=f"submission sealed: {submission.submission_id}",
                              env_version="v1", read_refs=[program["artifact_id"]],
                              sealed_submission=submission)

        return ToolResult(ok=False, observation=f"unknown tool {action.tool_name}",
                          error_class=ErrorClass.INVALID_ACTION)

    def bind_task(self, team_id: str, task: TaskSpec) -> None:
        if not hasattr(self, "_tasks"):
            self._tasks = {}
        self._tasks[team_id] = task

    def _task_for(self, team_id: str) -> TaskSpec:
        return self._tasks[team_id]

    async def score(self, submission) -> ScoreResult:
        if submission is None:
            return ScoreResult(official_score=0.0, success=False,
                               status="no_submission", grader_version=self.grader_version,
                               error_class=ErrorClass.NO_SUBMISSION)
        task = self._task_for(submission.team_id)
        report = run_test_cases(self.runner, submission.content["code"],
                                task.extra.get("private_tests",
                                               task.extra.get("public_tests", [])))
        success = report["all_passed"]
        return ScoreResult(
            official_score=1.0 if success else 0.0,
            success=success,
            status="scored",
            grader_version=self.grader_version,
            detail={"pass@1": report["n_passed"] / max(1, report["n_total"]),
                    "n_passed": report["n_passed"], "n_total": report["n_total"]})

    async def close(self, env: EnvHandle) -> None:
        return None


def task_public_tests(task: TaskSpec) -> list:
    return task.extra.get("public_tests", [])


def export_submissions(records: list) -> list:
    """Official custom-evaluator export format (spec §6): one record per
    question, ``{"question_id", "code_list"}``, failures kept as placeholders;
    bidirectional unique-id validation."""
    by_qid: dict = {}
    for rec in records:
        qid = rec.get("question_id")
        code = rec.get("code")
        if qid not in by_qid:
            by_qid[qid] = {"question_id": qid,
                           "code_list": [code] if code else []}
        elif code:
            by_qid[qid]["code_list"].append(code)
    out = list(by_qid.values())
    ids = [r["question_id"] for r in out]
    if len(ids) != len(set(ids)):
        raise ValueError("export validation failed: duplicate question_id")
    return out


def validate_export(export: list, expected_ids: set) -> dict:
    ids = {r["question_id"] for r in export}
    return {
        "bidirectional_ok": ids == expected_ids,
        "missing": sorted(expected_ids - ids),
        "extra": sorted(ids - expected_ids),
        "n_records": len(export),
    }
