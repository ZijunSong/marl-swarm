"""SWE-bench adapter (spec §6, §7).

Fixture mode: a single-module python repository with a seeded bug.  Tools:
``view_file`` / ``edit_file`` / ``run_tests`` (public subset only, call-count
and CPU-time limited) and ``submit`` sealing a patch relative to the locked
``base_commit``.  Grading runs the hidden FAIL_TO_PASS plus PASS_TO_PASS
sets; resolved = all pass.  Hidden tests, the gold patch and the final-eval
logs stay in the judge process (never in agent-visible state).

``attach_official_harness`` documents the official harness entry point for
formal evaluation (run_id-separated prediction caches, JSONL export fields
``instance_id, model_patch, model_name_or_path``).
"""

from __future__ import annotations

import difflib
import hashlib
import json

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, ResetResult,
                            ScoreResult, SealedSubmission, ToolResult)
from marl.envs.code_execution import SandboxedPythonRunner, run_test_cases
from marl.types import TaskSpec

SWE_GRADER_VERSION = "swe-fixture-grader-v1"


def make_repo_task(task_id: str, seed: int, split: str = "train") -> TaskSpec:
    """Deterministic seeded bug: off-by-one in a range boundary or a wrong
    comparison, plus public tests that fail on the base checkout."""
    import random
    rng = random.Random(f"swe:{task_id}:{seed}")
    func = rng.choice(["clamp", "sum_upto", "count_vowels"])
    template = {
        "clamp": ("def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
                  "def clamp(x, lo, hi):\n    # BUG: boundaries swapped\n    return max(hi, min(lo, x))\n"),
        "sum_upto": ("def sum_upto(n):\n    return sum(range(1, n + 1))\n",
                     "def sum_upto(n):\n    # BUG: off-by-one\n    return sum(range(1, n))\n"),
        "count_vowels": ("def count_vowels(s):\n    return sum(1 for c in s.lower()\n"
                         "                    if c in 'aeiou')\n",
                         "def count_vowels(s):\n    # BUG: misses 'u'\n    return sum(1 for c in s.lower()\n"
                         "                    if c in 'aeio')\n"),
    }[func]
    good, bad = template
    repo = f"# repo module (base_commit={task_id})\n\n{bad}"
    public_tests = [
        {"name": "test_public_basic", "code": None,
         "input": "", "expected_output": ""},
    ]
    # executable test cases via a harness script pattern: we inline checks.
    # The FAIL_TO_PASS probe must actually discriminate: it must fail on the
    # base checkout and pass on the gold patch (spec §7.2 边界错误解可判别);
    # verified by execution at generation time.
    gold_repo = f"# repo module (base_commit={task_id})\n\n{good}"
    fail_to_pass_input, fail_to_pass_expected = _probe_case(
        func, base_code=repo, gold_code=gold_repo)
    pass_to_pass = [
        {"input": "print('ok')", "expected_output": "ok"},
    ]
    public_input = {
        "task": "swe",
        "instance_id": task_id,
        "repo_file": "module.py",
        "base_commit": f"base-{task_id}",
        "instructions": "Fix the bug in module.py so the public tests pass, "
                        "then submit your patch.",
        "public_test": {"input": fail_to_pass_input,
                        "expected_output": fail_to_pass_expected},
    }
    return TaskSpec(
        task_id=task_id, domain="swebench", split=split,
        source_revision="swe-fixture-v1", evaluator_revision=SWE_GRADER_VERSION,
        public_input=public_input,
        private_eval_ref=f"swe:{task_id}:gold",
        extra={
            "repo_files": {"module.py": repo},
            "gold_module": {"module.py": f"# repo module (base_commit={task_id})\n\n{good}"},
            "fail_to_pass": [{"input": fail_to_pass_input,
                              "expected_output": fail_to_pass_expected}],
            "pass_to_pass": pass_to_pass,
        },
    )


def _probe_case(func: str, base_code: str | None = None,
                gold_code: str | None = None):
    """Pick the first FAIL_TO_PASS probe that actually discriminates: it must
    fail on the base checkout and pass on the gold patch (verified by
    execution when both codes are supplied).  Probes are ordered so that the
    boundary case comes first for ``clamp`` (the interior case 5,1,3 yields
    identical output under both versions and can never be a fail_to_pass)."""
    cases = {
        "clamp": [("from module import clamp\nprint(clamp(0, 1, 3))", "1"),
                  ("from module import clamp\nprint(clamp(5, 2, 3))", "2"),
                  ("from module import clamp\nprint(clamp(-1, 0, 1))", "0")],
        "sum_upto": [("from module import sum_upto\nprint(sum_upto(5))", "15"),
                     ("from module import sum_upto\nprint(sum_upto(1))", "1")],
        "count_vowels": [("from module import count_vowels\nprint(count_vowels('unity'))", "2"),
                         ("from module import count_vowels\nprint(count_vowels('queue'))", "4")],
    }[func]
    if base_code is None or gold_code is None:
        return cases[0]
    runner = SandboxedPythonRunner(timeout_s=5.0)
    for probe_input, expected in cases:
        if _probe_discriminates(runner, base_code, gold_code,
                                probe_input, expected):
            return probe_input, expected
    raise ValueError(
        f"no discriminating FAIL_TO_PASS probe found for {func}; "
        f"fixture generation is broken (spec §7.2)")


def _probe_discriminates(runner, base_code, gold_code, probe_input, expected) -> bool:
    """Run the probe against base (must fail) and gold (must pass), using the
    exact harness semantics the grader will use at scoring time."""
    outcomes = []
    for code in (base_code, gold_code):
        outcome = runner.run(_harness_code(code, probe_input))
        ok = outcome["ok"] and outcome["stdout"].rstrip("\n") == expected
        outcomes.append(ok)
    return (not outcomes[0]) and outcomes[1]


def _harness_code(module_py: str, probe_input: str) -> str:
    return (
        "import sys, types\n"
        "module = types.ModuleType('module')\n"
        f"exec({module_py!r}, module.__dict__)\n"
        "sys.modules['module'] = module\n"
        f"exec({probe_input!r}, module.__dict__)\n"
    )


class SWEAdapter:
    def __init__(self, runner: SandboxedPythonRunner | None = None,
                 grader_version: str = SWE_GRADER_VERSION,
                 max_test_execs: int = 12):
        self.runner = runner or SandboxedPythonRunner(timeout_s=8.0)
        self.grader_version = grader_version
        self.max_test_execs = max_test_execs
        self._repos: dict = {}      # (team_id, slot) -> {path: content}
        self._test_calls: dict = {}
        self._tasks: dict = {}

    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        import copy
        self.bind_task(team_id, task)
        self._repos[(team_id, actor_slot)] = copy.deepcopy(task.extra["repo_files"])
        self._test_calls[(team_id, actor_slot)] = 0
        listing = "\n".join(sorted(task.extra["repo_files"]))
        obs = (f"Repo checkout at base commit {task.public_input['base_commit']}. "
               f"Files: {listing}\n{task.public_input['instructions']}")
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-swe",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="swebench")
        return ResetResult(handle=handle, observation=obs, env_version="v0")

    def tool_specs(self) -> tuple:
        return (
            {"name": "view_file", "description": "View a repo file.",
             "parameters": {"path": "string"}, "is_env_action": False},
            {"name": "edit_file",
             "description": "Replace an exact snippet in a repo file.",
             "parameters": {"path": "string", "old": "string", "new": "string"},
             "is_env_action": False},
            {"name": "run_tests",
             "description": "Run the public test against module.py (limited).",
             "parameters": {}, "is_env_action": False, "is_test_exec": True},
            {"name": "submit", "description": "Seal your patch (single_submit).",
             "parameters": {}, "is_env_action": False},
        )

    def bind_task(self, team_id: str, task: TaskSpec) -> None:
        self._tasks[team_id] = task

    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        key = (env.team_id, env.actor_slot)
        repo = self._repos[key]
        task = self._tasks[env.team_id]
        before = self._repo_version(repo)
        args = action.arguments

        if action.tool_name == "view_file":
            path = str(args.get("path", "module.py"))
            if path not in repo:
                return ToolResult(ok=False, observation=f"no such file: {path}",
                                  error_class=ErrorClass.INVALID_ACTION)
            return ToolResult(ok=True, observation=f"{path} (base {task.public_input['base_commit']}):\n{repo[path]}",
                              env_version=before, env_version_before=before,
                              read_refs=[f"file:{path}@{task.public_input['base_commit']}"])

        if action.tool_name == "edit_file":
            path = str(args.get("path", "module.py"))
            old, new = str(args.get("old", "")), str(args.get("new", ""))
            if path not in repo or old not in repo[path]:
                return ToolResult(ok=False, observation="edit target not found",
                                  error_class=ErrorClass.INVALID_ACTION)
            repo[path] = repo[path].replace(old, new, 1)
            after = self._repo_version(repo)
            return ToolResult(ok=True, observation=f"edited {path}",
                              env_version=after, env_version_before=before,
                              write_refs=[f"file:{path}@{after[:12]}"],
                              read_refs=[f"file:{path}@{before}"])

        if action.tool_name == "run_tests":
            if self._test_calls[key] >= self.max_test_execs:
                return ToolResult(ok=False,
                                  observation="test execution budget exhausted",
                                  error_class=ErrorClass.BUDGET)
            self._test_calls[key] += 1
            harness = self._harness_script(repo, task.extra["fail_to_pass"][0])
            outcome = self.runner.run(harness)
            obs = outcome["stdout"] if outcome["ok"] else (
                outcome["stderr"] or "test failed")
            phi = 1.0 if outcome["ok"] else 0.0
            return ToolResult(
                ok=True,
                observation=f"public test: {'PASS' if outcome['ok'] else 'FAIL'}\n{obs}",
                env_version=before, env_version_before=before,
                read_refs=[f"test:public"],
                progress_observation={
                    "semantic_key": f"{env.team_id}:public_suite",
                    "phi_after": phi,
                    "verified_by": "public_test_runner",
                })

        if action.tool_name == "submit":
            patch = self._make_patch(task.extra["repo_files"], repo)
            submission = SealedSubmission(
                submission_id=f"{env.team_id}-patch",
                team_id=env.team_id, actor_slot=env.actor_slot, kind="patch",
                payload_ref="sha256:" + hashlib.sha256(patch.encode()).hexdigest()[:16],
                env_version=before, seq=0,
                content={"patch": patch, "files": dict(repo)})
            return ToolResult(ok=True, observation=f"patch sealed:\n{patch}",
                              env_version=before,
                              sealed_submission=submission)

        return ToolResult(ok=False, observation=f"unknown tool {action.tool_name}",
                          error_class=ErrorClass.INVALID_ACTION)

    def _harness_script(self, repo, public_case) -> str:
        return _harness_code(repo["module.py"], public_case["input"])

    def _make_patch(self, base_files, current_files) -> str:
        diff = difflib.unified_diff(
            base_files["module.py"].splitlines(True),
            current_files["module.py"].splitlines(True),
            fromfile="a/module.py", tofile="b/module.py")
        return "".join(diff)

    @staticmethod
    def _repo_version(repo) -> str:
        return "swe@" + hashlib.sha256(
            json.dumps(repo, sort_keys=True).encode()).hexdigest()[:12]

    async def score(self, submission) -> ScoreResult:
        if submission is None:
            return ScoreResult(official_score=0.0, success=False,
                               status="no_submission", grader_version=self.grader_version,
                               error_class=ErrorClass.NO_SUBMISSION)
        task = self._tasks[submission.team_id]
        files = submission.content["files"]
        module = files["module.py"]
        # official semantics: FAIL_TO_PASS all pass AND PASS_TO_PASS all pass
        resolved = True
        detail = {}
        for name, cases in (("fail_to_pass", task.extra["fail_to_pass"]),
                            ("pass_to_pass", task.extra["pass_to_pass"])):
            passed = 0
            for case in cases:
                harness = self._harness_script(files, {"input": case["input"]})
                outcome = self.runner.run(harness)
                ok = outcome["ok"] and outcome["stdout"].rstrip("\n") == \
                    str(case["expected_output"]).rstrip("\n")
                passed += int(ok)
                resolved = resolved and ok
            detail[f"{name}_passed"] = passed
            detail[f"{name}_total"] = len(cases)
        return ScoreResult(
            official_score=1.0 if resolved else 0.0,
            success=resolved, status="scored",
            grader_version=self.grader_version, detail=detail)

    async def close(self, env: EnvHandle) -> None:
        self._repos.pop((env.team_id, env.actor_slot), None)


def export_predictions(records: list, model_name_or_path: str,
                       run_id: str) -> list:
    """Official JSONL export: one patch per instance with run_id-separated
    caches (spec §6)."""
    return [{"instance_id": r["instance_id"],
             "model_patch": r.get("patch", ""),
             "model_name_or_path": model_name_or_path,
             "run_id": run_id} for r in records]


def attach_official_harness(annotations_path: str, harness_entry: str) -> dict:
    """Formal evaluation goes through the official harness entry point; this
    returns the invocation contract instead of executing anything here."""
    return {"annotations": annotations_path, "entry": harness_entry,
            "export_fields": ["instance_id", "model_patch", "model_name_or_path"],
            "note": "per model/config/prediction run_id to avoid cache hits"}
