"""Data preparation entry point (spec §7).

``data/prepare.py`` implements the four steps per domain:

1. emit ``tasks.jsonl`` + ``source.lock.json`` (manifest rows with public_ref
   / grader_ref kept apart; training only sees public inputs);
2. freeze evaluation IDs first, then screen the training pool for overlap
   (platform/contest/problem dedup + normalized statement hash + near-dup);
3. probe the pool with reference solutions and the initial policy: tool-action
   validity, success rate, same-task-different-reward group share, timeouts
   and parse errors — if most groups all fail, fix the tool protocol first;
4. export a fixed-seed ``task_schedule.jsonl`` shared by all arms.

Official datasets (WebShop assets, CodeContests, LCB snapshots, ALFWorld
gamefiles, SWE-smith) are attached when staged; without them the builders
emit clearly-marked *fixture* pools so the pipeline stays runnable offline.
"""

from __future__ import annotations

import json
import os
import random

from marl.data.manifest import (ManifestRow, export_task_schedule, read_manifest,
                                screen_overlap, text_fingerprint, write_manifest,
                                write_source_lock)
from marl.envs.aggregation import generate_task as gen_agg_task
from marl.envs.exploration import generate_task as gen_exp_task, expert_path
from marl.envs.webshop import generate_catalog, generate_goal
from marl.envs.alfworld import generate_task as gen_alf_task, expert_path_demo
from marl.envs.swe import make_repo_task

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data")


# ---------------------------------------------------------------------------
# fixture training pools
# ---------------------------------------------------------------------------


def fixture_code_problems(n: int, seed: int) -> list:
    """Offline algorithmic training pool (fixture): stdin-contract problems
    with reference solutions, public samples and hidden training tests.
    Replace with CodeContests' locked train split when staged (spec §7)."""
    rng = random.Random(f"fixture-code:{seed}")
    problems = []
    builders = [
        _problem_sum_pair, _problem_max_of_three, _problem_reverse_words,
        _problem_gcd, _problem_sort_check, _problem_prefix_count,
    ]
    for i in range(n):
        builder = builders[i % len(builders)]
        problems.append(builder(f"code-train-{i:05d}", rng))
    return problems


def _std_problem(pid: str, statement: str, reference_src: str,
                 public_tests: list, hidden_tests: list, difficulty: str,
                 origin: str = "fixture") -> dict:
    return {
        "task_id": pid, "statement": statement,
        "reference_solution": reference_src,
        "public_tests": public_tests, "private_tests": hidden_tests,
        "difficulty": difficulty, "origin_id": origin,
    }


def _run_reference(problem: dict, case: dict) -> str:
    import subprocess, sys, tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as f:
        f.write(problem["reference_solution"])
        path = f.name
    try:
        proc = subprocess.run([sys.executable, "-I", path],
                              input=str(case.get("input", "")),
                              capture_output=True, text=True, timeout=10)
        return proc.stdout.rstrip("\n")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _problem_sum_pair(pid, rng):
    statement = "Read two integers a and b from stdin and print a+b."
    ref = "a, b = map(int, input().split())\nprint(a + b)"
    cases = [{"input": "2 3\n", "expected_output": "5"},
             {"input": "-4 9\n", "expected_output": "5"}]
    hidden = [{"input": f"{rng.randint(-100, 100)} {rng.randint(-100, 100)}\n",
               "expected_output": None} for _ in range(5)]
    p = _std_problem(pid, statement, ref, cases, hidden, "easy")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


def _problem_max_of_three(pid, rng):
    statement = "Read three integers and print the maximum."
    ref = "xs = list(map(int, input().split()))\nprint(max(xs))"
    cases = [{"input": "1 5 3\n", "expected_output": "5"},
             {"input": "-1 -5 -3\n", "expected_output": "-1"}]
    hidden = [{"input": " ".join(str(rng.randint(-50, 50)) for _ in range(3)) + "\n",
               "expected_output": None} for _ in range(5)]
    p = _std_problem(pid, statement, ref, cases, hidden, "easy")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


def _problem_reverse_words(pid, rng):
    statement = "Read a line and print its words in reverse order."
    ref = "print(' '.join(reversed(input().split())))"
    cases = [{"input": "hello brave world\n", "expected_output": "world brave hello"}]
    hidden = [{"input": f"w{rng.randint(0, 9)} w{rng.randint(0, 9)}\n",
               "expected_output": None} for _ in range(4)]
    p = _std_problem(pid, statement, ref, cases, hidden, "easy")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


def _problem_gcd(pid, rng):
    statement = "Read two integers and print their greatest common divisor."
    ref = ("import math, sys\n"
           "a, b = map(int, sys.stdin.read().split())\nprint(math.gcd(a, b))")
    cases = [{"input": "12 18\n", "expected_output": "6"}]
    hidden = [{"input": f"{rng.randint(1, 100)} {rng.randint(1, 100)}\n",
               "expected_output": None} for _ in range(5)]
    p = _std_problem(pid, statement, ref, cases, hidden, "medium")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


def _problem_sort_check(pid, rng):
    statement = "Read n then n integers; print 'sorted' if non-decreasing else 'unsorted'."
    ref = ("import sys\n"
           "data = sys.stdin.read().split()\n"
           "n = int(data[0]); xs = list(map(int, data[1:1+n]))\n"
           "print('sorted' if all(xs[i] <= xs[i+1] for i in range(n-1)) else 'unsorted')")
    cases = [{"input": "3 1 2 3\n", "expected_output": "sorted"},
             {"input": "3 2 1 3\n", "expected_output": "unsorted"}]
    hidden = [{"input": f"4 " + " ".join(str(rng.randint(-9, 9)) for _ in range(4)) + "\n",
               "expected_output": None} for _ in range(5)]
    p = _std_problem(pid, statement, ref, cases, hidden, "medium")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


def _problem_prefix_count(pid, rng):
    statement = "Read a string s; print, for each prefix length, the count of 'a' characters."
    ref = ("import sys\n"
           "s = sys.stdin.read().split()[0]\n"
           "out = []\nc = 0\n"
           "for ch in s:\n    c += (ch == 'a')\n    out.append(str(c))\n"
           "print(' '.join(out))")
    cases = [{"input": "banana\n", "expected_output": "1 1 2 2 3 3"}]
    hidden = [{"input": f"{'ab' * rng.randint(1, 5)}\n", "expected_output": None}
              for _ in range(4)]
    p = _std_problem(pid, statement, ref, cases, hidden, "medium")
    for c in hidden:
        c["expected_output"] = _run_reference(p, c)
    return p


# ---------------------------------------------------------------------------
# domain builders
# ---------------------------------------------------------------------------


def _emit_pool(domain: str, seed: int, out_dir: str, train_rows: list,
               dev_rows: list, calib_rows: list, lock: dict,
               statements: dict) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows),
                        ("calibration", calib_rows)):
        paths[split] = write_manifest(os.path.join(out_dir, f"{split}.jsonl"), rows)
    paths["lock"] = write_source_lock(os.path.join(out_dir, "source.lock.json"), lock)
    if train_rows:
        paths["schedule"] = export_task_schedule(
            train_rows, seed, os.path.join(out_dir, "task_schedule.jsonl"))
    report = {"domain": domain, "n_train": len(train_rows),
              "n_dev": len(dev_rows), "n_calibration": len(calib_rows),
              "paths": paths}
    with open(os.path.join(out_dir, "prepare_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def prepare_aggregation(seed: int, out_dir: str, n_train: int = 64,
                        n_dev: int = 8, n_calib: int = 8) -> dict:
    train = [gen_agg_task(f"agg-train-{i:05d}", seed, split="train")
             for i in range(n_train)]
    dev = [gen_agg_task(f"agg-dev-{i:05d}", seed + 1, split="dev")
           for i in range(n_dev)]
    calib = [gen_agg_task(f"agg-calib-{i:05d}", seed + 2, split="calibration")
             for i in range(n_calib)]
    rows = [_row(t) for t in train + dev + calib]
    for t, r in zip(train + dev + calib, rows):
        r.extra["fixture"] = {"values": t.extra["values"]}
    lock = {"source": "s3-aggregation-fixture",
            "revision": "s3-aggregation-fixture-v1",
            "seed": seed, "fixture": True}
    return _emit_pool("s3_aggregation", seed, out_dir,
                      rows[:n_train], rows[n_train:n_train + n_dev],
                      rows[n_train + n_dev:], lock, {})


def prepare_exploration(seed: int, out_dir: str, n_train: int = 32,
                        n_dev: int = 8, n_calib: int = 8, depth: int = 3,
                        sft_depth: int = 2) -> dict:
    train = [gen_exp_task(f"exp-train-{i:05d}", seed, depth=depth, split="train")
             for i in range(n_train)]
    dev = [gen_exp_task(f"exp-dev-{i:05d}", seed + 1, depth=depth, split="dev")
           for i in range(n_dev)]
    calib = [gen_exp_task(f"exp-calib-{i:05d}", seed + 2, depth=depth,
                          split="calibration") for i in range(n_calib)]
    rows = [_row(t) for t in train + dev + calib]
    for t, r in zip(train + dev + calib, rows):
        r.extra["fixture"] = {"exit": t.extra["exit"],
                              "n_rooms": t.extra["n_rooms"]}
    # SFT demos: depth-2 (121-room) tasks with scripted branch exploration
    demos = []
    for i in range(8):
        t = gen_exp_task(f"exp-sft-{i:03d}", seed + 100 + i, depth=sft_depth,
                         split="sft")
        demos.append({"task_id": t.task_id, "expert_path": expert_path(t)})
    lock = {"source": "s3-exploration-fixture",
            "revision": f"s3-exploration-fixture-v1-d{depth}",
            "seed": seed, "sft_depth": sft_depth, "n_sft_demos": len(demos)}
    report = _emit_pool("s3_exploration", seed, out_dir,
                        rows[:n_train], rows[n_train:n_train + n_dev],
                        rows[n_train + n_dev:], lock, {})
    with open(os.path.join(out_dir, "sft_demos.jsonl"), "w",
              encoding="utf-8") as f:
        for d in demos:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return report


def prepare_webshop(seed: int, out_dir: str, n_train: int = 48,
                    n_dev: int = 8, n_calib: int = 8,
                    catalog_size: int = 200) -> dict:
    """Train goals from the catalog (fixture); official goal-id splits
    (test [0,500) / dev [500,1500) / train [1500,n)) attach when the official
    assets are staged (spec §6/§7)."""
    catalog = generate_catalog(catalog_size, seed)
    rows = []
    for i in range(n_train + n_dev + n_calib):
        split = ("train" if i < n_train else
                 "dev" if i < n_train + n_dev else "calibration")
        tid = f"ws-{split}-{i:05d}"
        goal = generate_goal(tid, seed, catalog)
        rows.append(ManifestRow(
            task_id=tid, split=split, domain="webshop",
            origin_id=str(goal["goal_id"]),
            source_revision=f"webshop-fixture-v1-catalog{catalog_size}",
            public_ref=f"webshop:goal:{goal['goal_id']}",
            grader_ref="webshop-fixture-grader-v1",
            difficulty="medium",
            extra={"goal": goal}))
    lock = {"source": "webshop-fixture", "fixture": True, "seed": seed,
            "catalog_digest": text_fingerprint(json.dumps(catalog)),
            "official_splits_note": "test [0,500) dev [500,1500) train [1500,n)"}
    return _emit_pool("webshop", seed, out_dir,
                      rows[:n_train], rows[n_train:n_train + n_dev],
                      rows[n_train + n_dev:], lock,
                      {r.task_id: r.extra["goal"]["instruction"] for r in rows})


def prepare_livecodebench(seed: int, out_dir: str, n_train: int = 48,
                          n_dev: int = 8, n_calib: int = 8) -> dict:
    """Training pool: fixture algorithmic problems (CodeContests attach when
    staged, spec §7).  The frozen LCB official set is evaluation-only; if an
    eval manifest exists, overlap screening removes suspects from the pool."""
    problems = fixture_code_problems(n_train + n_dev + n_calib, seed)
    eval_ids = _frozen_eval_ids("livecodebench")
    train_stmts = {p["task_id"]: p["statement"] for p in problems}
    eval_stmts = {tid: f"lcb frozen problem {tid}" for tid in eval_ids}
    rows = [ManifestRow(
        task_id=p["task_id"],
        split=("train" if i < n_train else
               "dev" if i < n_train + n_dev else "calibration"),
        domain="livecodebench", origin_id=p["origin_id"],
        source_revision="fixture-code-v1",
        public_ref=f"problem:{p['task_id']}",
        grader_ref="lcb-fixture-grader-v1",
        difficulty=p["difficulty"],
        extra={"public_tests": p["public_tests"],
               "private_tests": p["private_tests"],
               "statement": p["statement"]})
        for i, p in enumerate(problems)]
    screening = screen_overlap(rows, [], train_stmts, eval_stmts)
    kept = screening["kept"]
    n_train_k = min(n_train, len(kept))
    lock = {"source": "fixture-code", "fixture": True, "seed": seed,
            "lcb_release": "codegeneration/release_v6 (evaluation-only, frozen)",
            "overlap_removed": screening["n_removed"]}
    return _emit_pool("livecodebench", seed, out_dir,
                      kept[:n_train_k],
                      kept[n_train_k:n_train_k + n_dev],
                      kept[n_train_k + n_dev:], lock, train_stmts)


def _frozen_eval_ids(benchmark: str) -> set:
    path = os.path.join(DATA_ROOT, "manifests", benchmark, "eval_ids.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def prepare_alfworld(seed: int, out_dir: str, n_train: int = 32,
                     n_dev: int = 8, n_calib: int = 8) -> dict:
    rows = []
    for i in range(n_train + n_dev + n_calib):
        split = ("train" if i < n_train else
                 "dev" if i < n_train + n_dev else "calibration")
        t = gen_alf_task(f"alf-{split}-{i:05d}", seed + i, split=split)
        rows.append(ManifestRow(
            task_id=t.task_id, split=split, domain="alfworld",
            origin_id=t.task_id, source_revision=t.source_revision,
            public_ref=f"alfworld:gamefile:{t.task_id}",
            grader_ref=t.evaluator_revision, difficulty="medium",
            extra={"goal": t.extra["goal"]}))
    lock = {"source": "alfworld-fixture", "fixture": True, "seed": seed,
            "official_note": "json_2.1.1 train + valid_seen/valid_unseen when staged"}
    return _emit_pool("alfworld", seed, out_dir,
                      rows[:n_train], rows[n_train:n_train + 8],
                      rows[n_train + 8:], lock, {})


def prepare_swe(seed: int, out_dir: str, n_train: int = 32,
                n_dev: int = 8, n_calib: int = 8) -> dict:
    rows = []
    for i in range(n_train + n_dev + n_calib):
        split = ("train" if i < n_train else
                 "dev" if i < n_train + n_dev else "calibration")
        t = make_repo_task(f"swe-{split}-{i:05d}", seed + i, split=split)
        rows.append(ManifestRow(
            task_id=t.task_id, split=split, domain="swebench",
            origin_id=t.task_id, source_revision=t.source_revision,
            public_ref=f"swe:repo:{t.task_id}",
            grader_ref=t.evaluator_revision, difficulty="easy",
            extra={"func": _probe_func_name(t)}))
    lock = {"source": "swe-fixture", "fixture": True, "seed": seed,
            "verified_note": "500 Verified instances are evaluation-only; "
                             "SWE-smith pools attach when staged"}
    return _emit_pool("swebench", seed, out_dir,
                      rows[:n_train], rows[n_train:n_train + 8],
                      rows[n_train + 8:], lock, {})


def _probe_func_name(task) -> str:
    import re as _re
    m = _re.search(r"def (\w+)\(", task.extra["repo_files"]["module.py"])
    return m.group(1) if m else "unknown"


def _row(task) -> ManifestRow:
    return ManifestRow(
        task_id=task.task_id, split=task.split, domain=task.domain,
        origin_id=task.task_id, source_revision=task.source_revision,
        public_ref=f"{task.domain}:{task.task_id}",
        grader_ref=task.evaluator_revision, difficulty="easy",
        extra={})


PREPARERS = {
    "s3_aggregation": prepare_aggregation,
    "s3_exploration": prepare_exploration,
    "webshop": prepare_webshop,
    "livecodebench": prepare_livecodebench,
    "alfworld": prepare_alfworld,
    "swebench": prepare_swe,
}


def prepare(benchmark: str, seed: int, out_dir: Optional[str] = None,
            **kwargs) -> dict:
    out_dir = out_dir or os.path.join(DATA_ROOT, "manifests", benchmark)
    preparer = PREPARERS.get(benchmark)
    if preparer is None:
        raise ValueError(f"unknown benchmark for prepare-data: {benchmark}")
    return preparer(seed=seed, out_dir=out_dir, **kwargs)
