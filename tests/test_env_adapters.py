"""Benchmark adapters (spec §6): aggregation scoring with duplicates,
exploration rooms/moves/solved-lock, sandbox TLE + test runner, webshop
sessions/instruction-hash/serial-buy/reward, alfworld won->path submission,
swe gold fix -> resolved 1.0 / broken -> 0.0, LCB export validation."""

import asyncio

from marl.envs.aggregation import AggregationAdapter, number_to_words
from marl.envs.code_execution import (LiveCodeBenchAdapter, SandboxedPythonRunner,
                                      export_submissions, run_test_cases,
                                      validate_export)
from marl.envs.exploration import (ExplorationAdapter, build_room_graph,
                                   expert_path, generate_task)
from marl.envs.swe import SWEAdapter, export_predictions, make_repo_task
from marl.envs.webshop import (WebShopAdapter, generate_catalog, generate_goal,
                               parse_price_cap)
from marl.envs.base import EnvAction, EnvHandle, ErrorClass
from marl.types import TaskSpec

from helpers import sealed


def _act(name, **arguments):
    return EnvAction(tool_name=name, arguments=arguments, actor="a",
                     actor_slot=0)


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def test_aggregation_score_preserves_duplicates():
    adapter = AggregationAdapter()
    adapter._values["t"] = [7, 7, 42, 42]
    unsorted = asyncio.run(adapter.score(
        sealed("final_answer", "#### [42, 7, 42, 7]", "t")))
    assert not unsorted.success and unsorted.official_score == 0.0
    assert unsorted.detail["expected"] == [7, 7, 42, 42]
    good = asyncio.run(adapter.score(
        sealed("final_answer", "[7, 7, 42, 42]", "t")))
    assert good.success and good.official_score == 1.0
    merged = asyncio.run(adapter.score(sealed("team_final_answers", [
        {"actor_slot": 0, "answer": "[1]"},
        {"actor_slot": 1, "answer": "#### [7, 7, 42, 42]"},
    ], "t")))
    assert merged.success and merged.detail["n_submissions"] == 2


def test_number_words_and_partition():
    assert number_to_words(23) == "twenty three"
    assert number_to_words(7) == "seven"
    shards = __import__("marl.envs.aggregation", fromlist=["partition_values"]) \
        .partition_values([1, 2, 3, 4, 5], 3)
    assert shards == [[1, 4], [2, 5], [3]]
    assert sum((len(s) for s in shards)) == 5


# ---------------------------------------------------------------------------
# exploration
# ---------------------------------------------------------------------------

def test_room_graph_sizes():
    assert build_room_graph("s3", depth=3)["n_rooms"] == 391
    assert build_room_graph("s3", depth=2)["n_rooms"] == 121


def test_expert_path_moves_exit_and_solved_lock():
    task = generate_task("exp-test", 5, depth=2)
    adapter = ExplorationAdapter()
    reset = asyncio.run(adapter.reset(task, 0, "a", "t"))
    handle = reset.handle
    path = expert_path(task)
    assert path[0] == task.extra["start"] and path[-1] == task.extra["exit"]
    look = asyncio.run(adapter.step(handle, _act("look")))
    assert look.ok and f"room_{path[0]}" in look.observation
    for room in path[1:-1]:
        result = asyncio.run(adapter.step(handle, _act("move", room=room)))
        assert result.ok, result.observation
    bad = asyncio.run(adapter.step(handle, _act("move", room=99999)))
    assert not bad.ok and bad.error_class == ErrorClass.INVALID_ACTION
    final = asyncio.run(adapter.step(handle, _act("move", room=path[-1])))
    assert final.ok and final.episode_finished
    locked = asyncio.run(adapter.step(handle, _act("move", room=path[0])))
    assert not locked.ok and "already finished" in locked.observation
    score = asyncio.run(adapter.score(final.sealed_submission))
    assert score.success


# ---------------------------------------------------------------------------
# sandbox + test runner
# ---------------------------------------------------------------------------

def test_sandbox_runner_and_tle():
    runner = SandboxedPythonRunner(timeout_s=2.0)
    ok = runner.run("print('hello')")
    assert ok["ok"] and ok["stdout"].strip() == "hello"
    slow = runner.run("while True: pass")
    assert not slow["ok"] and slow["error_class"] == ErrorClass.TLE
    boom = runner.run("raise ValueError('x')")
    assert not boom["ok"] and boom["error_class"] == ErrorClass.EXEC_ERROR


def test_run_test_cases_exact_stdout():
    runner = SandboxedPythonRunner(timeout_s=5.0)
    program = "import sys\nprint(sys.stdin.read().strip())"
    cases = [{"input": "5", "expected_output": "5"},
             {"input": "x", "expected_output": "x"},
             {"input": "5", "expected_output": "6"}]
    report = run_test_cases(runner, program, cases)
    assert report["n_passed"] == 2 and report["n_total"] == 3
    assert not report["all_passed"]


# ---------------------------------------------------------------------------
# webshop
# ---------------------------------------------------------------------------

def _webshop_task(goal):
    return TaskSpec(task_id="ws-test", domain="webshop", split="train",
                    source_revision="v1", evaluator_revision="v1",
                    public_input={"instruction": goal["instruction"]},
                    private_eval_ref="webshop:goal:g", extra={"goal": goal})


def _webshop_buy(adapter, team_id, slot, goal):
    async def flow():
        reset = await adapter.reset(_webshop_task(goal), slot, f"a{slot}", team_id)
        handle = reset.handle
        color = goal["target_options"]["color"]
        await adapter.step(handle, _act("search", query=color))
        target_idx = adapter._sessions[(team_id, slot)]["results"].index(
            goal["target_item_id"])
        await adapter.step(handle, _act("click", button=f"item[{target_idx}]"))
        for key, value in goal["target_options"].items():
            await adapter.step(handle, _act("click", button=f"{key} {value}"))
        return await adapter.step(handle, _act("click", button="Buy Now"))
    return asyncio.run(flow())


def test_webshop_full_purchase_flow_and_reward():
    catalog = generate_catalog(60, seed=4)
    goal = generate_goal("ws-test", 4, catalog)
    adapter = WebShopAdapter(catalog=catalog)
    result = _webshop_buy(adapter, "t", 0, goal)
    assert result.ok and result.episode_finished
    submission = result.sealed_submission
    assert submission.kind == "purchase"
    progress = result.progress_observation
    assert progress and progress["phi_after"] == 1.0
    score = asyncio.run(adapter.score(submission))
    assert score.official_score == 1.0 and score.success
    assert score.detail["catalog_version"] == adapter.catalog_version


def test_webshop_serial_purchase_lock():
    catalog = generate_catalog(60, seed=4)
    goal = generate_goal("ws-test", 4, catalog)
    adapter = WebShopAdapter(catalog=catalog)
    _webshop_buy(adapter, "t", 0, goal)
    # a second member with an independent session cannot buy again
    reset = asyncio.run(adapter.reset(_webshop_task(goal), 1, "a1", "t"))
    handle = reset.handle
    asyncio.run(adapter.step(handle, _act("search", query="shoes")))
    asyncio.run(adapter.step(handle, _act("click", button="item[0]")))
    second = asyncio.run(adapter.step(handle, _act("click", button="Buy Now")))
    assert not second.ok and second.error_class == ErrorClass.INVALID_ACTION
    assert "serial purchase lock" in second.observation


def test_webshop_instruction_hash_guard():
    catalog = generate_catalog(30, seed=9)
    goal = generate_goal("ws-test", 9, catalog)
    adapter = WebShopAdapter(catalog=catalog)
    asyncio.run(adapter.reset(_webshop_task(goal), 0, "a0", "t"))
    other = generate_goal("ws-test", 10, catalog)   # different instruction
    bad = asyncio.run(adapter.reset(_webshop_task(other), 1, "a1", "t"))
    assert "instruction hash mismatch" in bad.observation


def test_webshop_partial_match_reward_and_price_parser():
    assert parse_price_cap("I want a red shoes under $42.00") == 42.0
    assert parse_price_cap("no price here") is None
    catalog = generate_catalog(60, seed=4)
    goal = generate_goal("ws-test", 4, catalog)
    adapter = WebShopAdapter(catalog=catalog)
    reset = asyncio.run(adapter.reset(_webshop_task(goal), 0, "a0", "t"))
    handle = reset.handle
    color = goal["target_options"]["color"]
    asyncio.run(adapter.step(handle, _act("search", query=color)))
    idx = adapter._sessions[("t", 0)]["results"].index(goal["target_item_id"])
    asyncio.run(adapter.step(handle, _act("click", button=f"item[{idx}]")))
    result = asyncio.run(adapter.step(handle, _act("click", button="Buy Now")))
    score = asyncio.run(adapter.score(result.sealed_submission))
    assert score.official_score == 0.0          # no options matched
    assert score.detail["attribute_score"] == 0.0


# ---------------------------------------------------------------------------
# alfworld
# ---------------------------------------------------------------------------

def test_alfworld_put_flow_seals_won_path():
    from marl.envs.alfworld import ALFWorldAdapter, expert_path_demo, generate_task
    task = generate_task("alf-test", 3)
    adapter = ALFWorldAdapter()
    reset = asyncio.run(adapter.reset(task, 0, "a", "t"))
    handle = reset.handle
    result = None
    for command in expert_path_demo(task):
        result = asyncio.run(adapter.step(handle, _act("act", command=command)))
        assert result.ok, f"{command}: {result.observation}"
    assert result.episode_finished
    assert result.sealed_submission.kind == "path"
    assert result.sealed_submission.content == {"won": True}
    assert result.progress_observation["phi_after"] == 1.0
    score = asyncio.run(adapter.score(result.sealed_submission))
    assert score.official_score == 1.0 and score.success
    # no submission -> honest no_submission status, never a fake score
    empty = asyncio.run(adapter.score(None))
    assert empty.status == "no_submission" and empty.official_score == 0.0


# ---------------------------------------------------------------------------
# swebench fixture
# ---------------------------------------------------------------------------

def test_swe_gold_fix_resolves_and_broken_fails():
    task = make_repo_task("swe-test", seed=1)
    adapter = SWEAdapter(runner=SandboxedPythonRunner(timeout_s=5))
    base = task.extra["repo_files"]["module.py"]
    gold = task.extra["gold_module"]["module.py"]

    async def attempt(fix):
        reset = await adapter.reset(task, 0, "a", "t-gold")
        handle = reset.handle
        if fix:
            old = base.split("\n\n", 1)[1]
            new = gold.split("\n\n", 1)[1]
            edit = await adapter.step(handle, _act(
                "edit_file", path="module.py", old=old, new=new))
            assert edit.ok, edit.observation
        sealed_sub = await adapter.step(handle, _act("submit"))
        assert sealed_sub.ok and sealed_sub.sealed_submission is not None
        return await adapter.score(sealed_sub.sealed_submission)

    resolved = asyncio.run(attempt(fix=True))
    assert resolved.official_score == 1.0 and resolved.success
    assert resolved.detail["fail_to_pass_passed"] == 1
    broken = asyncio.run(attempt(fix=False))
    assert broken.official_score == 0.0 and not broken.success


def test_swe_run_tests_progress_and_budget():
    task = make_repo_task("swe-test", seed=2)
    adapter = SWEAdapter(runner=SandboxedPythonRunner(timeout_s=5),
                         max_test_execs=1)
    reset = asyncio.run(adapter.reset(task, 0, "a", "t-tests"))
    handle = reset.handle
    first = asyncio.run(adapter.step(handle, _act("run_tests")))
    assert first.ok
    assert first.progress_observation["semantic_key"] == "t-tests:public_suite"
    second = asyncio.run(adapter.step(handle, _act("run_tests")))
    assert not second.ok and second.error_class == ErrorClass.BUDGET


def test_swe_export_predictions_fields():
    rows = export_predictions([{"instance_id": "i1", "patch": "diff"}],
                              model_name_or_path="m", run_id="r1")
    assert rows[0]["instance_id"] == "i1"
    assert rows[0]["model_patch"] == "diff"
    assert rows[0]["model_name_or_path"] == "m"
    assert rows[0]["run_id"] == "r1"


# ---------------------------------------------------------------------------
# livecodebench
# ---------------------------------------------------------------------------

def _lcb_task():
    return TaskSpec(task_id="lcb-test", domain="livecodebench", split="train",
                    source_revision="v1", evaluator_revision="v1",
                    public_input={"statement": "echo the input"},
                    private_eval_ref="problem:lcb-test",
                    extra={"question_id": "q1",
                           "public_tests": [{"input": "5", "expected_output": "5"}],
                           "private_tests": [{"input": "7", "expected_output": "7"}]})


def test_lcb_write_run_submit_and_score():
    adapter = LiveCodeBenchAdapter(runner=SandboxedPythonRunner(timeout_s=5))
    program = "import sys\nprint(sys.stdin.read().strip())"
    broken = "import sys\nprint('nope')"

    async def flow(code):
        reset = await adapter.reset(_lcb_task(), 0, "a", "t-lcb")
        handle = reset.handle
        saved = await adapter.step(handle, _act("write_program", code=code))
        assert saved.ok and saved.write_refs
        run = await adapter.step(handle, _act("run_public_tests"))
        assert run.ok
        assert run.progress_observation["semantic_key"] == "t-lcb:public_tests"
        sealed_sub = await adapter.step(handle, _act("submit"))
        return run, sealed_sub.sealed_submission

    run, submission = asyncio.run(flow(program))
    assert run.progress_observation["phi_after"] == 1.0
    score = asyncio.run(adapter.score(submission))
    assert score.success and score.detail["pass@1"] == 1.0
    _, bad_submission = asyncio.run(flow(broken))
    bad_score = asyncio.run(adapter.score(bad_submission))
    assert not bad_score.success and bad_score.official_score == 0.0


def test_lcb_export_validation():
    records = [{"question_id": "q1", "code": "a"},
               {"question_id": "q1", "code": "b"},
               {"question_id": "q2", "code": None}]
    export = export_submissions(records)
    assert {r["question_id"] for r in export} == {"q1", "q2"}
    q1 = next(r for r in export if r["question_id"] == "q1")
    assert q1["code_list"] == ["a", "b"]          # failures kept, not dropped
    q2 = next(r for r in export if r["question_id"] == "q2")
    assert q2["code_list"] == []
    report = validate_export(export, expected_ids={"q1", "q2"})
    assert report["bidirectional_ok"] and not report["missing"] and not report["extra"]
