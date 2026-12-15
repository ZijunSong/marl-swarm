"""WS-C: known positive/negative trajectories + concurrency against the REAL
official WebShop environment, driven through the adapter official branch
(Phase 2, doc s3_phase2_webshop_staging_20261214.md).

Opt-in: runs only when AREAL_WEBSHOP_REAL=1 (needs the official assets at
$AREAL_WEBSHOP_ROOT, a JVM, and the webshop dependency stack; default suite
stays hermetic).  A runtime tree is built in /dev/shm per session — official
indexes_1k was written by a newer Lucene (docvalues v2) and must be rebuilt
with the reading pyserini's own indexer (probe b5 lesson)."""

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys

import pytest

WSROOT = os.environ.get("AREAL_WEBSHOP_ROOT",
                        "/mnt/songzijun/datasets/webshop")
ASIN_RE = re.compile(r"^[A-Z0-9]{10}$", re.I)

pytestmark = pytest.mark.skipif(
    os.environ.get("AREAL_WEBSHOP_REAL") != "1"
    or not os.path.isfile(os.path.join(WSROOT, "data", "items_shuffle_1000.json")),
    reason="real official webshop assets / AREAL_WEBSHOP_REAL=1 not present")


@pytest.fixture(scope="module")
def runtree():
    tag = "wsc_pytest"
    root = f"/dev/shm/wsrun_{tag}"
    os.makedirs(f"{root}/search_engine", exist_ok=True)
    shutil.copytree(f"{WSROOT}/web_agent_site", f"{root}/web_agent_site",
                    dirs_exist_ok=True)
    for e in os.scandir(f"{WSROOT}/search_engine"):
        dst = f"{root}/search_engine/{e.name}"
        if e.name == "indexes_1k":
            continue
        if not os.path.exists(dst):
            os.symlink(e.path, dst)
    if not os.path.lexists(f"{root}/data"):
        os.symlink(f"{WSROOT}/data", f"{root}/data")
    if os.path.lexists(f"{root}/search_engine/indexes_1k"):
        shutil.rmtree(f"{root}/search_engine/indexes_1k",
                      ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pyserini.index.lucene",
                    "--collection", "JsonCollection",
                    "--input", f"{WSROOT}/search_engine/resources_1k",
                    "--index", f"{root}/search_engine/indexes_1k",
                    "--generator", "DefaultLuceneDocumentGenerator",
                    "--threads", "4", "--storePositions", "--storeDocvectors",
                    "--storeRaw"], check=True, capture_output=True)
    assert os.path.isfile(f"{root}/search_engine/indexes_1k/segments_1")
    os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("OPENAI_API_KEY", "dummy-not-used")
    sys.path.insert(0, root)
    yield root
    sys.path.remove(root)


@pytest.fixture(scope="module")
def official_adapter(runtree):
    """Adapter + official runtime on the 1k variant, warmed once."""
    from marl.envs.webshop import WebShopAdapter, OfficialWebShopRuntime, \
        attach_official_env

    random.seed(20261023)   # precede first SimServer construction (b10 lesson)
    rt = OfficialWebShopRuntime.get(
        WSROOT,
        items_file=os.path.join(WSROOT, "data", "items_shuffle_1000.json"),
        num_products=1000, human_goals=True)
    adapter = WebShopAdapter(catalog=[])
    assert attach_official_env(adapter, WSROOT, runtime=rt)
    # force the shared server (index load ~8s) before any test asserts on it
    rt.server
    return adapter


def _goals_1k(official_adapter):
    """Episode goals exactly as the shared server serves them (goal.py
    product: asin/instruction_text/query/attributes/goal_options/price_upper
    — the raw library file lacks query)."""
    return list(official_adapter._official_runtime.server.goals)


def _task_from_goal(g):
    from marl.types import TaskSpec
    from marl.envs.webshop import OFFICIAL_GRADER_VERSION
    goal = {"goal_id": f"official-1k-{g['asin']}",
            "instruction": g.get("instruction_text") or g.get("instruction"),
            "official_goal_index": -1, "asin": g["asin"]}
    return TaskSpec(task_id=goal["goal_id"], domain="webshop", split="train",
                    source_revision="ws-1k-local",
                    evaluator_revision=OFFICIAL_GRADER_VERSION,
                    public_input={"instruction": goal["instruction"]},
                    private_eval_ref="webshop:official_goal:local",
                    extra={"goal": goal})


def _act(name, **arguments):
    from marl.envs.base import EnvAction
    return EnvAction(tool_name=name, arguments=arguments, actor="a",
                     actor_slot=0)


def _clickables(adapter, handle):
    acts = adapter.get_available_actions(handle)
    return [a[len("click["):-1] for a in acts if a.startswith("click[")]


def _drive_to_item(adapter, handle, goal, max_pages=8):
    """search(goal query) -> paginate until the goal's own asin is on the
    page -> open it -> select its options.  Returns True on success."""
    from marl.envs.base import EnvAction
    query = goal.get("query") or goal["instruction"][:40]
    r = asyncio.run(adapter.step(handle, _act("search", query=query)))
    assert r.ok, r.observation
    want = goal["asin"].lower()
    for _ in range(max_pages):
        cl = _clickables(adapter, handle)
        if want in cl:
            r = asyncio.run(adapter.step(handle, _act("click", button=want)))
            assert r.ok, r.observation
            # select the goal's option values on the item page (official
            # reward counts selected options against goal_options)
            for opt in goal.get("goal_options") or goal.get("instruction_options") or []:
                cl = _clickables(adapter, handle)
                if str(opt).lower() in cl:
                    asyncio.run(adapter.step(
                        handle, _act("click", button=str(opt))))
            return True
        if "next >" in cl:
            r = asyncio.run(adapter.step(handle, _act("click", button="next >")))
            if not r.ok:
                return False
        else:
            return False
    return False


def _buy(adapter, handle):
    return asyncio.run(adapter.step(
        handle, _act("click", button="Buy Now")))


def _workable_goals(official_adapter, n, start=0):
    """First n goals whose own asin is reachable from their official query.
    The scan runs once over all library goals and is cached at module level
    (search is deterministic); partial scans would cache too few goals for
    the concurrency test."""
    adapter = official_adapter
    global _WORKABLE, _SCANNED
    if not _SCANNED:
        _WORKABLE = []
        for ci, goal in enumerate(_goals_1k(official_adapter)):
            # unique team per candidate: a failed drive must not poison the
            # next candidate via the adapter's instruction-hash guard
            team = f"probe-{ci}"
            reset = asyncio.run(adapter.reset(_task_from_goal(goal), 0, "a0", team))
            if _drive_to_item(adapter, reset.handle, goal):
                _WORKABLE.append(goal)
        _SCANNED = True
    return _WORKABLE[start:start + n]


_WORKABLE = None
_SCANNED = False


def test_official_positive_trajectory_high_reward(official_adapter):
    """Buy the goal's own product with its options selected: official reward
    must be maximal and reproducible (deterministic shuffle + search)."""
    adapter = official_adapter
    goals = _workable_goals(official_adapter, 1)
    if not goals:
        pytest.skip("no goal with first-page reachable asin")
    goal = goals[0]
    task = _task_from_goal(goal)
    reset = asyncio.run(adapter.reset(task, 0, "a0", "team-pos"))
    assert "Instruction" in reset.observation

    assert _drive_to_item(adapter, reset.handle, goal), \
        "goal asin unreachable in replay"
    r = _buy(adapter, reset.handle)
    assert r.episode_finished and r.sealed_submission is not None
    score = asyncio.run(adapter.score(r.sealed_submission))
    assert score.grader_version == "webshop_official_reward_v1"
    assert score.official_score >= 0.99, \
        f"goal product purchase scored {score.official_score}"
    assert score.success

    # determinism: a second identical episode scores identically
    reset2 = asyncio.run(adapter.reset(task, 0, "a0", "team-pos"))
    assert _drive_to_item(adapter, reset2.handle, goal)
    r2 = _buy(adapter, reset2.handle)
    score2 = asyncio.run(adapter.score(r2.sealed_submission))
    assert score2.official_score == score.official_score


def test_official_negative_trajectory_wrong_product(official_adapter):
    """Buy a DIFFERENT product from the same query results: official reward
    must be strictly lower than a goal-product purchase (never success)."""
    adapter = official_adapter
    goals = _workable_goals(official_adapter, 1)
    if not goals:
        pytest.skip("no goal with first-page reachable asin")
    goal = goals[0]
    task = _task_from_goal(goal)
    reset = asyncio.run(adapter.reset(task, 0, "a0", "team-neg"))
    query = goal.get("query") or goal["instruction"][:40]
    r = asyncio.run(adapter.step(reset.handle, _act("search", query=query)))
    assert r.ok
    cl = _clickables(adapter, reset.handle)
    others = [c for c in cl
              if ASIN_RE.match(c) and c.lower() != goal["asin"].lower()]
    if not others:
        pytest.skip("single-product results for this goal")
    asyncio.run(adapter.step(reset.handle, _act("click", button=others[0])))
    r = _buy(adapter, reset.handle)
    score = asyncio.run(adapter.score(r.sealed_submission))
    assert score.grader_version == "webshop_official_reward_v1"
    assert score.official_score < 0.99
    assert not score.success


def test_official_concurrent_sessions_no_crosstalk(official_adapter):
    """Two sessions on the shared SimServer, interleaved: each session must
    keep its own goal instruction, its own search results, and its own
    official reward (asyncio adapter calls are synchronous inside the step,
    so interleaving happens at the adapter-call level)."""
    adapter = official_adapter
    goals = _workable_goals(official_adapter, 2)
    if len(goals) < 2:
        pytest.skip("need two workable goals")
    g0, g1 = goals

    t0, t1 = _task_from_goal(g0), _task_from_goal(g1)
    i0 = t0.extra["goal"]["instruction"]
    i1 = t1.extra["goal"]["instruction"]
    r0 = asyncio.run(adapter.reset(t0, 0, "a0", "team-a"))
    r1 = asyncio.run(adapter.reset(t1, 1, "a1", "team-b"))
    assert i0.lower() in r0.observation.lower(), \
        "session A observation lost its own instruction"
    assert i1.lower() in r1.observation.lower(), \
        "session B observation lost its own instruction"

    # interleaved searches
    s0 = asyncio.run(adapter.step(r0.handle, _act(
        "search", query=g0.get("query") or i0[:40])))
    s1 = asyncio.run(adapter.step(r1.handle, _act(
        "search", query=g1.get("query") or i1[:40])))
    assert s0.ok and s1.ok
    c0 = _clickables(adapter, r0.handle)
    c1 = _clickables(adapter, r1.handle)
    assert g0["asin"].lower() in c0 or "next >" in c0, \
        f"session A lost its own results: {c0[:8]}"
    assert g1["asin"].lower() in c1 or "next >" in c1, \
        f"session B lost its own results: {c1[:8]}"

    # interleaved drives and buys, each scored against its own goal; scores
    # must equal the goals' solo baselines (value-level crosstalk check)
    assert _drive_to_item(adapter, r0.handle, g0)
    assert _drive_to_item(adapter, r1.handle, g1)
    b0 = _buy(adapter, r0.handle)
    b1 = _buy(adapter, r1.handle)
    assert b0.episode_finished and b1.episode_finished
    sc0 = asyncio.run(adapter.score(b0.sealed_submission))
    sc1 = asyncio.run(adapter.score(b1.sealed_submission))
    assert sc0.detail["session_id"] != sc1.detail["session_id"]

    base0, base1 = _solo_baseline(official_adapter, g0), \
        _solo_baseline(official_adapter, g1)
    assert sc0.official_score == base0, \
        f"crosstalk suspected: interleaved {sc0.official_score} vs solo {base0}"
    assert sc1.official_score == base1, \
        f"crosstalk suspected: interleaved {sc1.official_score} vs solo {base1}"


def _solo_baseline(official_adapter, goal):
    """Deterministic single-session score for a goal (own product, options
    selected when clickable)."""
    adapter = official_adapter
    # unique team per goal: reusing a team id across different instructions
    # trips the adapter's instruction-hash guard (by design)
    reset = asyncio.run(adapter.reset(
        _task_from_goal(goal), 0, "a0", f"solo-{goal['asin']}"))
    assert _drive_to_item(adapter, reset.handle, goal)
    r = _buy(adapter, reset.handle)
    return asyncio.run(adapter.score(r.sealed_submission)).official_score
