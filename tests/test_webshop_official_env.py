"""Official WebShop branch of the WebShop adapter (Phase 2 WS-A.3):
deterministic goal lookup (frozen asset -> official library), per-episode
env on a shared runtime, official reward capture at buy, grader identity
separation, serial purchase lock, shared-server cleanup.  Runs on any dev
machine: the runtime takes stub server/env_cls injection through the same
seam the production path uses for the real SimServer."""

import asyncio

import pytest

from marl.envs.base import EnvAction, ErrorClass
from marl.envs.webshop import (OFFICIAL_GRADER_VERSION, OfficialWebShopRuntime,
                               WebShopAdapter, attach_official_env,
                               normalize_instruction, official_goal_key)
from marl.types import TaskSpec

# library-style goal entries (asin + instruction) — first two share an asin,
# mirroring the real library's duplicate (asin, instruction) collisions whose
# options never differ (verified 2026-12-14, 0/10587 train-slice misses)
GOAL_INSTR = ("i am looking for a glitters nail polish. also, choose the "
              "04# color.")
FROZEN_INSTR = ("i am looking for a glitters nail polish. also, choose the "
                "04# color, and price lower than 40.00 dollars")
LIBRARY = [
    {"asin": "B09QKP7XQL",
     "instruction": "i'm looking for a blue wireless bluetooth headphones."},
    {"asin": "B09P1QKG2T", "instruction": GOAL_INSTR},
    {"asin": "B09P1QKG2T",
     "instruction": "i need a 05# nail powder pen for nail art."},
]


class StubServer:
    def __init__(self, goals):
        self.goals = goals
        self.user_sessions = {}


class StubEnv:
    """Mimics the official WebAgentTextEnv surface the adapter touches:
    server= / session_prefix kwargs, constructor trailing reset(), gym step
    returning (obs, reward, done, info) with the official reward on buy,
    dict-shaped get_available_actions with lowercased clickables."""

    def __init__(self, server=None, session_prefix=None, **kwargs):
        self.server = server
        self.session_prefix = session_prefix
        self.session = None
        self.log = []
        self.reward = 1.0
        self._searched = False
        self._open_item = False
        self.reset()   # official constructor ends with a throwaway reset

    def reset(self, session=None, instruction_text=None):
        if session is None:   # constructor throwaway: random-string session
            self.session = f"{self.session_prefix or ''}throwaway"
            return "throwaway page", None
        key = f"{self.session_prefix or ''}{session}"
        self.session = key
        self.server.user_sessions[key] = {"goal": self.server.goals[session]}
        self._searched = False
        self._open_item = False
        return ("WebShop\nInstruction: [goal] \n[button search]", None)

    def step(self, action):
        self.log.append(action)
        if action.startswith("search["):
            self._searched = True
            return "results page", 0.0, False, {}
        if action.startswith("click[b0"):
            self._open_item = True
            return "item page", 0.0, False, {}
        if action.startswith("click[buy"):
            return "purchase recorded", self.reward, True, {}
        return "obs", 0.0, False, {}

    def get_available_actions(self):
        if self._open_item:
            return {"has_search_bar": False,
                    "clickables": ["back to search", "buy now", "color: 04#"]}
        if self._searched:
            return {"has_search_bar": False,
                    "clickables": ["b09p1qkg2t", "b0fffffffff", "next >"]}
        return {"has_search_bar": True, "clickables": []}


def make_runtime(**kw):
    return OfficialWebShopRuntime("stub-root", env_cls=StubEnv,
                                  server=StubServer([dict(g) for g in LIBRARY]),
                                  **kw)


def make_adapter(**kw):
    adapter = WebShopAdapter(catalog=[])
    assert attach_official_env(adapter, "stub-root", runtime=make_runtime(**kw))
    return adapter


def _task(instr=FROZEN_INSTR, asin="B09P1QKG2T"):
    goal = {"goal_id": f"official-00001-{asin}", "instruction": instr,
            "official_goal_index": 1, "asin": asin}
    return TaskSpec(task_id=goal["goal_id"], domain="webshop", split="train",
                    source_revision="rev",
                    evaluator_revision=OFFICIAL_GRADER_VERSION,
                    public_input={"instruction": instr},
                    private_eval_ref="webshop:official_goal:1",
                    extra={"goal": goal})


def _act(name, **arguments):
    return EnvAction(tool_name=name, arguments=arguments, actor="a",
                     actor_slot=0)


# ---------------------------------------------------------------------------
# goal lookup
# ---------------------------------------------------------------------------

def test_official_goal_lookup_frozen_tail_and_punctuation():
    rt = make_runtime()
    assert rt.goal_position(_task().extra["goal"]) == 1
    # curly quotes / space-before-punctuation / no trailing period variants
    # all collapse onto the same library goal
    variant = dict(_task().extra["goal"])
    variant["instruction"] = "i am looking for a glitters nail polish. also , choose the 04# color , and price lower than 40.00 dollars"
    assert rt.goal_position(variant) == 1


def test_official_goal_lookup_fails_loud():
    rt = make_runtime()
    with pytest.raises(RuntimeError, match="no asin"):
        rt.goal_position({"instruction": FROZEN_INSTR})
    with pytest.raises(RuntimeError, match="not in official library"):
        rt.goal_position({"asin": "B000000000", "instruction": FROZEN_INSTR})
    with pytest.raises(RuntimeError, match="not in official library"):
        rt.goal_position({"asin": "B09P1QKG2T",
                          "instruction": "completely unknown instruction text"})


def test_official_goal_key_strips_price_tail():
    # asin is preserved verbatim; only the instruction text is normalized
    assert official_goal_key("B09P1QKG2T", FROZEN_INSTR) == \
        ("B09P1QKG2T", normalize_instruction(GOAL_INSTR))
    # instruction without a price tail passes through untouched
    assert official_goal_key("B09P1QKG2T", GOAL_INSTR) == \
        ("B09P1QKG2T", normalize_instruction(GOAL_INSTR))


# ---------------------------------------------------------------------------
# attach + grader identity
# ---------------------------------------------------------------------------

def test_attach_official_env_flips_grader_identity():
    adapter = WebShopAdapter(catalog=[])
    assert adapter.grader_version == "webshop-fixture-grader-v1"
    assert attach_official_env(adapter, "stub-root", runtime=make_runtime())
    assert adapter.grader_version == OFFICIAL_GRADER_VERSION


def test_attach_official_env_unavailable_returns_false():
    # no official stack on this machine + no injected runtime -> fixture stays
    adapter = WebShopAdapter(catalog=[])
    assert attach_official_env(adapter, "/nonexistent-webshop-root") is False
    assert adapter.grader_version == "webshop-fixture-grader-v1"


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------

def test_official_positive_trajectory_official_reward():
    adapter = make_adapter()
    reset = asyncio.run(adapter.reset(_task(), 0, "a0", "team-x"))
    assert reset.handle.env_id.endswith("-ws-official")
    assert "Instruction" in reset.observation
    assert reset.env_version == "wsoff@0000"

    r = asyncio.run(adapter.step(reset.handle, _act("search", query="nail polish")))
    assert r.ok and r.env_version == "wsoff@0001"
    actions = adapter.get_available_actions(reset.handle)
    assert "click[b09p1qkg2t]" in actions
    assert all(a.startswith(("search[", "click[")) for a in actions)

    r = asyncio.run(adapter.step(reset.handle, _act("click", button="B09P1QKG2T")))
    assert r.ok   # agent-facing casing is lowercased into click[...] for the env

    r = asyncio.run(adapter.step(reset.handle, _act("click", button="Buy Now")))
    assert r.ok and r.episode_finished
    assert r.sealed_submission is not None
    assert r.sealed_submission.kind == "purchase"

    score = asyncio.run(adapter.score(r.sealed_submission))
    assert score.official_score == 1.0 and score.success
    assert score.grader_version == OFFICIAL_GRADER_VERSION
    assert score.detail["official_reward"] == 1.0


def test_official_negative_trajectory_low_reward():
    adapter = make_adapter()
    rt = adapter._official_runtime
    reset = asyncio.run(adapter.reset(_task(), 0, "a0", "team-y"))
    env = adapter._sessions[("team-y", 0)]["env"]
    env.reward = 0.25   # stub: bought a wrong product
    assert rt is not None
    asyncio.run(adapter.step(reset.handle, _act("search", query="anything")))
    r = asyncio.run(adapter.step(reset.handle, _act("click", button="buy now")))
    assert r.episode_finished
    score = asyncio.run(adapter.score(r.sealed_submission))
    assert score.official_score == 0.25 and not score.success


def test_official_steps_after_finish_rejected():
    adapter = make_adapter()
    reset = asyncio.run(adapter.reset(_task(), 0, "a0", "team-z"))
    asyncio.run(adapter.step(reset.handle, _act("search", query="q")))
    asyncio.run(adapter.step(reset.handle, _act("click", button="buy now")))
    r = asyncio.run(adapter.step(reset.handle, _act("search", query="q")))
    assert not r.ok and r.error_class == ErrorClass.INVALID_ACTION


def test_official_unknown_tool_rejected():
    adapter = make_adapter()
    reset = asyncio.run(adapter.reset(_task(), 0, "a0", "team-u"))
    r = asyncio.run(adapter.step(reset.handle, _act("grep", pattern="x")))
    assert not r.ok and r.error_class == ErrorClass.INVALID_ACTION


# ---------------------------------------------------------------------------
# session isolation / locks / guards
# ---------------------------------------------------------------------------

def test_official_session_ids_unique_across_episodes_same_goal():
    adapter = make_adapter()
    reset1 = asyncio.run(adapter.reset(_task(), 0, "a0", "team-w"))
    sid1 = adapter._sessions[("team-w", 0)]["session_id"]
    asyncio.run(adapter.close(reset1.handle))
    reset2 = asyncio.run(adapter.reset(_task(), 0, "a0", "team-w"))
    sid2 = adapter._sessions[("team-w", 0)]["session_id"]
    assert sid1 != sid2   # episode counter in the prefix: no stale reuse
    # second episode can buy again on the shared runtime
    asyncio.run(adapter.step(reset2.handle, _act("search", query="q")))
    r = asyncio.run(adapter.step(reset2.handle, _act("click", button="buy now")))
    assert r.episode_finished
    score = asyncio.run(adapter.score(r.sealed_submission))
    assert score.official_score == 1.0


def test_official_serial_purchase_lock_across_members():
    adapter = make_adapter()
    reset0 = asyncio.run(adapter.reset(_task(), 0, "a0", "team-m"))
    reset1 = asyncio.run(adapter.reset(_task(), 1, "a1", "team-m"))
    for h in (reset0.handle, reset1.handle):
        asyncio.run(adapter.step(h, _act("search", query="q")))
    asyncio.run(adapter.step(reset0.handle, _act("click", button="buy now")))
    r = asyncio.run(adapter.step(reset1.handle, _act("click", button="buy now")))
    assert not r.ok and r.error_class == ErrorClass.INVALID_ACTION
    assert "serial purchase lock" in r.observation


def test_official_instruction_hash_guard_still_enforced():
    adapter = make_adapter()
    asyncio.run(adapter.reset(_task(), 0, "a0", "team-g"))
    other = _task(instr="i want a totally different product, and price lower than 5.00 dollars",
                  asin="B09QKP7XQL")
    bad = asyncio.run(adapter.reset(other, 0, "a0", "team-g"))
    assert "instruction hash mismatch" in bad.observation


def test_official_close_cleans_shared_server_sessions():
    adapter = make_adapter()
    reset = asyncio.run(adapter.reset(_task(), 0, "a0", "team-c"))
    sid = adapter._sessions[("team-c", 0)]["session_id"]
    server = adapter._official_runtime.server
    assert sid in server.user_sessions
    asyncio.run(adapter.close(reset.handle))
    assert sid not in server.user_sessions
    assert ("team-c", 0) not in adapter._sessions
