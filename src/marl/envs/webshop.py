"""WebShop adapter (spec §6).

Fixture mode: a self-contained read-only catalog with sessions implementing
``search`` / ``click`` / item pages / option selection / ``buy_now`` with the
official interaction *protocol* (page + state-version validated purchase,
serial lock on the single buy, per-member ``session_prefix`` over the same
numeric goal id, instruction-hash check).  The official continuous reward is
attached when the upstream assets are staged: ``attach_official_env`` swaps
the fixture sessions for the official ``web_agent_text_env`` per session.
Fixture scoring: r = attribute_match_ratio * price_score (price ≤ goal cap),
success ⇔ r == 1.0 — documented fixture semantics, never used as a formal
metric substitute (CLAUDE.md: 评测遵循官方定义).
"""

from __future__ import annotations

import hashlib
import json
import os
import re

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, ResetResult,
                            ScoreResult, SealedSubmission, ToolResult)
from marl.types import TaskSpec

WEBSHOP_GRADER_VERSION = "webshop-fixture-grader-v1"
OFFICIAL_GRADER_VERSION = "webshop_official_reward_v1"
OFFICIAL_SHUFFLE_SEED = 233
# frozen asset appends ", and price lower than X dollars" to the library
# instruction (verified 0/10587 misses on the train slice, 2026-12-14)
OFFICIAL_PRICE_TAIL = re.compile(r", and price lower than [\d.]+\s*dollars\s*$",
                                 re.I)


def generate_catalog(n_items: int, seed: int) -> list:
    import random
    rng = random.Random(f"webshop-catalog:{seed}")
    categories = ["shoes", "shirts", "kitchen", "electronics", "toys"]
    colors = ["red", "blue", "black", "white", "green"]
    sizes = ["small", "medium", "large", "x-large"]
    items = []
    for i in range(n_items):
        items.append({
            "item_id": i,
            "title": f"{rng.choice(colors)} {rng.choice(categories)} item {i}",
            "category": rng.choice(categories),
            "options": {"color": rng.choice(colors), "size": rng.choice(sizes),
                        "material": rng.choice(["cotton", "leather", "synthetic"])},
            "price": round(rng.uniform(5.0, 120.0), 2),
            "description": f"item {i} in {categories[0]} catalog",
        })
    return items


def generate_goal(task_id: str, seed: int, catalog: list) -> dict:
    import random
    rng = random.Random(f"webshop-goal:{task_id}:{seed}")
    item = rng.choice(catalog)
    options = {k: v for k, v in item["options"].items()}
    price_cap = round(item["price"] + rng.uniform(0.0, 20.0), 2)
    color = options["color"]
    instruction = (f"I want to find a {color} {item['category']} "
                   f"under ${price_cap:.2f}.")
    return {
        "goal_id": abs(hash(f"{task_id}")) % 100000,
        "instruction": instruction,
        "target_options": options,
        "price_cap": price_cap,
        "target_item_id": item["item_id"],
    }


PRICE_RE = re.compile(r"(?:under|lower than|below|less than)\s*\$?([\d.]+)", re.I)


def parse_price_cap(instruction: str):
    m = PRICE_RE.search(instruction)
    if not m:
        return None
    # trailing sentence punctuation must not poison the float ("$11.81." is a
    # price of 11.81 followed by a period, not a malformed number)
    return float(m.group(1).rstrip("."))


def normalize_instruction(text: str) -> str:
    """Canonical instruction text for goal lookup.  The frozen asset and the
    official library differ only in the appended price clause and punctuation
    details (curly quotes, space before punctuation, trailing period)."""
    s = str(text).lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s+([,.!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(".")


def official_goal_key(asin, instruction_text) -> tuple:
    """Lookup key into the official library: (asin, normalized base
    instruction with the frozen price clause stripped)."""
    base = OFFICIAL_PRICE_TAIL.sub("", str(instruction_text))
    return (asin, normalize_instruction(base))


class OfficialWebShopRuntime:
    """Per-process shared official WebShop runtime (WS-A.3).

    One SimServer per (items_file, num_products) — the index load dominates
    env creation (~8s for the 1k variant, GB-scale for the full index), so
    the server is created once and every episode binds a fresh
    ``WebAgentTextEnv`` to it via the official ``server=`` constructor
    parameter (per-episode env keeps the env's instance session context from
    crosstalk; the shared server keeps the index load out of the loop).

    Determinism: SimServer unconditionally shuffles its goal list at
    construction, so ``random.seed(OFFICIAL_SHUFFLE_SEED)`` is forced
    immediately before creation.  Goal selection: reset(session=<int>) picks
    ``goals[int]`` on the shuffled list; the int is resolved by looking the
    task's goal up in the library by (asin, normalized base instruction) —
    fail-loud on miss, never a random goal.  Session ids are made unique per
    episode via the episode counter in the session prefix while
    ``session_int`` only selects the goal (SimServer keys user_sessions by
    the prefixed string, so goal reuse across episodes cannot inherit stale
    state).

    The official stack is imported lazily inside methods: this module imports
    clean on machines without the webshop deps; unit tests inject a stub
    ``server``/``env_cls`` instead.
    """

    _cache: dict = {}

    def __init__(self, webshop_root: str = "", items_file=None,
                 num_products=None, human_goals=True, env_cls=None,
                 server=None):
        self.webshop_root = webshop_root
        if items_file is None:
            # full variant (official_items_file unset): default to the
            # official full products file — load_products loads
            # items_human_ins.json from the same dir when human_goals=True
            items_file = os.path.join(webshop_root, "data",
                                      "items_shuffle.json")
        self.items_file = items_file
        self.num_products = num_products
        self.human_goals = human_goals
        self._env_cls = env_cls
        self._server = server
        self._lib_index = None   # (asin, norm base instr) -> position in goals
        self._ep_counter = 0

    @classmethod
    def get(cls, webshop_root, items_file=None, num_products=None,
            human_goals=True):
        """Shared per-process instance (one index load per configuration)."""
        key = (webshop_root, items_file, num_products, human_goals)
        inst = cls._cache.get(key)
        if inst is None:
            inst = cls(webshop_root, items_file=items_file,
                       num_products=num_products, human_goals=human_goals)
            cls._cache[key] = inst
        return inst

    @property
    def env_cls(self):
        if self._env_cls is None:
            from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
            self._env_cls = WebAgentTextEnv
        return self._env_cls

    @property
    def server(self):
        if self._server is None:
            import random
            random.seed(OFFICIAL_SHUFFLE_SEED)
            from web_agent_site.envs.web_agent_text_env import SimServer
            self._server = SimServer(
                "http://127.0.0.1:3000", self.items_file, None, -1,
                self.num_products, self.human_goals, False)
        return self._server

    def _build_index(self):
        idx = {}
        for pos, g in enumerate(self.server.goals):
            # official goal dicts carry instruction_text (goal.py converts
            # the library's "instruction" field AND appends the price clause
            # — same shape as the frozen asset, so both sides strip it)
            instr = g.get("instruction_text", g.get("instruction", ""))
            # duplicate (asin, base-instruction) keys hold reward-equivalent
            # goals (verified: differing options never collide) — first wins
            key = official_goal_key(g.get("asin"), instr)
            idx.setdefault(key, pos)
        self._lib_index = idx

    def goal_position(self, goal: dict) -> int:
        if self._lib_index is None:
            self._build_index()
        asin = goal.get("asin")
        if asin is None:
            raise RuntimeError(
                "official webshop: task goal has no asin — deterministic "
                "goal lookup requires it (fail-loud, refusing random goal)")
        pos = self._lib_index.get(official_goal_key(asin, goal["instruction"]))
        if pos is None:
            raise RuntimeError(
                "official webshop: goal not in official library "
                f"(asin={asin}, instruction={str(goal['instruction'])[:80]!r}) "
                "— fail-loud, refusing random goal")
        return pos

    def new_episode(self, session_prefix: str, goal: dict):
        """Fresh per-episode env bound to the shared server, reset onto the
        task's goal.  Returns (env, initial_observation)."""
        pos = self.goal_position(goal)
        self._ep_counter += 1
        prefix = f"{session_prefix}-e{self._ep_counter}-"
        env = self.env_cls(
            observation_mode="text", file_path=self.items_file,
            num_products=self.num_products, human_goals=self.human_goals,
            show_attrs=False, server=self.server, session_prefix=prefix)
        obs, _info = env.reset(session=pos)
        return env, obs


class WebShopAdapter:
    """One adapter instance serves one group; sessions are per member."""

    def __init__(self, catalog: list, harsh_reward: bool = False,
                 grader_version: str = WEBSHOP_GRADER_VERSION,
                 enable_shortcuts: bool = False):
        self.catalog = catalog
        self.catalog_version = "sha256:" + hashlib.sha256(
            json.dumps(catalog, sort_keys=True).encode()).hexdigest()[:16]
        self.harsh_reward = harsh_reward
        self.grader_version = grader_version
        self.enable_shortcuts = enable_shortcuts   # first version: off (spec §6)
        self._sessions: dict = {}
        self._goals: dict = {}         # team_id -> goal dict
        self._buyer: dict = {}         # team_id -> session key that bought
        self._instructions: dict = {}
        self._official_runtime = None  # set by attach_official_env

    # -- lifecycle -----------------------------------------------------------
    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        # hash the goal THIS task declares; a team may never see two different
        # instructions across its sessions (instruction-hash guard, spec §6)
        new_goal = task.extra["goal"]
        instr_hash = hashlib.sha256(new_goal["instruction"].encode()).hexdigest()[:16]
        stored_hash = self._instructions.get(team_id)
        if stored_hash is not None and stored_hash != instr_hash:
            return ResetResult(
                handle=EnvHandle(env_id=f"{team_id}-a{actor_slot}-ws-bad",
                                 team_id=team_id, actor_slot=actor_slot,
                                 adapter_name="webshop"),
                observation="instruction hash mismatch across sessions",
                env_version="v0")
        goal = self._goals.get(team_id)
        if goal is None:
            goal = new_goal
            self._goals[team_id] = goal
        self._instructions[team_id] = instr_hash
        if self._official_runtime is not None:
            return self._official_reset(team_id, actor_slot, goal)
        session_key = (team_id, actor_slot)
        session = {
            "session_prefix": f"{team_id}-a{actor_slot}",
            "goal_id": goal["goal_id"],
            "page": "search",          # search | results | item
            "query": None, "results": [], "current_item": None,
            "selected_options": {}, "purchased": False,
            "instruction": goal["instruction"],
        }
        self._sessions[session_key] = session
        observation = (f"Instruction: {goal['instruction']}\n"
                       f"WebShop [search page]. Type search[query] to begin.")
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-ws",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="webshop")
        return ResetResult(handle=handle, observation=observation, env_version="v0")

    # -- official branch (WS-A.3) ---------------------------------------------
    def _official_reset(self, team_id, actor_slot, goal):
        """Per-episode official env on the shared runtime.  Goal selection is
        deterministic (instruction lookup, fail-loud); the observation is the
        official page text (already carries the Instruction header)."""
        rt = self._official_runtime
        env, obs = rt.new_episode(f"{team_id}-a{actor_slot}", goal)
        session = {
            "official": True,
            "session_prefix": f"{team_id}-a{actor_slot}",
            "env": env,
            "session_id": env.session,
            "goal_id": goal["goal_id"],
            "instruction": goal["instruction"],
            "official_reward": None,
            "finished": False,
            "steps": 0,
        }
        self._sessions[(team_id, actor_slot)] = session
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-ws-official",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="webshop")
        return ResetResult(handle=handle, observation=str(obs),
                           env_version=self._official_version(session))

    @staticmethod
    def _official_version(session) -> str:
        return f"wsoff@{session['steps']:04d}"

    def _official_step(self, env: EnvHandle, session, action: EnvAction) -> ToolResult:
        before = self._official_version(session)
        if session["finished"]:
            return ToolResult(ok=False, observation="episode already finished",
                              env_version=before, env_version_before=before,
                              error_class=ErrorClass.INVALID_ACTION)
        if action.tool_name == "search":
            query = str(action.arguments.get("query", ""))
            official_action = f"search[{query}]"
        elif action.tool_name == "click":
            button = str(action.arguments.get("button", "")).strip()
            # official text_to_clickable keys are lowercased; the serial
            # purchase lock mirrors the fixture semantics (one buy per team)
            if "buy" in button.lower() and self._buyer.get(env.team_id) not in (
                    None, (env.team_id, env.actor_slot)):
                return ToolResult(
                    ok=False,
                    observation="another member already purchased "
                                "(serial purchase lock)",
                    env_version=before, env_version_before=before,
                    error_class=ErrorClass.INVALID_ACTION)
            official_action = f"click[{button.lower()}]"
        else:
            return ToolResult(ok=False,
                              observation=f"unknown tool {action.tool_name}",
                              env_version=before, env_version_before=before,
                              error_class=ErrorClass.INVALID_ACTION)
        # official gym step: reward is 0.0 on every non-buy step and the
        # official score on the buy step (done=True)
        obs, reward, done, _info = session["env"].step(official_action)
        session["steps"] += 1
        after = self._official_version(session)
        if done:
            session["finished"] = True
            session["official_reward"] = float(reward)
            self._buyer[env.team_id] = (env.team_id, env.actor_slot)
            submission = SealedSubmission(
                submission_id=f"{env.team_id}-purchase",
                team_id=env.team_id, actor_slot=env.actor_slot, kind="purchase",
                payload_ref="sha256:" + hashlib.sha256(json.dumps({
                    "session_id": session["session_id"],
                    "steps": session["steps"],
                    "instruction": session["instruction"],
                }, sort_keys=True).encode()).hexdigest()[:16],
                env_version=after, seq=0,
                content={"official_reward": float(reward),
                         "session_id": session["session_id"]})
            return ToolResult(ok=True, observation=str(obs),
                              env_version=after, env_version_before=before,
                              sealed_submission=submission,
                              episode_finished=True)
        return ToolResult(ok=True, observation=str(obs),
                          env_version=after, env_version_before=before,
                          read_refs=[f"session:{session['session_id']}"
                                     f"@{session['steps']}"])

    def _official_score(self, submission) -> ScoreResult:
        key = self._buyer.get(submission.team_id)
        session = self._sessions.get(key) if key else None
        if session is None or session.get("official_reward") is None:
            return ScoreResult(official_score=0.0, success=False,
                               status="no_official_reward",
                               grader_version=self.grader_version,
                               error_class=ErrorClass.NO_SUBMISSION)
        reward = float(session["official_reward"])
        return ScoreResult(
            official_score=round(reward, 4),
            success=reward >= 0.9999,
            status="scored",
            grader_version=self.grader_version,
            detail={"official_reward": reward,
                    "session_id": session["session_id"],
                    "goal_id": session["goal_id"]})

    def tool_specs(self) -> tuple:
        return (
            {"name": "search",
             "description": "Search the catalog with a text query.",
             "parameters": {"query": "string"}, "is_env_action": True},
            {"name": "click",
             "description": "Click a button shown by get_available_actions "
                            "(item, option value, or 'Buy Now').",
             "parameters": {"button": "string"}, "is_env_action": True},
        )

    # -- step ----------------------------------------------------------------
    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        session = self._sessions[(env.team_id, env.actor_slot)]
        if session.get("official"):
            return self._official_step(env, session, action)
        goal = self._goals[env.team_id]
        before = self._session_version(session)

        if action.tool_name == "search":
            query = str(action.arguments.get("query", "")).lower()
            session["page"] = "results"
            session["query"] = query
            # ranked hits: exact option/category/title matches outrank weak
            # substring matches; every hit is reachable (fixture catalogs are
            # small; no pagination — matches the tests' reachability contract)
            def _score(it):
                title = it["title"].lower()
                if title.startswith(query):
                    return 4
                if query == it["options"].get("color") or query == it["category"]:
                    return 3
                if query in title:
                    return 2
                if query in it["category"]:
                    return 1
                return 0
            hits = [it for it in self.catalog
                    if query and _score(it) > 0]
            if not hits:
                hits = sorted(self.catalog,
                              key=lambda it: abs(len(query) - len(it["title"])))[:5]
            hits = sorted(hits, key=lambda it: (-_score(it), it["item_id"]))
            session["results"] = [it["item_id"] for it in hits]
            obs = "Top items:\n" + "\n".join(
                f"[{i}] {self.catalog[iid]['title']} ${self.catalog[iid]['price']:.2f}"
                for i, iid in enumerate(session["results"]))
            return ToolResult(ok=True, observation=obs,
                              env_version=self._session_version(session),
                              env_version_before=before,
                              read_refs=[f"state:results:{session['query']}"])

        if action.tool_name == "click":
            button = str(action.arguments.get("button", "")).strip()
            return self._click(env, session, goal, button, before)

        return ToolResult(ok=False, observation=f"unknown tool {action.tool_name}",
                          error_class=ErrorClass.INVALID_ACTION)

    def _click(self, env, session, goal, button, before) -> ToolResult:
        if session["purchased"]:
            return ToolResult(ok=False, observation="purchase already completed",
                              error_class=ErrorClass.INVALID_ACTION)

        if button.startswith("item[") or button.startswith("item "):
            idx_text = button[button.find("[") + 1:button.find("]")] \
                if "[" in button else button.split()[-1]
            try:
                i = int(idx_text)
                iid = session["results"][i]
            except (ValueError, IndexError):
                return ToolResult(ok=False, observation="invalid item button",
                                  error_class=ErrorClass.INVALID_ACTION)
            session["page"] = "item"
            session["current_item"] = iid
            item = self.catalog[iid]
            obs = (f"Item: {item['title']} ${item['price']:.2f}\n"
                   f"Options: {json.dumps(item['options'])}\n"
                   f"Selected: {json.dumps(session['selected_options'])}\n"
                   f"Available: click[color/size/material value] or click[Buy Now]")
            return ToolResult(ok=True, observation=obs,
                              env_version=self._session_version(session),
                              env_version_before=before,
                              read_refs=[f"item:{iid}"])

        if button.lower().startswith("buy"):
            # buy now: validate current page + state version, serial-lock the
            # single purchase, then execute the official step (spec §6)
            if session["page"] != "item" or session["current_item"] is None:
                return ToolResult(ok=False,
                                  observation="Buy Now requires an item page",
                                  error_class=ErrorClass.INVALID_ACTION)
            if self._buyer.get(env.team_id) not in (None, (env.team_id, env.actor_slot)):
                return ToolResult(ok=False,
                                  observation="another member already purchased "
                                              "(serial purchase lock)",
                                  error_class=ErrorClass.INVALID_ACTION)
            item = self.catalog[session["current_item"]]
            session["purchased"] = True
            self._buyer[env.team_id] = (env.team_id, env.actor_slot)
            submission = SealedSubmission(
                submission_id=f"{env.team_id}-purchase",
                team_id=env.team_id, actor_slot=env.actor_slot, kind="purchase",
                payload_ref="sha256:" + hashlib.sha256(json.dumps({
                    "item_id": item["item_id"],
                    "options": session["selected_options"],
                    "price": item["price"],
                }, sort_keys=True).encode()).hexdigest()[:16],
                env_version=self._session_version(session), seq=0,
                content={"item_id": item["item_id"],
                         "options": session["selected_options"],
                         "price": item["price"]})
            progress = self._constraint_progress(session, item, goal)
            return ToolResult(
                ok=True,
                observation=f"purchased {item['title']} for ${item['price']:.2f}",
                env_version=self._session_version(session),
                env_version_before=before,
                write_refs=[f"item:{item['item_id']}"],
                sealed_submission=submission,
                episode_finished=True,
                progress_observation=progress)

        # option selection: click[color red] / click[size large] ...
        matched = False
        item = self.catalog[session["current_item"]] \
            if session["current_item"] is not None else None
        if item is not None:
            for key, value in item["options"].items():
                if key in button.lower() or value in button.lower():
                    if f"{key} {value}" in button.lower() or value == button or key == button:
                        session["selected_options"][key] = value
                        matched = True
                        break
        if not matched:
            return ToolResult(ok=False,
                              observation=f"invalid option button: {button}. "
                                          f"Available: {json.dumps(item['options']) if item else 'open an item first'}",
                              error_class=ErrorClass.INVALID_ACTION)
        obs = (f"Selected: {json.dumps(session['selected_options'])}\n"
               f"Available: click[option value] or click[Buy Now]")
        return ToolResult(ok=True, observation=obs,
                          env_version=self._session_version(session),
                          env_version_before=before,
                          read_refs=[f"item:{item['item_id']}"])

    # -- scoring / anchors -----------------------------------------------------
    def _constraint_progress(self, session, item, goal):
        """Verified price/option progress vs parsed task constraints (spec §8.3).
        Unverifiable constraints are not scored (no fabricated anchors)."""
        caps = {}
        parsed_cap = parse_price_cap(goal["instruction"])
        checks = []
        if parsed_cap is not None:
            checks.append(("price_cap",
                           1.0 if item["price"] <= parsed_cap else 0.0))
        matched, total = 0, 0
        for key, value in goal["target_options"].items():
            total += 1
            if session["selected_options"].get(key) == value:
                matched += 1
        if total:
            checks.append(("option_match", matched / total))
        if not checks:
            return None
        return {
            "semantic_key": f"{session['session_prefix']}:purchase_constraints",
            "phi_after": sum(v for _, v in checks) / len(checks),
            "verified_by": "goal_constraint_parser",
            "detail": dict(checks),
        }

    async def score(self, submission) -> ScoreResult:
        if submission is None:
            return ScoreResult(official_score=0.0, success=False,
                               status="no_submission", grader_version=self.grader_version,
                               error_class=ErrorClass.NO_SUBMISSION)
        if self._official_runtime is not None:
            return self._official_score(submission)
        goal = self._goals[submission.team_id]
        item = self.catalog[submission.content["item_id"]]
        selected = submission.content.get("options", {})
        matched, total = 0, 0
        for key, value in goal["target_options"].items():
            total += 1
            if selected.get(key) == value:
                matched += 1
        att = matched / total if total else 0.0
        price_ok = item["price"] <= goal["price_cap"]
        reward = att * (1.0 if price_ok else 0.0)
        if self.harsh_reward:
            reward = 1.0 if reward == 1.0 else 0.0
        return ScoreResult(
            official_score=round(reward, 4),
            success=reward == 1.0,
            status="scored",
            grader_version=self.grader_version,
            detail={"attribute_score": att, "price_ok": price_ok,
                    "catalog_version": self.catalog_version})

    async def close(self, env: EnvHandle) -> None:
        session = self._sessions.pop((env.team_id, env.actor_slot), None)
        if session is not None and session.get("official") \
                and self._official_runtime is not None:
            # bound shared-server memory: drop this episode's user_session
            # (goal/page state); the reward already lives in the sealed score
            self._official_runtime.server.user_sessions.pop(
                session["session_id"], None)

    @staticmethod
    def _session_version(session) -> str:
        state = json.dumps({k: session[k] for k in
                            ("page", "query", "results", "current_item",
                             "selected_options", "purchased")}, sort_keys=True)
        return "ws@" + hashlib.sha256(state.encode()).hexdigest()[:12]

    def get_available_actions(self, env: EnvHandle) -> list:
        """Unified legal-action set from the official
        ``get_available_actions()`` protocol."""
        session = self._sessions[(env.team_id, env.actor_slot)]
        if session.get("official"):
            # official returns a dict {"has_search_bar": bool,
            # "clickables": [bare lowercase strings]}; actions are
            # constructed as click[value] at step time (probe b8/b9 evidence)
            acts = session["env"].get_available_actions()
            out = []
            if isinstance(acts, dict):
                if acts.get("has_search_bar"):
                    out.append("search[query]")
                out += [f"click[{c}]" for c in acts.get("clickables", [])]
            else:   # defensive: some builds return a plain action list
                out += [str(a) for a in acts]
            return out
        if session["page"] == "search":
            return ["search[query]"]
        if session["page"] == "results":
            return [f"item[{i}]" for i in range(len(session["results"]))]
        item = self.catalog[session["current_item"]]
        actions = [f"click[{k} {v}]" for k, v in item["options"].items()]
        actions.append("click[Buy Now]")
        return actions


def attach_official_env(adapter: WebShopAdapter, webshop_root: str,
                        runtime: "OfficialWebShopRuntime | None" = None,
                        items_file=None, num_products=None) -> bool:
    """Attach the shared official runtime when upstream assets are staged.
    Returns False (fixture stays) when the official env is not importable.
    Attaching flips the grader identity to ``webshop_official_reward_v1`` —
    fixture and official grader identities must never mix.  Tests inject a
    stub ``runtime`` to exercise the official branch without the official
    dependency stack."""
    if runtime is None:
        try:
            from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv  # noqa: F401
        except Exception:
            return False
        runtime = OfficialWebShopRuntime.get(
            webshop_root, items_file=items_file, num_products=num_products)
    adapter._official_runtime = runtime
    adapter.grader_version = OFFICIAL_GRADER_VERSION
    return True
