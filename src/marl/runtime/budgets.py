"""Budget ledger (spec §4.2).

- Reserves tokens / tool requests / env ops / test execs at initiation and
  settles actual usage on return.
- One broadcast ``message`` is one model tool call; actual delivery count is
  logged separately.
- All generated tokens count: reasoning, tool arguments, messages, code and
  final answers.
- Fixed team budget B; E0 uses the whole B, a 3-person team caps each member at
  B/N; env operations and test executions are team-shared.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

from marl.types import BudgetSpec


@dataclass
class Reservation:
    kind: str                 # generate | tool_request | env_action | test_exec | final_answer
    reserved: int
    actual: int = -1
    settled: bool = False
    key: int = 0
    actor: str = ""
    detail: dict = field(default_factory=dict)


@dataclass
class BudgetUsage:
    generated_tokens: int = 0
    tool_requests: int = 0
    env_actions: int = 0
    test_execs: int = 0
    final_answers: int = 0
    message_deliveries: int = 0       # logged separately, not a tool call
    reserved_tokens_wasted: int = 0   # reserved but never settled (in-flight at end)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class BudgetExhausted(Exception):
    pass


class BudgetLedger:
    def __init__(self, spec: BudgetSpec, team_size: int):
        self.spec = spec
        self.team_size = team_size
        self.per_actor_tokens = spec.per_actor(team_size)
        self.usage = BudgetUsage()
        self._per_actor_tokens: dict = {}
        self._counter = itertools.count(1)
        self._open: dict = {}

    # -- reservations -------------------------------------------------------
    def reserve_generation(self, actor: str, max_new_tokens: int,
                           final_answer: bool = False) -> Reservation:
        """Reserve for a generation request at initiation (spec §4.2)."""
        kind = "final_answer" if final_answer else "generate"
        if kind == "generate":
            if self.usage.generated_tokens + max_new_tokens > self.spec.team_token_budget:
                raise BudgetExhausted("team token budget exhausted")
            if self._actor_tokens(actor) + max_new_tokens > self.per_actor_tokens:
                raise BudgetExhausted("actor token budget exhausted")
        else:
            if self.usage.final_answers >= self.team_size:
                raise BudgetExhausted("final answer quota exhausted")
            if self.usage.generated_tokens + max_new_tokens > self.spec.team_token_budget:
                raise BudgetExhausted("team token budget exhausted")
        res = Reservation(kind=kind, reserved=max_new_tokens, actor=actor,
                          key=next(self._counter))
        self._open[res.key] = res
        return res

    def reserve_tool_request(self, actor: str) -> Reservation:
        if self.usage.tool_requests >= self.spec.max_tool_requests:
            raise BudgetExhausted("team tool request budget exhausted")
        res = Reservation(kind="tool_request", reserved=1, actor=actor,
                          key=next(self._counter))
        self._open[res.key] = res
        return res

    def reserve_env_action(self, actor: str) -> Reservation:
        if self.usage.env_actions >= self.spec.team_env_action_budget:
            raise BudgetExhausted("team env action budget exhausted")
        res = Reservation(kind="env_action", reserved=1, actor=actor,
                          key=next(self._counter))
        self._open[res.key] = res
        return res

    def reserve_test_exec(self, actor: str) -> Reservation:
        cap = self.spec.team_test_exec_budget
        if cap is not None and self.usage.test_execs >= cap:
            raise BudgetExhausted("team test execution budget exhausted")
        res = Reservation(kind="test_exec", reserved=1, actor=actor,
                          key=next(self._counter))
        self._open[res.key] = res
        return res

    # -- settlement ---------------------------------------------------------
    def settle(self, reservation: Reservation, actual: Optional[int] = None,
               deliveries: int = 0, env_actions: int = 0,
               test_execs: int = 0, final_answers: int = 0) -> None:
        """Settle actual usage on return (spec §4.2)."""
        if reservation.settled:
            return                      # idempotent: settle-once
        reservation.settled = True
        reservation.actual = actual if actual is not None else reservation.reserved
        if reservation.kind in ("generate", "final_answer"):
            self.usage.generated_tokens += max(0, reservation.actual)
            self._per_actor_tokens[reservation.actor] = (
                self._actor_tokens(reservation.actor) + max(0, reservation.actual))
            if reservation.kind == "final_answer":
                self.usage.final_answers += 1
        elif reservation.kind == "tool_request":
            self.usage.tool_requests += 1
            # a broadcast is one tool call; deliveries logged separately
            self.usage.message_deliveries += deliveries
        elif reservation.kind == "env_action":
            self.usage.env_actions += 1
        elif reservation.kind == "test_exec":
            self.usage.test_execs += 1
        self._open.pop(reservation.key, None)

    def abandon_inflight(self) -> int:
        """Finalization: merge in-flight reservations as waste (spec §4.1 step 5
        — late results only write statistics)."""
        wasted = 0
        for res in list(self._open.values()):
            if res.kind in ("generate", "final_answer"):
                wasted += res.reserved
            res.settled = True
        self.usage.reserved_tokens_wasted = wasted
        self._open.clear()
        return wasted

    # -- queries ------------------------------------------------------------
    def team_tokens_left(self) -> int:
        return self.spec.team_token_budget - self.usage.generated_tokens

    def actor_tokens_left(self, actor: str) -> int:
        return self.per_actor_tokens - self._actor_tokens(actor)

    def can_afford_generation(self, actor: str, max_new_tokens: int,
                              final_answer: bool = False) -> bool:
        try:
            res = self.reserve_generation(actor, max_new_tokens, final_answer=final_answer)
        except BudgetExhausted:
            return False
        self._open.pop(res.key, None)   # roll back the probe reservation
        return True

    def can_afford(self, kind: str, actor: str = "") -> bool:
        try:
            if kind == "tool_request":
                res = self.reserve_tool_request(actor)
            elif kind == "env_action":
                res = self.reserve_env_action(actor)
            elif kind == "test_exec":
                res = self.reserve_test_exec(actor)
            else:
                return True
        except BudgetExhausted:
            return False
        self._open.pop(res.key, None)
        return True

    def _actor_tokens(self, actor: str) -> int:
        return self._per_actor_tokens.get(actor, 0)

    def as_dict(self) -> dict:
        out = self.usage.as_dict()
        out["per_actor_tokens"] = dict(self._per_actor_tokens)
        out["spec"] = {
            "team_token_budget": self.spec.team_token_budget,
            "per_actor_token_budget": self.per_actor_tokens,
            "max_tool_requests": self.spec.max_tool_requests,
            "team_env_action_budget": self.spec.team_env_action_budget,
            "team_test_exec_budget": self.spec.team_test_exec_budget,
            "final_answer_reserve": self.spec.final_answer_reserve,
        }
        return out
