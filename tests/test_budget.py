"""Budget ledger semantics (spec §4.2): reserve/settle, caps, broadcast
accounting, final-answer quota, in-flight waste, can_afford rollback."""

import pytest

from marl.runtime.budgets import BudgetExhausted, BudgetLedger
from marl.types import BudgetSpec


def test_reserve_settle_idempotent():
    ledger = BudgetLedger(BudgetSpec(team_token_budget=1000), team_size=2)
    res = ledger.reserve_generation("a", 40)
    ledger.settle(res, actual=30)
    ledger.settle(res, actual=30)          # second settle must be a no-op
    assert ledger.usage.generated_tokens == 30
    assert ledger._actor_tokens("a") == 30


def test_per_actor_cap_is_team_budget_over_n():
    spec = BudgetSpec(team_token_budget=100)     # per actor = 100/4 = 25
    ledger = BudgetLedger(spec, team_size=4)
    res = ledger.reserve_generation("a", 20)
    ledger.settle(res, actual=20)
    with pytest.raises(BudgetExhausted):
        ledger.reserve_generation("a", 20)       # 20+20 > 25
    # another actor is unaffected (cap is per member, budget is shared);
    # b's reservation stays open so it is not settled into usage yet
    ledger.reserve_generation("b", 20)
    assert ledger.team_tokens_left() == 80       # only settled tokens count


def test_team_budget_cap_shared_across_actors():
    ledger = BudgetLedger(BudgetSpec(team_token_budget=100), team_size=2)
    for name in ("a", "b"):
        res = ledger.reserve_generation(name, 40)   # 40 <= per-actor 50
        ledger.settle(res, actual=40)
    with pytest.raises(BudgetExhausted):
        ledger.reserve_generation("c", 40)          # 80+40 > 100 team cap


def test_broadcast_is_one_tool_call_deliveries_logged_separately():
    ledger = BudgetLedger(BudgetSpec(), team_size=3)
    res = ledger.reserve_tool_request("a")
    ledger.settle(res, deliveries=2)             # broadcast to 2 teammates
    assert ledger.usage.tool_requests == 1
    assert ledger.usage.message_deliveries == 2


def test_env_and_test_exec_are_team_shared():
    ledger = BudgetLedger(BudgetSpec(team_env_action_budget=2,
                                     team_test_exec_budget=1), team_size=3)
    assert ledger.can_afford("env_action", "a")   # probe does not consume
    assert ledger.usage.env_actions == 0
    ledger.settle(ledger.reserve_env_action("b"), env_actions=1)
    ledger.settle(ledger.reserve_env_action("c"), env_actions=1)
    with pytest.raises(BudgetExhausted):
        ledger.reserve_env_action("a")            # team-shared cap reached
    res = ledger.reserve_test_exec("a")
    ledger.settle(res, test_execs=1)
    assert not ledger.can_afford("test_exec", "b")


def test_final_answer_quota_equals_team_size():
    ledger = BudgetLedger(BudgetSpec(), team_size=2)
    for name in ("a", "b"):
        res = ledger.reserve_generation(name, 32, final_answer=True)
        ledger.settle(res, actual=10)
    assert ledger.usage.final_answers == 2
    with pytest.raises(BudgetExhausted):
        ledger.reserve_generation("a", 32, final_answer=True)


def test_tool_request_cap():
    ledger = BudgetLedger(BudgetSpec(max_tool_requests=2), team_size=2)
    ledger.settle(ledger.reserve_tool_request("a"))
    ledger.settle(ledger.reserve_tool_request("b"))
    with pytest.raises(BudgetExhausted):
        ledger.reserve_tool_request("a")


def test_abandon_inflight_marks_open_reservations_as_waste():
    ledger = BudgetLedger(BudgetSpec(team_token_budget=1000), team_size=2)
    gen = ledger.reserve_generation("a", 50)     # in-flight at finalization
    tool = ledger.reserve_tool_request("b")
    wasted = ledger.abandon_inflight()
    assert wasted == 50                          # only reserved tokens count
    assert gen.settled and tool.settled
    assert ledger.usage.reserved_tokens_wasted == 50
    assert ledger.usage.generated_tokens == 0    # never settled -> never counted


def test_can_afford_probes_do_not_consume():
    ledger = BudgetLedger(BudgetSpec(team_token_budget=100), team_size=2)
    assert ledger.can_afford_generation("a", 40)   # <= per-actor 50
    assert ledger.usage.generated_tokens == 0
    assert ledger._open == {}
    assert ledger.can_afford_generation("a", 40)   # repeat probe still fine
    assert ledger.team_tokens_left() == 100
    ledger.settle(ledger.reserve_generation("a", 40), actual=40)
    ledger.settle(ledger.reserve_generation("b", 45), actual=45)
    assert ledger.team_tokens_left() == 15
    # exhausted probes return False without raising or consuming
    assert not ledger.can_afford_generation("a", 20)   # per-actor 40+20 > 50
    assert not ledger.can_afford_generation("b", 20)   # team 85+20 > 100
    assert ledger.team_tokens_left() == 15
    assert ledger.usage.generated_tokens == 85
