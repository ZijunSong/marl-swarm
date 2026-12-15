"""Collaboration-graph credit (spec §8.2-8.5), including the mandatory §8.4
propagate fixture: chain D1->D2->D3->Outcome with edges strength 1.0 and a
single seed (Outcome, 1.0) must give raw credit (0.128, 0.160, 0.400) and
centered residuals (-0.59375, -0.40625, 1.0) for equal token counts (D1 is
the ROOT decision: no parents, retains all arriving mass)."""

from pytest import approx

from marl.credit.anchors import compute_anchors, progress_anchors
from marl.credit.graph import (_add_edge, build_episode_graph,
                               CollaborationGraph, GraphNode)
from marl.credit.propagate import GraphCreditAssigner, propagate
from marl.training.advantages import combine_advantages, graph_residuals
from marl.types import DecisionKey

from helpers import make_episode_record, sealed


def _chain_graph(seed_value=1.0):
    topo = ["decision:D1", "decision:D2", "decision:D3", "outcome:T"]
    incoming = {
        "decision:D2": [("decision:D1", 1.0)],
        "decision:D3": [("decision:D2", 1.0)],
        "outcome:T": [("decision:D3", 1.0)],
    }
    seeds = [("outcome:T", seed_value)]
    decision_by_node = {f"decision:D{i}": DecisionKey(team_id="T",
                                                      decision_id=f"D{i}")
                        for i in (1, 2, 3)}
    return topo, incoming, seeds, decision_by_node


# ---------------------------------------------------------------------------
# MANDATORY spec fixture
# ---------------------------------------------------------------------------

def test_propagate_spec_fixture_raw_credit():
    raw = propagate(*_chain_graph())
    d1, d2, d3 = (DecisionKey("T", f"D{i}") for i in (1, 2, 3))
    assert raw[d3] == approx(0.400, abs=1e-9)   # 0.5 * (1.0 * 0.8)
    assert raw[d2] == approx(0.160, abs=1e-9)   # 0.5 * (0.8 * 0.5 * 0.8)
    assert raw[d1] == approx(0.128, abs=1e-9)   # root keeps 100% of 0.128


def test_propagate_spec_fixture_residuals():
    raw = propagate(*_chain_graph())
    d1, d2, d3 = (DecisionKey("T", f"D{i}") for i in (1, 2, 3))
    token_counts = {k: 100 for k in (d1, d2, d3)}       # equal tokens
    res = graph_residuals(raw, token_counts)
    assert res[d1] == approx(-0.59375, abs=1e-9)
    assert res[d2] == approx(-0.40625, abs=1e-9)
    assert res[d3] == approx(1.0, abs=1e-9)


def test_negative_terminal_anchor_flips_residual_signs():
    raw = propagate(*_chain_graph(seed_value=-1.0))
    d1, d2, d3 = (DecisionKey("T", f"D{i}") for i in (1, 2, 3))
    res = graph_residuals(raw, {k: 100 for k in (d1, d2, d3)})
    assert res[d1] == approx(0.59375, abs=1e-9)
    assert res[d2] == approx(0.40625, abs=1e-9)
    assert res[d3] == approx(-1.0, abs=1e-9)


def test_residuals_are_token_weighted_zero_sum():
    raw = propagate(*_chain_graph())
    d1, d2, d3 = (DecisionKey("T", f"D{i}") for i in (1, 2, 3))
    tokens = {d1: 10, d2: 30, d3: 60}
    res = graph_residuals(raw, tokens)
    weighted = sum(tokens[k] * res[k] for k in tokens)
    assert weighted == approx(0.0, abs=1e-9)


def test_residual_floor_and_eligibility():
    # s_g floor of 0.1 keeps tiny deviations bounded
    d1, d2 = DecisionKey("T", "D1"), DecisionKey("T", "D2")
    res = graph_residuals({d1: 1.0, d2: 1.0 + 1e-12}, {d1: 1, d2: 1})
    assert abs(res[d1]) <= 1e-9
    # decisions with zero tokens never enter C_g; <2 eligible -> empty
    assert graph_residuals({d1: 1.0}, {d1: 5}) == {}
    d3 = DecisionKey("T", "D3")
    # two eligible decisions (d3 has 0 tokens -> excluded): mu = 0.75,
    # max_dev = 0.25 -> s = 0.25, residuals +/-1.0 (spec line 202: |C_g| >= 2
    # computes residuals; d3 keeps no residual entry)
    res2 = graph_residuals({d1: 1.0, d2: 0.5, d3: 0.2},
                           {d1: 5, d2: 5, d3: 0})
    assert res2 == {d1: approx(1.0, abs=1e-9), d2: approx(-1.0, abs=1e-9)}
    assert d3 not in res2


def test_lambda_zero_equals_e2_team_advantage():
    assert combine_advantages(0.7, 42.0, 0.0) == 0.7
    assert combine_advantages(0.7, 42.0, 0.25) == approx(0.7 + 10.5)


# ---------------------------------------------------------------------------
# edge validation gate
# ---------------------------------------------------------------------------

def _graph_with_nodes():
    g = CollaborationGraph(team_id="T")
    g.nodes["decision:d1"] = GraphNode("decision:d1", "decision", "T", (1, 0))
    g.nodes["decision:d2"] = GraphNode("decision:d2", "decision", "T", (5, 0))
    g.nodes["decision:late"] = GraphNode("decision:late", "decision", "T", (9, 0))
    g.nodes["outcome:T"] = GraphNode("outcome:T", "outcome", "T", (99, 0))
    g.nodes["decision:other_team"] = GraphNode("decision:other_team",
                                               "decision", "U", (2, 0))
    return g


def test_edge_rejections_missing_future_cross_team():
    g = _graph_with_nodes()
    _add_edge(g, "decision:ghost", "outcome:T", 1.0, "uses")
    _add_edge(g, "outcome:T", "decision:ghost", 1.0, "uses")
    _add_edge(g, "decision:late", "decision:d1", 1.0, "uses")     # future ref
    _add_edge(g, "decision:other_team", "decision:d2", 1.0, "uses")
    reasons = [r["reason"] for r in g.rejected_edges]
    assert reasons.count("missing_node") == 2
    assert "future_reference" in reasons
    assert "cross_team_reference" in reasons
    assert g.edges == []
    # same-time and backwards references pass the gate
    _add_edge(g, "decision:d1", "decision:d2", 1.0, "uses")
    _add_edge(g, "decision:d2", "decision:d2", 0.5, "uses")
    assert len(g.edges) == 2


# ---------------------------------------------------------------------------
# graph construction from sealed journals
# ---------------------------------------------------------------------------

def _base_events():
    return [
        {"seq": 1, "subindex": 0, "kind": "episode_start", "actor_id": "system",
         "decision_id": None, "extra": {}},
        {"seq": 2, "subindex": 0, "kind": "generation_chunk", "actor_id": "alice",
         "decision_id": "d1", "extra": {}},
        {"seq": 3, "subindex": 0, "kind": "message_sent", "actor_id": "alice",
         "decision_id": "d1",
         "extra": {"payload": {"message_id": "m1", "content_ref": "c1",
                               "artifact_refs": [], "to": None, "text": "vals"}}},
        {"seq": 4, "subindex": 0, "kind": "message_delivered", "actor_id": "system",
         "decision_id": "d1",
         "extra": {"payload": {"to": "bob", "read": False, "message_id": "m1"}}},
        {"seq": 5, "subindex": 0, "kind": "generation_chunk", "actor_id": "bob",
         "decision_id": "d2", "extra": {}},
    ]


def _decisions(with_d3=False, d3_uses=(), d3_visible=()):
    rows = [
        {"decision_id": "d1", "actor_id": "alice", "role": "general",
         "span_ids": ["r1"], "kind": "message", "validated_uses": [],
         "applied_event_ids": [], "trainable_token_count": 10, "text": "m",
         "actor_slot": 0, "team_id": "T", "visible_refs": []},
        {"decision_id": "d2", "actor_id": "bob", "role": "general",
         "span_ids": ["r2"], "kind": "read_messages", "validated_uses": [],
         "applied_event_ids": [], "trainable_token_count": 8, "text": "r",
         "actor_slot": 1, "team_id": "T", "visible_refs": []},
    ]
    if with_d3:
        rows.append({"decision_id": "d3", "actor_id": "bob", "role": "general",
                     "span_ids": ["r3"], "kind": "work",
                     "validated_uses": list(d3_uses),
                     "applied_event_ids": [], "trainable_token_count": 6,
                     "text": "w", "actor_slot": 1, "team_id": "T",
                     "visible_refs": list(d3_visible)})
    return rows


def _record(decisions, events, submission=None, success=True):
    return make_episode_record(team_id="T", decisions=decisions, events=events,
                               submission=submission, success=success)


def test_unread_broadcast_creates_no_message_read_edges():
    record = _record(_decisions(), _base_events())
    graph = build_episode_graph(record)
    assert graph.edges, "decision->effect edges should exist"
    assert not [e for e in graph.edges if e.edge_type == "message_read"]


def test_delivered_and_read_message_anchors_the_consuming_decision():
    events = _base_events() + [
        {"seq": 6, "subindex": 0, "kind": "message_delivered", "actor_id": "bob",
         "decision_id": "d2",
         "extra": {"payload": {"read": True, "message_id": "m1",
                               "from": "alice", "text": "vals"}}},
        {"seq": 7, "subindex": 0, "kind": "generation_chunk", "actor_id": "bob",
         "decision_id": "d3", "extra": {}},
    ]
    record = _record(_decisions(with_d3=True), events)
    graph = build_episode_graph(record)
    reads = [e for e in graph.edges if e.edge_type == "message_read"]
    assert len(reads) == 1
    assert reads[0].src == "message:m1"
    assert reads[0].dst == "decision:d3"     # the decision that consumed it
    assert reads[0].cross_member and reads[0].sender == "alice"


def test_truncated_or_unseen_validated_uses_are_rejected():
    events = _base_events() + [
        {"seq": 6, "subindex": 0, "kind": "generation_chunk", "actor_id": "bob",
         "decision_id": "d3", "extra": {}},
    ]
    decisions = _decisions(with_d3=True, d3_uses=["T:art1"], d3_visible=[])
    record = _record(decisions, events)
    graph = build_episode_graph(record)
    assert graph.rejected_refs == [
        {"decision": "d3", "ref": "T:art1", "reason": "truncated_or_unseen"}]
    assert not [e for e in graph.edges if e.edge_type == "uses"]


def test_duplicate_progress_signatures_yield_single_anchor():
    events = _base_events() + [
        {"seq": 6, "subindex": 0, "kind": "tool_result", "actor_id": "bob",
         "decision_id": "d2",
         "extra": {"payload": {"tool": "probe", "progress_observation": {
             "semantic_key": "T:step", "phi_after": 0.5,
             "verified_by": "verifier_v1"}}}},
        {"seq": 7, "subindex": 0, "kind": "tool_result", "actor_id": "bob",
         "decision_id": "d2",
         "extra": {"payload": {"tool": "probe", "progress_observation": {
             "semantic_key": "T:step", "phi_after": 0.5,
             "verified_by": "verifier_v1"}}}},
    ]
    record = _record(_decisions(), events)
    graph = build_episode_graph(record)
    anchors = progress_anchors(record, graph)
    assert len(anchors) == 1
    # q_l = 0.5 * d_l / max(1, sum_j |d_j|): d = 0.5, sum = 0.5, max(1, .) = 1
    assert anchors[0].value == approx(0.25, abs=1e-12)
    # a genuine delta creates a second comparable anchor: 0.5 -> 0.9
    events[-1]["extra"]["payload"]["progress_observation"]["phi_after"] = 0.9
    record2 = _record(_decisions(), events)
    anchors2 = progress_anchors(record2, build_episode_graph(record2))
    assert len(anchors2) == 2
    # deltas 0.5 and 0.4, sum |d_j| = 0.9, max(1, .) = 1 -> no extra shrink
    assert anchors2[0].value == approx(0.25, abs=1e-12)
    assert anchors2[1].value == approx(0.20, abs=1e-12)
    assert [a.evidence["phi_after"] for a in anchors2] == [0.5, 0.9]


def test_terminal_anchor_clips_team_advantage():
    from marl.credit.anchors import terminal_anchor, clip_advantage
    record = _record(_decisions(), _base_events())
    a = terminal_anchor(record, 3.7, "outcome:T")
    assert a.value == 1.0
    assert clip_advantage(-9.0) == -1.0


def test_no_graph_credit_without_comparable_evidence():
    # no submission, no progress observations: outcome mass has nowhere to
    # flow, residuals stay empty and every decision keeps the pure team signal
    record = _record(_decisions(), _base_events())
    assigner = GraphCreditAssigner(lambda_graph=0.25)
    out = assigner.assign_episode(record, team_advantage=1.5)
    assert len(out) == 2
    for key, entry in out.items():
        assert entry["team"] == 1.5
        assert entry["graph"] == 0.0
    report = assigner.last_reports[-1]
    assert report["mode"] == "graph"
    assert report["credit_decisions"] == 0


def test_assign_protocol_broadcasts_team_signal_for_zero_token_decisions():
    decisions = _decisions()
    decisions[0]["trainable_token_count"] = 0
    record = _record(decisions, _base_events())
    assigner = GraphCreditAssigner(lambda_graph=0.25)
    out = assigner.assign_episode(record, team_advantage=-0.5)
    # zero-token decisions still receive the team signal (E2 semantics)
    zero = [k for k, e in out.items()
            if k.decision_id == "d1" and e["team"] == -0.5]
    assert len(zero) == 1
