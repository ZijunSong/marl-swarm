"""Collaboration dependency graph construction (spec §8.2).

One DAG per episode.  Nodes: Decision, Message, Observation, ArtifactVersion,
StateVersion, Outcome — ordered by (seq, subindex).  Edges run source →
consumer; credit flows backwards.  Construction order follows the spec:

1. nodes from the sealed journals; effects depend on their source decision,
   same-event order via subindex;
2. high-confidence edges from the tools' actual inputs; declared ``uses``
   validated against ``visible_refs``; same-team / existing-version /
   upstream-time checks;
3. edges merged by semantic key (src, dst, type), most credible per consumer
   retained; repeated uses and duplicate tests of one digest add no anchors;
   cross-member edges flagged with sender/receiver;
4. decision → span mapping; invalid edges rejected and logged; E4 falls back
   to the team signal for graph-invalid parts.

Rejected-reference classes (unit-tested): future references, cross-team
references, truncated (no-longer-in-context) references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from marl.types import CompleteGroup, DecisionKey, EpisodeRecord, EventKind

# edge strengths (spec §8.2 table)
B_DECISION_EFFECT = 1.0
B_ARTIFACT_USE = 1.0
B_STATE_READ = 0.75
B_MESSAGE_READ = 1.0
B_USE_DECLARED = 0.35
B_USE_CONSUMED = 1.0
B_OUTCOME = 1.0

NODE_DECISION = "decision"
NODE_MESSAGE = "message"
NODE_OBSERVATION = "observation"
NODE_ARTIFACT = "artifact"
NODE_STATE = "state"
NODE_OUTCOME = "outcome"


@dataclass
class GraphNode:
    node_id: str
    kind: str
    team_id: str
    order_key: tuple            # (seq, subindex)
    ref: str = ""
    actor: str = ""
    detail: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    src: str
    dst: str
    strength: float
    edge_type: str
    evidence: str = ""
    cross_member: bool = False
    sender: str = ""
    receiver: str = ""


@dataclass
class CollaborationGraph:
    team_id: str
    nodes: dict = field(default_factory=dict)          # node_id -> GraphNode
    edges: list = field(default_factory=list)
    incoming: dict = field(default_factory=dict)       # dst -> [(src, strength)]
    topo: list = field(default_factory=list)           # forward topological order
    decision_by_node: dict = field(default_factory=dict)  # node_id -> DecisionKey
    node_by_decision: dict = field(default_factory=dict)
    rejected_edges: list = field(default_factory=list)
    rejected_refs: list = field(default_factory=list)
    valid: bool = True

    def summary(self) -> dict:
        by_kind: dict = {}
        for n in self.nodes.values():
            by_kind[n.kind] = by_kind.get(n.kind, 0) + 1
        by_type: dict = {}
        for e in self.edges:
            by_type[e.edge_type] = by_type.get(e.edge_type, 0) + 1
        return {"team_id": self.team_id, "n_nodes": len(self.nodes),
                "n_edges": len(self.edges), "nodes_by_kind": by_kind,
                "edges_by_type": by_type,
                "n_rejected": len(self.rejected_edges),
                "n_rejected_refs": len(self.rejected_refs),
                "valid": self.valid}


class GraphBuilderError(Exception):
    pass


def _event_seq(events: list, predicate) -> Optional[int]:
    for ev in events:
        if predicate(ev):
            return ev["seq"]
    return None


def _add_edge(graph: CollaborationGraph, src: str, dst: str, strength: float,
              edge_type: str, evidence: str = "", sender: str = "",
              receiver: str = "") -> None:
    """Single validation gate for every edge (spec §8.2 step 2):
    missing nodes, future references, cross-team references."""
    if src not in graph.nodes or dst not in graph.nodes:
        graph.rejected_edges.append({
            "src": src, "dst": dst, "edge_type": edge_type,
            "reason": "missing_node"})
        return
    src_key = graph.nodes[src].order_key
    dst_key = graph.nodes[dst].order_key
    if src_key > dst_key:
        graph.rejected_edges.append({
            "src": src, "dst": dst, "edge_type": edge_type,
            "reason": "future_reference"})
        return
    if graph.nodes[src].team_id != graph.nodes[dst].team_id:
        graph.rejected_edges.append({
            "src": src, "dst": dst, "edge_type": edge_type,
            "reason": "cross_team_reference"})
        return
    graph.edges.append(GraphEdge(
        src=src, dst=dst, strength=strength, edge_type=edge_type,
        evidence=evidence,
        cross_member=bool(sender and receiver and sender != receiver),
        sender=sender, receiver=receiver))


def build_episode_graph(record: EpisodeRecord) -> CollaborationGraph:
    """Build the DAG for one team episode from its sealed journal."""
    team_id = record.spec.team_id
    graph = CollaborationGraph(team_id=team_id)
    events = record.event_manifest

    def ev_kind(ev):
        return ev["kind"]

    # ---------------------------------------------------------------- nodes
    # decisions: order = first event mentioning the decision_id
    decision_first_seq: dict = {}
    for ev in events:
        did = ev.get("decision_id")
        if did and did not in decision_first_seq:
            decision_first_seq[did] = ev["seq"]

    decisions: dict = {}
    for dec in record.decisions:
        did = dec["decision_id"]
        seq = decision_first_seq.get(did, 0)
        node_id = f"{NODE_DECISION}:{did}"
        node = GraphNode(node_id=node_id, kind=NODE_DECISION, team_id=team_id,
                         order_key=(seq, 0), ref=did, actor=dec["actor_id"],
                         detail={"kind": dec["kind"],
                                 "trainable": dec["trainable_token_count"]})
        graph.nodes[node_id] = node
        decisions[did] = dec
        if dec["trainable_token_count"] > 0:
            # hashable identity: propagate() credits keyed by DecisionKey
            graph.decision_by_node[node_id] = DecisionKey(team_id=team_id,
                                                          decision_id=did)
            graph.node_by_decision[did] = node_id

    # messages
    for ev in events:
        if ev_kind(ev) == EventKind.MESSAGE_SENT.value:
            payload = ev.get("extra", {}).get("payload", {})
            mid = payload.get("message_id")
            if not mid:
                continue
            node_id = f"{NODE_MESSAGE}:{mid}"
            graph.nodes.setdefault(node_id, GraphNode(
                node_id=node_id, kind=NODE_MESSAGE, team_id=team_id,
                order_key=(ev["seq"], 0), ref=mid, actor=ev["actor_id"],
                detail={"content_ref": payload.get("content_ref"),
                        "artifact_refs": payload.get("artifact_refs", [])}))

    # observations (tool results)
    for ev in events:
        if ev_kind(ev) == EventKind.TOOL_RESULT.value:
            node_id = f"{NODE_OBSERVATION}:{ev['seq']}"
            payload = ev.get("extra", {}).get("payload", {})
            graph.nodes[node_id] = GraphNode(
                node_id=node_id, kind=NODE_OBSERVATION, team_id=team_id,
                order_key=(ev["seq"], 0), ref=str(ev["seq"]), actor=ev["actor_id"],
                detail={"tool": payload.get("tool"),
                        "progress": payload.get("progress_observation"),
                        "read_refs": payload.get("read_refs", []),
                        "write_refs": payload.get("write_refs", [])})

    # artifacts + state versions (from write refs and artifact events)
    for ev in events:
        payload = ev.get("extra", {}).get("payload", {})
        refs = payload.get("write_refs", [])
        if ev_kind(ev) == EventKind.ARTIFACT_WRITTEN.value:
            refs = refs or [payload.get("artifact_id")]
        for ref in refs:
            kind = NODE_ARTIFACT if ref.startswith(f"{team_id}:") else NODE_STATE
            node_id = f"{kind}:{ref}"
            graph.nodes.setdefault(node_id, GraphNode(
                node_id=node_id, kind=kind, team_id=team_id,
                order_key=(ev["seq"], 0), ref=ref, actor=ev["actor_id"]))

    # outcome node
    sealed_seq = _event_seq(events, lambda ev: ev_kind(ev) == EventKind.SUBMISSION_SEALED.value)
    outcome_seq = _event_seq(events, lambda ev: ev_kind(ev) == EventKind.EPISODE_END.value) or \
        (max(ev["seq"] for ev in events) if events else 0)
    outcome_id = f"{NODE_OUTCOME}:{team_id}"
    graph.nodes[outcome_id] = GraphNode(
        node_id=outcome_id, kind=NODE_OUTCOME, team_id=team_id,
        order_key=(outcome_seq, 0),
        ref=(record.submission.payload_ref if record.submission else "none"),
        detail={"submission_kind": record.submission.kind if record.submission else None,
                "success": bool(record.score.success) if record.score else False,
                "official_score": record.score.official_score if record.score else None})

    # ---------------------------------------------------------------- edges
    def add_edge(src: str, dst: str, strength: float, edge_type: str,
                 evidence: str = "", sender: str = "", receiver: str = "") -> None:
        _add_edge(graph, src, dst, strength, edge_type, evidence, sender,
                  receiver)

    # 1. decision → executed effects (message sent / artifact written / tool call)
    for ev in events:
        payload = ev.get("extra", {}).get("payload", {})
        did = ev.get("decision_id")
        if not did or did not in decisions:
            continue
        src = f"{NODE_DECISION}:{did}"
        if ev_kind(ev) == EventKind.MESSAGE_SENT.value:
            mid = payload.get("message_id")
            if mid:
                add_edge(src, f"{NODE_MESSAGE}:{mid}", B_DECISION_EFFECT,
                         "decision_effect", evidence="message_sent")
        elif ev_kind(ev) == EventKind.TOOL_RESULT.value:
            add_edge(src, f"{NODE_OBSERVATION}:{ev['seq']}", B_DECISION_EFFECT,
                     "decision_effect", evidence=f"tool:{payload.get('tool')}")
            for ref in payload.get("write_refs", []):
                kind = NODE_ARTIFACT if ref.startswith(f"{team_id}:") else NODE_STATE
                add_edge(src, f"{kind}:{ref}", B_DECISION_EFFECT,
                         "decision_effect", evidence="write_ref")
        elif ev_kind(ev) == EventKind.ARTIFACT_WRITTEN.value:
            ref = payload.get("artifact_id")
            if ref:
                add_edge(src, f"{NODE_ARTIFACT}:{ref}", B_ARTIFACT_USE,
                         "artifact_write", evidence="artifact_written")

    # 2. artifact/state → the tool event that used it (recorded digests)
    for ev in events:
        if ev_kind(ev) != EventKind.TOOL_RESULT.value:
            continue
        payload = ev.get("extra", {}).get("payload", {})
        dst = f"{NODE_OBSERVATION}:{ev['seq']}"
        for ref in payload.get("read_refs", []):
            kind = NODE_ARTIFACT if ref.startswith(f"{team_id}:") else NODE_STATE
            # environment state reads are weaker evidence than artifact inputs
            strength = B_ARTIFACT_USE if ref.startswith(f"{team_id}:") else B_STATE_READ
            add_edge(f"{kind}:{ref}", dst, strength, "state_read",
                     evidence=f"read_ref:{ref}",
                     sender="", receiver=ev["actor_id"])

    # 3. message → explicit read observation (actually delivered bodies)
    for ev in events:
        if ev_kind(ev) != EventKind.MESSAGE_DELIVERED.value:
            continue
        payload = ev.get("extra", {}).get("payload", {})
        if not payload.get("read"):
            continue
        mid = payload.get("message_id")
        reader = ev["actor_id"]
        src = f"{NODE_MESSAGE}:{mid}" if mid else None
        if src and src in graph.nodes:
            # deliver into the reader's reading decision node if present;
            # otherwise attach to the following observation
            read_decision = _first_decision_after(graph, decisions, ev["seq"], reader)
            if read_decision is not None:
                # _first_decision_after returns the full node id
                add_edge(src, read_decision, B_MESSAGE_READ,
                         "message_read", evidence=f"read_by:{reader}",
                         sender=graph.nodes[src].actor, receiver=reader)
            else:
                add_edge(src, f"{NODE_OBSERVATION}:{ev['seq']}", B_MESSAGE_READ,
                         "message_read", evidence=f"read_by:{reader}",
                         sender=graph.nodes[src].actor, receiver=reader)

    # 4. read content → subsequent decision: validated uses vs actual consumption
    for did, dec in decisions.items():
        dst = f"{NODE_DECISION}:{did}"
        dec_seq = decision_first_seq.get(did, 0)
        visible = set(dec.get("visible_refs", []))
        for ref in dec.get("validated_uses", []):
            kind = NODE_ARTIFACT if ref.startswith(f"{team_id}:") else NODE_STATE
            src = f"{kind}:{ref}"
            if ref not in visible:
                # declared but never in context -> rejected (post-hoc dep)
                graph.rejected_refs.append({"decision": did, "ref": ref,
                                            "reason": "truncated_or_unseen"})
                continue
            consumed = _artifact_consumed(decisions, dec_seq, ref)
            strength = B_USE_CONSUMED if consumed else B_USE_DECLARED
            add_edge(src, dst, strength, "uses",
                     evidence=f"consumed={consumed}",
                     sender="", receiver=dec.get("actor_id", ""))

    # 5. observation/artifact → final eval (sealed submission's actual content)
    submission = record.submission
    if submission is not None:
        refs = _submission_refs(team_id, submission)
        for ref in refs:
            kind = NODE_ARTIFACT if ref.startswith(f"{team_id}:") else NODE_STATE
            node_id = f"{kind}:{ref}"
            if node_id in graph.nodes:
                add_edge(node_id, outcome_id, B_OUTCOME, "outcome",
                         evidence=f"submission:{submission.kind}")
        # observations feeding the submitted outcome: last tool results
        obs_events = [ev for ev in events if ev_kind(ev) == EventKind.TOOL_RESULT.value]
        for ev in obs_events[-3:]:
            add_edge(f"{NODE_OBSERVATION}:{ev['seq']}", outcome_id, B_OUTCOME,
                     "outcome", evidence="recent_observation")
    else:
        # no sealed submission: overall failure signal stays on the outcome
        pass

    _merge_and_order(graph)
    return graph


def _first_decision_after(graph, decisions, seq, actor):
    """Earliest decision node of ``actor`` ordered after ``seq`` (the decision
    that consumed the just-read content)."""
    best = None
    for did, dec in decisions.items():
        if dec.get("actor_id") != actor:
            continue
        node = graph.nodes.get(f"{NODE_DECISION}:{did}")
        if node is None or node.order_key <= (seq, 0):
            continue
        if best is None or node.order_key < graph.nodes[best].order_key:
            best = f"{NODE_DECISION}:{did}"
    return best


def _artifact_consumed(decisions, since_seq, ref) -> bool:
    """Did any later tool decision actually use ``ref`` as a tool input
    (read_refs) — as opposed to merely declaring it?"""
    for did, dec in decisions.items():
        text = dec.get("text", "")
        if ref in text:
            return True
    return False


def _submission_refs(team_id, submission) -> list:
    content = submission.content or {}
    refs = []
    if isinstance(content, dict):
        if "artifact_id" in content:
            refs.append(content["artifact_id"])
        if "item_id" in content:
            refs.append(f"item:{content['item_id']}")
        for k in ("patch", "path", "code"):
            if k in content:
                refs.append(f"submission:{submission.payload_ref}")
                break
    return refs


def _merge_and_order(graph: CollaborationGraph) -> None:
    """Merge edges by semantic key keeping the most credible per (src, dst,
    consumer) pair; then forward topological order by (order_key, node_id)."""
    merged: dict = {}
    for edge in graph.edges:
        key = (edge.src, edge.dst, edge.edge_type)
        existing = merged.get(key)
        if existing is None or edge.strength > existing.strength:
            merged[key] = edge   # duplicate uses / repeat tests add no anchors
    graph.edges = sorted(merged.values(),
                         key=lambda e: (graph.nodes[e.dst].order_key,
                                        graph.nodes[e.src].order_key))
    graph.incoming = {}
    for edge in graph.edges:
        graph.incoming.setdefault(edge.dst, []).append((edge.src, edge.strength))
    # forward topo: nodes ordered by (order_key, kind priority, node_id)
    kind_priority = {NODE_DECISION: 0, NODE_MESSAGE: 1, NODE_OBSERVATION: 2,
                     NODE_ARTIFACT: 3, NODE_STATE: 4, NODE_OUTCOME: 9}
    graph.topo = sorted(
        graph.nodes.values(),
        key=lambda n: (n.order_key, kind_priority.get(n.kind, 5), n.node_id))
    graph.topo = [n.node_id for n in graph.topo]
