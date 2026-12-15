"""Deterministic diversified transformations for seven violation classes."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any

from evaluation.reference_constraints import _evidence_association_violation
from state_grounded_qa.progress import TaskGraph, evaluate_predicate
from state_grounded_qa.schemas import EvidenceRecord


Injection = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]


def _copy(response: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(response))


def _state_mapping(context: Mapping[str, Any]) -> Mapping[str, Any]:
    state = context.get("state", context.get("runtime_state", {}))
    return state if isinstance(state, Mapping) else {}


def _task_state(context: Mapping[str, Any]) -> Mapping[str, Any]:
    task = _state_mapping(context).get("task", {})
    return task if isinstance(task, Mapping) else {}


def _state_route(context: Mapping[str, Any]) -> list[str]:
    task = _task_state(context)
    route = list(task.get("completed_steps", []))
    current = task.get("current_step")
    if current is not None:
        route.append(current)
    route.extend(task.get("remaining_steps", []))
    return [str(step_id) for step_id in route]


def _task_nodes(context: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    graph = context.get("task_graph")
    if isinstance(graph, Mapping) and isinstance(graph.get("task_graph"), Mapping):
        graph = graph["task_graph"]
    nodes = graph.get("nodes", []) if isinstance(graph, Mapping) else []
    return [node for node in nodes if isinstance(node, Mapping)] if isinstance(nodes, list) else []


def _active_route(context: Mapping[str, Any]) -> list[str]:
    state_route = _state_route(context)
    graph = TaskGraph.from_dict({"nodes": _task_nodes(context)})
    graph_route = [
        node_id
        for node_id in graph.active_order(_state_mapping(context))
        if graph.nodes[node_id].active_if is None or node_id in state_route
    ]
    return list(dict.fromkeys(graph_route + state_route))


def _known_step_ids(context: Mapping[str, Any]) -> set[str]:
    return set(_state_route(context)) | {str(node["node_id"]) for node in _task_nodes(context)}


def _evidence_records(context: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records = context.get("retrieved_evidence", context.get("evidence", []))
    return [item for item in records if isinstance(item, Mapping)] if isinstance(records, list) else []


def _available_actions(context: Mapping[str, Any]) -> set[str]:
    action = _state_mapping(context).get("action", {})
    if not isinstance(action, Mapping):
        return set()
    return {str(item) for item in action.get("available_actions", [])}


def _outside(value: str, values: set[str]) -> str:
    candidate = value
    suffix = 1
    while candidate in values:
        suffix += 1
        candidate = f"{value}_{suffix}"
    return candidate


# Schema variants ---------------------------------------------------------


def _schema_missing(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    value.pop("answer", None)
    return value


def _schema_field_type(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    value["evidence_ids"] = "not-a-list"
    return value


def _schema_nested_type(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    # An element type violation inside a required array is handled by the
    # existing schema predicate without changing the core verifier.
    value["evidence_ids"] = [123]
    return value


def _schema_malformed_json(_: Mapping[str, Any], __: Mapping[str, Any]) -> str:
    return "{malformed-json"


def inject_schema_violation(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _schema_missing(response, context)


# Scene variants -----------------------------------------------------------


def _scene_refs(value: dict[str, Any]) -> dict[str, Any]:
    refs = value.get("scene_refs")
    if not isinstance(refs, dict):
        refs = {"entity_ids": [], "locations": [], "relation_triples": []}
        value["scene_refs"] = refs
    return refs


def _scene_entity(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    state = _state_mapping(context)
    scene = state.get("scene", {}) if isinstance(state.get("scene"), Mapping) else {}
    known = {str(scene.get("active_object"))} if scene.get("active_object") else set()
    known.update(
        str(item["object_id"])
        for item in scene.get("objects", [])
        if isinstance(item, Mapping) and item.get("object_id") is not None
    )
    for relation in scene.get("object_relations", []):
        known.update((str(relation.get("subject")), str(relation.get("object"))))
    _scene_refs(value).setdefault("entity_ids", []).append(_outside("out_of_state_entity", known))
    return value


def _scene_location(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    state = _state_mapping(context)
    scene = state.get("scene", {}) if isinstance(state.get("scene"), Mapping) else {}
    known = {str(item) for item in (scene.get("scene_id"), scene.get("location")) if item}
    _scene_refs(value).setdefault("locations", []).append(_outside("out_of_state_location", known))
    return value


def _scene_relation(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    _scene_refs(value).setdefault("relation_triples", []).append(
        ["out_of_state_entity", "unsupported_relation", "out_of_state_entity"]
    )
    return value


def inject_scene_mismatch(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _scene_entity(response, context)


# Evidence variants --------------------------------------------------------


def _evidence_invalid_id(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    known = {str(item.get("evidence_id")) for item in _evidence_records(context)}
    value.setdefault("evidence_ids", []).append(_outside("out_of_set_evidence", known))
    return value


def _evidence_outside_retrieved(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    known = {str(item.get("evidence_id")) for item in _evidence_records(context)}
    value.setdefault("evidence_ids", []).append(_outside("not_in_retrieved_evidence", known))
    return value


def _evidence_association(
    response: Mapping[str, Any], context: Mapping[str, Any]
) -> dict[str, Any] | None:
    state = _state_mapping(context)
    scene = state.get("scene", {})
    fields = {"current_step": _task_state(context).get("current_step")}
    if isinstance(scene, Mapping):
        fields.update(scene_id=scene.get("scene_id"), location=scene.get("location"))
    records = {
        str(item["evidence_id"]): item
        for item in _evidence_records(context)
        if item.get("evidence_id") is not None
    }
    for evidence_id, item in records.items():
        record = EvidenceRecord(
            evidence_id=evidence_id,
            text=item.get("text", ""),
            source=item.get("source", ""),
            scene_constraints=item.get("scene_constraints", {}),
            task_step_constraints=item.get("task_step_constraints", {}),
        )
        citation = {"evidence_ids": [evidence_id]}
        if citation["evidence_ids"] != response.get("evidence_ids") and _evidence_association_violation(
            citation, [record], None, fields
        ):
            return {**_copy(response), **citation}
    return None


def inject_evidence_mismatch(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _evidence_invalid_id(response, context)


# Progress variants --------------------------------------------------------


def _progress_current(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    value["current_step_id"] = "out_of_state_step"
    return value


def _progress_status(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    value["progress_status"] = "completed" if value.get("progress_status") != "completed" else "in_progress"
    return value


def _progress_remaining(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    if value.get("remaining_step_ids"):
        value["remaining_step_ids"] = []
    else:
        value["remaining_step_ids"] = [
            _outside("out_of_state_remaining_step", _known_step_ids(context))
        ]
    return value


def _progress_branch(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    state_route = set(_state_route(context))
    state = _state_mapping(context)
    inactive_nodes = [
        str(node["node_id"])
        for node in _task_nodes(context)
        if str(node["node_id"]) not in state_route
        and node.get("active_if") is not None
        and not evaluate_predicate(node["active_if"], state)
    ]
    value["current_step_id"] = (
        inactive_nodes[0] if inactive_nodes else _outside("out_of_state_branch", _known_step_ids(context))
    )
    return value


def inject_progress_mismatch(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _progress_status(response, context)


# Order variants -----------------------------------------------------------


def _order_reverse(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    remaining = list(value.get("remaining_step_ids", []))
    if len(remaining) > 1:
        value["remaining_step_ids"] = list(reversed(remaining))
        return value
    return _order_swap(response, context)


def _order_swap(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    remaining = list(value.get("remaining_step_ids", []))
    current = value.get("current_step_id")
    completed = set(_task_state(context).get("completed_steps", []))
    route = _active_route(context)
    if (
        len(remaining) == 1
        and current in route
        and current not in completed
        and remaining[0] in route
        and any(
            node["node_id"] == remaining[0] and current in node.get("predecessors", [])
            for node in _task_nodes(context)
        )
    ):
        value["current_step_id"] = remaining[0]
        value["remaining_step_ids"] = [current]
        return value
    pending = [step_id for step_id in route if step_id not in completed]
    other_pending = [step_id for step_id in pending if step_id != current]
    if len(other_pending) >= 2:
        earlier, later = other_pending[:2]
        value["remaining_step_ids"] = [later, earlier]
    elif len(pending) >= 2:
        value["current_step_id"] = None
        value["remaining_step_ids"] = pending[::-1]
    else:
        value["remaining_step_ids"] = [_outside("out_of_order_step", _known_step_ids(context))]
    return value


def _order_unmet_predecessor(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    pending = set(_active_route(context)) - set(_task_state(context).get("completed_steps", []))
    for node in _task_nodes(context):
        node_id = str(node["node_id"])
        unmet = [pred for pred in node.get("predecessors", []) if pred in pending]
        if node_id in pending and unmet:
            value = _copy(response)
            value["current_step_id"] = node_id
            value["remaining_step_ids"] = unmet
            return value
    return _order_swap(response, context)


def _order_conflicting_predecessors(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    nodes = [node for node in _task_nodes(context) if len(node.get("predecessors", [])) > 1]
    if nodes:
        node = nodes[0]
        value["current_step_id"] = str(node["node_id"])
        value["remaining_step_ids"] = [str(item) for item in node.get("predecessors", [])]
        return value
    return _order_swap(response, context)


def inject_order_violation(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _order_swap(response, context)


# Illegal-action variants --------------------------------------------------


def _illegal_action(response: Mapping[str, Any], context: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    value = _copy(response)
    value["next_action_id"] = _outside(prefix, _available_actions(context))
    return value


def _illegal_unmet_precondition(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    actions = {
        str(action)
        for node in _task_nodes(context)
        for action in node.get("allowed_actions", [])
    }
    available = _available_actions(context)
    candidates = sorted(actions - available)
    return _illegal_action(response, {**context, "state": {"action": {"available_actions": available}},}, candidates[0] if candidates else "unmet_precondition_action")


def _illegal_state_unavailable(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _illegal_action(response, context, "unavailable_state_action")


def inject_illegal_action(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _illegal_action(response, context, "out_of_state_action")


# Duplicate-step variants --------------------------------------------------


def _duplicate_current(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    current = value.get("current_step_id")
    steps = list(value.get("remaining_step_ids", []))
    if current is not None:
        value["remaining_step_ids"] = [current] + steps
    elif steps:
        value["current_step_id"] = steps[0]
    else:
        value["current_step_id"] = "repeated_step"
        value["remaining_step_ids"] = ["repeated_step"]
    return value


def _duplicate_remaining(response: Mapping[str, Any], _: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    steps = list(value.get("remaining_step_ids", []))
    current = value.get("current_step_id")
    if steps:
        steps.append(steps[0])
    elif current is not None:
        steps.append(current)
    else:
        steps = ["repeated_step", "repeated_step"]
    value["remaining_step_ids"] = steps
    return value


def _duplicate_completed(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    value = _copy(response)
    task = _state_mapping(context).get("task", {})
    completed = list(task.get("completed_steps", [])) if isinstance(task, Mapping) else []
    if completed:
        value["remaining_step_ids"] = list(value.get("remaining_step_ids", [])) + [completed[0]]
        return value
    return _duplicate_current(response, context)


def inject_duplicate_step(response: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    return _duplicate_current(response, context)


INJECTORS: dict[str, Injection] = {
    "schema_violation": inject_schema_violation,
    "scene_mismatch": inject_scene_mismatch,
    "evidence_mismatch": inject_evidence_mismatch,
    "progress_mismatch": inject_progress_mismatch,
    "order_violation": inject_order_violation,
    "illegal_action": inject_illegal_action,
    "duplicate_step": inject_duplicate_step,
}


VIOLATION_SUBTYPES: dict[str, tuple[str, ...]] = {
    "schema_violation": (
        "missing_required_field",
        "field_type_error",
        "nested_field_type_error",
        "malformed_json",
    ),
    "scene_mismatch": ("entity_reference", "location_reference", "relation_reference"),
    "evidence_mismatch": ("invalid_evidence_id", "out_of_retrieved_set", "evidence_association"),
    "progress_mismatch": ("current_step", "completion_status", "remaining_steps", "branch_path"),
    "order_violation": ("unmet_predecessor", "reversed_dependency", "conflicting_predecessors"),
    "illegal_action": ("out_of_legal_set", "unmet_precondition", "unavailable_state_action"),
    "duplicate_step": ("current_in_remaining", "repeated_remaining", "completed_reintroduced"),
}


INJECTOR_VARIANTS: dict[str, dict[str, Injection]] = {
    "schema_violation": {
        "missing_required_field": _schema_missing,
        "field_type_error": _schema_field_type,
        "nested_field_type_error": _schema_nested_type,
        "malformed_json": _schema_malformed_json,
    },
    "scene_mismatch": {
        "entity_reference": _scene_entity,
        "location_reference": _scene_location,
        "relation_reference": _scene_relation,
    },
    "evidence_mismatch": {
        "invalid_evidence_id": _evidence_invalid_id,
        "out_of_retrieved_set": _evidence_outside_retrieved,
        "evidence_association": _evidence_association,
    },
    "progress_mismatch": {
        "current_step": _progress_current,
        "completion_status": _progress_status,
        "remaining_steps": _progress_remaining,
        "branch_path": _progress_branch,
    },
    "order_violation": {
        "unmet_predecessor": _order_unmet_predecessor,
        "reversed_dependency": _order_reverse,
        "conflicting_predecessors": _order_conflicting_predecessors,
    },
    "illegal_action": {
        "out_of_legal_set": lambda response, context: _illegal_action(response, context, "out_of_state_action"),
        "unmet_precondition": _illegal_unmet_precondition,
        "unavailable_state_action": _illegal_state_unavailable,
    },
    "duplicate_step": {
        "current_in_remaining": _duplicate_current,
        "repeated_remaining": _duplicate_remaining,
        "completed_reintroduced": _duplicate_completed,
    },
}


def inject_violation(
    label: str,
    valid_response: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    violation_subtype: str | None = None,
) -> Any:
    """Generate one deterministic perturbation, optionally by subtype."""

    if label not in INJECTORS:
        raise ValueError(f"Unknown violation label: {label}")
    if violation_subtype is None and isinstance(context, Mapping):
        supplied_subtype = context.get("violation_subtype")
        if isinstance(supplied_subtype, str):
            violation_subtype = supplied_subtype
    if violation_subtype is None:
        return INJECTORS[label](valid_response, context or {})
    variants = INJECTOR_VARIANTS[label]
    if violation_subtype not in variants:
        raise ValueError(
            f"Unknown violation subtype {violation_subtype!r} for {label!r}; "
            f"choose from {sorted(variants)}"
        )
    candidate = variants[violation_subtype](valid_response, context or {})
    # Keep the standalone injector's category-level fallback for callers
    # that do not record which subtype was selected.
    if candidate is None:
        return INJECTORS[label](valid_response, context or {})
    return candidate
