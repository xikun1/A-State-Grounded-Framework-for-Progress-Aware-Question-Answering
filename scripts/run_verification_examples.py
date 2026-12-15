"""Execute the named controlled perturbation in each example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import REPOSITORY_ROOT, read_jsonl, write_jsonl
from run_verifier_evaluation import (
    _controlled_perturbation,
    _evidence_records,
    _initial_candidate,
    _task_graph,
)
from state_grounded_qa.schemas import RuntimeState
from state_grounded_qa.verifier import verify_response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPOSITORY_ROOT / "examples" / "verification_examples.jsonl")
    parser.add_argument("--output", type=Path, help="Optional path for the demonstration outcomes JSONL")
    args = parser.parse_args()

    outcomes = []
    for index, row in enumerate(read_jsonl(args.input)):
        state = RuntimeState.from_dict(row["runtime_state"])
        evidence = _evidence_records(row)
        graph = _task_graph(row)
        clean = _initial_candidate(row)
        label = row["violation_type"]
        requested_subtype = row["violation_subtype"]
        if not verify_response(clean, state, evidence, graph).accepted:
            parser.error(f"{row['request_id']}: base candidate failed verification")
        subtype, perturbed, reference = _controlled_perturbation(row, index, label, clean, state, evidence, graph)
        if subtype != requested_subtype:
            parser.error(f"{row['request_id']}: requested subtype {requested_subtype!r} was inapplicable")
        actual = verify_response(perturbed, state, evidence, graph)
        outcome = {
            "request_id": row["request_id"],
            "violation_type": label,
            "violation_subtype": subtype,
            "perturbed_candidate": perturbed,
            "first_pass_accepted": actual.accepted,
            "detected_violations": actual.failure_labels,
            "target_violation_detected": label in actual.failure_labels,
            "reference_violations": reference[0] if reference[2] else None,
        }
        outcomes.append(outcome)
        print(json.dumps(outcome, ensure_ascii=False))
    if args.output:
        write_jsonl(args.output, outcomes)


if __name__ == "__main__":
    main()
