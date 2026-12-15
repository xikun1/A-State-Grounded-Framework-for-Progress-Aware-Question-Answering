"""Recompute Tables 10 and 12 from request-level evaluation CSVs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from _common import REPOSITORY_ROOT
from evaluation.verifier_metrics import verifier_metrics


RECORDS_DIR = REPOSITORY_ROOT / "data" / "verification_records"
CLASS_NAMES = {
    "schema_violation": "Schema violation",
    "scene_mismatch": "Scene mismatch",
    "evidence_mismatch": "Evidence mismatch",
    "progress_mismatch": "Progress mismatch",
    "order_violation": "Order violation",
    "illegal_action": "Illegal action",
    "duplicate_step": "Duplicate step",
}
RECOVERY_METRICS = {
    "valid_non_fallback_coverage": "Valid Non-fallback Coverage",
    "false_rejection_rate": "False Rejection Rate",
    "retry_rate": "Retry Rate",
    "retry_recovery_rate": "Retry Recovery Rate",
    "fallback_rate": "Fallback Rate",
}


def _value(row: dict[str, str], *fields: str) -> str:
    for field in fields:
        value = row.get(field, "").strip()
        if value:
            return value
    return ""


def _read_rows(
    path: Path, fields: tuple[tuple[str, ...], ...], *, prefer_sample_id: bool = False
) -> Iterator[tuple[dict[str, str], str]]:
    identifiers = ("sample_id", "request_id") if prefer_sample_id else ("request_id", "sample_id")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = [" or ".join(names) for names in (identifiers, *fields) if not set(names).intersection(header)]
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        if len(header) != len(set(header)):
            raise ValueError(f"{path}: duplicate column names")

        seen = set()
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{where}: more values than columns")
            missing = [key for key, value in row.items() if value is None]
            if missing:
                raise ValueError(f"{where}: missing values for {', '.join(missing)}")
            record_id = _value(row, *identifiers)
            if not record_id or record_id in seen:
                raise ValueError(f"{where}: empty or duplicate {'/'.join(identifiers)} {record_id!r}")
            seen.add(record_id)
            yield row, f"{where} ({record_id})"


def _boolean(row: dict[str, str], where: str, *fields: str) -> bool:
    value = _value(row, *fields)
    token = value.lower()
    if token not in {"true", "false"}:
        raise ValueError(f"{where}: {' or '.join(fields)} must be true or false, got {value!r}")
    return token == "true"


def _labels(row: dict[str, str], where: str, *fields: str) -> list[str]:
    value = _value(row, *fields)
    if not value:
        return []
    try:
        labels = json.loads(value) if value.startswith("[") else [item.strip() for item in value.split("|")]
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: invalid JSON in {' or '.join(fields)}") from exc
    if not all(isinstance(label, str) and label in CLASS_NAMES for label in labels):
        raise ValueError(f"{where}: unknown violation label in {' or '.join(fields)}: {value!r}")
    return labels


def _final_reference_valid(row: dict[str, str], where: str) -> bool:
    if _value(row, "final_reference_valid"):
        final_valid = _boolean(row, where, "final_reference_valid")
        if _value(row, "residual_violation") and final_valid == _boolean(row, where, "residual_violation"):
            raise ValueError(f"{where}: final_reference_valid conflicts with residual_violation")
        return final_valid
    if _value(row, "residual_violation"):
        return not _boolean(row, where, "residual_violation")
    raise ValueError(f"{where}: a final reference outcome is required (final_reference_valid or residual_violation)")


def _table10(path: Path) -> tuple[list[tuple], int, int]:
    fields = (
        ("injected_label", "violation_type"),
        ("initial_labels", "detected_violations"),
        ("final_reference_valid", "residual_violation"),
    )
    records = []
    counts: Counter[str] = Counter()
    for row, where in _read_rows(path, fields, prefer_sample_id=True):
        label = _value(row, "injected_label", "violation_type")
        counts[label] += 1
        if not label:
            continue
        if label not in CLASS_NAMES:
            raise ValueError(f"{where}: unknown injected_label {label!r}")
        if _value(row, "initial_reference_valid") and _boolean(row, where, "initial_reference_valid"):
            raise ValueError(f"{where}: initial_reference_valid conflicts with the injected_label")
        final_valid = _final_reference_valid(row, where)
        if "final_reference_labels" in row:
            final_labels = _labels(row, where, "final_reference_labels")
            if final_valid == bool(final_labels):
                raise ValueError(f"{where}: final_reference_valid conflicts with final_reference_labels")
        else:
            # Older exports report whether a residual exists without naming it.
            # Aggregation only tests for the presence of a final reference violation.
            final_labels = [] if final_valid else [None]
        records.append(
            {
                "injected_label": label,
                "initial_labels": _labels(row, where, "initial_labels", "detected_violations"),
                "final_reference_valid": final_valid,
                "final_reference_labels": final_labels,
            }
        )
    incomplete = [
        f"{name}: found {counts[label]}, expected 1000"
        for label, name in CLASS_NAMES.items()
        if counts[label] != 1000
    ]
    if incomplete:
        raise ValueError(f"{path}: Table 10 sample counts: " + "; ".join(incomplete))

    metrics = verifier_metrics(records)
    table = [
        (
            name,
            metrics["detection_recall_counts"][label]["n_total"],
            metrics["detection_recall_counts"][label]["n_detected"],
            f'{metrics["detection_recall_by_type_percent"][label]:.1f}',
            metrics["residual_violation_counts"][label]["n_residual"],
            f'{metrics["residual_violation_rate_by_type_percent"][label]:.1f}',
        )
        for label, name in CLASS_NAMES.items()
    ] + [
        (
            "Overall", metrics["n_perturbed"], metrics["n_target_detected"],
            f'{metrics["detection_recall_percent"]:.1f}', metrics["n_residual_violations"],
            f'{metrics["residual_violation_rate_percent"]:.1f}',
        )
    ]
    return table, sum(counts.values()), counts[""]


def _table12(path: Path) -> list[tuple]:
    fields = {
        "independent_valid": ("independent_valid", "reference_valid", "initial_reference_valid"),
        "initial_accepted": ("initial_accepted", "first_pass_accepted"),
        "retried": ("retried", "retry_used"),
        "used_fallback": ("used_fallback", "fallback_used"),
    }
    records = []
    for row, where in _read_rows(path, (*fields.values(), ("final_reference_valid", "residual_violation"))):
        outcome = {field: _boolean(row, where, *aliases) for field, aliases in fields.items()}
        outcome["final_reference_valid"] = _final_reference_valid(row, where)
        if _value(row, "final_accepted"):
            outcome["final_accepted"] = _boolean(row, where, "final_accepted")
        elif outcome["used_fallback"]:
            # For legacy exports, final acceptance of a fallback does not enter Table 12.
            outcome["final_accepted"] = False
        elif outcome["retried"]:
            outcome["final_accepted"] = _boolean(row, where, "retry_accepted")
        else:
            outcome["final_accepted"] = outcome["initial_accepted"]
        if not outcome["used_fallback"] and not outcome["final_accepted"]:
            raise ValueError(f"{where}: a non-fallback response must have passed verification")
        records.append(outcome)
    if len(records) != 5000:
        raise ValueError(f"{path}: Table 12 found {len(records)} requests, expected 5000")

    metrics = verifier_metrics(records)
    result = []
    for key, name in RECOVERY_METRICS.items():
        percent = metrics[f"{key}_percent"]
        if percent is None or not metrics[f"{key}_denominator"]:
            raise ValueError(f"{path}: {name} has no eligible requests in its denominator")
        result.append((name, metrics[f"{key}_numerator"], metrics[f"{key}_denominator"], f"{percent:.1f}"))
    return result


def _output(path: Path, columns: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    print(f"\n{path}")
    cells = [columns] + [tuple(str(value) for value in row) for row in rows]
    widths = [max(map(len, column)) for column in zip(*cells)]
    for row in cells:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled-records", type=Path, default=RECORDS_DIR / "controlled_verification_records.csv")
    parser.add_argument("--recovery-records", type=Path, default=RECORDS_DIR / "verification_recovery_records.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY_ROOT / "evaluation_outputs" / "verification_reproduction",
    )
    args = parser.parse_args()
    try:
        controlled, controlled_total, clean_count = _table10(args.controlled_records)
        recovery = _table12(args.recovery_records)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Table 10 input: {controlled_total} rows ({controlled_total - clean_count} perturbed, {clean_count} clean)")
    _output(
        args.output_dir / "table10_reproduced.csv",
        ("Violation Type", "Perturbed", "Detected", "Detection Recall (%)", "Residual", "Residual Violation Rate (%)"),
        controlled,
    )
    _output(args.output_dir / "table12_reproduced.csv", ("Metric", "Numerator", "Denominator", "Rate (%)"), recovery)


if __name__ == "__main__":
    main()
