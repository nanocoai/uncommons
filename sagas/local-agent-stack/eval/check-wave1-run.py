"""Check Wave 1 receipts before sending packets to blind judges.

Usage: python3 check-wave1-run.py metrics.json packets.json
Add --only id1,id2 for an explicitly selected smoke run.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


FROZEN_TASKS = Path(__file__).with_name("wave1-tasks.json")
TASK_FIELDS = ("prompt", "title", "category", "evidence")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_ids(label, rows, key, expected, errors):
    ids = [row[key] for row in rows]
    missing = expected - set(ids)
    extra = set(ids) - expected
    duplicates = len(ids) - len(set(ids))
    if missing or extra or duplicates:
        errors.append(
            f"{label} IDs differ: missing={sorted(missing)}, "
            f"extra={sorted(extra)}, duplicates={duplicates}"
        )


def check_run(frozen, expected, metrics, packets):
    errors = []
    rows = metrics["tasks"]
    check_ids("metrics", rows, "taskId", expected, errors)
    check_ids("packets", packets, "task_id", expected, errors)

    for key, wanted in {
        "totalTasks": len(expected),
        "completedPackets": len(expected),
        "endpointErrors": 0,
        "totalUnparsedToolCallRounds": 0,
        "answerVisibleTasks": 0,
    }.items():
        value = metrics.get(key)
        if type(value) is not int or value != wanted:
            errors.append(f"{key} must equal {wanted}")

    for row in rows:
        task_id = row["taskId"]
        if row["endpointError"] is not None or row.get("answerVisibleCurrentTree") is not False:
            errors.append(f"{task_id}: endpoint error or answer-visible workspace")
        count = row.get("unparsedToolCallRounds")
        if type(count) is not int or count != 0:
            errors.append(f"{task_id}: parser telemetry is missing or reports a leak")

    for packet in packets:
        task_id = packet["task_id"]
        task = frozen.get(task_id)
        if task and any(packet[field] != task[field] for field in TASK_FIELDS):
            errors.append(f"{task_id}: packet prompt, metadata, or evidence drifted")
        if packet["candidate"].get("task_id") != task_id:
            errors.append(f"{task_id}: candidate task ID differs")

    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("packets", type=Path)
    parser.add_argument("--only", help="Comma-separated task IDs for a smoke run")
    args = parser.parse_args()

    try:
        tasks = read_json(FROZEN_TASKS)
        frozen = {task["id"]: task for task in tasks}
        selected = [task_id.strip() for task_id in args.only.split(",")] if args.only is not None else list(frozen)
        expected = set(selected)
        if not expected or len(frozen) != len(tasks) or len(expected) != len(selected) or not expected <= frozen.keys():
            parser.error("frozen IDs must be unique and --only must select distinct, known IDs")
        metrics = read_json(args.metrics)
        packet_bytes = args.packets.read_bytes()
        if "packetsSha256" not in metrics:
            print("Warning: metrics have no packetsSha256; packet file pairing was not verified.", file=sys.stderr)
        elif metrics["packetsSha256"] != hashlib.sha256(packet_bytes).hexdigest():
            parser.exit(1, "Wave 1 packet file does not match metrics.packetsSha256\n")
        errors = check_run(frozen, expected, metrics, json.loads(packet_bytes.decode("utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Invalid Wave 1 receipt: {error}\n")

    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"{len(expected)}/{len(expected)} frozen packets ready for blind grading")


if __name__ == "__main__":
    main()
