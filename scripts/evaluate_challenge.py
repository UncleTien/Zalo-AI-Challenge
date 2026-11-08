"""Estimate challenge scores offline from a submission, catalog and reference labels."""

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def tokens(text):
    return Counter(unicodedata.normalize("NFC", text.lower()).split())


def calls_match(predicted, gold, fuzzy_fields):
    if predicted.get("name") != gold.get("name"):
        return False
    left, right = predicted["arguments"], gold["arguments"]
    if left.keys() != right.keys():
        return False
    for key, value in left.items():
        expected = right[key]
        if key in fuzzy_fields and isinstance(value, str) and isinstance(expected, str):
            a, b = tokens(value), tokens(expected)
            size = a.total() + b.total()
            if size and 10 * (a & b).total() <= 3 * size:
                return False
        elif value != expected:
            return False
    return True


def matched_calls(predicted, gold, fuzzy, valid):
    # Augmenting paths avoid losing matches when fuzzy candidates overlap.
    assigned = {}

    def assign(index, seen):
        call = predicted[index]
        for j, expected in enumerate(gold):
            if j in seen or not calls_match(call, expected, fuzzy.get(call.get("name"), ())):
                continue
            seen.add(j)
            if j not in assigned or assign(assigned[j], seen):
                assigned[j] = index
                return True
        return False

    return sum(assign(i, set()) for i, ok in enumerate(valid) if ok)


def read_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate ID in {path}: {row['id']}")
            rows[row["id"]] = row
    return rows


def evaluate(predictions, labels, executor):
    fuzzy = {
        tool["name"]: {
            key for key, field in tool.get("parameters", {}).get("properties", {}).items()
            if field.get("x-match") == "fuzzy"
        }
        for app in executor.catalog["apps"] for tool in app["tools"]
    }
    counts = Counter()
    total = 0.0
    for sample_id in sorted(predictions.keys() & labels.keys()):
        prediction, label = predictions[sample_id], labels[sample_id]
        calls, gold = prediction["tool_calls"], label["tool_calls"]
        session = executor.open(sample_id)
        valid = [session.call(c["name"], c["arguments"]).get("ok") is not False for c in calls]
        replay_hash = session.get_state_hash()
        counts["evaluated"] += 1
        counts["rejected_calls"] += valid.count(False)
        counts["submitted_hash_mismatches"] += replay_hash != prediction["state_hash"]
        if not gold:
            counts["out_of_scope_correct" if not calls else "out_of_scope_extra_calls"] += 1
            total += not calls
        elif replay_hash != label["state_hash"]:
            counts["wrong_final_state"] += 1
        else:
            matches = matched_calls(calls, gold, fuzzy, valid)
            counts["state_correct_with_match" if matches else "state_correct_no_match"] += 1
            total += 2 * matches / (len(calls) + len(gold))
    if not counts["evaluated"]:
        raise ValueError("No matching submission and reference IDs")
    return {
        "estimated_score": 100 * total / counts["evaluated"],
        "submission_without_reference": sorted(predictions.keys() - labels.keys()),
        "reference_without_submission": sorted(labels.keys() - predictions.keys()),
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    split = args.dataset_root / "public_test"
    sys.path.insert(0, str(split.resolve()))
    from zaic_tools.executor import Executor

    executor = Executor(split / "public_test_environment", split / "public_test_tools_catalog.json")
    print(json.dumps(evaluate(read_rows(args.submission), read_rows(args.labels), executor), indent=2))


if __name__ == "__main__":
    main()
