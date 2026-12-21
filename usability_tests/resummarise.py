#!/usr/bin/env python
"""Recompute the execution-related fields of harness.json from transcript.jsonl.

    .venv/bin/python usability_tests/resummarise.py [--root DIR]

Use after changing how executions are counted (EXEC_RE in run_claude.py, shared
by both drivers); other fields (timestamps, wall clock, cap, ids) are kept. Runs
without a transcript are left alone.

The parser is chosen from the transcript itself: `assistant` records mean Claude
Code stream-json, `thread.started` means `codex exec --json`. Any other shape is
reported as unsupported and its harness.json is left untouched; counting it with
the wrong parser would silently rewrite valid records as zero executions.

Error classes already assigned are kept: they follow the failure's command and
message, because its number changes when the counting rules change.
execution_review.json lists, per run and execution number, calls that returned an
error although the artifact itself succeeded; they are not counted as failures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_claude import summarise  # noqa: E402
from run_codex import summarise_codex  # noqa: E402

HERE = Path(__file__).resolve().parent
FIELDS = ("tool_calls", "executions", "failed_executions", "first_execution_success", "executions_until_first_success")


def carry_classes(old: list[dict], fresh: list[dict]) -> None:
    """Copy error classes from the recorded failures to the same failures in `fresh`."""
    known: dict[tuple, list[str]] = {}
    for f in old:
        known.setdefault((f.get("command"), f.get("message")), []).append(f.get("error_class", ""))
    for f in fresh:
        classes = known.get((f["command"], f["message"]))
        if classes:
            f["error_class"] = classes.pop(0)


def apply_review(fresh: dict, reviewed: dict[str, str]) -> None:
    """Drop failures that a reviewer found to be successes of the artifact."""
    failed = {f["n"] for f in fresh["failed_executions"]}
    if unknown := {int(n) for n in reviewed} - failed:
        raise ValueError(f"execution_review.json names executions that did not fail: {sorted(unknown)}")
    failed -= {int(n) for n in reviewed}
    fresh["failed_executions"] = [f for f in fresh["failed_executions"] if f["n"] in failed]
    first_ok = next((n for n in range(1, fresh["executions"] + 1) if n not in failed), None)
    fresh["first_execution_success"] = first_ok == 1
    fresh["executions_until_first_success"] = first_ok if first_ok is not None else "never"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    review_path = HERE / "execution_review.json"
    reviews = json.loads(review_path.read_text())
    n = unsupported = 0
    for transcript in sorted(args.root.glob("*/*/*/*/transcript.jsonl")):
        harness_path = transcript.parent / "harness.json"
        if not harness_path.exists():
            continue
        events = [json.loads(line) for line in transcript.read_text().splitlines() if line.strip()]
        harness = json.loads(harness_path.read_text())
        types = {e.get("type") for e in events}
        if "assistant" in types:
            fresh = summarise(events)
        elif "thread.started" in types:
            fresh = summarise_codex(events, harness.get("final_text", ""))
        else:
            print(f"[resummarise] unreadable transcript format, skipped: "
                  f"{transcript.parent.relative_to(args.root)}")
            unsupported += 1
            continue
        carry_classes(harness.get("failed_executions", []), fresh["failed_executions"])
        run_id = transcript.parent.relative_to(args.root).as_posix()
        if run_id in reviews:
            apply_review(fresh, reviews[run_id])
        before = harness.get("executions")
        harness.update({k: fresh[k] for k in FIELDS})
        harness_path.write_text(json.dumps(harness, indent=2) + "\n")
        print(f"{transcript.parent.relative_to(args.root)}: executions {before} -> {fresh['executions']}")
        n += 1
    print(f"resummarised {n} runs, {unsupported} in an unsupported format")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
