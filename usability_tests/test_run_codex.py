"""Regression tests for Codex JSONL bookkeeping."""

import json
import sys

import pytest

from usability_tests import resummarise
from usability_tests.run_codex import cost, is_execution_command, summarise_codex


def test_stream_items_are_counted_once_and_executions_keep_start_order():
    events = [
        {"type": "turn.started"},
        {"type": "item.started", "item": {
            "id": "slow", "type": "command_execution",
            "command": "/bin/zsh -lc 'python out/T1/solution.py'",
            "exit_code": None, "status": "in_progress",
        }},
        {"type": "item.started", "item": {
            "id": "fast", "type": "command_execution",
            "command": "/bin/zsh -lc 'brainsurgery out/T1/plan.yaml'",
            "exit_code": None, "status": "in_progress",
        }},
        {"type": "item.completed", "item": {
            "id": "fast", "type": "command_execution",
            "command": "/bin/zsh -lc 'brainsurgery out/T1/plan.yaml'",
            "exit_code": 0, "status": "completed", "aggregated_output": "ok",
        }},
        {"type": "item.started", "item": {"id": "edit", "type": "file_change"}},
        {"type": "item.completed", "item": {"id": "edit", "type": "file_change"}},
        {"type": "item.completed", "item": {
            "id": "slow", "type": "command_execution",
            "command": "/bin/zsh -lc 'python out/T1/solution.py'",
            "exit_code": 1, "status": "failed", "aggregated_output": "bad",
        }},
        {"type": "turn.completed", "usage": {
            "input_tokens": 10, "cached_input_tokens": 3,
            "cache_write_input_tokens": 2, "output_tokens": 2,
        }},
    ]

    summary = summarise_codex(events, "done")

    assert summary["tool_calls"] == 3
    assert summary["executions"] == 2
    assert summary["failed_executions"][0]["n"] == 1
    assert summary["first_execution_success"] is False
    assert summary["executions_until_first_success"] == 2
    assert summary["tokens_in"] == 5
    assert summary["cache_read_tokens"] == 3
    assert summary["cache_write_tokens"] == 2


def test_cost_uses_separate_cache_rates():
    summary = {
        "tokens_in": 5,
        "tokens_in_total": 10,
        "cache_read_tokens": 3,
        "cache_write_tokens": 2,
        "tokens_out": 2,
    }

    assert cost(summary, 10, 50, 1, 12.5) == 0.000178


@pytest.mark.parametrize("command", [
    "brainsurgery out/T1/plan.yaml",
    "brainsurgery cli --provider arena --arena-root out/.arena out/T5/plan.yaml",
    "brainsurgery --provider=arena out/T5/plan.yaml --no-summarize",
    "/usr/bin/time -f 'elapsed=%e s max_rss=%M KB' .venv/bin/python out/T4/solution.py",
    "df -h .; /usr/bin/time -v python out/T4/solution.py",
    "time OMP_NUM_THREADS=4 python -u out/T4/solution.py",
])
def test_artifact_runs_are_recognised(command):
    assert is_execution_command(command)
    assert is_execution_command(f'/usr/bin/zsh -lc "{command}"')


@pytest.mark.parametrize("command", [
    "sed -n '1,240p' out/T4/plan.yaml",
    "python -m py_compile out/T4/solution.py",
    "brainsurgery --help; cat out/T4/plan.yaml",
    "brainsurgery --help && sed -n 1,9p out/T4/plan.yaml",
    "brainsurgery help assert",
    "/usr/bin/time -v wc -l out/T4/solution.py",
])
def test_other_commands_are_not_counted_as_artifact_runs(command):
    assert not is_execution_command(command)


def test_resummarise_reads_codex_and_leaves_unknown_transcripts_alone(tmp_path, monkeypatch):
    stale = {"executions": 0, "first_execution_success": False, "wall_clock_s": 7, "final_text": "done"}
    codex = [
        {"type": "thread.started"},
        {"type": "item.completed", "item": {
            "id": "a", "type": "command_execution", "exit_code": 0, "status": "completed",
            "command": "/bin/zsh -lc 'brainsurgery --provider arena out/T1/plan.yaml'",
        }},
    ]
    for name, events in (("T1-B-1", codex), ("T1-B-2", [{"type": "other"}])):
        run = tmp_path / "agent" / "gpt-2" / "light" / name
        run.mkdir(parents=True)
        (run / "harness.json").write_text(json.dumps(stale))
        (run / "transcript.jsonl").write_text("\n".join(map(json.dumps, events)))

    monkeypatch.setattr(sys, "argv", ["resummarise.py", "--root", str(tmp_path)])
    assert resummarise.main() == 0

    base = tmp_path / "agent" / "gpt-2" / "light"
    fresh = json.loads((base / "T1-B-1" / "harness.json").read_text())
    assert (fresh["executions"], fresh["first_execution_success"], fresh["wall_clock_s"]) == (1, True, 7)
    assert json.loads((base / "T1-B-2" / "harness.json").read_text()) == stale
