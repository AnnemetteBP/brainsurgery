"""Regression tests for Codex JSONL bookkeeping."""

import json
import sys

import pytest

from usability_tests import resummarise
from usability_tests.run_claude import summarise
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


def claude_run(*calls):
    """Claude Code events for a list of (command, is_error, output) Bash calls."""
    events = []
    for i, (command, is_error, output) in enumerate(calls):
        events.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": str(i), "name": "Bash", "input": {"command": command}}]}})
        events.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": str(i), "is_error": is_error, "content": output}]}})
    return summarise(events)


def test_failure_hidden_by_a_pipe_is_counted():
    summary = claude_run(
        ("brainsurgery out/T1/plan.yaml 2>&1 | tail -40", False,
         "TransformError: count.of matched zero tensors: model::x\ntotal 4"),
        ("brainsurgery out/T1/plan.yaml 2>&1 | tail -40", False, "wrote 148 tensors, 0 errors"),
    )
    assert summary["executions"] == 2
    assert summary["first_execution_success"] is False
    assert summary["executions_until_first_success"] == 2
    assert [(f["n"], f["message"]) for f in summary["failed_executions"]] == [
        (1, "TransformError: count.of matched zero tensors: model::x")]


def test_heredoc_text_and_aborted_cleanup_are_not_executions():
    summary = claude_run(
        ("rm out/T5/*.safetensors && brainsurgery out/T5/plan.yaml", True,
         "Exit code 1\n(eval):1: no matches found: out/T5/*.safetensors"),
        ("cat > out/T5/solution.py <<'PY'\nprint(1)\nPY\npython out/T5/solution.py", False, "1"),
        ("cat > out/T5/REPORT.md <<'EOF'\nRun it:\npython out/T5/solution.py\nEOF\nwc -l out/T5/solution.py",
         True, "wc: out/T5/solution.py: No such file or directory"),
    )
    assert (summary["executions"], summary["failed_executions"]) == (1, [])
    assert summary["first_execution_success"] is True


def test_resummarise_keeps_classes_when_numbers_shift_and_applies_reviews():
    fresh = {"executions": 2, "failed_executions": [
        {"n": 1, "command": "a", "message": "x", "error_class": ""},
        {"n": 2, "command": "b", "message": "y", "error_class": ""}]}
    resummarise.carry_classes(
        [{"n": 3, "command": "b", "message": "y", "error_class": "crash"}], fresh["failed_executions"])
    assert [f["error_class"] for f in fresh["failed_executions"]] == ["", "crash"]

    resummarise.apply_review(fresh, {"1": "follow-up snippet crashed"})
    assert [f["n"] for f in fresh["failed_executions"]] == [2]
    assert fresh["first_execution_success"] is True
    with pytest.raises(ValueError):
        resummarise.apply_review(fresh, {"1": "already dropped"})
