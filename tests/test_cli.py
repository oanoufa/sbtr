import os
import subprocess
import sys

import pytest
import torch

from sbtr import config
from sbtr.cli import parser
from sbtr.preprocessing_aux import _print_performance_report


def run(*args):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    env.pop("HF_TOKEN", None)
    return subprocess.run([sys.executable, "-m", "sbtr", *args],
                          capture_output=True, text=True, env=env)


def test_help_works_offline():
    r = run("--help")
    assert r.returncode == 0 and "--seq" in r.stdout
    assert f"sbtr v{config.VERSION}" in r.stdout
    assert "Input and output:" in r.stdout
    assert "Model:" in r.stdout
    assert "--verbose" in r.stdout
    assert "default: 1" in r.stdout
    assert "Authors: Olivier Anoufa, Anna Zhukova, Luc Blassel" in r.stdout
    assert "Institut Pasteur, IBENS, Sorbonne Université, Paris, France." in r.stdout
    assert "Examples:" in r.stdout


def test_version():
    r = run("--version")
    assert r.returncode == 0 and f"sbtr {config.VERSION}" in r.stdout


def test_cli_accepts_kebab_case_and_legacy_options():
    args = parser.parse_args([
        "--seq", "sequences.fasta",
        "--num-cpu", "2",
        "--batch_size", "4",
        "--wto", "rtg",
    ])

    assert args.num_cpu == 2
    assert args.batch_size == 4
    assert args.wto == "rtg"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--seq", "sequences.fasta", "--num-cpu", "0"],
        ["--seq", "sequences.fasta", "--wto", "z"],
    ],
)
def test_cli_rejects_invalid_values(arguments):
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(arguments)

    assert exc_info.value.code == 2


def test_performance_report_includes_run_metrics_and_is_saved(capsys, tmp_path):
    report_path = tmp_path / "performance_test.txt"
    _print_performance_report(
        {"Alignment (MAFFT)": 1.25, "Model loading": 3.75, "Forward pass": 2.5},
        torch.device("cpu"),
        total_seconds=10.0,
        num_sequences=4,
        report_path=report_path,
    )

    report = capsys.readouterr().out
    assert "Number of sequences:     4" in report
    assert "Total runtime:            10.00 s" in report
    assert "Time per sequence:        2.5000 s (2500.00 ms)" in report
    assert "Alignment (MAFFT)" in report and "1.25 s" in report
    assert "Model loading" in report and "3.75 s" in report
    assert "Forward pass" in report and "2.50 s" in report
    assert "Decoder" in report and "not run" in report
    assert "Peak process memory:" in report
    assert "CUDA memory:             not used" in report
    assert f"Performance report saved: {report_path}" in report


def test_failed_process_removes_new_cli_outputs(tmp_path):
    output_path = tmp_path / "partial.npy"
    script = """
import sys
from pathlib import Path
from sbtr.cli import _FailedRunCleanup

cleanup = _FailedRunCleanup()
path = Path(sys.argv[1])
cleanup.track(path)
path.write_text("partial output")
sys.exit(1)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(output_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert not output_path.exists()


def test_successful_run_keeps_cli_outputs(tmp_path):
    from sbtr.cli import _FailedRunCleanup

    output_path = tmp_path / "result.csv"
    cleanup = _FailedRunCleanup()
    cleanup.track(output_path)
    output_path.write_text("complete output")
    cleanup.mark_success()
    cleanup.cleanup()

    assert output_path.read_text() == "complete output"