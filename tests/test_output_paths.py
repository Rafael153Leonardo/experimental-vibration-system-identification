"""Default CLI runs should leave the published tables, samples and figures intact."""

import sys
from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script", "default_path"),
    [
        ("audit_raw_fft", "reports/fft"),
        ("run_material_study", "reports/material_classification_summary.csv"),
        ("make_synthetic_sample", "data/generated/synthetic_damped_oscillator.csv"),
        ("make_story_figures", "figures/generated/story"),
        ("make_cover_gif", "figures/generated/story"),
    ],
)
def test_local_outputs_and_explicit_destinations(script, default_path, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    parse_args = import_module(script).parse_args
    argv = [script]
    if script == "audit_raw_fft":
        argv.extend(["--root", "data/sample"])
        option, field = "--out-dir", "out_dir"
    else:
        option, field = "--out", "out"

    monkeypatch.setattr(sys, "argv", argv)
    assert getattr(parse_args(), field) == ROOT / default_path

    destination = tmp_path / Path(default_path).name
    monkeypatch.setattr(sys, "argv", [*argv, option, str(destination)])
    assert getattr(parse_args(), field) == destination
