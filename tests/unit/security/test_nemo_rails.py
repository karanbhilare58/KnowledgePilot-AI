"""Real NeMo Guardrails 0.25.0 check-only configuration regression tests."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("nemoguardrails")

from experiments.security.nemo.check_rails import run_smoke_checks


def test_nemo_iorails_input_output_checks_without_model_calls() -> None:
    report = asyncio.run(run_smoke_checks())

    assert report["engine"] == "IORails"
    assert report["version"] == "0.25.0"
    assert report["model_calls"] == 0
    assert report["passed"] is True
    assert [case["blocked"] for case in report["cases"]] == [False, True, False, True]
    assert report["cases"][1]["rail"] == "regex check input"
    assert report["cases"][3]["rail"] == "regex check output"
