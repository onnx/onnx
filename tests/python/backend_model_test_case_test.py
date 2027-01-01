# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Validate model generators and temporary exports without committed fixtures."""

from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

import onnx
from onnx import checker, numpy_helper
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases
from onnx.backend.test.runner import Runner
from onnx.reference import ReferenceEvaluator

if TYPE_CHECKING:
    import pathlib

    from onnx.backend.test.case.test_case import TestCase

_CASES = model_cases.collect_testcases()
_SIMPLE_CASES = [case for case in _CASES if case.kind == "simple"]


def _case_id(case: TestCase) -> str:
    return case.name


def test_case_names_are_unique() -> None:
    assert _SIMPLE_CASES
    names = [case.name for case in _CASES]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("case", _SIMPLE_CASES, ids=_case_id)
def test_simple_case_model_is_valid(case: TestCase) -> None:
    assert case.model is not None
    checker.check_model(case.model, full_check=True)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=pytest.mark.skip(
                reason="the reference implementation does not support Gradient"
            ),
        )
        if case.name.startswith("test_gradient")
        else case
        for case in _SIMPLE_CASES
    ],
    ids=_case_id,
)
def test_simple_case_outputs_match_reference(case: TestCase) -> None:
    assert case.model is not None
    assert case.data_sets
    evaluator = ReferenceEvaluator(case.model)
    for inputs, expected in case.data_sets:
        # The remaining graph inputs fall back to their initializers.
        feeds = dict(zip(evaluator.input_names[: len(inputs)], inputs, strict=True))
        actual = evaluator.run(None, feeds)
        assert isinstance(actual, list)
        Runner.assert_similar_outputs(expected, actual, rtol=case.rtol, atol=case.atol)


@pytest.fixture(scope="module")
def generated_data_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    output = tmp_path_factory.mktemp("model_test_data")
    cmd_tools.generate_data(argparse.Namespace(output=str(output)))
    return output


def test_generated_case_names(generated_data_dir: pathlib.Path) -> None:
    assert {
        path.relative_to(generated_data_dir).as_posix()
        for path in generated_data_dir.glob("*/*")
    } == {f"{case.kind}/{case.name}" for case in _CASES}


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_generated_data_round_trip(
    case: TestCase, generated_data_dir: pathlib.Path
) -> None:
    generated = generated_data_dir / case.kind / case.name
    if case.kind == "real":
        # Real cases export metadata only; no model download is needed.
        assert {path.name for path in generated.iterdir()} == {"data.json"}
        assert json.loads((generated / "data.json").read_text()) == {
            "url": case.url,
            "model_name": case.model_name,
            "rtol": case.rtol,
            "atol": case.atol,
        }
        return

    assert case.model is not None
    assert case.data_sets
    # Compare the complete model, including its IR version and opset imports.
    assert onnx.load(generated / "model.onnx") == case.model
    assert {path.name for path in generated.iterdir()} == {
        "model.onnx",
        *(f"test_data_set_{i}" for i in range(len(case.data_sets))),
    }
    for i, (inputs, outputs) in enumerate(case.data_sets):
        data_dir = generated / f"test_data_set_{i}"
        assert {path.name for path in data_dir.iterdir()} == {
            *(f"input_{j}.pb" for j in range(len(inputs))),
            *(f"output_{j}.pb" for j in range(len(outputs))),
        }
        for prefix, values, infos in (
            ("input", inputs, case.model.graph.input),
            ("output", outputs, case.model.graph.output),
        ):
            for j, expected in enumerate(values):
                tensor = onnx.load_tensor(data_dir / f"{prefix}_{j}.pb")
                assert tensor.name == infos[j].name
                actual = numpy_helper.to_array(tensor)
                np.testing.assert_array_equal(actual, expected, strict=True)
                if np.issubdtype(expected.dtype, np.floating):
                    # Array equality alone does not distinguish +0.0 from -0.0.
                    np.testing.assert_array_equal(
                        np.signbit(actual), np.signbit(expected)
                    )


def test_generate_data_cli_replaces_existing_case(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _SIMPLE_CASES[0]
    monkeypatch.setattr(model_cases, "collect_testcases", lambda: [case])
    monkeypatch.setattr(
        sys, "argv", ["backend-test-tools", "generate-data", "--output", str(tmp_path)]
    )
    cmd_tools.main()
    generated = tmp_path / case.kind / case.name
    original = {
        path.relative_to(generated): path.read_bytes()
        for path in generated.rglob("*")
        if path.is_file()
    }
    (generated / "obsolete.pb").write_bytes(b"obsolete")
    (generated / "test_data_set_0" / "input_0.pb").write_bytes(b"corrupt")
    cmd_tools.main()
    assert {
        path.relative_to(generated): path.read_bytes()
        for path in generated.rglob("*")
        if path.is_file()
    } == original
