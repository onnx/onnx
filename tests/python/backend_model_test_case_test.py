# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the model test-case generators in onnx.backend.test.case.model.

The backend test suite runs the data committed under
onnx/backend/test/data/{real,simple}. That data is written by the generators in
onnx.backend.test.case.model through ``backend-test-tools generate-data``. These
tests run the generators themselves, so a generator that fails, produces an
invalid model, expects wrong outputs, or has no committed data is caught.
"""

from __future__ import annotations

import argparse
import filecmp
import os
from typing import TYPE_CHECKING

import pytest

import onnx
from onnx import checker
from onnx.backend.test import cmd_tools
from onnx.backend.test.case import model as model_cases
from onnx.backend.test.loader import DATA_DIR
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
        # Like the backend runner, feed the leading inputs only; the remaining
        # graph inputs fall back to their initializers.
        feeds = dict(zip(evaluator.input_names[: len(inputs)], inputs, strict=True))
        actual = evaluator.run(None, feeds)
        assert isinstance(actual, list)
        Runner.assert_similar_outputs(expected, actual, rtol=case.rtol, atol=case.atol)


@pytest.fixture(scope="module")
def generated_data_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    output = tmp_path_factory.mktemp("model_test_data")
    cmd_tools.generate_data(argparse.Namespace(output=str(output)))
    return output


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_committed_data_matches_generator(
    case: TestCase, generated_data_dir: pathlib.Path
) -> None:
    committed = os.path.join(DATA_DIR, case.kind, case.name)
    generated = os.path.join(generated_data_dir, case.kind, case.name)
    assert os.path.isdir(committed), (
        f"{case.name} has no committed test data. Run "
        "'backend-test-tools generate-data' and commit the new directory."
    )
    for root, _dirs, files in os.walk(generated):
        rel = os.path.relpath(root, generated)
        for name in files:
            committed_file = os.path.join(committed, rel, name)
            generated_file = os.path.join(root, name)
            assert os.path.isfile(committed_file), f"missing {committed_file}"
            if name == "model.onnx":
                # ir_version and opset defaults follow the onnx release that
                # generated the file; the graph must not change.
                assert (
                    onnx.load(committed_file).graph == onnx.load(generated_file).graph
                ), f"{committed_file} differs from its generator"
            else:
                assert filecmp.cmp(committed_file, generated_file, shallow=False), (
                    f"{committed_file} differs from its generator"
                )
