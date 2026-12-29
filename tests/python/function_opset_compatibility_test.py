# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from onnx import ModelProto, TensorProto, checker, helper


def _make_model(
    op_type: str,
    model_version: int,
    function_version: int,
    domain: str = "",
) -> ModelProto:
    function_domain = "test.local"
    node = helper.make_node(op_type, ["x"], ["y"], domain=domain)
    function = helper.make_function(
        function_domain,
        "F",
        ["x"],
        ["y"],
        [node],
        [helper.make_opsetid(domain, function_version)],
    )
    graph = helper.make_graph(
        [helper.make_node("F", ["X"], ["Y"], domain=function_domain)],
        "graph",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
    )
    imports = [
        helper.make_opsetid(domain, model_version),
        helper.make_opsetid(function_domain, 1),
    ]
    if domain:
        imports.append(helper.make_opsetid("", 20))
    return helper.make_model(graph, opset_imports=imports, functions=[function])


def test_check_function_compatible_opset_imports() -> None:
    # Identity-14 was unchanged in opset 15: unequal imports are compatible.
    checker.check_model(_make_model("Identity", 15, 14))


def test_check_function_unregistered_domain_opset_imports() -> None:
    # Neither version of a custom operator has a schema in the registry.
    checker.check_model(_make_model("CustomOp", 2, 1, "test.custom"))


@pytest.mark.parametrize(
    ("op_type", "model_version", "function_version"),
    [
        ("Identity", 15, 16),  # Both schemas exist but their versions differ.
        ("Gelu", 19, 20),  # Gelu was introduced in opset 20.
    ],
)
def test_check_function_incompatible_opset_imports(
    op_type: str, model_version: int, function_version: int
) -> None:
    model = _make_model(op_type, model_version, function_version)
    with pytest.raises(
        checker.ValidationError,
        match=(
            rf"in function op {op_type}.*not compatible.*"
            rf"FunctionOp imports version {function_version} whereas model imports version {model_version}"
        ),
    ):
        checker.check_model(model)
    # The function's own import is valid; omitting the compatibility check
    # should allow the otherwise valid model.
    checker.check_model(model, skip_opset_compatibility_check=True)


def test_check_function_schema_missing_in_function_opset() -> None:
    # Gelu is available in the model's opset, but not in the function's import.
    model = _make_model("Gelu", 20, 19)
    with pytest.raises(
        checker.ValidationError,
        match=(
            r"in function op Gelu.*not compatible.*"
            r"FunctionOp imports version 19 whereas model imports version 20"
        ),
    ):
        checker.check_model(model)
    # The option skips compatibility checking, not operator-schema validation.
    with pytest.raises(checker.ValidationError, match="No Op registered for Gelu"):
        checker.check_model(model, skip_opset_compatibility_check=True)
