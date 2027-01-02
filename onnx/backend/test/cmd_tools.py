# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import TYPE_CHECKING, Any

import onnx.backend.test.case.model as model_test
from onnx import MapProto, SequenceProto, TensorProto, numpy_helper

if TYPE_CHECKING:
    from onnx import TypeProto, ValueInfoProto

TOP_DIR = os.path.realpath(os.path.dirname(__file__))
DATA_DIR = os.path.join(TOP_DIR, "data")


def _set_empty_sequence_types(sequence: SequenceProto, element_type: TypeProto) -> None:
    # from_list defaults empty lists to TENSOR, including inside nested sequences.
    if sequence.elem_type == SequenceProto.TENSOR and not sequence.tensor_values:
        if element_type.HasField("sequence_type"):
            sequence.elem_type = SequenceProto.SEQUENCE
        elif element_type.HasField("map_type"):
            sequence.elem_type = SequenceProto.MAP
    elif element_type.HasField("sequence_type"):
        for child in sequence.sequence_values:
            _set_empty_sequence_types(child, element_type.sequence_type.elem_type)


def _serialize_value(value: Any, info: ValueInfoProto) -> bytes:
    value_type = info.type
    if value_type.HasField("map_type"):
        if isinstance(value, dict) and not value:
            map_type = value_type.map_type
            proto = MapProto(name=info.name, key_type=map_type.key_type)
            proto.values.elem_type = SequenceProto.TENSOR
            _set_empty_sequence_types(proto.values, map_type.value_type)
            return proto.SerializeToString()
        return numpy_helper.from_dict(value, info.name).SerializeToString()
    if value_type.HasField("sequence_type"):
        sequence = numpy_helper.from_list(value, info.name)
        _set_empty_sequence_types(sequence, value_type.sequence_type.elem_type)
        return sequence.SerializeToString()
    if value_type.HasField("optional_type"):
        return numpy_helper.from_optional(value, info.name).SerializeToString()

    assert value_type.HasField("tensor_type")
    if isinstance(value, TensorProto):
        return value.SerializeToString()
    return numpy_helper.from_array(value, info.name).SerializeToString()


def generate_data(args: argparse.Namespace) -> None:
    def prepare_dir(path: str) -> None:
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)

    cases = model_test.collect_testcases()

    for case in cases:
        output_dir = os.path.join(args.output, case.kind, case.name)
        prepare_dir(output_dir)
        if case.kind == "real":
            with open(os.path.join(output_dir, "data.json"), "w") as fi:
                json.dump(
                    {
                        "url": case.url,
                        "model_name": case.model_name,
                        "rtol": case.rtol,
                        "atol": case.atol,
                    },
                    fi,
                    sort_keys=True,
                )
        else:
            assert case.model
            with open(os.path.join(output_dir, "model.onnx"), "wb") as f:
                f.write(case.model.SerializeToString())
            assert case.data_sets
            for i, (inputs, outputs) in enumerate(case.data_sets):
                data_set_dir = os.path.join(output_dir, f"test_data_set_{i}")
                prepare_dir(data_set_dir)
                for j, input in enumerate(inputs):
                    with open(os.path.join(data_set_dir, f"input_{j}.pb"), "wb") as f:
                        f.write(_serialize_value(input, case.model.graph.input[j]))
                for j, output in enumerate(outputs):
                    with open(os.path.join(data_set_dir, f"output_{j}.pb"), "wb") as f:
                        f.write(_serialize_value(output, case.model.graph.output[j]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("backend-test-tools")
    subparsers = parser.add_subparsers()

    subparser = subparsers.add_parser(
        "generate-data", help="convert testcases to test data."
    )

    subparser.add_argument(
        "-o",
        "--output",
        default=DATA_DIR,
        help="output directory (default: %(default)s)",
    )
    subparser.set_defaults(func=generate_data)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
