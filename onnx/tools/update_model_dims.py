# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import onnx.checker
from onnx import ModelProto, ValueInfoProto


def update_inputs_outputs_dims(
    model: ModelProto,
    input_dims: dict[str, list[Any]],
    output_dims: dict[str, list[Any]],
) -> ModelProto:
    """This function updates the dimension sizes of the model's inputs and outputs to the values
    provided in input_dims and output_dims. if the dim value provided is negative, a unique dim_param
    will be set for that dimension.

    The number of dimensions provided must match the rank of each input and output.
    If the rank is unknown (no shape), the provided dimensions define it.

    Example. if we have the following shape for inputs and outputs:

    * shape(input_1) = ('b', 3, 'w', 'h')
    * shape(input_2) = ('b', 4)
    * shape(output)  = ('b', 'd', 5)

    The parameters can be provided as:

    ::

        input_dims = {
            "input_1": ['b', 3, 'w', 'h'],
            "input_2": ['b', 4],
        }
        output_dims = {
            "output": ['b', -1, 5]
        }

    Putting it together:

    ::

        model = onnx.load('model.onnx')
        updated_model = update_inputs_outputs_dims(model, input_dims, output_dims)
        onnx.save(updated_model, 'model.onnx')
    """
    dim_param_set: set[str] = set()

    def init_dim_param_set(
        dim_param_set: set[str], value_infos: list[ValueInfoProto]
    ) -> None:
        for info in value_infos:
            shape = info.type.tensor_type.shape
            for dim in shape.dim:
                if dim.HasField("dim_param"):
                    dim_param_set.add(dim.dim_param)

    init_dim_param_set(dim_param_set, model.graph.input)  # type: ignore[arg-type]
    init_dim_param_set(dim_param_set, model.graph.output)  # type: ignore[arg-type]
    init_dim_param_set(dim_param_set, model.graph.value_info)  # type: ignore[arg-type]

    def update_dim(tensor: ValueInfoProto, dim: Any, j: int, name: str) -> None:
        dim_proto = tensor.type.tensor_type.shape.dim[j]
        if isinstance(dim, int):
            if dim >= 0:
                if dim_proto.HasField("dim_value") and dim_proto.dim_value != dim:
                    raise ValueError(
                        f"Unable to set dimension value to {dim} for axis {j} of {name}. Contradicts existing dimension value {dim_proto.dim_value}."
                    )
                dim_proto.dim_value = dim
            else:
                generated_dim_param = name + "_" + str(j)
                if generated_dim_param in dim_param_set:
                    raise ValueError(
                        f"Unable to generate unique dim_param for axis {j} of {name}. Please manually provide a dim_param value."
                    )
                dim_proto.dim_param = generated_dim_param
        elif isinstance(dim, str):
            dim_proto.dim_param = dim
        else:
            raise TypeError(
                f"Only int or str is accepted as dimension value, incorrect type: {type(dim)}"
            )

    def update_dims(tensor: ValueInfoProto, dims: list[Any]) -> None:
        tensor_type = tensor.type.tensor_type
        if not tensor_type.HasField("shape"):
            # Unknown rank: the provided dims define it. No dims mean a scalar,
            # which still needs the shape field to be present.
            tensor_type.shape.SetInParent()
            for _ in dims:
                tensor_type.shape.dim.add()
        elif len(tensor_type.shape.dim) != len(dims):
            raise ValueError(
                f"{tensor.name} has rank {len(tensor_type.shape.dim)}, "
                f"but {len(dims)} dimensions were provided."
            )
        for j, dim in enumerate(dims):
            update_dim(tensor, dim, j, tensor.name)

    for input_ in model.graph.input:
        update_dims(input_, input_dims[input_.name])

    for output in model.graph.output:
        update_dims(output, output_dims[output.name])

    onnx.checker.check_model(model)
    return model
