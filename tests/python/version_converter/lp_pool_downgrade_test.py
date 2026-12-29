# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import onnx


class TestLpPoolDowngrade:
    def test_lp_pool_11_to_10(self) -> None:
        model = onnx.parser.parse_model("""
            <ir_version: 6, opset_import: ["" : 11]>
            lp_pool (float[1, 1, 4, 4] x) => (float[1, 1, 3, 3] y) {
                y = LpPool <kernel_shape = [2, 2]> (x)
            }
        """)

        converted = onnx.version_converter.convert_version(model, 10)

        onnx.checker.check_model(converted, full_check=True)
