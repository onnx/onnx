# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.ops._op_common_window import _CommonWindow


class HannWindow(_CommonWindow):
    r"""Returns :math:`\omega_n = \sin^2\left( \frac{\pi n}{D} \right)`.

    *N* is the window length, :math:`D = N` for a periodic window and
    :math:`D = N - 1` for a symmetric window.

    See `hann_window <https://pytorch.org/docs/stable/generated/torch.hann_window.html>`_
    """

    def _run(self, size, output_datatype=None, periodic=None):
        ni, N_1 = self._begin(size, periodic, output_datatype)
        res = np.sin(ni * np.pi / N_1) ** 2
        return self._end(size, res, output_datatype)
