# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import locale as pylocale
import warnings

import numpy as np

from onnx.reference.op_run import OpRun, RuntimeTypeError


class StringNormalizer(OpRun):
    """Filters complete string elements before changing their case.

    Locale selection retains the process-wide behavior of the reference
    implementation and is not thread-safe.
    """

    def _run(
        self,
        x,
        case_change_action=None,
        is_case_sensitive=None,
        locale=None,
        stopwords=None,
    ):
        if x.ndim != 1 and (x.ndim != 2 or x.shape[0] != 1):
            raise RuntimeTypeError("x must have shape [C] or [1, C].")
        if case_change_action not in {"NONE", "LOWER", "UPPER"}:
            raise RuntimeError(
                f"Unknown option for case_change_action: {case_change_action!r}."
            )
        if pylocale.getlocale() != locale:
            try:
                pylocale.setlocale(pylocale.LC_ALL, locale)
            except pylocale.Error as e:
                warnings.warn(
                    f"Unknown local setting {locale!r} (current: {pylocale.getlocale()!r}) - {e!r}.",
                    stacklevel=1,
                )

        stops = set(stopwords or ())
        # Use Unicode caseless matching for comparison only, independently
        # of the case requested for the output.
        if not is_case_sensitive:
            stops = {word.casefold() for word in stops}

        retained = []
        for value in x.flat:
            # Object arrays may contain missing values. Keep literal empty strings.
            if isinstance(value, (float, np.floating)) and np.isnan(value):
                continue
            if not isinstance(value, str):
                raise RuntimeTypeError("StringNormalizer expects string elements.")
            if stops and (value if is_case_sensitive else value.casefold()) in stops:
                continue
            if case_change_action == "LOWER":
                retained.append(value.lower())
            elif case_change_action == "UPPER":
                retained.append(value.upper())
            else:
                retained.append(value)

        # Infer the required width before casting to avoid truncating e.g. ß -> SS.
        result = np.array(
            retained or [""], dtype=str if x.dtype.kind == "U" else object
        )
        if x.dtype.kind == "U" and result.itemsize < x.itemsize:
            result = result.astype(x.dtype)
        if x.ndim == 2:
            result = result.reshape(1, -1)
        return (result,)
