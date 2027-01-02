# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun


class Scan_8(OpRun):
    """Scan-8 iterates over a batch of sequences with optional lengths."""

    def need_context(self) -> bool:
        return True

    def _run(  # type: ignore[override]
        self,
        sequence_lens,
        *args,
        body=None,
        directions=None,
        num_scan_inputs=None,
        context=None,
        attributes=None,
        bindings=None,
    ):
        if num_scan_inputs is None or not 0 < num_scan_inputs <= len(args):
            raise ValueError("Scan requires at least one scan input.")
        initial = args[:-num_scan_inputs]
        scans = args[-num_scan_inputs:]
        batch, steps = scans[0].shape[:2]
        if any(x.shape[:2] != (batch, steps) for x in scans):
            raise ValueError("Scan inputs must have the same batch and sequence sizes.")
        if any(x.shape[0] != batch for x in initial):
            raise ValueError("Scan initial states must match the input batch size.")
        if directions is None:
            directions = [0] * num_scan_inputs
        if len(directions) != num_scan_inputs or any(
            d not in (0, 1) for d in directions
        ):
            raise ValueError("Scan expects one direction (0 or 1) per scan input.")
        if sequence_lens is None:
            sequence_lens = np.full(batch, steps, dtype=np.int64)
        elif sequence_lens.shape != (batch,) or np.any(
            (sequence_lens < 0) | (sequence_lens > steps)
        ):
            raise ValueError("Invalid sequence lengths for Scan.")

        final = [state.copy() for state in initial]
        results = []
        for b, length in enumerate(sequence_lens):
            states = [np.asarray(state[b]) for state in initial]
            for t in range(length):
                # Reverse only the valid prefix of each sequence, before padding.
                slices = [
                    np.asarray(x[b, length - 1 - t if reverse else t])
                    for x, reverse in zip(scans, directions, strict=True)
                ]
                feeds = dict(context or {})
                feeds.update(zip(body.input_names, [*states, *slices], strict=True))
                outputs = self._run_body(
                    feeds, attributes=attributes, bindings=bindings
                )
                states = outputs[: len(initial)]
                values = outputs[len(initial) :]
                if values and not results:
                    results = [
                        np.full(
                            (batch, steps, *value.shape),
                            "" if value.dtype.kind in "OUS" else 0,
                            dtype=value.dtype,
                        )
                        for value in values
                    ]
                for result, value in zip(results, values, strict=True):
                    result[b, t] = value
            for target, state in zip(final, states, strict=True):
                target[b] = state
        if not results and len(body.output_names) > len(initial):
            raise RuntimeError(
                "Cannot infer Scan output shapes without any iterations."
            )
        return self._check_and_fix_outputs(tuple(final + results))


class Scan_9(OpRun):
    def __init__(self, onnx_node, run_params):
        OpRun.__init__(self, onnx_node, run_params)
        if not hasattr(self.body, "run"):
            raise RuntimeError(
                f"Parameter 'body' must have a method 'run', type {type(self.body)}."
            )
        if self.num_scan_inputs <= 0:
            raise RuntimeError(
                f"Scan requires num_scan_inputs > 0, got {self.num_scan_inputs}."
            )
        self.input_directions_ = [
            (
                0
                if self.scan_input_directions is None
                or i >= len(self.scan_input_directions)
                else self.scan_input_directions[i]
            )
            for i in range(self.num_scan_inputs)
        ]
        if self.input_directions_:
            max_dir_in = max(self.input_directions_)
            if max_dir_in != 0:
                raise RuntimeError(
                    "Scan is not implemented for other output input_direction than 0."
                )
        self.input_axes_ = [
            (
                0
                if self.scan_input_axes is None or i >= len(self.scan_input_axes)
                else self.scan_input_axes[i]
            )
            for i in range(self.num_scan_inputs)
        ]
        if self.input_axes_:
            max_axe_in = max(self.input_axes_)
            if max_axe_in != 0:
                raise RuntimeError(
                    "Scan is not implemented for other input axes than 0."
                )
        self.input_names = self.body.input_names
        self.output_names = self.body.output_names

    def need_context(self) -> bool:
        """Scan body subgraphs may reference names from the enclosing graph
        (lexical capture, per the ONNX spec). Request the outer-scope
        context so those names resolve at body-evaluation time.
        """
        return True

    def _common_run_shape(self, *args):
        num_loop_state_vars = len(args) - self.num_scan_inputs
        num_scan_outputs = len(self.output_names) - num_loop_state_vars

        output_directions = [
            (
                0
                if self.scan_output_directions is None
                or i >= len(self.scan_output_directions)
                else self.scan_output_directions[i]
            )
            for i in range(num_scan_outputs)
        ]
        max_dir_out = max(output_directions) if output_directions else 0
        if max_dir_out != 0:
            raise RuntimeError(
                "Scan is not implemented for other output output_direction than 0."
            )
        output_axes = [
            (
                0
                if self.scan_output_axes is None or i >= len(self.scan_output_axes)
                else self.scan_output_axes[i]
            )
            for i in range(num_scan_outputs)
        ]
        max_axe_out = max(output_axes) if output_axes else 0
        if max_axe_out != 0:
            raise RuntimeError("Scan is not implemented for other output axes than 0.")

        state_names_in = self.input_names[:num_loop_state_vars]
        state_names_out = self.output_names[: len(state_names_in)]
        scan_names_in = self.input_names[num_loop_state_vars:]
        scan_names_out = self.output_names[num_loop_state_vars:]
        scan_values = args[num_loop_state_vars:]

        states = list(args[:num_loop_state_vars])

        return (
            num_loop_state_vars,
            num_scan_outputs,
            output_directions,
            max_dir_out,
            output_axes,
            max_axe_out,
            state_names_in,
            state_names_out,
            scan_names_in,
            scan_names_out,
            scan_values,
            states,
        )

    def _run(  # type: ignore[override]
        self,
        *args,
        context=None,
        body=None,  # noqa: ARG002
        num_scan_inputs=None,  # noqa: ARG002
        scan_input_axes=None,  # noqa: ARG002
        scan_input_directions=None,  # noqa: ARG002
        scan_output_axes=None,  # noqa: ARG002
        scan_output_directions=None,  # noqa: ARG002
        attributes=None,  # noqa: ARG002
        bindings=None,
    ):
        # TODO: support overridden attributes.
        (
            num_loop_state_vars,
            _num_scan_outputs,
            _output_directions,
            _max_dir_out,
            _output_axes,
            _max_axe_out,
            state_names_in,
            state_names_out,
            scan_names_in,
            scan_names_out,
            scan_values,
            states,
        ) = self._common_run_shape(*args)

        max_iter = args[num_loop_state_vars].shape[self.input_axes_[0]]
        results = [[] for _ in scan_names_out]

        for it in range(max_iter):
            # Seed with outer-scope values first; per-iteration state and
            # scan-slice inputs (added below) shadow any same-named outer
            # values, matching ONNX's lexical-capture semantics.
            inputs: dict = {}
            if context is not None:
                inputs.update(context)
            inputs.update(dict(zip(state_names_in, states, strict=False)))
            inputs.update(
                {
                    name: value[it]
                    for name, value in zip(scan_names_in, scan_values, strict=False)
                }
            )

            try:
                outputs_list = self._run_body(inputs, bindings=bindings)
            except TypeError as e:
                raise TypeError(
                    f"Unable to call 'run' for type '{type(self.body)}'."
                ) from e

            outputs = dict(zip(self.output_names, outputs_list, strict=False))
            states = [outputs[name] for name in state_names_out]
            for i, name in enumerate(scan_names_out):
                results[i].append(np.expand_dims(outputs[name], axis=0))

        if max_iter == 0 and results:
            # Zero-trip Scan with scan outputs is not supported: the per-iteration
            # element shape/dtype cannot be reliably inferred without executing
            # the body. Treat as an error rather than guessing.
            raise RuntimeError(
                "Scan with zero scan-input length and scan outputs is not supported."
            )
        for res in results:
            states.append(np.concatenate(res, axis=0))
        return self._check_and_fix_outputs(tuple(states))


# Keep the existing direct import for users of the unversioned implementation.
Scan = Scan_9
