# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np

from onnx.reference.op_run import OpRun
from onnx.reference.ops._op_common_rnn import get_rnn_activation_functions


class CommonLSTM(OpRun):
    def __init__(self, onnx_node, run_params):
        OpRun.__init__(self, onnx_node, run_params)
        self.n_outputs = len(onnx_node.output)
        self.n_gates = 3
        num_directions = 2 if self.direction == "bidirectional" else 1
        self._activations = get_rnn_activation_functions(
            self.activations,
            self.activation_alpha,
            self.activation_beta,
            3,
            ["Sigmoid", "Tanh", "Tanh"] * num_directions,
        )

    def _run_forward(
        self,
        X: np.ndarray,
        W: np.ndarray,
        R: np.ndarray,
        B: np.ndarray,
        P: np.ndarray,
        H_0: np.ndarray,
        C_0: np.ndarray,
        f_act,
        g_act,
        h_act,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run a forward pass of the LSTM.

        Assumes that the num_directions axis has been squeezed out of the
        inputs. (And returns Y, Yh, Yc without it.)
        """
        h_list = []

        [p_i, p_o, p_f] = np.split(P, 3)
        H_t = H_0
        C_t = C_0
        for x in X:
            gates = (
                np.dot(x, np.transpose(W))
                + np.dot(H_t, np.transpose(R))
                + np.add(*np.split(B, 2))
            )
            i, o, f, c = np.split(gates, 4, -1)
            i = f_act(i + p_i * C_t)
            f = f_act(f + p_f * C_t)
            c = g_act(c)
            C = f * C_t + i * c
            o = f_act(o + p_o * C)
            H = o * h_act(C)
            h_list.append(H)
            H_t = H
            C_t = C

        Y = np.stack(h_list, axis=0)
        Y_h = H_t
        Y_c = C_t
        return Y, Y_h, Y_c

    def _step(
        self,
        X: np.ndarray,
        R: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
        H_0: np.ndarray,
        C_0: np.ndarray,
        P: np.ndarray,
        num_directions: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.direction not in {"forward", "reverse", "bidirectional"}:
            raise RuntimeError(f"Unknown direction {self.direction!r}.")
        expected_num_directions = 2 if self.direction == "bidirectional" else 1
        if num_directions != expected_num_directions:
            raise RuntimeError(
                f"direction={self.direction!r} requires num_directions={expected_num_directions} "
                f"but got {num_directions}."
            )

        if self.direction == "forward":
            f_act, g_act, h_act = self._activations[0]
            Y, Y_h, Y_c = self._run_forward(
                X,
                W[0],
                R[0],
                B[0],
                P[0],
                H_0[0],
                C_0[0],
                f_act,
                g_act,
                h_act,
            )
            # Add num_directions axis to outputs
            Y = np.expand_dims(Y, 1)
            Y_h = np.expand_dims(Y_h, 0)
            Y_c = np.expand_dims(Y_c, 0)
        elif self.direction == "reverse":
            f_act, g_act, h_act = self._activations[0]
            Y, Y_h, Y_c = self._run_forward(
                np.flip(X, axis=0),
                W[0],
                R[0],
                B[0],
                P[0],
                H_0[0],
                C_0[0],
                f_act,
                g_act,
                h_act,
            )
            Y = np.flip(Y, axis=0)
            Y = np.expand_dims(Y, 1)
            Y_h = np.expand_dims(Y_h, 0)
            Y_c = np.expand_dims(Y_c, 0)
        else:
            f_act, g_act, h_act = self._activations[0]
            Yf, Yf_h, Yf_c = self._run_forward(
                X,
                W[0],
                R[0],
                B[0],
                P[0],
                H_0[0],
                C_0[0],
                f_act,
                g_act,
                h_act,
            )
            f_act, g_act, h_act = self._activations[1]
            Yb, Yb_h, Yb_c = self._run_forward(
                np.flip(X, axis=0),
                W[1],
                R[1],
                B[1],
                P[1],
                H_0[1],
                C_0[1],
                f_act,
                g_act,
                h_act,
            )
            Yb = np.flip(Yb, axis=0)
            Y = np.stack([Yf, Yb], axis=1)
            Y_h = np.stack([Yf_h, Yb_h], axis=0)
            Y_c = np.stack([Yf_c, Yb_c], axis=0)

        if self.layout:
            Y = np.transpose(Y, [2, 0, 1, 3])
            Y_h = np.transpose(Y_h, [1, 0, 2])
            Y_c = np.transpose(Y_c, [1, 0, 2])

        return Y, Y_h, Y_c

    def _run(
        self,
        X,
        W,
        R,
        B=None,
        sequence_lens=None,  # noqa: ARG002
        initial_h=None,
        initial_c=None,
        P=None,
        activation_alpha=None,  # noqa: ARG002
        activation_beta=None,  # noqa: ARG002
        activations=None,  # noqa: ARG002
        clip=None,  # noqa: ARG002
        direction=None,  # noqa: ARG002
        hidden_size=None,
        input_forget=None,  # noqa: ARG002
        layout=None,  # noqa: ARG002
    ):
        # TODO: support clip, input_forget and sequence_lens.
        n_gates = 4
        number_of_peepholes = 3

        num_directions = W.shape[0]

        if len(self._activations) != num_directions:
            raise RuntimeError(
                f"direction={self.direction!r} requires {num_directions} set(s) "
                f"of activation functions but got {len(self._activations)}."
            )

        hidden_size = R.shape[-1]

        if self.layout != 0:
            X = np.swapaxes(X, 0, 1)
            if initial_h is not None:
                initial_h = np.swapaxes(initial_h, 0, 1)
            if initial_c is not None:
                initial_c = np.swapaxes(initial_c, 0, 1)

        batch_size = X.shape[1]
        if B is None:
            B = np.zeros((num_directions, 2 * n_gates * hidden_size), dtype=X.dtype)
        if P is None:
            P = np.zeros(
                (num_directions, number_of_peepholes * hidden_size), dtype=X.dtype
            )
        if initial_h is None:
            initial_h = np.zeros(
                (num_directions, batch_size, hidden_size), dtype=X.dtype
            )
        if initial_c is None:
            initial_c = np.zeros(
                (num_directions, batch_size, hidden_size), dtype=X.dtype
            )

        Y, Y_h, Y_c = self._step(
            X, R, B, W, initial_h, initial_c, P, num_directions=num_directions
        )
        Y = Y.astype(X.dtype)

        if self.n_outputs == 1:
            return (Y,)
        if self.n_outputs == 2:
            return (Y, Y_h.astype(X.dtype))
        assert self.n_outputs == 3, f"Invalid # outputs: {self.n_outputs}"
        return (Y, Y_h.astype(X.dtype), Y_c.astype(X.dtype))


class LSTM(CommonLSTM):
    def __init__(self, onnx_node, run_params):
        CommonLSTM.__init__(self, onnx_node, run_params)
