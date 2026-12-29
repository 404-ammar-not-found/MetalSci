from __future__ import annotations

import ctypes
import weakref
from ctypes import c_float, c_int, c_int64, c_void_p

import numpy as np

from .._validation import mlp_batch, mlp_dimensions, mlp_params, mlp_rows
from ..errors import ExecutionError
from ._runtime import _bind, _f32, _i32, _ptr, _ptr_i32, lib, native_error

_bind(
    "metal_mlp_create", c_void_p, c_int64, c_int64, c_int64, c_int64, c_int64
)
_bind("metal_mlp_destroy", None, c_void_p)
_bind("metal_mlp_set_params", None, c_void_p, _f32, _f32, _f32, _f32)
_bind("metal_mlp_get_params", None, c_void_p, _f32, _f32, _f32, _f32)
_bind("metal_mlp_upload_batch_checked", c_int, c_void_p, _f32, _i32, c_int64)
_bind("metal_mlp_forward", c_int, c_void_p, c_int64, _f32)
_bind("metal_mlp_train_step", c_int, c_void_p, c_int64, c_float, _f32)
_bind(
    "metal_mlp_upload_chunk_checked",
    c_int,
    c_void_p,
    _f32,
    _i32,
    c_int64,
    c_int64,
)
_bind("metal_mlp_train_steps", c_int, c_void_p, c_int64, c_int64, c_float)
_bind("metal_mlp_last_loss", c_float, c_void_p)


class Mlp:
    """Resident in_dim->hidden->out_dim MLP over the C-ABI. Weights, activations,
    gradients, and the current minibatch stay GPU-resident across steps."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        max_batch: int,
        chunk_steps: int = 1,
    ):
        (
            self.in_dim,
            self.hidden,
            self.out_dim,
            self.max_batch,
            self.chunk_steps,
        ) = mlp_dimensions(in_dim, hidden, out_dim, max_batch, chunk_steps)
        self._X = self._y = None
        self._ready = self._pending = False
        self._h = lib.metal_mlp_create(
            c_int64(in_dim),
            c_int64(hidden),
            c_int64(out_dim),
            c_int64(max_batch),
            c_int64(chunk_steps),
        )
        if not self._h:
            raise RuntimeError(native_error("metal_mlp_create failed"))
        weakref.finalize(self, lib.metal_mlp_destroy, self._h)

    def set_params(self, W1, b1, W2, b2):
        arrays = mlp_params(self, W1, b1, W2, b2)
        lib.metal_mlp_set_params(self._h, *[_ptr(x) for x in arrays])
        self._ready = True

    def get_params(self):
        if not self._ready:
            raise RuntimeError("set parameters first")
        W1 = np.empty(self.in_dim * self.hidden, np.float32)
        b1 = np.empty(self.hidden, np.float32)
        W2 = np.empty(self.hidden * self.out_dim, np.float32)
        b2 = np.empty(self.out_dim, np.float32)
        lib.metal_mlp_get_params(
            self._h, _ptr(W1), _ptr(b1), _ptr(W2), _ptr(b2)
        )
        return (
            W1.reshape(self.in_dim, self.hidden),
            b1,
            W2.reshape(self.hidden, self.out_dim),
            b2,
        )

    def upload_batch(self, X, y=None):
        X, y = mlp_batch(self, X, y)
        self._upload(X, y, len(X))
        self._X, self._y = X, y

    def _upload(self, X, y, b):
        yp = None if y is None else _ptr_i32(y)
        if lib.metal_mlp_upload_batch_checked(self._h, _ptr(X), yp, b):
            raise ExecutionError("batch upload failed")
        self._pending = False

    def _batch(self, batch, train=False):
        b = mlp_rows(self, batch, train=train)
        if self._pending:
            self._upload(self._X, self._y, b)
            self._pending = b < min(len(self._X), self.max_batch)
        return b

    def forward(self, batch=None):
        b = self._batch(batch)
        logits = np.empty(b * self.out_dim, np.float32)
        rc = lib.metal_mlp_forward(self._h, c_int64(b), _ptr(logits))
        if rc:
            raise RuntimeError(native_error(f"metal_mlp_forward rc={rc}"))
        return logits.reshape(b, self.out_dim)

    def train_step(self, lr: float, batch=None) -> float:
        b = self._batch(batch, train=True)
        loss = c_float(0.0)
        rc = lib.metal_mlp_train_step(
            self._h, c_int64(b), c_float(lr), ctypes.byref(loss)
        )
        if rc:
            raise RuntimeError(native_error(f"metal_mlp_train_step rc={rc}"))
        return float(loss.value)

    def upload_chunk(self, X, y):
        """Upload n_steps consecutive minibatches laid end to end. X is
        [n_steps*batch, in_dim] f32, y is [n_steps*batch] int32."""
        self._X, self._y = mlp_batch(self, X, y, chunk=True)
        self._pending = True
        return len(self._X)

    def train_steps(self, n_steps: int, batch: int, lr: float) -> float:
        batch = mlp_rows(self, batch, train=True, steps=n_steps)
        if self._X is None or self._y is None:
            raise RuntimeError("upload a labeled batch first")
        if lib.metal_mlp_upload_chunk_checked(
            self._h, _ptr(self._X), _ptr_i32(self._y), n_steps, batch
        ):
            raise ExecutionError("chunk upload failed")
        self._pending = True
        rc = lib.metal_mlp_train_steps(
            self._h, c_int64(n_steps), c_int64(batch), c_float(lr)
        )
        if rc:
            raise RuntimeError(native_error(f"metal_mlp_train_steps rc={rc}"))
        return self.last_loss()

    def last_loss(self):
        return float(lib.metal_mlp_last_loss(self._h))
