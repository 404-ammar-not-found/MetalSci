"""Lazy resident tensor bindings. IDs follow metal_capi.h, not Python ordering."""

from ctypes import POINTER, Structure, c_float, c_int, c_int64, c_void_p
from functools import cache

from ..errors import ExecutionError
from ._runtime import _bind, native_error


class Step(Structure):
    _fields_ = [
        ("a", c_void_p),
        ("b", c_void_p),
        ("out", c_void_p),
        ("op", c_int),
        ("scalar", c_float),
    ]


class Node(Structure):
    _fields_ = [
        ("step", Step),
        ("rank", c_int),
        ("flags", c_int),
        ("left", c_int64 * 16),
        ("right", c_int64 * 16),
        ("offset", c_int64),
    ]


def node(
    op, a, b, out, *, left=(), right=(), rank=0, flags=0, offset=0, scalar=0.0
):
    command = Node(
        Step(
            a.handle,
            b.handle if b is not None else None,
            out.handle,
            op,
            scalar,
        ),
        rank,
        flags,
        offset=offset,
    )
    command.left[: len(left)] = left
    command.right[: len(right)] = right
    return command


def layout_pair(op, a, b, out, shape, left, right):
    lhs = node(
        op,
        a,
        b,
        out,
        rank=len(shape),
        left=shape,
        offset=left[0],
        right=left[1],
    )
    rhs = node(op, a, b, out, offset=right[0], right=right[1])
    _run("layout_pair", lhs, rhs)


def arrays(commands):
    # Commands contain owning DeviceBuffers, not just raw addresses. Retain the
    # list through completion even if the corresponding Tensor is closed.
    for start in range(0, len(commands), 1024):
        chunk = commands[start : start + 1024]
        nodes = (Node * len(chunk))(
            *(node(op, a, b, out, **params) for op, a, b, out, params in chunk)
        )
        _run("arrays", nodes, len(nodes))


def repeat(nodes, initial, state, steps):
    _run("repeat", nodes, len(nodes), initial.handle, state.handle, steps)


def graph(nodes):
    _run("graph", nodes, len(nodes))


def single(op, a, b, out, **kwargs):
    graph((Node * 1)(node(op, a, b, out, **kwargs)))


def corrections(a, lower, b, out, steps, parallel):
    _run(
        "corrections",
        a.handle,
        lower.handle,
        b.handle,
        out.handle,
        steps,
        bool(parallel),
    )


def fft(x, out, inverse):
    _run("fft", x.handle, out.handle, inverse)


def residual(a, x, b, out, parallel=False):
    _run(
        "parallel_residual" if parallel else "residual",
        a.handle,
        x.handle,
        b.handle,
        out.handle,
    )


@cache
def _functions():
    try:
        return {
            "fft": _bind("metal_fft_into", c_int, c_void_p, c_void_p, c_int),
            "corrections": _bind(
                "metal_spd_corrections", c_int, *([c_void_p] * 4), c_int, c_int
            ),
            "layout_pair": _bind(
                "metal_layout_pair", c_int, POINTER(Node), POINTER(Node)
            ),
            "arrays": _bind("metal_array_ops", c_int, POINTER(Node), c_int),
            "repeat": _bind(
                "metal_graph_repeat",
                c_int,
                POINTER(Node),
                c_int,
                c_void_p,
                c_void_p,
                c_int64,
            ),
            "graph": _bind("metal_graph", c_int, POINTER(Node), c_int),
            "parallel_residual": _bind(
                "metal_parallel_residual", c_int, *([c_void_p] * 4)
            ),
            "residual": _bind(
                "metal_resident_residual", c_int, *([c_void_p] * 4)
            ),
            "copy": _bind("metal_copy_into", c_int, c_void_p, c_void_p),
            "batch": _bind(
                "metal_pointwise_batch", c_int, POINTER(Step), c_int
            ),
            "broadcast": _bind(
                "metal_broadcast_into",
                c_int,
                c_int,
                c_void_p,
                c_void_p,
                c_void_p,
                c_int,
                POINTER(c_int64),
                POINTER(c_int64),
            ),
            "axis": _bind(
                "metal_axis_into",
                c_int,
                c_void_p,
                c_void_p,
                c_int64,
                c_int64,
                c_int,
            ),
            "elementwise": _bind(
                "metal_elementwise_into",
                c_int,
                c_int,
                c_void_p,
                c_void_p,
                c_void_p,
                c_float,
                c_int,
            ),
            "fill": _bind(
                "metal_fill_into", c_int, c_void_p, c_float, c_int64
            ),
            "transpose": _bind(
                "metal_transpose_into", c_int, c_void_p, c_void_p, c_int64
            ),
        }
    except AttributeError as exc:
        raise ExecutionError(
            "rebuild libmetalsci for resident tensor operations"
        ) from exc


def _run(name, *args):
    rc = _functions()[name](*args)
    if rc:
        raise ExecutionError(native_error(f"Metal {name} failed (rc={rc})"))


def elementwise(op, a, b, out, scalar=0.0, first=False):
    _run(
        "elementwise",
        op,
        a.handle,
        None if b is None else b.handle,
        out.handle,
        scalar,
        first,
    )


def broadcast(op, a, b, out, left, right):
    rank = max(len(left), len(right))
    dims = c_int64 * rank
    _run(
        "broadcast",
        op,
        a.handle,
        b.handle,
        out.handle,
        rank,
        dims(*((1,) * (rank - len(left)) + left)),
        dims(*((1,) * (rank - len(right)) + right)),
    )


def axis(a, out, width, inner, mean):
    _run("axis", a.handle, out.handle, width, inner, mean)


def copy(a, out):
    _run("copy", a.handle, out.handle)


def batch(steps):
    _run("batch", steps, len(steps))


def fill(out, value, cols=0):
    _run("fill", out.handle, value, cols)


def transpose(a, out, cols):
    _run("transpose", a.handle, out.handle, cols)
