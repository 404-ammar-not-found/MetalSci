"""Static tensor exports shared by the package and operator registry."""

from .pointwise import (
    add as add,
    sub as sub,
    mul as mul,
    div as div,
    fmax as fmax,
    fmin as fmin,
    neg as neg,
    abs as abs,
    exp as exp,
    sqrt as sqrt,
    transpose as transpose,
)
from .reductions import sum_axis as sum_axis, mean as mean
from .scientific import (
    squared_sum as squared_sum,
    interp as interp,
    variance as variance,
    std as std,
    trapezoid as trapezoid,
    fir as fir,
)
from .indexing import (
    argmin as argmin,
    argmax as argmax,
    histogram as histogram,
    segment_sum as segment_sum,
    scatter_add as scatter_add,
)
