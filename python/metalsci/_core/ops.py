"""Static tensor exports shared by the package and operator registry."""

from .indexing import argmax as argmax
from .indexing import argmin as argmin
from .indexing import histogram as histogram
from .indexing import scatter_add as scatter_add
from .indexing import segment_sum as segment_sum
from .pointwise import abs as abs
from .pointwise import add as add
from .pointwise import div as div
from .pointwise import exp as exp
from .pointwise import fmax as fmax
from .pointwise import fmin as fmin
from .pointwise import mul as mul
from .pointwise import neg as neg
from .pointwise import sqrt as sqrt
from .pointwise import sub as sub
from .pointwise import transpose as transpose
from .reductions import mean as mean
from .reductions import sum_axis as sum_axis
from .scientific import fir as fir
from .scientific import interp as interp
from .scientific import squared_sum as squared_sum
from .scientific import std as std
from .scientific import trapezoid as trapezoid
from .scientific import variance as variance
