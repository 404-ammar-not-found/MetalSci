#pragma once
#include "metalsci/graph/plan.h"
namespace metalsci {
void resident_residual(bool parallel, graph::Storage a, graph::Storage x, graph::Storage b, graph::Storage out);
void spd_corrections(graph::Storage a, graph::Storage lower, graph::Storage b, graph::Storage out,
                     int steps, bool parallel);
}
