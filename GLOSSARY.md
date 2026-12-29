# MetalSci

MetalSci fits scientific data and executes numerical computations on resident arrays.

## Language

**Peak layout**:
The arrangement of a spectrum’s peak and background parameters. Gaussian and Lorentzian peaks have a height, centre and width; Voigt peaks have an area, centre and two widths.

**Example capture**:
The verbatim output of a successful example run, tied to the exact script and the environment in which it ran.

**Graph instruction**:
A single operation in a resident computation graph, including its operands and execution options. A public operation may require several graph instructions.

**Operator contract**:
The published rules for an operation, including its supported host and resident backends. A routing policy such as `auto` is not a backend.

**Fit profile**:
A snapshot of checked CPU and Metal timings for specific fit workloads on one device and build. A tie leaves the static routing decision unchanged.

**Row filter**:
A filter applied independently along the last axis, with initial state reset for every row.

**Self-neighbourhood**:
The nearest rows when a dataset is queried against itself. Exclude the query row by ID, not by distance: other identical rows remain eligible. UMAP reserves the first slot for the query row; the remaining slots follow distance then row ID.

**Binary map**:
A fused operation on two equal-shaped inputs, optionally followed by a scalar-right operation and a sum or mean along one axis. The order of operations is preserved.
