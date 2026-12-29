"""Generate searchable namespace pages and an auditable symbol-to-URL manifest."""

import html
import re
import sys
from pathlib import Path

from site_links import rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/quality"))
from operator_schema import contracts as operator_contracts  # noqa: E402
from public_api import inventory, module  # noqa: E402

# Descriptions for operations whose implementation has no Python docstring.
NOTES = {
    "device_name": "Return the name of the selected Metal device.",
    "upload": "Copy in-range signed integers into a resident tensor of this width.",
    "filled": "Create a resident int32 tensor with the given scalar in every position.",
    "extend": "Sign-extend resident int32 elements to int64 without a host transfer.",
    "set_params": "Set the two weight matrices and bias vectors in layer order.",
    "get_params": "Read the current weights and biases back to host arrays.",
    "upload_batch": "Supply a batch of feature rows and optional class labels. Training requires labels.",
    "upload_chunk": "Supply a sequence of labelled batches for multi-step training.",
    "forward": "Compute network predictions from the uploaded feature rows.",
    "train_step": "Run one forward and backward pass and update the parameters by SGD.",
    "train_steps": "Train on the supplied batches in order with a fixed learning rate.",
    "last_loss": "Read the loss from the most recent training step.",
    "reference.forward": "Return the pre-activation, hidden activation and output logits.",
    "softmax_xent": "Return mean cross-entropy and the class probabilities.",
    "backward": "Compute gradients for both weight matrices and both biases from saved activations.",
    "sgd_step": "Return a new parameter dictionary with the float32 gradient step applied.",
    "RefineInfo": "Diagnostics of the refined solve. Inspect convergence before accepting the solution.",
    "Acc": "Exact reference accumulator with separate exceptional-value flags.",
    "merge": "Combine two accumulator states before rounding.",
    "to_f32": "Round an exact accumulator to one float32 value.",
    "repro_ref.to_df64": "Convert an exact accumulator to a high and low float32 pair.",
    "repro_sum": "Evaluate the host reference sum by accumulation and rounding.",
    "repro_dot": "Accumulate exact products and round the final dot product.",
    "prefer_gpu_batched_solve": "Test the batch crossover for the specified input residency.",
    "prefer_gpu_df64": "Test the paired-float crossover for the given element count and residency.",
    "prefer_gpu_cholesky": "Test the Cholesky crossover for this matrix order.",
    "BaselinePlan.__call__": "Subtract the projection onto the cached polynomial basis.",
    "SpectralPlan.__call__": "Return the corrected spectra and detected peaks above the requested height.",
    "MatrixReductionPlan.__call__": "Bind runtime dimensions and execute the configured product or reduction.",
    "CompiledFunction.__call__": "Replay the plan or specialise on a cache miss. Return independent storage unless out is supplied.",
    "contiguous": "Gather the strided integer view into new contiguous storage.",
    "numpy": "Materialise and download an independent host array.",
    "sum": "Materialise the view and reduce with modular integer arithmetic.",
    "close": "Release this view’s storage reference.",
    "shape": "Ordered dimension lengths.",
    "ndim": "Number of dimensions.",
    "size": "Total element count.",
    "dtype": "Storage type of the elements.",
    "T": "Transposed layout.",
    "strides": "Signed steps in elements, not bytes.",
    "handle": "Native buffer handle. The owning buffer must remain live.",
    "cached_bytes": "Bytes held for reuse by this pool.",
    "hits": "Number of successful storage reuses.",
    "scratch_bytes": "Temporary buffer capacity in bytes.",
    "node_count": "Number of operations in the plan.",
    "pairs": "Resident float32 storage with real and imaginary components on the last axis.",
    "axes": "Axes transformed by this plan.",
    "n_converged": "Count of successful fits.",
    "graph_spec": "Graph contract, or None when not registered for graph execution.",
    "spec": "Registered operation contract.",
    "precision": "Storage, compute and accumulation types.",
    "name": "Public key used by the operator registry.",
    "opcode": "Native operation ID, or −1 for a dedicated path.",
    "arity": "Number of operand inputs.",
    "kind": "Operation family.",
    "entry": "Native entry point category.",
    "flags": "Variant bits for this operation.",
    "shape_rule": "Shape constraint used by this path.",
    "alias": "Whether output storage may overlap input storage.",
    "numerics": "Arithmetic contract for this path.",
    "__version__": "Version of the Python package.",
    "float32": "Four-byte real storage, the default for dense tensors.",
    "float16": "Two-byte half storage. Eager arithmetic widens to float32.",
    "bfloat16": "Two-byte bfloat storage. Native typed expressions need compatible hardware and tools.",
    "complex64": "Two float32 components per complex value. Use ComplexTensor for resident spectra.",
    "int32": "Four-byte signed storage. Sums and arithmetic wrap modulo 2³².",
    "int64": "Eight-byte signed storage. Sums and arithmetic wrap modulo 2⁶⁴.",
    "bool_": "One-byte truth values for comparisons and selection.",
    "MLP_DEVICES": "Execution policy names for the MLP factory.",
    "DEVICES": "Supported device policy names.",
    "MAX_N": "Maximum system order for the differentiable batched solve.",
    "FFI_TARGET": "XLA FFI handler name.",
    "BIAS": "Binary scaling exponent of the exact accumulator.",
    "ADVERSARIAL_KINDS": "Input families for exceptional-value tests.",
    "sparse_index": "CSR offset and column precision.",
    "spectral": "Real-pair storage for complex arithmetic.",
    "sparse_product": "Float32 storage and fused multiply-add accumulation for sparse products.",
    "kBatchedSolveMinBatchResident": "Automatic GPU crossover in systems with resident inputs.",
    "kBatchedSolveMinBatchHost": "Automatic GPU crossover in systems with host inputs.",
    "kDF64MinElemsResident": "Resident paired-float crossover in elements.",
    "kCholeskyMinNVsNumpy": "Cholesky crossover against NumPy in matrix rows.",
    "nelem": "Element capacity of the float32 buffer.",
    "device": "Device or execution policy for this object.",
    "in_dim": "Features per input row.",
    "hidden": "Units in the hidden layer.",
    "out_dim": "Output logits per row.",
    "max_batch": "Maximum examples in a minibatch.",
    "chunk_steps": "Capacity in consecutive training steps.",
    "storage": "Representation used for resident elements.",
    "compute": "Arithmetic type used for each operation.",
    "accumulation": "Reduction precision or algorithm, if applicable.",
    "backend": "Selected implementation.",
    "function": "Python callable for this operation.",
    "resident": "Implementations accepting resident inputs.",
    "host": "Implementations accepting host inputs.",
    "supports_out": "Whether resident destination reuse is supported.",
    "centers": "Fitted peak positions per trace.",
    "DBSCAN.eps": "Maximum Euclidean distance for an edge.",
    "DBSCAN.block_size": "Query rows per distance block.",
    "min_samples": "Minimum neighbourhood size including the point itself.",
    "min_cluster_size": "Smallest retained cluster.",
    "cluster_selection_method": "Select excess of mass or leaf clusters.",
    "n_neighbors": "Number of neighbours used for local density.",
    "contamination": "Expected fraction of outliers, or auto for a fixed threshold.",
    "length_scale": "Positive RBF kernel length scale.",
    "KalmanResult.states": "Filtered state after each observation, per track.",
    "KalmanResult.covariances": "State covariance at each time, shared when tracks have a common schedule.",
    "KMeansResult.centers": "Final Lloyd centroids, one row per cluster.",
    "EMeansResult.centers": "Final centroids, one row per cluster.",
    "labels": "Nearest centre index for each observation.",
    "inertia": "Total squared distance to assigned centres.",
    "batch_size": "Observations per training batch.",
    "peak_step": "Peak learning rate of the update schedule.",
    "revivals": "Number of underused clusters revived during fitting.",
    "fit": "Fit to the original observations.",
    "lower": "Lower percentile endpoint per parameter.",
    "upper": "Upper percentile endpoint per parameter.",
    "samples": "Fitted parameters for the bootstrap replicates.",
    "status": "Termination codes. Inspect convergence before using the result.",
    "params": "Estimated parameters in model order.",
    "rss": "Sum of squared residuals per fit.",
    "iterations": "Number of iterations used.",
    "covariance": "Estimated parameter covariance when requested.",
    "objective": "Value of the fitted loss, which can differ from unweighted squared error.",
    "amplitudes": "Fitted peak amplitudes.",
    "widths": "Fitted width parameters for the selected model.",
    "background": "Fitted baseline coefficients.",
    "residuals": "Differences between observations and fitted curves.",
    "iters": "Number of refinement iterations.",
    "RefineInfo.converged": "Whether refinement met the stopping criterion.",
    "final_bwd_err": "Backward error of the final solution.",
    "factor_ms": "Factorisation time in milliseconds.",
    "value": "Signed integer accumulator in units of 2⁻²⁹⁸.",
    "Acc.flags": "Combined exceptional-value flags.",
    "environment": "Identity of the calibrated hardware and runtime.",
    "rows": "Calibrated row count or batch size.",
    "width": "Calibrated reduction length, right-hand-side count or LU order.",
    "parallel_ops": "Operations selected by local calibration for this shape.",
    "index_dtype": "Storage type for sparse indices.",
    "nnz": "Number of stored entries, including duplicates.",
    "solution": "Resident iterate at termination.",
    "CGResult.converged": "Whether the recursive residual met tolerance.",
    "CGResult.status": "Either converged or maxiter. Verify the true residual if accuracy matters.",
    "residual_norm": "Norm of the recursive residual in the original units.",
    "models": "Candidate models in comparison order.",
    "fits": "Individual fit results in model order.",
    "aic": "Akaike information criterion; lower is preferred.",
    "bic": "Bayesian information criterion; lower is preferred.",
    "stderr": "Standard errors of the fitted parameters.",
    "converged": "Per-fit convergence mask.",
}


def description(row):
    if row.doc:
        return row.doc
    if row.kind == "module":
        return ""
    parts = row.name.split(".")
    note = NOTES.get(".".join(parts[-2:]), NOTES.get(parts[-1]))
    if not note:
        raise ValueError(f"Missing API documentation: {row.name}")
    return note


def filename(mod):
    return (
        "reference/"
        + ("objects" if mod == "Returned objects" else mod)
        + ".html"
    )


def version():
    return module("metalsci")[3]["__version__"].value.value


def related(name, examples, page):
    parts = name.split(".")
    namespace = parts[1] if len(parts) > 1 else ""
    guide = "guide.html"
    if namespace in (
        "compile",
        "compile_pointwise",
        "compile_graph",
        "MatrixReductionPlan",
        "Graph",
        "Event",
    ):
        guide = "docs/features/core/COMPILATION.html"
    elif namespace in (
        "linalg",
        "solve",
        "cholesky",
        "batched_solve",
        "matmul",
        "bmm",
    ):
        guide = "docs/features/linalg/LINALG.html"
    elif namespace in (
        "repro",
        "refine",
        "oracles",
        "testing",
        "repro_ref",
        "bsolve",
    ):
        guide = "numerics.html"
    elif (
        namespace in ("ml", "manifold", "sequence")
        or name.startswith("metalsci.random.MetalGenerator")
        or name.rsplit(".", 1)[-1]
        in (
            "conjugate_gradient",
            "gradient_descent",
            "lbfgs_metal",
            "monte_carlo_metal",
            "least_squares",
            "batched_least_squares",
            "lbfgs",
            "differential_evolution",
            "monte_carlo",
            "bootstrap_ci",
            "permutation_test",
            "gaussian_kde",
            "correlation",
        )
    ):
        guide = "docs/features/cluster/ML.html"
    elif namespace in ("control", "kalman_filter"):
        guide = "docs/features/control/KALMAN.html"
    elif namespace in ("spatial", "neighbors", "topk") or name.startswith(
        ("metalsci.cluster.kmeans", "metalsci.cluster.KMeansResult")
    ):
        guide = "docs/features/cluster/SPATIAL.html"
    elif namespace in (
        "signal",
        "sparse",
        "fft",
        "cluster",
        "emeans",
        "stats",
        "integrate",
        "special",
        "interpolate",
    ):
        guide = "science.html"
    elif namespace in ("optimize", "mlx"):
        guide = "docs/features/optimize/CURVE_FITTING.html"
    links = [(guide, "Usage and limits")]
    links.extend(
        (ex["path"], ex["title"]) for ex in examples if name in ex["symbols"]
    )
    return " · ".join(
        f'<a href="{rel(page, path)}">{html.escape(title)}</a>'
        for path, title in links
    )


def pages(repo, render_code, examples):
    groups = inventory()
    links, manifest, pages = [], {}, []
    for ex in examples:
        ex["symbols"] = [
            s.replace("ms.", "metalsci.", 1) for s in ex["api"].split(" · ")
        ]
    contracts = {"metalsci." + r["name"]: r for r in operator_contracts()}
    for mod, rows in groups.items():
        path = filename(mod)
        links.append((path, mod))
        intro = (
            f'<p><a href="{rel(path, "api.html")}">All namespaces</a> · '
            f'<a href="{rel(path, "guide.html")}">Usage guide</a> · '
            f'<a href="{rel(path, "docs/API.html#registered-operations")}">Backend contracts</a></p>'
        )
        if mod == "Returned objects":
            intro += "<p>These are instance methods, not top-level imports. CompiledFunction comes from ms.compile, IntView from integer slicing, MetalJob from matmul_resident_mps_async Mlp from the GPU trainer factory, Spec from Operator.spec and PointwiseFunction from compile_pointwise.</p>"
        else:
            intro += render_code(
                "python",
                "import metalsci as ms"
                if mod == "metalsci"
                else "import " + mod,
            )
        content = [intro]
        for row in rows:
            name = row.name
            if name in manifest:
                raise ValueError(f"Duplicate API entry: {name}")
            anchor = name.replace(".", "-")
            manifest[name] = dict(
                url=f"{path}#{anchor}",
                kind=row.kind,
                signature=row.signature,
                source=f"{row.source}#L{row.line}",
            )
            level = (
                3
                if row.kind in ("property", "method", "field", "attribute")
                and mod != "Returned objects"
                else 2
            )
            content.append(f'<h{level} id="{anchor}">{name}</h{level}>')
            content.append(
                f'<p class="api-meta">{row.kind} · <a href="{repo}/{row.source}#L{row.line}">Source</a></p>'
            )
            if row.kind == "module":
                content.append(
                    f'<p><a href="{name}.html">Browse {name}</a></p>'
                )
            else:
                content.append(
                    f'<p class="signature"><code>{html.escape(row.signature)}</code></p>'
                )
            for paragraph in description(row).split("\n\n"):
                if paragraph:
                    content.append(
                        '<p class="contract">'
                        + re.sub(
                            r"`+([^`]+)`+",
                            r"<code>\1</code>",
                            html.escape(paragraph),
                        )
                        + "</p>"
                    )
            if row.kind in ("function", "method", "class"):
                content.append(
                    '<p class="api-meta">'
                    + related(name, examples, path)
                    + "</p>"
                )
            op = contracts.get(name) or contracts.get(
                name.replace("metalsci.", "metalsci.linalg.", 1)
            )
            if op:
                content.append(
                    '<p class="api-meta">Registered path: {storage} · {backend} · shape: {shape} · output: {alias} · {numerics}</p>'.format(
                        **op
                    )
                )
        pages.append(
            (
                path,
                dict(
                    title=mod,
                    description=f"{mod} signatures and usage contracts",
                ),
                "\n".join(content),
                rows[0].source,
            )
        )
    for ex in examples:
        missing = set(ex["symbols"]) - manifest.keys()
        if missing:
            raise ValueError(f"Unknown example API: {missing}")
    if not contracts.keys() <= manifest.keys():
        raise ValueError(
            "Missing public operations: "
            + str(contracts.keys() - manifest.keys())
        )
    directory = (
        '<ul class="namespace-list">'
        + "".join(f'<li><a href="{p}">{label}</a></li>' for p, label in links)
        + "</ul>"
    )
    return pages, directory, manifest
